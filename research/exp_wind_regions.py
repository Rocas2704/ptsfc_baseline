"""
Pre-registered experiment (docs/DECISIONS.md): capacity-weighted wind regions incl. offshore for res_demand.

    python research/exp_wind_regions.py --download                     # once: cache the new wind points
    python research/exp_wind_regions.py --date 2026-12-02 --offline    # the experiment

Reference = current model of main (energy_wind_regions_on=False), candidate = the same with the switch on.
Same paired design as exp_energy_nwp_delta.py. Output: runs/experiments/wind_regions/.
"""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]

import argparse  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import CFG, HORIZONS, QCOLS  # noqa: E402
from exp_energy_nwp_delta import model_row, paired  # noqa: E402
from ptsfc import manifest as mf  # noqa: E402
from ptsfc.data_energy import load_energy_data  # noqa: E402
from ptsfc.data_nwp import fetch_point, load_energy_nwp, nwp_at  # noqa: E402
from ptsfc.models import ENERGY_SLOTS, forecast_energy, lead_day, slot_utc  # noqa: E402
from ptsfc.utils import is_special_day, mean_qs, msg, resolve_forecast_date  # noqa: E402

COL = "res_demand"


def download(cfg):
    """Only the new points (wr_*); the caches of the current points are not touched."""
    end = pd.Timestamp.today().normalize() + pd.Timedelta(days=5)
    for _, points in cfg["energy_wind_regions"].values():
        for name, lat, lon in points:
            if name.startswith("wr_"):
                d = fetch_point(cfg, name, lat, lon, "wind_speed_100m", end)
                msg("%-20s mean d2 %.2f m/s | d2 from %s | coverage since 2024-04-01: d2 %.3f d3 %.3f", name,
                    d.x_d2.mean(), d.x_d2.first_valid_index(), *d.loc["2024-04-01":"2026-12-01", ["x_d2", "x_d3"]].notna().mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--date", default=None)
    p.add_argument("--weeks", type=int, default=CFG["backtest_weeks"])
    p.add_argument("--offline", action="store_true")
    p.add_argument("--download", action="store_true", help="cache the new wind points and stop")
    a = p.parse_args()
    os.chdir(mf.ROOT)
    cfg = dict(CFG, offline=a.offline, forecast_date=a.date or CFG["forecast_date"])
    if a.download:
        return download(dict(cfg, offline=False))
    fd, t_start = resolve_forecast_date(cfg), time.time()
    end = max(pd.Timestamp.today().normalize(), fd) + pd.Timedelta(days=5)
    ED = load_energy_data(cfg)
    ref_cfg, cand_cfg = dict(cfg, energy_wind_regions_on=False), dict(cfg, energy_wind_regions_on=True)
    N_ref, N_cand = load_energy_nwp(ref_cfg, end), load_energy_nwp(cand_cfg, end)

    origins, rows = [fd - pd.Timedelta(weeks=k) for k in range(a.weeks, 0, -1)], []
    for o in origins:
        for h in HORIZONS:
            c_ref, c_cand = [], []
            r, q_ref = model_row(forecast_energy(ED, COL, o, h, ref_cfg, N_ref, coefs=c_ref))
            _, q_cand = model_row(forecast_energy(ED, COL, o, h, cand_cfg, N_cand, coefs=c_cand))
            if np.isnan(r["obs"]) or np.isnan(q_ref).any() or np.isnan(q_cand).any():
                continue
            off, hour = ENERGY_SLOTS[h]
            day = o + pd.Timedelta(days=off)
            info = {}
            for v, c in (("ref", c_ref), ("cand", c_cand)):
                t = next((x for x in c if x["model"] == "model" and x["term"] == "nwp_wind_power"), {})
                info.update({f"n_{v}": t.get("n"), f"r2_{v}": t.get("r2"), f"beta_wind_{v}": t.get("beta")})
            rows.append(dict(origin=o, horizon=h, target_time=r["target_time"], obs=r["obs"], **info,
                             special=bool(is_special_day([day])[0]),
                             wind=nwp_at(N_ref, "wind_power", lead_day(o, day, cfg), slot_utc([day], hour))[0],
                             **{f"ref_{c}": v for c, v in zip(QCOLS, q_ref)},
                             **{f"cand_{c}": v for c, v in zip(QCOLS, q_cand)}))
    D = pd.DataFrame(rows)
    for v in ("ref", "cand"):
        Q = D[[f"{v}_{c}" for c in QCOLS]].to_numpy()
        D[f"qs_{v}"] = mean_qs(Q, D.obs.to_numpy())
        D[f"in50_{v}"] = (D.obs >= Q[:, 1]) & (D.obs <= Q[:, 3])
        D[f"in95_{v}"] = (D.obs >= Q[:, 0]) & (D.obs <= Q[:, 4])

    block, nb, mid = max(1, cfg["bootstrap_block_days"] // 7), cfg["bootstrap_n"], origins[len(origins) // 2]
    summer = pd.to_datetime(D.target_time.str[:10]).dt.month.between(3, 10)
    tercile = pd.qcut(D.wind, 3, labels=["low", "mid", "high"])
    parts = {"all": D.index == D.index, "first half": D.origin < mid, "second half": D.origin >= mid,
             "no holidays (diag)": ~D.special, "summer (diag)": summer, "winter (diag)": ~summer,
             **{f"wind {t} (diag)": tercile == t for t in ("low", "mid", "high")},
             **{f"horizon {h}": D.horizon == h for h in HORIZONS}}
    R = pd.DataFrame({k: paired(D[m], block, nb) for k, m in parts.items()}).T

    out_dir = os.path.join(cfg["dir_output"], "experiments", "wind_regions")
    os.makedirs(out_dir, exist_ok=True)
    D.to_csv(os.path.join(out_dir, "cases.csv"), index=False)
    R.round(4).to_csv(os.path.join(out_dir, "paired.csv"))
    mf.write_manifest(os.path.join(out_dir, "manifest.json"), experiment="wind regions", forecast_date=fd, weeks=a.weeks,
                      git=mf.git_info(), config=cfg, data_sha256=mf.data_hashes(cfg["dir_data"]),
                      versions=mf.versions(), runtime_s=time.time() - t_start)
    pd.set_option("display.width", 250)
    print("\n==== res_demand, paired (gain > 0 favours the wind regions) ====")
    print(R.round(3).to_string())
    print("\n==== Regressions: mean rows, R2 and wind coefficient ====")
    print(D[["n_ref", "n_cand", "r2_ref", "r2_cand", "beta_wind_ref", "beta_wind_cand"]].astype(float).mean().round(3).to_string())
    msg("Written to %s", out_dir)


if __name__ == "__main__":
    main()
