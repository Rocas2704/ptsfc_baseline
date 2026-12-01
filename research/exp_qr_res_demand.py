"""
Pre-registered experiment (docs/DECISIONS.md): quantile regression instead of OLS + residual quantiles
for res_demand, same regressors and training rows.

    python research/exp_qr_res_demand.py [--weeks 52] [--offline]

Uses forecast_all(..., weather=False) on the past Wednesdays (the same code as the pipeline backtest),
reference = "model" row (OLS), candidate = "qr" row. Output: runs/experiments/qr_res_demand/.
"""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]

import argparse  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import CFG, HORIZONS, QCOLS  # noqa: E402
from ptsfc import manifest as mf  # noqa: E402
from ptsfc.data_energy import load_energy_data  # noqa: E402
from ptsfc.data_nwp import load_nwp  # noqa: E402
from ptsfc.data_weather import load_weather_data  # noqa: E402
from ptsfc.models import forecast_all  # noqa: E402
from ptsfc.utils import block_bootstrap_ci, mean_qs, msg, resolve_forecast_date  # noqa: E402

TARGET = "res_demand"


def paired(D, block, n_boot):
    P = D.groupby("origin")[["qs_ref", "qs_cand"]].mean().sort_index()
    d = (P.qs_ref - P.qs_cand).to_numpy()
    lo, hi = block_bootstrap_ci(d, block, n_boot)
    return dict(n_origins=len(d), n_cases=len(D), QS_ref=P.qs_ref.mean(), QS_cand=P.qs_cand.mean(), gain=d.mean(),
                rel_gain=d.mean() / P.qs_ref.mean(), ci_lo=lo, ci_hi=hi, win_share=np.mean(d > 0),
                cov50_ref=D.in50_ref.mean(), cov50_cand=D.in50_cand.mean(),
                cov95_ref=D.in95_ref.mean(), cov95_cand=D.in95_cand.mean(),
                width95_ref=D.w95_ref.mean(), width95_cand=D.w95_cand.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weeks", type=int, default=CFG["backtest_weeks"])
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    os.chdir(mf.ROOT)
    cfg = dict(CFG, offline=args.offline or CFG["offline"])
    assert TARGET in cfg["energy_qr"]["compare"] and TARGET not in cfg["energy_qr"]["submit"]

    fd = resolve_forecast_date(cfg)
    ED, W = load_energy_data(cfg), load_weather_data(cfg)
    NWP = load_nwp(cfg, fd)
    if NWP.get("energy") is None:
        raise SystemExit("ECMWF energy regressors unavailable (run once without --offline)")
    out_dir = os.path.join(cfg["dir_output"], "experiments", "qr_res_demand")
    os.makedirs(out_dir, exist_ok=True)

    t_start, parts = time.time(), []
    for o in [fd - pd.Timedelta(weeks=k) for k in range(1, args.weeks + 1)]:
        F = forecast_all(ED, W, cfg, o, NWP, weather=False)
        parts.append(F[F.target == TARGET].assign(origin=o))
    B = pd.concat(parts, ignore_index=True).dropna(subset=["obs"])
    ref = B[B.model == "model"].set_index(["origin", "horizon"])
    cand = B[B.model == "qr"].set_index(["origin", "horizon"])
    idx = ref.index.intersection(cand.index)
    D = ref.loc[idx, ["target_time", "obs"]].copy()
    for v, S in (("ref", ref.loc[idx]), ("cand", cand.loc[idx])):
        Q = S[QCOLS].to_numpy(float)
        for j, c in enumerate(QCOLS):
            D[f"{v}_{c}"] = Q[:, j]
        D[f"qs_{v}"] = mean_qs(Q, D.obs.to_numpy())
        D[f"in50_{v}"] = (D.obs >= Q[:, 1]) & (D.obs <= Q[:, 3])
        D[f"in95_{v}"] = (D.obs >= Q[:, 0]) & (D.obs <= Q[:, 4])
        D[f"w95_{v}"] = Q[:, 4] - Q[:, 0]
    D = D.reset_index()
    D.to_csv(os.path.join(out_dir, "cases.csv"), index=False)

    block = max(1, round(cfg["bootstrap_block_days"] / 7))
    origins = np.sort(D.origin.unique())
    mid = origins[len(origins) // 2]
    res = {"all": paired(D, block, cfg["bootstrap_n"]),
           "first half": paired(D[D.origin < mid], block, cfg["bootstrap_n"]),
           "second half": paired(D[D.origin >= mid], block, cfg["bootstrap_n"])}
    for h in HORIZONS:
        res[f"horizon {h}"] = paired(D[D.horizon == h], block, cfg["bootstrap_n"])
    winter = pd.to_datetime(D.origin).dt.month.isin([11, 12, 1, 2])
    res["winter (diag.)"] = paired(D[winter], block, cfg["bootstrap_n"])
    res["rest (diag.)"] = paired(D[~winter], block, cfg["bootstrap_n"])
    R = pd.DataFrame(res).T
    R.round(4).to_csv(os.path.join(out_dir, "paired.csv"))
    mf.write_manifest(os.path.join(out_dir, "manifest.json"), experiment="QR for res_demand", forecast_date=fd,
                      weeks=args.weeks, git=mf.git_info(), config=cfg, data_sha256=mf.data_hashes(cfg["dir_data"]),
                      versions=mf.versions(), runtime_s=time.time() - t_start)
    pd.set_option("display.width", 200)
    print("\n==== Paired comparison res_demand (gain > 0 favours quantile regression) ====")
    print(R.round(3).to_string())
    msg("Written to %s (%.0f s)", out_dir, time.time() - t_start)


if __name__ == "__main__":
    main()
