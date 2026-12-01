"""
Pre-registered experiment (docs/DECISIONS.md): wind direction as mean covariates of the wind EMOS.

    python research/exp_wind_direction.py [--weeks 52] [--offline]

Reference  = current wind EMOS (config with ens_covariates["wind"] = {} -> identical to main)
Candidate  = same + wdir_u, wdir_v (ECMWF IFS 10 m wind direction, unit vector, same lead day)
Daily origins over the last N weeks before the next forecast Wednesday, all six horizons, exactly the
target-time / information-cutoff logic of models.forecast_weather (no look-ahead). Only cases where
both variants could be fitted are compared (paired). Output: runs/experiments/wind_direction/.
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
from ptsfc.data_nwp import load_nwp  # noqa: E402
from ptsfc.data_weather import load_weather_data  # noqa: E402
from ptsfc.ensemble import COV_KEY, forecast_ensemble  # noqa: E402
from ptsfc.utils import block_bootstrap_ci, mean_qs, msg, resolve_forecast_date  # noqa: E402

DAY, H = pd.Timedelta(days=1), pd.Timedelta(hours=1)


def paired(D, block_days, n_boot):
    P = D.groupby("origin")[["qs_ref", "qs_cand"]].mean().sort_index()
    d = (P.qs_ref - P.qs_cand).to_numpy()
    lo, hi = block_bootstrap_ci(d, block_days, n_boot)
    return dict(n_origins=len(d), n_cases=len(D), QS_ref=P.qs_ref.mean(), QS_cand=P.qs_cand.mean(),
                gain=d.mean(), rel_gain=d.mean() / P.qs_ref.mean(), ci_lo=lo, ci_hi=hi, win_share=np.mean(d > 0),
                cov50_ref=D.in50_ref.mean(), cov50_cand=D.in50_cand.mean(),
                cov95_ref=D.in95_ref.mean(), cov95_cand=D.in95_cand.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weeks", type=int, default=CFG["backtest_weeks"])
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    os.chdir(mf.ROOT)
    cfg = dict(CFG, offline=args.offline or CFG["offline"])
    cand_cfg = cfg
    ref_cfg = dict(cfg, ens_covariates={**cfg["ens_covariates"], "wind": dict(mean=[], var=[])})
    assert cand_cfg["ens_covariates"]["wind"]["mean"] == ["wdir_u", "wdir_v"], "candidate config changed?"

    fd = resolve_forecast_date(cfg)
    W = load_weather_data(cfg)
    E = load_nwp(cfg, fd).get("ens")
    if E is None or COV_KEY not in E or not any(c.startswith("wdir_") for c in E[COV_KEY]):
        raise SystemExit("ensemble or wind-direction covariate unavailable (run once without --offline)")
    out_dir = os.path.join(cfg["dir_output"], "experiments", "wind_direction")
    os.makedirs(out_dir, exist_ok=True)

    origins = pd.date_range(fd - pd.Timedelta(weeks=args.weeks), fd - DAY)
    s, rows, t_start = W["wind"], [], time.time()
    for i, o in enumerate(origins):
        t0 = s.loc[: o.tz_localize("UTC") - H].last_valid_index()      # as models.forecast_weather
        for h in HORIZONS:
            T = (o + DAY).tz_localize("UTC") + h * H
            y = s.get(T, np.nan)
            if np.isnan(y):
                continue
            q_ref = forecast_ensemble(W, E, "wind", o, T, t0, ref_cfg)
            q_cand = forecast_ensemble(W, E, "wind", o, T, t0, cand_cfg)
            if q_ref is None or q_cand is None:
                continue
            k = int(min(max((T.tz_localize(None).normalize() - o).days, 1), cfg["nwp_max_lead_day"]))
            rows.append(dict(origin=o, horizon=h, target_time=T, obs=y, wdir_fc=E[COV_KEY][f"wdir_d{k}"].get(T, np.nan),
                             **{f"ref_{c}": v for c, v in zip(QCOLS, q_ref)}, **{f"cand_{c}": v for c, v in zip(QCOLS, q_cand)}))
        if i % 30 == 0:
            msg("origin %s (%d/%d), %d cases, %.0f s", o.date(), i + 1, len(origins), len(rows), time.time() - t_start)

    D = pd.DataFrame(rows)
    for v in ("ref", "cand"):
        Q = D[[f"{v}_{c}" for c in QCOLS]].to_numpy()
        D[f"qs_{v}"] = mean_qs(Q, D.obs.to_numpy())
        D[f"in50_{v}"] = (D.obs >= Q[:, 1]) & (D.obs <= Q[:, 3])
        D[f"in95_{v}"] = (D.obs >= Q[:, 0]) & (D.obs <= Q[:, 4])
    D.to_csv(os.path.join(out_dir, "cases.csv"), index=False)

    block = cfg["bootstrap_block_days"]
    res = {"all": paired(D, block, cfg["bootstrap_n"])}
    mid = origins[len(origins) // 2]
    res["first half"] = paired(D[D.origin < mid], block, cfg["bootstrap_n"])
    res["second half"] = paired(D[D.origin >= mid], block, cfg["bootstrap_n"])
    for h in HORIZONS:
        res[f"horizon {h}"] = paired(D[D.horizon == h], block, cfg["bootstrap_n"])
    R = pd.DataFrame(res).T
    # diagnostic only: by forecast direction sector (where the wind comes from)
    sector = pd.cut((D.wdir_fc + 22.5) % 360, np.arange(0, 361, 45), labels=["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    S = D.assign(sector=sector).groupby("sector", observed=True).agg(
        n=("obs", "size"), qs_ref=("qs_ref", "mean"), qs_cand=("qs_cand", "mean"),
        bias_ref=("ref_q0.5", lambda x: (D.loc[x.index, "obs"] - x).mean()),
        bias_cand=("cand_q0.5", lambda x: (D.loc[x.index, "obs"] - x).mean()))
    S["gain"] = S.qs_ref - S.qs_cand
    R.round(4).to_csv(os.path.join(out_dir, "paired.csv"))
    S.round(3).to_csv(os.path.join(out_dir, "by_sector.csv"))
    mf.write_manifest(os.path.join(out_dir, "manifest.json"), experiment="wind direction covariates", forecast_date=fd,
                      weeks=args.weeks, git=mf.git_info(), config=cfg, data_sha256=mf.data_hashes(cfg["dir_data"]),
                      versions=mf.versions(), runtime_s=time.time() - t_start)
    pd.set_option("display.width", 160)
    print("\n==== Paired comparison (gain > 0 favours the wind-direction model) ====")
    print(R.round(4).to_string())
    print("\n==== Diagnostic: by ECMWF forecast direction sector ====")
    print(S.round(3).to_string())
    msg("Written to %s", out_dir)


if __name__ == "__main__":
    main()
