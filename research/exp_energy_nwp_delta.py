"""
Pre-registered experiment (docs/DECISIONS.md): energy weather regressors as change against the lag day.

    python research/exp_energy_nwp_delta.py [--candidate delta|solar_trend] [--weeks 52] [--offline]

Reference  = current energy model (energy_nwp_delta=False -> identical to main)
Candidate  = delta:       every ECMWF regressor x(target) replaced by x(target) - x(last complete day,
                          same hour, lead 0)
             solar_trend: extra regressor solar x (t - t_target) in years (PV build-out)
The last N Wednesdays before the next forecast Wednesday, six horizons, demand and res_demand, exactly
models.forecast_energy (no look-ahead). Only cases where both variants exist are compared (paired).
Output: runs/experiments/energy_<candidate>/.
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
from ptsfc.models import forecast_energy  # noqa: E402
from ptsfc.utils import block_bootstrap_ci, mean_qs, msg, resolve_forecast_date  # noqa: E402

TARGETS_E = ("res_demand", "demand")


def paired(D, block_days, n_boot):
    P = D.groupby("origin")[["qs_ref", "qs_cand"]].mean().sort_index()
    d = (P.qs_ref - P.qs_cand).to_numpy()
    lo, hi = block_bootstrap_ci(d, block_days, n_boot)
    return dict(n_origins=len(d), n_cases=len(D), QS_ref=P.qs_ref.mean(), QS_cand=P.qs_cand.mean(),
                gain=d.mean(), rel_gain=d.mean() / P.qs_ref.mean(), ci_lo=lo, ci_hi=hi, win_share=np.mean(d > 0),
                cov50_ref=D.in50_ref.mean(), cov50_cand=D.in50_cand.mean(),
                cov95_ref=D.in95_ref.mean(), cov95_cand=D.in95_cand.mean(),
                bias_ref=(D.obs - D["ref_q0.5"]).mean(), bias_cand=(D.obs - D["cand_q0.5"]).mean())


def model_row(rows):
    r = next(r for r in rows if r["model"] == "model")
    return r, np.array([r[c] for c in QCOLS])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", choices=["delta", "solar_trend"], default="delta")
    p.add_argument("--weeks", type=int, default=CFG["backtest_weeks"])
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    os.chdir(mf.ROOT)
    cfg = dict(CFG, offline=args.offline or CFG["offline"])
    ref_cfg = dict(cfg, energy_nwp_delta=False, energy_solar_trend=False)
    flag = {"delta": "energy_nwp_delta", "solar_trend": "energy_solar_trend"}[args.candidate]
    cand_cfg = dict(ref_cfg, **{flag: True})

    fd = resolve_forecast_date(cfg)
    ED = load_energy_data(cfg)
    Ne = load_nwp(cfg, fd).get("energy")
    if Ne is None:
        raise SystemExit("energy NWP unavailable (run once without --offline)")
    out_dir = os.path.join(cfg["dir_output"], "experiments", f"energy_{args.candidate}")
    os.makedirs(out_dir, exist_ok=True)

    origins = [fd - pd.Timedelta(weeks=k) for k in range(args.weeks, 0, -1)]
    rows, t_start = [], time.time()
    for o in origins:
        for col in TARGETS_E:
            for h in HORIZONS:
                r, q_ref = model_row(forecast_energy(ED, col, o, h, ref_cfg, Ne))
                _, q_cand = model_row(forecast_energy(ED, col, o, h, cand_cfg, Ne))
                if np.isnan(r["obs"]) or np.isnan(q_ref).any() or np.isnan(q_cand).any():
                    continue
                rows.append(dict(origin=o, target=col, horizon=h, target_time=r["target_time"], obs=r["obs"],
                                 **{f"ref_{c}": v for c, v in zip(QCOLS, q_ref)},
                                 **{f"cand_{c}": v for c, v in zip(QCOLS, q_cand)}))
    D = pd.DataFrame(rows)
    for v in ("ref", "cand"):
        Q = D[[f"{v}_{c}" for c in QCOLS]].to_numpy()
        D[f"qs_{v}"] = mean_qs(Q, D.obs.to_numpy())
        D[f"in50_{v}"] = (D.obs >= Q[:, 1]) & (D.obs <= Q[:, 3])
        D[f"in95_{v}"] = (D.obs >= Q[:, 0]) & (D.obs <= Q[:, 4])
    D.to_csv(os.path.join(out_dir, "cases.csv"), index=False)

    block, nb = max(1, cfg["bootstrap_block_days"] // 7), cfg["bootstrap_n"]   # weekly origins: blocks in weeks
    mid = origins[len(origins) // 2]
    summer = pd.to_datetime(D.target_time.str[:10]).dt.month.between(3, 10)
    res = {}
    for col in TARGETS_E:
        G = D[D.target == col]
        res[(col, "all")] = paired(G, block, nb)
        res[(col, "first half")] = paired(G[G.origin < mid], block, nb)
        res[(col, "second half")] = paired(G[G.origin >= mid], block, nb)
        res[(col, "summer (diag)")] = paired(G[summer[G.index]], block, nb)
        res[(col, "winter (diag)")] = paired(G[~summer[G.index]], block, nb)
        for h in HORIZONS:
            res[(col, f"horizon {h}")] = paired(G[G.horizon == h], block, nb)
    R = pd.DataFrame(res).T
    R.round(4).to_csv(os.path.join(out_dir, "paired.csv"))
    mf.write_manifest(os.path.join(out_dir, "manifest.json"), experiment=f"energy {args.candidate}", forecast_date=fd,
                      weeks=args.weeks, git=mf.git_info(), config=cfg, data_sha256=mf.data_hashes(cfg["dir_data"]),
                      versions=mf.versions(), runtime_s=time.time() - t_start)
    pd.set_option("display.width", 220)
    print("\n==== Paired comparison (gain > 0 favours the candidate: %s) ====" % args.candidate)
    print(R.round(4).to_string())
    msg("Written to %s", out_dir)


if __name__ == "__main__":
    main()
