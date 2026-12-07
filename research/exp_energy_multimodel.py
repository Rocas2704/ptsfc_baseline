"""
Pre-registered experiment (docs/DECISIONS.md): multi-model weather regressors for the energy model.

    python research/exp_energy_multimodel.py [--weeks 52] [--offline]

Reference = current main (v6, ECMWF IFS only). Candidate = equal-weight mean of ECMWF IFS and every
model of cfg["ens_models"] whose energy archive covers >= 90 % of the hours 2024-01-01..2026-12-06
for every feature at lead days 2 and 3 (inclusion rule from the pre-registration, checked here).
Primary evaluation set: target days that are not holidays; all days are reported as secondary.
Output: runs/experiments/energy_multimodel/ (coverage.csv, cases.csv, paired.csv, manifest.json).
"""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]

import argparse  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import CFG, HORIZONS, QCOLS  # noqa: E402
from exp_energy_nwp_delta import paired  # noqa: E402
from ptsfc import manifest as mf  # noqa: E402
from ptsfc.data_energy import load_energy_data  # noqa: E402
from ptsfc.data_nwp import load_energy_nwp  # noqa: E402
from ptsfc.models import forecast_energy  # noqa: E402
from ptsfc.utils import is_special_day, mean_qs, msg, resolve_forecast_date  # noqa: E402

TARGETS_E = ("res_demand", "demand")
COVER_FROM, COVER_TO, COVER_MIN = "2024-01-01", "2026-12-06", 0.90
FEATS = ("wind_power", "solar", "temp")       # hdd is derived from temp


def model_q(rows):
    r = next(r for r in rows if r["model"] == "model")
    return r, np.array([r[c] for c in QCOLS], float)


def coverage(cfg, model, end):
    try:
        E = load_energy_nwp(dict(cfg, offline=True, energy_nwp_models=[model, model]), end)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    E = E.loc[COVER_FROM:COVER_TO]
    return {f"{f}_d{k}": E[f"{f}_d{k}"].notna().mean() if f"{f}_d{k}" in E else 0.0 for f in FEATS for k in (2, 3)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weeks", type=int, default=CFG["backtest_weeks"])
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    os.chdir(mf.ROOT)
    cfg = dict(CFG, offline=args.offline or CFG["offline"])
    fd = resolve_forecast_date(cfg)
    end = max(pd.Timestamp.today().normalize(), fd) + pd.Timedelta(days=5)
    out_dir = os.path.join(cfg["dir_output"], "experiments", "energy_multimodel")
    os.makedirs(out_dir, exist_ok=True)

    # inclusion rule (pre-registered)
    cov = {m: coverage(cfg, m, end) for m in cfg["ens_models"]}
    C = pd.DataFrame(cov).T
    C.round(3).to_csv(os.path.join(out_dir, "coverage.csv"))
    num = C.drop(columns=["error"], errors="ignore").astype(float)
    models = [m for m in num.index if (num.loc[m] >= COVER_MIN).all()]
    if cfg["nwp_model"] not in models:
        models = [cfg["nwp_model"]] + models
    print("Coverage of the energy archive per model:\n", C.round(3).to_string())
    msg("Models in the candidate mean: %s", models)

    ED = load_energy_data(cfg)
    Ne_ref = load_energy_nwp(dict(cfg, offline=True), end)
    Ne_cand = load_energy_nwp(dict(cfg, offline=True, energy_nwp_models=models), end)

    origins = [fd - pd.Timedelta(weeks=k) for k in range(args.weeks, 0, -1)]
    rows, t_start = [], time.time()
    for o in origins:
        for col in TARGETS_E:
            for h in HORIZONS:
                r, q_ref = model_q(forecast_energy(ED, col, o, h, cfg, Ne_ref))
                _, q_cand = model_q(forecast_energy(ED, col, o, h, cfg, Ne_cand))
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
    day = pd.DatetimeIndex(pd.to_datetime(D.target_time.str[:10]))
    D["holiday"] = is_special_day(day)
    D.to_csv(os.path.join(out_dir, "cases.csv"), index=False)

    block, nb = max(1, cfg["bootstrap_block_days"] // 7), cfg["bootstrap_n"]
    mid = origins[len(origins) // 2]
    summer = pd.Series(day.month.isin(range(3, 11)), index=D.index)
    res = {}
    for col in TARGETS_E:
        A = D[D.target == col]
        G = A[~A.holiday]                                    # primary set
        res[(col, "PRIMARY no holidays")] = paired(G, block, nb)
        res[(col, "  first half")] = paired(G[G.origin < mid], block, nb)
        res[(col, "  second half")] = paired(G[G.origin >= mid], block, nb)
        res[(col, "  summer (diag)")] = paired(G[summer[G.index]], block, nb)
        res[(col, "  winter (diag)")] = paired(G[~summer[G.index]], block, nb)
        for h in HORIZONS:
            res[(col, f"  horizon {h}")] = paired(G[G.horizon == h], block, nb)
        res[(col, "secondary: all days")] = paired(A, block, nb)
    R = pd.DataFrame(res).T
    R.round(4).to_csv(os.path.join(out_dir, "paired.csv"))
    mf.write_manifest(os.path.join(out_dir, "manifest.json"), experiment="energy multimodel", forecast_date=fd,
                      weeks=args.weeks, models=models, git=mf.git_info(), config=cfg,
                      data_sha256=mf.data_hashes(cfg["dir_data"]), versions=mf.versions(),
                      runtime_s=time.time() - t_start)
    pd.set_option("display.width", 250)
    cols = ["n_cases", "QS_ref", "QS_cand", "rel_gain", "ci_lo", "ci_hi", "win_share", "cov50_ref", "cov50_cand",
            "cov95_ref", "cov95_cand", "bias_ref", "bias_cand"]
    print("\n==== Paired comparison (gain > 0 favours the multi-model mean) ====")
    print(R[cols].astype(float).round(3).to_string())
    msg("Written to %s", out_dir)


if __name__ == "__main__":
    main()
