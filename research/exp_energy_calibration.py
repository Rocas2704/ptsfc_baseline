"""
Pre-registered experiment (docs/DECISIONS.md): calibration of the energy intervals.

    python research/exp_energy_calibration.py [--weeks 52] [--warmup 26] [--offline]

Reference = current main (v6). Candidates:
  hetero      residual size depends on season + one weather forecast (cfg["energy_hetero_scale"])
  aci         adaptive conformal quantile levels (Gibbs & Candes 2021), gamma = 0.01, per target
  hetero+aci  both
ACI only uses cases observed before the forecast Wednesday (all horizons of earlier origins) and is
warmed up on the `--warmup` Wednesdays before the evaluation window (not scored).
Output: runs/experiments/energy_calibration/ (cases.csv, paired.csv, hits.csv, manifest.json).
"""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]

import argparse  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import CFG, HORIZONS, QCOLS, QUANTILES  # noqa: E402
from exp_energy_nwp_delta import paired  # noqa: E402
from ptsfc import manifest as mf  # noqa: E402
from ptsfc.data_energy import load_energy_data  # noqa: E402
from ptsfc.data_nwp import load_nwp  # noqa: E402
from ptsfc.models import forecast_energy  # noqa: E402
from ptsfc.utils import block_bootstrap_ci, mean_qs, msg, resolve_forecast_date  # noqa: E402

TARGETS_E = ("res_demand", "demand")
GAMMA, TAU_MIN, TAU_MAX = 0.01, 0.005, 0.995
HETERO = dict(res_demand="wind_power", demand="hdd")
TAU_NOM = np.array(QUANTILES, float)


def model_q(rows):
    r = next(r for r in rows if r["model"] == "model")
    return r, np.array([r[c] for c in QCOLS], float)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weeks", type=int, default=CFG["backtest_weeks"])
    p.add_argument("--warmup", type=int, default=26)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    os.chdir(mf.ROOT)
    cfg = dict(CFG, offline=args.offline or CFG["offline"])
    cfgs = {"ref": dict(cfg, energy_hetero_scale=None), "hetero": dict(cfg, energy_hetero_scale=HETERO)}

    fd = resolve_forecast_date(cfg)
    ED = load_energy_data(cfg)
    Ne = load_nwp(cfg, fd).get("energy")
    if Ne is None:
        raise SystemExit("energy NWP unavailable (run once without --offline)")
    out_dir = os.path.join(cfg["dir_output"], "experiments", "energy_calibration")
    os.makedirs(out_dir, exist_ok=True)

    n_all = args.weeks + args.warmup
    origins = [fd - pd.Timedelta(weeks=k) for k in range(n_all, 0, -1)]
    eval_start = origins[args.warmup]
    # ACI state: per base model and target, the current quantile levels
    tau = {(b, c): TAU_NOM.copy() for b in cfgs for c in TARGETS_E}
    rows, t_start = [], time.time()
    for o in origins:
        for col in TARGETS_E:
            for h in HORIZONS:
                rec, ok = {}, True
                for b, bcfg in cfgs.items():
                    r, q = model_q(forecast_energy(ED, col, o, h, bcfg, Ne))
                    _, qa = model_q(forecast_energy(ED, col, o, h, bcfg, Ne, taus=tau[(b, col)]))
                    rec[b], rec[b + "+aci" if b == "hetero" else "aci"] = q, qa
                    ok &= not (np.isnan(q).any() or np.isnan(qa).any())
                if not ok or np.isnan(r["obs"]):
                    continue
                rows.append(dict(origin=o, target=col, horizon=h, target_time=r["target_time"], obs=r["obs"],
                                 **{f"{v}_{c}": x for v, q in rec.items() for c, x in zip(QCOLS, q)}))
        # after the Wednesday: this origin's outcomes become known before the next one -> ACI update
        for col in TARGETS_E:
            done = [x for x in rows if x["origin"] == o and x["target"] == col]
            for b, name in (("ref", "aci"), ("hetero", "hetero+aci")):
                for x in done:
                    below = np.array([x["obs"] < x[f"{name}_{c}"] for c in QCOLS], float)
                    tau[(b, col)] = np.clip(tau[(b, col)] + GAMMA * (TAU_NOM - below), TAU_MIN, TAU_MAX)
        msg("%s done, tau res_demand aci = %s", o.date(), np.round(tau[("ref", "res_demand")], 3))

    D = pd.DataFrame(rows)
    D = D[D.origin >= eval_start].reset_index(drop=True)
    variants = ("ref", "hetero", "aci", "hetero+aci")
    for v in variants:
        Q = D[[f"{v}_{c}" for c in QCOLS]].to_numpy()
        D[f"qs_{v}"] = mean_qs(Q, D.obs.to_numpy())
        D[f"in50_{v}"] = (D.obs >= Q[:, 1]) & (D.obs <= Q[:, 3])
        D[f"in95_{v}"] = (D.obs >= Q[:, 0]) & (D.obs <= Q[:, 4])
        D[f"w95_{v}"] = Q[:, 4] - Q[:, 0]
    D.to_csv(os.path.join(out_dir, "cases.csv"), index=False)

    block, nb = max(1, cfg["bootstrap_block_days"] // 7), cfg["bootstrap_n"]
    eval_origins = sorted(D.origin.unique())
    mid = eval_origins[len(eval_origins) // 2]
    summer = pd.to_datetime(D.target_time.str[:10]).dt.month.between(3, 10)

    def pair(G, a, b):   # paired() expects ref/cand column names
        H = pd.DataFrame({"origin": G.origin, "obs": G.obs, "ref_q0.5": G[f"{a}_q0.5"], "cand_q0.5": G[f"{b}_q0.5"],
                          **{f"{m}_{s}": G[f"{m}_{v}"] for s, v in (("ref", a), ("cand", b))
                             for m in ("qs", "in50", "in95")}})
        out = paired(H, block, nb)
        out["w95_ref"], out["w95_cand"] = G[f"w95_{a}"].mean(), G[f"w95_{b}"].mean()
        return out

    res = {}
    comparisons = [("ref", c) for c in variants[1:]] + [("hetero", "aci"), ("hetero", "hetero+aci")]
    for col in TARGETS_E:
        G = D[D.target == col]
        for a, b in comparisons:
            key = f"{b} vs {a}"
            res[(col, key, "all")] = pair(G, a, b)
            if a == "ref":
                res[(col, key, "first half")] = pair(G[G.origin < mid], a, b)
                res[(col, key, "second half")] = pair(G[G.origin >= mid], a, b)
                res[(col, key, "winter (diag)")] = pair(G[~summer[G.index]], a, b)
                res[(col, key, "summer (diag)")] = pair(G[summer[G.index]], a, b)
    R = pd.DataFrame(res).T
    R.index.names = ["target", "comparison", "subset"]
    R.round(4).to_csv(os.path.join(out_dir, "paired.csv"))

    # quantile hit rates (share of obs below each quantile) per target and variant
    hits = []
    for col in TARGETS_E:
        G = D[D.target == col]
        for v in variants:
            hits.append(dict(target=col, variant=v, **{c: (G.obs < G[f"{v}_{c}"]).mean() for c in QCOLS}))
    pd.DataFrame(hits).round(3).to_csv(os.path.join(out_dir, "hits.csv"), index=False)

    mf.write_manifest(os.path.join(out_dir, "manifest.json"), experiment="energy calibration", forecast_date=fd,
                      weeks=args.weeks, warmup=args.warmup, gamma=GAMMA, hetero=HETERO, git=mf.git_info(),
                      config=cfg, data_sha256=mf.data_hashes(cfg["dir_data"]), versions=mf.versions(),
                      runtime_s=time.time() - t_start)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols = ["n_origins", "QS_ref", "QS_cand", "rel_gain", "ci_lo", "ci_hi", "cov50_ref", "cov50_cand",
            "cov95_ref", "cov95_cand", "w95_ref", "w95_cand"]
    print("\n==== Paired comparison (gain > 0 favours the candidate) ====")
    print(R[cols].astype(float).round(3).to_string())
    print("\n==== Share of observations below each quantile ====")
    print(pd.DataFrame(hits).round(3).to_string(index=False))
    msg("Written to %s", out_dir)


if __name__ == "__main__":
    main()
