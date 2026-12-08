"""
Re-score all stored energy experiments with the evaluation rule of 2026-12-08 (docs/DECISIONS.md):
primary set = target days that are not holidays and not in 23.12.-06.01.; acceptance per target =
gain > 0 with CI lower bound > 0, 95 % coverage not worse by > 3 pp, gain > 0 in both halves, and
winter (Dec-Feb, primary set) not significantly worse (CI upper bound > 0). No refit: uses cases.csv.

    python research/rescore_energy.py
Output: runs/experiments/rescore_2026-12-08.csv
"""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]

import os  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import CFG  # noqa: E402
from ptsfc import manifest as mf  # noqa: E402
from ptsfc.utils import block_bootstrap_ci, is_special_day  # noqa: E402

BASE = os.path.join("runs", "experiments")
# (label, folder, candidate column prefix, reference prefix, decision before)
EXPERIMENTS = [
    ("delta vs v5", "energy_nwp_delta", "cand", "ref", "rejected"),
    ("solar_trend (v6) vs v5", "energy_solar_trend", "cand", "ref", "res_demand accepted, demand rejected"),
    ("QR res_demand vs v5", "qr_res_demand", "cand", "ref", "rejected"),
    ("hetero vs v6", "energy_calibration", "hetero", "ref", "rejected"),
    ("aci vs v6", "energy_calibration", "aci", "ref", "rejected"),
    ("hetero+aci vs v6", "energy_calibration", "hetero+aci", "ref", "rejected"),
    ("multimodel vs v6", "energy_multimodel", "cand", "ref", "rejected"),
]


def stats(G, a, b, block, nb):
    """Paired comparison of prefix a (reference) and b (candidate), one mean per origin."""
    if len(G) == 0:
        return dict(n_origins=0)
    P = G.groupby("origin")[[f"qs_{a}", f"qs_{b}"]].mean().sort_index()
    d = (P[f"qs_{a}"] - P[f"qs_{b}"]).to_numpy()
    lo, hi = block_bootstrap_ci(d, block, nb)
    return dict(n_origins=len(d), n_cases=len(G), QS_ref=P[f"qs_{a}"].mean(), QS_cand=P[f"qs_{b}"].mean(),
                gain=d.mean(), rel_gain=d.mean() / P[f"qs_{a}"].mean(), ci_lo=lo, ci_hi=hi,
                cov95_ref=G[f"in95_{a}"].mean(), cov95_cand=G[f"in95_{b}"].mean())


def main():
    os.chdir(mf.ROOT)
    block, nb = max(1, CFG["bootstrap_block_days"] // 7), CFG["bootstrap_n"]
    out = []
    for label, folder, b, a, before in EXPERIMENTS:
        D = pd.read_csv(os.path.join(BASE, folder, "cases.csv"))
        if "target" not in D:
            D["target"] = "res_demand"
        for c in (f"in95_{a}", f"in95_{b}"):
            D[c] = D[c].astype(str).str.lower().eq("true") if D[c].dtype == object else D[c].astype(bool)
        day = pd.DatetimeIndex(pd.to_datetime(D.target_time.str[:10]))
        xmas = ((day.month == 12) & (day.day >= 23)) | ((day.month == 1) & (day.day <= 6))
        D["primary"] = ~(is_special_day(day) | xmas)
        D["winter"] = day.month.isin([12, 1, 2])
        origins = sorted(D.origin.unique())
        mid = origins[len(origins) // 2]
        for col in sorted(D.target.unique(), reverse=True):
            A = D[D.target == col]
            G = A[A.primary]
            s_all = stats(A, a, b, block, nb)
            s = stats(G, a, b, block, nb)
            h1 = stats(G[G.origin < mid], a, b, block, nb)
            h2 = stats(G[G.origin >= mid], a, b, block, nb)
            w = stats(G[G.winter], a, b, block, nb)
            checks = dict(ci=s["ci_lo"] > 0 and s["gain"] > 0,
                          coverage=s["cov95_cand"] >= s["cov95_ref"] - 0.03,
                          halves=h1["gain"] > 0 and h2["gain"] > 0,
                          winter=w.get("n_origins", 0) == 0 or w["ci_hi"] > 0)
            out.append(dict(experiment=label, target=col, before=before,
                            all_rel_gain=s_all["rel_gain"], all_ci_lo=s_all["ci_lo"],
                            n_cases=s["n_cases"], QS_ref=s["QS_ref"], QS_cand=s["QS_cand"], rel_gain=s["rel_gain"],
                            ci_lo=s["ci_lo"], ci_hi=s["ci_hi"], cov95_ref=s["cov95_ref"], cov95_cand=s["cov95_cand"],
                            half1=h1["rel_gain"], half2=h2["rel_gain"], winter_n=w.get("n_cases", 0),
                            winter_rel_gain=w.get("rel_gain", np.nan), winter_ci_lo=w.get("ci_lo", np.nan),
                            winter_ci_hi=w.get("ci_hi", np.nan), **{f"ok_{k}": v for k, v in checks.items()},
                            NEW_DECISION="accept" if all(checks.values()) else "reject"))
    R = pd.DataFrame(out)
    R.to_csv(os.path.join(BASE, "rescore_2026-12-08.csv"), index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    show = ["experiment", "target", "before", "all_rel_gain", "n_cases", "QS_ref", "QS_cand", "rel_gain", "ci_lo",
            "ci_hi", "cov95_ref", "cov95_cand", "half1", "half2", "winter_n", "winter_rel_gain", "winter_ci_lo",
            "winter_ci_hi", "NEW_DECISION"]
    print(R[show].round(3).to_string(index=False))
    print(R[["experiment", "target"] + [c for c in R if c.startswith("ok_")]].to_string(index=False))


if __name__ == "__main__":
    main()
