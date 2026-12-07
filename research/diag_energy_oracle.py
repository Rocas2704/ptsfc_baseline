"""
Diagnostic (not a candidate): how much of the energy error comes from the weather forecast?

    python research/diag_energy_oracle.py [--weeks 52] [--offline]

Runs the current energy model (main) with the ECMWF regressors at lead day 0 / 1 instead of the real
lead (Fri 2, Sat 3) - in training AND for the forecast. Lead 0 is close to the actual weather, so the
QS drop is an upper bound for what a better weather input can bring. Not usable in real time.
"""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]

import argparse  # noqa: E402
import os  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ptsfc.models as M  # noqa: E402
from config import CFG, HORIZONS, QCOLS  # noqa: E402
from ptsfc import manifest as mf  # noqa: E402
from ptsfc.data_energy import load_energy_data  # noqa: E402
from ptsfc.data_nwp import load_nwp  # noqa: E402
from ptsfc.utils import mean_qs, resolve_forecast_date  # noqa: E402

REAL_LEAD = M.lead_day


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weeks", type=int, default=CFG["backtest_weeks"])
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    os.chdir(mf.ROOT)
    cfg = dict(CFG, offline=args.offline or CFG["offline"])
    fd = resolve_forecast_date(cfg)
    ED = load_energy_data(cfg)
    Ne = load_nwp(cfg, fd).get("energy")
    origins = [fd - pd.Timedelta(weeks=k) for k in range(args.weeks, 0, -1)]
    leads = {"real": None, "lead1": 1, "lead0": 0}
    rows = []
    for name, lead in leads.items():
        M.lead_day = REAL_LEAD if lead is None else (lambda fd_, day, cfg_, L=lead: L)
        for o in origins:
            for col in ("res_demand", "demand"):
                for h in HORIZONS:
                    out = M.forecast_energy(ED, col, o, h, cfg, Ne)
                    for r in out:
                        if r["model"] in ("model", "lagonly", "benchmark") and not np.isnan(r["obs"]):
                            rows.append(dict(variant=name if r["model"] == "model" else r["model"], origin=o,
                                             target=col, horizon=h, obs=r["obs"], **{c: r[c] for c in QCOLS}))
    M.lead_day = REAL_LEAD
    D = pd.DataFrame(rows).drop_duplicates(["variant", "origin", "target", "horizon"])
    D["qs"] = mean_qs(D[QCOLS].to_numpy(), D.obs.to_numpy())
    D["ae"] = (D.obs - D["q0.5"]).abs()
    D["below"] = D.obs < D["q0.025"]
    T = D.groupby(["target", "variant"]).agg(n=("qs", "size"), QS=("qs", "mean"), MAE_median=("ae", "mean"),
                                             share_below_q025=("below", "mean")).round(3)
    print(T.to_string())
    out = os.path.join(cfg["dir_output"], "experiments", "energy_oracle")
    os.makedirs(out, exist_ok=True)
    T.to_csv(os.path.join(out, "summary.csv"))


if __name__ == "__main__":
    main()
