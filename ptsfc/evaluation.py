"""
Out-of-sample evaluation of the files we actually submitted.

The backtest tells us how a model WOULD have done; this module scores what we DID submit, against
the realised observations, once they are available. It is the only evaluation that is free of
model-selection bias, so it is the record the team should report.

Observations and the reference forecasts come from the same code as the models (forecast_all with
NWP switched off), so target times are defined exactly as in the submission:
    demand / res_demand  -> course benchmark (last 20 same-weekday/hour values)
    temperature / wind   -> seasonal climatology (same training window as the lag model)
Both references only use data available on the forecast Wednesday.
"""
import os

import numpy as np
import pandas as pd

from config import QCOLS, TARGETS
from .models import forecast_all
from .utils import mean_qs

SUB_COLS = ["forecast_date", "target", "horizon"] + QCOLS
REFERENCE = {"demand": "benchmark", "res_demand": "benchmark", "temperature": "climatology", "wind": "climatology"}


def read_submissions(base):
    """Every submission CSV in submissions/<date>/ (superseded/ and helper files are skipped)."""
    parts = []
    for date in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        folder = os.path.join(base, date)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if not name.endswith(".csv") or not os.path.isfile(path):
                continue
            head = pd.read_csv(path, nrows=0).columns.tolist()
            if head != SUB_COLS:
                continue
            S = pd.read_csv(path)
            parts.append(S.assign(file=f"{date}/{name}"))
    if not parts:
        return pd.DataFrame(columns=SUB_COLS + ["file"])
    S = pd.concat(parts, ignore_index=True)
    S["forecast_date"] = pd.to_datetime(S["forecast_date"])
    S["horizon"] = S["horizon"].astype(str).str.replace(" hour", "", regex=False).astype(int)
    return S


def references(ED, W, cfg, fd):
    """Observation + reference quantiles for one forecast date (rows: target x horizon)."""
    R = forecast_all(ED, W, cfg, fd, NWP={}, live=False)
    R = R[R.apply(lambda r: r.model == REFERENCE[r.target], axis=1)]
    return R[["target", "horizon", "target_time", "obs"] + QCOLS].rename(columns={q: f"ref_{q}" for q in QCOLS})


def score_submissions(S, ED, W, cfg):
    """One row per submitted quantile set with QS of the submission and of the reference (NaN if not yet observed)."""
    out = []
    for fd, g in S.groupby("forecast_date"):
        R = references(ED, W, cfg, pd.Timestamp(fd).normalize())
        out.append(g.merge(R, on=["target", "horizon"], how="left"))
    if not out:
        return pd.DataFrame()
    D = pd.concat(out, ignore_index=True)
    ok = D["obs"].notna()
    D["qs"] = np.nan
    D["qs_ref"] = np.nan
    if ok.any():
        D.loc[ok, "qs"] = mean_qs(D.loc[ok, QCOLS].to_numpy(), D.loc[ok, "obs"].to_numpy())
        D.loc[ok, "qs_ref"] = mean_qs(D.loc[ok, [f"ref_{q}" for q in QCOLS]].to_numpy(), D.loc[ok, "obs"].to_numpy())
    D["in50"] = np.where(ok, (D["obs"] >= D["q0.25"]) & (D["obs"] <= D["q0.75"]), np.nan)
    D["in95"] = np.where(ok, (D["obs"] >= D["q0.025"]) & (D["obs"] <= D["q0.975"]), np.nan)
    D["pit_below_median"] = np.where(ok, D["obs"] < D["q0.5"], np.nan)
    return D


def summarise_scores(D, by=("file", "target")):
    """Mean QS, reference QS, skill = 1 - QS/QS_ref (> 0 beats the reference), coverage and #observed."""
    if D.empty:
        return pd.DataFrame()
    g = D[D.obs.notna()].groupby(list(by))
    T = pd.DataFrame({"n": g.size(), "QS": g.qs.mean(), "QS_ref": g.qs_ref.mean(),
                      "cov50": g.in50.mean(), "cov95": g.in95.mean()})
    T["skill"] = 1 - T.QS / T.QS_ref
    pending = D[D.obs.isna()].groupby(list(by)).size().rename("pending")
    T = T.join(pending, how="outer").fillna({"pending": 0, "n": 0}).round(3).reset_index()
    if "target" in by:
        T = T.sort_values([c for c in by if c != "target"] + ["target"],
                          key=lambda s: s.map(TARGETS.index) if s.name == "target" else s)
    return T.reset_index(drop=True)
