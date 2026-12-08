"""
Out-of-sample evaluation of the files we actually submitted.

The backtest tells us how a model WOULD have done; this module scores what we DID submit, against
the realised observations, once they are available. It is the only evaluation that is free of
model-selection bias, so it is the record the team should report.

Observations and the references come from the same code as the models (forecast_all with NWP switched
off), so target times are defined exactly as in the submission. Two references per row:

    ref_*  = the COURSE benchmark, i.e. what the weekly course report compares against
             demand / res_demand  -> last 20 same-weekday/hour values (computed here)
             temperature / wind   -> raw ECMWF-ENS, 51 members, quantile type 7, from the archive
                                     benchmarks/ecmwf_ens/<date>.csv (ptsfc/ecmwf_ens.py). Weeks without an
                                     archive have no course reference for weather (skill = NaN).
    clim_* = seasonal climatology for weather (our old reference; much weaker than the course benchmark)

skill = 1 - QS/QS_ref is computed on the rows where the reference exists (paired), like the course.
"""
import os

import numpy as np
import pandas as pd

from config import QCOLS, TARGETS
from .ecmwf_ens import load_archive
from .models import forecast_all
from .utils import mean_qs

SUB_COLS = ["forecast_date", "target", "horizon"] + QCOLS
ENERGY_REF = "benchmark"
WEATHER = ("temperature", "wind")
REF_COLS = [f"ref_{q}" for q in QCOLS]
CLIM_COLS = [f"clim_{q}" for q in QCOLS]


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
    """
    Observation, course reference (ref_*) and climatology (clim_*, weather only) for one forecast date
    (rows: target x horizon). ref_source says where the course reference came from.
    """
    R = forecast_all(ED, W, cfg, fd, NWP={}, live=False)
    keep = ["target", "horizon", "target_time", "obs"]
    energy = R[(~R.target.isin(WEATHER)) & (R.model == ENERGY_REF)][keep + QCOLS].rename(columns=dict(zip(QCOLS, REF_COLS)))
    energy["ref_source"] = "course energy benchmark"
    weather = R[R.target.isin(WEATHER) & (R.model == "climatology")][keep + QCOLS].rename(columns=dict(zip(QCOLS, CLIM_COLS)))
    A = load_archive(cfg, fd)
    if A is not None:
        weather = weather.merge(A[["target", "horizon"] + QCOLS].rename(columns=dict(zip(QCOLS, REF_COLS))),
                                on=["target", "horizon"], how="left")
        weather["ref_source"] = "ECMWF-ENS archive"
    else:
        for c in REF_COLS:
            weather[c] = np.nan
        weather["ref_source"] = "missing (no ECMWF-ENS archive)"
    return pd.concat([energy, weather], ignore_index=True)


def score_submissions(S, ED, W, cfg):
    """One row per submitted quantile set with QS of the submission and of the reference (NaN if not yet observed)."""
    out = []
    for fd, g in S.groupby("forecast_date"):
        R = references(ED, W, cfg, pd.Timestamp(fd).normalize())
        out.append(g.merge(R, on=["target", "horizon"], how="left"))
    if not out:
        return pd.DataFrame()
    D = pd.concat(out, ignore_index=True)
    for c in CLIM_COLS:
        if c not in D:
            D[c] = np.nan
    ok = D["obs"].notna()
    D["qs"], D["qs_ref"], D["qs_clim"] = np.nan, np.nan, np.nan
    if ok.any():
        y = D.loc[ok, "obs"].to_numpy()
        D.loc[ok, "qs"] = mean_qs(D.loc[ok, QCOLS].to_numpy(), y)
        for col, cols in (("qs_ref", REF_COLS), ("qs_clim", CLIM_COLS)):
            Q = D.loc[ok, cols].to_numpy(float)
            has = np.isfinite(Q).all(axis=1)
            v = np.full(len(y), np.nan)
            if has.any():
                v[has] = mean_qs(Q[has], y[has])
            D.loc[ok, col] = v
    D["in50"] = np.where(ok, (D["obs"] >= D["q0.25"]) & (D["obs"] <= D["q0.75"]), np.nan)
    D["in95"] = np.where(ok, (D["obs"] >= D["q0.025"]) & (D["obs"] <= D["q0.975"]), np.nan)
    D["pit_below_median"] = np.where(ok, D["obs"] < D["q0.5"], np.nan)
    return D


def _paired_skill(g, ref):
    """1 - mean(QS) / mean(QS_ref) over the rows that have the reference (paired, as in the course report)."""
    def f(x):
        m = x[ref].notna()
        return 1 - x.loc[m, "qs"].mean() / x.loc[m, ref].mean() if m.any() else np.nan
    return g.apply(f, include_groups=False)


def summarise_scores(D, by=("file", "target")):
    """
    Mean QS, course-reference QS, skill = 1 - QS/QS_ref (> 0 beats the course benchmark; paired rows only),
    skill against climatology (weather), coverage and #observed. n_ref = rows with a course reference.
    """
    if D.empty:
        return pd.DataFrame()
    if "qs_clim" not in D:
        D = D.assign(qs_clim=np.nan)
    g = D[D.obs.notna()].groupby(list(by))
    T = pd.DataFrame({"n": g.size(), "QS": g.qs.mean(), "n_ref": g.qs_ref.count(), "QS_ref": g.qs_ref.mean(),
                      "cov50": g.in50.mean(), "cov95": g.in95.mean()})
    T["skill"] = _paired_skill(g, "qs_ref")
    T["skill_clim"] = _paired_skill(g, "qs_clim")
    pending = D[D.obs.isna()].groupby(list(by)).size().rename("pending")
    T = T.join(pending, how="outer").fillna({"pending": 0, "n": 0}).round(3).reset_index()
    if "target" in by:
        T = T.sort_values([c for c in by if c != "target"] + ["target"],
                          key=lambda s: s.map(TARGETS.index) if s.name == "target" else s)
    return T.reset_index(drop=True)
