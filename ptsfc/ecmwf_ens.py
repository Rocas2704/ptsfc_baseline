"""
Course weather benchmark: raw ECMWF IFS 0.25 deg ensemble (51 members) at Frankfurt Airport.

What the course does (Intro_PTSFC, "Weather: Forecast data"):
    * download the ECMWF IFS 0.25 deg ensemble from the Open-Meteo Ensemble API on Wednesday afternoon,
    * latest run available then (usually Wednesday 06 UTC),
    * the 51 members -> the five quantiles with R's quantile() (type 7 = linear interpolation,
      identical to numpy's default method="linear"); no correction of any kind.

Open-Meteo keeps the individual members of an ensemble only for the most recent runs (~3 days) and the
Ensemble API always serves the LATEST run. So the exact benchmark cannot be rebuilt afterwards: it has
to be archived on the Wednesday itself. That is what archive_members() does (called by
`run_pipeline.py --final` and by `python archive_ecmwf_ens.py`). The archive is small and tracked in
git: benchmarks/ecmwf_ens/<YYYY-MM-DD>.csv (+ .json with the request and the download time).

For the BACKTEST only an approximation exists: the ensemble mean and spread, which Open-Meteo keeps
longer. approx_quantiles() turns them into normal quantiles; see load_ens_mean_spread(). It is labelled
"ecmwf_ens_approx" and must not be read as the exact course benchmark.

Verified with research/check_ens_mean_archive.py (run 2026-12-08, Frankfurt Airport, from 2026-03-01):
  * Previous Runs API, model "ecmwf_ifs025_ensemble_mean": <var>, <var>_spread and their
    _previous_day1..3 columns are served. Mean d0..d3: 100 % from 2026-03-01. Spread d1..d3: ~92-93 %,
    from about 2026-03-21..23 (before that the backtest row is simply missing).
  * "ecmwf_ifs025_ensemble" (members) has 0 % in the Previous Runs API; "ecmwf_ifs_ensemble_mean" is
    not a valid model id; the Ensemble API accepts start_date only ~3 months back (no lead-day columns).
Lead day: the targets (Thursday 00 UTC + 36..68 h) are Friday 12-20 UTC (_previous_day2, lead 54-62 h from
the Wednesday 06 UTC run) and Saturday 12-20 UTC (_previous_day3, 78-86 h) - the same lead_day() as the
deterministic NWP (models.lead_day). d0 (latest run) is only a live fallback, never used in the backtest.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.special import ndtri

from config import HORIZONS, QCOLS, QUANTILES
from .utils import msg

DAY, H = pd.Timedelta(days=1), pd.Timedelta(hours=1)
VARS = (("temperature", "temperature_2m"), ("wind", "wind_speed_10m"))


# ============================================================ TARGET TIMES ==
def target_times(fd):
    """UTC target times of the weather targets: Thursday 00 UTC + horizon (36 h = Friday 12 UTC)."""
    base = (pd.Timestamp(fd).normalize() + DAY).tz_localize("UTC")
    return {h: base + h * H for h in HORIZONS}


# ================================================================ QUANTILES ==
def course_quantiles(members, taus=QUANTILES):
    """The course's rule: empirical quantiles of the members, R type 7 (= numpy 'linear')."""
    m = np.asarray(members, float)
    m = m[np.isfinite(m)]
    if m.size == 0:
        return np.full(len(taus), np.nan)
    return np.quantile(m, taus, method="linear")


def approx_quantiles(mean, sd, var, taus=QUANTILES):
    """Backtest approximation of the benchmark from ensemble mean + spread: normal quantiles."""
    q = mean + sd * ndtri(np.asarray(taus))
    return np.clip(q, 0, None) if var == "wind" else q


# ================================================================ DOWNLOAD ==
def parse_members(js, var):
    """
    Member matrix (time x members) of one variable from an Ensemble API response.
    Open-Meteo names the control run "<var>" and the perturbed members "<var>_member01".."_member50";
    with several models a model suffix can follow. Columns are returned as m00 (control) .. m50.
    """
    h = js["hourly"]
    idx = pd.DatetimeIndex(pd.to_datetime(h["time"], format="%Y-%m-%dT%H:%M")).tz_localize("UTC")
    cols = {}
    for k, vals in h.items():
        if k == "time" or not (k == var or k.startswith(var + "_")):
            continue
        rest = k[len(var):].lstrip("_")
        if rest.startswith("member"):                     # perturbed member (optionally + model suffix)
            digits = rest[len("member"):].split("_")[0]
            if not digits.isdigit():
                continue
            name = f"m{int(digits):02d}"
        elif rest == "" or rest.startswith("ecmwf"):      # control run (optionally with a model suffix)
            name = "m00"
        else:                                             # e.g. temperature_2m_spread: not a member
            continue
        cols[name] = np.array([np.nan if v is None else v for v in vals], float)
    if not cols:
        raise RuntimeError(f"no ensemble members for {var} in the response")
    return pd.DataFrame(dict(sorted(cols.items())), index=idx)


def fetch_members(cfg, fd):
    """Download the latest ECMWF-ENS run (all members) for the station; dict var -> DataFrame."""
    from .data_nwp import _get   # local import: keeps this module importable without requests for tests

    fd = pd.Timestamp(fd).normalize()
    params = dict(latitude=f"{cfg['station_lat']:.4f}", longitude=f"{cfg['station_lon']:.4f}",
                  hourly=",".join(v for _, v in VARS), models=cfg["ens_bench_model"],
                  wind_speed_unit="ms", timezone="GMT",
                  start_date=f"{fd + DAY:%Y-%m-%d}", end_date=f"{fd + 4 * DAY:%Y-%m-%d}")
    js = _get(cfg["ens_bench_url"], params)
    return {name: parse_members(js, var) for name, var in VARS}, params


# ================================================================= ARCHIVE ==
def archive_path(cfg, fd):
    return os.path.join(cfg["dir_ens_bench"], f"{pd.Timestamp(fd):%Y-%m-%d}.csv")


def benchmark_table(M, fd):
    """Long table target x horizon with the 51 members, the course quantiles and the member mean/sd."""
    rows = []
    for name, D in M.items():
        for h, T in target_times(fd).items():
            x = D.reindex([T]).iloc[0].to_numpy(float) if T in D.index else np.full(D.shape[1], np.nan)
            q = course_quantiles(x)
            rows.append(dict(target=name, horizon=h, target_time=f"{T:%Y-%m-%d %H:%M} UTC",
                             n_members=int(np.isfinite(x).sum()), ens_mean=np.nanmean(x) if np.isfinite(x).any() else np.nan,
                             ens_sd=np.nanstd(x, ddof=1) if np.isfinite(x).sum() > 1 else np.nan,
                             **dict(zip(QCOLS, q)), **{c: v for c, v in zip(D.columns, x)}))
    return pd.DataFrame(rows)


def archive_members(cfg, fd, force=False, early_ok=False):
    """
    Download and store the benchmark for forecast date fd. Returns the path, or None on failure
    (never raises: the submission must not depend on it). Refuses to overwrite an existing archive
    unless force=True, because a later download would be a LATER run than the one the course used.
    Before cfg["ens_bench_earliest_utc"] on the Wednesday it does nothing (early_ok=True overrides):
    the Wednesday 06 UTC run, which the course uses, is not out yet in the morning.
    """
    path = archive_path(cfg, fd)
    if os.path.exists(path) and not force:
        msg("ECMWF-ENS benchmark for %s already archived (%s) - kept", pd.Timestamp(fd).date(), path)
        return path
    now = pd.Timestamp.now(tz="UTC")
    earliest = cfg.get("ens_bench_earliest_utc", 12)
    if not early_ok and now.tz_convert(None).normalize() == pd.Timestamp(fd).normalize() and now.hour < earliest:
        msg("ECMWF-ENS benchmark not archived yet: before %02d UTC the Wednesday 06 UTC run (used by the course) "
            "is not available -> run `python archive_ecmwf_ens.py` this afternoon", earliest)
        return None
    if now.tz_convert(None).normalize() != pd.Timestamp(fd).normalize():
        msg("WARNING: ECMWF-ENS benchmark for %s downloaded on %s: the Ensemble API serves the LATEST run, "
            "so this is NOT the run the course used", pd.Timestamp(fd).date(), now.date())
    try:
        M, params = fetch_members(cfg, fd)
    except Exception as e:  # noqa: BLE001
        msg("WARNING: ECMWF-ENS benchmark could not be downloaded (%s)", e)
        return None
    tab = benchmark_table(M, fd)
    if tab["n_members"].min() < cfg.get("ens_bench_min_members", 40):
        msg("WARNING: ECMWF-ENS benchmark has only %d members at some target time", tab["n_members"].min())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tab.round(3).to_csv(path, index=False)
    meta = dict(forecast_date=f"{pd.Timestamp(fd):%Y-%m-%d}", downloaded_utc=f"{now:%Y-%m-%d %H:%M:%S}",
                url=cfg["ens_bench_url"], params=params,
                members=int(tab["n_members"].max()),
                note="Ensemble API = latest run at download time; the course downloads on Wednesday afternoon "
                     "(usually the 06 UTC run). Quantiles: numpy method='linear' = R quantile() type 7.")
    with open(path.replace(".csv", ".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    msg("ECMWF-ENS benchmark archived: %s (%d members)", path, meta["members"])
    return path


def load_archive(cfg, fd):
    """Archived benchmark rows for fd (target, horizon, q-columns, ens_mean, ens_sd) or None."""
    path = archive_path(cfg, fd)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


# ============================================= BACKTEST APPROXIMATION (mean + spread) ==
def load_ens_mean_spread(cfg, end):
    """
    Ensemble mean and spread of ECMWF-ENS at the station per lead day, from the Previous Runs API
    (model cfg["ens_bench_mean_model"] = ecmwf_ifs025_ensemble_mean, variables <var> and <var>_spread,
    lead days _previous_day1..L). Columns "<name>_mean_d<k>" / "<name>_sd_d<k>". Downloads start at
    cfg["ens_bench_mean_start_date"] (the archive starts 2026-03-01). Raises if nothing could be loaded;
    the caller treats that as "not available".
    """
    from .data_nwp import fetch_point

    # Only d1..nwp_max_lead_day (=3) are read (approx_forecast / ens_log_sd use lead_day(): Fri 2, Sat 3);
    # _previous_day4 is neither needed nor verified, so it is not requested.
    L, parts = cfg["nwp_max_lead_day"], []
    for name, var in VARS:
        for suffix, v in (("mean", var), ("sd", f"{var}_spread")):
            d = fetch_point(cfg, "station", cfg["station_lat"], cfg["station_lon"], v, end,
                            model=cfg["ens_bench_mean_model"], max_lead=L, url=cfg.get("ens_bench_mean_url"),
                            start_date=cfg.get("ens_bench_mean_start_date"))
            parts.append(d.rename(columns=lambda c, n=name, s=suffix: f"{n}_{s}_{c.split('_')[-1]}"))
    return pd.concat(parts, axis=1).sort_index()


def approx_forecast(A, var, k, T, live=False):
    """Approximate benchmark quantiles for target time T at lead day k from the mean/spread table A."""
    if A is None:
        return None
    mc, sc = f"{var}_mean_d{k}", f"{var}_sd_d{k}"
    if mc not in A or sc not in A:
        return None
    mean, sd = A[mc].get(T, np.nan), A[sc].get(T, np.nan)
    if live and (np.isnan(mean) or np.isnan(sd)):
        mean = A.get(f"{var}_mean_d0", pd.Series(dtype=float)).get(T, np.nan)
        sd = A.get(f"{var}_sd_d0", pd.Series(dtype=float)).get(T, np.nan)
    if not (np.isfinite(mean) and np.isfinite(sd)):
        return None
    return approx_quantiles(mean, max(sd, 0.0), var)
