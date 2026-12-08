"""
MULTI-MODEL ENSEMBLE for temperature and wind (v3, v4: covariates) - EMOS on several weather centres.

Idea
----
Every weather centre (ECMWF, DWD, NOAA, Meteo-France, UK Met Office, Canada, Japan, ...) runs its
own model. Their errors are partly independent, so a weighted combination is better than any
single model, and the DISAGREEMENT between them says how uncertain the situation is.
We do not copy any model's output: we learn from the past forecast-vs-observation pairs
  (1) how much to trust each source             -> combination weights w_m
  (2) how to correct the common bias            -> a, b (+ g: covariates, v4)
  (3) how the uncertainty grows with the spread -> c, d (+ delta: covariates, v4)
This is EMOS / non-homogeneous Gaussian regression (Gneiting et al. 2005, Mon. Wea. Rev.),
which was originally developed exactly for multi-centre ensembles.

Model (for one target time T, one variable, lead day k = 2 Fri / 3 Sat)
------------------------------------------------------------------------
    members  x_1..x_M = forecasts of the M sources for T, issued k days before
                        (+ the run one day older, k+1, if ens_lagged: "time-lagged ensemble")
    mean     mu    = a + b * sum_m w_m x_m + g' zm
             w = softmax(theta)  -> weights >= 0 that sum to 1 (stable with collinear sources),
                                    ridge penalty on theta shrinks towards equal weights
    spread   sigma^2 = exp(c + delta' zv) + exp(d) * S^2,   S^2 = variance of the members at T
    Y ~ N(mu, sigma^2)   (wind: on the square-root scale, quantiles squared back)

v4 covariates (cfg["ens_covariates"][var] = dict(mean=[...], var=[...]), standardised, ridge ens_cov_ridge):
    recent_err  mean error (obs - mean of the centres' lead-1 forecasts) at the same clock hour over the
                last ens_err_days days observed before the submission -> slowly varying local bias
                (snow cover, soil moisture, inversions the models miss)          [no download]
    temp_fc     multi-model mean temperature forecast for T (lead k)                [no download]
    wind_fc     multi-model mean 10 m wind forecast for T (lead k): calm -> inversions, larger
                temperature errors                                                  [no download]
    obs_lag     last observed same-clock-hour value (persistence; = old ens_obs_lag)
    <name>      any ECMWF station variable listed in ens_cov_download (cloud cover, shortwave
                radiation, dew point), same lead day                                [download]
    wdir_u, wdir_v  unit-vector components of the ECMWF 10 m wind direction (needs "wdir" in
                ens_cov_download): wdir_u = -sin(dir) > 0 for westerly, wdir_v = -cos(dir) > 0 for
                southerly flow. Direction is circular, so the angle itself cannot enter linearly. [download]
    ens_sd      log spread (sd of the 51 members) of the ECMWF ensemble for T, lead k. Wind on the
                square-root scale (delta method: sd / (2 sqrt(mean))). Meant for the variance:
                sigma^2 = exp(c + delta * log sd) + ... ~ sd^delta, i.e. flow-dependent uncertainty from a
                real probabilistic system, not only from the disagreement of deterministic runs. [download]
A covariate that is missing for T is dropped for that forecast (the model still runs without it).

Parameters are estimated by minimising the mean CRPS (closed form for the normal, analytic
gradient -> fast enough for the daily backtest). The CRPS is the integral of the quantile score
over all levels, so this directly targets the competition metric.

Training rows: the same clock hour, last ens_window_days days + the same season (+/- ens_season_days)
in earlier years, observed before the submission time t0 (no look-ahead).
A source is used only if it is available for T and in >= ens_min_coverage of the training rows;
with fewer than ens_min_models sources the model returns None and models.py falls back.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

from config import QUANTILES
from .data_nwp import fetch_point
from .utils import msg

DAY, H = pd.Timedelta(days=1), pd.Timedelta(hours=1)
STATION_VARS = (("temperature", "temperature_2m"), ("wind", "wind_speed_10m"))
SQRT_PI = np.sqrt(np.pi)
# derived covariates: name -> (downloaded ens_cov_download name, transformation)
DERIVED_COV = {"wdir_u": ("wdir", lambda d: -np.sin(np.deg2rad(d))),
               "wdir_v": ("wdir", lambda d: -np.cos(np.deg2rad(d)))}
COV_KEY = "_cov"                                   # E[COV_KEY]: downloaded ECMWF station covariates
BENCH_KEY = "_ensbench"                            # E[BENCH_KEY]: ECMWF-ENS mean/spread (ptsfc/ecmwf_ens.py)


# ===================================================================== DATA ==
def ens_max_lead(cfg):
    return cfg["nwp_max_lead_day"] + (1 if cfg["ens_lagged"] else 0)


def _members_only(E):
    return {n: D for n, D in E.items() if not n.startswith("_")}


def load_station_ensemble(cfg, end):
    """
    dict(temperature=DataFrame, wind=DataFrame); columns "<model>|d<k>" (k = 0..max lead).
    Sources that fail are skipped; raises if fewer than ens_min_models remain.
    v4: E["_cov"] = ECMWF station covariates (cfg["ens_cov_download"]) that are used in ens_covariates,
    columns "<name>_d<k>"; missing if they cannot be downloaded (the covariate is then skipped).
    """
    L = ens_max_lead(cfg)
    out = {n: [] for n, _ in STATION_VARS}
    for model in cfg["ens_models"]:
        for name, var in STATION_VARS:
            try:
                d = fetch_point(cfg, "station", cfg["station_lat"], cfg["station_lon"], var, end, model=model, max_lead=L)
                out[name].append(d.rename(columns=lambda c, m=model: f"{m}|d{c.split('_d')[-1]}"))
            except Exception as e:  # noqa: BLE001
                msg("WARNING: ensemble source %s (%s) skipped (%s)", model, var, e)
    E = {n: pd.concat(v, axis=1).sort_index() for n, v in out.items() if v}
    if not E:
        raise RuntimeError("no ensemble source available")

    # coverage report: share of hours with a lead-day-2 forecast since the start of the archive
    k = min(2, cfg["nwp_max_lead_day"])
    rep = {}
    for n, D in E.items():
        D = D[(D.index >= pd.Timestamp(cfg["nwp_start_date"], tz="UTC")) & (D.index <= pd.Timestamp.now(tz="UTC"))]
        for m in models_in(D):
            c = f"{m}|d{k}"
            if c in D:
                v = D[c]
                rep.setdefault(m, {})[n] = v.notna().mean()
                rep[m]["first"] = v.first_valid_index()
    R = pd.DataFrame(rep).T
    msg("Ensemble sources (coverage of d%d forecasts since %s):\n%s", k, cfg["nwp_start_date"], R.to_string())
    if min(len(models_in(D)) for D in E.values()) < cfg["ens_min_models"]:
        raise RuntimeError(f"fewer than {cfg['ens_min_models']} ensemble sources")

    # v4: downloaded covariates (only the ones that are used)
    used = {c for spec in cfg.get("ens_covariates", {}).values() for c in spec.get("mean", []) + spec.get("var", [])}
    for sp in (cfg.get("ens_compare_cov") or {}).get("variants", {}).values():       # EXPERIMENT (off): extra covariates
        if cfg["ens_compare_cov"].get("vars"):
            used |= {c for spec in sp["cov"].values() for c in spec.get("mean", []) + spec.get("var", [])}
    used |= {DERIVED_COV[c][0] for c in list(used) if c in DERIVED_COV}
    parts = []
    for name, var in cfg.get("ens_cov_download", {}).items():
        if name not in used:
            continue
        try:
            d = fetch_point(cfg, "station", cfg["station_lat"], cfg["station_lon"], var, end, max_lead=L)
            parts.append(d.rename(columns=lambda c, n=name: c.replace("x", n, 1)))
        except Exception as e:  # noqa: BLE001
            msg("WARNING: ensemble covariate %s (%s) unavailable (%s) -> skipped", name, var, e)
    if parts:
        E[COV_KEY] = pd.concat(parts, axis=1).sort_index()
        msg("Ensemble covariates downloaded: %s", sorted({c.rsplit("_d", 1)[0] for c in E[COV_KEY].columns}))

    # ECMWF-ENS mean/spread: backtest approximation of the course benchmark + covariate "ens_sd"
    if cfg.get("ens_bench_approx") or "ens_sd" in used:
        from .ecmwf_ens import load_ens_mean_spread
        try:
            E[BENCH_KEY] = load_ens_mean_spread(cfg, end)
            msg("ECMWF-ENS mean/spread loaded: %s to %s", E[BENCH_KEY].index.min(), E[BENCH_KEY].index.max())
        except Exception as e:  # noqa: BLE001
            msg("WARNING: ECMWF-ENS mean/spread unavailable (%s) -> row ecmwf_ens_approx and covariate ens_sd skipped", e)
    return E


def models_in(D):
    return list(dict.fromkeys(c.split("|")[0] for c in D.columns))


def ens_members(E, var, k, times, cfg, live=False):
    """
    Member matrix (len(times) x M) for lead day k (+ k+1 if ens_lagged), with member names and source names.
    live=True: the main member (lead k) is filled with the latest run where the lead-k value is missing.
    """
    D, times = E[var], pd.DatetimeIndex(times)
    leads = [k, k + 1] if cfg["ens_lagged"] else [k]
    cols, names, srcs = [], [], []
    for m in models_in(D):
        for j, kk in enumerate(leads):
            c = f"{m}|d{kk}"
            if c not in D:
                continue
            v = D[c].reindex(times).to_numpy(float)
            if live and j == 0 and np.isnan(v).any() and f"{m}|d0" in D:
                v = np.where(np.isnan(v), D[f"{m}|d0"].reindex(times).to_numpy(float), v)
            cols.append(v)
            names.append(c)
            srcs.append(m)
    X = np.column_stack(cols) if cols else np.empty((len(times), 0))
    return X, names, np.array(srcs)


# =============================================================== COVARIATES ==
def _mm_mean(E, var, k, times, live=False):
    """Multi-model mean (all centres, lead k only) of variable `var` at `times`."""
    if var not in E:
        return np.full(len(times), np.nan)
    D, times = E[var], pd.DatetimeIndex(times)
    cols = []
    for m in models_in(D):
        c = f"{m}|d{k}"
        if c in D:
            v = D[c].reindex(times).to_numpy(float)
            if live and np.isnan(v).any() and f"{m}|d0" in D:
                v = np.where(np.isnan(v), D[f"{m}|d0"].reindex(times).to_numpy(float), v)
            cols.append(v)
    if not cols:
        return np.full(len(times), np.nan)
    with np.errstate(all="ignore"):
        return np.nanmean(np.column_stack(cols), axis=1)


def _mm_log_sd(E, var, k, times, f, live=False):
    """log of the standard deviation across the centres' lead-k forecasts (f = transformation, sqrt for wind)."""
    if var not in E:
        return np.full(len(times), np.nan)
    D, times, cols = E[var], pd.DatetimeIndex(times), []
    for m in models_in(D):
        c = f"{m}|d{k}"
        if c in D:
            v = D[c].reindex(times).to_numpy(float)
            if live and np.isnan(v).any() and f"{m}|d0" in D:
                v = np.where(np.isnan(v), D[f"{m}|d0"].reindex(times).to_numpy(float), v)
            cols.append(f(v))
    if len(cols) < 2:
        return np.full(len(times), np.nan)
    X = np.column_stack(cols)
    ok = np.isfinite(X).sum(axis=1) >= 2
    Xo = np.where(ok[:, None], X, 0.0)
    n = np.isfinite(Xo).sum(axis=1)
    mu = np.nansum(Xo, axis=1) / np.maximum(n, 1)
    sd = np.sqrt(np.nansum((Xo - mu[:, None]) ** 2, axis=1) / np.maximum(n - 1, 1))
    with np.errstate(all="ignore"):
        return np.where(ok, np.log(np.clip(sd, 1e-3, None)), np.nan)


def covariate(name, W, E, var, k, times, lag, cfg, f, live=False):
    """
    Values of one covariate at `times` (target times). lag = distance to the last same-clock-hour
    observation known at the submission (k0 * 24 h), so every training row only uses what was known
    at ITS own submission time.
    """
    times = pd.DatetimeIndex(times)
    if name == "recent_err":                       # obs - multi-model mean of the lead-1 forecasts
        errs = []
        for j in range(cfg.get("ens_err_days", 3)):
            v = times - lag - j * DAY
            errs.append(f(W[var].reindex(v).to_numpy(float)) - f(_mm_mean(E, var, 1, v)))
        with np.errstate(all="ignore"):
            return np.nanmean(np.column_stack(errs), axis=1)
    if name == "obs_lag":
        return f(W[var].reindex(times - lag).to_numpy(float))
    if name == "mm_sd":                            # log sd across the centres (lead k), wind on the sqrt scale
        return _mm_log_sd(E, var, k, times, f, live)
    if name == "temp_fc":
        return _mm_mean(E, "temperature", k, times, live)
    if name == "wind_fc":
        return _mm_mean(E, "wind", k, times, live)
    if name == "ens_sd":
        return ens_log_sd(E.get(BENCH_KEY), var, k, times, cfg, live)
    C = E.get(COV_KEY)
    src, fn = DERIVED_COV.get(name, (name, None))
    col = f"{src}_d{k}"
    if C is None or col not in C:
        return np.full(len(times), np.nan)
    v = C[col].reindex(times).to_numpy(float)
    if live and np.isnan(v).any() and f"{src}_d0" in C:
        v = np.where(np.isnan(v), C[f"{src}_d0"].reindex(times).to_numpy(float), v)
    return fn(v) if fn is not None else v


def ens_log_sd(A, var, k, times, cfg, live=False):
    """log of the ECMWF-ENS spread at `times` (lead k); wind on the square-root scale if wind_sqrt."""
    times = pd.DatetimeIndex(times)
    if A is None or f"{var}_sd_d{k}" not in A:
        return np.full(len(times), np.nan)

    def col(c):
        v = A[f"{var}_{c}_d{k}"].reindex(times).to_numpy(float) if f"{var}_{c}_d{k}" in A else np.full(len(times), np.nan)
        if live and np.isnan(v).any() and f"{var}_{c}_d0" in A:
            v = np.where(np.isnan(v), A[f"{var}_{c}_d0"].reindex(times).to_numpy(float), v)
        return v

    sd = col("sd")
    if var == "wind" and cfg.get("wind_sqrt"):
        sd = sd / (2 * np.sqrt(np.clip(col("mean"), 0.25, None)))   # delta method: sd of sqrt(X)
    with np.errstate(all="ignore"):
        return np.log(np.clip(sd, 1e-3, None))


# ===================================================================== EMOS ==
def _softmax(t):
    e = np.exp(t - t.max())
    return e / e.sum()


def _unpack(p, M, equal, pm, pv):
    a, b, i = p[0], p[1], 2
    th = np.zeros(M) if equal else p[i:i + M]
    i += 0 if equal else M
    g = p[i:i + pm]
    i += pm
    c, dl, d = p[i], p[i + 1:i + 1 + pv], p[i + 1 + pv]
    return a, b, th, g, c, dl, d


def _loss_grad(p, X, y, Zm, Zv, S2, sy, ridge, cov_ridge, equal, wt):
    n, M = X.shape
    pm, pv = Zm.shape[1], Zv.shape[1]
    a, b, th, g, c, dl, d = _unpack(p, M, equal, pm, pv)
    w = _softmax(th)
    fbar = X @ w
    mu = a + b * fbar + Zm @ g
    A, B = np.exp(c + Zv @ dl), np.exp(d) * S2
    sig = np.sqrt(A + B)
    u = (y - mu) / sig
    Phi, phi = ndtr(u), np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi)
    crps = sig * (u * (2 * Phi - 1) + 2 * phi - 1 / SQRT_PI)
    loss = (wt * crps).mean() / sy + ridge * np.sum(th ** 2) / M + cov_ridge * (np.sum((g / sy) ** 2) + np.sum(dl ** 2))

    dmu = wt * (1 - 2 * Phi) / (n * sy)                       # d loss / d mu_i
    dsig = wt * (2 * phi - 1 / SQRT_PI) / (n * sy)            # d loss / d sigma_i
    grad = [dmu.sum(), dmu @ fbar]
    if not equal:
        grad += list(b * w * ((dmu[:, None] * (X - fbar[:, None])).sum(axis=0)) + 2 * ridge * th / M)
    grad += list(Zm.T @ dmu + 2 * cov_ridge * g / sy ** 2)
    dA = dsig * A / (2 * sig)
    grad.append(dA.sum())
    grad += list(Zv.T @ dA + 2 * cov_ridge * dl)
    grad.append(dsig @ (B / (2 * sig)))
    return loss, np.array(grad)


def emos_fit(X, y, ridge=0.05, equal=False, z=None, zv=None, cov_ridge=0.05, w=None):
    """
    Fit the EMOS model (see module docstring) by minimising the mean CRPS.
    X: n x M member forecasts, y: observations, z: n x pm mean covariates, zv: n x pv variance covariates
    (both optional, standardised here). Returns a dict with the parameters, the weights and the
    in-sample mu / sigma.
    """
    n, M = X.shape
    wt = np.ones(n) if w is None else np.asarray(w, float) * n / np.sum(w)   # training weights, mean 1
    S2 = X.var(axis=1, ddof=1) if M > 1 else np.zeros(n)
    sy = max(np.std(y), 1e-6)
    Zm = np.empty((n, 0)) if z is None else np.asarray(z, float).reshape(n, -1)
    Zv = np.empty((n, 0)) if zv is None else np.asarray(zv, float).reshape(n, -1)
    zm_m, zm_s = Zm.mean(axis=0), np.where(Zm.std(axis=0) > 1e-12, Zm.std(axis=0), 1.0)
    zv_m, zv_s = Zv.mean(axis=0), np.where(Zv.std(axis=0) > 1e-12, Zv.std(axis=0), 1.0)
    Zm, Zv = (Zm - zm_m) / zm_s, (Zv - zv_m) / zv_s
    pm, pv = Zm.shape[1], Zv.shape[1]

    # start values: OLS of y on the equal-weight mean (+ covariates), residual variance split between c and d
    Z = np.column_stack([np.ones(n), X.mean(axis=1), Zm])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    v = max(np.var(y - Z @ beta), 1e-6)
    c0, d0 = np.log(0.5 * v), np.log(max(0.5 * v / max(S2.mean(), 1e-9), 1e-8))
    p0 = [beta[0], beta[1]] + ([] if equal else [0.0] * M) + list(beta[2:]) + [c0] + [0.0] * pv + [d0]
    bounds = [(None, None), (-1.0, 3.0)] + ([] if equal else [(-6.0, 6.0)] * M) + [(None, None)] * pm \
        + [(-20.0, 10.0)] + [(-3.0, 3.0)] * pv + [(-20.0, 10.0)]
    p0 = np.clip(p0, [lo if lo is not None else -np.inf for lo, _ in bounds],
                 [hi if hi is not None else np.inf for _, hi in bounds])

    res = minimize(_loss_grad, p0, args=(X, y, Zm, Zv, S2, sy, ridge, cov_ridge, equal, wt), jac=True,
                   method="L-BFGS-B", bounds=bounds, options=dict(maxiter=500))
    a, b, th, g, c, dl, d = _unpack(res.x, M, equal, pm, pv)
    w = _softmax(th)
    mu = a + b * (X @ w) + Zm @ g
    sig = np.sqrt(np.exp(c + Zv @ dl) + np.exp(d) * S2)
    pen = ridge * np.sum(th ** 2) / M + cov_ridge * (np.sum((g / sy) ** 2) + np.sum(dl ** 2))
    return dict(a=a, b=b, w=w, g=g, c=c, dl=dl, d=d, mu=mu, sig=sig, S2=S2, n=n, converged=res.success,
                zm_m=zm_m, zm_s=zm_s, zv_m=zv_m, zv_s=zv_s,
                zv_lo=Zv.min(axis=0) if pv else np.zeros(0), zv_hi=Zv.max(axis=0) if pv else np.zeros(0),
                crps=float(res.fun - pen) * sy)


def emos_predict(fit, x_new, z_new=None, zv_new=None):
    x_new = np.asarray(x_new, float)
    S2 = x_new.var(ddof=1) if len(x_new) > 1 else 0.0
    zm = (np.atleast_1d(np.asarray(z_new, float)) - fit["zm_m"]) / fit["zm_s"] if len(fit["g"]) else np.zeros(0)
    zv = np.clip((np.atleast_1d(np.asarray(zv_new, float)) - fit["zv_m"]) / fit["zv_s"], fit["zv_lo"], fit["zv_hi"]) \
        if len(fit["dl"]) else np.zeros(0)
    mu = fit["a"] + fit["b"] * (x_new @ fit["w"]) + zm @ fit["g"]
    sig = np.sqrt(np.exp(fit["c"] + zv @ fit["dl"]) + np.exp(fit["d"]) * S2)
    return float(mu), float(sig), float(np.sqrt(S2))


def emos_quantiles(fit, mu, sig, y, dist="normal", spread=1.0, taus=QUANTILES):
    if dist == "empirical":                              # standardised residuals of the training rows
        r = (y - fit["mu"]) / fit["sig"]
        return np.sort(mu + spread * sig * np.quantile(r, taus))
    return mu + spread * sig * ndtri(np.asarray(taus))


# ================================================================= FORECAST ==
def per_var(cfg, key, var):
    """Config value that can be a number or a dict per variable (v4: ens_window_days, ens_season_days)."""
    v = cfg[key]
    return v[var] if isinstance(v, dict) else v


def train_times(T, t0, cfg, var=None):
    """Past target times at the same clock hour, observed before t0: last N days + same season."""
    n = int((T - pd.Timestamp(cfg["nwp_start_date"], tz="UTC")) / DAY)
    Td = T - pd.to_timedelta(np.arange(1, max(n, 2)) * 24, unit="h")
    Td = Td[Td <= t0]
    dist = np.abs(Td.dayofyear - T.dayofyear)
    keep = (Td > t0 - per_var(cfg, "ens_window_days", var) * DAY) \
        | (np.minimum(dist, 365 - dist) <= per_var(cfg, "ens_season_days", var))
    if cfg.get("ens_season_only"):                      # EXPERIMENT (off): only earlier years, no recent days
        keep &= Td <= t0 - 300 * DAY
    return Td[keep]


def _drop_for_rows(X, oky, use, srcs, cfg):
    """
    Every member has >= ens_min_coverage, but if their gaps fall on different days the complete rows
    (all members present) can be too few. Greedy fix: while there are fewer than ens_min_rows complete
    rows, drop the member whose removal gains the most rows (keeping >= ens_min_models sources).
    """
    ok = np.isfinite(X)
    n_rows = lambda u: int((oky & ok[:, u].all(axis=1)).sum())   # noqa: E731
    use = use.copy()
    while n_rows(use) < cfg["ens_min_rows"]:
        best, best_n = None, -1
        for j in np.flatnonzero(use):
            u = use.copy()
            u[j] = False
            if len(set(srcs[u])) >= cfg["ens_min_models"] and n_rows(u) > best_n:
                best, best_n = j, n_rows(u)
        if best is None:
            break
        use[best] = False
    return use


def _covariate_lists(var, cfg):
    spec = cfg.get("ens_covariates", {}).get(var, {})
    zm, zv = list(spec.get("mean", [])), list(spec.get("var", []))
    if cfg.get("ens_obs_lag") and "obs_lag" not in zm:   # old switch, same as "obs_lag" in the mean
        zm.append("obs_lag")
    return zm, zv


def forecast_ensemble(W, E, var, fd, T, t0, cfg, live=False, coefs=None, horizon=None, equal=False):
    """Quantiles of the multi-model EMOS forecast for target time T, or None if it cannot be fitted."""
    if E is None or var not in E:
        return None
    k = int(min(max((T.tz_localize(None).normalize() - fd).days, 1), cfg["nwp_max_lead_day"]))
    sqrt = var == "wind" and cfg["wind_sqrt"]
    f = (lambda v: np.sqrt(np.clip(v, 0, None))) if sqrt else (lambda v: np.asarray(v, float))

    Td = train_times(T, t0, cfg, var)
    X, names, srcs = ens_members(E, var, k, Td, cfg)
    x_new = ens_members(E, var, k, [T], cfg, live=live)[0][0]
    y = f(W[var].reindex(Td).to_numpy(float))
    if X.shape[1] == 0:
        return None

    # member selection: available for T and well covered in the training rows
    oky = np.isfinite(y)
    cov = np.isfinite(X[oky]).mean(axis=0) if oky.any() else np.zeros(X.shape[1])
    use = np.isfinite(x_new) & (cov >= cfg["ens_min_coverage"])
    if len(set(srcs[use])) < cfg["ens_min_models"]:
        return None
    use = _drop_for_rows(X, oky, use, srcs, cfg)          # sources with different gaps -> keep enough complete rows
    rows = oky & np.isfinite(X[:, use]).all(axis=1)

    # v4 covariates (a covariate missing for T is dropped; training rows need all remaining ones)
    lag = int(np.ceil((T - t0) / H / 24)) * 24 * H
    zm_names, zv_names = _covariate_lists(var, cfg)
    Z = {}
    for nm in dict.fromkeys(zm_names + zv_names):
        z_tr = covariate(nm, W, E, var, k, Td, lag, cfg, f)
        z_T = covariate(nm, W, E, var, k, [T], lag, cfg, f, live=live)[0]
        if np.isfinite(z_T) and np.isfinite(z_tr[rows]).mean() > 0.8:
            Z[nm] = (z_tr, z_T)
    zm_names, zv_names = [n for n in zm_names if n in Z], [n for n in zv_names if n in Z]
    for nm in Z:
        rows &= np.isfinite(Z[nm][0])
    if rows.sum() < cfg["ens_min_rows"]:
        return None
    zm = np.column_stack([Z[n][0][rows] for n in zm_names]) if zm_names else None
    zv = np.column_stack([Z[n][0][rows] for n in zv_names]) if zv_names else None
    zm_new = np.array([Z[n][1] for n in zm_names]) if zm_names else None
    zv_new = np.array([Z[n][1] for n in zv_names]) if zv_names else None

    Xu = f(X[rows][:, use])
    wts = None                                           # EXPERIMENT (off): training weights by age / season
    hl, sw = cfg.get("ens_weight_halflife"), cfg.get("ens_weight_season", 1.0)
    if hl or sw != 1.0:
        age = ((t0 - Td) / DAY)[rows]
        wts = (0.5 ** (age / hl) if hl else np.ones(len(age))) * np.where(age <= per_var(cfg, "ens_window_days", var), 1.0, sw)
    fit = emos_fit(Xu, y[rows], cfg["ens_ridge"], equal, zm, zv, cfg.get("ens_cov_ridge", 0.05), w=wts)
    mu, sig, spread_ens = emos_predict(fit, f(x_new[use]), zm_new, zv_new)
    q = emos_quantiles(fit, mu, sig, y[rows], cfg["ens_dist"], cfg["weather_spread"][var])
    q = np.clip(q, 0, None) ** 2 if sqrt else q

    if coefs is not None:
        base = dict(origin=fd, target=var, horizon=horizon, model="model", n=fit["n"], crps_train=fit["crps"])
        sd = Xu.std(axis=0, ddof=1)
        coefs.append(dict(base, term="intercept", beta=fit["a"]))
        coefs.append(dict(base, term="scale_b", beta=fit["b"]))
        coefs += [dict(base, term=f"w_{nm}", beta=wj, impact=fit["b"] * wj * sj)
                  for nm, wj, sj in zip(np.array(names)[use], fit["w"], sd)]
        # mean covariates: beta per unit, impact = change of mu per sd of the covariate
        coefs += [dict(base, term="obs_lag" if nm == "obs_lag" else f"cov_{nm}", beta=gj / sj, sd_x=sj, impact=gj)
                  for nm, gj, sj in zip(zm_names, fit["g"], fit["zm_s"])]
        coefs.append(dict(base, term="sigma_const", beta=float(np.exp(fit["c"] / 2))))
        coefs += [dict(base, term=f"var_{nm}", beta=float(dj)) for nm, dj in zip(zv_names, fit["dl"])]
        coefs.append(dict(base, term="sigma_per_spread", beta=float(np.exp(fit["d"] / 2))))
        coefs.append(dict(base, term="ens_sd_today", beta=spread_ens))
    return np.sort(q)
