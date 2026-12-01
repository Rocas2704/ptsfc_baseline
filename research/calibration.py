"""Rolling forecast postprocessing. Callers supply only outcomes known at cutoff."""
import hashlib
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, truncnorm, lognorm

from config import QCOLS, QUANTILES
from .utils import mean_qs

_EMOS_CACHE = {}


def past_rows(history, target, cutoff, weeks=26):
    """Use completed outcomes, with an explicit 24h observation-release allowance."""
    import pandas as pd
    cutoff = pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize('UTC')
    return history.loc[
        history.target.eq(target)
        & (history.origin < cutoff.tz_localize(None))
        & (history.origin >= cutoff.tz_localize(None) - pd.Timedelta(weeks=weeks))
        & (history.available_at <= cutoff)
        & history.obs.notna()
    ].copy()


def calibrated_quantiles(row, history, method='quantile', min_rows=48):
    q = np.array([row[c] for c in QCOLS], float)
    if len(history) < min_rows:
        return q, True
    if method == 'bias':
        q += np.median(history.obs.to_numpy() - history['q0.5'].to_numpy())
    elif method == 'quantile':
        # Quantile-specific forecast errors; no in-sample regression residuals.
        errors = history.obs.to_numpy()[:, None] - history[QCOLS].to_numpy(float)
        q += np.array([np.quantile(errors[:, j], tau) for j, tau in enumerate(QUANTILES)])
    else:
        raise ValueError(f'Unknown calibration method {method}')
    q = np.sort(q)
    return (np.maximum(q, 0) if row['target'] == 'wind' else q), False


def empirical_nwp(row, history, min_rows=48):
    if len(history) < min_rows:
        return None
    errors = history.obs.to_numpy(float) - history.nwp_mean.to_numpy(float)
    q = row['nwp_mean'] + np.quantile(errors, QUANTILES)
    return np.maximum(q, 0) if row['target'] == 'wind' else q


def emos_quantiles(row, history, distribution='normal', min_rows=48):
    """Fit location=a+b*mean, variance=c+d*spread² by the submitted quantile score.

    A fixed variance is estimated when historical ensemble spreads are unavailable.
    Positive variance and monotone/nonnegative wind quantiles hold by construction.
    """
    history = history.dropna(subset=['nwp_mean', 'obs'])
    if len(history) < min_rows:
        return None
    m = history.nwp_mean.to_numpy(float)
    y = history.obs.to_numpy(float)
    spread = history.nwp_spread.to_numpy(float)
    use_spread = np.isfinite(spread).all() and np.isfinite(row.get('nwp_spread', np.nan))
    s2 = spread ** 2 if use_spread else np.zeros(len(m))
    new_s2 = row['nwp_spread'] ** 2 if use_spread else 0.0

    def quantiles(params, means, variances):
        a, b, c, d = params
        mu = a + b * means
        sigma = np.sqrt(c + d * variances)
        tau = np.array(QUANTILES)[None, :]
        if distribution == 'normal':
            return mu[:, None] + sigma[:, None] * norm.ppf(tau)
        if distribution == 'truncnorm':
            return truncnorm.ppf(tau, -mu[:, None] / sigma[:, None], np.inf,
                                 loc=mu[:, None], scale=sigma[:, None])
        if distribution == 'lognormal':
            return lognorm.ppf(tau, s=sigma[:, None], scale=np.exp(np.clip(mu[:, None], -15, 15)))
        raise ValueError(distribution)

    transformed = np.log(np.maximum(y, .05)) if distribution == 'lognormal' else y
    predictor = np.log(np.maximum(m, .05)) if distribution == 'lognormal' else m
    new_m = np.log(max(row['nwp_mean'], .05)) if distribution == 'lognormal' else row['nwp_mean']
    init = [float(np.mean(transformed - predictor)), 1., max(float(np.var(transformed - predictor)), .01), .1 if use_spread else 0.]
    bounds = [(-30, 30), (0, 3), (.0025, 100), (0, 10 if use_spread else 0)]
    def objective(params):
        q = quantiles(params, predictor, s2)
        if not np.isfinite(q).all():
            return 1e10
        return mean_qs(q, y).mean()
    key = (distribution, use_spread, hashlib.sha256(np.column_stack([predictor, y, s2]).tobytes()).hexdigest())
    if key not in _EMOS_CACHE:
        result = minimize(objective, init, method='L-BFGS-B', bounds=bounds,
                          options={'maxiter': 120, 'ftol': 1e-8})
        _EMOS_CACHE[key] = result.x if np.isfinite(result.fun) and result.fun <= objective(init) else np.array(init)
    params = _EMOS_CACHE[key]
    q = quantiles(params, np.array([new_m]), np.array([new_s2]))[0]
    return q if np.isfinite(q).all() else None


def ridge_energy_quantiles(row, history, features, min_rows=60):
    """Shrink a weather-driven correction to the saved energy baseline median."""
    history = history.dropna(subset=features + ['obs', 'q0.5'])
    if len(history) < min_rows or not np.isfinite([row[f] for f in features]).all():
        return None
    X = history[features].to_numpy(float)
    center, scale = X.mean(axis=0), X.std(axis=0)
    scale = np.maximum(scale, 1e-6)
    X = np.column_stack([np.ones(len(X)), (X - center) / scale])
    penalty = np.eye(X.shape[1]) * 10.
    penalty[0, 0] = 0
    residual = history.obs.to_numpy(float) - history['q0.5'].to_numpy(float)
    beta = np.linalg.solve(X.T @ X + penalty, X.T @ residual)
    x = np.r_[1., (np.array([row[f] for f in features]) - center) / scale]
    # Retain out-of-sample baseline-error uncertainty rather than shrinking it
    # to the in-sample residuals of the correction fit.
    return row['q0.5'] + x @ beta + np.quantile(residual - np.median(residual), QUANTILES)
