# Improved forecasts: models, timing and validation

## Execution

Run `python run_improved.py --date 2026-11-11` from the configured environment.
The default team is MonteCarloMafia. The original baseline pipeline and its
saved results remain available. The improved workflow writes its own output
directory and timestamped submission archive. Repeat on Wednesday before the
course deadline; the script never uploads a submission.

## Candidates

| Model | Inputs and probabilistic layer |
|---|---|
| baseline | Existing lag-based baseline, unchanged |
| enhanced | Existing enhanced energy regression, for comparison |
| rolling_bias | Baseline quantiles shifted by the median of past forecast errors |
| rolling_quantile | Separate past forecast-error correction for each requested quantile |
| nwp_errors | Fixed-run station forecast plus empirical past forecast-error quantiles |
| nwp_normal | Temperature: normal distribution, location a+b times forecast temperature |
| nwp_truncnorm | Wind: normal distribution truncated below zero |
| nwp_lognormal | Wind: lognormal distribution with log forecast wind as predictor |
| energy_weather | Ridge correction to baseline median using regional weather predictors |
| ensemble_raw | Live quantiles from individual ECMWF ensemble members |
| ensemble_normal/truncnorm/lognormal | Ensemble calibration once enough archived member snapshots and outcomes exist |

The parametric models minimize the course's five-quantile score on earlier
forecast–observation pairs. Temperature/wind variance is `c+d*ensemble_variance`
when historical spreads are available. For deterministic forecasts, `d=0` and
variance is fitted from the past errors. These deterministic variants are not
labelled calibrated ensemble forecasts.

Calibration uses the preceding 26 weeks, pooled across the six horizons within
each target. Minimum sample size is 48 realized cases for weather/calibration
and 60 cases for regional energy correction. Missing samples trigger a flagged
baseline fallback for rolling calibration or omission of an unavailable NWP
candidate. All missing forecast cases are listed in `unavailable.csv`.

Regional energy predictors are unweighted averages across six fixed German
locations: temperature, cubed 100 m wind capped at 25 m/s, and solar radiation.
They are weather proxies rather than operator load/generation forecasts. The
ridge penalty is fixed at 10 after standardizing predictors. Uncertainty uses
past out-of-sample baseline errors, not the fitted ridge residuals.

## Timing and provenance

Each historical origin uses Tuesday 00 UTC initialization, with a conservative
12-hour publication allowance. The single-run API is used; stitched historical
weather or reanalysis is never passed off as a Wednesday-issued forecast.
Wind is explicitly requested in m/s and temperature in Celsius.

Station coordinates are 50.0261 N, 8.5431 E. Weather valid times follow the
existing course convention: Thursday 00 UTC plus the listed horizon. Energy
valid times are the Friday/Saturday German local hour endings, converted to
UTC with daylight saving handled by the timezone database. Regional solar
radiation is the model's preceding-hour average.

Calibration outcomes become usable only 24 hours after valid time and only
at later forecast origins. `timing_audit.csv` checks calibration outcomes,
assumed NWP publication and stored ensemble retrieval times against each
origin's information cutoff. Historical data revisions and the exact original
release time of every lagged observation are not reconstructed. The 24-hour
allowance is for calibration outcomes; it does not retroactively establish
the original publication time of baseline predictors.

Every forecast response is cached with request parameters, retrieval time and
response hash. Ensemble snapshots are also preserved separately. Historical
ensemble forecasts may only come from snapshots retrieved before the relevant
cutoff; today's ensemble endpoint is never used to fabricate last year's runs.

The provider documents early native ECMWF archive data as including hindcasts.
Therefore early archive results are exploratory hindcast comparisons, not a
claim that all these forecasts were actually distributed at that time.
`paired_comparison_operational_period.csv` separately restricts comparisons
to origins from May 20, 2026. The final 13 validation weeks are in this later
period. Model-version changes remain a source of distribution shift.

## Selection and evaluation

The default evaluates 52 weeks after a 26-week warmup. The last 13 weeks form
chronological validation; the earlier 39 are development. Models keep updating
with earlier outcomes during validation, as they would in weekly operation.
All candidates are compared against baseline on the same available cases.
Scores are averaged per Wednesday before paired block-bootstrap inference
(3,000 circular samples, four-week blocks). Confidence intervals are exploratory.

The selection gate requires at least 24 development weeks, at least 2% QS gain,
positive development confidence-interval lower bound and no calibration
fallbacks. It also requires at least 8 validation weeks, positive validation
gain and confidence-interval lower bound. In both splits, 95% coverage must be
at least 90%, and its absolute distance from nominal 95% coverage must be no
more than 3 percentage points worse than the paired baseline's distance.
Moving from excessive baseline coverage toward nominal coverage is allowed.
Among development candidates passing the first gate, the largest percentage
gain is checked on validation. A failed validation gate retains baseline.

These gates express a conservative deployment preference; they do not establish
statistical significance after all model search. The year had already been
inspected in earlier experiments, and the coverage guard was tightened after
the first run showed an energy candidate with poor interval coverage. Future
real-time submissions are needed to confirm the gains.

## Why operator forecasts are not substituted

SMARD's ordinary consumption and generation forecasts are day-ahead products.
Friday/Saturday day-ahead values are not available at a Wednesday origin.
Using their eventual values would leak future information. The current energy
experiment instead uses weather forecasts that span the required horizon.
An operator-forecast extension needs a genuine multi-day issuance archive with
publication timestamps; no credentials or retrospective day-ahead values are
silently substituted.

Sources:

- [Open-Meteo Single Runs API](https://open-meteo.com/en/docs/single-runs-api)
- [Open-Meteo Ensemble API](https://open-meteo.com/en/docs/ensemble-api)
- [SMARD forecast definitions and timing](https://www.smard.de/page/en/wiki-article/6080/206318/forecast-data)

## Outputs

`RESULTS.md` is the entry point for each run. The submission CSV contains only
the required course columns. Detailed prediction CSVs retain selected model,
training count, valid/availability times and source information. Diagnostics
include common-case score comparisons, paired cumulative gains, rolling scores,
quantile reliability, horizon bias, rolling coverage and current intervals.
All-available summaries are separate from common-case summaries to expose
unequal coverage. Five supplied quantiles support reliability checks; a full
continuous PIT histogram is not inferred from them.
