# Workspace review — 10 November 2026

## Current state

The repository contains the initial baseline commit plus ongoing local work.
Existing staged changes, model changes, cached observations, saved forecasts,
and archived submissions were preserved during this cleanup.

Production submissions select `model` rows in `run_pipeline.build_submission`.
`forecast_all` also evaluates enhanced energy regressions, but those rows do
not replace the submission baseline. Enhanced weather models are separate
experiments: W0 is the baseline, W1 adds a lag in the seasonal window,
W2a uses full history with two lags, W2b adds Fourier terms, and W2c uses
one lag plus Fourier terms.

## Problems corrected

- `experiment_weather.py` had been replaced by a second audit implementation;
  restored generation using the existing model functions.
- `audit_weather.py` defined `main` without calling it; restored CLI execution.
- Report and diagnostic scripts performed work on import; added entry points.
- Report repeated scoring code, required a comparison CSV it immediately
  replaced, and hardcoded the sample period; simplified these dependencies.
- Report now checks audit case identifiers against the prediction sample,
  validates quantile ordering and restricts horizons to the configured six.
  Missing realized horizons remain excluded consistently across models.
- Energy backtest input is explicit (`--energy`), so a November 4 file is not
  silently chosen for every later report.
- Added missing PDF dependencies and ignore rules for environments, caches,
  and newly generated output. Previously tracked artifacts remain tracked.

## Interpretation and remaining limits

The report's narrative decisions and energy comparison numbers describe the
original exploratory evaluation. They are labelled historical; changing the
input does not automatically re-evaluate those conclusions. Weather tables,
plots, bootstrap comparisons, dates and fallback counts use the selected input.

Matching case identifiers does not prove that an audit used identical data
or configuration. Re-run the audit when predictions or cached data change.
Historical publication delays and revisions remain outside the audit's scope.
The audit reconstructs training restrictions independently of the model;
it is not a full verification of every model implementation.

The generator records configuration and generation time in `run.json`.
Original experiment configuration/acquisition metadata cannot be recovered
with certainty from old CSV files. Preserve existing CSV/PDF files as evidence.

## Suggested next work

Use a new dated experiment directory for each intentional comparison. Keep
baseline submissions until candidate improvements survive matched evaluation
and calibration checks. Review and commit the existing model work separately
from organizational changes; the cleanup does not stage or commit files.

## Validation performed

- Reproduced all 3,115 saved weather forecast rows (52 weeks ending before
  November 4) within absolute/relative tolerance 1e-10 using the current cache.
  One wind case has no realization; it is excluded for all five models.
- Ran a two-week offline experiment and training audit without leakage flags.
- Built a PDF from the two-week inputs and explicit historical energy CSV.
- Verified workflow imports do not modify saved outputs.
- Verified the report rejects crossing quantiles and a mismatched audit sample.
- Rechecked the November 11 submission with the existing Python format checker.
- The saved historical training audit does not match the scored prediction
  identifiers exactly. A fresh full audit passes timestamp checks and reports
  four wind fallbacks for W1/W2a/W2b and two for W2c. Rerun the audit before
  rebuilding the report from the original default paths.
