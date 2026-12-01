# Decision log

One entry per forecast week, newest first. Planned experiments are written down **before** they are
run (hypothesis + acceptance criterion), and their outcome is added afterwards – also when they fail.
Out-of-sample scores of the submitted files: [evaluation/summary.md](../evaluation/summary.md).

Template:

```
## YYYY-MM-DD (forecast date)
Submitted: submissions/YYYY-MM-DD/… (commit …, operator …)
Models: demand … | res_demand … | temperature … | wind …   (from manifest: weather_model_used)
Changes since last week: PR #… (who) – hypothesis – evidence (gain, CI, coverage) – accepted/rejected
Rejected experiments: …
Incidents / deviations: …
Out-of-sample result of this week (filled in later): skill per target
```

---

## Experiment: quantile regression for res_demand (branch `exp/daniel/qr-res-demand`)

*Pre-registered 2026-12-01, before any result was computed.*

* **Hypothesis:** the uncertainty of the residual load depends on the regressors (above all the
  wind-power forecast). Replacing OLS + constant leave-one-out residual quantiles by a linear quantile
  regression per level (Koenker & Bassett; LP solver from `5c1e30e`, crossing fixed by sorting) on
  exactly the same regressors and training rows (lags + ECMWF wind power, solar, temperature, HDD)
  lowers the res_demand quantile score.
* **Only change:** res_demand quantiles from QR instead of OLS + residuals. Demand, weather unchanged.
* **Reference:** the current res_demand model (`model` row), same origins.
* **Design:** the 52 Wednesdays before 2026-12-02, six horizons, scores averaged per origin first;
  95 % circular block-bootstrap CI (28-day blocks = 4 weeks, 2000 resamples).
* **Acceptance rule:** adopt only if gain QS(OLS) − QS(QR) > 0 with CI lower bound > 0,
  AND 95 % coverage not worse than OLS by more than 3 percentage points,
  AND the gain is positive in both halves of the year.
* **Known risk (stated in advance):** ~100 training rows per slot and 7 parameters per quantile, so the
  2.5 % / 97.5 % quantiles rest on very few points. If QR fails, the next experiment is QR pooled over
  the three slots of a target day (≈3× the rows), not a re-tuning of this one.
* **Result (2026-12-01, `python research/exp_qr_res_demand.py --weeks 52`, 52 origins, 312 cases):**
  QS 3.424 (OLS) → 3.576 (QR), gain −0.152 (−4.4 %), 95 % CI [−0.227, −0.080]: QR is clearly worse;
  OLS better on 69 % of the Wednesdays, negative in both halves and at every horizon.
  Coverage 95 %: 89.7 → 79.5 % (−10 pp), 50 %: 40.7 → 37.5 %; mean 95 % width 23.1 → 19.9 GW.
* **Decision: rejected** (fails all three criteria). Interpretation: with ~100 rows and 7 parameters
  per level the QR fits its training rows too closely, so its tails are too narrow – the same reason
  in-sample OLS residuals were too narrow before we switched to leave-one-out residuals. The
  regressor-dependent width it was meant to add does not show up out of sample.
  Side finding: the reference (OLS) is itself somewhat too narrow (50 %: 41 %, 95 %: 90 %).
  Next (pre-declared): QR pooled over the three slots of a target day; alternatively widen the OLS
  intervals (cov50 41 % suggests the central quantiles are too tight).

## 2026-12-02 (planned)

* Code: `main` after the 2026-12-01 merges + restructure (branch `main_restructured-01.12.2026`).
* Models: energy OLS with lags + ECMWF regressors; temperature multi-model EMOS with covariates
  (wind forecast, persistence; 30-day window); wind multi-model EMOS (90-day window).
  Evidence for the temperature covariates (config comment, backtest 2026-11-25): QS 0.690 → 0.670,
  bootstrap CI > 0.
* **Bug fixed in the restructure:** the merges of 2026-12-01 replaced `ptsfc/data_nwp.py` with an
  old version without the ensemble loader, so `main` would have silently fallen back from the
  EMOS to MOS for temperature and wind. Restored from commit `a40e9e3`.
* Not merged: quantile regression (`5c1e30e`, branch `carolin2`) – needs its own PR with evidence.
* Wind is our weakest target in every week so far (skill 0.01–0.15 vs. climatology, except the
  11-11 week-3 file at −0.25).
* Caveat: `full_lag1` (commit `f542e0c`) was dropped by the merge; it is not used by the config.

## 2026-11-25

Submitted `submissions/2026-11-25/20261125_MonteCarloMafia.csv` (added 2026-12-01). Producing
commit/config not recorded – TO CONFIRM. Out-of-sample mean skill 0.64 (demand 0.92,
res_demand 0.75, temperature 0.77, wind 0.15). Coverage 50 %: 33 %, 95 %: 96 % – the central
intervals look too narrow (one week, 24 cases).

## 2026-11-18

Submitted `submissions/2026-11-18/20261118_MonteCarloMafia.csv` (added 2026-12-01). Producing
commit/config not recorded – TO CONFIRM; code on `main` at the time: v2 config (ECMWF regressors for
energy, enhanced `lag2` weather model), commits `399a1d4` / `9060274`. Out-of-sample mean skill 0.53
(demand 0.80, res_demand 0.75, temperature 0.50, wind 0.07).

## 2026-11-11 – uploaded version unknown

Two candidate files exist, see [submissions/2026-11-11/README.md](../submissions/2026-11-11/README.md):
* `week2-pipeline`: baseline lag models for all four targets (run on Saturday 2026-11-07, older data).
* `week3-improved`: baseline energy; temperature `nwp_normal`, wind `nwp_truncnorm` (ECMWF IFS with
  fitted normal / truncated normal), selected by a development + validation gate (run 2026-11-10).

Out-of-sample (mean skill vs. benchmark/climatology): week2-pipeline 0.34, week3-improved 0.22.
The NWP weather models beat climatology for temperature (skill 0.65) but not for wind (−0.25); the
"baseline" energy forecast of the week-3 run was much worse for res_demand (−0.32) than the same
model run three days earlier (0.41) – one week, 6 cases per target, so no conclusions yet.

## 2026-11-04

Submitted `submissions/2026-11-04/20261104_MyTeam.csv`: baseline OLS lag models (energy: last
complete day + one week earlier; weather: same-hour lag, seasonal window). Out-of-sample mean skill
0.42 (demand 0.69, res_demand 0.76, temperature 0.15, wind 0.08).
