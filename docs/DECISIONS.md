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

## Experiment: wind direction in the wind EMOS (branch `exp/daniel/wind-direction`)

*Pre-registered 2026-12-01, before any result was computed.*

* **Hypothesis:** the station's wind bias against the forecasts depends on the wind direction
  (another team: +1.73 m/s for south-westerly, +0.27 m/s for north-easterly flow). Adding the
  ECMWF IFS 10 m wind direction (same lead day) as two mean covariates of the wind EMOS –
  unit-vector components `wdir_u = -sin(dir)` (westerly > 0), `wdir_v = -cos(dir)` (southerly > 0) –
  lowers the wind quantile score.
* **Only change:** `ens_covariates["wind"]["mean"] = ["wdir_u", "wdir_v"]`; everything else (90-day
  window, members, ridge 0.3, normal distribution on the square-root scale) as in `main`.
* **Reference:** the current wind EMOS (`ens_v3` row = same model without covariates), same cases.
* **Design:** daily origins, 52 weeks before 2026-12-02, all six horizons; scores averaged per origin
  first; 95 % circular block-bootstrap CI (28-day blocks, 2000 resamples).
* **Acceptance rule:** adopt only if the mean gain QS(ref) − QS(cand) > 0 with the CI lower bound > 0,
  AND 95 % coverage not worse than the reference by more than 3 percentage points,
  AND the gain is positive in both halves of the year (robustness, as for the temperature covariates).
  Direction-sector breakdowns are diagnostics only, not decision criteria.
* **Result (2026-12-01, `python research/exp_wind_direction.py --weeks 52`, 361 origins, 2157 cases):**
  QS 0.5365 → 0.4972, gain 0.0393 (−7.3 %), 95 % CI [0.031, 0.048], candidate better on 73 % of origins.
  First half +0.039 [0.032, 0.047], second half +0.040 [0.027, 0.051]; positive with CI > 0 at every horizon.
  Coverage 50 %: 48.4 → 49.4 %; 95 %: 92.9 → 92.1 % (−0.8 pp, within the 3 pp limit).
  Diagnostic: the reference under-forecasts westerly/south-westerly flow (median bias +0.77 / +0.66 m/s) and
  over-forecasts easterly/north-easterly flow (−0.54 / −0.36 m/s); the covariates roughly halve both.
* **Decision: all three criteria met → proposed for `main` (needs review, CONTRIBUTING.md).**
  Caveats: one pre-registered test, but the idea came from another team that looked at an overlapping
  period; both variants stay below 95 % coverage (~92 %), a separate issue for wind spread.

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
