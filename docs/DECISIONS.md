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

## Course weather benchmark: raw ECMWF-ENS (branch `rodrigo`, 2026-12-08, Rodrigo)

*Prompted by the course report of 2026-12-02 (5 weeks): we rank 10.0 (temperature) and 10.7 (wind) of 16,
skill against the course benchmark −39 % and −45 %, while `evaluation/summary.md` showed temperature
+0.48 – because it compared against our own seasonal climatology, not against the course benchmark.*

* **The course benchmark (Intro_PTSFC, "Weather: Forecast data"):** ECMWF IFS 0.25° **ensemble**, 51 members,
  Open-Meteo Ensemble API, downloaded on **Wednesday afternoon** (latest run, usually Wed 06 UTC), quantiles
  with R `quantile()` (type 7), no correction. Energy: last 20 same-weekday/hour values (unchanged, already ours).
* **Data availability (Open-Meteo docs, 2026-12-08):** individual ensemble members are kept only ~3 days and the
  Ensemble API always serves the latest run → the exact benchmark can only be **archived going forward, on the
  Wednesday**. Ensemble **mean + spread** are kept longer (most models since ~March 2026) → usable as an
  approximation in the backtest, if the Previous Runs API serves lead-day columns for them (not documented;
  check with `python research/check_ens_mean_archive.py`, needs network).
* **Implemented (no change to the submitted forecast – the 2026-12-02 file is byte-identical to `main`, offline run):**
  1. `ptsfc/ecmwf_ens.py` + `archive_ecmwf_ens.py`: stores the 51 members, the type-7 quantiles, mean and sd for the
     12 weather targets in `benchmarks/ecmwf_ens/<date>.csv` (+ `.json`: request, download time). `--final` calls it
     automatically, but not before 12 UTC (the 06 UTC run is not out); an existing archive is never overwritten
     (a later download is a later run). New Wednesday step in CONTRIBUTING.md.
  2. `evaluate_submissions.py`: `skill` is now against the **course** benchmark (weather: the archive), paired rows
     only; `n_ref` shows how many rows had it; `skill_clim` keeps the climatology comparison. Weeks before the
     archive (2026-11-04 … 2026-12-02) have **no** weather skill any more – use the course report for those.
  3. Backtest row `ecmwf_ens_approx` = normal quantiles from ECMWF-ENS mean + spread at the same lead day
     (`ens_bench_approx`; model id `ens_bench_mean_model` still to be verified). Comparisons
     `("temperature"|"wind", "ecmwf_ens_approx", "model")` added. If the data cannot be loaded the row is skipped.
     **Caveat:** normal approximation, not the 51-member quantiles; the course's run time (06 UTC) and ours
     (Previous Runs lead day) can differ by a few hours.
  4. Covariate `ens_sd` (log ECMWF-ENS spread; wind on the √ scale by the delta method) for the EMOS
     (`ens_covariates[var]["var"]`). **Off** – see the pre-registered experiment below.
* **Time alignment checked (suspected after −203 % at 36 h): correct.** Our weather target times are Thursday
  00 UTC + horizon = Fri 12/16/20 UTC and Sat 12/16/20 UTC, identical to the course report
  (`all_models.csv` of 2026-12-02 and `tests/test_course_benchmark.py`); DWD observations and Open-Meteo
  (`timezone=GMT`) are UTC; lead days Fri = 2, Sat = 3. The 36 h loss comes mostly from the first two weeks:
  our temperature QS at 36 h (mean over the 5 quantiles) was 0.72 and 0.85 in weeks 1–2 (lag models, 95 %
  intervals ~15 °C wide) and 0.44 / 0.46 in weeks 3–4 (EMOS). Whether the EMOS beats the raw ENS can only be
  answered with the archive (from 2026-12-09) and, approximately, with `ecmwf_ens_approx`.

## Experiment: ECMWF-ENS spread in the variance of the weather EMOS (pre-registered 2026-12-08, not run yet)

* **Hypothesis:** the spread of a real probabilistic system (51 ECMWF members) carries flow-dependent
  uncertainty that the disagreement of our deterministic centres (S²) misses. Adding `ens_sd` to the
  variance, σ² = exp(c + δ·log sd) + exp(d)·S², lowers the quantile score of temperature and wind.
* **Only change:** `ens_covariates[var]["var"] = ["ens_sd"]` for the target being tested (temperature and wind
  tested separately); everything else as in `main`.
* **Reference:** the current EMOS (`model` row of `main`), same cases.
* **Design and acceptance rule:** as for the wind-direction experiment (daily origins, all horizons, scores averaged
  per origin, 28-day block bootstrap; gain > 0 with CI lower bound > 0, 95 % coverage not worse by > 3 pp, gain
  positive in both halves of the tested period).
* **Prerequisite:** `research/check_ens_mean_archive.py` finds mean + spread **with lead-day columns**. If only
  short-lead (`past_days`) values exist, the experiment is not run (they would leak information).
* **Known risks (stated in advance):** the spread archive starts ~March 2026, so fewer than 52 weeks are testable
  (the test period is whatever the archive covers, stated in the result). The EMOS training rows from the same
  season in 2024/25 have no spread; a covariate with < 80 % coverage in the training rows is dropped by
  `forecast_ensemble` – if that happens for most origins the result is "not testable", not a tuning target.

## Experiment: time-varying solar effect (PV build-out) in the energy model (branch `exp/daniel/energy-nwp-delta`)

*Pre-registered 2026-12-01, before any result was computed. Follow-up declared in the experiment below.*

* **Motivation:** res_demand bias −1.9 GW (summer −2.7 GW, Fri 12/16 h −3.5 GW), demand summer −0.5 GW,
  coming from the weather regressors. Suspected cause: one constant solar coefficient over two years of
  training while installed PV grows, so the current solar effect is underestimated. Anchoring on the
  lag day (experiment below) removed the bias but added noise.
* **Hypothesis:** PV output ≈ capacity(t) × radiation. Adding the interaction
  `solar × (t − t_target) / 365.25` (years relative to the target day, so the solar coefficient is
  the one *at* the target day and the term is 0 for the forecast) lets the solar effect grow linearly
  over the training window and lowers the quantile score of res_demand (and demand).
* **Only change:** `cfg["energy_solar_trend"] = True` (one extra regressor for both targets; delta off;
  everything else as in `main`).
* **Reference:** current energy model (`model` row of `main`), same origins.
* **Design and acceptance rule:** as in the experiment below (52 Wednesdays, paired, 4-week block
  bootstrap; per target: gain > 0 with CI lower bound > 0, 95 % coverage not worse by > 3 pp, gain
  positive in both halves). Bias by season/horizon is a diagnostic only.
* **Known risk:** solar is near zero in winter evenings, so the term is identified mainly from summer
  middays; at 20 h it is mostly noise (one parameter more on ~100 rows).
* **Result (2026-12-01, `python research/exp_energy_nwp_delta.py --candidate solar_trend --offline`,
  52 origins, 312 cases per target):**
  * **res_demand:** QS 3.424 → 3.222, gain 0.203 (−5.9 %), 95 % CI [0.078, 0.333], candidate better on
    67 % of the Wednesdays. First half +0.194 [0.031, 0.391], second half +0.212 [0.043, 0.391].
    Coverage 95 %: 89.7 → 89.1 % (−0.6 pp), 50 %: 40.7 → 48.4 %. Gain at 12/16 h (h36 −15 %, h40 −13 %,
    h60 −7 %, CI > 0), none at 20 h (h44 −0.4 %, h68 +1.8 %, CI ∋ 0), as expected.
    Bias −1.88 → −0.47 GW (summer −2.71 → −0.78, Fri 12 h −3.62 → −0.98).
  * **demand:** QS 1.171 → 1.184 (+1.1 %), CI [−0.060, 0.025]: no gain.
  * Plausibility: the interaction is negative at 12/16 h (t ≈ −2.2 to −3.8), i.e. the solar effect on
    res_demand grows by ~12–15 % per year – the order of the German PV build-out; at 20 h t ≈ 0.
* **Decision: res_demand meets all three criteria → proposed for `main` as v6
  (`energy_solar_trend=["res_demand"]`, needs review, CONTRIBUTING.md). demand: rejected (no gain).**
  Caveats: one pre-registered test, but it is the second energy experiment on the same 52 weeks today
  (the first, below, failed). Restricting the term to 12/16 h was *not* tested and is not part of the
  proposal (would be a new experiment).
* **Review (2026-12-01, 17:46, before the freeze):** reviewed in person and approved by Carolin and Rodrigo
  (diff, this entry, tests); merged into `main` by Daniel as a fast-forward of `exp/daniel/energy-nwp-delta`.
  The rejected `energy_nwp_delta` code comes along but is switched off (`energy_nwp_delta=False`).

## Experiment: energy weather regressors as change against the lag day (branch `exp/daniel/energy-nwp-delta`)

*Pre-registered 2026-12-01, before any result was computed.*

* **Motivation (backtest 2026-12-02, 52 weeks):** res_demand is biased: mean obs − median −1.9 GW,
  −3.5 GW on Friday 12/16 h, −2.7 GW from March to October but −0.2 GW in winter; `lagonly` has no
  bias (+0.2 GW), so it comes from the weather regressors. Demand: −0.5 GW in summer. The lag weights
  are small (res_demand ≈ 0.1), so the level comes from intercept + weather *levels* fitted over two
  years – while installed PV keeps growing (suspected cause). Another team (RandomForestGump) uses
  weather as change relative to the lagged day (ΔT, ΔPV).
* **Hypothesis:** replacing each ECMWF regressor x(target slot) by Δx = x(target slot, lead day k) −
  x(last complete day, same hour, lead 0 = run of that day, available on the Wednesday) anchors the
  forecast to the observed recent level and lowers the quantile score of res_demand (and demand).
* **Only change:** `cfg["energy_nwp_delta"] = True` (features, lags, training rows, LOO residuals unchanged).
* **Reference:** current energy model (`model` row of `main`), same origins.
* **Design:** the 52 Wednesdays before 2026-12-02, six horizons, scores averaged per origin first;
  95 % circular block-bootstrap CI (28-day blocks, 2000 resamples). `research/exp_energy_nwp_delta.py`.
* **Acceptance rule, per target (res_demand primary, demand secondary):** adopt only if gain
  QS(ref) − QS(cand) > 0 with CI lower bound > 0, AND 95 % coverage not worse than the reference by
  more than 3 pp, AND the gain is positive in both halves of the year. Bias by season/horizon is a
  diagnostic only.
* **Known risk (stated in advance):** lead-0 forecasts for the lag day are a different lead than the
  target's (2–3 days); errors of both enter Δx. If the gain is only in summer, the next step is a
  PV-capacity trend, not a re-tuning of this one.
* **Result (2026-12-01, `python research/exp_energy_nwp_delta.py --offline`, 52 origins, 312 cases per target):**
  res_demand QS 3.424 → 3.674, gain −0.250 (−7.3 %), 95 % CI [−0.574, 0.097], candidate better on 46 %
  of the Wednesdays; negative in both halves, clearly worse on Saturday (h68: −24 %, CI < 0).
  demand QS 1.171 → 1.352, gain −0.182 (−15.5 %), CI [−0.405, −0.040]: significantly worse.
  Coverage 95 %: res_demand 89.7 → 90.1 %, demand 89.7 → 86.5 %.
  Diagnostic: the bias does disappear (res_demand −1.88 → +0.43 GW; Fri 12 h −3.62 → −0.04 GW;
  summer −2.71 → −0.84 GW), but in winter it flips to +3.05 GW.
* **Decision: rejected** (fails the gain criterion for both targets). Interpretation: anchoring on the
  lag day removes the level bias, but Δx adds the forecast error of the lag day and the day-to-day noise
  of a single Tuesday; this costs more than the bias. The bias is real but is not what drives the score.
  Code stays on the branch behind `energy_nwp_delta=False`. Next (pre-declared): a PV-capacity trend /
  recency weighting for the solar coefficient instead of anchoring on one day.

## Experiment: quantile regression for res_demand (branch `exp/daniel/qr-res-demand`, code not merged)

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
* Wind is our weakest target in every week so far (skill −0.14 to 0.15 vs. climatology).
* **v5 for this submission: wind direction in the wind EMOS** (experiment below, accepted).
  Merged into `main` on 2026-12-01 together with the restructure and Rodrigo's commits of 15:08.
* **v6 for this submission: solar × trend for res_demand** (experiment above, accepted, reviewed in person by
  Carolin and Rodrigo, merged 2026-12-01 before the 18:00 freeze). Changes against 2026-11-25 (v4):
  wind (v5, direction) and res_demand (v6, solar trend); demand and temperature unchanged.
* Caveat: `full_lag1` (commit `f542e0c`) was dropped by the merge; it is not used by the config.

## 2026-11-25

Submitted `submissions/2026-11-25/20261125_MonteCarloMafia.csv` (added 2026-12-01). Producing
commit/config not recorded – **reconstructed 2026-12-01: v4** (re-running 2026-11-25 with the v4 config
reproduces the file up to 0.06 °C / 0.07 m/s for the weather targets; the v3 config differs by 0.97 °C and
v5 by 1.03 m/s; energy differs up to 1.7 GW for res_demand, probably SMARD revisions). Out-of-sample mean skill 0.64 (demand 0.92,
res_demand 0.75, temperature 0.77, wind 0.15). Coverage 50 %: 33 %, 95 %: 96 % – the central
intervals look too narrow (one week, 24 cases).

## 2026-11-18

Submitted `submissions/2026-11-18/20261118_MonteCarloMafia.csv` (added 2026-12-01). Producing
commit/config not recorded – TO CONFIRM; code on `main` at the time: v2 config (ECMWF regressors for
energy, enhanced `lag2` weather model), commits `399a1d4` / `9060274`. Out-of-sample mean skill 0.53
(demand 0.80, res_demand 0.75, temperature 0.50, wind 0.07).

## 2026-11-11

Submitted `submissions/2026-11-11/20261111_MonteCarloMafia.csv` (Rodrigo's archive, confirmed
2026-12-01; producing commit not recorded). Out-of-sample mean skill 0.35 (demand 0.78,
res_demand 0.41, temperature 0.20, wind 0.01).
Two other forecasts for this date were made but not uploaded (`reports/previews/`): the week-2
pipeline run (skill 0.34) and the week-3 improved run with ECMWF `nwp_normal` / `nwp_truncnorm`
weather models (0.22; temperature 0.65 but wind −0.25, res_demand −0.32).

## 2026-11-04

Submitted `submissions/2026-11-04/20261104_MonteCarloMafia.csv` (Rodrigo's archive, confirmed
2026-12-01): baseline OLS lag models (energy: last complete day + one week earlier; weather:
same-hour lag, seasonal window). Out-of-sample mean skill 0.38 (demand 0.71, res_demand 0.67,
temperature 0.28, wind −0.14). A local re-run with the template name (`reports/previews/`) was not uploaded.
