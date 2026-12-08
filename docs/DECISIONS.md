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

## Experiment: capacity-weighted wind regions incl. offshore for res_demand (branch `exp/carolin/wind-regions`)

*Pre-registered 2026-12-08 (Carolin), before any result of the candidate was computed.*

* **Motivation:** diagnostics of the current model (v6) on the 52 Wednesdays before 2026-12-02, without holidays:
  the res_demand QS is 2.26 / 2.68 / 4.04 for low / medium / high forecast wind power. Lead-0 weather instead
  of lead 2/3 only lowers the QS from 2.99 to 2.68, so most of the error is not forecast error. `wind_power` is
  the plain mean of 5 onshore points; about 40 % of the installed capacity (North and Baltic Sea, NW, RP, SL, HE,
  BY, BW) is in regions without a point, while Rostock has 20 % of the weight for about 5 % of the capacity.
* **Hypothesis:** a wind power proxy that follows the location of the turbines lowers the res_demand QS.
* **Only change:** `cfg["energy_wind_regions_on"] = True`: 26 points in 11 regions, power curve per point, equal
  weights within a region, regions weighted by installed capacity (2026-06-30: 69.95 GW onshore, 10.82 GW
  offshore). Still one regressor `wind_power`, no extra parameter. demand does not use wind and is unchanged.
  Points and weights were fixed from the capacity statistics, not tuned on scores.
* **Reference:** current model of `main` (v6, incl. `energy_solar_trend=["res_demand"]`), same origins.
* **Design:** the 52 Wednesdays before 2026-12-02 (as in the experiments below), six horizons, scores averaged per
  origin first; 95 % circular block-bootstrap CI (4-week blocks, 2000 resamples).
  `python research/exp_wind_regions.py --date 2026-12-02 --offline`.
* **Acceptance rule:** adopt only if gain QS(ref) − QS(cand) > 0 with CI lower bound > 0, AND 95 % coverage not
  worse than the reference by more than 3 pp, AND the gain is positive in both halves of the year.
  Horizon, season, wind-tercile and no-holiday breakdowns are diagnostics only.
* **Known risks (stated in advance):** capacities of mid-2026 are applied to the whole training period (slight
  look-ahead; the shares should change less than the total); one onshore power curve for all turbines, also
  offshore; curtailment is ignored; the motivation comes from the same 52 weeks, which were already used
  for several energy experiments.
  If it fails, points and weights are not re-tuned on these weeks.
* **Result (2026-12-08, code and points of commit `651606a`, 52 origins, 312 cases):**
  QS 3.222 → 2.806, gain 0.415 (−12.9 %), 95 % CI [0.192, 0.695], candidate better on 75 % of the Wednesdays.
  First half +0.350 [0.175, 0.529], second half +0.481 [0.108, 0.971].
  Coverage 95 %: 89.1 → 91.7 % (+2.6 pp), 50 %: 48.4 → 48.4 %.
  Diagnostics: lower QS at every horizon (−9 to −21 %; CI includes 0 at h36 and h40) and in every wind tercile
  (low −12 %, medium −19 %, high −13 %); without holidays 2.960 → 2.550 (−13.9 %). Mean training R² 0.839 → 0.881
  with the same training rows (89 on average). The bias is unchanged (−0.47 → −0.48 GW).
  High wind stays the weak spot: QS 3.27, 50 % coverage 34 % (reference 39 %), 95 % coverage 89 %.
* **Decision: all three criteria met → switched on in `main` as v7 on 2026-12-08 (Carolin; no separate PR review).**
  Full pipeline backtest with the switch on/off: demand, temperature and wind are identical. Correction: the pre-registered text said 24 points; the config of that commit has 26 (text fixed, points unchanged).
* **Re-scored with the evaluation rule of 2026-12-08 (below):** that rule reached this branch only after the result
  above was known; same cases, no refit, `stats`/checks of `research/rescore_energy.py`. Primary set (285 cases): QS 2.960 → 2.550
  (+13.9 %), 95 % CI [0.173, 0.719]; halves +12.2 % / +15.2 %; coverage 95 % 91.2 → 94.0 %; winter (66 cases)
  +14.9 %, CI [0.324, 0.699]. **All four checks passed, decision unchanged.** Re-running on the merged code gives
  identical cases.

## Evaluation rule for energy experiments (fixed 2026-12-08, before re-scoring anything)

* **Why:** the course schedule (kick-off slides) has submissions until 2027-02-10, a Christmas break
  2026-12-23 … 2027-01-06 and no submission whose Fri/Sat targets are holidays. All remaining live
  targets are ordinary winter days (Dec–Feb). The diagnostic of 2026-12-07 showed that holiday
  targets dominate the backtest QS of demand and the apparent lower-tail problem – they are noise for
  decisions about days we actually forecast.
* **Primary evaluation set (energy):** target days that are not holidays (`is_special_day`) and not in
  23.12.–06.01. Cases whose *lag* day is a holiday stay in (that can happen live).
* **Acceptance (per target):** on the primary set as before – gain > 0 with 95 % CI lower bound > 0
  (4-week block bootstrap), 95 % coverage not worse by > 3 pp, gain positive in both halves – **plus**
  winter (target month Dec, Jan, Feb, primary set) not significantly worse (winter CI upper bound > 0).
* **Applies retroactively to every energy experiment, including the accepted v6**, by re-scoring the
  stored `cases.csv` (`research/rescore_energy.py`, no refit). A decision that flips counts as weak
  evidence (one more look at the same weeks); a flip to "accepted" needs review like any change, and
  a failing v6 has to be reported and discussed just the same. Weather experiments are unaffected.
* **Re-scoring result (2026-12-08, `python research/rescore_energy.py`,
  `runs/experiments/rescore_2026-12-08.csv`): no decision changes.**

  | experiment | target | gain primary set | 95 % CI (QS units) | winter gain | decision |
  |---|---|---|---|---|---|
  | delta vs v5 | res_demand / demand | −9.8 % / −17.3 % | [−0.64, 0.03] / [−0.26, −0.07] | −20 % / −28 % | reject / reject |
  | **solar_trend (v6) vs v5** | **res_demand** | **+6.5 %** | **[0.068, 0.345]** | +1.7 % (CI ∋ 0) | **accept (v6 holds)** |
  | solar_trend vs v5 | demand | −2.0 % | [−0.06, 0.02] | −0.5 % | reject |
  | QR vs v5 | res_demand | −4.8 % | [−0.24, −0.08] | −8 % | reject |
  | hetero vs v6 | res_demand / demand | +0.4 % / −2.8 % | [−0.04, 0.07] / [−0.06, −0.00] | +0.6 % / −8.6 % | reject / reject |
  | aci vs v6 | res_demand / demand | −0.9 % / −0.7 % | CI ∋ 0 | +0.9 % / +1.2 % | reject / reject |
  | hetero+aci vs v6 | res_demand / demand | −0.1 % / −4.0 % | CI ∋ 0 / < 0 | −0.7 % / −7 % | reject / reject |
  | multimodel vs v6 | res_demand / demand | +0.8 % / +1.6 % | [−0.17, 0.26] / [−0.007, 0.033] | +0.9 % / +2.1 % | reject / reject |

  Without holidays the v6 gain for res_demand is slightly larger (+6.5 % vs +5.9 %), both halves
  positive, coverage −0.7 pp; in winter it neither helps nor hurts significantly (solar is small
  then). The closest miss stays multimodel for demand (CI lower bound −0.007).

## Experiment: multi-model weather regressors for the energy model (branch `07.12-Daniel-New-Model-Ideas`)

*Pre-registered 2026-12-07, before any result was computed (the downloads were still running).*

* **Motivation (diagnostics of 2026-12-07, `research/diag_energy_oracle.py`, not candidates):**
  * Running the energy model with ECMWF at lead 0 (≈ observed weather) instead of the real lead lowers
    the res_demand QS from 3.223 to 2.939 (−9 %), but not the demand QS (1.180 → 1.199). Better
    weather input can help res_demand only.
  * Holiday target days (26.12., Good Friday, 1 May, …) carry ~30 % of the demand QS and create
    most of the "too many observations below q0.025" (demand 5.6 % → 2.9 % without them,
    res_demand 6.9 % → 4.7 %). The team does not submit for holidays, so they are noise for decisions.
* **Hypothesis:** the equal-weight mean of several weather models is a more accurate regressor than
  ECMWF IFS alone (forecast combination) and lowers the res_demand QS.
* **Only change:** `cfg["energy_nwp_models"]` = ECMWF IFS + every further Open-Meteo model of
  `ens_models` whose archive covers ≥ 90 % of the hours 2024-01-01…2026-12-06 for every energy
  feature at lead days 2 and 3 (inclusion rule fixed before results; models are averaged point by
  point first, then over the models available at that time). Weights equal, no tuning, no selection
  by score. The regressor definitions and everything else stay as in `main` (v6).
* **Reference:** current `main` (v6), same origins.
* **Evaluation:** 52 Wednesdays, paired, 4-week block bootstrap. **Primary set: target days that are
  not holidays** (`is_special_day` false), because live targets are never holidays; all days are
  reported as secondary. Acceptance per target as before (gain > 0 with CI lower bound > 0, 95 %
  coverage not worse by > 3 pp, gain positive in both halves) on the primary set.
  res_demand is the target of the hypothesis; demand is evaluated with the same rule but not expected
  to gain (see diagnostic).
* **Known risks:** some models have shorter archives or gaps (the mean then mixes model sets over
  time); 100 m wind is interpolated differently by the models; sixth experiment on the same weeks.
* **Inclusion (rule applied by the script, `coverage.csv`):** ICON-EU and GFS (≥ 95 % for every
  feature) → candidate = mean of ECMWF IFS, ICON-EU, GFS. Excluded: ARPEGE and GEM (no / almost no
  100 m wind), UKMO (no radiation), AIFS (archive 61 %), JMA (no 100 m wind).
* **Result (2026-12-07, `python research/exp_energy_multimodel.py --offline`, 52 origins; primary set
  279 non-holiday cases per target; `runs/experiments/energy_multimodel/`):**
  * **res_demand:** QS 2.957 → 2.932 (+0.8 %), 95 % CI [−0.170, 0.259], wins on 49 % of the Wednesdays;
    first half −5.0 %, second half +5.4 %; horizons mixed (h36 −14 %, h40 +10 %). Coverage 95 % 91.4 →
    91.0 %. All days: ±0.0 %.
  * **demand:** QS 0.879 → 0.866 (+1.6 %), 95 % CI [−0.007, 0.033], wins on 71 % of the Wednesdays,
    positive in both halves (+1.5 %, +1.7 %); coverage 95 % 92.5 → 91.8 %. CI lower bound < 0.
* **Decision: rejected for both targets** (CI lower bound not > 0). res_demand: no evidence at all –
  the oracle ceiling (−9 %) is not reached by averaging models. demand: consistent but small and not
  significant (and the oracle says weather is not the bottleneck for demand). Code stays on the branch,
  switched off (`energy_nwp_models=None`); the downloaded ICON-EU/GFS/… energy archives are in `data/`.

## Experiment: calibration of the energy intervals (branch `07.12-Daniel-New-Model-Ideas`)

*Pre-registered 2026-12-07, before any result was computed.*

* **Motivation:** energy intervals are too narrow in winter (95 % coverage 83–85 %, 50 % about 36 %) and
  their width hardly follows the weather situation: the residual quantiles are one pooled set from the
  last ~104 same-weekday rows, all seasons mixed.
* **Candidate A – `hetero` (weather- and season-dependent width):** location-scale residuals. After the
  v6 mean regression, regress log(|LOO residual| + 0.01·sd) on a small fixed set of scale covariates
  W = (sin, cos of day of year, wind_power forecast for res_demand / hdd forecast for demand); the
  standardised residuals e/ŝ give the empirical quantiles, the forecast is μ + ŝ(w_new)·quantile.
  Fixed specification, no tuning. (Implementation detail added before the run: ŝ(w_new) is clipped to
  the range of the fitted ŝ_i, so the width is never extrapolated.)
* **Candidate B – `aci` (adaptive conformal, Gibbs & Candès 2021):** per target and quantile level the
  nominal level is adjusted after every past case, τ ← τ + γ(τ_nom − 1{y < q}), γ = 0.01, clipped to
  [0.005, 0.995]; the forecast uses the empirical residual quantile at the adjusted level. Updates use
  only cases observed before the forecast Wednesday (all six horizons of earlier origins). Warm-up: the
  26 Wednesdays before the evaluation window. Fixed γ, no tuning.
* **Candidate C – `hetero+aci`:** both together.
* **Reference:** current `main` (v6), same origins.
* **Design and acceptance rule:** as before (52 Wednesdays, paired, 4-week block bootstrap; per target
  and candidate: gain > 0 with CI lower bound > 0, 95 % coverage not worse by > 3 pp, gain positive in
  both halves). Winter/summer coverage and quantile hit rates are diagnostics.
  If several candidates pass, the stateless `hetero` is preferred unless a more complex one beats it in
  a paired comparison with CI lower bound > 0.
* **Known risks:** three candidates × two targets on the same 52 weeks (multiple testing – a borderline
  pass counts as weak evidence); log-|residual| regression on ~100 rows is noisy; ACI with weekly
  origins has only ~6 updates per week and may react slowly.
* **Result (2026-12-07, `python research/exp_energy_calibration.py --offline`, 51 scored origins
  + 26 warm-up, 306 cases per target; `runs/experiments/energy_calibration/`):**

  | target | candidate | QS ref → cand | gain | 95 % CI | cov95 ref → cand | winter cov95 |
  |---|---|---|---|---|---|---|
  | res_demand | hetero | 3.223 → 3.220 | +0.1 % | [−0.051, 0.060] | 89.2 → 88.9 % | 86.5 → 93.8 % |
  | res_demand | aci | 3.223 → 3.242 | −0.6 % | [−0.072, 0.043] | 89.2 → 91.8 % | 86.5 → 91.7 % |
  | res_demand | hetero+aci | 3.223 → 3.228 | −0.1 % | [−0.084, 0.086] | 89.2 → 91.2 % | 86.5 → 95.8 % |
  | demand | hetero | 1.180 → 1.210 | −2.5 % | [−0.066, −0.003] | 89.5 → 85.9 % | 82.3 → 70.8 % |
  | demand | aci | 1.180 → 1.170 | +0.9 % | [−0.023, 0.051] | 89.5 → 90.5 % | 82.3 → 84.4 % |
  | demand | hetero+aci | 1.180 → 1.213 | −2.7 % | [−0.067, 0.002] | 89.5 → 88.6 % | 82.3 → 78.1 % |

  * res_demand `hetero` does what it should for the *coverage* (wider in winter: mean 95 % width
    23.2 → 30.8 GW, coverage 86.5 → 93.8 %; narrower in summer) but the quantile score does not move:
    the score is dominated by the median error, not by the tails.
  * demand `hetero` is significantly worse (the hdd-based scale makes winter intervals *narrower*).
  * ACI: no gain; demand second half significantly worse. The adjusted levels drift (res_demand
    q0.025 → 0.008), i.e. it mainly widens the lower tail.
  * Diagnostic (reference): share of observations below q0.025 is 6.9 % (res_demand) and 5.6 %
    (demand) instead of 2.5 %; the upper tail is fine (96.1 %, 95.1 % below q0.975). The miscalibration
    is a **lower-tail** problem, not a symmetric width problem.
* **Decision: all candidates rejected** (no CI lower bound > 0). Code stays on the branch, switched off
  (`energy_hetero_scale=None`); nothing for `main`. Possible follow-up (would be a new experiment):
  an asymmetric correction of the lower tail only.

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
