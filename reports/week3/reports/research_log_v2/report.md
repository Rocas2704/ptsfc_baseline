# PTSFC 2026/27 | Research log

**Version 2.0 — 10 November 2026 | Team MonteCarloMafia**

Probabilistic Time Series Forecasting Challenge. Baseline report and incremental research log. Initial forecast date: 4 November 2026. Next prepared forecast date: 11 November 2026. Results snapshot: 2026-11-10T13:09:10.937526+00:00.

**Current status.** The project now compares the original observation-based baseline with additional lags, full-history/Fourier weather specifications, rolling calibration, and external numerical weather forecasts. The selected temperature model is Gaussian calibration of a deterministic ECMWF forecast; selected wind forecasts use a normal distribution truncated below zero. On the final 13 chronological validation weeks, mean weekly quantile score is reduced by approximately 45.2% for temperature and 31.0% for wind relative to the observation-only baseline. Both energy targets retain their baseline specifications. These are exploratory backtest findings, not verified competition leaderboard gains or evidence from an untouched research holdout.

## 1 Forecasting task, targets and scoring

Each Wednesday we forecast German electricity demand, residual demand, Frankfurt Airport 2-m temperature and 10-m wind speed at course horizons \(h\in\{36,40,44,60,64,68\}\). Energy targets are Friday/Saturday local-time hours ending 12, 16 and 20. The weather implementation uses Thursday 00 UTC plus the listed horizon, giving Friday/Saturday 12, 16 and 20 UTC. Energy timestamps use Europe/Berlin, including daylight-saving changes. These two timestamp conventions must not be interchanged.

For each target and horizon the submission contains quantiles \(\mathcal T=\{0.025,0.25,0.50,0.75,0.975\}\). The CSV has 24 rows and five quantile columns: 120 numerical forecasts. Quantiles must be finite and nondecreasing; wind quantiles must be nonnegative.

The course score is the mean of the five doubled pinball losses:

$$
\operatorname{QS}(\mathbf q,y)=\frac{1}{5}\sum_{\tau\in\mathcal T}2\bigl(\tau-\mathbf 1\{y<q_\tau\}\bigr)(y-q_\tau).
$$

Lower scores are better. Bias is \(\operatorname{mean}(y-q_{0.5})\): positive bias indicates underprediction. Central 50% and 95% coverages are empirical fractions of observations inside the corresponding quantile intervals. Absolute QS values have different units across targets and cannot be directly ranked across variables.

## 2 Data sources and original baseline

Energy observations are hourly SMARD data, with configured history starting 1 January 2020. Weather observations are DWD station 1420, Frankfurt Airport. The pipeline cleans and caches these observations, handles timestamps, and evaluates forecasts against the observed targets. The loaders are data infrastructure rather than separate statistical forecasting models.

For each energy weekday/hour slot, the baseline estimates a separate OLS regression using up to 104 matching weekly observations, excluding configured holiday and Christmas/New Year training rows:

$$
Y_{d,j}=\beta_{0,j}+\beta_{1,j}Y_{d-k,j}+\beta_{2,j}Y_{d-\ell,j}+\varepsilon_{d,j}.
$$

Normally \(k=3\) days for Friday and \(k=4\) for Saturday, based on a complete Tuesday; \(\ell=7\) days normally. If observations are delayed, the implementation adjusts the lag to the last complete day and chooses a sufficiently old matching weekly lag. These are targeted lag regressions, not conventional AR(2) models. The reference uses empirical quantiles of the last 20 matching weekday/hour values.

The weather baseline uses one available same-hour daily lag and up to ten years of observations restricted to a seasonal window of approximately plus/minus 30 calendar days around the target day of year:

$$
Y_T=\beta_0+\beta_1Y_{T-k\,\mathrm{days}}+\varepsilon_T.
$$

The weather reference is seasonal climatology. Both baseline families construct predictive quantiles from OLS fitted values plus empirical in-sample residual quantiles:

$$
q_{\tau,T}=\widehat\mu_T+s\widehat Q_\tau(\widehat\varepsilon).
$$

Spread multipliers are 1.25 for demand, 1.20 for residual demand and 1.00 for both weather targets. Wind quantiles are clipped at zero. Seasonal sampling and rolling estimation do not establish stationarity; no explicit stationarity test or differencing step is performed.

### Archived initial baseline results

The following table is recomputed from the archived 4 November backtest, rather than copied from prose. Its origins are 05 November 2025--28 October 2026. It contains 2,494 scored model/reference rows. Gains here are against the course/seasonal reference, not against the lag baseline used in later tables.

| Target | Model QS | Ref. QS | Gain | Bias | Cov. 50% | Cov. 95% | N/model |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Demand | 1.494 | 3.229 | 53.7% | +0.218 | 46.2% | 90.7% | 312 |
| Residual demand | 6.156 | 8.442 | 27.1% | +0.957 | 51.3% | 95.2% | 312 |
| Temperature | 2.020 | 2.216 | 8.8% | +0.984 | 45.8% | 90.7% | 312 |
| Wind | 0.918 | 0.927 | 0.9% | +0.349 | 48.2% | 95.5% | 311 |

![Archived initial baseline: QS by horizon against the reference. This is the original November 4 plot and refers to the original observation cache and evaluation period.](figures/initial_quantile_score.png)

## 3 Incremental research log: what was tested

### Weather lags, training windows and annual seasonality

Five observation-only weather specifications were evaluated on matching cases. W0 is the seasonal one-lag baseline; W1 adds a second daily lag; W2a uses the full ten-year sample with two lags; W2b adds annual sine/cosine terms to W2a; W2c uses one lag plus those Fourier terms on the full sample. Their uncertainty layer remains empirical regression-residual quantiles.

The following are paired weekly results from the earlier five-model experiment, covering 05 November 2025--28 October 2026. They belong to a different saved run from the ECMWF evaluation. Near-1% improvements against W0 had exploratory intervals crossing zero; the full-history temperature model without seasonal adjustment was substantially worse. Adding Fourier terms repaired much of that loss, but did not establish superiority over the original seasonal baseline.

| Target | Model | W0 QS | Candidate QS | Gain | Weekly gain 95% CI |
| --- | --- | --- | --- | --- | --- |
| Temperature | W1 | 2.020 | 2.009 | +0.56% | [-0.027, +0.055] |
| Temperature | W2a | 2.020 | 2.263 | -12.04% | [-0.416, -0.071] |
| Temperature | W2b | 2.020 | 2.000 | +0.98% | [-0.068, +0.108] |
| Temperature | W2c | 2.020 | 2.004 | +0.81% | [-0.077, +0.103] |
| Wind | W1 | 0.918 | 0.918 | -0.00% | [-0.005, +0.005] |
| Wind | W2a | 0.918 | 0.910 | +0.85% | [-0.020, +0.038] |
| Wind | W2b | 0.918 | 0.924 | -0.73% | [-0.021, +0.008] |
| Wind | W2c | 0.918 | 0.927 | -1.03% | [-0.024, +0.005] |

![Earlier observation-only temperature experiment: cumulative paired weekly QS advantages against W0. These are historical experiment results, not the ECMWF validation period.](figures/lag_temperature_comparison.png)

### Enhanced energy and rolling calibration

The enhanced energy regression adds 14- and 21-day weekly lags and annual Fourier features to recent-load predictors. It is evaluated alongside the baseline but is not automatically selected for submission.

Two lightweight calibration candidates use the preceding 26 weeks of past out-of-sample forecasts, pooling horizons within each target. Bias correction shifts every baseline quantile by the median error. Quantile-specific correction shifts each quantile by the matching empirical quantile of its past forecast error:

$$
q^{\mathrm{bias}}_{\tau,T}=q^B_{\tau,T}+\operatorname{median}_{i\in\mathcal H_T}(y_i-q^B_{0.5,i}),\qquad
q^{\mathrm{cal}}_{\tau,T}=q^B_{\tau,T}+\widehat Q_\tau\{y_i-q^B_{\tau,i}:i\in\mathcal H_T\}.
$$

The implementation sorts corrected quantiles and clips wind at zero. At least 48 usable cases are required; otherwise a flagged baseline fallback is used. These corrections did not deliver stable validation improvements. In particular, a positive full-year temperature bias was not a sufficient reason to add a fixed full-year bias adjustment: that would use outcomes unavailable at earlier origins.

## 4 External forecast information and selected weather models

The main change is the predictor information. We retrieve ECMWF IFS forecasts through Open-Meteo's Single Runs API for the station location, approximately 50.0261 N, 8.5431 E. Requests specify initialization time, Celsius and m/s. Each historical Wednesday uses the preceding Tuesday 00 UTC run, with an assumed conservative 12-hour publication allowance. Initialization time is not itself a publication timestamp. A stitched historical weather series or realized future weather is not substituted for a fixed-origin forecast.

### Temperature: Gaussian forecast calibration

Let \(f_{T,h}\) denote the deterministic ECMWF temperature forecast for the target time. The selected specification is

$$
Y^{\mathrm{temp}}_{T,h}\mid f_{T,h}\sim\mathcal N(a_T+b_Tf_{T,h},c_T),\qquad
q_{\tau,T,h}=a_T+b_Tf_{T,h}+\sqrt{c_T}\,\Phi^{-1}(\tau).
$$

The intercept corrects location bias, the slope adjusts the forecast response, and the variance represents remaining forecast uncertainty. Each week's calibration parameters are shared across all six horizons; the ECMWF predictor changes by target time. Variance is constant across those horizons within that fit, not a forecast-state-dependent ensemble variance.

### Wind: truncated-normal forecast calibration

For deterministic ECMWF 10-m wind forecast \(g_{T,h}\), the selected specification is

$$
Y^{\mathrm{wind}}_{T,h}\mid g_{T,h}\sim\operatorname{TN}_{[0,\infty)}(\mu_{T,h},c_T),\qquad
\mu_{T,h}=a_T+b_Tg_{T,h}.
$$

With \(\sigma_T=\sqrt{c_T}\), its conditional quantile is

$$
q_{\tau,T,h}=\mu_{T,h}+\sigma_T\Phi^{-1}\!\left[\Phi\!\left(-\frac{\mu_{T,h}}{\sigma_T}\right)+\tau\left\{1-\Phi\!\left(-\frac{\mu_{T,h}}{\sigma_T}\right)\right\}\right].
$$

Truncation removes negative wind speeds and renormalizes the distribution. The location of the underlying normal is not generally the mean or median after truncation. A lognormal alternative was also evaluated.

### Estimation and uncertainty

For temperature and wind separately, parameters are refitted each week using the preceding 26 weeks of forecasts matched to DWD outcomes. The objective is the mean of the submitted five-quantile scores, rather than OLS or maximum likelihood. The implementation uses bounded numerical optimization with \(-30\le a\le30\), \(0\le b\le3\) and \(0.0025\le c\le100\). If the numerical result fails to improve the initialization, the initialization is retained. At least 48 earlier realized cases are required.

An empirical-error alternative adds quantiles of earlier ECMWF forecast errors to the current deterministic forecast. It provides an additional benchmark for the distributional assumptions. There is no clean scored raw-ECMWF probabilistic benchmark in this run, so the reported gains cannot be decomposed into the effect of ECMWF information and the additional effect of calibration alone.

### Ensemble work: implemented, awaiting historical evidence

Current ECMWF member forecasts are archived and their empirical quantiles are saved as a research candidate. The calibration code supports variance \(c_T+d_Ts^2_{T,h}\) when historical ensemble spreads are available. However, the public member endpoint has short historical retention and the project has no long issuance archive. The selected models therefore set \(d_T=0\): the 45.2% and 31.0% gains are from calibrated deterministic forecasts, not from calibrated ensemble spread. Contemporary members are never used to manufacture historical ensemble predictions.

## 5 Regional weather experiment for energy

The energy experiment uses the same fixed-run ECMWF forecasts at six German regional locations. Predictors are unweighted regional mean temperature, mean cubed 100-m wind speed capped at 25 m/s before cubing, and mean shortwave radiation. These are weather proxies; they are not power-capacity-weighted wind/solar generation forecasts or operator load forecasts.

For each energy target, a ridge regression corrects the baseline median error using standardized regional predictors pooled across horizons. The penalty is fixed at 10 and the intercept is unpenalized. At least 60 past cases are needed. Quantiles combine the corrected median with centered quantiles of earlier out-of-sample baseline errors; the uncertainty layer does not use the ridge model's shrunken in-sample residuals.

For residual demand the development gain was encouraging, but later validation gain was uncertain and 95% coverage fell below 90%. For demand the regional correction worsened validation scores. Both energy baselines were retained. Ordinary SMARD operator consumption/generation forecasts are day-ahead products: eventual Friday/Saturday forecasts must not be imported as though they had been known on Wednesday.

## 6 Backtest design, matching and model selection

The improved run evaluates 52 Wednesdays, 12 November 2025--04 November 2026, after 26 warmup origins. The first 39 evaluation weeks are development; the last 13 are chronological validation, 12 August 2026--04 November 2026. Calibration continues updating during validation using only earlier outcomes, as it would in weekly operation. An outcome becomes available for calibration no earlier than 24 hours after its valid time. This is an assumption for calibration outcomes, not a reconstruction of every original predictor's publication time.

The June 24, 2026 fixed-run weather forecasts are missing at all six target horizons. Those cases are excluded from both sides of the corresponding comparisons. Full-period weather comparisons therefore contain 51 weeks; there is also one missing realized wind observation. All validation comparisons in the main weather table have 13 weeks and 78 cases per model.

For paired inference, horizon scores are averaged within each Wednesday before taking baseline-minus-candidate score differences. Exploratory 95% intervals use 3,000 circular moving-block bootstrap samples with four-week blocks. They are intervals for mean weekly QS advantage, not for percentage gain, and are not adjusted for model search or multiple comparisons.

The development gate requires at least 24 weeks, at least 2% score gain, a positive bootstrap lower bound and no calibration fallback rows. The best eligible development candidate is checked on at least eight later validation weeks, requiring positive score gain and a positive lower bound. In both splits 95% coverage must be at least 90%, and its absolute deviation from nominal 95% must be no more than three percentage points worse than the paired baseline's deviation. A failed validation gate retains the baseline rather than choosing the best-looking validation winner.

These are deployment heuristics, not preregistered confirmatory tests. The year had already been explored in earlier experiments; the coverage guard was refined after observing an energy candidate's undercoverage. In addition, early ECMWF native archive data may include retrospective hindcasts. An operational-period sensitivity table is supplied separately. Selection is not claimed to have been validated using only an untouched operational archive.

## 7 Results: chronology, calibration and interpretation

### Final 13-week weather validation

| Target | Baseline QS | Calibrated QS | Gain | N/model | Weekly gain 95% CI |
| --- | --- | --- | --- | --- | --- |
| Temperature | 1.8963 | 1.0387 | 45.22% | 78 | [+0.530, +1.272] |
| Wind | 1.2647 | 0.8729 | 30.98% | 78 | [+0.152, +0.633] |

The temperature reduction is 100 times \(1-1.0387/1.8963\), approximately 45.2%. For wind it is 100 times \(1-0.8729/1.2647\), approximately 31.0%. These are reductions in a probabilistic score against our observation-only baseline, not percentages of correct forecasts, and not gains against the course's external ensemble benchmark. Both exploratory weekly-gain intervals are positive on this validation segment. The finite sample and adaptive research history still limit confirmatory interpretation.

![Final 13-week chronological validation: matched weekly mean QS for baseline and selected weather models. The gain labels refer only to this segment.](figures/validation_scores.pdf)

| Target | Model | Bias | Cov. 50% | Cov. 95% |
| --- | --- | --- | --- | --- |
| Temperature | Baseline | +0.165 | 46.2% | 92.3% |
| Temperature | Calibrated ECMWF | -0.265 | 59.0% | 92.3% |
| Wind | Baseline | +1.244 | 41.0% | 82.1% |
| Wind | Calibrated ECMWF | +0.458 | 38.5% | 91.0% |

Temperature's 95% coverage is unchanged at approximately 92.3%; wind's rises from approximately 82.1% to 91.0%. Neither model is perfectly calibrated. In particular, selected wind 50% coverage is only approximately 38.5% in validation, despite better 95% coverage and a lower QS. Sharpness and multiple quantile levels must therefore be assessed together rather than declaring calibration solved.

### Full-period matched comparisons

| Target | Model | QS | Gain | Bias | Cov. 50% | Cov. 95% | N/model |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Demand | baseline | 1.4931 | 0.00% | +0.225 | 46.2% | 90.7% | 312 |
| Demand | selected | 1.4931 | 0.00% | +0.225 | 46.2% | 90.7% | 312 |
| Residual demand | baseline | 5.9750 | 0.00% | +0.648 | 52.2% | 95.8% | 312 |
| Residual demand | selected | 5.9750 | 0.00% | +0.648 | 52.2% | 95.8% | 312 |
| Temperature | baseline | 1.8782 | 0.00% | +0.830 | 47.1% | 93.1% | 306 |
| Temperature | selected | 1.0056 | 46.46% | +0.132 | 46.7% | 92.5% | 306 |
| Wind | baseline | 0.9379 | 0.00% | +0.348 | 46.9% | 94.1% | 305 |
| Wind | selected | 0.7434 | 20.73% | +0.271 | 55.4% | 94.1% | 305 |

These full-period numbers pool available case scores within each target, whereas the headline validation gains average scores within each Wednesday first. The periods and, where horizons are missing, the weighting differ. Full-period retrospective plots use the final chosen specification at earlier origins; they are comparisons of model specifications rather than a simulation of a selection rule known before the year began. Energy rows are identical because baseline is still selected for both targets.

![Mean QS by horizon, in the original pipeline layout. Blue is the baseline and purple is the final selected specification. Both use identical cases within each target; the figure covers the full available evaluation period.](figures/comparison_quantile_score.png)

![Central 50% and 95% coverage by horizon on matched cases. Dashed lines show nominal coverage. These full-period empirical coverages are not the final 13-week table.](figures/comparison_coverage.png)

![Quantile reliability on full-period matched cases. The diagonal is nominal calibration. Five submitted quantiles do not identify a full predictive CDF or justify a continuous PIT histogram.](figures/comparison_reliability.png)

![Horizon 36: baseline versus selected intervals on identical historical dates and shared vertical scales. Black/red dots are realizations; red denotes an observation outside the 95% interval. Thick bars are 50% intervals and light bars are 95% intervals. Energy specifications remain unchanged.](figures/interval_comparison.png)

### Candidate comparisons and unsuccessful experiments

| Target | Candidate | Dev. gain | Val. gain | Val. 95% cov. | Val. weekly gain CI |
| --- | --- | --- | --- | --- | --- |
| Demand | energy_weather | +1.15% | -31.96% | 93.6% | [-0.500, -0.129] |
| Demand | enhanced | -1.50% | +18.45% | 98.7% | [+0.105, +0.266] |
| Demand | rolling_bias | -2.98% | -2.27% | 96.2% | [-0.085, +0.035] |
| Demand | rolling_quantile | -2.39% | -8.11% | 94.9% | [-0.159, +0.006] |
| Residual demand | energy_weather | +13.84% | +3.82% | 87.2% | [-0.865, +1.547] |
| Residual demand | enhanced | +5.57% | -2.44% | 85.9% | [-0.893, +0.625] |
| Residual demand | rolling_bias | -5.06% | -1.85% | 91.0% | [-0.433, +0.153] |
| Residual demand | rolling_quantile | -4.50% | -9.33% | 80.8% | [-1.236, -0.045] |
| Temperature | nwp_errors | +45.61% | +42.83% | 92.3% | [+0.481, +1.224] |
| Temperature | nwp_normal | +46.89% | +45.22% | 92.3% | [+0.530, +1.272] |
| Temperature | rolling_bias | +2.82% | -10.77% | 92.3% | [-0.526, +0.136] |
| Temperature | rolling_quantile | +0.55% | -11.85% | 93.6% | [-0.529, +0.101] |
| Wind | nwp_errors | +13.88% | +32.00% | 92.3% | [+0.123, +0.665] |
| Wind | nwp_lognormal | +9.06% | +21.73% | 87.2% | [+0.071, +0.482] |
| Wind | nwp_truncnorm | +15.38% | +30.98% | 91.0% | [+0.152, +0.633] |
| Wind | rolling_bias | -0.74% | -5.64% | 80.8% | [-0.143, -0.013] |
| Wind | rolling_quantile | -0.87% | -5.25% | 80.8% | [-0.138, -0.014] |

The empirical ECMWF-error wind model has a slightly larger validation gain than the selected truncated-normal model. Selection nevertheless follows development ranking and the validation gate; it does not pick the largest validation gain. Similarly, enhanced demand scores well on validation alone but failed the development gate. Rolling calibration alone does not explain the substantial ECMWF gains. Regional residual-demand results motivate further research but do not justify replacing the baseline in this submission.

## 8 Current deliverable and reproducibility

The prepared 11 November 2026 submission uses the baseline for demand and residual demand, Gaussian-calibrated ECMWF for temperature and truncated-normal-calibrated ECMWF for wind. The saved CSV is `20261111_MonteCarloMafia.csv`. It passed the Python course format checker; this is not evidence that it has been uploaded or scored in the competition. The optional R checker was not available in this environment at generation.

The current artifact is a Tuesday preview with recorded information cutoff 2026-11-10 13:09:10.937526+00:00. It should be regenerated on Wednesday before the course deadline to refresh observations. Current forecast plots contain future predictions, not verified realizations.

![Prepared November 11 forecast: 50% and 95% intervals with median markers, shown beside the baseline in the original pipeline layout. This figure is a preview snapshot, not an evaluation result.](figures/current_forecast.png)

The saved forecast run records configuration, source and data hashes, library versions, retrieval parameters and timestamps. Subsequent plotting changes are separate from the recorded model-generation snapshot. The report bundle includes the source result tables and run metadata, allowing each table to be traced to a saved input. It freezes a report snapshot and does not overwrite submissions or rerun model selection.

The forecasting workflow was checked with 17 regression tests covering temporal availability, future-outcome exclusion from calibration, quantile support/order, matching, selection gates, timezone behavior and submission shape. The saved timing audit has 11,460 candidate rows and no flagged calibration/NWP/ensemble cutoff violations. These checks do not prove absence of all forms of leakage, publication delays or revision effects.

## 9 Limitations and next research decisions

1. **Research reuse and selection.** The 52-week year has already influenced experimentation. Chronological validation is useful but not a pristine holdout, and the selection policy was refined during this work. Confirm improvements on future submissions or an independently reserved period.
2. **Forecast archive realism.** Early native ECMWF history may include hindcasts rather than forecasts distributed at the historical origin. Parameter and model-cycle changes can shift error distributions. Operational-period sensitivity results are included, but are based on fewer development weeks and do not independently establish the full selection result.
3. **Publication and revisions.** Cached DWD/SMARD histories may be revised. Tuesday initialization plus an assumed 12-hour release allowance is not an archive of exact release timestamps. The 24-hour outcome allowance protects calibration updates, not every original lagged predictor.
4. **Conditional uncertainty.** Current selected models pool horizons and fit one variance per target/week. They omit horizon-specific, seasonal and regime-dependent uncertainty and station/grid representativeness differences.
5. **Limited independent information.** Six horizons within a week are correlated, and tail coverage is estimated from a small number of weeks. Four-week circular block resampling is an exploratory approximation, not a guarantee under nonstationarity.
6. **Energy information.** Regional weather proxies are coarse and unweighted by generation capacity. Genuine multi-day load and renewable-generation issuance archives remain a future extension; later day-ahead products must not be leaked into a Wednesday backtest.
7. **Ensemble evidence.** Member snapshots are now collected, but calibrated ensemble spread has not yet been evaluated on a long historical sample. No ensemble-specific gain is claimed.
8. **Attribution of gains.** Without a suitable raw-ECMWF probabilistic comparator, the gain cannot be allocated uniquely to external forecast skill versus station calibration. Results are relative to our lag baseline, not a demonstrated victory over the course benchmark.

Next, freeze the selected weather specifications and archive each week's predictions before outcomes arrive. Track real-time QS and coverage. Build a longer issuance-safe ensemble archive, then compare raw quantiles, deterministic-error calibration and spread-sensitive calibration. Investigate wind central-interval calibration and target-hour effects as separate experiments. Retain the energy baselines until weather/generation inputs improve both matched score and calibration on fresh weeks.

## 10 Research-log update

| Stage | Change | Finding | Decision |
| --- | --- | --- | --- |
| 1.0 | Initial lag baseline | Strong energy; weaker weather | Establish references |
| 1.1 | More lags / Fourier | Small uncertain gains vs W0 | Do not promote weather variants |
| 1.2 | Rolling calibration | Unstable validation gains | Keep comparison candidates |
| 2.0 | Fixed-run ECMWF calibration | Large weather QS reductions | Select normal / truncated normal |
| 2.0 | Regional energy weather | Residual-load calibration weak | Retain both energy baselines |
| Next | Prospective / ensemble archive | Long real-time evidence pending | Freeze and monitor |

## References and source artifacts

- Open-Meteo, *Single Runs API*: https://open-meteo.com/en/docs/single-runs-api . Source for run-specific forecast retrieval, initialization/publication distinction and archive limitations. Accessed 10 November 2026.
- Open-Meteo, *Ensemble API*: https://open-meteo.com/en/docs/ensemble-api . Source for individual member access and limited retention. Accessed 10 November 2026.
- DWD Climate Data Center, *Hourly station observations*: https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/ . Observational source for station 1420.
- Bundesnetzagentur, SMARD, *Forecast data*: https://www.smard.de/page/en/wiki-article/6080/206318/forecast-data . Operator forecast definitions and day-ahead timing.
- Local implementation: `ptsfc/models.py`, `ptsfc/calibration.py`, `ptsfc/nwp.py`, `run_improved.py`, `diagnostics.py`, `ptsfc/plots.py`. Statistical equations in this report describe this implementation; the name EMOS-style does not imply that calibrated ensemble spread was used in the selected models.
- Frozen result inputs are in the accompanying `data/` folder. `manifest.json` records checksums and copied figure provenance; `figure_index.csv` lists the figure files and their roles. Relative links and filenames are portable for Overleaf.
