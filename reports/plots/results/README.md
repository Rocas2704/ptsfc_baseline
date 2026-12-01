# Week 2 weather backtest for the KIT presentation

The archived evaluation covers 52 consecutive forecast Wednesdays from 5 November 2025 to 28 October 2026. The original figures can be reproduced from the same forecast rows and the new exports use their exact weekly values.

| Target | Vector PDF | 300 dpi PNG | Aggregate CSV |
| --- | --- | --- | --- |
| Temperature | [PDF](../temperature_lag_study_kit.pdf) | [PNG](../temperature_lag_study_kit.png) | [temperature_qs.csv](temperature_qs.csv) |
| Wind | [PDF](../wind_lag_study_kit.pdf) | [PNG](../wind_lag_study_kit.png) | [wind_qs.csv](wind_qs.csv) |

For Beamer, use the PDFs with `\includegraphics[width=.56\textwidth]{plots/temperature_lag_study_kit.pdf}` and the corresponding wind filename. Both figures use the same date scale. Each uses a y-axis range suited to its target.

## Aggregate QS

Lower mean QS is better. Delta QS is the absolute-scale difference `QS(W0) − QS(model)`, so positive deltas and percentages favor the candidate. Improvement (%) is `100 × Delta QS / QS(W0)`. The CSVs include the forecast and quantile counts for each model and retain calculation precision.

### Temperature

| Model | Mean QS | Delta QS vs W0 | Improvement (%) | N Wednesdays |
| --- | ---: | ---: | ---: | ---: |
| W0 | 2.020097365 | 0.000000000 | 0.0000 | 52 |
| W1 | 2.008854520 | +0.011242845 | +0.5565 | 52 |
| W2a | 2.263315107 | −0.243217742 | −12.0399 | 52 |
| W2b | 2.000211391 | +0.019885974 | +0.9844 | 52 |
| W2c | 2.003722203 | +0.016375162 | +0.8106 | 52 |

Each model contributes **312 individual forecasts and 1,560 scored quantiles**. The previously reported W0 = 2.020, W2a = 2.263 and W2b = 2.000 all match when rounded to three decimals.

### Wind

| Model | Mean QS | Delta QS vs W0 | Improvement (%) | N Wednesdays |
| --- | ---: | ---: | ---: | ---: |
| W0 | 0.918463089 | 0.000000000 | 0.0000 | 52 |
| W1 | 0.918484069 | −0.000020980 | −0.0023 | 52 |
| W2a | 0.911013882 | +0.007449208 | +0.8111 | 52 |
| W2b | 0.925262987 | −0.006799898 | −0.7404 | 52 |
| W2c | 0.928068677 | −0.009605587 | −1.0458 | 52 |

Each model contributes **311 individual forecasts and 1,555 scored quantiles**. The 36-hour case for the 28 January 2026 origin is absent for all models. Each scored forecast contributes one realization and five quantile loss observations.

## Paired inference

Each comparison uses 52 paired Wednesdays. The primary results use four-week circular blocks. Intervals are pointwise 95% confidence intervals and p-values are two-sided and unadjusted for the eight comparisons or prior model selection. [Full-precision table](paired_inference.csv)

| Target | Candidate vs W0 | Mean paired advantage | 95% CI | p |
| --- | --- | ---: | ---: | ---: |
| Temperature | W1 | +0.011243 | [−0.032245, +0.050267] | 0.57251 |
| Temperature | W2a | −0.243218 | [−0.420980, −0.073039] | 0.00352 |
| Temperature | W2b | +0.019886 | [−0.062555, +0.108954] | 0.65931 |
| Temperature | W2c | +0.016375 | [−0.069803, +0.110954] | 0.74231 |
| Wind | W1 | −0.000005 | [−0.004923, +0.005400] | 0.98142 |
| Wind | W2a | +0.007822 | [−0.023369, +0.035954] | 0.59187 |
| Wind | W2b | −0.006696 | [−0.021634, +0.007701] | 0.37411 |
| Wind | W2c | −0.009497 | [−0.023696, +0.005005] | 0.19368 |

Temperature W2a is the only comparison whose interval excludes zero for block lengths of 2, 4 and 8 weeks. Its p-value varies from 0.00016 to 0.01616 across these specifications, and its overall mean QS is 12.04% higher than W0. All other intervals include zero at each tested length. These intervals leave room for effects in either direction. The best observed improvements in the pooled scores are 0.98% for temperature W2b and 0.81% for wind W2a. [Block-length sensitivity](block_length_sensitivity.csv)

## Diagnostics

“Weeks better” counts strictly positive paired gains. There were no ties versus W0. Omitting a candidate’s three strongest Wednesdays measures sensitivity to favorable weeks. This is a descriptive influence check. [Full diagnostics](paired_diagnostics.csv)

| Target | Candidate | Weeks better | First 26 mean gain | Last 26 mean gain | Mean gain without best 3 |
| --- | --- | ---: | ---: | ---: | ---: |
| Temperature | W1 | 30/52 (57.7%) | +0.0039 | +0.0186 | −0.0115 |
| Temperature | W2a | 18/52 (34.6%) | −0.2578 | −0.2286 | −0.3687 |
| Temperature | W2b | 30/52 (57.7%) | −0.0378 | +0.0775 | −0.0109 |
| Temperature | W2c | 33/52 (63.5%) | −0.0369 | +0.0696 | −0.0163 |
| Wind | W1 | 29/52 (55.8%) | −0.0016 | +0.0016 | −0.0027 |
| Wind | W2a | 25/52 (48.1%) | −0.0037 | +0.0193 | −0.0096 |
| Wind | W2b | 22/52 (42.3%) | −0.0083 | −0.0051 | −0.0160 |
| Wind | W2c | 21/52 (40.4%) | −0.0127 | −0.0063 | −0.0162 |

- **Temperature.** Weekly-weighted QS rankings from best to worst change from **W1, W0, W2c, W2b, W2a** in the first 26 weeks to **W2b, W2c, W1, W0, W2a** in the last 26. The small gains for W1, W2b and W2c reverse when their respective three best weeks are removed. For W1 alone, omitting just 12 August 2026 changes the mean from +0.011243 to −0.001235. W2a is last in both halves.
- **Wind.** The order changes from **W0, W1, W2a, W2b, W2c** to **W2a, W1, W0, W2b, W2c**. W2a averages −0.006883 per Wednesday over the first 39 weeks and +0.051939 over the final 13, winning 7 of those 13. The last 13 add +0.675206 to its cumulative curve, which ends at +0.406761. Its best Wednesday, 2 September 2026, contributes +0.405444. Excluding that Wednesday alone reduces the full-period mean to +0.000026. W2b and W2c also show positive mean gains in the final 13 weeks while trailing W0 over the full sample.

[Period rankings and weekly winner counts](period_rankings.csv) · [Weekly QS, paired gains and cumulative coordinates](weekly_qs_and_advantages.csv)

## Slide text

### Woche 2 Temperatur: Ergebnis

W2b erzielt über 52 Prognosemittwoche den niedrigsten mittleren Quantile Score (2,000 gegenüber 2,020 für W0), eine Verbesserung um 0,98 %. Ohne die drei stärksten Wochen von W2b dreht sich der mittlere Vorteil ins Minus. W2a liegt mit einem QS von 2,263 um 12,04 % über W0, und sein Nachteil ist im explorativen Block-Bootstrap statistisch auffällig (p = 0,0035 bei vier Wochen Blocklänge). Für W1, W2b und W2c schließen die 95%-Intervalle einen Vorteil von null ein.

### Woche 2 Wind: Ergebnis

W2a erzielt den niedrigsten mittleren Quantile Score (0,911 gegenüber 0,918 für W0), eine Verbesserung um 0,81 %. In den letzten 13 Wochen steigt der kumulierte Vorteil, über alle 52 Wochen schlägt W2a W0 an 25 Mittwochen. Ohne den stärksten Mittwoch, den 2. September, fällt der mittlere wöchentliche Vorteil auf rund 0,00003 QS-Punkte. Das explorative 95%-Intervall für W2a reicht von −0,0234 bis +0,0360 QS-Punkten (p = 0,592), sodass ein stabiler Vorteil offenbleibt.

## Method and provenance

- **Cumulative advantage** shows when models gained or lost ground. Average the five original factor-of-two pinball losses at the 0.025, 0.25, 0.5, 0.75 and 0.975 quantiles to score each forecast. For each Wednesday, average those scores over the available matched horizons and compute `d_t = QS(W0,t) − QS(model,t)`. The plotted value is the sum of `d_t` through that Wednesday. The forecasts, realizations, horizons and aggregation match the original figures.
- **Overall mean QS** summarizes accuracy across individual forecast cases with equal weight per case. The plot and inference weight Wednesdays equally, giving the one five-horizon wind Wednesday the same weight as each six-horizon Wednesday. This explains why the wind W2a gain is +0.007449 in the overall table and +0.007822 when averaged by Wednesday. Temperature has six scored horizons every Wednesday, so its two averages agree.
- **Statistical significance** quantifies sampling uncertainty in the mean paired differential. The circular moving-block bootstrap draws 50,000 samples of 52 Wednesdays from contiguous blocks (seed 20261108), preserving within-block sequence and the original paired weighting. Four weeks follows the historical audit, preserves short-run dependence up to three weekly lags within blocks and allows 13 blocks per draw. Two and eight weeks check this choice. The basic interval subtracts the centered bootstrap quantiles from the observed mean in reverse order. The p-value doubles the smaller null-centered tail probability at the observed mean, with a one-count finite simulation correction. With 52 origins and evidence of changing performance across periods, approximate stationarity and short-range dependence are uncertain. Treat the intervals and tests as exploratory. [Politis and Romano, circular block resampling](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data)
- **Existing scripts and results.** [`build_experiment_report.py`](../../build_experiment_report.py#L130) generates the original `*_all_models_vs_W0.png` figures. Its source forecasts are in [`weather_experiment/predictions.csv`](../../week2/output/weather_experiment/predictions.csv). Historical `experiment_weather.py` defines the five-model experiment and `audit_weather.py` generated the related `*_cumulative_comparison.png` figures. Both are in Git history and can be read with `git show 99c61d9:experiment_weather.py` and `git show 99c61d9:audit_weather.py`. W0 is the seasonal-window one-lag baseline, W1 adds a lag, W2a uses full history with two lags, W2b adds annual Fourier terms to W2a, and W2c uses one lag with annual Fourier terms. The archived checks are [temperature weekly QS](../../week2/output/weather_audit/temperature_weekly_QS.csv), [wind weekly QS](../../week2/output/weather_audit/wind_weekly_QS.csv), and the [aggregate score audit](../../week2/output/weather_audit/weather_summary_for_report.csv). The older [paired audit](../../week2/output/weather_audit/paired_comparison.csv) used percentile intervals and 3,000 draws, which explains differences in interval endpoints.
- **Reproduce the exports.** From the repository root, run `python build_kit_weather_plots.py` with the project interpreter. The [export script](../../build_kit_weather_plots.py) evaluates the original scoring function on the saved forecasts, cross-checks the archived row-level QS and score tables, and writes only the new figures and CSVs under `plots/`.
