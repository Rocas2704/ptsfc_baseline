# Week 2 weather forecasting · full-history factorial extension

H1 fills the one-lag, no-Fourier cell of the ten-year training window. Its new internal model ID is **W2d** and its implementation key is `full_lag1`. The six slide labels are aliases. The historical model IDs and pipeline defaults are preserved.

| Target | Vector PDF | 300 dpi PNG | Exact aggregate QS |
| --- | --- | --- | --- |
| Temperature | [Figure](temperature_factorial_kit.pdf) | [Figure](temperature_factorial_kit.png) | [CSV](temperature_qs.csv) |
| Wind | [Figure](wind_factorial_kit.pdf) | [Figure](wind_factorial_kit.png) | [CSV](wind_qs.csv) |

## Submission audit

The [11 November Week 2 submission-format archive](../../week2/archive/20261111_MyTeam.csv) and the [output copy](../../week2/output/20261111_MyTeam.csv) are byte-identical. All six horizons for each weather target match the sorted, three-decimal quantiles of the `model` rows in the [companion forecast export](../../week2/output/all_models_20261111.csv). That export has generic model labels. Reconstructing the five historical lag variants at the submission origin with the available Git station snapshots, using both in-sample and leave-one-out residual quantiles, yielded zero exact horizon matches for W2b temperature and W2a wind. [Submission quantile audit](submission_audit.csv)

The [companion backtest](../../week2/output/backtest_20261111.csv) matches archived W0 at all 306 overlapping temperature cases and all 305 overlapping wind cases. The few wind matches with other variants occur on their W0 fallback rows. The companion backtest supports W0 provenance for that backtest, while the exact specification that produced the submission quantiles remains unverified. The reported W2b-temperature/W2a-wind pairing should therefore be described as a retrospective result within the older five-model experiment. The separately archived MonteCarloMafia run with the same forecast date was flagged as a preview and its metadata lists NWP models for weather. The workspace contains no upload receipt establishing which file was sent. [Companion backtest match counts](submission_companion_backtest.csv) · [MonteCarloMafia preview metadata](../../week3/archive/improved/20261111/20261110T130910Z_20261111_MonteCarloMafia.json)

## Model and timing audit

| Slide label | Internal ID | Training outcomes | Lags | Annual Fourier |
| --- | --- | --- | ---: | --- |
| S1 | W0 | Seasonal ±30 days | 1 | No |
| S2 | W1 | Seasonal ±30 days | 2 | No |
| H1 | W2d | All seasons | 1 | No |
| H2 | W2a | All seasons | 2 | No |
| HF1 | W2c | All seasons | 1 | Yes |
| HF2 | W2b | All seasons | 2 | Yes |

- **Lags and training window.** Per target, take the last nonmissing station observation at or before Tuesday 23:00 UTC as the availability bound `t0`. For target timestamp `T`, the first lag is `24 h × ceil((T − t0)/24 h)` and the second is one more day back. For Friday 12:00 UTC with data through Tuesday 23:00 UTC, the predictors are Tuesday and Monday at 12:00 UTC. The horizon-specific offsets are reused on each training row. Training targets are at the same UTC clock hour across weekdays, from `ceil((T − t0)/24 h)` through `int(365.25 × 10) − 1` days before `T`. S1/S2 additionally apply the existing wrapped day-of-year filter of ±30 days relative to `T`. Only finite outcome–predictor rows enter the enhanced regressions. [Model implementation](../../ptsfc/models.py#L164)
- **Fourier, quantiles and score.** HF1 and HF2 add `sin(2π × day_of_year / 365.25)` and `cos(2π × day_of_year / 365.25)`. All models fit OLS with an intercept and use the fitted value plus empirical **in-sample** residual quantiles with spread multiplier 1. Wind quantiles are clipped at zero. An enhanced variant falls back to W0 if a current lag is missing or fewer than 30 complete training rows remain. W0 uses seasonal climatology if its first predictor is missing. The score is the average of the five original factor-of-two pinball losses at 0.025, 0.25, 0.5, 0.75 and 0.975. [OLS and score implementation](../../ptsfc/utils.py#L63)
- **Data vintage and replay.** The script reads the Frankfurt Airport DWD station 1420 cache from Git revision `99c61d9` and passes only data through the cutoff to each fit. The realization is retrieved separately for scoring. It reproduced every archived quantile for the five original models, with maximum absolute error of 3.13 × 10⁻¹³, and checked the saved weekly and aggregate QS. This is a timestamp-controlled replay from a preserved snapshot. The cache lacks point-in-time DWD publication and revision logs for every origin. [Provenance and hashes](provenance.json)
- **Complete cases and fallbacks.** The full-history Fourier comparison holds the lag predictors and the eligible training rows fixed within each lag count. Adding a second lag can change the complete-case training rows and trigger more W0 fallbacks. There were zero enhanced fallbacks for temperature. For wind, H1/HF1 fell back twice and H2/HF2/S2 four times per model. The contrasts measure the actual forecasting rules including those fallbacks. [Fallback counts](fallback_counts.csv) · [H1 forecast rows and cutoff timestamps](W2d_predictions.csv)

## Six-model results

Mean QS pools forecast cases. Positive improvement is `100 × (QS(S1) − QS(model)) / QS(S1)`. All models are evaluated on the same 52 Wednesdays from 5 November 2025 through 28 October 2026. The wind realization for the 36-hour case issued on 28 January 2026 is missing for all six specifications.

| Model | Temperature mean QS | Improvement | Cases | Wind mean QS | Improvement | Cases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | 2.020097 | 0.000% | 312 | 0.918463 | 0.000% | 311 |
| S2 | 2.008855 | +0.557% | 312 | 0.918484 | −0.002% | 311 |
| H1 | 2.278666 | −12.800% | 312 | 0.914896 | +0.388% | 311 |
| H2 | 2.263315 | −12.040% | 312 | 0.911014 | +0.811% | 311 |
| HF1 | 2.003722 | +0.811% | 312 | 0.928069 | −1.046% | 311 |
| HF2 | 2.000211 | +0.984% | 312 | 0.925263 | −0.740% | 311 |

The plots sum `QS(S1) − QS(model)` across Wednesdays, using the mean of each Wednesday’s available matched horizons. This weights each Wednesday equally and explains the small differences from forecast-weighted wind gains. [Weekly QS, paired differences and cumulative coordinates](weekly_scores.csv)

## Factorial comparisons

Gains are in QS units. The point estimates and intervals in this table weight Wednesdays equally. A positive simple contrast means the added component lowered the mean QS. The interaction is the Fourier gain at two lags minus the Fourier gain at one lag, equivalently the gain from a second lag with Fourier minus the gain from a second lag without Fourier.

| Comparison | Temperature gain [95% CI] | Wind gain [95% CI] |
| --- | ---: | ---: |
| Add lag 2 without Fourier, H1 → H2 | +0.01535 [−0.08321, +0.10691] | +0.00384 [−0.00265, +0.00996] |
| Add lag 2 with Fourier, HF1 → HF2 | +0.00351 [−0.01694, +0.02222] | +0.00280 [−0.00307, +0.00827] |
| Add Fourier with one lag, H1 → HF1 | +0.27494 [+0.08550, +0.47735] | −0.01348 [−0.03423, +0.00891] |
| Add Fourier with two lags, H2 → HF2 | +0.26310 [+0.06180, +0.47520] | −0.01452 [−0.03455, +0.00750] |
| Lag × Fourier interaction | −0.01184 [−0.09098, +0.07090] | −0.00104 [−0.00347, +0.00159] |

Fourier lowers temperature QS at both lag counts in the full-history family. Its mean benefit is slightly smaller at two lags. For wind, both point estimates favor the specifications without Fourier. Both interaction intervals span zero, so the data leave open how much the Fourier effect depends on lag count. Directly switching from the seasonal window to all seasons without Fourier changes temperature weekly QS advantage by −0.259 at one lag and −0.254 at two lags. The corresponding wind changes are +0.0040 and +0.0078.

Inference reuses the established paired circular bootstrap with 50,000 draws, four-week blocks, basic pointwise intervals, two-sided null-centered tests and sensitivity checks at two and eight weeks. Blocks preserve short runs of dependence, while approximately stationary weekly differentials and the short 52-origin series limit interpretation. These are exploratory comparisons on the same year used to inspect the original models. The intervals and p-values are unadjusted. The observed rankings provide no independent validation of model selection. [Paired comparisons and p-values](paired_comparisons.csv) · [Block-length sensitivity](block_length_sensitivity.csv) · [Weekly factorial contrasts](weekly_contrasts.csv)

## German slide material

[Beamer model table with booktabs](modelle_beamer.tex)

**Woche 2 Temperatur – Ergebnis**  
Im Zehnjahresfenster senken Fourier-Terme den mittleren QS bei einem Lag um 0,275 und bei zwei Lags um 0,263 Punkte. Der niedrigste beobachtete QS ist 2,000 für HF2, rund 0,98 % unter S1. Die geschätzte Wechselwirkung zwischen Lag-Anzahl und Fourier-Termen ist klein, und ihr exploratives 95%-Intervall umfasst null.

**Woche 2 Wind – Ergebnis**  
H2 erzielt mit 0,911 den niedrigsten beobachteten QS, gefolgt von H1 mit 0,915 und S1 mit 0,918. Die geschätzten Fourier-Effekte gehen bei beiden Lag-Anzahlen in Richtung eines höheren QS. Die explorativen Intervalle für beide Effekte und ihre Wechselwirkung umfassen null.

**Methodisches Fazit**  
Mit H1 lassen sich im Zehnjahresfenster die Effekte eines zweiten Lags und der Fourier-Terme getrennt vergleichen. Ein zweiter Lag kann zugleich die Zahl vollständiger Trainingsfälle und die Häufigkeit des Rückfalls auf S1 verändern. Der Vergleich mit dem Saisonfenster erfasst die gemeinsame Änderung von Stichprobengröße, Zusammensetzung und impliziter Saisonanpassung. Die Auswertung ergänzt das Experiment rückblickend auf denselben 52 Prognosemittwochen.

For slides, use the same labels and colors across both targets. If the slide’s point is the Fourier effect, a smaller figure showing two paired Fourier gains with confidence intervals, one per lag count, will be easier to read than five cumulative curves. Use the cumulative figures when explaining timing, particularly the late improvement of H2 for wind.

## Reproduce

From the project root, run `python build_week2_weather_factorial.py` with the project interpreter. The script reads the frozen inputs, verifies the historical forecasts, and writes the extension under this directory. [Evaluation script](../../build_week2_weather_factorial.py) · [Original five-model forecasts](../../week2/output/weather_experiment/predictions.csv)
