PTSFC 2026/27: Overleaf figures export

All figure paths are relative to this directory. Upload/extract the ZIP into
an Overleaf project and use, for example:
  \includegraphics[width=\linewidth]{figures/validation_scores.pdf}

Eight exact requested filenames are listed in FIGURE_MANIFEST.csv. Status
VERIFIED means that the image/PDF was copied without alteration, checked
against the existing report snapshot SHA-256, and matched to saved result data.
Sources, forecast dates, sample periods, checksums and qualifications appear
in the manifest. No model, configuration, submission or original output was
modified. No forecast or observation download/pipeline was run. No scores or
observations were invented. All plots were reused; none required reconstruction.

EXPERIMENTS AND PERIODS
1. initial_quantile_score.png: archived November 4 baseline vs reference.
2. lag_temperature_comparison.png: earlier W0/W1/W2a/W2b/W2c temperature
   experiment; cumulative weekly QS gain vs W0. Keep separate from ECMWF.
3. validation_scores.pdf: only the final 13 chronological validation weeks
   (2026-08-12 through 2026-11-04), not the full evaluation year.
4-7. comparison plots: later full-period matched baseline/selected cases,
   2025-11-12 through 2026-11-04. Missing June 24 weather forecasts are excluded
   from both sides. Energy models remain baseline. There are 312 matched cases
   per model for each energy target, 306 for temperature and 305 for wind.
   Final model choices are applied retrospectively for these comparisons;
   this is not an ex-ante backtest of the model-selection rule.
8. current_forecast.png: SAVED November 11 forecast PREVIEW produced on
   November 10. This export preserves it exactly; it has NOT refreshed the
   forecast for November 11 and does not depict verified future outcomes.

COLORS AND INTERPRETATION
In later comparison figures, blue is baseline and purple is selected.
Selected temperature is nwp_normal, selected wind is nwp_truncnorm; energy
retains baseline. Interval comparison uses thick central 50% bars and lighter
95% bars. Actual observations outside 95% are red. Lower QS is better.
The 45.2%/31.0% weather gains are validation-only, not full-year percentages.
Earlier archive data may include hindcasts; validation was chronologically
later but the research year had already been explored. These figures do not
establish prospective leaderboard performance or absence of all timing risks.

MISSING FIGURES
None. All eight requested figures are verified and included.
