# Week 2: Fourier terms and enhanced energy

[Overleaf story ZIP](Week2_Overleaf_Story.zip) packages the Week 1-to-Week 2 narrative, six figures with captions, recomputed evidence tables, `main.tex` and the compiled report. [Read the PDF](overleaf_story/main.pdf). Rebuild the source and figures with `python week2/build_overleaf_story.py` from the project root; compile `main.tex` inside `week2/overleaf_story`.

Enhanced energy adds 14-day and 21-day lags and annual sine/cosine terms. Weather experiments compare W0 (baseline), W1 (two lags, seasonal window), W2a (two lags, full history), W2b (two lags plus annual Fourier terms), and W2c (one lag plus annual Fourier terms).

Implementation: `forecast_energy_enhanced` and `forecast_weather_enhanced` in [models.py](../../ptsfc/models.py). Variant mapping: [experiment_weather.py](../../research/).

- `output/`: November 11 predictions, scores and plots, preserving baseline/enhanced comparisons together.
- `output/weather_experiment/`: candidate predictions and summaries.
- `output/weather_audit/`: training audits, paired comparisons, diagnostic plots and experiment PDF.
- `output/workspace_validation/`: validation runs and full-history audits.
- `archive/`: November 11 baseline-format submission.
- [docs/WORKSPACE_REVIEW.md](docs/WORKSPACE_REVIEW.md): review and methodological limitations.

Run from the project root:

```powershell
python run_pipeline.py
python experiment_weather.py --date 2026-11-04 --weeks 52
python audit_weather.py
python build_experiment_report.py --energy week1/output/backtest_20261104.csv
python diagnostics.py --input week2/output/backtest_20261111.csv --output week2/output/diagnostics
```

The pipeline writes to `week2/output` and `week2/archive`. Only baseline `model` rows enter its submission; enhanced candidates remain comparisons. Use a separate output directory to preserve earlier experiments. Saved reports retain their original generation paths; see the root manifest.
