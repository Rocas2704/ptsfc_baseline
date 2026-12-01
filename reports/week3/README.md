# Week 3: ECMWF

This stage adds fixed-run ECMWF forecasts, station and regional weather predictors, rolling calibration, weather distribution models and energy regressions using forecast weather. It retains baseline and observation-only comparisons. Ensemble candidates depend on member snapshots and calibration history.

Implementation: [nwp.py](../../research/nwp.py), [calibration.py](../../research/calibration.py), and [run_improved.py](../../research/run_improved.py). See [model and validation details](docs/IMPROVED_FORECASTS.md).

- `data/nwp/`: ECMWF caches and ensemble snapshots.
- `data/improved/`: cached baseline predictions.
- `output/improved/20261111/`: selected submission, predictions, paired comparisons, timing audit, metadata, RESULTS.md, diagnostics and plot PDF.
- `archive/improved/`: timestamped submissions and metadata.
- `reports/`: research log, Markdown/LaTeX/PDF, figures, data and Overleaf ZIP.
- `overleaf_export/`: additional figures and export bundle.
- `docs/`: methodology, research-log template and historical workspace README.

Run from the project root:

```powershell
python research/run_improved.py --date 2026-11-11 --offline
python diagnostics.py --comparison-run week3/output/improved/20261111
python research/build_research_log.py
python -m unittest discover -s tests -v
```

Omit `--offline` to refresh data. Use `--output` to preserve existing results when rerunning. Tuesday forecasts are previews; refresh on Wednesday before submitting. Nothing uploads automatically.

Research and Overleaf reports compare all three stages and are stored here as the latest combined report. Their embedded historical paths are mapped in [week_manifest.json](../week_manifest.json).
