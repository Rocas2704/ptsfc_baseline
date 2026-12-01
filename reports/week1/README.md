# Week 1: baseline

Energy uses OLS with the latest complete same-hour observation and the previous week's matching slot, trained on matching weekdays. Weather uses one available daily lag and a seasonal training window. Quantiles use empirical residuals. References are empirical energy quantiles and seasonal weather climatology.

Implementation: `forecast_energy` and `forecast_weather` in [models.py](../../ptsfc/models.py). Parameters: [config.py](../../config.py). Evaluation: [backtest.py](../../ptsfc/backtest.py).

- `output/`: November 4 submission, predictions, backtests, scores, plot PDF and individual PNGs.
- `output/diagnostics/`: saved baseline diagnostics and November 4 fan evaluation.
- `archive/`: original baseline submission.

Run from the project root:

```powershell
python diagnostics.py --input week1/output/backtest_20261104.csv --output week1/output/diagnostics
python forecast_fan.py --date 2026-11-04
```

The maintained pipeline now also computes enhanced-energy comparison rows and defaults to week 2. Saved week 1 files preserve the original results. Rerunning with current caches can change scores.
