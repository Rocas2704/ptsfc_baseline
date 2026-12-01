# Submissions

One folder per forecast Wednesday, written by `python run_pipeline.py --final`:

* `<YYYYMMDD>_MonteCarloMafia.csv` – the file that was uploaded
* `manifest.json` – commit, config, data hashes, information cutoff, models actually used
* `all_models.csv`, `coefficients.csv` – every model's quantiles / coefficients of that run
* `backtest_scores.csv`, `comparisons.csv` – the evidence the model was submitted with
* `superseded/` – earlier final files of the same week (only after `--force`)

Never edit these files by hand. Scores against the observations: `python evaluate_submissions.py`.

Weeks before the restructure (2026-11-04, 2026-11-11) were copied from `reports/` and have no
manifest. 2026-11-18 and 2026-11-25 are missing – add the uploaded CSVs here if you have them.
