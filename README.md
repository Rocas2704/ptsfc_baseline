# PTSFC 2026/27 – MonteCarloMafia

Weekly probabilistic forecasts (quantiles 2.5/25/50/75/97.5 %) for the PTSFC challenge:
German electricity **demand** and **residual demand** (SMARD), **temperature** and **wind** at
Frankfurt Airport (DWD 1420), horizons 36–68 h after the submission Wednesday.

Three people work on this repository. **How we work together each week is in
[CONTRIBUTING.md](CONTRIBUTING.md); every model decision is logged in
[docs/DECISIONS.md](docs/DECISIONS.md); the models are described in detail in
[docs/MODELS.md](docs/MODELS.md).**

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt                       # pinned versions: identical results for everyone

python run_pipeline.py                 # preview for the next Wednesday -> runs/<date>/<time>_<you>/
python run_pipeline.py --final         # Wednesday: the run that is uploaded -> also submissions/<date>/
python archive_ecmwf_ens.py            # Wednesday afternoon: archive the course weather benchmark (ECMWF-ENS)
python evaluate_submissions.py         # score all past submissions against the observations
python -m unittest discover -s tests -t . -v
```

Useful flags: `--date 2026-11-25` (re-run a past week), `--offline` (cached data only),
`--no-backtest`, `--no-plots`, `--backtest-weeks 26`, `--note "what this run tests"`.

## Repository layout

```
config.py                 THE model specification (changed only by reviewed PRs)
run_pipeline.py           weekly pipeline: data -> forecast -> check -> backtest -> plots -> manifest
evaluate_submissions.py   out-of-sample scores of what we actually submitted
check_submission.py / .R  course format check (Python port + original R script)
archive_ecmwf_ens.py      Wednesday: store the 51 raw ECMWF-ENS members = the course weather benchmark

ptsfc/                    operational package
  models.py               energy: OLS on lags + ECMWF regressors; weather: multi-model EMOS (+ fallbacks)
  ensemble.py             multi-model EMOS (weights, bias, spread from model disagreement, covariates)
  backtest.py             same code re-run on past origins + paired block-bootstrap comparisons
  evaluation.py           scoring of the submitted files (reference = course benchmark; + climatology for weather)
  ecmwf_ens.py            course weather benchmark: archive of the raw ECMWF-ENS, quantiles, backtest approximation
  manifest.py             run folders, manifest.json, protection of final submissions
  data_energy.py, data_weather.py, data_nwp.py    SMARD / DWD / Open-Meteo download + cache
  plots.py, utils.py

submissions/<date>/       the uploaded CSV + manifest.json + backtest scores   (in git)
evaluation/               scores_long.csv + summary.md of our submissions      (in git)
benchmarks/ecmwf_ens/     raw ECMWF-ENS members per Wednesday (course weather benchmark)   (in git)
runs/<date>/<run>/        every run, preview or final, never overwritten       (local only)
data/                     download cache; hashes are recorded in each manifest (local only)

tests/                    format check, overwrite protection, no-look-ahead test
research/                 experiments, report and slide builders (not used for submissions)
reports/                  historical weekly reports, slides (reports/slides/), previews
docs/                     decision log, methodology notes
```

## Reproducibility guarantees

* **One folder per run.** `runs/<date>/<UTC time>_<user>/` is created fresh for every run, so nobody
  overwrites anybody else's results.
* **manifest.json** in every run: forecast date, information cutoff (run time), latest observation
  per series, NWP availability, which weather model was actually used (fallbacks!), git commit /
  branch / uncommitted files, the full config, SHA-256 of every cache file, package versions.
* **`--final` is strict:** it needs a Wednesday, refuses uncommitted changes to tracked files
  (`--allow-dirty` overrides and is recorded), and never silently replaces an existing final
  submission (`--force` moves the old files to `submissions/<date>/superseded/`).
* **No look-ahead:** `tests/test_no_lookahead.py` checks that a past-Wednesday forecast is identical
  with and without the data after the cutoff, i.e. the backtest imitates real time.
  NWP inputs are not covered by that test (the Open-Meteo archive has no publication timestamps).
* **Data revisions:** SMARD/DWD revise recent values. Re-runs with a newer cache can differ slightly;
  the data hashes in the manifest show whether two runs saw the same data.

## Current models (v4, see `ptsfc/models.py` for the details)

| Target | Submitted model | Kept for comparison |
|---|---|---|
| demand | OLS per slot: last complete day + same slot a week before + ECMWF temperature, HDD, solar; leave-one-out residual quantiles | `lagonly`, course `benchmark` |
| res_demand | same + ECMWF wind power, solar, temperature, HDD | `lagonly`, `benchmark` |
| temperature | multi-model EMOS (ECMWF IFS/AIFS, ICON-EU, GFS, ARPEGE, UKMO, GEM, JMA + lagged runs), 30-day window, covariates wind forecast + persistence | `ens_eq`, `ens_v3`, `mos`, `enhanced`, `lagreg`, `climatology` |
| wind | multi-model EMOS, 90-day window, covariates ECMWF wind direction (`wdir_u`, `wdir_v`) | `ens_v3` (without direction), `ens_eq`, `mos`, `enhanced`, `lagreg`, `climatology` |

Weather falls back ensemble → MOS → enhanced → lagreg when a model cannot be fitted; the
manifest field `weather_model_used` shows what was really submitted.
