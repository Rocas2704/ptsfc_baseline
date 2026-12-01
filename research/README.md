# Research scripts (not used for submissions)

Exploratory code and report builders. Results from here only enter the submission through a
reviewed change of `ptsfc/` + `config.py` (see CONTRIBUTING.md).

| Script | Purpose | Status |
|---|---|---|
| `check_ensemble_sources.py` | which Open-Meteo models have an archive usable as ensemble members | runnable |
| `run_improved.py` + `nwp.py`, `calibration.py` | week-3 alternative pipeline with development/validation gates (single-run ECMWF API) | needs `diagnostics.py` from branch `feature/week2-forecast-improvements` |
| `build_research_log.py` | week-3 research log / Overleaf export | needs `diagnostics.py` (as above) |
| `build_experiment_report.py`, `build_kit_weather_plots.py`, `build_week2_weather_factorial.py` | week-2 weather experiments and presentation plots | read `reports/week2/output/` (local, not in git) |
| `tests/test_improved.py` | tests of the week-3 pipeline | needs `diagnostics.py` |

Run from the project root, e.g. `python research/check_ensemble_sources.py`; each script puts the
project root and `research/` on the import path itself. Paths were moved from `weekN/` to
`reports/weekN/` in the restructure of 2026-12-01.
