# PTSFC project report

[main.pdf](main.pdf) documents the challenge so far: data sources, scoring (pinball loss / CRPS),
backtest and pre-registration rules, the energy OLS and the multi-model EMOS (incl. how the weights are
learned), the history of model versions, all paired experiments, calibration diagnostics, and an
inventory of existing and missing plots. State: 2026-12-01, `main` = v5, plus the v6 candidate.

Rebuild (from the project root):

```powershell
# 1) a full backtest run (writes backtest.csv + coefficients_backtest.csv)
python run_pipeline.py --date 2026-12-02 --offline
# 2) experiments whose results the report shows (write runs/experiments/*)
python research/exp_wind_direction.py --offline
#    (energy experiments: branch exp/daniel/energy-nwp-delta, research/exp_energy_nwp_delta.py)
# 3) figures, then the PDF (pdflatex twice for the table of contents)
python reports/ptsfc_report/build_figures.py --run runs/2026-12-02/<run folder>
cd reports/ptsfc_report; pdflatex main.tex; pdflatex main.tex
```

The figures in `figures/` were built from run `runs/2026-12-02/20261201T154759Z_daniel-schnittger`
(52 weeks, weather with daily origins) and `evaluation/scores_long.csv` of 2026-12-01.
Figures whose inputs are missing are skipped; f13 is copied from `output/fan_plots/` (`plot_submissions.py`).
