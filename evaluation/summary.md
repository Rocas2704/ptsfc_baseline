# Out-of-sample scores of our submissions

Generated 2026-12-01 14:44 UTC by `python evaluate_submissions.py`. QS = mean quantile score over the 5 quantiles (course definition, factor 2). skill = 1 - QS/QS_ref; reference = course benchmark (energy) / seasonal climatology (weather). `pending` = rows without an observation yet.

Several files for the same date mean the uploaded version is not documented; see that folder's README.

## Per submission and target

| file | target | n | QS | QS_ref | cov50 | cov95 | skill | pending |
|---|---|---|---|---|---|---|---|---|
| 2026-11-04/20261104_MonteCarloMafia.csv | demand | 6 | 2.03 | 7.111 | 0.0 | 0.833 | 0.714 | 0.0 |
| 2026-11-04/20261104_MonteCarloMafia.csv | res_demand | 6 | 6.707 | 20.062 | 0.333 | 1.0 | 0.666 | 0.0 |
| 2026-11-04/20261104_MonteCarloMafia.csv | temperature | 6 | 1.369 | 1.901 | 0.5 | 1.0 | 0.28 | 0.0 |
| 2026-11-04/20261104_MonteCarloMafia.csv | wind | 6 | 1.167 | 1.021 | 0.0 | 0.333 | -0.142 | 0.0 |
| 2026-11-11/20261111_MonteCarloMafia.csv | demand | 6 | 1.088 | 4.949 | 0.167 | 0.833 | 0.78 | 0.0 |
| 2026-11-11/20261111_MonteCarloMafia.csv | res_demand | 6 | 4.23 | 7.211 | 0.333 | 0.667 | 0.413 | 0.0 |
| 2026-11-11/20261111_MonteCarloMafia.csv | temperature | 6 | 1.326 | 1.658 | 0.667 | 1.0 | 0.2 | 0.0 |
| 2026-11-11/20261111_MonteCarloMafia.csv | wind | 6 | 0.431 | 0.437 | 1.0 | 1.0 | 0.014 | 0.0 |
| 2026-11-18/20261118_MonteCarloMafia.csv | demand | 6 | 0.952 | 4.835 | 0.5 | 0.833 | 0.803 | 0.0 |
| 2026-11-18/20261118_MonteCarloMafia.csv | res_demand | 6 | 2.751 | 10.83 | 0.5 | 0.833 | 0.746 | 0.0 |
| 2026-11-18/20261118_MonteCarloMafia.csv | temperature | 6 | 0.737 | 1.474 | 0.333 | 0.833 | 0.5 | 0.0 |
| 2026-11-18/20261118_MonteCarloMafia.csv | wind | 6 | 0.589 | 0.63 | 0.5 | 1.0 | 0.065 | 0.0 |
| 2026-11-25/20261125_MonteCarloMafia.csv | demand | 6 | 0.742 | 8.978 | 0.333 | 1.0 | 0.917 | 0.0 |
| 2026-11-25/20261125_MonteCarloMafia.csv | res_demand | 6 | 3.818 | 15.053 | 0.167 | 0.833 | 0.746 | 0.0 |
| 2026-11-25/20261125_MonteCarloMafia.csv | temperature | 6 | 0.632 | 2.718 | 0.333 | 1.0 | 0.768 | 0.0 |
| 2026-11-25/20261125_MonteCarloMafia.csv | wind | 6 | 0.383 | 0.449 | 0.5 | 1.0 | 0.145 | 0.0 |

## Per submission (mean skill over targets; QS units differ per target)

| file | targets_scored | mean_skill | cov50 | cov95 | pending |
|---|---|---|---|---|---|
| 2026-11-04/20261104_MonteCarloMafia.csv | 4 | 0.38 | 0.208 | 0.792 | 0.0 |
| 2026-11-11/20261111_MonteCarloMafia.csv | 4 | 0.352 | 0.542 | 0.875 | 0.0 |
| 2026-11-18/20261118_MonteCarloMafia.csv | 4 | 0.528 | 0.458 | 0.875 | 0.0 |
| 2026-11-25/20261125_MonteCarloMafia.csv | 4 | 0.644 | 0.333 | 0.958 | 0.0 |

## All submissions pooled, per target

| all | target | n | QS | QS_ref | cov50 | cov95 | skill | pending |
|---|---|---|---|---|---|---|---|---|
| all files | demand | 24 | 1.203 | 6.468 | 0.25 | 0.875 | 0.814 | 0.0 |
| all files | res_demand | 24 | 4.377 | 13.289 | 0.333 | 0.833 | 0.671 | 0.0 |
| all files | temperature | 24 | 1.016 | 1.938 | 0.458 | 0.958 | 0.476 | 0.0 |
| all files | wind | 24 | 0.643 | 0.634 | 0.5 | 0.833 | -0.013 | 0.0 |
