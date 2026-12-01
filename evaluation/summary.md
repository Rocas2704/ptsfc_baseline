# Out-of-sample scores of our submissions

Generated 2026-12-01 13:51 UTC by `python evaluate_submissions.py`. QS = mean quantile score over the 5 quantiles (course definition, factor 2). skill = 1 - QS/QS_ref; reference = course benchmark (energy) / seasonal climatology (weather). `pending` = rows without an observation yet.

Several files for the same date mean the uploaded version is not documented; see that folder's README.

## Per submission and target

| file | target | n | QS | QS_ref | cov50 | cov95 | skill | pending |
|---|---|---|---|---|---|---|---|---|
| 2026-11-04/20261104_MyTeam.csv | demand | 6 | 2.214 | 7.111 | 0.0 | 0.833 | 0.689 | 0.0 |
| 2026-11-04/20261104_MyTeam.csv | res_demand | 6 | 4.897 | 20.062 | 0.5 | 1.0 | 0.756 | 0.0 |
| 2026-11-04/20261104_MyTeam.csv | temperature | 6 | 1.62 | 1.901 | 0.333 | 1.0 | 0.148 | 0.0 |
| 2026-11-04/20261104_MyTeam.csv | wind | 6 | 0.945 | 1.021 | 0.167 | 0.667 | 0.075 | 0.0 |
| 2026-11-11/20261111_week2-pipeline.csv | demand | 6 | 2.491 | 4.949 | 0.5 | 0.667 | 0.497 | 0.0 |
| 2026-11-11/20261111_week2-pipeline.csv | res_demand | 6 | 4.258 | 7.211 | 0.667 | 1.0 | 0.41 | 0.0 |
| 2026-11-11/20261111_week2-pipeline.csv | temperature | 6 | 0.944 | 1.658 | 0.833 | 1.0 | 0.431 | 0.0 |
| 2026-11-11/20261111_week2-pipeline.csv | wind | 6 | 0.431 | 0.437 | 1.0 | 1.0 | 0.013 | 0.0 |
| 2026-11-11/20261111_week3-improved.csv | demand | 6 | 0.903 | 4.949 | 0.833 | 1.0 | 0.818 | 0.0 |
| 2026-11-11/20261111_week3-improved.csv | res_demand | 6 | 9.527 | 7.211 | 0.0 | 0.833 | -0.321 | 0.0 |
| 2026-11-11/20261111_week3-improved.csv | temperature | 6 | 0.575 | 1.658 | 0.833 | 1.0 | 0.653 | 0.0 |
| 2026-11-11/20261111_week3-improved.csv | wind | 6 | 0.548 | 0.437 | 0.667 | 1.0 | -0.253 | 0.0 |

## Per submission (mean skill over targets; QS units differ per target)

| file | targets_scored | mean_skill | cov50 | cov95 | pending |
|---|---|---|---|---|---|
| 2026-11-04/20261104_MyTeam.csv | 4 | 0.417 | 0.25 | 0.875 | 0.0 |
| 2026-11-11/20261111_week2-pipeline.csv | 4 | 0.338 | 0.75 | 0.917 | 0.0 |
| 2026-11-11/20261111_week3-improved.csv | 4 | 0.224 | 0.583 | 0.958 | 0.0 |

## All submissions pooled, per target

| all | target | n | QS | QS_ref | cov50 | cov95 | skill | pending |
|---|---|---|---|---|---|---|---|---|
| all files | demand | 18 | 1.869 | 5.67 | 0.444 | 0.833 | 0.67 | 0.0 |
| all files | res_demand | 18 | 6.227 | 11.495 | 0.389 | 0.944 | 0.458 | 0.0 |
| all files | temperature | 18 | 1.046 | 1.739 | 0.667 | 1.0 | 0.398 | 0.0 |
| all files | wind | 18 | 0.641 | 0.632 | 0.611 | 0.889 | -0.015 | 0.0 |
