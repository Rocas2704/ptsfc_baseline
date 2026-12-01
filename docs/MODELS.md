# Models – detailed description

Written by Rodrigo (weeks 2–4), moved here from the README in the merge of 2026-12-01.
Decisions and evidence for every change: [DECISIONS.md](DECISIONS.md).

**v5 (wind, experiment `exp/daniel/wind-direction`):** ECMWF IFS 10 m wind direction as two mean
covariates of the wind EMOS, `wdir_u = -sin(dir)`, `wdir_v = -cos(dir)` (unit vector; westerly /
southerly > 0). Backtest 52 weeks, daily origins: wind QS 0.5365 → 0.4972 (−7.3 %, CI of the gain
[0.031, 0.048]), 95 % coverage 92.9 → 92.1 %. The row `ens_v3` is now also written for wind
(= the v4 wind EMOS without covariates).

**v6 (res_demand, experiment `exp/daniel/energy-nwp-delta`):** extra regressor
`solar × (t − t_target) / 365.25` (years before the target day), so the solar effect can grow with the
PV build-out (`energy_solar_trend=["res_demand"]`). Backtest 52 weeks: res_demand QS 3.424 → 3.222
(−5.9 %, CI of the gain [0.078, 0.333]), 95 % coverage 89.7 → 89.1 %, bias −1.88 → −0.47 GW. No gain for
demand (not used there).

## The models

**Energy (demand, res_demand)** – one multiple linear regression per target slot
(Fri/Sat × hour ending 12/16/20 German time), unchanged since week 2:

    y(day, h) = b0 + b1 · y(last complete day, h) + b2 · y(same slot one week earlier) + c' · weather forecast + e

Weather forecast = ECMWF run of the Wednesday: temperature, heating degrees, solar (demand);
wind power proxy, solar, temperature, heating degrees (residual load).
Trained on the last `energy_train_weeks` observations of the same weekday and hour.
Holidays and the Christmas/New Year period are removed from the training data (no holiday dummies).

**Weather (temperature, wind) – v3: multi-model ensemble (EMOS)**, `ptsfc/ensemble.py`

Several independent weather centres (ECMWF IFS and AIFS, DWD ICON-EU, NOAA GFS, Météo-France ARPEGE,
UK Met Office, Environment Canada GEM, JMA – `ens_models` in config) are combined statistically,
not copied. For every target time the model is re-estimated from the past forecast–observation
pairs at the same clock hour and lead day (Fri = forecast issued 2 days before, Sat = 3 days):

    members   x_m = forecast of centre m (+ its run one day older if ens_lagged = time-lagged ensemble)
    mean      μ   = a + b · Σ w_m x_m + g' · z_mean        w = softmax(θ): weights ≥ 0, sum 1, ridge towards equal
    spread    σ²  = exp(c + δ' · z_var) + exp(d) · S²      S² = disagreement (variance) between the members
    Y ~ N(μ, σ²)                                           wind on the square-root scale

* the **weights** say how much each source is trusted (learned, not fixed),
* **a, b** correct the common bias at Frankfurt Airport,
* **c, d** make the interval wider when the centres disagree (flow-dependent uncertainty),
* **v4: covariates** z (`ens_covariates`, per variable, standardised, ridge `ens_cov_ridge`).

**v4 (temperature only):** covariates `wind_fc` (multi-model mean 10 m wind forecast: calm evenings cool
more than the models say) and `obs_lag` (last observed same-clock-hour value) in the mean, training window
30 days (`ens_window_days=dict(temperature=30, wind=90)`), ridge 0.3.
Backtest 25.11.2026 (daily origins, 52 weeks): QS 0.690 → 0.670 (−2.9 %, bootstrap CI > 0, gain in both
halves of the year; largest at 20 UTC). Tested without gain: recent model error (`recent_err`), wind in the
variance, empirical distribution. Wind: see the v5 note at the top. Not backtested yet (need a download):
ECMWF cloud cover / radiation / dew point at the station (`cloud`, `sw`, `dew`).
The row `ens_v3` (= week-3 EMOS, `ens_compare_v3`) gives the paired comparison week 3 → week 4.

Parameters are found by minimising the mean CRPS (= quantile score integrated over all levels).
A source is used only when it is available for the target and in ≥ `ens_min_coverage` of the training rows.
Fallback if fewer than `ens_min_models` sources or `ens_min_rows` complete rows: MOS → enhanced lag model → lag regression.
If sources have gaps on different days, members are dropped greedily until enough complete rows remain.

Rows written for comparison: `ens_v3` (week 3), `ens_eq` (same EMOS, equal weights), `mos` (ECMWF only),
`enhanced`, `lagreg`, `climatology`. The column `method` of the submitted rows says which model was used.

**Uncertainty (other models)** – point forecast + `spread` × empirical quantiles of the (leave-one-out) residuals.

**References in the backtest**: the course benchmark for energy (last 20 same weekday/hour values)
and the seasonal climatology for weather (same training window, no regression).

## Files

```
config.py                  all parameters
run_pipeline.py            main script
research/check_ensemble_sources.py  which Open-Meteo model ids work + archive coverage (--all tries more ids)
ptsfc/models.py            THE models – this is the file to improve week by week
ptsfc/ensemble.py          multi-model EMOS for temperature and wind (v4: covariates)
ptsfc/backtest.py          re-runs the same forecast for the last N Wednesdays and scores it
ptsfc/plots.py             preprocessing, calibration and current-forecast plots
ptsfc/data_*.py            SMARD, DWD and Open-Meteo download + cache
ptsfc/utils.py             dates, holidays, OLS + residual quantiles, quantile score
check_submission.*         course check (Python port and original R)
```

## How to improve week by week

1. Change **one thing** at a time.
2. Run the pipeline and compare the backtest summary (`mean_QS`, `cov50`, `cov95`) with the previous version.
3. Keep the change only if the mean quantile score drops (and calibration does not get worse).
4. Write the change and the scores in a changelog (and commit it to git).

### Ensemble knobs to test (one at a time, paired comparison in the backtest output)

| Knob | Try | What it tests |
|---|---|---|
| `ens_covariates` | add `"cloud"`, `"sw"` (temperature, mean) | cloud cover / radiation at the station (download) |
| `ens_models` | drop the source with ~0 weight, add ids from `research/check_ensemble_sources.py --all` | value of each centre |
| `ens_lagged` | False | does the older run add information / spread? |
| `ens_ridge` | 0.0 / 0.2 / 1.0 | learned vs. equal weights (`ens_eq` row = ridge → ∞) |
| `ens_dist` | "empirical" | non-normal tails (mostly wind) |
| `ens_window_days`, `ens_season_days` | per variable, e.g. wind 30 | adaptivity vs. estimation noise |

## Roadmap – candidate improvements (rough order of expected gain / effort)

| # | Improvement | Target | Why | Effort |
|---|---|---|---|---|
| 1 | Tune `*_spread` from backtest coverage: `new = old · 1.96 / z`, with `z = Φ⁻¹((1 + cov95)/2)` | all | Intervals from in-sample residuals tend to be too narrow | trivial |
| 2 | ~~ECMWF ensemble~~ → done in v3 as a multi-centre EMOS; next: add ECMWF-ENS / ICON-EPS spread as an extra variance term once an archive of ensemble runs exists | temperature, wind | More information about the uncertainty | medium |
| 3 | ~~Covariates in the temperature EMOS~~ (done in v4: wind forecast + persistence); next: cloud cover / radiation | temperature | Station-specific, situation-dependent bias | small |
| 4 | Growing PV capacity: `solar × years` as regressor (tested 25.11.2026 offline: QS res_demand −6.5 %, not yet used) | res_demand | v2 residual load 3.3 GWh too high at 12/16 h in summer | small |
| 5 | Energy EMOS with the spread of the weather centres (code ready: `claude/energy_emos.py`, `v4_energy_emos.zip`) | demand, res_demand | Flow-dependent interval width | medium |
| 6 | Holiday dummies (only weekday holidays, minimum number of cases) instead of dropping days | demand, res_demand | Needed for holiday weeks after the Christmas break | small |
| 7 | Evaluate the archived submissions every week (scores vs. benchmark) | all | Real out-of-sample feedback, needed to tune the ensemble | small |
| 8 | Combine several models (quantile averaging), weights from the backtest/archive | all | Combinations are usually more robust | medium |
