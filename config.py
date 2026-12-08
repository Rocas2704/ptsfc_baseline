"""
PTSFC 2026/27 - CONFIGURATION (v4: covariates in the temperature EMOS)

This file IS the model specification that gets submitted. Change it only through a pull request
that shows the backtest evidence (see CONTRIBUTING.md); every run stores a full copy of it in
its manifest.json. Command-line flags of run_pipeline.py override the "General" block per run.
"""

CFG = dict(
    # ----------------------------------------------------------- General --
    team_name="MonteCarloMafia",          # -> <YYYYMMDD>_MonteCarloMafia.csv
    forecast_date=None,          # None = next Wednesday (today if Wednesday); or "2026-11-04" (CLI: --date)
    offline=False,               # True = use only the cached data in data/ (CLI: --offline)
    dir_data="data",             # local download cache (not in git; hashes go into every manifest)
    dir_output="runs",           # runs/<date>/<UTC time>_<user>/ for EVERY run (not in git)
    dir_archive="submissions",   # submissions/<date>/: the uploaded file + manifest (in git; written by --final)
    r_check_script="check_submission.R",  # also run the R check if Rscript is installed
    make_plots=True,
    run_backtest=True,
    backtest_weeks=52,
    backtest_weather_daily=True,  # weather backtest: every day as origin (not only Wednesdays)

    # Uncertainty: "loo" = leave-one-out residuals (out-of-sample) -> spreads back to 1.0
    residuals="loo",

    # ----------------------------------------------------- Energy (SMARD) --
    energy_source="api",                           # "api" or "csv" (raw SMARD export)
    energy_csv_path=None,
    energy_csv_cols=dict(demand=3, res_demand=6),
    smard_filters=dict(demand=410, res_demand=4359),
    smard_resolution="hour",
    energy_start_date="2020-01-01",

    energy_train_weeks=104,      # training window: last N same-weekday observations
    energy_spread=dict(demand=1.0, res_demand=1.0),   # interval width multiplier

    # v2: ECMWF forecast as regressors (names = keys built in data_nwp.load_energy_nwp)
    energy_use_nwp=True,
    energy_nwp_features=dict(
        demand=["temp", "hdd", "solar"],
        res_demand=["wind_power", "solar", "temp", "hdd"],
    ),
    # (name, lat, lon) averaged per group; wind = north, solar = south, load = big cities
    energy_nwp_points=dict(
        wind=[("husum", 54.48, 9.05), ("emden", 53.37, 7.21), ("rostock", 54.09, 12.10),
              ("magdeburg", 52.13, 11.62), ("cottbus", 51.76, 14.33)],
        solar=[("munich", 48.14, 11.58), ("stuttgart", 48.78, 9.18), ("nuremberg", 49.45, 11.08),
               ("leipzig", 51.34, 12.37), ("hanover", 52.37, 9.73)],
        load=[("berlin", 52.52, 13.40), ("hamburg", 53.55, 9.99), ("cologne", 50.94, 6.96),
              ("munich", 48.14, 11.58), ("frankfurt", 50.11, 8.68)],
    ),
    # EXPERIMENT (docs/DECISIONS.md): regressors as change x(target) - x(last complete day, same hour, lead 0)
    energy_nwp_delta=False,
    # v6 (docs/DECISIONS.md): extra regressor solar x (t - t_target) in years (PV build-out); True or list
    # of targets. Backtest 2026-12-02: res_demand QS 3.424 -> 3.222 (-5.9 %, CI > 0); demand no gain.
    energy_solar_trend=["res_demand"],
    wind_power_curve=dict(cut_in=3.0, rated=12.0, cut_out=25.0),
    hdd_base=15.0,               # heating degrees = max(hdd_base - temp, 0)

    # ------------------------------------------------- Weather (DWD 1420) --
    dwd_station_id=1420,
    station_lat=50.0259,         # Frankfurt/Main airport
    station_lon=8.5213,
    weather_train_years=10,      # years of history used for training
    weather_season_days=30,      # only training days within +/- N days of the target's day of year
    weather_spread=dict(temperature=1.0, wind=1.0),

    # Submitted weather model: "ensemble" | "enhanced" | "mos" | "lagreg"
    # fallbacks: ensemble -> mos -> enhanced -> lagreg (the first one that can be fitted is submitted)
    weather_method="ensemble",
    weather_enhanced_variant="lag2",   # lag2 | full_lag2 | fourier | fourier_lag1, or a dict per variable
    # MOS (single model = ECMWF, still computed for comparison)
    wind_sqrt=True,
    mos_window_days=60,          # last N days ...
    mos_season_days=30,          # ... + same season (+/- N days) in earlier years
    mos_min_rows=60,

    # ------------------------------------- v3: multi-model ensemble (EMOS) --
    # Members = deterministic runs of independent weather centres (Open-Meteo Previous Runs API).
    # Model ids that do not exist / have no archive are skipped automatically
    # (python research/check_ensemble_sources.py shows which ones work and their coverage).
    ens_models=[
        "ecmwf_ifs025",                    # ECMWF IFS (physics)
        "ecmwf_aifs025_single",            # ECMWF AIFS (machine-learning model, archive shorter)
        "icon_eu",                         # DWD ICON-EU 7 km
        "gfs_global",                      # NOAA GFS
        "meteofrance_arpege_europe",       # Meteo-France ARPEGE
        "ukmo_global_deterministic_10km",  # UK Met Office
        "gem_global",                      # Environment Canada GEM
        "jma_gsm",                         # Japan JMA GSM (coarse, but independent)
    ],
    ens_lagged=True,             # also use the run one day older of every model (time-lagged members)
    # training: last N days ... (v4: per variable; temperature 30 days, backtest 25.11.2026)
    ens_window_days=dict(temperature=30, wind=90),
    ens_season_days=45,          # ... + same season (+/- N days) in earlier years (archive from Jan 2024)
    ens_min_rows=120,            # minimum complete training rows, else fallback
    ens_min_models=2,            # minimum number of different weather centres
    ens_min_coverage=0.6,        # a member is used only if present in >= 60% of the training rows
    ens_ridge=0.05,              # shrinks the combination weights towards equal weights
    ens_dist="normal",           # "normal" (EMOS) | "empirical" (mu + sigma * standardised residual quantiles)
    ens_obs_lag=False,           # add the last observed same-hour value to the mean (persistence)
    ens_compare_equal=True,      # also compute "ens_eq" (same EMOS, equal weights) for comparison

    # v4: covariates of the EMOS, per variable: "mean" -> added to mu, "var" -> log-linear in the
    # baseline variance exp(c + delta' z). Standardised, ridge ens_cov_ridge. Available names:
    #   wind_fc    multi-model mean 10 m wind forecast (calm evenings cool more than the models say)
    #   temp_fc    multi-model mean temperature forecast
    #   obs_lag    last observed same-clock-hour value (persistence)
    #   recent_err mean error of the centres (lead 1) over the last ens_err_days days
    #   cloud, sw, dew  ECMWF cloud cover / shortwave radiation / dew point at the station (download,
    #                   see ens_cov_download; not backtested yet)
    #   ens_sd     log spread of the ECMWF 51-member ensemble (lead k; wind on the sqrt scale). Meant for
    #              "var". Needs the ensemble mean/spread archive (ens_bench_mean_model). PRE-REGISTERED
    #              EXPERIMENT (docs/DECISIONS.md), not used until backtested.
    # Backtest 25.11.2026 (daily origins, 52 weeks, temperature): wind_fc + obs_lag + 30-day window
    # + ridge 0.3: QS 0.690 -> 0.670 (-2.9 %, bootstrap CI > 0, gain in both halves of the year);
    # recent_err, wind_fc in the variance and the empirical distribution: no gain.
    ens_covariates=dict(
        temperature=dict(mean=["wind_fc", "obs_lag"], var=[]),
        wind=dict(mean=["wdir_u", "wdir_v"], var=[]),   # EXPERIMENT: ECMWF wind direction (unit vector)
    ),
    ens_cov_ridge=0.3,
    # EXPERIMENT, OFF (vars=[]): extra covariates, one row per variant, same EMOS otherwise (switch on: --ens-cov).
    #   mm_sd = log sd across the 8 centres (wind: sqrt scale) in the variance; cloud = ECMWF cloud cover (download).
    ens_compare_cov=dict(vars=[], variants={
        "ens_mmsd": dict(vars=["temperature", "wind"], cov=dict(
            temperature=dict(mean=["wind_fc", "obs_lag"], var=["mm_sd"]), wind=dict(mean=["wdir_u", "wdir_v"], var=["mm_sd"]))),
        "ens_cloud_m": dict(vars=["temperature"], cov=dict(temperature=dict(mean=["wind_fc", "obs_lag", "cloud"], var=[]))),
        "ens_cloud_v": dict(vars=["temperature"], cov=dict(temperature=dict(mean=["wind_fc", "obs_lag"], var=["cloud"]))),
    }),
    # EXPERIMENT, OFF (vars=[]): weighted CRPS fit. Rows "ens_w_*" vs "model"; switch on with --ens-w.
    #   halflife: weight 0.5**(age/halflife) (days); season: factor for rows OUTSIDE the recent window (earlier years)
    ens_compare_w=dict(vars=[], variants={
        "ens_w_hl": dict(ens_window_days=90, ens_weight_halflife=30),    # longer window, recent days count more
        "ens_w_s2": dict(ens_weight_season=2.0),                         # earlier years (same season) count double
        "ens_w_s05": dict(ens_weight_season=0.5),                        # earlier years count half
        # season only: train ONLY on +/- N days around the target date in EARLIER years (no recent days)
        "ens_so30": dict(ens_window_days=0, ens_season_days=30, ens_season_only=True, ens_min_rows=60),
        "ens_so45": dict(ens_window_days=0, ens_season_days=45, ens_season_only=True, ens_min_rows=60),
        "ens_so60": dict(ens_window_days=0, ens_season_days=60, ens_season_only=True, ens_min_rows=60),
    }),
    # EXPERIMENT, OFF (vars=[]): extra row "ens_sd" = submitted EMOS + log ECMWF-ENS spread in the variance.
    # Switch on for a run with: python run_pipeline.py --ens-sd (never changes "model").
    # ens_sd0 = same EMOS without the spread, both with a 90-day window (the spread archive starts 2026-03).
    ens_compare_sd=dict(vars=[], cfg=dict(ens_window_days=90, ens_season_days=-1, ens_min_rows=60)),
    ens_err_days=3,
    ens_cov_download=dict(cloud="cloud_cover", sw="shortwave_radiation", dew="dew_point_2m",
                          wdir="wind_direction_10m"),   # wdir -> covariates wdir_u / wdir_v
    # extra row "ens_v3" = the week-3 EMOS (no covariates, 90-day window) for the paired comparison
    ens_compare_v3=dict(vars=["temperature", "wind"], cfg=dict(ens_window_days=90, ens_covariates={})),

    # ------------------------- Course weather benchmark: raw ECMWF-ENS (ptsfc/ecmwf_ens.py) --
    # The course scores temperature/wind against the 51 raw ECMWF IFS 0.25 ensemble members (latest run on
    # Wednesday afternoon, quantile() type 7). Open-Meteo keeps the members only ~3 days, so they are
    # archived on the Wednesday (run_pipeline.py --final, or python archive_ecmwf_ens.py) and the
    # evaluation of our submissions uses that archive as the weather reference.
    ens_bench_url="https://ensemble-api.open-meteo.com/v1/ensemble",
    ens_bench_model="ecmwf_ifs025",
    ens_bench_min_members=40,
    ens_bench_earliest_utc=12,   # do not archive before 12 UTC on the Wednesday (06 UTC run not out yet)
    dir_ens_bench="benchmarks/ecmwf_ens",   # tracked in git (small: 12 target hours x 51 members per week)
    # Backtest approximation: ensemble mean + spread (kept longer by Open-Meteo) -> normal quantiles,
    # row "ecmwf_ens_approx". Verified 2026-12-08 (research/check_ens_mean_archive.py): the Previous Runs API
    # serves ecmwf_ifs025_ensemble_mean with <var>, <var>_spread and _previous_day1..3 from 2026-03-01
    # (spread lead days from ~2026-03-21). Fri targets use _previous_day2, Sat _previous_day3 (lead_day()).
    # If it cannot be loaded, the row and the "ens_sd" covariate are simply skipped.
    ens_bench_approx=True,
    ens_bench_mean_model="ecmwf_ifs025_ensemble_mean",
    ens_bench_mean_url=None,     # None = nwp_url (Previous Runs API: lead-day columns)
    ens_bench_mean_start_date="2026-03-01",   # archive start; earlier chunks are empty (and cost rate limit)

    # ---------------------------------------------- NWP (Open-Meteo, ECMWF) --
    nwp_enabled=True,
    nwp_url="https://previous-runs-api.open-meteo.com/v1/forecast",
    nwp_model="ecmwf_ifs025",
    nwp_start_date="2024-01-01",  # archive of the Previous Runs API
    nwp_max_lead_day=3,          # Fri = d2, Sat = d3 (the ensemble downloads one more day if ens_lagged)
    nwp_chunk_days=90,           # days per request
    nwp_refresh_days=7,          # re-download the last N days on every run
    nwp_pause_s=0.3,             # pause between requests (Open-Meteo rate limits)

    # ---------------------------------------------- Paired comparisons --
    # (target, reference, candidate); "model" = what is submitted
    comparisons=[
        ("demand", "lagonly", "model"),
        ("res_demand", "lagonly", "model"),
        ("temperature", "enhanced", "model"),
        ("temperature", "mos", "model"),
        ("temperature", "ens_eq", "model"),
        ("temperature", "ens_v3", "model"),       # v4: week 3 -> week 4
        ("wind", "enhanced", "model"),
        ("wind", "mos", "model"),
        ("wind", "ens_eq", "model"),
        ("wind", "ens_v3", "model"),              # EXPERIMENT: wind direction vs. current wind EMOS
        ("temperature", "model", "ens_w_hl"), ("temperature", "model", "ens_w_s2"), ("temperature", "model", "ens_w_s05"),
        ("wind", "model", "ens_w_hl"), ("wind", "model", "ens_w_s2"), ("wind", "model", "ens_w_s05"),   # EXPERIMENT (--ens-w)
        ("temperature", "model", "ens_so30"), ("temperature", "model", "ens_so45"), ("temperature", "model", "ens_so60"),
        ("wind", "model", "ens_so30"), ("wind", "model", "ens_so45"), ("wind", "model", "ens_so60"),
        ("temperature", "model", "ens_mmsd"), ("wind", "model", "ens_mmsd"),
        ("temperature", "model", "ens_cloud_m"), ("temperature", "model", "ens_cloud_v"),   # EXPERIMENT (--ens-cov)
        ("temperature", "ens_sd0", "ens_sd"),     # EXPERIMENT (only with --ens-sd): spread in the variance
        ("wind", "ens_sd0", "ens_sd"),
        ("temperature", "ecmwf_ens_approx", "model"),   # vs. course benchmark (approximation, mean + spread)
        ("wind", "ecmwf_ens_approx", "model"),
    ],
    bootstrap_block_days=28,
    bootstrap_n=2000,

    # Calendar days removed from TRAINING (holidays + Christmas/New Year period)
    drop_holidays_from_training=True,
)

# Submission format constants (do not change)
QUANTILES = [0.025, 0.25, 0.5, 0.75, 0.975]
QCOLS = ["q0.025", "q0.25", "q0.5", "q0.75", "q0.975"]
HORIZONS = [36, 40, 44, 60, 64, 68]
TARGETS = ["demand", "res_demand", "temperature", "wind"]
