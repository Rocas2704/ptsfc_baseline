"""Replay the archived Week 2 weather backtest and evaluate one extra design cell offline."""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]

import hashlib
import io
import json
import subprocess

import numpy as np
import pandas as pd

from build_kit_weather_plots import (
    AUDIT, COLORS, PLOTS, ROOT, SOURCE, TARGETS, bootstrap_indices,
    compare_bootstrap, export_plot, load_scores,
)
from config import HORIZONS, QCOLS
from ptsfc.models import DAY, H, forecast_weather, forecast_weather_enhanced
from ptsfc.utils import mean_qs


OUT = PLOTS / "week2_weather_factorial"
VINTAGE = "99c61d962f3f4ccac8eb207b758775b174a2d15a"
CACHE_PATH = "data/dwd_01420_weather.pkl"
MODEL_LABELS = {"W0": "S1", "W1": "S2", "W2d": "H1", "W2a": "H2", "W2c": "HF1", "W2b": "HF2"}
VARIANTS = {"W1": "lag2", "W2d": "full_lag1", "W2a": "full_lag2",
            "W2c": "fourier_lag1", "W2b": "fourier"}
WEDNESDAYS = pd.date_range("2025-11-05", "2026-10-28", freq="W-WED")
KEYS = ["target", "origin", "horizon"]
CONTRASTS = {
    "second_lag_without_fourier": {"H1": 1, "H2": -1},
    "second_lag_with_fourier": {"HF1": 1, "HF2": -1},
    "fourier_with_one_lag": {"H1": 1, "HF1": -1},
    "fourier_with_two_lags": {"H2": 1, "HF2": -1},
    "lag_fourier_interaction": {"H2": 1, "HF2": -1, "H1": -1, "HF1": 1},
    "full_vs_seasonal_one_lag": {"S1": 1, "H1": -1},
    "full_vs_seasonal_two_lags": {"S2": 1, "H2": -1},
}


def git_blob(revision, path):
    return subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_weather(blob):
    # Same normalization as load_weather_data, with the archived local pickle as input.
    raw = pd.read_pickle(io.BytesIO(blob)).drop_duplicates("time").set_index("time").sort_index()
    weather = raw[["temperature", "wind"]].asfreq("h")
    if str(weather.index.tz) != "UTC":
        raise ValueError("Expected the hourly UTC station cache.")
    return weather


def lag_fit(known, target, origin, horizon, t0, cfg, variant, baseline):
    valid_time = (origin + DAY).tz_localize("UTC") + horizon * H
    q = forecast_weather_enhanced(
        known, target, origin, valid_time, t0, dict(cfg, weather_enhanced_variant=variant),
    )
    # The five-model archive used W0 on enhanced-model failure.
    return (baseline, True) if q is None else (q, False)


def replay_archived_cases(weather, cfg, archived):
    archive = archived.set_index(KEYS + ["model"]).sort_index()
    rows, fallbacks = [], []
    model_max_error = dict.fromkeys(MODEL_LABELS, 0.0)
    for (target, origin, horizon), cases in archived.groupby(KEYS):
        cutoff = origin.tz_localize("UTC") - H
        known = weather.loc[:cutoff]
        t0 = known[target].last_valid_index()
        baseline_row = forecast_weather(known, target, origin, horizon, cfg)[0]
        baseline = np.array([baseline_row[q] for q in QCOLS])
        valid_time = pd.Timestamp(baseline_row["target_time"])
        actual = weather.at[valid_time, target]
        if not cases["target_time"].eq(baseline_row["target_time"]).all() or not cases["obs"].eq(actual).all():
            raise ValueError(f"Archived case differs from station cache: {target}, {origin}, {horizon}")

        for model in MODEL_LABELS:
            q, fallback = (baseline, False) if model == "W0" else lag_fit(
                known, target, origin, horizon, t0, cfg, VARIANTS[model], baseline,
            )
            fallbacks.append(dict(target=target, origin=origin, horizon=horizon, model=model, fallback=fallback))
            if model == "W2d":
                rows.append(dict(target=target, origin=origin, horizon=horizon, model=model,
                                 target_time=baseline_row["target_time"], obs=actual, fallback=fallback,
                                 cutoff=cutoff, last_observation=t0, **dict(zip(QCOLS, q))))
            else:
                original = archive.loc[(target, origin, horizon, model), QCOLS].to_numpy(float)
                np.testing.assert_allclose(q, original, rtol=0, atol=1e-10,
                                           err_msg=f"{target} {origin.date()} {horizon} {model}")
                model_max_error[model] = max(model_max_error[model], float(np.max(np.abs(q - original))))
    model_max_error.pop("W2d")
    new = pd.DataFrame(rows)
    new["qs"] = mean_qs(new[QCOLS], new["obs"])
    return new, pd.DataFrame(fallbacks), model_max_error


def submission_audit(cfg):
    submission_path = ROOT / "reports/week2/archive/20261111_MyTeam.csv"
    submission = pd.read_csv(submission_path, parse_dates=["forecast_date"])
    submission["horizon"] = submission["horizon"].str.split().str[0].astype(int)
    submission = submission[submission["target"].isin(TARGETS)].set_index(["target", "horizon"])
    origin = submission["forecast_date"].unique().item()
    origin = pd.Timestamp(origin)
    stored = pd.read_csv(ROOT / "reports/week2/output/all_models_20261111.csv").set_index(["target", "horizon"])
    rows = []

    def record(target, model, vintage, residuals, quantiles):
        actual = submission.loc[target, QCOLS].sort_index().to_numpy()
        error = np.sort(quantiles, axis=1).round(3) - actual
        rows.append(dict(target=target, model=model, cache_revision=vintage, residuals=residuals,
                         n_horizons=len(error), matching_horizons=int((error == 0).all(axis=1).sum()),
                         max_abs_quantile_difference=float(np.abs(error).max())))

    for target in TARGETS:
        for model, group in stored.loc[target].groupby("model"):
            record(target, f"archived_all_models:{model}", "", "", group.sort_index()[QCOLS].to_numpy())
    seen = set()
    cutoff = origin.tz_localize("UTC") - H
    revisions = subprocess.check_output(
        ["git", "log", "--all", "--format=%H", "--", CACHE_PATH], cwd=ROOT, text=True,
    ).splitlines()
    for vintage in dict.fromkeys([VINTAGE, *revisions]):
        blob = git_blob(vintage, CACHE_PATH)
        if digest(blob) in seen:
            continue
        seen.add(digest(blob))
        known = read_weather(blob).loc[:cutoff]
        for target in TARGETS:
            t0 = known[target].last_valid_index()
            for residuals in ("in_sample", "loo"):
                settings = dict(cfg, residuals=residuals)
                candidates = {model: [] for model in MODEL_LABELS if model != "W2d"}
                for horizon in sorted(HORIZONS):
                    row = forecast_weather(known, target, origin, horizon, settings)[0]
                    baseline = np.array([row[q] for q in QCOLS])
                    candidates["W0"].append(baseline)
                    for model, variant in VARIANTS.items():
                        if model == "W2d":
                            continue
                        q, _ = lag_fit(known, target, origin, horizon, t0, settings, variant, baseline)
                        candidates[model].append(q)
                for model, q in candidates.items():
                    record(target, model, vintage, residuals, np.array(q))
    return pd.DataFrame(rows), digest(submission_path.read_bytes())


def companion_backtest_audit(archived):
    companion = pd.read_csv(ROOT / "reports/week2/output/backtest_20261111.csv", parse_dates=["origin"])
    companion = companion[companion["model"].eq("model") & companion["target"].isin(TARGETS)]
    paired = archived.merge(companion[KEYS + QCOLS], on=KEYS, suffixes=("", "_companion"),
                            validate="many_to_one")
    error = paired[QCOLS].to_numpy() - paired[[f"{q}_companion" for q in QCOLS]].to_numpy()
    paired["matches"] = np.abs(error).max(axis=1) <= 1e-10
    return paired.groupby(["target", "model"])["matches"].agg(n_common_cases="size", n_exact_matches="sum")


def export_factorial_plot(target, cumulative, formats=("png", "pdf")):
    colors = {label: COLORS.get(model, "#80548D") for model, label in MODEL_LABELS.items()}
    export_plot(target, cumulative, reference="S1", colors=colors, styles={"H1": "-."},
                destination=OUT / f"{target}_factorial_kit", formats=formats, reference_legend_in=("png",))


def analyse(scores):
    indices = bootstrap_indices(len(WEDNESDAYS))
    aggregates, weekly_rows, contrasts, contrast_weeks = [], [], [], []
    for target in TARGETS:
        target_contrasts = {}
        cases = scores.xs(target, level="target").rename(columns=MODEL_LABELS)
        weekly = cases.groupby("origin").mean()
        if not weekly.index.equals(WEDNESDAYS):
            raise ValueError(f"The forecast origins differ from the archived calendar for {target}.")
        pooled = cases.mean()
        gains = weekly.rsub(weekly["S1"], axis=0)
        for model, label in MODEL_LABELS.items():
            delta = pooled["S1"] - pooled[label]
            aggregates.append(dict(target=target, model=model, label=label, mean_qs=pooled[label],
                                   delta_qs_vs_w0=delta, improvement_pct=100 * delta / pooled["S1"],
                                   n_forecasts=len(cases), n_wednesdays=len(weekly),
                                   n_quantiles=len(cases) * len(QCOLS)))
            weekly_rows.append(pd.DataFrame(dict(
                target=target, model=model, label=label, qs=weekly[label], gain_vs_w0=gains[label],
                cumulative_gain_vs_w0=gains[label].cumsum(), n_forecasts=cases.groupby("origin").size(),
            )))

        definitions = {f"{label}_vs_S1": {"S1": 1, label: -1} for label in weekly if label != "S1"}
        for name, weights in (definitions | CONTRASTS).items():
            weights = pd.Series(weights)
            difference = weekly[weights.index].dot(weights)
            target_contrasts[name] = difference
            for block, sample in indices.items():
                low, high, p = compare_bootstrap(difference, sample)
                contrasts.append(dict(
                    target=target, comparison=name, case_weighted_gain=pooled[weights.index].dot(weights),
                    mean_weekly_gain=difference.mean(), block_weeks=block, ci95_low=low, ci95_high=high,
                    p_two_sided=p, n_wednesdays=len(weekly), n_forecasts=len(cases),
                ))
        export_factorial_plot(target, gains.drop(columns="S1").cumsum())
        contrast_weeks.append(pd.DataFrame(target_contrasts).assign(target=target))
    return pd.DataFrame(aggregates), pd.concat(weekly_rows), pd.DataFrame(contrasts), pd.concat(contrast_weeks)


def main():
    archived = pd.read_csv(SOURCE, parse_dates=["origin"])
    cfg = json.loads((AUDIT.parent / "workspace_validation/full_experiment/run.json").read_text())["configuration"]
    cfg.update(weather_method="lagreg", residuals="in_sample")
    blob = git_blob(VINTAGE, CACHE_PATH)
    original_scores = load_scores()
    new, fallback, errors = replay_archived_cases(read_weather(blob), cfg, archived)
    new_scores = new.set_index(KEYS)["qs"]
    if set(new_scores.index) != set(original_scores.index):
        raise ValueError("The extension does not cover the original forecast cases.")
    scores = original_scores.assign(W2d=new_scores).loc[:, list(MODEL_LABELS)]
    for target in TARGETS:
        weekly = scores.xs(target, level="target").groupby("origin").mean()
        expected = pd.read_csv(AUDIT / f"{target}_weekly_QS.csv", index_col="origin", parse_dates=True)
        pd.testing.assert_frame_equal(weekly[expected.columns], expected, check_names=False, rtol=0, atol=1e-12)

    submission, submission_hash = submission_audit(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    aggregates, weekly, contrasts, contrast_weeks = analyse(scores)
    reference_summary = pd.read_csv(AUDIT / "weather_summary_for_report.csv")
    matched = aggregates.merge(reference_summary, on=["target", "model"], validate="one_to_one")
    np.testing.assert_allclose(matched["mean_qs"], matched["QS"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(matched["n_forecasts"], matched["n"])
    for target, table in aggregates.groupby("target", sort=False):
        table.to_csv(OUT / f"{target}_qs.csv", index=False)
    new.to_csv(OUT / "W2d_predictions.csv", index=False)
    weekly.to_csv(OUT / "weekly_scores.csv")
    contrasts[contrasts["block_weeks"].eq(4)].to_csv(OUT / "paired_comparisons.csv", index=False)
    contrasts.to_csv(OUT / "block_length_sensitivity.csv", index=False)
    contrast_weeks.to_csv(OUT / "weekly_contrasts.csv")
    fallback.groupby(["target", "model"])["fallback"].agg(["size", "sum"]).to_csv(OUT / "fallback_counts.csv")
    submission.to_csv(OUT / "submission_audit.csv", index=False)
    companion_backtest_audit(archived).to_csv(OUT / "submission_companion_backtest.csv")
    provenance = dict(cache_revision=VINTAGE, cache_path=CACHE_PATH, cache_sha256=digest(blob),
                      archived_forecast_sha256=digest(SOURCE.read_bytes()),
                      archived_submission_sha256=submission_hash, archived_forecast_max_abs_error=errors,
                      weather_training_years=cfg["weather_train_years"], weather_season_days=cfg["weather_season_days"],
                      weather_spread=cfg["weather_spread"], residuals=cfg["residuals"])
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
