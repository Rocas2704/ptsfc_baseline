"""Export the Week 2 KIT figures and result CSVs from the frozen weather backtest."""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from config import HORIZONS, QCOLS
from ptsfc.utils import mean_qs

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]   # project root; this script lives in research/
WEEK2 = ROOT / "reports" / "week2" / "output"
SOURCE = WEEK2 / "weather_experiment" / "predictions.csv"
AUDIT = WEEK2 / "weather_audit"
PLOTS = ROOT / "reports" / "plots"
RESULTS = PLOTS / "results"
MODELS = ("W0", "W1", "W2a", "W2b", "W2c")
TARGETS = ("temperature", "wind")
COLORS = dict(zip(MODELS, ("#424242", "#00876C", "#4664AA", "#57B8A9", "#8A8A8A")))
BLOCK_LENGTHS = (2, 4, 8)
N_BOOT = 50_000
SEED = 20261108


def load_scores():
    forecasts = pd.read_csv(SOURCE, parse_dates=["origin"])
    keys = ["target", "origin", "horizon"]
    cases = forecasts.groupby(keys)
    if (
        set(forecasts["model"]) != set(MODELS)
        or set(forecasts["target"]) != set(TARGETS)
        or set(forecasts["horizon"]) != set(HORIZONS)
        or forecasts[keys + ["model", "target_time"]].isna().any().any()
        or forecasts.duplicated(keys + ["model"]).any()
        or not cases["model"].size().eq(len(MODELS)).all()
        or not cases[["obs", "target_time"]].nunique().eq(1).all().all()
        or not np.isfinite(forecasts[["obs", "qs", *QCOLS]].to_numpy()).all()
    ):
        raise ValueError("The archived forecasts do not form complete, matched model pairs.")
    forecasts["qs_checked"] = mean_qs(forecasts[QCOLS], forecasts["obs"])
    np.testing.assert_allclose(forecasts["qs_checked"], forecasts["qs"], rtol=0, atol=1e-12)
    return forecasts.pivot(index=keys, columns="model", values="qs_checked").loc[:, list(MODELS)]


def bootstrap_indices(n):
    rng = np.random.default_rng(SEED)
    indices = {}
    for length in BLOCK_LENGTHS:
        starts = rng.integers(n, size=(N_BOOT, int(np.ceil(n / length))))
        blocks = (starts[:, :, None] + np.arange(length)) % n
        indices[length] = blocks.reshape(N_BOOT, -1)[:, :n]
    return indices


def compare_bootstrap(difference, indices):
    mean = difference.mean()
    centered = difference.to_numpy() - mean
    draws = centered[indices].mean(axis=1)
    lower, upper = np.quantile(draws, [0.025, 0.975])
    left = np.count_nonzero(draws <= mean)
    right = np.count_nonzero(draws >= mean)
    p_value = min(1.0, 2 * (1 + min(left, right)) / (1 + len(draws)))
    return mean - upper, mean - lower, p_value


def export_plot(target, cumulative, *, destination=None, colors=COLORS, reference="W0", styles=None,
                formats=("png", "pdf"), reference_legend_in=()):
    destination = destination or PLOTS / f"{target}_lag_study_kit"
    styles = styles or {}
    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.labelcolor": "#262626",
        "axes.edgecolor": "#707070",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "pdf.fonttype": 42,
    }):
        fig, ax = plt.subplots(figsize=(7.2, 4.65), facecolor="white", layout="constrained")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.7)
        for model in cumulative:
            ax.plot(cumulative.index, cumulative[model], color=colors[model],
                    linestyle=styles.get(model, "-"), lw=2.3, label=model)
        zero_line = ax.axhline(0, color=colors[reference], linestyle=(0, (5, 3)), lw=1.45, zorder=1.9)
        ax.annotate(
            reference, xy=(1, 0), xycoords=("axes fraction", "data"),
            xytext=(4, 0), textcoords="offset points", va="center",
            color=colors[reference], fontsize=10, annotation_clip=False,
        )
        ax.set(
            xlabel="Prognosemittwoch",
            ylabel=f"Kumulierter QS-Vorteil gegenüber {reference}",
            facecolor="white",
        )
        ax.text(0, 1.055, f"Positive Werte = besser als {reference}", transform=ax.transAxes,
                va="center", color=colors[reference], fontsize=11)
        ax.set_xlim(cumulative.index[0] - pd.Timedelta(days=5),
                    cumulative.index[-1] + pd.Timedelta(days=5))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%y"))
        handles, labels = ax.get_legend_handles_labels()
        for extension in formats:
            include_reference = extension in reference_legend_in
            zero_line.set_color("black" if include_reference else colors[reference])
            legend_handles = [zero_line, *handles] if include_reference else handles
            legend_labels = [reference, *labels] if include_reference else labels
            ncol = (len(legend_labels) + 1) // 2
            order = [i for col in range(ncol) for i in (col, col + ncol) if i < len(legend_labels)]
            ax.legend(
                [legend_handles[i] for i in order], [legend_labels[i] for i in order],
                loc="lower right", bbox_to_anchor=(1, 1.01), bbox_transform=ax.transAxes,
                ncol=ncol, frameon=False,
                borderpad=0.35, labelspacing=0.3, columnspacing=1.0, handlelength=1.8,
            )
            fig.savefig(destination.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")
        plt.close(fig)


def diagnostics(difference):
    best = difference.nlargest(3)
    positive = difference[difference > 0]
    return {
        "n_paired_wednesdays": len(difference),
        "n_better": len(positive),
        "fraction_better": len(positive) / len(difference),
        "n_tied": int(difference.eq(0).sum()),
        "best_wednesday": best.index[0].date(),
        "best_week_gain": best.iloc[0],
        "mean_without_best_week": difference.drop(best.index[:1]).mean(),
        "top3_wednesdays": " ".join(best.index.strftime("%Y-%m-%d")),
        "top3_gain_sum": best.sum(),
        "top3_share_of_positive_gain": best.sum() / positive.sum(),
        "mean_without_best_3": difference.drop(best.index).mean(),
        "first_half_mean": difference.iloc[:len(difference) // 2].mean(),
        "second_half_mean": difference.iloc[len(difference) // 2:].mean(),
        "earlier_39_mean": difference.iloc[:-13].mean(),
        "last_13_mean": difference.iloc[-13:].mean(),
        "last_13_net_gain": difference.iloc[-13:].sum(),
        "last_13_weeks_better": int(difference.iloc[-13:].gt(0).sum()),
    }


def main():
    forecasts = load_scores()
    aggregate_rows, statistical_rows, diagnostic_rows, rank_rows = [], [], [], []
    weekly_tables = []
    for target in TARGETS:
        cases = forecasts.xs(target, level="target")
        weekly = cases.groupby("origin").mean()
        if len(weekly) != 52 or not weekly.index.equals(pd.date_range(weekly.index[0], periods=52, freq="W-WED")):
            raise ValueError(f"Expected 52 consecutive forecast Wednesdays for {target}.")
        archived = pd.read_csv(AUDIT / f"{target}_weekly_QS.csv", index_col="origin", parse_dates=True)
        pd.testing.assert_frame_equal(weekly, archived, check_names=False, rtol=0, atol=1e-12)
        pooled = cases.mean()
        gains = weekly.rsub(weekly["W0"], axis=0)
        cumulative = gains.cumsum()
        indices_by_length = bootstrap_indices(len(weekly))

        for model in MODELS:
            difference = pooled["W0"] - pooled[model]
            aggregate_rows.append({
                "target": target, "model": model, "mean_qs": pooled[model],
                "delta_qs_vs_w0": difference, "improvement_pct": 100 * difference / pooled["W0"],
                "n_wednesdays": len(weekly), "n_forecasts": len(cases),
                "n_quantile_observations": len(cases) * len(QCOLS),
            })
            if model == "W0":
                continue
            paired = gains[model]
            diagnostic_rows.append({"target": target, "model": model, **diagnostics(paired)})
            for length, indices in indices_by_length.items():
                low, high, p_value = compare_bootstrap(paired, indices)
                statistical_rows.append({
                    "target": target, "model": model, "block_weeks": length,
                    "n_paired_wednesdays": len(paired), "mean_paired_advantage": paired.mean(),
                    "ci95_low": low, "ci95_high": high, "p_two_sided": p_value,
                })

        winners = weekly.eq(weekly.min(axis=1), axis=0)
        for period, window in {
            "first_26": weekly.iloc[:26], "last_26": weekly.iloc[26:],
            "first_39": weekly.iloc[:39], "last_13": weekly.iloc[-13:],
        }.items():
            scores = window.mean()
            for model, rank in scores.rank(method="min").items():
                rank_rows.append({
                    "target": target, "period": period, "start": window.index[0].date(),
                    "end": window.index[-1].date(), "model": model, "weekly_weighted_mean_qs": scores[model],
                    "rank": int(rank), "weeks_with_lowest_qs": int(winners.loc[window.index, model].sum()),
                })
        weekly_tables.append(
            weekly.join(gains.add_prefix("gain_")).join(cumulative.add_prefix("cumulative_gain_"))
            .assign(target=target, n_forecasts=cases.groupby("origin").size())
        )

    aggregate = pd.DataFrame(aggregate_rows)
    archived_summary = pd.read_csv(AUDIT / "weather_summary_for_report.csv")
    verification = aggregate.merge(archived_summary, on=["target", "model"], validate="one_to_one")
    np.testing.assert_array_equal(verification["n_forecasts"], verification["n"])
    np.testing.assert_allclose(verification["mean_qs"], verification["QS"], rtol=0, atol=1e-12)

    RESULTS.mkdir(parents=True, exist_ok=True)
    for target, table in aggregate.groupby("target", sort=False):
        table.drop(columns="target").to_csv(RESULTS / f"{target}_qs.csv", index=False)
    inference = pd.DataFrame(statistical_rows)
    inference[inference["block_weeks"].eq(4)].to_csv(RESULTS / "paired_inference.csv", index=False)
    inference.to_csv(RESULTS / "block_length_sensitivity.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(RESULTS / "paired_diagnostics.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(RESULTS / "period_rankings.csv", index=False)
    pd.concat(weekly_tables).to_csv(RESULTS / "weekly_qs_and_advantages.csv")
    for table, target in zip(weekly_tables, TARGETS):
        cumulative = table[[f"cumulative_gain_{model}" for model in MODELS[1:]]].copy()
        cumulative.columns = MODELS[1:]
        export_plot(target, cumulative)


if __name__ == "__main__":
    main()
