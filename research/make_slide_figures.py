"""
Slides weeks 2 + 3: figures + numbers for week2_energy.tex and week3.tex, from ONE pipeline run,
so that every number in the story (week 1 -> week 2 -> week 3) comes from the same backtest cases.

Run AFTER `python run_pipeline.py` (with run_backtest=True, weather_method="ensemble" and
weather_enhanced_variant set to the variant we submitted in week 2, e.g. "fourier"):

    python research/make_slide_figures.py --run runs/2026-12-02/<time>_<user>    # new pipeline (since 2026-12-01)
    python make_slide_figures.py                      # newest backtest in output/ (old layout)
    python make_slide_figures.py --date 20261118      # a specific run
    python make_slide_figures.py --output output --plots ../slides/plots --tex ../slides/slide_numbers.tex

Reads   output/backtest_<date>.csv, output/comparisons_<date>.csv, output/coefficients_backtest_<date>.csv
Writes  plots/week{1,2,3}_qs_horizon.png, plots/week{1,2,3}_eval.png  (same two figures for every week),
        plots/week3_weights.png, plots/week3_energy_impact.png, slide_numbers.tex
        (the slides show a red "??" for every number that is missing).

Model names in the backtest -> week of the story:
    energy : benchmark (course), lagonly = week 1 (lags only), model = weeks 2 and 3 (lags + weather forecasts)
    weather: climatology, lagreg = week 1, enhanced = week 2 (lags + sin/cos), mos = ECMWF test, model = week 3
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.lines  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TARGETS = ("temperature", "wind")
ETARGETS = ("demand", "res_demand")
TLAB = {"temperature": "Temperatur (2 m)", "wind": "Windgeschwindigkeit (10 m)",
        "demand": "Last", "res_demand": "Residuallast"}
TKEY = {"temperature": "temp", "wind": "wind", "demand": "dem", "res_demand": "res"}
# backtest model name -> key used in the .tex files
MODELS = {"climatology": "clim", "lagreg": "wone", "enhanced": "wtwo", "mos": "mos", "ens_eq": "enseq", "model": "ens"}
EMODELS = {"benchmark": "bench", "lagonly": "wone", "model": "wtwo"}
ETERMS = {"y_last_day": ("lastday", "Gleiche Stunde, letzter bekannter Tag"), "y_week_before": ("weekbefore", "Gleicher Slot, Vorwoche"),
          "nwp_temp": ("temp", "Temperatur (Städte)"), "nwp_hdd": ("hdd", "Heizgradzahl"),
          "nwp_solar": ("solar", "Globalstrahlung (Süden)"), "nwp_wind_power": ("windpower", "Windleistung (Norden)")}
# Colours: reference = light grey, previous week = grey, ECMWF-only test = blue, new week = KIT green
REF, OLD, TEST, NEW = "#BDBDBD", "#737373", "#4664AA", "#009682"
# Per week: which targets changed, which models to compare (backtest name, label, colour); the last = new model
WEEKS = {
    1: {"demand": [("benchmark", "Kurs-Benchmark", REF), ("lagonly", "Woche 1: Lags", NEW)],
        "res_demand": [("benchmark", "Kurs-Benchmark", REF), ("lagonly", "Woche 1: Lags", NEW)],
        "temperature": [("climatology", "Klimatologie", REF), ("lagreg", "Woche 1: Lag-Regression", NEW)],
        "wind": [("climatology", "Klimatologie", REF), ("lagreg", "Woche 1: Lag-Regression", NEW)]},
    2: {"demand": [("benchmark", "Kurs-Benchmark", REF), ("lagonly", "Woche 1: Lags", OLD),
                   ("model", "Woche 2: Lags + Wetter", NEW)],
        "res_demand": [("benchmark", "Kurs-Benchmark", REF), ("lagonly", "Woche 1: Lags", OLD),
                       ("model", "Woche 2: Lags + Wetter", NEW)],
        "temperature": [("climatology", "Klimatologie", REF), ("lagreg", "Woche 1: Lag-Regression", OLD),
                        ("enhanced", "Woche 2: Lags + sin/cos", NEW)],
        "wind": [("climatology", "Klimatologie", REF), ("lagreg", "Woche 1: Lag-Regression", OLD),
                 ("enhanced", "Woche 2: Lags + sin/cos", NEW)]},
    3: {"temperature": [("climatology", "Klimatologie", REF), ("enhanced", "Woche 2: Lags + sin/cos", OLD),
                        ("mos", "Test: nur ECMWF (MOS)", TEST), ("model", "Woche 3: Multi-Modell-EMOS", NEW)],
        "wind": [("climatology", "Klimatologie", REF), ("enhanced", "Woche 2: Lags + sin/cos", OLD),
                 ("mos", "Test: nur ECMWF (MOS)", TEST), ("model", "Woche 3: Multi-Modell-EMOS", NEW)]},
}
SOURCES = {"ecmwf_ifs025": "ECMWF IFS", "ecmwf_aifs025_single": "ECMWF AIFS", "icon_eu": "DWD ICON-EU",
           "gfs_global": "NOAA GFS", "meteofrance_arpege_europe": "M\\'et\\'eo-France ARPEGE",
           "ukmo_global_deterministic_10km": "UK Met Office", "gem_global": "Canada GEM", "jma_gsm": "JMA GSM"}
INK, MUTED, GRID = "#1a1a1a", "#666666", "#e3e3e3"

plt.rcParams.update({"font.size": 10, "axes.formatter.use_locale": False, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "savefig.dpi": 200})


def comma(axis):
    """Decimal comma on a numeric axis (German slides)."""
    from matplotlib.ticker import FuncFormatter
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "\u2212")))


def plain(name):
    """Source name for matplotlib (LaTeX accents -> real characters)."""
    return SOURCES.get(name, name).replace("M\\'et\\'eo", "Météo")


def latest_date(out):
    files = sorted(glob.glob(os.path.join(out, "backtest_[0-9]*.csv")))
    if not files:
        raise SystemExit(f"No backtest_<date>.csv in {out}/ - run run_pipeline.py with run_backtest=True first.")
    return re.search(r"backtest_(\d{8})\.csv", files[-1]).group(1)


def fmt(x, nd=3):
    """German number format: decimal comma ({,} keeps the spacing right inside math mode)."""
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace(".", "{,}")


def pct(x, nd=1):
    return "--" if x is None or not np.isfinite(x) else fmt(100 * x, nd) + "\\,\\%"


def dstr(t):
    return f"{t:%d.%m.%Y}"


# ------------------------------------------------------------------ numbers --
def numbers(B, C, K, date):
    V = {}
    W = B[B.target.isin(TARGETS)]
    origins = pd.to_datetime(W.origin)
    V["bt-from"], V["bt-to"] = dstr(origins.min()), dstr(origins.max())
    V["bt-origins"] = str(origins.nunique())
    V["run-date"] = dstr(pd.Timestamp(date))

    E = B[B.target.isin(ETARGETS)]
    if not E.empty:
        eo = pd.to_datetime(E.origin)
        V["ebt-from"], V["ebt-to"], V["ebt-origins"] = dstr(eo.min()), dstr(eo.max()), str(eo.nunique())

    raw = {}
    for group, models in ((TARGETS, MODELS), (ETARGETS, EMODELS)):
        for tg in group:
            t = TKEY[tg]
            for m, key in models.items():
                g = B[(B.target == tg) & (B.model == m)]
                if g.empty:
                    continue
                raw[f"{t}-{key}"] = g.qs.mean()
                V[f"qs-{t}-{key}"] = fmt(g.qs.mean())
                V[f"cov50-{t}-{key}"] = pct(g.in50.mean())
                V[f"cov95-{t}-{key}"] = pct(g.in95.mean())
                V[f"bias-{t}-{key}"] = fmt((g.obs - g["q0.5"]).mean(), 2)
            # relative QS change between consecutive weeks of the story (same cases)
            for a, b in (("wone", "wtwo"), ("wtwo", "ens"), ("bench", "wtwo"), ("bench", "wone"), ("clim", "wone")):
                qa, qb = raw.get(f"{t}-{a}"), raw.get(f"{t}-{b}")
                if qa is not None and qb is not None:
                    V[f"chg-{t}-{a}-{b}"] = pct((qa - qb) / qa)
    for tg in TARGETS:
        # share of cases where the ensemble could be fitted (rest = fallback)
        g = W[(W.target == tg) & (W.model == "model")]
        if "method" in g and g.method.notna().any():
            V[f"share-{TKEY[tg]}-ens"] = pct((g.method == "ensemble").mean(), 0)

    if C is not None:
        for _, r in C[C.target.isin(TARGETS + ETARGETS)].iterrows():
            ref = (MODELS if r.target in TARGETS else EMODELS).get(r.reference)
            if r.candidate != "model" or ref is None:
                continue
            k = f"{TKEY[r.target]}-{ref}"
            V[f"gain-{k}"] = pct(r.rel_gain)
            V[f"ci-{k}"] = f"[{fmt(r.ci_lo)};\\ {fmt(r.ci_hi)}]"
            V[f"win-{k}"] = pct(r.win_share, 0)
            new = "Woche 3" if r.target in TARGETS else "Woche 2"
            V[f"verdict-{k}"] = {"candidate better": f"{new} besser", "reference better": "Referenz besser",
                                 "no clear difference": "kein klarer Unterschied"}.get(r.verdict, r.verdict)

    if K is not None:
        wt = weights(K)
        for tg in TARGETS:
            if wt is None or tg not in wt:
                continue
            s = wt[tg].sort_values(ascending=False)
            V[f"top-{TKEY[tg]}"] = f"{SOURCES.get(s.index[0], s.index[0])} ({fmt(s.iloc[0], 2)})"
            V[f"ncentres-{TKEY[tg]}"] = str(int((s > 0.005).sum()))
            k = K[(K.model == "model") & (K.target == tg)]
            for term, key in (("sigma_const", "sigc"), ("sigma_per_spread", "sigd"), ("ens_sd_today", "sd")):
                v = k.loc[k.term == term, "beta"]
                if len(v):
                    V[f"{key}-{TKEY[tg]}"] = fmt(v.mean(), 2)
        imp = energy_impacts(K)
        if imp is not None:
            for (tg, term), r in imp.iterrows():
                key = f"{TKEY[tg]}-{ETERMS[term][0]}"
                V[f"imp-{key}"] = fmt(r.impact, 2)
                V[f"sig-{key}"] = pct(r.significant, 0)
    return V


def energy_impacts(K):
    """Mean impact (beta x sd of the regressor, target units) and share of fits with |t| > 2, energy model."""
    e = K[(K.model == "model") & K.target.isin(ETARGETS) & K.term.isin(list(ETERMS))]
    if e.empty or "impact" not in e:
        return None
    e = e.assign(significant=(e["t"].abs() > 2) if "t" in e else np.nan)
    return e.groupby(["target", "term"])[["impact", "significant"]].mean()


def weights(K):
    """Mean weight per weather centre (lead days summed; 0 where a centre was not used in a fit)."""
    w = K[(K.model == "model") & K.term.astype(str).str.startswith("w_")]
    if w.empty:
        return None
    w = w.assign(source=w.term.str[2:].str.split("|").str[0])
    fit = w.groupby(["target", "origin", "horizon", "source"]).beta.sum().unstack("source", fill_value=0.0)
    return fit.groupby("target").mean().T            # rows = source, columns = target


def write_tex(V, path):
    lines = ["% generated by make_week3_figures.py - do not edit by hand"]
    lines += [f"\\expandafter\\def\\csname sl@{k}\\endcsname{{{v}}}" for k, v in sorted(V.items())]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ figures --
def fig_weights(K, path):
    wt = weights(K) if K is not None else None
    if wt is None:
        print("No ensemble weights found - skipping", path)
        return
    order = wt.mean(axis=1).sort_values().index           # same order in both panels
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, tg in zip(axs, TARGETS):
        if tg not in wt:
            ax.set_visible(False)
            continue
        v = wt[tg].reindex(order).fillna(0)
        ax.barh([plain(s) for s in order], v, height=0.55, color="#009682")
        for y, x in enumerate(v):
            ax.text(x + 0.01, y, f"{x:.2f}".replace(".", ","), va="center", fontsize=9, color=INK)
        ax.set_xlim(0, max(0.05, wt.max().max()) * 1.25)
        comma(ax.xaxis)
        ax.set_title(TLAB[tg], fontsize=11, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axs[0].set_xlabel("mittleres Gewicht $w_m$ (Summe = 1)")
    axs[1].set_xlabel("mittleres Gewicht $w_m$ (Summe = 1)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _legend_groups(fig, axs_by_target, week, loc_y):
    """One legend per target group (energy / weather), stacked and centred under the figure."""
    groups = [g for g in ([t for t in WEEKS[week] if t in ETARGETS], [t for t in WEEKS[week] if t in TARGETS]) if g]
    for k, g in enumerate(groups):
        h, l = axs_by_target[g[0]].get_legend_handles_labels()
        title = ("Energie:" if g[0] in ETARGETS else "Wetter:") if len(groups) > 1 else None
        if title:                                          # group name as first, invisible legend entry
            h = [matplotlib.lines.Line2D([], [], lw=0)] + h
            l = [title] + l
        fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=9,
                   bbox_to_anchor=(0.5, loc_y + 0.035 * (len(groups) - 1 - k)), handletextpad=0.4, columnspacing=1.4)


def fig_qs_horizon(B, week, path):
    """Mean QS by horizon for the targets that changed in `week`; one line per compared model."""
    tg_list = list(WEEKS[week])
    ncol = 2
    nrow = int(np.ceil(len(tg_list) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(10, 3.3 * nrow + 0.6), squeeze=False)
    by = {}
    for ax, tg in zip(axs.flat, tg_list):
        d = B[B.target == tg]
        hz = sorted(d.horizon.unique())
        for m, lab, col in WEEKS[week][tg]:
            qs = d[d.model == m].groupby("horizon").qs.mean().reindex(hz)
            if qs.isna().all():
                continue
            ax.plot(range(len(hz)), qs.values, color=col, lw=2.2 if col == NEW else 1.8, marker="o", ms=5,
                    mec="white", mew=1.5, label=lab, solid_capstyle="round", zorder=3 if col == NEW else 2)
        ax.set_xticks(range(len(hz)), [f"{h} h" for h in hz])
        ax.set_ylim(bottom=0)
        comma(ax.yaxis)
        ax.set_title(TLAB[tg], fontsize=11, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
        by[tg] = ax
    for ax in axs.flat[len(tg_list):]:
        ax.set_visible(False)
    for r in range(nrow):
        axs[r, 0].set_ylabel("mittlerer QS")
    _legend_groups(fig, by, week, 0.0)
    fig.tight_layout(rect=(0, 0.07 if nrow == 1 else 0.08, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_energy_impact(K, path):
    imp = energy_impacts(K) if K is not None else None
    if imp is None:
        print("No energy coefficients found - skipping", path)
        return
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    lim = imp.impact.abs().max() * 1.35
    for ax, tg in zip(axs, ETARGETS):
        if tg not in imp.index.get_level_values(0):
            ax.set_visible(False)
            continue
        d = imp.loc[tg].reindex([t for t in ETERMS if t in imp.loc[tg].index])[::-1]
        y = np.arange(len(d))
        # grey = lags (week 1), green = weather-forecast regressors (added in week 2)
        ax.barh(y, d.impact, height=0.55, color=["#737373" if t.startswith("y_") else "#009682" for t in d.index])
        for yi, v in zip(y, d.impact):
            lab = f"{v:+.2f}".replace(".", ",").replace("-", "\u2212")
            if v < 0 and abs(v) > 0.5 * lim:                  # long negative bar: label inside, white
                ax.text(v + 0.03 * lim, yi, lab, va="center", ha="left", fontsize=9, color="white")
            else:
                ax.text(v + (0.03 if v >= 0 else -0.03) * lim, yi, lab, va="center",
                        ha="left" if v >= 0 else "right", fontsize=9, color=INK)
        ax.set_yticks(y, [ETERMS[t][1] for t in d.index])
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlim(-lim, lim)
        comma(ax.xaxis)
        ax.set_title(TLAB[tg], fontsize=11, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Einfluss = $\\beta \\times$ Std.-abw. des Regressors (GWh)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_eval(B, week, path, days=90, horizon=36):
    """Top: intervals of the NEW model vs. observations (visual check).
    Bottom: reliability of the 5 quantiles for all compared models (calibration)."""
    QC = ["q0.025", "q0.25", "q0.5", "q0.75", "q0.975"]
    taus = [0.025, 0.25, 0.5, 0.75, 0.975]
    tg_list = list(WEEKS[week])
    n = len(tg_list)
    if n <= 2:   # fan charts on top, reliability below
        fig, axs = plt.subplots(2, n, figsize=(6 * n, 5.4), gridspec_kw=dict(height_ratios=[1.1, 1]), squeeze=False)
        slots = [(axs[0, j], axs[1, j]) for j in range(n)]
    else:        # one row per pair of targets: [fan, reliability, fan, reliability]
        nrow = int(np.ceil(n / 2))
        fig, axs = plt.subplots(nrow, 4, figsize=(15, 3.3 * nrow + 0.8), squeeze=False,
                                gridspec_kw=dict(width_ratios=[2.3, 1, 2.3, 1]))
        slots = [(axs[k // 2, 2 * (k % 2)], axs[k // 2, 2 * (k % 2) + 1]) for k in range(n)]
    by = {}
    for j, tg in enumerate(tg_list):
        new_m, new_lab, _ = WEEKS[week][tg][-1]
        energy = tg in ETARGETS
        # --- visual check: energy = all Wednesday origins (Friday 12 h); weather = last `days` daily origins
        ax = slots[j][0]
        d = B[(B.target == tg) & (B.model == new_m) & (B.horizon == horizon)].copy()
        if not d.empty:
            o = pd.to_datetime(d.origin)
            o = o.dt.tz_localize(None) if o.dt.tz is not None else o
            d["T"] = o.dt.normalize() + pd.Timedelta(days=1) + pd.to_timedelta(d.horizon, unit="h")
            d = d.sort_values("T")
            if not energy:
                d = d[d["T"] >= d["T"].max() - pd.Timedelta(days=days)]
            ax.fill_between(d["T"], d["q0.025"], d["q0.975"], color=NEW, alpha=0.18, lw=0, label="95-%-Intervall")
            ax.fill_between(d["T"], d["q0.25"], d["q0.75"], color=NEW, alpha=0.45, lw=0, label="50-%-Intervall")
            out = (d.obs < d["q0.025"]) | (d.obs > d["q0.975"])
            ax.scatter(d["T"][~out], d.obs[~out], s=8, color=INK, zorder=3, label="Beobachtung")
            ax.scatter(d["T"][out], d.obs[out], s=10, color="#C8102E", zorder=3, label="außerhalb 95 %")
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%y" if energy else "%d.%m."))
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            comma(ax.yaxis)
        when = "Fr 12 Uhr, 52 Wochen" if energy else f"{horizon} h, letzte {days} Tage"
        ax.set_title(f"{TLAB[tg]} ({when})", fontsize=10, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
        # --- calibration
        ax = slots[j][1]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
        for m, lab, col in WEEKS[week][tg]:
            g = B[(B.target == tg) & (B.model == m)]
            if g.empty:
                continue
            ax.plot(taus, [np.mean(g.obs <= g[c]) for c in QC], color=col, lw=2.2 if col == NEW else 1.8,
                    marker="o", ms=5, mec="white", mew=1.2, label=lab, zorder=3 if col == NEW else 2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks(taus, ["0,025", "0,25", "0,5", "0,75", "0,975"] if n <= 2 else ["", "0,25", "0,5", "0,75", ""], fontsize=8)
        comma(ax.yaxis)
        ax.set_xlabel("Quantilsniveau $\\tau$")
        ax.set_title("Reliability: Anteil $\\leq q_\\tau$", fontsize=10, color=INK, loc="left")
        by[tg] = ax
    h0, l0 = slots[0][0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    _legend_groups(fig, by, week, 0.0)
    fig.tight_layout(rect=(0, 0.06 if n <= 2 else 0.1, 1, 0.95))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="output", help="pipeline output folder")
    ap.add_argument("--date", default=None, help="YYYYMMDD of the run (default: newest)")
    ap.add_argument("--run", default=None, help="run folder of the new pipeline: runs/<date>/<time>_<user>/ "
                                               "(files backtest.csv, comparisons.csv, coefficients_backtest.csv)")
    ap.add_argument("--plots", default="reports/slides/plots", help="folder for the PNGs (the slides use plots/)")
    ap.add_argument("--tex", default="reports/slides/slide_numbers.tex", help="numbers file read by week2_energy.tex and week3.tex")
    a = ap.parse_args()

    date = a.date or (os.path.basename(os.path.normpath(os.path.dirname(os.path.normpath(a.run)))).replace("-", "")
                      if a.run else latest_date(a.output))

    def rd(name):
        p = os.path.join(a.run, f"{name}.csv") if a.run else os.path.join(a.output, f"{name}_{date}.csv")
        return pd.read_csv(p) if os.path.exists(p) else None

    B, C, K = rd("backtest"), rd("comparisons"), rd("coefficients_backtest")
    if B is None:
        raise SystemExit(f"backtest not found ({a.run or a.output}, {date})")
    if "enhanced" not in set(B.model):
        print("WARNING: no 'enhanced' rows -> the week-2 column stays empty "
              "(set weather_method='ensemble' and weather_enhanced_variant to the submitted week-2 variant).")

    os.makedirs(a.plots, exist_ok=True)
    fig_weights(K, os.path.join(a.plots, "week3_weights.png"))
    fig_energy_impact(K, os.path.join(a.plots, "week3_energy_impact.png"))
    for week in WEEKS:                                   # same two figures for every week
        fig_qs_horizon(B, week, os.path.join(a.plots, f"week{week}_qs_horizon.png"))
        fig_eval(B, week, os.path.join(a.plots, f"week{week}_eval.png"))
    V = numbers(B, C, K, date)
    write_tex(V, a.tex)
    print(f"Run {date}: wrote {len(V)} numbers to {a.tex} and the figures to {a.plots}/")
    for k in ("qs-dem-wone", "qs-dem-wtwo", "qs-res-wone", "qs-res-wtwo", "qs-temp-wone", "qs-temp-wtwo",
              "qs-temp-ens", "qs-wind-wtwo", "qs-wind-ens", "gain-dem-wone", "gain-temp-wtwo"):
        print(f"  {k:16s} {V.get(k, 'MISSING')}")


if __name__ == "__main__":
    main()