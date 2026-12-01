"""
Figures for the PTSFC project report (reports/ptsfc_report/main.tex).

    python reports/ptsfc_report/build_figures.py --run runs/2026-12-02/<run folder with backtest.csv>

Inputs (all local, produced by the pipeline / experiment scripts):
    <run>/backtest.csv, <run>/coefficients_backtest.csv      full backtest (52 weeks, weather daily origins)
    runs/experiments/*/paired.csv, cases.csv, by_sector.csv   pre-registered experiments
    evaluation/scores_long.csv                                live scores of the submitted files
    data/*.pkl                                                download cache (data availability)
Output: reports/ptsfc_report/figures/*.pdf (vector, used by LaTeX) and *.png (preview).
"""
import sys as _sys, pathlib as _pl
ROOT = _pl.Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(ROOT)]

import argparse  # noqa: E402
import glob  # noqa: E402
import os  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import CFG, HORIZONS, QCOLS, QUANTILES  # noqa: E402

# ---- palette (reference categorical order, light mode; fixed per entity, never cycled) -------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, AXIS, REF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9a9a9a"
TCOL = {"demand": BLUE, "res_demand": ORANGE, "temperature": AQUA, "wind": VIOLET}
TLAB = {"demand": "Load", "res_demand": "Residual load", "temperature": "Temperature", "wind": "Wind speed"}
UNIT = {"demand": "GW", "res_demand": "GW", "temperature": "°C", "wind": "m/s"}
CENTRES = [("ecmwf_ifs025", "ECMWF IFS"), ("ecmwf_aifs025_single", "ECMWF AIFS"), ("icon_eu", "DWD ICON-EU"),
           ("gfs_global", "NOAA GFS"), ("meteofrance_arpege_europe", "Météo-France ARPEGE"),
           ("ukmo_global_deterministic_10km", "UK Met Office"), ("gem_global", "Canada GEM"), ("jma_gsm", "JMA GSM")]
CCOL = dict(zip([c for c, _ in CENTRES], [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 2, "figure.dpi": 110, "savefig.bbox": "tight", "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType instead of Type-3 fonts (crisp text in the PDF)
})
OUT = ROOT / "reports" / "ptsfc_report" / "figures"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print("  ", name)


def wtime(s):
    return pd.to_datetime(s.astype(str).str.replace(" UTC", "", regex=False).str[:16])


# =================================================================================== data =====
def fig_data_timeline():
    """Which source covers which period (first non-missing value in the cache)."""
    rows = []

    def first(path, col=None):
        d = pd.read_pickle(path)
        if "ts" in d.columns:
            v = d.dropna(subset=["value"]); return pd.to_datetime(v.ts.min(), unit="ms"), pd.to_datetime(v.ts.max(), unit="ms")
        if "time" in d.columns:
            v = d.dropna(subset=[col]); return v.time.min().tz_localize(None), v.time.max().tz_localize(None)
        c = [x for x in d.columns if x.endswith("previous_day2")] or list(d.columns)
        v = d[c[0]].dropna(); return v.index.min().tz_localize(None), v.index.max().tz_localize(None)

    D = ROOT / CFG["dir_data"]
    rows.append(("SMARD load (target)", *first(D / "smard_410_hour.pkl"), "Energy", BLUE))
    rows.append(("SMARD residual load (target)", *first(D / "smard_4359_hour.pkl"), "Energy", BLUE))
    rows.append(("DWD 1420 temperature (target)", *first(D / "dwd_01420_weather.pkl", "temperature"), "Station", AQUA))
    rows.append(("DWD 1420 wind (target)", *first(D / "dwd_01420_weather.pkl", "wind"), "Station", AQUA))
    rows.append(("ECMWF IFS, 15 points (energy regressors)",
                 *first(D / "nwp_ecmwf_ifs025_wind_bb_wind_speed_100m.pkl"), "NWP", ORANGE))
    for mid, lab in CENTRES:
        f = D / f"nwp_{mid}_station_wind_speed_10m.pkl"
        if f.exists():
            rows.append((f"{lab} at the station (EMOS member)", *first(f), "NWP", ORANGE))
    R = pd.DataFrame(rows, columns=["name", "start", "end", "group", "col"])
    lo = pd.Timestamp("2019-07-01")
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    for i, r in enumerate(R.itertuples()):
        s = max(r.start, lo)
        ax.barh(i, (r.end - s).days, left=s, height=0.55, color=r.col, edgecolor="white", linewidth=1)
        lab = f"from {r.start:%Y}" if r.start < lo else f"{r.start:%b %Y}"
        inside = (r.end - s).days > 200
        ax.text(s + pd.Timedelta(days=12) if inside else s - pd.Timedelta(days=12), i, lab, va="center",
                ha="left" if inside else "right", fontsize=7, color=("white" if r.col != ORANGE else INK) if inside else INK2)
    ax.set_yticks(range(len(R)), R.name)
    ax.invert_yaxis()
    ax.set_ylim(len(R) - 0.5, -1.0)
    ax.axvline(pd.Timestamp("2024-01-01"), color=INK2, ls="--", lw=1)
    ax.text(pd.Timestamp("2024-01-20"), -0.75, "Open-Meteo Previous-Runs archive starts", fontsize=7, color=INK2, va="bottom")
    ax.set_xlim(lo, pd.Timestamp("2027-01-31"))
    ax.grid(axis="y", visible=False)
    ax.set_title("Data sources and their history (local cache, 2026-12-01)")
    ax.text(0, -0.13, "DWD hourly record reaches back to 1967; the weather models use the last 10 years.",
            transform=ax.transAxes, fontsize=7, color=INK2)
    save(fig, "f01_data_timeline")


def fig_targets(ED, W):
    """The four targets: daily mean over the last two years, small multiples."""
    end = pd.Timestamp("2026-12-01")
    E = ED.E.set_index("time_utc")[["demand", "res_demand"]]
    E.index = E.index.tz_localize(None)
    Wn = W.copy(); Wn.index = Wn.index.tz_localize(None)
    S = {"demand": E.demand, "res_demand": E.res_demand, "temperature": Wn.temperature, "wind": Wn.wind}
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True)
    for ax, (t, s) in zip(axs.flat, S.items()):
        s = s[(s.index >= end - pd.Timedelta(days=730)) & (s.index < end)]
        d = s.resample("D").mean()
        ax.plot(d.index, d.values, color=TCOL[t], lw=0.9, alpha=0.45)
        ax.plot(d.index, d.rolling(28, center=True, min_periods=10).mean(), color=TCOL[t], lw=2)
        ax.set_title(f"{TLAB[t]} [{UNIT[t]}]")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    fig.suptitle("Targets: daily mean (thin) and 28-day mean (thick), last two years", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "f02_targets")


# ============================================================================= evaluation =====
def fig_pinball():
    u = np.linspace(-3, 3, 400)                     # u = y - q
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
    cols = [VIOLET, AQUA, BLUE, ORANGE, RED]
    for t, c in zip(QUANTILES, cols):
        L = np.where(u >= 0, 2 * t * u, 2 * (t - 1) * u)
        axs[0].plot(u, L, color=c, label=f"τ = {t}")
    axs[0].set_xlabel("y − q  (observation minus quantile forecast)")
    axs[0].set_ylabel("QS_τ")
    axs[0].set_title("Pinball loss per level (×2, course)")
    axs[0].legend(loc="upper center", ncol=2)
    # interval view: one predictive distribution, score of its quantiles as function of y
    from scipy.stats import norm
    y = np.linspace(-4, 4, 400)
    q = norm.ppf(QUANTILES)
    qs = np.mean([np.where(y >= qq, 2 * t * (y - qq), 2 * (1 - t) * (qq - y)) for qq, t in zip(q, QUANTILES)], axis=0)
    crps = y * (2 * norm.cdf(y) - 1) + 2 * norm.pdf(y) - 1 / np.sqrt(np.pi)   # = integral of QS_tau over tau
    axs[1].plot(y, qs, color=BLUE, label="mean QS, 5 levels (competition)")
    axs[1].plot(y, crps, color=INK2, ls="--", lw=1.5, label="CRPS = ∫ QS_τ dτ (all levels)")
    axs[1].axvspan(q[1], q[3], color=BLUE, alpha=0.10, lw=0)
    axs[1].axvspan(q[0], q[4], color=BLUE, alpha=0.05, lw=0)
    axs[1].set_xlabel("observation y  (forecast = N(0,1))")
    axs[1].set_title("Score of a whole forecast")
    axs[1].legend(loc="upper center")
    fig.tight_layout()
    save(fig, "f03_pinball")


def fig_live_skill():
    S = pd.read_csv(ROOT / "evaluation" / "scores_long.csv")
    S = S[S.obs.notna()]
    G = S.groupby(["forecast_date", "target"]).agg(qs=("qs", "mean"), ref=("qs_ref", "mean")).reset_index()
    G["skill"] = 1 - G.qs / G.ref
    G["forecast_date"] = pd.to_datetime(G.forecast_date)
    ver = {"2026-11-04": "v1 OLS lags", "2026-11-11": "v1/v2", "2026-11-18": "v2 ECMWF\nregressors",
           "2026-11-25": "v4 EMOS +\ncovariates"}
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for t in TCOL:
        g = G[G.target == t]
        ax.plot(g.forecast_date, g.skill, "-o", color=TCOL[t], ms=6, mec="white", mew=1.5, label=TLAB[t])
    ax.axhline(0, color=INK2, lw=1)
    ax.text(G.forecast_date.min(), 0.02, "reference (benchmark / climatology)", fontsize=7, color=INK2, va="bottom")
    for d, v in ver.items():
        ax.text(pd.Timestamp(d), 1.02, v, ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_ylim(-0.3, 1.15)
    ax.set_xticks(G.forecast_date.unique(), [f"{d:%d.%m.}" for d in G.forecast_date.unique()])
    ax.set_ylabel("skill = 1 − QS / QS_ref")
    ax.set_title("Live skill of the submitted files (out of sample)", pad=26)
    ax.legend(loc="lower right", ncol=4)
    save(fig, "f04_live_skill")


# ================================================================================ models =====
def fig_weights(K):
    K = K[(K.model == "model") & K.term.str.startswith("w_") & (K.horizon == 36)].copy()
    K["centre"] = K.term.str[2:].str.split("|").str[0]
    K["origin"] = pd.to_datetime(K.origin)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, var in zip(axs, ["temperature", "wind"]):
        P = K[K.target == var].groupby(["origin", "centre"]).beta.sum().unstack().fillna(0)
        P = P.rolling(7, min_periods=1).mean()
        order = [c for c, _ in CENTRES if c in P.columns]
        ax.stackplot(P.index, *[P[c] for c in order], colors=[CCOL[c] for c in order],
                     labels=[dict(CENTRES)[c] for c in order], edgecolor="white", linewidth=0.6)
        ax.set_ylim(0, 1)
        ax.set_title(f"{TLAB[var]}, Friday 12 UTC")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("EMOS weight (sum of both runs)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Learned weights of the weather centres, re-estimated at every origin (7-day mean)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "f05_ensemble_weights")


def fig_spread_skill(B):
    """Does the predicted uncertainty match the realised error? Bins of predicted interval width."""
    M = B[(B.model == "model") & B.obs.notna()].copy()
    M["width"] = M["q0.75"] - M["q0.25"]
    M["abserr"] = (M.obs - M["q0.5"]).abs()
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4))
    for ax, t in zip(axs, TCOL):
        g = M[M.target == t]
        nb = 6 if t in ("demand", "res_demand") else 10
        g = g.assign(bin=pd.qcut(g.width, nb, duplicates="drop"))
        A = g.groupby("bin", observed=True).agg(w=("width", "mean"), e=("abserr", "mean"), n=("obs", "size"))
        lim = max(A.w.max(), A.e.max()) * 1.1
        ax.plot([0, lim], [0, lim / 1.349 * 0.798], color=REF, lw=1, ls="--")   # normal: E|e| = 0.798 sd, IQR = 1.349 sd
        ax.plot(A.w, A.e, "-o", color=TCOL[t], ms=5, mec="white", mew=1.2)
        ax.set_title(TLAB[t], fontsize=9)
        ax.set_xlabel(f"predicted IQR [{UNIT[t]}]", fontsize=8)
        ax.set_xlim(0, lim); ax.set_ylim(0, A.e.max() * 1.15)
    axs[0].set_ylabel("mean |obs − median|", fontsize=8)
    fig.suptitle("Spread–skill: wider predicted intervals ↔ larger realised errors (dashed = ideal for a normal)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "f06_spread_skill")


# =========================================================================== calibration =====
def fig_pit(B):
    M = B[(B.model == "model") & B.obs.notna()]
    edges = [0] + QUANTILES + [1]
    nominal = np.diff(edges)
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=True)
    for ax, t in zip(axs, TCOL):
        g = M[M.target == t]
        Q = g[QCOLS].to_numpy(); y = g.obs.to_numpy()[:, None]
        k = (y > Q).sum(axis=1)                      # bin index 0..5
        share = np.bincount(k, minlength=6) / len(k)
        x = np.arange(6)
        ax.bar(x, share / nominal, color=TCOL[t], width=0.8, edgecolor="white")
        ax.axhline(1, color=INK, lw=1, ls="--")
        ax.set_xticks(x, ["<2.5", "–25", "–50", "–75", "–97.5", ">97.5"], fontsize=6.5, rotation=0)
        ax.set_title(TLAB[t], fontsize=9)
        ax.set_ylim(0, 2.2)
    axs[0].set_ylabel("observed / nominal share")
    fig.suptitle("Where the observations fall between our quantiles (1 = calibrated; edge bars > 1 = tails too narrow)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "f07_quantile_histogram")


def fig_coverage_month(B):
    M = B[(B.model == "model") & B.obs.notna()].copy()
    M["winter"] = wtime(M.target_time).dt.month.isin([11, 12, 1, 2])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    x = np.arange(len(TCOL))
    for ax, (col, nom) in zip(axs, [("in50", 0.5), ("in95", 0.95)]):
        for j, (w, c, lab) in enumerate([(False, REF, "March–October"), (True, BLUE, "November–February")]):
            v = [M[(M.target == t) & (M.winter == w)][col].mean() for t in TCOL]
            ax.bar(x + (j - 0.5) * 0.38, v, width=0.36, color=c, edgecolor="white", label=lab)
            for xi, vi in zip(x + (j - 0.5) * 0.38, v):
                ax.text(xi, vi + 0.01, f"{vi:.0%}", ha="center", fontsize=6.5, color=INK2)
        ax.axhline(nom, color=INK, lw=1, ls="--")
        ax.set_title(f"{int(nom * 100)} % central interval")
        ax.set_xticks(x, [TLAB[t] for t in TCOL], fontsize=7.5)
        ax.set_ylim((0.2, 0.65) if nom == 0.5 else (0.7, 1.0))
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("coverage in the backtest")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), fontsize=8)
    fig.suptitle("Coverage in winter vs. the rest of the year (backtest, 52 weeks; dashed = nominal)", x=0.01,
                 ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "f08_coverage_month")


def fig_sharp_calib(B):
    """Calibration vs sharpness for every model variant: the course trade-off in one picture."""
    D = B[B.obs.notna()].copy()
    D["w95"] = D["q0.975"] - D["q0.025"]
    A = D.groupby(["target", "model"]).agg(cov95=("in95", "mean"), w95=("w95", "mean"), qs=("qs", "mean")).reset_index()
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6))
    for ax, t in zip(axs, TCOL):
        g = A[A.target == t]
        for r in g.itertuples():
            sub = r.model == "model"
            ax.plot(r.w95, r.cov95, "o", ms=8 if sub else 6, color=TCOL[t] if sub else REF, mec="white", mew=1.2,
                    zorder=3 if sub else 2)
            if sub or r.model in ("benchmark", "climatology"):
                ax.annotate(r.model, (r.w95, r.cov95), xytext=(4, -3 if sub else 3), textcoords="offset points",
                            fontsize=6.5, color=INK if sub else INK2)
        ax.axhline(0.95, color=INK, lw=1, ls="--")
        ax.set_title(TLAB[t], fontsize=9)
        ax.set_xlabel(f"mean 95 % width [{UNIT[t]}]", fontsize=8)
        ax.set_ylim(0.6, 1.0)
        ax.set_xlim(0, g.w95.max() * 1.35)
    axs[0].set_ylabel("95 % coverage")
    fig.suptitle("Sharpness vs. calibration of all model variants (backtest; coloured = submitted model)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "f09_sharpness_calibration")


# =========================================================================== experiments =====
def fig_forest():
    E = ROOT / CFG["dir_output"] / "experiments"
    rows = []

    def add(label, path, target, status):
        if not path.exists():
            return
        P = pd.read_csv(path, index_col=[0, 1] if target else [0])
        r = P.loc[(target, "all")] if target else P.loc["all"]
        rows.append(dict(label=label, rel=-r.rel_gain * 100, lo=-r.ci_hi / r.QS_ref * 100, hi=-r.ci_lo / r.QS_ref * 100,
                         status=status))

    add("Wind: + wind direction (v5)", E / "wind_direction" / "paired.csv", None, "adopted")
    add("Residual load: quantile regression", E / "qr_res_demand" / "paired.csv", None, "rejected")
    add("Residual load: weather Δ vs. lag day", E / "energy_nwp_delta" / "paired.csv", "res_demand", "rejected")
    add("Load: weather Δ vs. lag day", E / "energy_nwp_delta" / "paired.csv", "demand", "rejected")
    add("Residual load: solar × trend (v6 cand.)", E / "energy_solar_trend" / "paired.csv", "res_demand", "proposed")
    add("Load: solar × trend", E / "energy_solar_trend" / "paired.csv", "demand", "rejected")
    R = pd.DataFrame(rows)
    col = {"adopted": GREEN, "proposed": BLUE, "rejected": REF}
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(R) + 1.0))
    for i, r in enumerate(R.itertuples()):
        ax.plot([r.lo, r.hi], [i, i], color=col[r.status], lw=2.5, solid_capstyle="round")
        ax.plot(r.rel, i, "o", color=col[r.status], ms=8, mec="white", mew=1.5)
        ax.text(max(r.hi, 0) + 1.0, i, f"{r.rel:+.1f} %  ({r.status})", va="center", fontsize=7.5, color=INK2)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(R)), R.label)
    ax.invert_yaxis()
    ax.set_xlabel("change of the mean quantile score vs. reference [%]   (< 0 = better)")
    ax.set_xlim(min(R.lo.min(), -20) - 2, max(R.hi.max(), 10) + 12)
    ax.grid(axis="y", visible=False)
    ax.set_title("Pre-registered experiments: paired backtest, 95 % block-bootstrap CI")
    save(fig, "f10_experiments")


def fig_wind_direction():
    p = ROOT / CFG["dir_output"] / "experiments" / "wind_direction" / "cases.csv"
    if not p.exists():
        return
    D = pd.read_csv(p)
    sec = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    D["sector"] = pd.cut((D.wdir_fc + 22.5) % 360, np.arange(0, 361, 45), labels=sec)
    A = D.groupby("sector", observed=True).agg(n=("obs", "size"),
                                               ref=("ref_q0.5", lambda x: (D.loc[x.index, "obs"] - x).mean()),
                                               cand=("cand_q0.5", lambda x: (D.loc[x.index, "obs"] - x).mean()))
    A = A.reindex(sec)
    ang = np.deg2rad(np.arange(0, 360, 45))
    fig = plt.figure(figsize=(7.2, 3.0))
    ax = fig.add_subplot(1, 2, 1)
    x = np.arange(len(sec))
    ax.bar(x - 0.2, A.ref, width=0.38, color=REF, label="EMOS without direction", edgecolor="white")
    ax.bar(x + 0.2, A.cand, width=0.38, color=VIOLET, label="+ direction (v5)", edgecolor="white")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(x, sec)
    ax.set_xlabel("ECMWF forecast wind direction (from)")
    ax.set_ylabel("mean obs − median [m/s]")
    ax.set_title("Wind bias by direction")
    ax.legend(loc="lower left", fontsize=7)
    axp = fig.add_subplot(1, 2, 2, projection="polar")
    axp.set_theta_zero_location("N"); axp.set_theta_direction(-1)
    axp.bar(ang, A.n / A.n.sum(), width=np.deg2rad(40), color=VIOLET, alpha=0.75, edgecolor="white")
    axp.set_xticks(ang, sec); axp.set_yticklabels([])
    axp.set_title("Frequency of directions\n(backtest cases)", fontsize=9, loc="center")
    fig.tight_layout()
    save(fig, "f11_wind_direction")


def fig_res_bias():
    p = ROOT / CFG["dir_output"] / "experiments" / "energy_solar_trend" / "cases.csv"
    if not p.exists():
        return
    D = pd.read_csv(p)
    D = D[D.target == "res_demand"]
    D["month"] = pd.to_datetime(D.target_time.str[:10]).dt.month
    D["hour"] = D.target_time.str[11:13].astype(int)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for v, c, lab in [("ref", REF, "v5 (constant solar effect)"), ("cand", ORANGE, "+ solar × trend (v6 candidate)")]:
        g = (D.obs - D[f"{v}_q0.5"]).groupby(D.month).mean()
        axs[0].plot(g.index, g.values, "-o", color=c, ms=4.5, mec="white", mew=1, label=lab)
        g = (D.obs - D[f"{v}_q0.5"]).groupby(D.hour).mean()
        axs[1].plot(g.index, g.values, "-o", color=c, ms=6, mec="white", mew=1, label=lab)
    for ax in axs:
        ax.axhline(0, color=INK, lw=1)
    axs[0].set_xticks(range(1, 13), list("JFMAMJJASOND")); axs[0].set_title("by month")
    axs[1].set_xticks([12, 16, 20], ["12 h", "16 h", "20 h"]); axs[1].set_title("by hour (Fri + Sat)")
    axs[0].set_ylabel("mean obs − median [GW]")
    axs[1].legend(loc="lower right", fontsize=7)
    fig.suptitle("Residual-load bias in the backtest: too high at midday in summer (PV build-out)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    save(fig, "f12_res_demand_bias")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run folder with backtest.csv and coefficients_backtest.csv")
    args = p.parse_args()
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    from ptsfc.data_energy import load_energy_data
    from ptsfc.data_weather import load_weather_data
    cfg = dict(CFG, offline=True)
    ED, W = load_energy_data(cfg), load_weather_data(cfg)
    B = pd.read_csv(os.path.join(args.run, "backtest.csv"))
    K = pd.read_csv(os.path.join(args.run, "coefficients_backtest.csv"))
    print("Figures:")
    fig_data_timeline(); fig_targets(ED, W); fig_pinball(); fig_live_skill()
    fig_weights(K); fig_spread_skill(B); fig_pit(B); fig_coverage_month(B); fig_sharp_calib(B)
    fig_forest(); fig_wind_direction(); fig_res_bias()
    fan = sorted(glob.glob(str(ROOT / "output" / "fan_plots" / "fan_2026-11-25.png")))
    if fan:
        import shutil
        shutil.copy(fan[0], OUT / "f13_fan_2026-11-25.png")
        print("   f13_fan_2026-11-25 (copied from output/fan_plots)")


if __name__ == "__main__":
    main()
