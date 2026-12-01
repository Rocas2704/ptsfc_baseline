"""
Fan plots of our submissions for a plausibility check.

    python plot_submissions.py                 all submissions/<date>/ + the latest preview run in runs/
    python plot_submissions.py --offline       cached data only (no download)

Per forecast date one figure (4 targets): continuous observed history since the previous submission
(grey area), the forecast as discrete fans at the six target times (Fri/Sat 12, 16, 20 h; 50 % and
95 % intervals, median), and the realised observations afterwards (black) as far as they exist.
Energy is plotted in local time (hour ending, as in the submission), weather in UTC.
Output: output/fan_plots/fan_<date>.png and output/fan_plots/fan_all.pdf
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from config import CFG, TARGETS
from ptsfc.data_energy import load_energy_data
from ptsfc.data_weather import load_weather_data
from ptsfc.evaluation import read_submissions, references
from ptsfc.manifest import ROOT

UNITS = {"demand": "GW", "res_demand": "GW", "temperature": "°C", "wind": "m/s"}
TITLES = {"demand": "Demand (local time)", "res_demand": "Residual demand (local time)",
          "temperature": "Temperature Frankfurt (UTC)", "wind": "Wind Frankfurt (UTC)"}
FAN = "#4C9BE8"


def latest_preview(fd, base="runs"):
    """Most recent run CSV for a forecast date that has no final submission yet."""
    files = sorted(glob.glob(os.path.join(base, f"{fd:%Y-%m-%d}", "*", f"{fd:%Y%m%d}_*.csv")))
    if not files:
        return None
    S = pd.read_csv(files[-1])
    S["forecast_date"] = pd.to_datetime(S["forecast_date"])
    S["horizon"] = S["horizon"].astype(str).str.replace(" hour", "", regex=False).astype(int)
    return S.assign(file=os.path.relpath(files[-1]))


def history(ED, W):
    """Observed hourly series per target: energy local naive (date + hour_end), weather UTC naive."""
    E = ED.E.copy()
    t = E["date"] + pd.to_timedelta(E["hour_end"], unit="h")
    H = {c: pd.Series(E[c].to_numpy(), index=t).dropna() for c in ("demand", "res_demand")}
    Wn = W.copy()
    Wn.index = Wn.index.tz_convert("UTC").tz_localize(None)
    H.update({c: Wn[c].dropna() for c in ("temperature", "wind")})
    return H


def plot_target(ax, target, F, h, fd):
    F = F.sort_values("target_time")
    t0 = fd - pd.Timedelta(days=7)          # previous submission
    t1 = F["target_time"].max() + pd.Timedelta(hours=6)
    s = h[(h.index >= t0) & (h.index <= t1)]

    ax.axvspan(t0, fd, color="0.92", zorder=0)
    ax.axvline(fd, color="0.4", ls="--", lw=1)
    ax.plot(s.index, s.values, color="0.15", lw=1.1, label="observed")

    for _, day in F.groupby(F["target_time"].dt.date):   # Friday and Saturday fans separately
        x = day["target_time"]
        ax.fill_between(x, day["q0.025"], day["q0.975"], color=FAN, alpha=0.22, lw=0)
        ax.fill_between(x, day["q0.25"], day["q0.75"], color=FAN, alpha=0.45, lw=0)
        ax.plot(x, day["q0.5"], color=FAN, lw=1.2)
    x = F["target_time"]
    ax.vlines(x, F["q0.025"], F["q0.975"], color=FAN, lw=1)
    ax.vlines(x, F["q0.25"], F["q0.75"], color=FAN, lw=3.5)
    ax.plot(x, F["q0.5"], "o", ms=5, mfc="white", mec=FAN, mew=1.5, label="median", zorder=4)

    obs = F.dropna(subset=["obs"])
    if len(obs):
        inside = (obs.obs >= obs["q0.025"]) & (obs.obs <= obs["q0.975"])
        ax.plot(obs.target_time[inside], obs.obs[inside], "o", color="0.1", ms=4.5, zorder=5, label="obs at target")
        ax.plot(obs.target_time[~inside], obs.obs[~inside], "X", color="#D62728", ms=8, zorder=6,
                label="obs outside 95 %")

    ax.set_title(TITLES[target], fontsize=10, loc="left")
    ax.set_ylabel(UNITS[target])
    ax.set_xlim(t0, t1)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%d.%m"))
    ax.grid(alpha=0.3, lw=0.5)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--offline", action="store_true", help="use only the cached data in data/")
    p.add_argument("--out", default=os.path.join("output", "fan_plots"))
    args = p.parse_args(argv)
    os.chdir(ROOT)
    cfg = dict(CFG, offline=args.offline or CFG["offline"])

    ED, W = load_energy_data(cfg), load_weather_data(cfg)
    H = history(ED, W)

    S = read_submissions(cfg["dir_archive"])
    subs = {fd: g for fd, g in S.groupby("forecast_date")}
    nxt = (max(subs) if subs else pd.Timestamp.today().normalize()) + pd.Timedelta(days=7)
    P = latest_preview(nxt)
    if P is not None:
        subs[nxt] = P

    os.makedirs(args.out, exist_ok=True)
    with PdfPages(os.path.join(args.out, "fan_all.pdf")) as pdf:
        for fd in sorted(subs, reverse=True):
            g = subs[fd]
            R = references(ED, W, cfg, fd)
            F = g.merge(R[["target", "horizon", "target_time", "obs"]], on=["target", "horizon"], how="left")
            F["target_time"] = pd.to_datetime(F["target_time"].str.replace(" UTC", "", regex=False))

            fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), constrained_layout=True)
            for ax, tg in zip(axes.flat, TARGETS):
                plot_target(ax, tg, F[F.target == tg], H[tg], fd)
            kind = "PREVIEW (not submitted)" if fd == nxt and P is not None else "submitted"
            fig.suptitle(f"Forecasts issued {fd:%a %d.%m.%Y}  ·  {kind}  ·  {g.file.iloc[0]}", fontsize=11)
            handles, labels = [], []
            for ax in axes.flat:
                for hd, lb in zip(*ax.get_legend_handles_labels()):
                    if lb not in labels:
                        handles.append(hd)
                        labels.append(lb)
            fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False,
                       bbox_to_anchor=(0.5, -0.04))
            fig.savefig(os.path.join(args.out, f"fan_{fd:%Y-%m-%d}.png"), dpi=130, bbox_inches="tight")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            print(f"{fd:%Y-%m-%d}: {g.file.iloc[0]}")
    print(f"Written to {args.out}/")


if __name__ == "__main__":
    main()
