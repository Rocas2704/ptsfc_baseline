"""
Score every submission in submissions/<date>/ against the realised observations.

    python evaluate_submissions.py              update the data cache, then score
    python evaluate_submissions.py --offline    score with the cached data only

Writes (tracked in git, so the whole team sees the same record):
    evaluation/scores_long.csv     one row per submitted target x horizon (obs, QS, reference QS, coverage)
    evaluation/summary.md          per week x target and overall: QS, skill vs. reference, coverage

skill = 1 - QS / QS_reference (> 0: better than the COURSE benchmark): energy = last 20 same-slot values,
weather = raw ECMWF-ENS (51 members) archived on the Wednesday in benchmarks/ecmwf_ens/ (archive_ecmwf_ens.py).
Weeks without that archive get no weather skill; skill_clim (vs. seasonal climatology) is shown as well.
This is the honest out-of-sample record; the backtest is not (models were selected on it).
Observations can still be revised by SMARD/DWD for a few days; re-run after a week to be safe.
"""
import argparse
import os

import pandas as pd

from config import CFG
from ptsfc.data_energy import load_energy_data
from ptsfc.data_weather import load_weather_data
from ptsfc.evaluation import read_submissions, score_submissions, summarise_scores
from ptsfc.manifest import ROOT
from ptsfc.utils import msg


def to_markdown(T):
    cols = list(T.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in T.itertuples(index=False)]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--offline", action="store_true", help="use only the cached data in data/")
    p.add_argument("--out", default="evaluation", help="output folder (default: evaluation/)")
    args = p.parse_args(argv)
    os.chdir(ROOT)
    cfg = dict(CFG, offline=args.offline or CFG["offline"])

    S = read_submissions(cfg["dir_archive"])
    if S.empty:
        raise SystemExit(f"No submissions found in {cfg['dir_archive']}/<date>/.")
    msg("%d submission files, forecast dates %s", S.file.nunique(), ", ".join(sorted(S.forecast_date.dt.strftime("%Y-%m-%d").unique())))
    D = score_submissions(S, load_energy_data(cfg), load_weather_data(cfg), cfg)

    os.makedirs(args.out, exist_ok=True)
    D.assign(forecast_date=D.forecast_date.dt.strftime("%Y-%m-%d")).round(4).to_csv(
        os.path.join(args.out, "scores_long.csv"), index=False)
    by_week = summarise_scores(D, ("file", "target"))
    # QS has different units per target, so the per-file figure is the MEAN SKILL over the targets
    by_file = (by_week.groupby("file", sort=False)
               .agg(targets_scored=("skill", "count"), mean_skill=("skill", "mean"),
                    mean_skill_clim_weather=("skill_clim", "mean"), cov50=("cov50", "mean"),
                    cov95=("cov95", "mean"), pending=("pending", "sum")).round(3).reset_index())
    # mean skill only when all four targets have the course reference (else it silently becomes "energy only")
    by_file.loc[by_file.targets_scored < len(by_week.target.unique()), "mean_skill"] = float("nan")
    overall = summarise_scores(D.assign(all="all files"), ("all", "target"))
    print("\n==== Per submission and target ====\n" + by_week.to_string(index=False))
    print("\n==== Per submission (all targets) ====\n" + by_file.to_string(index=False))
    md = ["# Out-of-sample scores of our submissions", "",
          f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python evaluate_submissions.py`. "
          "QS = mean quantile score over the 5 quantiles (course definition, factor 2). "
          "skill = 1 - QS/QS_ref against the **course benchmark** (energy: last 20 same-slot values; weather: raw "
          "ECMWF-ENS, 51 members, archived on the Wednesday in `benchmarks/ecmwf_ens/`), paired rows only. "
          "`n_ref` = rows with that reference: weeks before the archive existed have no weather skill. "
          "`skill_clim` = weather skill against the seasonal climatology (our old, much weaker reference). "
          "`pending` = rows without an observation yet.", "",
          "Several files for the same date mean the uploaded version is not documented; see that folder's README.", "",
          "## Per submission and target", "", to_markdown(by_week), "",
          "## Per submission (mean skill over targets; QS units differ per target)", "",
          "`mean_skill` is empty unless every target has the course reference (weather: ECMWF-ENS archive).", "",
          to_markdown(by_file), "",
          "## All submissions pooled, per target", "", to_markdown(overall), ""]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    msg("Written: %s/scores_long.csv and %s/summary.md", args.out, args.out)


if __name__ == "__main__":
    main()
