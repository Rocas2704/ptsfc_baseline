"""
Archive the course weather benchmark (raw ECMWF IFS 0.25 ensemble, 51 members) for one Wednesday.

    python archive_ecmwf_ens.py                  today (must be the Wednesday, in the afternoon)
    python archive_ecmwf_ens.py --date 2026-12-09
    python archive_ecmwf_ens.py --force          replace an existing archive (later run!)

Writes benchmarks/ecmwf_ens/<date>.csv (+ .json) - commit it together with the week's submission.
`run_pipeline.py --final` does the same automatically; this script is for when the final run happens
before the 06 UTC run is out, or for a re-try.

Why on Wednesday: the Open-Meteo Ensemble API always serves the LATEST run and keeps the members only
for ~3 days, so the run the course uses (Wednesday afternoon, usually 06 UTC) cannot be fetched later.
The course downloads on Wednesday afternoon: archive at a similar time (after ~14:00 German time).
"""
import argparse
import os

import pandas as pd

from config import CFG
from ptsfc.ecmwf_ens import archive_members, load_archive
from ptsfc.manifest import ROOT
from ptsfc.utils import msg, wday_u


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", help="forecast Wednesday (default: today)")
    p.add_argument("--force", action="store_true", help="replace an existing archive")
    p.add_argument("--early", action="store_true", help="archive even before 12 UTC (earlier run than the course's)")
    args = p.parse_args(argv)
    os.chdir(ROOT)
    fd = pd.Timestamp(args.date or pd.Timestamp.today()).normalize()
    if wday_u(fd) != 3:
        raise SystemExit(f"{fd.date()} is not a Wednesday.")
    path = archive_members(CFG, fd, force=args.force, early_ok=args.early)
    if path is None:
        raise SystemExit("Not archived - see the message above.")
    A = load_archive(CFG, fd)
    print(A[["target", "horizon", "target_time", "n_members", "ens_mean", "ens_sd",
             "q0.025", "q0.25", "q0.5", "q0.75", "q0.975"]].round(2).to_string(index=False))
    msg("Commit %s (and the .json next to it).", path)


if __name__ == "__main__":
    main()
