"""
Which ECMWF-ENS data can Open-Meteo give us for the BACKTEST of the course weather benchmark?

    python research/check_ens_mean_archive.py
    python research/check_ens_mean_archive.py --start 2026-03-01 --models ecmwf_ifs025_ensemble_mean ecmwf_ifs025

Background (Open-Meteo docs, checked 2026-12-08):
  * individual ensemble members are kept only for the most recent runs (~3 days) -> the exact benchmark
    (quantiles of 51 members) can only be archived going forward (archive_ecmwf_ens.py);
  * ensemble MEAN and SPREAD ("<var>_spread") are kept longer (most models since ~March 2026);
  * the exact model id of the ECMWF IFS 0.25 ensemble mean and whether the Previous Runs API serves
    lead-day columns (<var>_previous_dayN) for it are NOT documented.

Result 2026-12-08 (now in config.py / ptsfc/ecmwf_ens.py): Previous Runs API + ecmwf_ifs025_ensemble_mean
serves mean and spread with _previous_day1..3 from 2026-03-01 (spread lead days from ~2026-03-21);
ecmwf_ifs025_ensemble has 0 % there, ecmwf_ifs_ensemble_mean is invalid, the Ensemble API only goes
~3 months back. 429 responses are retried by _get() with a longer wait; --pause spaces the probes.

This script tries every (endpoint, model id) combination and reports, per variable and lead day, the
share of hours with data and the first date. Put the working combination into config.py
(ens_bench_mean_model, ens_bench_mean_url) - the lead-day columns are needed: past_days on the Ensemble
API returns short-lead values, which would make the benchmark look far too good in the backtest.
It also prints the member column names of one live Ensemble API call (to confirm parse_members()).
"""
import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CFG                          # noqa: E402
from ptsfc.data_nwp import _get, _to_frame      # noqa: E402
from ptsfc.ecmwf_ens import VARS, parse_members  # noqa: E402

ENDPOINTS = {
    "previous_runs": "https://previous-runs-api.open-meteo.com/v1/forecast",
    "ensemble": "https://ensemble-api.open-meteo.com/v1/ensemble",
}
MODELS = ["ecmwf_ifs025_ensemble_mean", "ecmwf_ifs025_ensemble", "ecmwf_ifs025", "ecmwf_ifs_ensemble_mean"]


def probe(url, model, var, start, end, leads=3):
    cols = [var, f"{var}_spread"] + [f"{v}_previous_day{k}" for v in (var, f"{var}_spread") for k in range(1, leads + 1)]
    p = dict(latitude=f"{CFG['station_lat']:.4f}", longitude=f"{CFG['station_lon']:.4f}", hourly=",".join(cols),
             models=model, wind_speed_unit="ms", timezone="GMT", start_date=start, end_date=end)
    try:
        D = _to_frame(_get(url, p, tries=1))
    except Exception as e:  # noqa: BLE001
        return f"rejected: {str(e)[:120]}"
    rows = []
    for c in D.columns:
        v = D[c]
        rows.append(f"{c}: {v.notna().mean():.0%} (first {v.first_valid_index()})")
    return "\n      ".join(rows) if rows else "no columns"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2026-03-01")
    p.add_argument("--end", default=f"{pd.Timestamp.today() - pd.Timedelta(days=1):%Y-%m-%d}")
    p.add_argument("--models", nargs="*", default=MODELS)
    p.add_argument("--pause", type=float, default=3.0, help="seconds between requests (rate limit)")
    a = p.parse_args()

    for ep, url in ENDPOINTS.items():
        for m in a.models:
            for _, var in VARS:
                print(f"[{ep}] {m} {var}\n      {probe(url, m, var, a.start, a.end)}")
                time.sleep(a.pause)   # Open-Meteo rate limit: many requests in a row -> 429

    print("\nLive Ensemble API call (member column names):")
    try:
        js = _get(ENDPOINTS["ensemble"], dict(latitude=f"{CFG['station_lat']:.4f}", longitude=f"{CFG['station_lon']:.4f}",
                                              hourly="temperature_2m", models=CFG["ens_bench_model"], forecast_days=4,
                                              wind_speed_unit="ms", timezone="GMT"), tries=1)
        keys = [k for k in js["hourly"] if k != "time"]
        print(f"  {len(keys)} columns: {keys[:3]} ... {keys[-2:]}")
        print(f"  parse_members -> {parse_members(js, 'temperature_2m').shape[1]} members")
    except Exception as e:  # noqa: BLE001
        print(f"  failed: {e}")


if __name__ == "__main__":
    main()
