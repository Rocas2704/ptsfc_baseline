"""
Which weather models can be used as ensemble members?  ->  python research/check_ensemble_sources.py

For every candidate Open-Meteo model id it asks the Previous Runs API for a few days at Frankfurt
Airport (in 2024, 2025 and the last two weeks) and prints the share of hours that have a forecast
with lead day 2, 3 and 4. Use it to decide what goes into CFG["ens_models"]:
  - "rejected"           -> the id does not exist (typo / renamed): remove it
  - 0% in 2024 / 2025    -> archive starts later: the model only enters the ensemble once enough
                            training rows exist (ens_min_coverage), which is handled automatically
  - 0% at d3/d4          -> the model does not forecast that far (e.g. ICON-D2, AROME): remove it
"""
import sys as _sys, pathlib as _pl  # research/ scripts: make project root + research/ importable
_sys.path[:0] = [str(_pl.Path(__file__).resolve().parents[1]), str(_pl.Path(__file__).resolve().parent)]
import sys

import numpy as np
import pandas as pd
import requests

from config import CFG

EXTRA = ["icon_global", "icon_seamless", "gfs_seamless", "meteofrance_seamless", "ukmo_seamless",
         "gem_seamless", "jma_seamless", "knmi_seamless", "dmi_seamless", "ecmwf_aifs025",
         "cma_grapes_global", "bom_access_global", "gfs_graphcast025", "italia_meteo_arpae_icon_2i"]
VARS = ["temperature_2m", "wind_speed_10m"]
LEADS = [2, 3, 4]


def probe(model, start, end):
    cols = [f"{v}_previous_day{k}" for v in VARS for k in LEADS]
    p = dict(latitude=CFG["station_lat"], longitude=CFG["station_lon"], hourly=",".join(cols), models=model,
             wind_speed_unit="ms", timezone="GMT", start_date=f"{start:%Y-%m-%d}", end_date=f"{end:%Y-%m-%d}")
    r = requests.get(CFG["nwp_url"], params=p, timeout=60)
    if r.status_code != 200:
        return None, r.json().get("reason", r.text[:120]) if r.headers.get("content-type", "").startswith("application/json") else r.text[:120]
    h = r.json()["hourly"]
    return {c: np.mean([v is not None for v in h[c]]) for c in cols}, None


def main():
    today = pd.Timestamp.today().normalize()
    windows = {"2024-02": (pd.Timestamp("2024-02-01"), pd.Timestamp("2024-02-05")),
               "2025-06": (pd.Timestamp("2025-06-01"), pd.Timestamp("2025-06-05")),
               "recent": (today - pd.Timedelta(days=14), today - pd.Timedelta(days=1))}
    models = list(dict.fromkeys(CFG["ens_models"] + (EXTRA if "--all" in sys.argv else [])))
    rows = []
    for m in models:
        row = dict(model=m, in_config=m in CFG["ens_models"])
        for wn, (s, e) in windows.items():
            try:
                cov, err = probe(m, s, e)
            except Exception as ex:  # noqa: BLE001
                cov, err = None, str(ex)[:80]
            if cov is None:
                row[wn] = f"rejected: {err}"[:60]
                continue
            for k in LEADS:
                row[f"{wn} d{k}"] = round(min(cov[f"{v}_previous_day{k}"] for v in VARS), 2)
        rows.append(row)
        print(row, flush=True)
    out = pd.DataFrame(rows).set_index("model")
    pd.set_option("display.width", 200)
    print("\nShare of hours with a forecast (min over temperature and wind):\n")
    print(out.to_string())


if __name__ == "__main__":
    main()
