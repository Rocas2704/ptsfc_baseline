"""
energy_nwp_delta: regressors x(target) - x(lag day, lead 0).
If the lag-day values are a constant, the delta only shifts the regressors, which the OLS intercept
absorbs: the quantiles must equal the level model exactly. Uses the local data cache; skipped without it.
"""
import os
import unittest

import numpy as np
import pandas as pd

from config import CFG, HORIZONS, QCOLS
from ptsfc.manifest import ROOT


def _have_cache():
    d = os.path.join(ROOT, CFG["dir_data"])
    return os.path.isdir(d) and any(n.startswith("smard_") for n in os.listdir(d))


@unittest.skipUnless(_have_cache(), "no local data cache in data/")
class TestEnergyNwpDelta(unittest.TestCase):
    def test_constant_lag_day_weather_is_absorbed_by_intercept(self):
        from ptsfc.data_energy import load_energy_data
        from ptsfc.models import forecast_energy
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            cfg = dict(CFG, offline=True, energy_solar_trend=False)   # trend x constant = extra regressor
            ED = load_energy_data(cfg)
        finally:
            os.chdir(cwd)
        idx = pd.date_range("2024-01-01", "2027-01-01", freq="h", tz="UTC")
        rng = np.random.default_rng(0)
        feats = sorted({f for fs in cfg["energy_nwp_features"].values() for f in fs})
        Ne = pd.DataFrame({f"{f}_d{k}": rng.normal(size=len(idx)) for f in feats for k in (1, 2, 3)}, index=idx)
        for i, f in enumerate(feats):
            Ne[f"{f}_d0"] = 3.0 + i                                   # constant lag-day weather
        fd = pd.Timestamp("2026-11-04")
        for col in ("demand", "res_demand"):
            for h in HORIZONS:
                q = {}
                for delta in (False, True):
                    rows = forecast_energy(ED, col, fd, h, dict(cfg, energy_nwp_delta=delta), Ne)
                    q[delta] = np.array([next(r for r in rows if r["model"] == "model")[c] for c in QCOLS])
                np.testing.assert_allclose(q[True], q[False], atol=1e-8)

    def test_solar_trend_only_for_listed_targets(self):
        from ptsfc.data_energy import load_energy_data
        from ptsfc.models import forecast_energy
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            cfg = dict(CFG, offline=True, energy_nwp_delta=False)
            ED = load_energy_data(cfg)
        finally:
            os.chdir(cwd)
        idx = pd.date_range("2024-01-01", "2027-01-01", freq="h", tz="UTC")
        rng = np.random.default_rng(1)
        feats = sorted({f for fs in cfg["energy_nwp_features"].values() for f in fs})
        Ne = pd.DataFrame({f"{f}_d{k}": rng.normal(size=len(idx)) for f in feats for k in (0, 1, 2, 3)}, index=idx)
        fd = pd.Timestamp("2026-11-04")
        for col, expected in (("res_demand", True), ("demand", False)):
            c = []
            forecast_energy(ED, col, fd, 36, dict(cfg, energy_solar_trend=["res_demand"]), Ne, coefs=c)
            terms = {r["term"] for r in c if r["model"] == "model"}
            self.assertEqual("nwp_solar_x_trend" in terms, expected, col)


if __name__ == "__main__":
    unittest.main()
