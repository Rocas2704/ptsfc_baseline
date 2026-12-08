"""Capacity-weighted wind proxy: weights, missing points and the switch (no network, no cache)."""
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from config import CFG
from ptsfc import data_nwp as dn

IDX = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")


def frame(*v):
    return pd.DataFrame({"x_d2": v}, index=IDX, dtype=float)


class TestWindRegions(unittest.TestCase):
    def test_weights_and_missing_values(self):
        nan = np.nan
        m = dn.weighted_mean([frame(1, 1, nan), frame(0, nan, 0)], [9, 1], min_share=0.8)["x_d2"]
        self.assertAlmostEqual(m.iloc[0], 0.9)      # plain weighted mean
        self.assertAlmostEqual(m.iloc[1], 1.0)      # 10 % of the weight missing: renormalised
        self.assertTrue(np.isnan(m.iloc[2]))        # 90 % of the weight missing: NaN

    def test_config_capacity_and_unique_points(self):
        R = CFG["energy_wind_regions"]
        self.assertAlmostEqual(sum(gw for gw, _ in R.values()), 69.952 + 8.987 + 1.831, delta=0.02)
        pts = [p for _, ps in R.values() for p in ps]
        self.assertEqual(len({p[0] for p in pts}), len(pts))
        old = {p[0]: p for p in CFG["energy_nwp_points"]["wind"]}
        for p in pts:                               # same cache file name -> same coordinates
            if p[0] in old:
                self.assertEqual(p, old[p[0]])

    def test_power_curve_per_point_and_failed_point(self):
        cfg = dict(CFG, energy_wind_regions=dict(a=(9.0, [("p", 0, 0)]), b=(1.0, [("q", 0, 0)])))
        cols = [f"x_d{k}" for k in range(cfg["nwp_max_lead_day"] + 1)]

        def fake(cfg, name, *a, **k):
            if name == "q":
                raise RuntimeError("down")
            return pd.DataFrame(12.0, index=IDX, columns=cols)
        with mock.patch.object(dn, "fetch_point", fake), mock.patch.object(dn, "msg"):
            self.assertTrue((dn.regional_wind_power(cfg, None) == 1.0).all().all())
            cfg["energy_wind_regions"] = dict(a=(5.0, [("p", 0, 0)]), b=(5.0, [("q", 0, 0)]))
            self.assertTrue(dn.regional_wind_power(cfg, None).isna().all().all())   # half the capacity missing


if __name__ == "__main__":
    unittest.main()
