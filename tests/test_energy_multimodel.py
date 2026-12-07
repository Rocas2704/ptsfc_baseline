"""energy_nwp_models: equal-weight mean over models; None keeps the single-model behaviour."""
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from config import CFG
from ptsfc import data_nwp

IDX = pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC")
LEVEL = {"m_a": 1.0, "m_b": 3.0}


def fake_fetch(cfg, name, lat, lon, var, end, model=None, max_lead=None):
    v = LEVEL[model or "m_a"]
    if model == "m_b" and name.endswith("1"):         # model b misses the first point entirely
        raise RuntimeError("no data")
    return pd.DataFrame({f"x_d{k}": np.full(len(IDX), v) for k in range(4)}, index=IDX)


class TestMultiModel(unittest.TestCase):
    def setUp(self):
        pts = [("p1", 0, 0), ("p2", 0, 0)]
        self.cfg = dict(CFG, nwp_model="m_a", energy_nwp_points=dict(wind=pts, solar=pts, load=pts),
                        wind_power_curve=dict(cut_in=0.0, rated=100.0, cut_out=200.0))

    def test_single_model_unchanged(self):
        with mock.patch.object(data_nwp, "fetch_point", fake_fetch):
            E = data_nwp.load_energy_nwp(dict(self.cfg, energy_nwp_models=None), IDX[-1])
        self.assertTrue(np.allclose(E["solar_d2"], 1.0))

    def test_equal_weight_mean_over_models(self):
        with mock.patch.object(data_nwp, "fetch_point", fake_fetch):
            E = data_nwp.load_energy_nwp(dict(self.cfg, energy_nwp_models=["m_a", "m_b"]), IDX[-1])
        # point mean per model first (b has only p2 -> 3.0), then mean over models -> (1 + 3) / 2
        self.assertTrue(np.allclose(E["solar_d2"], 2.0))
        self.assertTrue(np.allclose(E["temp_d3"], 2.0))


if __name__ == "__main__":
    unittest.main()
