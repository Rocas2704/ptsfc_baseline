"""Backtest approximation of the course benchmark (ECMWF-ENS mean + spread) and Open-Meteo 429 handling."""
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from config import CFG, HORIZONS
from ptsfc import data_nwp, ecmwf_ens
from ptsfc.models import lead_day


class FakeResp:
    def __init__(self, status, js=None, headers=None):
        self.status_code, self._js, self.headers, self.text = status, js or {}, headers or {}, ""

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def previous_runs_response(params):
    """Fake Previous Runs API answer: every requested column, hourly, constant values."""
    t = pd.date_range(params["start_date"], pd.Timestamp(params["end_date"]) + pd.Timedelta(hours=23), freq="h")
    h = {"time": t.strftime("%Y-%m-%dT%H:%M").tolist()}
    for c in params["hourly"].split(","):
        h[c] = [2.0 if "spread" in c else 10.0] * len(t)
    return {"hourly": h}


class TestRateLimit(unittest.TestCase):
    def test_429_is_retried_with_retry_after(self):
        seq = [FakeResp(429, headers={"Retry-After": "7"}), FakeResp(429), FakeResp(200, {"hourly": {"time": []}})]
        with mock.patch.object(data_nwp.requests, "get", side_effect=seq) as g, \
                mock.patch.object(data_nwp.time, "sleep") as sl:
            js = data_nwp._get("u", {}, tries=1)
        self.assertEqual(js, {"hourly": {"time": []}})
        self.assertEqual(g.call_count, 3)
        self.assertEqual([c.args[0] for c in sl.call_args_list], [7.0, 20.0])   # header, then backoff 10*2^1

    def test_429_gives_up_eventually(self):
        with mock.patch.object(data_nwp.requests, "get", return_value=FakeResp(429)), \
                mock.patch.object(data_nwp.time, "sleep"):
            with self.assertRaises(RuntimeError):
                data_nwp._get("u", {}, tries=1, tries_429=2)

    def test_400_not_retried(self):
        with mock.patch.object(data_nwp.requests, "get", return_value=FakeResp(400, {"reason": "bad model"})) as g:
            with self.assertRaises(ValueError):
                data_nwp._get("u", {})
        self.assertEqual(g.call_count, 1)


class TestEnsMeanSpread(unittest.TestCase):
    def test_model_start_and_lead_columns(self):
        calls = []

        def fake_get(url, params, tries=3):
            calls.append(params)
            return previous_runs_response(params)

        with tempfile.TemporaryDirectory() as d:
            cfg = dict(CFG, dir_data=d, offline=False, nwp_pause_s=0)
            with mock.patch.object(data_nwp, "_get", side_effect=fake_get):
                A = ecmwf_ens.load_ens_mean_spread(cfg, pd.Timestamp("2026-04-10"))
        self.assertTrue(all(p["models"] == "ecmwf_ifs025_ensemble_mean" for p in calls))
        self.assertEqual(min(p["start_date"] for p in calls), "2026-03-01")   # not nwp_start_date (2024)
        hourly = {c for p in calls for c in p["hourly"].split(",")}
        self.assertIn("temperature_2m_spread_previous_day3", hourly)
        self.assertIn("wind_speed_10m_previous_day2", hourly)
        self.assertNotIn("temperature_2m_previous_day4", hourly)               # not verified, not needed
        for var in ("temperature", "wind"):
            for k in range(4):
                self.assertIn(f"{var}_mean_d{k}", A)
                self.assertIn(f"{var}_sd_d{k}", A)
        T = pd.Timestamp("2026-04-03 12:00", tz="UTC")
        q = ecmwf_ens.approx_forecast(A, "temperature", 2, T)
        self.assertAlmostEqual(q[2], 10.0)
        self.assertAlmostEqual(q[4] - q[2], 2.0 * 1.959964, places=4)

    def test_horizons_use_previous_day2_and_3(self):
        fd = pd.Timestamp("2026-12-02")
        T = ecmwf_ens.target_times(fd)
        leads = {h: lead_day(fd, T[h].tz_localize(None), CFG) for h in HORIZONS}
        self.assertEqual(leads, {36: 2, 40: 2, 44: 2, 60: 3, 64: 3, 68: 3})


if __name__ == "__main__":
    unittest.main()
