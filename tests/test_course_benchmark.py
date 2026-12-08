"""Course weather benchmark (raw ECMWF-ENS): quantile rule, parsing, target times, archive, evaluation."""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from config import CFG, QCOLS
from ptsfc import ecmwf_ens
from ptsfc.ensemble import ens_log_sd
from ptsfc.evaluation import summarise_scores


def fake_response(start="2026-12-03T00:00", hours=96, n=50, seed=0, extra=True):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=hours, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    h = {"time": t}
    for var, base in (("temperature_2m", 5.0), ("wind_speed_10m", 3.0)):
        h[var] = list(base + rng.normal(size=hours))
        for m in range(1, n + 1):
            h[f"{var}_member{m:02d}"] = list(base + rng.normal(size=hours))
        if extra:
            h[f"{var}_spread"] = [1.0] * hours          # must NOT be read as a member
    h["wind_speed_10m_member07"][3] = None                # missing value -> NaN
    return {"hourly": h}


class TestCourseBenchmark(unittest.TestCase):
    def test_quantile_rule_is_r_type7(self):
        # R: quantile(0:50, c(.025,.25,.5,.75,.975)) = 1.25 12.5 25 37.5 48.75
        np.testing.assert_allclose(ecmwf_ens.course_quantiles(np.arange(51)), [1.25, 12.5, 25, 37.5, 48.75])
        self.assertTrue(np.isnan(ecmwf_ens.course_quantiles([np.nan, np.nan])).all())

    def test_target_times_utc(self):
        # course report 2026-12-02: 36 h = Fri 04 Dec 12:00 UTC ... 68 h = Sat 05 Dec 20:00 UTC
        T = ecmwf_ens.target_times(pd.Timestamp("2026-12-02"))
        self.assertEqual(T[36], pd.Timestamp("2026-12-04 12:00", tz="UTC"))
        self.assertEqual(T[44], pd.Timestamp("2026-12-04 20:00", tz="UTC"))
        self.assertEqual(T[60], pd.Timestamp("2026-12-05 12:00", tz="UTC"))
        self.assertEqual(T[68], pd.Timestamp("2026-12-05 20:00", tz="UTC"))

    def test_parse_members(self):
        js = fake_response()
        M = ecmwf_ens.parse_members(js, "temperature_2m")
        self.assertEqual(M.shape[1], 51)                   # control + 50 members, no spread column
        self.assertEqual(list(M.columns[:2]), ["m00", "m01"])
        self.assertEqual(str(M.index.tz), "UTC")
        W = ecmwf_ens.parse_members(js, "wind_speed_10m")
        self.assertTrue(np.isnan(W["m07"].iloc[3]))
        # model-suffixed names (several models in one request)
        js2 = {"hourly": {"time": ["2026-12-03T00:00"], "temperature_2m_ecmwf_ifs025_ensemble": [1.0],
                          "temperature_2m_member01_ecmwf_ifs025_ensemble": [2.0]}}
        self.assertEqual(list(ecmwf_ens.parse_members(js2, "temperature_2m").columns), ["m00", "m01"])

    def test_archive_roundtrip_and_guards(self):
        js = fake_response()
        M = {name: ecmwf_ens.parse_members(js, var) for name, var in ecmwf_ens.VARS}
        with tempfile.TemporaryDirectory() as d:
            cfg = dict(CFG, dir_ens_bench=d)
            fd = pd.Timestamp("2026-12-02")
            with mock.patch.object(ecmwf_ens, "fetch_members", return_value=(M, {})):
                path = ecmwf_ens.archive_members(cfg, fd)
            self.assertTrue(os.path.exists(path) and os.path.exists(path.replace(".csv", ".json")))
            A = ecmwf_ens.load_archive(cfg, fd)
            self.assertEqual(len(A), 12)                    # 2 variables x 6 horizons
            r = A[(A.target == "temperature") & (A.horizon == 36)].iloc[0]
            x = M["temperature"].loc[pd.Timestamp("2026-12-04 12:00", tz="UTC")].to_numpy()
            np.testing.assert_allclose(r[QCOLS].to_numpy(float), np.round(ecmwf_ens.course_quantiles(x), 3), atol=1e-3)
            self.assertEqual(r.n_members, 51)
            # an existing archive is never replaced silently (a later download = a later run)
            with mock.patch.object(ecmwf_ens, "fetch_members", side_effect=AssertionError("must not download")):
                self.assertEqual(ecmwf_ens.archive_members(cfg, fd), path)

    def test_no_archive_before_the_06utc_run(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = dict(CFG, dir_ens_bench=d, ens_bench_earliest_utc=12)
            now = pd.Timestamp("2026-12-09 08:30", tz="UTC")
            with mock.patch.object(ecmwf_ens.pd.Timestamp, "now", return_value=now), \
                    mock.patch.object(ecmwf_ens, "fetch_members", side_effect=AssertionError("too early")):
                self.assertIsNone(ecmwf_ens.archive_members(cfg, pd.Timestamp("2026-12-09")))

    def test_failed_download_does_not_raise(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = dict(CFG, dir_ens_bench=d)
            with mock.patch.object(ecmwf_ens, "fetch_members", side_effect=RuntimeError("proxy")):
                self.assertIsNone(ecmwf_ens.archive_members(cfg, pd.Timestamp("2026-12-02"), early_ok=True))

    def test_approx_quantiles(self):
        q = ecmwf_ens.approx_quantiles(10.0, 2.0, "temperature")
        np.testing.assert_allclose(q[2], 10.0)
        np.testing.assert_allclose(q[4] - q[2], 1.959964 * 2, atol=1e-5)
        self.assertGreaterEqual(ecmwf_ens.approx_quantiles(0.5, 2.0, "wind").min(), 0.0)
        T = pd.Timestamp("2026-12-04 12:00", tz="UTC")
        A = pd.DataFrame({"wind_mean_d2": [3.0], "wind_sd_d2": [1.0]}, index=[T])
        self.assertIsNone(ecmwf_ens.approx_forecast(A, "wind", 3, T))          # no lead-3 column
        self.assertAlmostEqual(ecmwf_ens.approx_forecast(A, "wind", 2, T)[2], 3.0)

    def test_ens_log_sd(self):
        T = pd.DatetimeIndex([pd.Timestamp("2026-12-04 12:00", tz="UTC")])
        A = pd.DataFrame({"wind_mean_d2": [4.0], "wind_sd_d2": [1.0],
                          "temperature_mean_d2": [5.0], "temperature_sd_d2": [2.0]}, index=T)
        cfg = dict(CFG, wind_sqrt=True)
        np.testing.assert_allclose(ens_log_sd(A, "temperature", 2, T, cfg), np.log(2.0))
        np.testing.assert_allclose(ens_log_sd(A, "wind", 2, T, cfg), np.log(1.0 / (2 * 2.0)))   # sd / (2 sqrt(4))
        self.assertTrue(np.isnan(ens_log_sd(None, "wind", 2, T, cfg)).all())


class TestEvaluationReference(unittest.TestCase):
    def test_paired_skill_ignores_weeks_without_reference(self):
        D = pd.DataFrame(dict(file=["a"] * 4, target=["temperature"] * 4, obs=[1.0] * 4,
                              qs=[1.0, 1.0, 9.0, 9.0], qs_ref=[2.0, 2.0, np.nan, np.nan],
                              qs_clim=[4.0, 4.0, 4.0, 4.0], in50=[1.0] * 4, in95=[1.0] * 4))
        T = summarise_scores(D).iloc[0]
        self.assertAlmostEqual(T.skill, 0.5)                # only the 2 rows with a course reference
        self.assertEqual(T.n_ref, 2)
        self.assertAlmostEqual(T.skill_clim, 1 - 5.0 / 4.0)
        E = summarise_scores(D.assign(qs_ref=np.nan)).iloc[0]
        self.assertTrue(np.isnan(E.skill))


if __name__ == "__main__":
    unittest.main()
