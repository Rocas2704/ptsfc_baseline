"""Invariants protecting forecast timing, calibration, matching and submission shape."""
import sys; from pathlib import Path as _P; sys.path[:0] = [str(_P(__file__).resolve().parents[2]), str(_P(__file__).resolve().parents[1])]
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from config import QCOLS
from diagnostics import prepare
from calibration import past_rows, calibrated_quantiles, empirical_nwp, emos_quantiles
from nwp import NWPClient, ForecastUnavailable
from run_improved import attach_times, bootstrap_gain, choose_models, valid_time
from run_pipeline import build_submission


class ImprovedTests(unittest.TestCase):
    def history(self, target='temperature'):
        n = 72
        m = np.linspace(2, 12, n)
        rows = pd.DataFrame(dict(origin=pd.Timestamp('2026-01-07') - pd.to_timedelta(np.arange(n) // 6 * 7, unit='D'),
                                 target=target, horizon=np.tile([36, 40, 44, 60, 64, 68], 12),
                                 obs=m + np.sin(np.arange(n)), nwp_mean=m, nwp_spread=np.full(n, .8)))
        rows = attach_times(rows)
        for col, shift in zip(QCOLS, [-3, -1, 0, 1, 3]):
            rows[col] = m + shift
        rows['model'] = 'baseline'
        return rows

    def test_known_outcomes_only(self):
        hist = self.history()
        cutoff = pd.Timestamp('2026-01-07', tz='UTC')
        usable = past_rows(hist, 'temperature', cutoff)
        self.assertTrue((usable.origin < cutoff.tz_localize(None)).all())
        self.assertTrue((usable.available_at <= cutoff).all())
        self.assertLess(len(usable), len(hist))

    def test_future_outcomes_cannot_change_calibration(self):
        hist = self.history()
        cutoff = pd.Timestamp('2026-01-07', tz='UTC')
        row = dict(target='temperature', **dict(zip(QCOLS, [0, 2, 4, 6, 8])))
        q1, _ = calibrated_quantiles(row, past_rows(hist, 'temperature', cutoff))
        hist.loc[hist.available_at > cutoff, ['obs'] + QCOLS] = 1e8
        q2, _ = calibrated_quantiles(row, past_rows(hist, 'temperature', cutoff))
        np.testing.assert_array_equal(q1, q2)

    def test_release_allowance_is_enforced(self):
        hist = self.history()
        hist['origin'] = pd.Timestamp('2025-12-24')
        hist['available_at'] = pd.Timestamp('2026-01-08', tz='UTC')
        self.assertTrue(past_rows(hist, 'temperature', pd.Timestamp('2026-01-07', tz='UTC')).empty)

    def test_low_sample_fallback(self):
        row = self.history().iloc[0].to_dict()
        q, fallback = calibrated_quantiles(row, self.history().iloc[:5])
        self.assertTrue(fallback)
        np.testing.assert_array_equal(q, [row[c] for c in QCOLS])
        self.assertIsNone(empirical_nwp(row, self.history().iloc[:5]))

    def test_wind_distribution_support(self):
        hist = self.history('wind')
        row = hist.iloc[0].to_dict()
        for dist in ['truncnorm', 'lognormal']:
            q = emos_quantiles(row, hist, dist)
            self.assertIsNotNone(q)
            self.assertTrue(np.isfinite(q).all())
            self.assertTrue((q >= 0).all())
            self.assertTrue((np.diff(q) >= 0).all())

    def test_empirical_nwp_bias_correction(self):
        hist = self.history()
        hist['obs'] = hist.nwp_mean + 2
        q = empirical_nwp(dict(target='temperature', nwp_mean=10), hist)
        np.testing.assert_allclose(q, np.full(5, 12))

    def test_energy_slot_handles_dst(self):
        # Local noon ending-hour stays local noon across the DST transition.
        summer = valid_time(dict(target='demand', horizon=36), pd.Timestamp('2026-07-01'))
        winter = valid_time(dict(target='demand', horizon=36), pd.Timestamp('2026-11-04'))
        self.assertEqual(summer.hour, 10)
        self.assertEqual(winter.hour, 11)
        weather = valid_time(dict(target='wind', horizon=36), pd.Timestamp('2026-11-04'))
        self.assertEqual(weather, pd.Timestamp('2026-11-06T12:00Z'))

    def test_diagnostics_reject_different_observations(self):
        first = self.history().iloc[:1]
        other = first.assign(model='other', obs=999)
        with self.assertRaisesRegex(ValueError, 'same realized'):
            prepare(pd.concat([first, other]))

    def test_diagnostics_reject_quantile_crossing(self):
        data = self.history().iloc[:1].copy()
        data['q0.025'] = 100
        with self.assertRaisesRegex(ValueError, 'Crossing'):
            prepare(data)

    def test_validation_winner_cannot_bypass_development(self):
        rows = []
        for split, gain in [('development', -1), ('validation', 80)]:
            rows.append(dict(target='temperature', model='candidate', split=split, n_weeks=30,
                             gain_percent=gain, gain_CI_low=-.1, cov95=.95, fallback_count=0))
        chosen, _ = choose_models(pd.DataFrame(rows))
        self.assertEqual(chosen['temperature'], 'baseline')

    def test_coverage_deterioration_blocks_adoption(self):
        rows = []
        for split, coverage in [('development', .96), ('validation', .87)]:
            rows.append(dict(target='res_demand', model='candidate', split=split, n_weeks=30,
                             gain_percent=10, gain_CI_low=.1, cov95=coverage,
                             baseline_cov95=.97, fallback_count=0))
        chosen, _ = choose_models(pd.DataFrame(rows))
        self.assertEqual(chosen['res_demand'], 'baseline')

    def test_negative_validation_interval_blocks_adoption(self):
        rows = []
        for split, lower in [('development', .1), ('validation', -.1)]:
            rows.append(dict(target='temperature', model='candidate', split=split, n_weeks=30,
                             gain_percent=10, gain_CI_low=lower, cov95=.96,
                             baseline_cov95=.95, fallback_count=0))
        chosen, _ = choose_models(pd.DataFrame(rows))
        self.assertEqual(chosen['temperature'], 'baseline')

    def test_informative_candidate_passes_both_gates(self):
        rows = [dict(target='temperature', model='candidate', split=split, n_weeks=30,
                     gain_percent=30, gain_CI_low=.1, cov95=.96, baseline_cov95=.95,
                     fallback_count=0) for split in ['development', 'validation']]
        chosen, _ = choose_models(pd.DataFrame(rows))
        self.assertEqual(chosen['temperature'], 'candidate')

    def test_correcting_overcoverage_is_allowed(self):
        rows = [dict(target='wind', model='candidate', split=split, n_weeks=30,
                     gain_percent=30, gain_CI_low=.1, cov95=.95, baseline_cov95=.99,
                     fallback_count=0) for split in ['development', 'validation']]
        chosen, _ = choose_models(pd.DataFrame(rows))
        self.assertEqual(chosen['wind'], 'candidate')

    def test_bootstrap_is_reproducible(self):
        gains = np.arange(52) / 100
        np.testing.assert_array_equal(bootstrap_gain(gains), bootstrap_gain(gains))

    def test_offline_missing_forecast_never_calls_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = NWPClient(tmp, offline=True)
            with self.assertRaises(ForecastUnavailable):
                client.fixed_run('2026-01-07')

    def test_submission_shape_and_order(self):
        rows = []
        for target in ['wind', 'temperature', 'res_demand', 'demand']:
            for horizon in [68, 64, 60, 44, 40, 36]:
                rows.append(dict(target=target, horizon=horizon, model='model', **dict(zip(QCOLS, range(5)))))
        sub = build_submission(pd.DataFrame(rows), pd.Timestamp('2026-11-11'))
        self.assertEqual(len(sub), 24)
        self.assertEqual(list(sub.columns), ['forecast_date', 'target', 'horizon'] + QCOLS)
        self.assertEqual(sub.target.iloc[0], 'demand')
        self.assertEqual(sub.horizon.iloc[0], '36 hour')


if __name__ == '__main__':
    unittest.main()
