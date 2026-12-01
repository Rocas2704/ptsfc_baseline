"""
No look-ahead: a forecast for a past Wednesday must be identical whether the data after the
information cutoff exist or not. This is what makes the backtest a fair imitation of real time.
Uses the local data cache (data/); skipped if it is not there. NWP models are not covered (their
archive has no publication timestamps), only the observation-based models and the references.
"""
import os
import unittest

import numpy as np
import pandas as pd

from config import CFG, QCOLS
from ptsfc.manifest import ROOT


def _have_cache():
    d = os.path.join(ROOT, CFG["dir_data"])
    return os.path.isdir(d) and any(n.startswith("smard_") for n in os.listdir(d)) and \
        any(n.startswith("dwd_") and n.endswith("_weather.pkl") for n in os.listdir(d))


@unittest.skipUnless(_have_cache(), "no local data cache in data/")
class TestNoLookahead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ptsfc.data_energy import EnergyData, load_energy_data
        from ptsfc.data_weather import load_weather_data
        cwd = os.getcwd()
        os.chdir(ROOT)
        try:
            cls.cfg = dict(CFG, offline=True)
            cls.ED, cls.W = load_energy_data(cls.cfg), load_weather_data(cls.cfg)
        finally:
            os.chdir(cwd)
        cls.EnergyData = EnergyData

    def check(self, fd):
        from ptsfc.models import forecast_all
        cutoff = fd.tz_localize("Europe/Berlin").tz_convert("UTC")       # Wednesday 00:00 local time
        E = self.ED.E[self.ED.E.time_utc < cutoff]
        W = self.W.copy()
        W.loc[W.index >= cutoff] = np.nan
        full = forecast_all(self.ED, self.W, self.cfg, fd, NWP={})
        trunc = forecast_all(self.EnergyData(E), W, self.cfg, fd, NWP={})
        key = ["target", "horizon", "model"]
        a, b = full.set_index(key)[QCOLS].sort_index(), trunc.set_index(key)[QCOLS].sort_index()
        self.assertEqual(list(a.index), list(b.index))
        np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=0, atol=1e-9,
                                   err_msg=f"forecast for {fd.date()} uses data after the cutoff")

    def test_recent_and_older_wednesdays(self):
        last = self.ED.E.loc[self.ED.E.demand.notna(), "date"].max()
        wed = last - pd.Timedelta(days=(last.dayofweek - 2) % 7)
        for weeks in (2, 10, 40):
            self.check((wed - pd.Timedelta(weeks=weeks)).normalize())


if __name__ == "__main__":
    unittest.main()
