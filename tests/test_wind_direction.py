"""Wind-direction covariates: meteorological direction (where the wind comes FROM) -> unit vector."""
import unittest

import numpy as np

from ptsfc.ensemble import DERIVED_COV


class TestWindDirection(unittest.TestCase):
    def test_components(self):
        u, v = DERIVED_COV["wdir_u"][1], DERIVED_COV["wdir_v"][1]
        d = np.array([270.0, 180.0, 225.0, 45.0, 0.0])          # W, S, SW, NE, N
        np.testing.assert_allclose(u(d), [1, 0, np.sqrt(.5), -np.sqrt(.5), 0], atol=1e-12)   # westerly > 0
        np.testing.assert_allclose(v(d), [0, 1, np.sqrt(.5), -np.sqrt(.5), -1], atol=1e-12)  # southerly > 0
        np.testing.assert_allclose(u(d) ** 2 + v(d) ** 2, 1)
        self.assertTrue(np.isnan(u(np.array([np.nan]))[0]))


if __name__ == "__main__":
    unittest.main()
