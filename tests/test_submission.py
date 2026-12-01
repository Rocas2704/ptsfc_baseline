"""The submission file built by the pipeline must always pass the course check."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from check_submission import check_df
from config import HORIZONS, QCOLS, TARGETS
from run_pipeline import build_submission


def fake_forecasts(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for tg in TARGETS[::-1]:                      # deliberately in the wrong order
        for h in HORIZONS[::-1]:
            q = rng.normal(10, 3, size=5)         # deliberately unsorted (crossing quantiles)
            rows.append(dict(target=tg, horizon=h, model="model", **dict(zip(QCOLS, q))))
            rows.append(dict(target=tg, horizon=h, model="benchmark", **dict(zip(QCOLS, np.sort(q)))))
    return pd.DataFrame(rows)


class TestSubmission(unittest.TestCase):
    def test_format_passes_course_check(self):
        fd = pd.Timestamp("2026-12-02")
        sub = build_submission(fake_forecasts(), fd)
        self.assertEqual(len(sub), len(TARGETS) * len(HORIZONS))
        self.assertEqual(list(sub.target.unique()), TARGETS)
        self.assertTrue((np.diff(sub[QCOLS].to_numpy(), axis=1) >= 0).all(), "quantiles must be sorted")
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "20261202_Test.csv")
            sub.to_csv(path, index=False)
            self.assertTrue(check_df(path))

    def test_only_submitted_model_rows(self):
        sub = build_submission(fake_forecasts(), pd.Timestamp("2026-12-02"))
        self.assertEqual(sub.duplicated(["target", "horizon"]).sum(), 0)


if __name__ == "__main__":
    unittest.main()
