"""Final submissions must never be silently overwritten; runs never share a folder."""
import os
import tempfile
import unittest

import pandas as pd

from ptsfc import manifest as mf


class TestManifest(unittest.TestCase):
    def test_guard_refuses_overwrite_and_force_keeps_old(self):
        fd = pd.Timestamp("2026-12-02")
        with tempfile.TemporaryDirectory() as base:
            target = mf.guard_final(base, fd, "x.csv")
            with open(os.path.join(target, "x.csv"), "w") as f:
                f.write("old")
            with self.assertRaises(SystemExit):
                mf.guard_final(base, fd, "x.csv")
            mf.guard_final(base, fd, "x.csv", force=True)
            self.assertFalse(os.path.exists(os.path.join(target, "x.csv")))
            kept = [os.path.join(r, n) for r, _, fs in os.walk(os.path.join(target, "superseded")) for n in fs]
            self.assertEqual(len(kept), 1)
            with open(kept[0]) as f:
                self.assertEqual(f.read(), "old")

    def test_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = mf.write_manifest(os.path.join(d, "m.json"), t=pd.Timestamp("2026-12-02", tz="UTC"), cfg={"a": (1, 2)})
            self.assertIn("2026-12-02", open(path).read())

    def test_git_info_has_commit(self):
        info = mf.git_info()
        self.assertIn("dirty_files", info)


if __name__ == "__main__":
    unittest.main()
