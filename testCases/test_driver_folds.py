"""Software tests of the driver's fold handling (no pyoomph solve needed)."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gravity_collapse.driver import CollapseDriver, DriverSettings


class FoldHandlingTests(unittest.TestCase):
    def _driver(self, **settings):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        drv = CollapseDriver(SimpleNamespace(), DriverSettings(**settings), Path(tmp.name))
        self.addCleanup(drv._rows.close)
        self.addCleanup(drv._events.close)
        drv.state.phase = "post"
        calls = []

        def fake_merge(m):
            calls.append(m)
            return dict(m, fold_score=math.inf)

        drv._merge = fake_merge
        return drv, calls

    def test_a_fold_present_before_any_step_is_merged_not_stopped(self):
        drv, calls = self._driver()
        m = {"fold_score": 1.0, "fold": (0, 3, 9)}
        out = drv._handle_folds(m)
        self.assertEqual(len(calls), 1)
        self.assertEqual(out["fold_score"], math.inf)

    def test_no_merge_when_disabled_or_nothing_is_closing(self):
        drv, calls = self._driver(fold_merge=False)
        m = {"fold_score": 1.0, "fold": (0, 3, 9)}
        self.assertIs(drv._handle_folds(m), m)
        drv2, calls2 = self._driver()
        m2 = {"fold_score": 5.0, "fold": None}
        self.assertIs(drv2._handle_folds(m2), m2)
        self.assertEqual(calls + calls2, [])

    def test_a_refused_merge_leaves_the_measurement_for_the_stop_check(self):
        drv, _ = self._driver()
        drv._merge = lambda m: None
        m = {"fold_score": 1.0, "fold": (0, 3, 9)}
        self.assertIs(drv._handle_folds(m), m)


if __name__ == "__main__":
    unittest.main()
