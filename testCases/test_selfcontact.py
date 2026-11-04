"""Software tests of the self-contact helpers (no pyoomph needed)."""

import math
import unittest

import numpy as np

from gravity_collapse.selfcontact import InterfaceSelfIntersection, check_simple, fold_gap


def hairpin(gap, n=400):
    """A chain that runs up a line, turns and comes back down at distance ``gap``."""
    s = np.linspace(0, 1, n)
    up = np.column_stack([np.full(n, 0.01), s])
    turn = np.column_stack([0.01 + gap / 2 + gap / 2 * np.cos(np.linspace(np.pi, 0, 20)),
                            1 + gap / 2 * np.sin(np.linspace(np.pi, 0, 20))])
    down = np.column_stack([np.full(n, 0.01 + gap), s[::-1]])
    return np.vstack([up, turn, down])


class FoldTests(unittest.TestCase):
    def test_closing_hairpin_is_found_and_scored_in_element_lengths(self):
        P = hairpin(gap=0.004)
        f = fold_gap(P[:, 0], P[:, 1], r_max=1.0)
        self.assertTrue(math.isfinite(f.score))
        self.assertAlmostEqual(f.gap, 0.004, delta=5e-4)
        spacing = 1.0 / 399
        self.assertAlmostEqual(f.score, 0.004 / (2 * spacing), delta=0.3)

    def test_wide_hairpin_and_straight_line_have_no_fold(self):
        P = hairpin(gap=0.2)
        self.assertEqual(fold_gap(P[:, 0], P[:, 1], r_max=1.0).score, math.inf)
        x = np.linspace(0, 1, 100)
        self.assertEqual(fold_gap(x, 0 * x, r_max=1.0).score, math.inf)


class FoldOrientationTests(unittest.TestCase):
    def test_graded_hairpin_gives_the_same_fold_in_both_orientations(self):
        up = np.column_stack([np.full(301, 0.0), np.linspace(0, 0.3, 301)])  # spacing 0.001
        turn = np.column_stack([0.0075 - 0.0075 * np.cos(np.linspace(0, np.pi, 9)),
                                0.3 + 0.0075 * np.sin(np.linspace(0, np.pi, 9))])
        down = np.column_stack([np.full(31, 0.015), np.linspace(0.3, 0.0, 31)])  # spacing 0.01
        P = np.vstack([up, turn[1:-1], down])
        f = fold_gap(P[:, 0] + 0.01, P[:, 1], r_max=1.0)
        g = fold_gap(P[::-1, 0] + 0.01, P[::-1, 1], r_max=1.0)
        self.assertTrue(math.isfinite(f.score))
        self.assertAlmostEqual(f.score, g.score, places=12)
        self.assertAlmostEqual(f.gap, g.gap, places=12)


class SimpleTests(unittest.TestCase):
    def test_simple_chains_pass(self):
        check_simple([[(0, 0), (1, 0), (2, 1)], [(0, 2), (1, 3), (2, 3)]])

    def test_self_crossing_is_refused(self):
        with self.assertRaises(InterfaceSelfIntersection):
            check_simple([[(0, 0), (2, 2), (2, 0), (0, 2)]])

    def test_chains_crossing_each_other_are_refused(self):
        with self.assertRaises(InterfaceSelfIntersection):
            check_simple([[(0, 0), (2, 2)], [(0, 2), (2, 0)]])


if __name__ == "__main__":
    unittest.main()
