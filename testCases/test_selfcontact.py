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


class MergeTests(unittest.TestCase):
    def test_fold_indices_bracket_the_turn(self):
        P = hairpin(gap=0.004)
        f = fold_gap(P[:, 0], P[:, 1], r_max=1.0)
        self.assertLess(f.i, 400)
        self.assertGreaterEqual(f.j, 420)
        self.assertAlmostEqual(np.hypot(*(P[f.i] - P[f.j])), f.gap)

    def test_merge_removes_the_loop_and_its_gas(self):
        from gravity_collapse.selfcontact import plan_merge
        P = hairpin(gap=0.004)
        f = fold_gap(P[:, 0], P[:, 1], r_max=1.0)
        plan = plan_merge(P[:, 0], P[:, 1], f.i, f.j)
        Q = np.asarray(plan.chain)
        # the chain keeps both ends, loses the turn, and does not cross itself
        self.assertTrue(np.allclose(Q[0], P[0]) and np.allclose(Q[-1], P[-1]))
        self.assertLess(Q[:, 1].max(), P[:, 1].max() - 0.004)
        check_simple([Q])
        self.assertEqual(plan.removed, plan.j0 - plan.i0 - 1)
        # trapped gas: the revolved volume between the arms above the bridge
        z_bridge = 0.5 * (P[plan.i0, 1] + P[plan.j0, 1])
        r_in, r_out = 0.01, 0.014
        expected = np.pi * (r_out**2 - r_in**2) * (1 - z_bridge)
        self.assertAlmostEqual(plan.gas_volume, expected, delta=0.1 * expected)

    def test_points_inside_the_trapped_loop(self):
        from gravity_collapse.selfcontact import inside_loop, plan_merge
        P = hairpin(gap=0.004)
        f = fold_gap(P[:, 0], P[:, 1], r_max=1.0)
        plan = plan_merge(P[:, 0], P[:, 1], f.i, f.j)
        z_bridge = 0.5 * (P[plan.i0, 1] + P[plan.j0, 1])
        pts = np.array([[0.012, 0.99], [0.012, z_bridge - 0.05], [0.005, 0.99], [0.02, 0.99]])
        # between the arms above the bridge; between the arms below it; outside either arm
        self.assertEqual(inside_loop(plan.loop, pts).tolist(), [True, False, False, False])

    def test_bridge_is_tangent_to_the_kept_chain(self):
        from gravity_collapse.selfcontact import plan_merge
        # a V-shaped corner: two straight sides meeting at a narrow gas gap
        n = 200
        a = np.column_stack([np.linspace(0.5, 0.01, n), np.linspace(0.0, 0.49, n)])
        b = np.column_stack([np.linspace(0.012, 0.6, n), np.linspace(0.49, 0.0, n)])
        tip = np.column_stack([0.011 + 0.001 * np.cos(np.linspace(np.pi, 0, 9)),
                               0.49 + 0.001 * np.sin(np.linspace(np.pi, 0, 9))])
        P = np.vstack([a, tip[1:-1], b])
        f = fold_gap(P[:, 0], P[:, 1], r_max=1.0)
        plan = plan_merge(P[:, 0], P[:, 1], f.i, f.j)
        Q = np.asarray(plan.chain)
        check_simple([Q])
        # no corner sharper than 20 degrees anywhere on the joined chain
        d = np.diff(Q, axis=0)
        ang = np.degrees(np.abs(np.arctan2(d[1:, 1], d[1:, 0]) - np.arctan2(d[:-1, 1], d[:-1, 0])))
        ang = np.minimum(ang, 360 - ang)
        self.assertLess(ang.max(), 20.0)

    def test_interior_points_lie_inside(self):
        from gravity_collapse.selfcontact import inside_loop, interior_points
        sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)
        q = interior_points(sq, count=3)
        self.assertEqual(len(q), 3)
        self.assertTrue(np.all(inside_loop(sq, q)))
        self.assertLess(np.hypot(q[0, 0] - 0.5, q[0, 1] - 0.5), 0.05)

    def test_merge_refused_at_a_chain_end(self):
        from gravity_collapse.selfcontact import plan_merge
        P = hairpin(gap=0.004)
        with self.assertRaises(ValueError):
            plan_merge(P[:, 0], P[:, 1], 1, len(P) - 2, trim=1.0)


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
