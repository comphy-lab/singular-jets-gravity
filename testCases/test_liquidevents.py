"""Software tests of the liquid-side events after pinch-off: revolved volumes, samples and
distances, the trim of a jet (at its neck, and where it is as wide as a cap radius), the thin
stretch next to a jet base, and the opening of a thin liquid sheet, including the refusal of a
crumpled lobe (no pyoomph needed)."""

import math
import unittest

import numpy as np

from gravity_collapse.geometry import Chain, find_jet_neck
from gravity_collapse.liquidevents import (inscribed_radius, jet_thin_segment, plan_opening,
                                           plan_trim, polyline_distance, region_distance,
                                           region_samples, revolved_volume, trim_cut_index)
from gravity_collapse.selfcontact import _crossings, inside_loop, plan_merge


def rectangle(r0, r1, z0, z1):
    return np.array([(r0, z0), (r1, z0), (r1, z1), (r0, z1), (r0, z0)], dtype=float)


class RevolvedVolumeTests(unittest.TestCase):
    def test_exact_for_cylinder_annulus_and_cone(self):
        self.assertAlmostEqual(revolved_volume(rectangle(0, 0.3, 1, 3)), math.pi * 0.09 * 2,
                               delta=1e-14)
        self.assertAlmostEqual(revolved_volume(rectangle(0.5, 0.7, 0, 1)),
                               math.pi * (0.49 - 0.25), delta=1e-14)
        cone = np.array([(0, 0), (0.4, 0), (0, 2)], dtype=float)  # closed implicitly
        self.assertAlmostEqual(revolved_volume(cone), math.pi * 0.16 * 2 / 3, delta=1e-14)

    def test_samples_integrate_volume_and_moments(self):
        loop = rectangle(0.0, 0.3, 1.0, 3.0)
        pts, w = region_samples(loop, cells=64)
        volume = math.pi * 0.09 * 2
        self.assertAlmostEqual(np.sum(w), volume, delta=1e-3 * volume)
        # the mean height of a cylinder is its mid-height
        self.assertAlmostEqual(np.sum(w * pts[:, 1]) / np.sum(w), 2.0, delta=1e-3)
        cone = np.array([(0, 0), (0.4, 0), (0, 2), (0, 0)], dtype=float)
        _, wc = region_samples(cone, cells=96)
        vc = revolved_volume(cone)
        self.assertAlmostEqual(np.sum(wc), vc, delta=2e-2 * vc)

    def test_samples_resolve_a_slender_region(self):
        # a column 0.004 wide and 0.6 long, and a thin annular sheet: exact along each scan line
        for loop, volume in ((rectangle(0.0, 0.004, 0.0, 0.6), math.pi * 0.004**2 * 0.6),
                             (rectangle(1.0, 1.001, 0.0, 0.3), math.pi * (1.001**2 - 1) * 0.3)):
            pts, w = region_samples(loop)
            self.assertAlmostEqual(np.sum(w), volume, delta=1e-12 * volume)
            self.assertTrue(np.all(inside_loop(loop, pts)))
        # a column with a wider head: still exact in r, the midpoint rule in z
        P = np.array([(0, 0), (0.004, 0), (0.004, 0.5), (0.012, 0.55), (0, 0.6), (0, 0)], float)
        _, w = region_samples(P)
        self.assertAlmostEqual(np.sum(w), revolved_volume(P), delta=1e-5 * revolved_volume(P))

    def test_distances_to_a_polyline_and_a_region(self):
        square = rectangle(0.0, 1.0, 0.0, 1.0)
        d = polyline_distance([(0.5, 0.5), (2.0, 0.5), (1.5, 1.5)], square)
        np.testing.assert_allclose(d, [0.5, 1.0, math.sqrt(0.5)], rtol=1e-14)
        self.assertEqual(region_distance((0.5, 0.25), square), 0.0)
        self.assertAlmostEqual(region_distance((1.25, 0.5), square), 0.25, delta=1e-15)

    def test_inscribed_radius_of_a_square(self):
        self.assertAlmostEqual(inscribed_radius(rectangle(1.0, 1.2, 0.0, 0.2), grid=41), 0.1,
                               delta=5e-3)


def jet_with_drop(n=401, upward=True, squash=1.0):
    """A jet ordered from its tip on the axis, ``s`` the distance from the tip: a head of radius
    about 0.034, a neck of about 0.004 at ``s`` about 0.2, then a widening stem to the base.
    ``squash`` shortens the jet along the axis."""
    s = np.linspace(0.0, 1.0, n)
    head = 0.03 * np.exp(-((s - 0.06) / 0.03) ** 2) + 0.004 + 0.05 * np.clip(s - 0.2, 0, None)
    r = head * (1.0 - np.exp(-s / 0.004))
    z = squash * ((1.0 - s) if upward else -(1.0 - s))
    return Chain(r, z, np.zeros(n), np.zeros(n)), squash * s


class TrimTests(unittest.TestCase):
    def test_the_neck_is_found_with_its_node(self):
        c, s = jet_with_drop()
        jn = find_jet_neck(c, len(c) - 1)
        self.assertIsNotNone(jn)
        self.assertAlmostEqual(s[jn.index], 0.2, delta=0.01)
        self.assertAlmostEqual(jn.r_neck, c.r[jn.index])
        self.assertGreater(jn.r_head, 8 * jn.r_neck)
        self.assertEqual(jn.r_head, float(np.max(c.r[:jn.index])))

    def test_trim_closes_the_jet_on_the_axis_and_removes_the_drop(self):
        for upward in (True, False):
            c, s = jet_with_drop(upward=upward)
            jn = find_jet_neck(c, len(c) - 1)
            k = jn.index
            plan = plan_trim(c.r, c.z, k, upward=upward, spacing=float(s[1] - s[0]))
            with self.subTest(upward=upward):
                sgn = 1.0 if upward else -1.0
                # starts on the axis, ends with the kept nodes unchanged
                self.assertEqual(plan.chain[0][0], 0.0)
                kept = list(zip(c.r[k:], c.z[k:]))
                self.assertEqual(plan.chain[-len(kept):], [tuple(map(float, p)) for p in kept])
                self.assertEqual(plan.removed_nodes, k)
                self.assertEqual(plan.splice, (float(c.r[k]), float(c.z[k])))
                # a round cap: height the neck radius, towards the old tip, vertical at the neck
                self.assertAlmostEqual(plan.cap_height, c.r[k], delta=1e-15)
                self.assertAlmostEqual(plan.z_tip_new, c.z[k] + sgn * c.r[k], delta=1e-15)
                d = np.subtract(plan.cap[0], plan.splice)
                self.assertLess(abs(d[0]), 0.2 * abs(d[1]))
                self.assertFalse(_crossings(np.asarray(plan.chain)))
                # the drop: the jet beyond the neck less the cap
                zz = np.linspace(0.0, s[k], 20001)
                rr = np.interp(zz, s, c.r)
                ref = math.pi * np.trapezoid(rr**2, zz) - 2.0 / 3.0 * math.pi * c.r[k]**2 * c.r[k]
                self.assertAlmostEqual(plan.drop_volume, ref, delta=2e-3 * ref)

    def test_trim_refused_where_it_cannot_cut(self):
        c, s = jet_with_drop()
        h = float(s[1] - s[0])
        for k in (0, len(c) - 1):
            with self.assertRaises(ValueError):
                plan_trim(c.r, c.z, k, upward=True, spacing=h)
        with self.assertRaises(ValueError):  # the wrong direction: the tip is not beyond the neck
            plan_trim(c.r, c.z, find_jet_neck(c, len(c) - 1).index, upward=False, spacing=h)

    def test_the_cap_never_reaches_beyond_the_old_tip(self):
        c, s = jet_with_drop(squash=0.02)  # the neck as far from the tip as it is wide
        k = find_jet_neck(c, len(c) - 1).index
        plan = plan_trim(c.r, c.z, k, upward=True, spacing=float(s[1] - s[0]))
        self.assertLess(0.5 * (c.z[0] - c.z[k]), c.r[k])
        self.assertAlmostEqual(plan.cap_height, 0.5 * (c.z[0] - c.z[k]), delta=1e-15)


def column_jet(n=601, r_b=0.04, stem=0.004, upward=True):
    """A jet ordered from its tip on the axis to its base node (the last node): a widening flank
    from the base radius ``r_b`` at ``y = 0`` to a stem of radius ``stem`` from ``y = 0.15``, a
    neck of radius 0.0015 at ``y = 0.55``, a head of radius 0.012 at ``y = 0.6`` and the tip at
    ``y = 0.63``; ``y`` is the height above the base (below it for a downward jet)."""
    from scipy.interpolate import PchipInterpolator
    f = PchipInterpolator([0.0, 0.02, 0.06, 0.15, 0.5, 0.55, 0.6, 0.63],
                          [r_b, 0.02, 0.008, stem, stem, 0.0015, 0.012, 0.0])
    y = np.linspace(0.63, 0.0, n)
    r = np.maximum(f(y), 0.0)
    r[0] = 0.0
    z = y if upward else -y
    return Chain(r, z, np.zeros(n), np.zeros(n))


class RadiusCapTests(unittest.TestCase):
    def test_the_cut_is_where_the_jet_reaches_the_cap_radius(self):
        c = column_jet()
        base = len(c) - 1
        jn = find_jet_neck(c, base)
        self.assertAlmostEqual(c.z[jn.index], 0.55, delta=2e-3)
        k = trim_cut_index(c.r, jn.index, base, 0.01)
        self.assertGreaterEqual(c.r[k], 0.01)
        self.assertTrue(np.all(c.r[jn.index:k] < 0.01))
        self.assertIsNone(trim_cut_index(c.r, jn.index, base, 0.05))

    def test_the_radius_cap_is_tangent_to_the_old_surface_and_as_high_as_the_radius(self):
        for upward in (True, False):
            c = column_jet(upward=upward)
            base = len(c) - 1
            k = trim_cut_index(c.r, find_jet_neck(c, base).index, base, 0.01)
            plan = plan_trim(c.r, c.z, k, upward=upward, spacing=1e-3, cap_radius=0.01)
            sgn = 1.0 if upward else -1.0
            with self.subTest(upward=upward):
                self.assertEqual(plan.cap_rule, "radius")
                self.assertEqual(plan.cut_index, k)
                self.assertAlmostEqual(plan.cap_height, 0.01, delta=1e-15)
                self.assertEqual(plan.cap_width, c.r[k])
                self.assertEqual(plan.chain[0], (0.0, float(c.z[k] + sgn * 0.01)))
                # tangent to the old surface at the cut node, towards the tip
                t_old = np.array([c.r[k - 1] - c.r[k], c.z[k - 1] - c.z[k]])
                t_cap = np.subtract(plan.cap[0], plan.splice)
                cos = np.dot(t_old, t_cap) / np.hypot(*t_old) / np.hypot(*t_cap)
                self.assertGreater(cos, 0.999)
                # the cap lies inside the old jet: closed by the axis, the old surface from the
                # cut node to the tip contains every cap point
                old = np.vstack([np.column_stack([c.r[:k + 1], c.z[:k + 1]]),
                                 [(0.0, c.z[k]), (0.0, c.z[0])]])
                inside = inside_loop(old, np.asarray(plan.cap[1:-1]))
                self.assertTrue(np.all(inside))
                # the cap narrows monotonically to the axis
                self.assertTrue(np.all(np.diff([plan.splice[0]] + [p[0] for p in plan.cap]) < 0))
                self.assertFalse(_crossings(np.asarray(plan.chain)))

    def test_the_drop_volume_is_the_jet_beyond_the_cut_less_the_cap(self):
        c = column_jet(n=6001)
        base = len(c) - 1
        k = trim_cut_index(c.r, find_jet_neck(c, base).index, base, 0.01)
        plan = plan_trim(c.r, c.z, k, upward=True, spacing=1e-4, cap_radius=0.01)
        # pi int r^2 dz of the old jet from the cut node to the tip, less that of the cap
        jet = math.pi * np.trapezoid(c.r[:k + 1][::-1] ** 2, c.z[:k + 1][::-1])
        cap = np.asarray([plan.splice] + plan.cap)
        cap_volume = math.pi * np.trapezoid(cap[:, 0] ** 2, cap[:, 1])
        self.assertAlmostEqual(plan.drop_volume, jet - cap_volume, delta=2e-3 * plan.drop_volume)

    def test_the_cap_height_is_at_most_half_the_reach_to_the_old_tip(self):
        c = column_jet()
        plan = plan_trim(c.r, c.z, 20, upward=True, spacing=1e-3, cap_radius=0.05)
        self.assertAlmostEqual(plan.cap_height, 0.5 * (c.z[0] - c.z[20]), delta=1e-15)

    def test_a_surface_running_away_from_the_tip_is_refused(self):
        r = np.array([0.0, 0.01, 0.02, 0.02, 0.03, 0.04])
        z = np.array([1.0, 0.99, 0.98, 0.985, 0.97, 0.96])  # node 3 is above node 2
        with self.assertRaises(ValueError):
            plan_trim(r, z, 3, upward=True, spacing=0.01, cap_radius=0.01)


class ThinSegmentTests(unittest.TestCase):
    def test_the_stretch_next_to_the_base_narrower_than_a_radius(self):
        c = column_jet()
        base = len(c) - 1
        seg = jet_thin_segment(c.r, c.z, base, 0.01)
        # from the head (wider than 0.01) down the neck and the stem to where the flank is 0.01
        self.assertTrue(np.all(c.r[seg.start:seg.end + 1] < 0.01))
        self.assertGreaterEqual(c.r[seg.cut], 0.01)
        self.assertEqual(seg.cut, seg.end + 1)
        self.assertGreaterEqual(c.r[seg.start - 1], 0.01)
        s = c.arclength
        self.assertAlmostEqual(seg.length, s[seg.end] - s[seg.start], delta=1e-15)
        self.assertGreater(seg.length, 0.5)
        # a radius below the stem: only the neck and the tip are narrower
        seg = jet_thin_segment(c.r, c.z, base, 0.003)
        self.assertLess(c.z[seg.end], 0.6)
        self.assertGreater(c.z[seg.end], 0.5)
        self.assertIsNone(jet_thin_segment(c.r, c.z, base, 0.0))


def tongue(thickness=0.01, height=0.3, h=0.0025):
    """A liquid surface ``z = 0`` (liquid below) from r = 0.5 to 2 with a thin vertical tongue of
    liquid standing on it at r = 1: chain from the axis side outwards, both faces of the tongue
    and its round tip. Returns the chain and the indices of the two faces at height 0.15."""
    a = 0.5 * thickness
    left = [(x, 0.0) for x in np.arange(0.5, 1.0 - a, h)]
    up = [(1.0 - a, y) for y in np.arange(0.0, height, h)]
    th = np.linspace(math.pi, 0.0, 17)[1:-1]
    tip = [(1.0 + a * math.cos(t), height + a * math.sin(t)) for t in th]
    down = [(1.0 + a, y) for y in np.arange(height, 0.0, -h)]
    right = [(x, 0.0) for x in np.arange(1.0 + a, 2.0, h)]
    pts = np.array(left + up + tip + down + right)
    i = len(left) + int(np.argmin(np.abs(np.array([p[1] for p in up]) - 0.15)))
    j = len(left) + len(up) + len(tip) + int(np.argmin(np.abs(np.array([p[1] for p in down])
                                                               - 0.15)))
    return pts, i, j


class OpeningTests(unittest.TestCase):
    def test_a_tongue_is_cut_where_its_faces_meet_and_the_lobe_removed(self):
        pts, i, j = tongue()
        plan = plan_opening(pts[:, 0], pts[:, 1], i, j)
        chain = np.asarray(plan.chain)
        self.assertFalse(_crossings(chain))
        self.assertAlmostEqual(plan.gap, 0.01, delta=1e-12)
        # the lobe is the tongue above the cut: an annulus of thickness 0.01 at r = 1, about
        # 0.15 high, and a sheet: its inscribed radius about half the thickness
        ref = 2 * math.pi * 1.0 * 0.01 * 0.15
        self.assertAlmostEqual(plan.volume, ref, delta=0.15 * ref)
        self.assertAlmostEqual(plan.inradius, 0.005, delta=0.0015)
        # the rim: between the faces, above the kept stub and below the old tip
        rim = chain[plan.i0 + 1:len(chain) - (len(pts) - plan.j0 - 1) - 1]
        self.assertTrue(np.all((rim[:, 0] > 0.995) & (rim[:, 0] < 1.005)))
        self.assertTrue(np.all((rim[:, 1] > 0.1) & (rim[:, 1] < 0.2)))
        # nothing of the tongue above the rim survives
        self.assertLess(chain[:, 1].max(), 0.2)

    def test_an_opening_that_reaches_the_chain_end_is_refused(self):
        pts, i, j = tongue()
        with self.assertRaises(ValueError):
            plan_opening(pts[:, 0], pts[:, 1], 1, len(pts) - 2, trim=1.0)


def crumple(scale=1e-3, r0=0.05, z0=-1.0):
    """A synthetic crumpled thin sheet at the scale of the node spacing: 29 consecutive
    free-surface nodes ``(r, z)`` of a surface descending away from ``(r0, z0)``, with the liquid
    on the axis side, that takes a sharp outward kink (nodes 7 and 8), runs inwards (9 to 11),
    forms a thin tongue pointing outwards and down (12 to 16, its tip at 14), runs inwards again
    (17 to 20) and descends straight on. Lengths in units of ``scale``, about one node spacing."""
    pts = [(0.0, -float(k)) for k in range(7)]
    pts += [(0.6, -7.2), (-0.6, -7.6)]
    pts += [(-1.8, -7.6), (-3.0, -7.6), (-3.9, -8.1)]
    pts += [(-3.9, -9.3), (-3.0, -10.2), (-2.3, -11.3), (-3.6, -10.7), (-4.8, -10.3)]
    pts += [(-6.0, -10.0), (-7.0, -10.0), (-7.9, -10.6), (-8.2, -11.8)]
    pts += [(-8.2 - 0.7 * k, -11.8 - 0.9 * k) for k in range(1, 9)]
    P = np.asarray(pts, dtype=float)
    return np.column_stack([r0 + scale * P[:, 0], z0 + scale * P[:, 1]])


CRUMPLE = crumple()
CRUMPLE_FOLD = (12, 16)  # the two faces of the tongue near its root


class CrumpledLobeTests(unittest.TestCase):
    def test_a_crumpled_lobe_is_refused(self):
        i, j = CRUMPLE_FOLD
        with self.assertRaisesRegex(ValueError, "crosses itself"):
            plan_opening(CRUMPLE[:, 0], CRUMPLE[:, 1], i, j)

    def test_its_bridge_runs_through_the_gas_of_the_crumple(self):
        # what the opening would have deleted: the tangent bridge from node 8 to node 20 passes
        # under both inward runs, so the loop it closes crosses itself twice and its net polygon
        # volume is the liquid removed less the gas enclosed
        i, j = CRUMPLE_FOLD
        gap = float(np.hypot(*(CRUMPLE[i] - CRUMPLE[j])))
        ds = np.hypot(*np.diff(CRUMPLE, axis=0).T)
        h = 0.5 * (np.median(ds[i - 3:i + 3]) + np.median(ds[j - 3:j + 3]))
        plan = plan_merge(CRUMPLE[:, 0], CRUMPLE[:, 1], i, j, trim=gap + 2 * h)
        self.assertEqual(len(_crossings(plan.loop)), 2)
        self.assertEqual((plan.i0, plan.j0, plan.removed), (8, 20, 11))
        # liquid on the axis side of the chain: part of the lobe's samples lie in the gas
        far = CRUMPLE[0, 1] + 1.0
        liquid = np.vstack([CRUMPLE[::-1], [(CRUMPLE[0, 0], far), (0.0, far), tuple(CRUMPLE[-1])]])
        pts, w = region_samples(plan.loop)
        inside = inside_loop(liquid, pts)
        self.assertTrue(inside.any() and not inside.all())
        self.assertAlmostEqual(np.sum(w[inside]) - np.sum(w[~inside]), revolved_volume(plan.loop),
                               delta=0.05 * revolved_volume(plan.loop))


if __name__ == "__main__":
    unittest.main()
