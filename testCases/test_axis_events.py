"""Software tests of the events at the axis and at the disk (no pyoomph solve needed).

The fold across the axis at a jet tip (each chain joined to its mirror image through its tip):
it finds a pit whose wall closes onto the axis and never a tip that meets the axis at right
angles, rounded, flat, a cap of a trim or of the cut. The closure of such a pit at its contact
node, the pit polygon becoming liquid at rest (its nodes on the axis and the cap included), with
its threshold, budgets and refusals; pits holding a surface across the axis at both tips closed
in one rebuild, or neither; the guard against a free surface across the axis, at its nodes and
inside its quadratic edges, in either phase; and the trim of the downward jet at the disk, with
every removed tip that reaches the disk recorded instead of stopping the run, across restarts.
The driver paths run on the fake problem of the liquid-event tests, whose liquid is the region a
polygon closes below (or above) each jet; the stilling of a closed pit's liquid runs the
problem's own method on a fake mesh (it needs pyoomph to import).
"""

import json
import math
import unittest
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

try:
    import pyoomph  # noqa: F401
except ImportError:
    pyoomph = None

from gravity_collapse.driver import CollapseDriver, DriverSettings, axis_crossings
from gravity_collapse.geometry import Chain, plan_cut
from gravity_collapse.liquidevents import (disk_cut_index, local_spacing, pit_liquid_nodes,
                                           plan_pit_closure, plan_trim, revolved_volume,
                                           trim_cut_index)
from gravity_collapse.selfcontact import AxisFold, _crossings, axis_fold

from testCases.test_driver_events import (LONG_JET, EventHarness, FakeJetProblem, cap_chain,
                                          downward_problem)
from testCases.test_liquidevents import column_jet

STOP = 2.0  # the default fold_stop


# ----------------------------------------------------------------------------- geometry


def capped_jet(R=0.01, h=5e-4, length=0.3, z_b=-2.0, upward=True, pit=None, cone=None,
               outer_to=1.5):
    """A jet ordered from its tip on the axis: a quarter circle of radius ``R`` from the tip, a
    stem of radius ``R`` down to the base at ``z_b`` (the tip ``length`` above it; below it for a
    downward jet), then a surface rising (falling) quadratically from the base out to
    ``outer_to``; node spacing about ``h``. ``pit``: the tip node replaced by a pit on the axis,
    ``[(r/h, depth/h), ...]`` from the new tip node, each depth below the old tip. ``cone``: a
    pointed tip of this half-angle instead of the quarter circle. Returns the chain and its base
    node."""
    n_arc = max(4, int(math.ceil(0.5 * math.pi * R / h)))
    th = np.linspace(0.0, 0.5 * math.pi, n_arc + 1)
    if cone is None:
        tip = np.column_stack([R * np.sin(th), length - R * (1.0 - np.cos(th))])
        y_stem0 = length - R
    else:
        s = np.linspace(0.0, R / math.sin(cone), n_arc + 1)
        tip = np.column_stack([s * math.sin(cone), length - s * math.cos(cone)])
        y_stem0 = tip[-1, 1]
    if pit is not None:
        pit = np.array([(a * h, length - d * h) for a, d in pit])
        tip = np.vstack([pit, tip[tip[:, 0] > pit[:, 0].max()]])
    n_stem = int(math.ceil(y_stem0 / h))
    y = np.linspace(y_stem0, 0.0, n_stem + 1)[1:]
    stem = np.column_stack([np.full(len(y), R), y])
    x = R + np.geomspace(h, outer_to - R, 80)
    flare = np.column_stack([x, 0.2 * (x - R) ** 2])
    P = np.vstack([tip, stem, flare])
    base = len(tip) + len(stem) - 1
    z = z_b + (P[:, 1] if upward else -P[:, 1])
    return Chain(P[:, 0], z, np.zeros(len(P)), np.zeros(len(P))), base


# the pit of the tests: the tip node two node spacings below the old tip, and a wall within a
# twelfth of a spacing of the axis up to 0.4 spacings below it, where it joins the quarter circle
PIT = [(0.0, 2.0), (0.04, 1.2), (0.08, 0.4)]


def pit_mesh_nodes(plan, spacing):
    """Mesh nodes around a pit closed by ``plan`` (:func:`plan_pit_closure`), as a rebuild could
    place them: ``(name, (r, z), on_axis, on_surface, new_liquid)``. In the new liquid: nodes on
    the axis between the old and the new tip, the new tip, nodes on the cap (at the midpoints of
    its segments, a tenth of the segment off it to either side, as on a spline through its
    points) and a node inside the pit polygon. Not in it: the old tip, the contact, the first kept
    node beyond it, an axis node and a bulk node in the old liquid and a tip on the axis far
    away."""
    from gravity_collapse.selfcontact import interior_points
    z0, z1 = plan.z_tip_old, plan.z_tip_new
    sgn = 1.0 if z1 > z0 else -1.0
    out = [(f"axis-{f}", (0.0, z0 + f * (z1 - z0)), True, False, True) for f in (0.25, 0.5, 0.9)]
    out.append(("new-tip", (0.0, z1), True, True, True))
    cap = np.vstack([[plan.splice], np.asarray(plan.cap)])
    for k in range(len(cap) - 1):
        d = cap[k + 1] - cap[k]
        normal = np.array([-d[1], d[0]]) * (0.1 if k % 2 else -0.1)
        out.append((f"cap-{k}", tuple(0.5 * (cap[k] + cap[k + 1]) + normal), False, True, True))
    out.append(("interior", tuple(interior_points(plan.drop, count=1)[0]), False, False, True))
    r_c = plan.splice[0]
    kept = np.asarray(plan.chain[len(plan.cap):len(plan.cap) + 2])
    out += [("old-tip", (0.0, z0), True, False, False),
            ("axis-old-liquid", (0.0, z0 - sgn * spacing), True, False, False),
            ("contact", tuple(plan.splice), False, True, False),
            # on the kept surface a twentieth of its first segment beyond the contact: within the
            # tolerance of the cap, but nearer to the kept surface
            ("kept-near-contact", tuple(kept[0] + 0.05 * (kept[1] - kept[0])), False, True,
             False),
            ("kept-next", tuple(kept[1]), False, True, False),
            ("bulk-old-liquid", (2 * r_c, z0 - 2 * sgn * spacing), False, False, False),
            ("far-tip", (0.0, z0 - sgn), True, True, False)]
    return out


class AxisFoldTests(unittest.TestCase):
    def test_tips_meeting_the_axis_at_right_angles_never_trigger_it(self):
        for R, h in ((0.01, 5e-3), (0.01, 2e-3), (0.01, 5e-4), (0.01, 1e-4), (0.2, 1e-3)):
            c, _ = capped_jet(R=R, h=h)
            with self.subTest(R=R, h=h):
                self.assertEqual(axis_fold(c.r, c.z, r_max=1.0).score, math.inf)
        r = np.linspace(0.0, 0.05, 101)
        for a in (0.0, 1.0, 30.0, 400.0):  # flat to blunt, parabolic tips
            with self.subTest(a=a):
                self.assertEqual(axis_fold(r, -a * r**2, r_max=1.0).score, math.inf)
        # a shallow dimple whose wall is not steep: still a tip meeting the axis
        r = np.linspace(0.0, 0.01, 41)
        z = -2e-4 * np.exp(-(r / 5e-4) ** 2) - r**2
        self.assertEqual(axis_fold(r, z, r_max=1.0).score, math.inf)
        # a pointed tip, and a stem narrower than one element below a rounded tip: the jet below
        # the tip is never compared with its image
        for c, _ in (capped_jet(cone=math.radians(5.0)), capped_jet(R=6e-4, h=5e-4)):
            self.assertEqual(axis_fold(c.r, c.z, r_max=1.0).score, math.inf)
        from gravity_collapse.selfcontact import fold_gap
        c, _ = capped_jet(R=6e-4, h=5e-4)
        rr = np.concatenate([-c.r[:0:-1], c.r])  # the whole chain against its image: a fold
        zz = np.concatenate([c.z[:0:-1], c.z])
        self.assertLess(fold_gap(rr, zz, r_max=np.inf).score, STOP)

    def test_a_wall_closing_onto_the_axis_is_found(self):
        h = 5e-4
        c, _ = capped_jet(h=h, pit=PIT)
        f = axis_fold(c.r, c.z, r_max=1.0, stop=STOP)
        self.assertLess(f.score, STOP)
        # the first wall node and its own image: the score is r over the local node spacing
        ds = np.hypot(np.diff(c.r[:3]), np.diff(c.z[:3]))
        self.assertEqual((f.i, f.j), (1, 1))
        self.assertAlmostEqual(f.score, c.r[1] / (0.5 * (ds[0] + ds[1])), delta=1e-12)
        self.assertAlmostEqual(f.gap, 2 * c.r[1], delta=1e-15)
        self.assertAlmostEqual(f.r, 0.0, delta=1e-15)
        # both wall nodes close onto the axis; the rim beyond does not
        self.assertEqual(f.contact, 2)
        self.assertGreater(c.r[3] / (np.sum(ds) + np.hypot(c.r[3] - c.r[2], c.z[3] - c.z[2])),
                           0.25)
        # without the mirror image the one-chain fold detector sees nothing
        from gravity_collapse.selfcontact import fold_gap
        self.assertEqual(fold_gap(c.r, c.z, r_max=1.0).score, math.inf)

    def test_the_contact_is_bounded_by_the_stop_score(self):
        c, _ = capped_jet(pit=PIT)
        self.assertEqual(axis_fold(c.r, c.z, r_max=1.0, stop=0.06).contact, 1)
        self.assertEqual(axis_fold(c.r, c.z, r_max=1.0, stop=0.01).contact, -1)
        self.assertEqual(axis_fold(c.r, c.z, r_max=1.0).contact, 2)  # every closing pair

    def test_a_wall_across_the_axis_is_found_too(self):
        c, _ = capped_jet(pit=[(0.0, 2.0), (-0.05, 1.2), (0.08, 0.4)])
        f = axis_fold(c.r, c.z, r_max=1.0, stop=STOP)
        self.assertLess(f.score, STOP)
        self.assertEqual(f.contact, 2)

    def test_both_chain_orders_and_jet_directions_agree(self):
        up, _ = capped_jet(pit=PIT)
        down, _ = capped_jet(pit=PIT, upward=False, z_b=-3.0)
        f = axis_fold(up.r, up.z, 1.0, STOP)
        g = axis_fold(down.r, down.z, 1.0, STOP, upward=False)
        self.assertAlmostEqual(f.score, g.score, places=10)
        self.assertEqual((f.i, f.j, f.contact), (g.i, g.j, g.contact))
        # the wall rises from the tip into the jet: looked for the other way it is not there
        self.assertEqual(axis_fold(down.r, down.z, 1.0, STOP).score, math.inf)
        self.assertEqual(axis_fold(up.r, up.z, 1.0, STOP, upward=False).score, math.inf)

    def test_a_fold_of_the_chain_with_itself_is_left_to_the_fold_detector(self):
        # a flat hairpin rising from the tip, its legs half a spacing apart and nowhere near the
        # axis: a fold of one chain (fold_gap), not one across the axis
        h = 1e-3
        out = np.column_stack([np.linspace(0.0, 10 * h, 11), np.linspace(0.0, 0.1 * h, 11)])
        th = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 6)[1:-1]
        turn = np.column_stack([10 * h + 0.25 * h * np.cos(th),
                                0.1 * h + 0.25 * h + 0.25 * h * np.sin(th)])
        back = np.column_stack([np.linspace(10 * h, 5 * h, 6), np.linspace(0.6 * h, 0.65 * h, 6)])
        down = np.column_stack([np.linspace(5 * h, 50 * h, 46), 0.65 * h - np.linspace(0, 1, 46)])
        P = np.vstack([out, turn, back, down])
        from gravity_collapse.selfcontact import fold_gap
        self.assertLess(fold_gap(P[:, 0], P[:, 1], r_max=1.0).score, STOP)
        self.assertEqual(axis_fold(P[:, 0], P[:, 1], r_max=1.0, stop=STOP).score, math.inf)

    def test_the_rim_is_where_the_height_first_stops_rising(self):
        # a shallow bottom out to a flat step (two nodes level), then a wall two and a half
        # spacings from the axis rising twenty spacings: the wall lies beyond the rim, the first
        # node where the height stops rising, and is never compared with its image (it would
        # score 2.5 if the flat step did not end the pit)
        h = 1e-3
        P = np.array([(0.0, 0.0), (h, 0.1 * h), (2 * h, 0.2 * h), (2.5 * h, 0.2 * h)]
                     + [(2.5 * h, (0.2 + k) * h) for k in range(1, 21)]
                     + [(2.5 * h + k * h, 20.2 * h) for k in range(1, 30)])
        self.assertEqual(axis_fold(P[:, 0], P[:, 1], r_max=1.0).score, math.inf)
        # the same wall without the flat step is part of the pit
        Q = np.delete(P, 3, axis=0)
        Q[3:, 1] += 0.05 * h
        self.assertAlmostEqual(axis_fold(Q[:, 0], Q[:, 1], r_max=1.0).score, 2.5, delta=1e-9)

    def test_only_nodes_within_the_radius_count(self):
        c, _ = capped_jet(pit=PIT)
        self.assertEqual(axis_fold(c.r, c.z, r_max=-1.0).score, math.inf)

    def test_caps_of_the_cut_never_trigger_it(self):
        z = np.linspace(-1.0, 0.0, 2001)
        for a in (2.0, 200.0):  # round caps, and caps lowered to keep them apart
            r = 0.001 + a * (z + 0.5) ** 2
            plan = plan_cut(r, z, int(np.argmin(r)), r_cut=0.01)
            lower, upper = np.asarray(plan.lower), np.asarray(plan.upper)
            with self.subTest(a=a):
                self.assertEqual(axis_fold(upper[:, 0], upper[:, 1], r_max=1.0).score, math.inf)
                self.assertEqual(axis_fold(lower[::-1, 0], lower[::-1, 1], r_max=1.0,
                                           upward=False).score, math.inf)

    def test_caps_of_a_trim_never_trigger_it(self):
        for upward in (True, False):
            c = column_jet(upward=upward)
            h = float(np.hypot(c.r[1] - c.r[0], c.z[1] - c.z[0]))
            from gravity_collapse.geometry import find_jet_neck
            jn = find_jet_neck(c, len(c) - 1)
            k = trim_cut_index(c.r, jn.index, len(c) - 1, 0.01)
            for plan in (plan_trim(c.r, c.z, jn.index, upward=upward, spacing=h),
                         plan_trim(c.r, c.z, k, upward=upward, spacing=h, cap_radius=0.01)):
                P = np.asarray(plan.chain)
                with self.subTest(upward=upward, cap=plan.cap_rule):
                    self.assertEqual(axis_fold(P[:, 0], P[:, 1], r_max=1.0,
                                               upward=upward).score, math.inf)

    def test_a_pointed_tip_is_no_pit(self):
        c, _ = capped_jet(cone=math.radians(5.0))
        with self.assertRaisesRegex(ValueError, "no pit"):
            plan_pit_closure(c.r, c.z, 3, upward=True, spacing=5e-4)


class PitClosureTests(unittest.TestCase):
    def test_the_pit_is_closed_at_its_contact_by_a_cap_meeting_the_axis(self):
        for upward in (True, False):
            c, _ = capped_jet(pit=PIT, upward=upward, z_b=-2.0 if upward else -3.0)
            # finely sampled, so that its chords show its tangents
            plan = plan_pit_closure(c.r, c.z, 2, upward=upward, spacing=c.r[2] / 30)
            sgn = 1.0 if upward else -1.0
            with self.subTest(upward=upward):
                P = np.asarray(plan.chain)
                # the new tip on the axis just below the contact (above it, downward), by the
                # contact's radius; the old chain from the contact on is kept unchanged
                self.assertEqual(P[0, 0], 0.0)
                self.assertAlmostEqual(P[0, 1], c.z[2] - sgn * c.r[2], delta=1e-15)
                self.assertEqual(plan.z_tip_new, P[0, 1])
                np.testing.assert_array_equal(P[-(len(c) - 2):], np.column_stack([c.r[2:],
                                                                                 c.z[2:]]))
                self.assertEqual(plan.removed_nodes, 2)
                # it meets the axis at right angles and leaves the contact along the pit's wall
                self.assertLess(abs(P[1, 1] - P[0, 1]), 0.2 * abs(P[1, 0] - P[0, 0]))
                d = np.subtract(plan.cap[0], plan.splice)
                wall = np.array([c.r[1] - c.r[2], c.z[1] - c.z[2]])
                cos = np.dot(d, wall) / (np.hypot(*d) * np.hypot(*wall))
                self.assertGreater(cos, math.cos(math.radians(10.0)))
                self.assertEqual(plan.cap_rule, "radius")
                self.assertFalse(_crossings(P))
                # the pit's gas below the contact: the region between the old wall and the cap
                ref = np.vstack([np.column_stack([c.r[:3], c.z[:3]]), np.asarray(plan.cap),
                                 [(0.0, c.z[0])]])
                self.assertAlmostEqual(plan.drop_volume, revolved_volume(ref), delta=1e-24)
                self.assertGreater(plan.drop_volume, 0.0)
                # the new tip meets the axis: no fold across it remains
                self.assertEqual(axis_fold(P[:, 0], P[:, 1], r_max=1.0, upward=upward).score,
                                 math.inf)

    def test_a_wall_leaning_out_keeps_the_cap_in_the_gas(self):
        # the wall leans out from a node next to the axis to the contact, rising by as much as the
        # contact's radius: a cap that high would end on the axis level with that node and bulge
        # into the liquid across the wall; at most a quarter of that rise high it stays in the pit
        h = 5e-4
        pit = [(0.0, 3.0), (0.05, 2.0), (0.6, 1.4)]
        c, _ = capped_jet(h=h, pit=pit)
        plan = plan_pit_closure(c.r, c.z, 2, upward=True, spacing=h)
        rise = c.z[2] - c.z[1]
        self.assertAlmostEqual(plan.cap_height, 0.25 * rise, delta=1e-15)
        self.assertLess(plan.cap_height, c.r[2])
        self.assertFalse(_crossings(plan.drop))
        wall = np.column_stack([c.r[:3], c.z[:3]])
        from gravity_collapse.selfcontact import inside_loop
        gas = np.vstack([wall, [(0.0, c.z[2] + h)], [(0.0, c.z[0])]])  # the pit below the contact
        self.assertTrue(np.all(inside_loop(gas, np.asarray(plan.cap[1:-1]))))
        with self.assertRaisesRegex(ValueError, "cap crosses"):
            plan_trim(c.r, c.z, 2, upward=False, spacing=h, cap_radius=float(c.r[2]))
        # a wall that does not rise to the contact
        flat = capped_jet(h=h, pit=[(0.0, 3.0), (0.1, 1.0), (0.2, 1.0)])[0]
        with self.assertRaisesRegex(ValueError, "does not rise"):
            plan_pit_closure(flat.r, flat.z, 2, upward=True, spacing=h)

    def test_removed_nodes_across_the_axis_are_taken_on_it(self):
        c, _ = capped_jet(pit=[(0.0, 2.0), (-0.05, 1.2), (0.08, 0.4)])
        plan = plan_pit_closure(c.r, c.z, 2, upward=True, spacing=5e-4)
        self.assertGreaterEqual(float(np.min(plan.drop[:, 0])), 0.0)
        self.assertFalse(_crossings(plan.drop))
        self.assertGreater(plan.drop_volume, 0.0)

    def test_no_pit_is_refused(self):
        c, _ = capped_jet()
        with self.assertRaisesRegex(ValueError, "no pit"):
            plan_pit_closure(c.r, c.z, 2, upward=True, spacing=5e-4)
        with self.assertRaisesRegex(ValueError, "interior"):
            plan_pit_closure(c.r, c.z, 0, upward=True, spacing=5e-4)

    def test_the_new_liquid_includes_its_nodes_on_the_axis_and_the_cap(self):
        for upward in (True, False):
            jet, _ = capped_jet(pit=PIT, upward=upward, z_b=-2.0 if upward else -3.0)
            spacing = local_spacing(jet.r, jet.z, 2)
            plan = plan_pit_closure(jet.r, jet.z, 2, upward=upward, spacing=spacing)
            nodes = pit_mesh_nodes(plan, spacing)
            pts = np.array([q for _, q, _, _, _ in nodes])
            on_axis = np.array([a for _, _, a, _, _ in nodes])
            on_surface = np.array([b for _, _, _, b, _ in nodes])
            new = np.array([n for *_, n in nodes])
            with self.subTest(upward=upward):
                got = pit_liquid_nodes(plan, pts, on_axis, on_surface, tol=0.25 * spacing)
                self.assertEqual(dict(zip([k for k, *_ in nodes], got.tolist())),
                                 dict(zip([k for k, *_ in nodes], new.tolist())))
                # the strict inside test alone misses the axis edge and the new tip
                from gravity_collapse.selfcontact import inside_loop
                axis_new = on_axis & new
                self.assertFalse(np.any(inside_loop(plan.drop, pts[axis_new])))


class DiskCutTests(unittest.TestCase):
    def test_the_first_node_clear_of_the_disk_and_as_wide_as_the_radius(self):
        c, base = capped_jet(R=0.02, h=1e-3, length=0.6, z_b=-4.35, upward=False)
        k = disk_cut_index(c.r, c.z, -5.0, 0.11, base, 0.0067)
        self.assertGreaterEqual(c.z[k] + 5.0, 0.11)
        self.assertLess(c.z[k - 1] + 5.0, 0.11)
        self.assertGreaterEqual(c.r[k], 0.0067)
        # a radius the jet never reaches above the disk: none (the base flare beyond the base
        # node does not count)
        self.assertIsNone(disk_cut_index(c.r, c.z, -5.0, 0.11, base, 0.03))
        # where the jet is narrow near the tip, the first node wide enough
        k2 = disk_cut_index(c.r, c.z, -5.0, 0.0, base, 0.019)
        self.assertGreaterEqual(c.r[k2], 0.019)
        self.assertLess(c.r[k2 - 1], 0.019)


def v_chain(r_apex, n=21, apex=10, h=5e-4, z0=-2.0):
    """A chain of ``n`` nodes (odd: quadratic elements from its first node) along a V whose apex,
    node ``apex`` (a vertex: even), lies at ``r_apex`` node spacings ``h`` from the axis; its sides
    are straight, so that no edge has a minimum inside it."""
    k = np.arange(n)
    r = (np.abs(k - apex) * 0.6 + r_apex) * h
    z = z0 + k * 0.8 * h
    return Chain(r, z, np.zeros(n), np.zeros(n))


def tip_chain(r1, r2, n=41, h=5e-4, z0=-1.7, upward=True):
    """A chain of ``n`` nodes (odd) ordered from a tip on the axis, falling away from it: node 1
    (the midside node of the first element) at ``r1`` and node 2 at ``r2`` node spacings ``h``
    from the axis, then a straight flank."""
    r = np.concatenate([[0.0, r1, r2], r2 + 0.6 * np.arange(1, n - 2)]) * h
    z = z0 - (1 if upward else -1) * 0.8 * h * np.arange(n)
    return Chain(r, z, np.zeros(n), np.zeros(n))


class AxisCrossingTests(unittest.TestCase):
    def test_nodes_across_the_axis_by_more_than_the_tolerance(self):
        # the apex of a V with straight sides: its node alone comes near the axis
        h_apex = 2 * 5e-4 * math.hypot(0.6, 0.8)  # the local element length, two node spacings
        margin, crossing = axis_crossings([v_chain(1.0)], 0.01, post=False)
        self.assertEqual(crossing, [])
        self.assertAlmostEqual(margin, 5e-4 / h_apex, delta=1e-12)
        # within the tolerance (a hundredth of the local element length): kept
        margin, crossing = axis_crossings([v_chain(-0.015)], 0.01, post=False)
        self.assertEqual(crossing, [])
        self.assertLess(margin, 0.0)
        margin, crossing = axis_crossings([v_chain(-0.03)], 0.01, post=False)
        self.assertEqual([(d["chain"], d["node"], d["edge"]) for d in crossing], [(0, 10, False)])
        self.assertAlmostEqual(crossing[0]["r_over_h"], -0.03 * 5e-4 / h_apex, delta=1e-12)
        self.assertAlmostEqual(crossing[0]["r_over_h"], margin, delta=1e-15)
        self.assertLess(margin, -0.01)

    def test_an_edge_bulging_across_the_axis_between_nodes_off_it(self):
        # the first element from a tip on the axis, its midside node at r1 and its far vertex at
        # r2: the parabola through them dips across the axis inside the element when r2 > 4 r1,
        # by r1 - r2^2/(8 (r2 - 2 r1)), with every node off it
        for r1, r2, upward in ((0.1, 1.0, True), (0.1, 1.0, False), (0.05, 0.6, True)):
            c = tip_chain(r1, r2, upward=upward)
            chains = ([cap_chain(-3.2, upward=False).reversed(), c] if upward
                      else [c.reversed(), cap_chain(-1.0, upward=True)])
            margin, crossing = axis_crossings(chains, 0.01, post=True)
            k = 1 if upward else 0
            n = len(c)
            ds = np.hypot(np.diff(c.r[:3]), np.diff(c.z[:3]))
            L = float(ds.sum())
            dip = (r1 - r2**2 / (8 * (r2 - 2 * r1))) * 5e-4
            with self.subTest(r1=r1, r2=r2, upward=upward):
                self.assertGreater(min(c.r[1:]), 0.0)
                self.assertEqual(len(crossing), 1)
                d = crossing[0]
                self.assertTrue(d["edge"])
                self.assertEqual((d["chain"], d["node"]), (k, 1 if upward else n - 2))
                self.assertAlmostEqual(d["r"], dip, delta=1e-15)
                self.assertAlmostEqual(d["h"], L, delta=1e-15)
                self.assertAlmostEqual(margin, dip / L, delta=1e-12)
                self.assertLess(margin, -0.01)
                # between the nodes: the parabola at its minimum, s* = -r2/(2 (r2 - 2 r1))
                s = -r2 / (2 * (r2 - 2 * r1))
                z = (c.z[1] + 0.5 * (c.z[2] - c.z[0]) * s
                     + 0.5 * (c.z[0] - 2 * c.z[1] + c.z[2]) * s * s)
                self.assertAlmostEqual(d["z"], z, delta=1e-15)
        # r2 = 4 r1 and below: the edge leaves the tip off the axis, and the margin is that of
        # the nodes
        for r1, r2 in ((0.25, 1.0), (0.5, 1.0)):
            c = tip_chain(r1, r2)
            margin, crossing = axis_crossings([cap_chain(-3.2, upward=False).reversed(), c],
                                              0.01, post=True)
            ds = np.hypot(np.diff(c.r[:3]), np.diff(c.z[:3]))
            with self.subTest(r1=r1, r2=r2):
                self.assertEqual(crossing, [])
                self.assertAlmostEqual(margin, c.r[1] / ds.sum(), delta=1e-12)
        # a small dip, within the tolerance: kept, with a negative margin
        c = tip_chain(0.235, 1.0)
        margin, crossing = axis_crossings([cap_chain(-3.2, upward=False).reversed(), c], 0.01,
                                          post=True)
        self.assertEqual(crossing, [])
        self.assertTrue(-0.01 < margin < 0.0)

    def test_the_tips_on_the_axis_are_left_out_after_the_cut(self):
        chains = [cap_chain(-3.2, upward=False).reversed(), capped_jet(h=5e-4)[0]]
        margin, _ = axis_crossings(chains, 0.01, post=True)
        self.assertGreater(margin, 0.0)  # not zero: the tips on the axis do not count
        # before the cut nothing lies on the axis by construction
        c = chains[1]
        bad = Chain(np.concatenate([[-1e-3], c.r[1:]]), c.z, c.ur, c.uz)
        _, crossing = axis_crossings([bad], 0.01, post=False)
        self.assertEqual([d["node"] for d in crossing if not d["edge"]], [0])

    def test_the_worst_crossing_comes_first(self):
        # a slight crossing on the lower chain and a worse one on the upper: listed worst first,
        # whatever the order of the chains
        lower, upper = v_chain(-0.03, z0=-3.0), v_chain(-0.2, z0=-1.0)
        _, crossing = axis_crossings([lower, upper], 0.01, post=False)
        self.assertEqual([d["chain"] for d in crossing], [1, 0])
        ratios = [d["r_over_h"] for d in crossing]
        self.assertEqual(ratios, sorted(ratios))


# ----------------------------------------------------------------------------- driver


class PitProblem(FakeJetProblem):
    """The fake problem with :meth:`still_pit_liquid`, recording the polygons set to rest and
    the order of the rebuilds, the stilling and the impulsive restarts (``calls``)."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.stilled = []
        self.calls = []

    def still_liquid_in(self, loop, keep_surface=False):
        self.calls.append("still")
        self.stilled.append(np.asarray(loop))
        return 0

    def still_pit_liquid(self, plan, tol):
        self.calls.append("still")
        self.stilled.append(np.asarray(plan.drop))
        return 0

    def force_remesh(self, interpolator=None):
        self.calls.append("rebuild")
        super().force_remesh(interpolator)

    def assign_initial_values_impulsive(self, dt):
        self.calls.append("impulsive")
        super().assign_initial_values_impulsive(dt)


def pit_problem(pit=PIT, upward=True, **kw):
    if upward:
        jet, base = capped_jet(pit=pit)
        return PitProblem(cap_chain(-3.2, upward=False).reversed(), jet, liquid_side="upper",
                          **kw), jet
    jet, base = capped_jet(pit=pit, upward=False, z_b=-3.0)
    return PitProblem(jet.reversed(), cap_chain(-1.0, upward=True), liquid_side="lower", **kw), jet


# a pit whose wall crosses the axis: its first node off the tip lies 0.05 spacings across it
CROSSED = [(0.0, 2.0), (-0.05, 1.2), (0.08, 0.4)]


def two_pit_problem(up_pit=CROSSED, down_pit=CROSSED, cls=None):
    """Pits at both tips. The fake's liquid is the upward jet's (below it); the downward tip, near
    ``z = -3.3``, lies outside it, in its gas. Returns the problem and both jets ordered from their
    tips."""
    up, _ = capped_jet(pit=up_pit)
    down, _ = capped_jet(pit=down_pit, upward=False, z_b=-3.0)
    return (cls or PitProblem)(down.reversed(), up, liquid_side="upper"), up, down


class PitEventTests(EventHarness):
    def setup(self, pb, **settings):
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5, **settings)
        return drv, out, drv.measure()

    def test_the_pit_is_found_and_scored_in_the_rows(self):
        pb, _ = pit_problem()
        drv, out, m = self.setup(pb)
        self.assertLess(m["pit_score"], STOP)
        self.assertEqual(m["pit_score"], m["tip_folds"]["upward"].score)
        self.assertEqual(m["tip_folds"]["downward"].score, math.inf)
        drv._write_row(m, 1e-6, 0.0)
        lines = (out / "collapse.txt").read_text().splitlines()
        rec = dict(zip(lines[0][2:].split("\t"), lines[-1].split("\t")))
        self.assertEqual(float(rec["pit_score"]), m["pit_score"])
        self.assertEqual(rec["pits"], "0")
        # a rounded tip: no pit
        pb2 = PitProblem(cap_chain(-3.2, upward=False).reversed(), capped_jet()[0])
        self.assertEqual(self.driver(pb2, r_cut=0.02)[0].measure()["pit_score"], math.inf)

    def check_closure(self, upward):
        pb, jet = pit_problem(upward=upward)
        drv, out, m = self.setup(pb)
        before = pb.observables()["volume"]
        plan = plan_pit_closure(jet.r, jet.z, 2, upward=upward, spacing=5e-4)
        after = drv._handle_events(m)
        ev = self.events(out, "tip-pit")
        self.assertEqual(len(ev), 1)
        e = ev[0]
        self.assertEqual((e["jet"], e["contact"], e["removed_nodes"]),
                         ("upward" if upward else "downward", 2, 2))
        # the chain written back is the closure's, in the chain's own order
        chains = pb.rebuilds[0]["chains"]
        if upward:
            self.assertEqual(chains[1], plan.chain)
        else:
            self.assertEqual(chains[0], plan.chain[::-1])
        # the pit's gas becomes liquid: the global volume grows by the pit's volume (to a
        # hundredth of it: the round-off of the fake's volume is about 1e-16), which the event
        # records with the closure's polygon, set to rest
        self.assertAlmostEqual(e["pit_volume"], plan.drop_volume, delta=1e-24)
        self.assertAlmostEqual(pb.observables()["volume"] - before, plan.drop_volume,
                               delta=1e-2 * plan.drop_volume)
        self.assertAlmostEqual(e["transfer_error"]["volume"], 0.0, delta=1e-2 * plan.drop_volume)
        np.testing.assert_array_equal(pb.stilled[0], plan.drop)
        self.assertEqual(e["pit"]["samples_in_liquid_interior"], 0)
        # the whole polygon is gas in the fake problem: its sampled gas volume is its volume
        self.assertAlmostEqual(e["pit"]["gas_volume_sampled"], plan.drop_volume,
                               delta=1e-2 * plan.drop_volume)
        self.assertEqual(e["pit"]["liquid_volume_sampled"], 0.0)
        self.assertEqual(drv.state.pit_gas_volume, e["pit"]["gas_volume_sampled"])
        # the new liquid is set to rest before the impulsive restart, which copies the current
        # values into the history: otherwise the history would keep the transferred velocity
        self.assertEqual(pb.calls, ["rebuild", "still", "impulsive"])
        # an impulsive restart after one rebuild through the located interpolator, counted
        self.assertEqual(len(pb.impulsive), 1)
        self.assertTrue(drv.state.restart_bdf1)
        self.assertIn("interface", pb.rebuilds[0]["interpolator"](None, None)
                      .bulk_locate_boundaries)
        self.assertEqual((drv.state.pits, drv.state.pit_volume), (1, plan.drop_volume))
        self.assertEqual(e["pits"], 1)
        self.assertIn("base_after", e)
        # the closed tip has no pit, and nothing further happens
        self.assertEqual(after["pit_score"], math.inf)
        self.assertIsNone(drv._stop(after))
        self.assertEqual(len(pb.rebuilds), 1)

    def test_an_upward_pit_is_closed(self):
        self.check_closure(upward=True)

    def test_a_deep_pit_is_closed_short_of_its_rim(self):
        # a pit three spacings wide and twenty deep: its closing pairs reach the rim, the first
        # local maximum of the height from the tip, where a cap would cut through the liquid
        pb, jet = pit_problem(pit=[(0.0, 20.0), (3.0, 15.0), (3.0, 10.0), (3.0, 5.0)])
        drv, out, m = self.setup(pb)
        f = m["tip_folds"]["upward"]
        self.assertLess(f.score, STOP)
        self.assertEqual(f.contact, 4)
        self.assertGreater(jet.z[4], jet.z[5])  # node 4 is the rim
        before = pb.observables()["volume"]
        drv._handle_pits(m)
        self.assertEqual(self.events(out, "tip-pit-refused"), [])
        e = self.events(out, "tip-pit")[0]
        self.assertEqual(e["contact"], 3)
        plan = plan_pit_closure(jet.r, jet.z, 3, upward=True,
                                spacing=local_spacing(jet.r, jet.z, 3))
        self.assertEqual(pb.rebuilds[0]["chains"][1], plan.chain)
        # a pit this large (about 4e-8 against a volume of 5.5) pins the budget closely: the
        # global volume grows by the pit's volume, and the transfer error is the round-off
        self.assertAlmostEqual(pb.observables()["volume"] - before, plan.drop_volume,
                               delta=1e-6 * plan.drop_volume)
        self.assertAlmostEqual(e["transfer_error"]["volume"], 0.0, delta=1e-6 * plan.drop_volume)
        self.assertAlmostEqual(e["after"]["volume"] - e["before"]["volume"], plan.drop_volume,
                               delta=1e-6 * plan.drop_volume)

    def test_a_contact_on_or_across_the_axis_moves_to_the_first_node_off_it(self):
        # the wall's last node short of the rim lies across the axis: the closure is made at the
        # first node beyond it off the axis, here the rim itself
        pit = [(0.0, 3.0), (0.02, 2.0), (0.03, 1.5), (-0.05, 1.0)]
        pb, jet = pit_problem(pit=pit)
        drv, out, m = self.setup(pb)
        f = m["tip_folds"]["upward"]
        rim = 4
        self.assertGreater(jet.z[rim], jet.z[rim + 1])
        self.assertGreaterEqual(min(f.contact, rim - 1), 3)
        self.assertLess(jet.r[3], 0.0)
        self.assertEqual(CollapseDriver._pit_contact(jet, f, True), (rim, rim))
        drv._handle_events(m)
        e = self.events(out, "tip-pit")[0]
        self.assertEqual((e["contact"], e["removed_nodes"], e["nodes_across_axis_removed"]),
                         (rim, rim, 1))
        self.assertEqual(pb.rebuilds[0]["chains"][1],
                         plan_pit_closure(jet.r, jet.z, rim, upward=True,
                                          spacing=local_spacing(jet.r, jet.z, rim)).chain)
        self.assertEqual(drv.measure()["axis_crossing"], [])

    def test_the_contact_node(self):
        r = np.array([0.0, 0.1, -0.1, 0.0, 0.5, 0.9, 1.2, 1.5])
        up = Chain(r, np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0]), np.zeros(8), np.zeros(8))
        fold = AxisFold(0.1, 0.0, 1, 1, contact=3)
        # nodes 2 and 3 lie on or across the axis: the first beyond them off it
        self.assertEqual(CollapseDriver._pit_contact(up, fold, True), (4, 5))
        # never beyond the node before the rim; nor beyond the rim when that node is across the
        # axis
        self.assertEqual(CollapseDriver._pit_contact(up, AxisFold(0.1, 0.0, 1, 1, contact=7), True),
                         (4, 5))
        self.assertEqual(CollapseDriver._pit_contact(up, AxisFold(0.1, 0.0, 1, 1, contact=1), True),
                         (1, 5))
        # the downward jet: the depth
        down = Chain(up.r, -up.z, up.ur, up.uz)
        self.assertEqual(CollapseDriver._pit_contact(down, fold, False), (4, 5))

    def test_only_a_fold_scoring_below_the_stop_is_closed(self):
        pb, _ = pit_problem()
        drv, out, m = self.setup(pb, fold_stop=1.5)
        planned = []
        drv._close_pit = lambda m, jet, f: planned.append((jet, f.score)) or (None, "planned", {})
        for score in (1.5, 1.6, 3.0):  # at the stop and above it: left
            drv.state.step += 1
            drv._handle_pits(dict(m, tip_folds={"upward": AxisFold(score, 0.0, 1, 1, 2)}))
        self.assertEqual(planned, [])
        drv.state.step += 1
        drv._handle_pits(dict(m, tip_folds={"upward": AxisFold(1.4999, 0.0, 1, 1, 2)}))
        self.assertEqual(planned, [("upward", 1.4999)])

    def test_a_downward_pit_is_closed(self):
        self.check_closure(upward=False)

    def test_a_closure_removing_the_nodes_across_the_axis_lifts_the_guard(self):
        crossed = [(0.0, 2.0), (-0.05, 1.2), (0.08, 0.4)]
        pb, _ = pit_problem(pit=crossed)
        drv, out, m = self.setup(pb)
        self.assertTrue(m["axis_crossing"])
        self.assertEqual(drv._stop(m)["reason"], "axis-crossing")
        after = drv._handle_events(m)
        e = self.events(out, "tip-pit")[0]
        self.assertEqual(e["nodes_across_axis_removed"], 1)
        self.assertEqual(after["axis_crossing"], [])
        self.assertIsNone(drv._stop(after))
        # without the closure the run stops on the guard, and nothing else is rebuilt
        pb, _ = pit_problem(pit=crossed)
        drv, out, m = self.setup(pb, tip_pit=False)
        drv._handle_folds = lambda m: self.fail("no merge or opening across the axis")
        drv._handle_trims = lambda m: self.fail("no trim across the axis")
        after = drv._handle_events(m)
        self.assertEqual(pb.rebuilds, [])
        stop = drv._stop(after)
        self.assertEqual((stop["reason"], stop["jet"], stop["nodes"]), ("axis-crossing", "upward",
                                                                         1))
        self.assertEqual((stop["worst"]["chain"], stop["worst"]["node"]), (1, 1))

    def test_no_pit_is_closed_while_the_surface_crosses_the_axis_elsewhere(self):
        # a pit at the upward tip, and a crossing on the downward chain that no closure removes:
        # nothing is rebuilt, and the run stops on the crossing from the state it was found in
        cap = cap_chain(-3.2, upward=False)
        r = cap.r.copy()
        r[1] = -1e-3  # the first node off the downward tip, across the axis: no pit there
        jet, _ = capped_jet(pit=PIT)
        pb = PitProblem(Chain(r, cap.z, cap.ur, cap.uz).reversed(), jet)
        drv, out, m = self.setup(pb)
        self.assertLess(m["tip_folds"]["upward"].score, STOP)
        self.assertEqual(m["tip_folds"]["downward"].score, math.inf)
        self.assertTrue(m["axis_crossing"])
        self.assertEqual({d["chain"] for d in m["axis_crossing"]}, {0})
        self.assertIsNone(drv._pits_across_axis(m, m["axis_crossing"]))
        after = drv._handle_events(m)
        self.assertEqual(pb.rebuilds, [])
        self.assertEqual(self.events(out, "tip-pit"), [])
        stop = drv._stop(after)
        self.assertEqual((stop["reason"], stop["jet"]), ("axis-crossing", "downward"))
        # a crossing beyond the contact of the closing pit is not removed by it either
        crossing = [{"chain": 1, "node": 30, "edge": False, "r": -1e-5, "z": 0.0, "h": 1e-3,
                     "r_over_h": -0.01}]
        self.assertIsNone(drv._pits_across_axis(dict(m, axis_crossing=crossing), crossing))
        crossing[0]["node"] = 1
        self.assertEqual(drv._pits_across_axis(dict(m, axis_crossing=crossing), crossing),
                         ("upward",))

    def test_a_downward_closure_removing_the_nodes_across_the_axis_lifts_the_guard(self):
        # the lower chain runs from the disk edge to the downward tip: its nodes across the axis
        # are counted from the tip when they are matched against the pit's contact
        pb, jet = pit_problem(pit=[(0.0, 2.0), (-0.05, 1.2), (0.08, 0.4)], upward=False)
        drv, out, m = self.setup(pb)
        n = len(m["chains"][0])
        self.assertEqual({(d["chain"], d["node"]) for d in m["axis_crossing"]}, {(0, n - 2)})
        self.assertEqual(drv._pits_across_axis(m, m["axis_crossing"]), ("downward",))
        after = drv._handle_events(m)
        e = self.events(out, "tip-pit")[0]
        self.assertEqual((e["jet"], e["contact"], e["nodes_across_axis_removed"]),
                         ("downward", 2, 1))
        self.assertEqual(after["axis_crossing"], [])
        self.assertIsNone(drv._stop(after))

    def test_crossed_pits_at_both_tips_are_closed_in_one_rebuild(self):
        # both tips hold a pit whose wall crosses the axis: closed one after the other, the first
        # rebuild would mesh the second tip's crossing; both are closed in one rebuild instead
        pb, up, down = two_pit_problem()
        drv, out, m = self.setup(pb)
        self.assertEqual({d["chain"] for d in m["axis_crossing"]}, {0, 1})
        self.assertEqual(drv._pits_across_axis(m, m["axis_crossing"]), ("upward", "downward"))
        after = drv._handle_events(m)
        self.assertEqual(len(pb.rebuilds), 1)
        chains = pb.rebuilds[0]["chains"]
        self.assertGreaterEqual(min(p[0] for c in chains for p in c), 0.0)
        ev = self.events(out, "tip-pit")
        self.assertEqual([(e["jet"], e["pits"], e["closed_with"], e["nodes_across_axis_removed"])
                          for e in ev], [("upward", 1, ["downward"], 1),
                                         ("downward", 2, ["upward"], 1)])
        plans = [plan_pit_closure(c.r, c.z, e["contact"], upward=e["jet"] == "upward",
                                  spacing=local_spacing(c.r, c.z, e["contact"]))
                 for c, e in zip((up, down), ev)]
        self.assertEqual(chains[1], plans[0].chain)
        self.assertEqual(chains[0], plans[1].chain[::-1])
        # one rebuild: the budgets and the transfer error are shared, and the transfer error is
        # the change of the global volume beyond both pits' volumes
        for key in ("before", "after", "transfer_error", "transferred"):
            self.assertEqual(ev[0][key], ev[1][key])
        e = ev[0]
        self.assertAlmostEqual(e["transfer_error"]["volume"],
                               e["after"]["volume"] - e["before"]["volume"]
                               - plans[0].drop_volume - plans[1].drop_volume,
                               delta=1e-2 * plans[1].drop_volume)
        # both polygons set to rest after the rebuild, then one impulsive restart
        self.assertEqual(pb.calls, ["rebuild", "still", "still", "impulsive"])
        np.testing.assert_array_equal(pb.stilled[0], plans[0].drop)
        np.testing.assert_array_equal(pb.stilled[1], plans[1].drop)
        self.assertEqual((drv.state.pits, drv.state.pit_volume),
                         (2, plans[0].drop_volume + plans[1].drop_volume))
        self.assertEqual(after["axis_crossing"], [])
        self.assertIsNone(drv._stop(after))

    def test_a_crossed_pit_is_closed_before_the_pit_of_the_other_tip(self):
        # a pit across the axis at the downward tip, and one off it at the upward tip, which comes
        # first in the order of the jets: the crossed pit is closed first, so that no rebuild
        # meshes its crossing, and the other pit after it
        pb, up, down = two_pit_problem(up_pit=PIT)
        drv, out, m = self.setup(pb)
        self.assertEqual({d["chain"] for d in m["axis_crossing"]}, {0})
        self.assertLess(m["tip_folds"]["upward"].score, STOP)
        after = drv._handle_events(m)
        self.assertEqual(len(pb.rebuilds), 2)
        for rebuild in pb.rebuilds:
            self.assertGreaterEqual(min(p[0] for c in rebuild["chains"] for p in c), 0.0)
        ev = self.events(out, "tip-pit")
        self.assertEqual([e["jet"] for e in ev], ["downward", "upward"])
        self.assertFalse(any("closed_with" in e for e in ev))
        self.assertEqual(pb.calls, ["rebuild", "still", "impulsive"] * 2)
        self.assertIsNone(drv._stop(after))

    def test_crossed_pits_are_closed_together_or_not_at_all(self):
        # room for one closure only: neither is made, nothing is rebuilt, and the run stops on the
        # crossing from this state, the refusals named
        pb, _, _ = two_pit_problem()
        drv, out, m = self.setup(pb, max_pits=1)
        after = drv._handle_events(m)
        self.assertEqual(pb.rebuilds, [])
        self.assertEqual(drv.state.pits, 0)
        self.assertEqual(sorted((e["jet"], e["why"]) for e in self.events(out, "tip-pit-refused")),
                         [("downward", "max_pits"), ("upward", "max_pits")])
        stop = drv._stop(after)
        self.assertEqual((stop["reason"], stop["pit_refused"]),
                         ("axis-crossing", {"upward": "max_pits", "downward": "max_pits"}))

        # the downward closure refused, the upward one planned: neither is made
        pb, _, _ = two_pit_problem()
        drv, out, m = self.setup(pb)
        planned = []
        plan = drv._plan_pit

        def plan_or_refuse(m, jet, f):
            planned.append(jet)
            if jet == "downward":
                return None, "refused for the test", {"contact": 2}
            return plan(m, jet, f)

        drv._plan_pit = plan_or_refuse
        after = drv._handle_events(m)
        drv._handle_events(m)  # the same state: refused again without planning
        self.assertEqual(planned, ["upward", "downward"])
        self.assertEqual(pb.rebuilds, [])
        refused = self.events(out, "tip-pit-refused")
        self.assertEqual([(e["jet"], e["why"]) for e in refused],
                         [("downward", "refused for the test")])
        stop = drv._stop(after)
        self.assertEqual((stop["reason"], stop["pit_refused"]),
                         ("axis-crossing", {"downward": "refused for the test"}))

    def test_without_closures_the_pit_is_left(self):
        pb, _ = pit_problem()
        drv, out, m = self.setup(pb, tip_pit=False)
        self.assertLess(m["pit_score"], STOP)
        self.assertIs(drv._handle_pits(m), m)
        self.assertEqual(pb.rebuilds, [])

    def test_a_region_holding_liquid_is_refused(self):
        class Flooded(PitProblem):
            def velocity_at(self, points):
                pts = np.asarray(points, dtype=float).reshape(-1, 2)
                return np.zeros(len(pts)), np.zeros(len(pts)), True

        jet, _ = capped_jet(pit=PIT)
        pb = Flooded(cap_chain(-3.2, upward=False).reversed(), jet)
        drv, out, m = self.setup(pb)
        # this pit is narrower than SLIVER node spacings: with the default every sample of it
        # lies within the tolerance of the old surface; without it each liquid sample refuses
        drv.SLIVER = 0.0
        planned = []
        close = drv._close_pit
        drv._close_pit = lambda m, jet, f: planned.append(jet) or close(m, jet, f)
        drv._handle_events(m)
        drv._handle_events(m)  # the same state: not planned again
        self.assertEqual(planned, ["upward"])
        self.assertEqual(pb.rebuilds, [])
        refused = self.events(out, "tip-pit-refused")
        self.assertEqual(len(refused), 1)
        e = refused[0]
        self.assertIn("not the pit's gas", e["why"])
        self.assertGreater(e["pit"]["samples_in_liquid_interior"], 0)
        self.assertEqual(e["contact"], 2)
        self.assertIsNone(drv._stop(m))  # left, and the run goes on
        drv.state.step += 1  # a new state: planned again, but recorded once
        drv._handle_events(m)
        self.assertEqual(len(planned), 2)
        self.assertEqual(len(self.events(out, "tip-pit-refused")), 1)
        # with the default tolerance this thin pit's samples all lie next to its old surface
        pb2 = Flooded(cap_chain(-3.2, upward=False).reversed(), jet)
        drv2, out2, m2 = self.setup(pb2)
        drv2._handle_pits(m2)
        self.assertEqual(len(pb2.rebuilds), 1)
        e2 = self.events(out2, "tip-pit")[0]
        self.assertGreater(e2["pit"]["samples_in_liquid"], 0)
        self.assertEqual(e2["pit"]["samples_in_liquid_interior"], 0)

    def test_closures_are_bounded(self):
        pb, _ = pit_problem()
        drv, out, m = self.setup(pb, max_pits=0)
        drv._handle_pits(m)
        self.assertEqual(pb.rebuilds, [])
        self.assertEqual(self.events(out, "tip-pit-refused")[0]["why"], "max_pits")

    def test_the_counts_survive_a_restart(self):
        pb, _ = pit_problem()
        drv, out, m = self.setup(pb)
        drv._handle_events(m)
        drv.state.disk_trims, drv.state.removed_tips_at_disk = 2, 3
        meta = json.loads(json.dumps(asdict(drv.state)))
        drv2, _ = self.driver(pb, r_cut=0.02)
        drv2.restore(meta)
        self.assertEqual((drv2.state.pits, drv2.state.pit_volume, drv2.state.pit_gas_volume,
                          drv2.state.disk_trims, drv2.state.removed_tips_at_disk),
                         (1, drv.state.pit_volume, drv.state.pit_gas_volume, 2, 3))
        self.assertGreater(drv2.state.pit_gas_volume, 0.0)


class MeshNode:
    """A node of a fake mesh: its position and its velocity ``(u_r, u_z)``."""

    def __init__(self, xy):
        self.xy, self.v = (float(xy[0]), float(xy[1])), [0.0, 0.0]

    def x(self, i):
        return self.xy[i]

    def value(self, i):
        return self.v[i]

    def set_value(self, i, value):
        self.v[i] = float(value)


class FakeBulk:
    """The liquid mesh of a fake problem: nodes and the nodes of each named boundary."""

    def __init__(self, nodes, boundaries):
        self._nodes, self._boundaries = nodes, boundaries

    def get_nodal_field_indices(self):
        return {"velocity_x": 0, "velocity_y": 1}

    def nodes(self):
        return list(self._nodes)

    def boundary_nodes(self, name):
        return list(self._boundaries.get(name, ()))


@unittest.skipIf(pyoomph is None, "pyoomph is not installed")
class PitStillingTests(EventHarness):
    """The new liquid of a closed pit set to rest by the problem's own methods
    (:class:`~gravity_collapse.problem.DiskCavityProblem`), on a fake mesh whose rebuild places
    nodes on the axis between the old and the new tip, at the new tip, on the cap, inside the pit
    polygon and in the old liquid (:func:`pit_mesh_nodes`), each with the axial velocity the
    transfer gives it."""

    def test_the_new_liquid_on_the_axis_and_the_cap_starts_at_rest(self):
        from gravity_collapse.problem import DiskCavityProblem

        jet, _ = capped_jet(pit=PIT)
        spacing = local_spacing(jet.r, jet.z, 2)
        plan = plan_pit_closure(jet.r, jet.z, 2, upward=True, spacing=spacing)
        layout = pit_mesh_nodes(plan, spacing)

        class MeshPitProblem(PitProblem):
            still_liquid_in = DiskCavityProblem.still_liquid_in
            still_pit_liquid = DiskCavityProblem.still_pit_liquid

            def force_remesh(self, interpolator=None):
                super().force_remesh(interpolator)
                nodes = [MeshNode(q) for _, q, _, _, _ in layout]
                for n in nodes:
                    n.v = [0.0, 7.0]  # the transferred axial velocity
                self.bulk = FakeBulk(nodes, {
                    "axis": [n for n, (_, _, a, _, _) in zip(nodes, layout) if a],
                    "interface": [n for n, (_, _, _, b, _) in zip(nodes, layout) if b]})

            def get_mesh(self, name):
                return self.bulk

            def assign_initial_values_impulsive(self, dt):
                # the history the impulsive restart copies: the velocities at this moment
                self.history = [tuple(n.v) for n in self.bulk.nodes()]
                super().assign_initial_values_impulsive(dt)

        pb = MeshPitProblem(cap_chain(-3.2, upward=False).reversed(), jet, liquid_side="upper")
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5)
        drv._handle_events(drv.measure())
        e = self.events(out, "tip-pit")[0]
        self.assertEqual(e["contact"], 2)
        self.assertEqual(pb.rebuilds[0]["chains"][1], plan.chain)
        new = {name: flag for name, _, _, _, flag in layout}
        history = dict(zip(new, pb.history))
        # the new liquid, on the axis and the cap included, at rest in the history; the old liquid
        # keeps its velocity
        self.assertEqual({k for k, u in history.items() if u == (0.0, 0.0)},
                         {k for k, flag in new.items() if flag})
        self.assertTrue(all(u == (0.0, 7.0) for k, u in history.items() if not new[k]))
        self.assertEqual(e["stilled_nodes"], sum(new.values()))


class AxisGuardTests(EventHarness):
    CROSSING =[{"chain": 1, "node": 3, "r": -1e-4, "z": -2.0, "h": 1e-3, "r_over_h": -0.1}]

    def test_the_guard_stops_in_either_phase(self):
        drv, _ = self.driver(r_cut=0.02)
        m = {"axis_crossing": self.CROSSING, "z_tipd": math.nan, "z_disk": -5.4,
             "fold_score": math.inf, "r_n": 0.5}
        self.assertEqual(drv._stop(m)["reason"], "axis-crossing")
        drv.state.phase = "pre"
        drv.pb = SimpleNamespace(gas=None)
        stop = drv._stop(m)
        self.assertEqual((stop["reason"], stop["jet"]), ("axis-crossing", None))
        self.assertIsNone(drv._stop(dict(m, axis_crossing=[])))

    def test_measured_before_the_cut_too(self):
        # the pre-cut chain (disk edge to the far surface), its narrowest node across the axis
        z = np.linspace(-5.0, -1.0, 401)
        r = 1e-3 + 4.0 * (z + 3.0) ** 2
        r[200] = -1e-3  # five hundredths of the local element length (0.02)
        c = Chain(r, z, np.zeros(401), np.zeros(401))
        pb = SimpleNamespace(
            chains=lambda: [c], time=lambda: 0.0, internal_time=lambda: 0.0, time_offset=0.0,
            observables=lambda: {"volume": 1.0, "kinetic_energy": 0.0, "momentum_z": 0.0,
                                 "potential_energy": 0.0, "dissipation": 0.0, "area": 0.0},
            phys=SimpleNamespace(disk_height=lambda t: -5.0, surface_tension=0.0, weber=None),
            mesh_settings=SimpleNamespace(h_interface=0.025), remesh_count=0)
        drv, _ = self.driver(pb, r_cut=0.02)
        drv.state.phase = "pre"
        m = drv.measure()
        self.assertEqual([(d["chain"], d["node"]) for d in m["axis_crossing"] if not d["edge"]],
                         [(0, 200)])
        self.assertLess(m["axis_margin"], -0.01)
        self.assertEqual(drv._stop(m)["reason"], "axis-crossing")
        r[200] = 1e-3
        self.assertEqual(drv.measure()["axis_crossing"], [])

    def test_the_stop_names_the_worst_crossing(self):
        drv, _ = self.driver(r_cut=0.02)
        worse = dict(self.CROSSING[0], chain=0, node=40, r_over_h=-0.3, edge=True)
        m = {"axis_crossing": [worse, self.CROSSING[0]], "z_tipd": math.nan, "z_disk": -5.4,
             "fold_score": math.inf}
        stop = drv._stop(m)
        self.assertEqual((stop["worst"], stop["jet"], stop["nodes"], stop["edges"]),
                         (worse, "downward", 1, 1))

    def test_the_run_stops_on_it_and_keeps_its_state(self):
        drv, out = self.driver(r_cut=0.02, max_steps=10)
        drv.pb = SimpleNamespace(remesh_count=0, time_offset=0.0)
        drv.measure = lambda: {"h_focus": 5e-5, "fold_score": math.inf, "fold": None,
                               "z_tipd": -3.0, "z_disk": -5.4, "time": 0.0, "ell": 1.0,
                               "chains": [], "axis_crossing": self.CROSSING}
        drv._write_row = lambda *a, **k: None
        drv._snapshot = lambda *a, **k: None
        drv._maybe_snapshot = lambda *a, **k: None
        saved = []
        drv.save_state = lambda label="state": saved.append(label)
        result = drv.run()
        self.assertEqual(result["stop"]["reason"], "axis-crossing")
        self.assertEqual((result["tip_pits"], result["pit_volume"],
                          result["pit_gas_volume_sampled"]), (0, 0.0, 0.0))
        self.assertEqual(saved, ["final"])
        self.assertEqual(self.events(out, "stop")[0]["reason"], "axis-crossing")

    def test_a_due_cut_is_not_made_while_the_surface_crosses_the_axis(self):
        # a pre-cut state (a restart, say) with the cut due and a crossing away from the neck:
        # the run stops on the crossing from the measured state, without cutting or rebuilding
        drv, out = self.driver(r_cut=0.02, max_steps=10)
        drv.state.phase = "pre"
        drv.pb = SimpleNamespace(remesh_count=0, time_offset=0.0, gas=None)
        drv.measure = lambda: {"h_focus": 5e-5, "fold_score": math.inf, "fold": None,
                               "z_tipd": math.nan, "z_disk": -5.4, "time": 0.0, "ell": 1.0,
                               "r_n": 0.01, "chains": [], "axis_crossing": self.CROSSING}
        drv._write_row = lambda *a, **k: None
        drv._snapshot = lambda *a, **k: None
        drv._maybe_snapshot = lambda *a, **k: None
        cuts = []
        drv._cut = lambda m: cuts.append(m) or m
        saved = []
        drv.save_state = lambda label="state": saved.append(label)
        result = drv.run()
        self.assertEqual(result["stop"]["reason"], "axis-crossing")
        self.assertEqual((cuts, saved, drv.state.phase), ([], ["final"], "pre"))
        # without the crossing the same state is cut
        class Cut(Exception):
            pass

        def cut(m):
            raise Cut

        drv2, _ = self.driver(r_cut=0.02, max_steps=10)
        drv2.state.phase = "pre"
        drv2.pb = SimpleNamespace(remesh_count=0, time_offset=0.0, gas=None)
        drv2.measure = lambda: {"h_focus": 5e-5, "fold_score": math.inf, "fold": None,
                                "z_tipd": math.nan, "z_disk": -5.4, "time": 0.0, "ell": 1.0,
                                "r_n": 0.01, "chains": [], "axis_crossing": []}
        drv2._write_row = lambda *a, **k: None
        drv2._maybe_snapshot = lambda *a, **k: None
        drv2._cut = cut
        with self.assertRaises(Cut):
            drv2.run()

    def test_invalid_tolerances_are_refused(self):
        for bad in (-0.01, math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "axis_tolerance"):
                DriverSettings(axis_tolerance=bad)


# ----------------------------------------------------------------------------- the disk


def disk_problem(z_b=-4.35, length=0.6, R=0.02, uz=0.0, **kw):
    """A downward jet of radius ``R`` with a rounded tip ``length`` below its base at ``z_b``, the
    disk of the fake problem at ``z = -5``, the surface moving at ``uz``."""
    jet, base = capped_jet(R=R, h=1e-3, length=length, z_b=z_b, upward=False)
    jet = Chain(jet.r, jet.z, jet.ur, np.full(len(jet), uz))
    return FakeJetProblem(jet.reversed(), cap_chain(-1.0, upward=True), liquid_side="lower",
                          **kw), jet


class DiskContactTests(EventHarness):
    def setup(self, pb, **settings):
        settings.setdefault("trim_length", 0.0)  # the disk rule alone
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5, **settings)
        return drv, out, drv.measure()

    def test_settings(self):
        self.assertEqual(DriverSettings().disk_contact, "stop")
        with self.assertRaisesRegex(ValueError, "disk_contact"):
            DriverSettings(disk_contact="bounce")
        with self.assertRaisesRegex(ValueError, "disk_clearance"):
            DriverSettings(disk_contact="trim", disk_clearance=0.02)
        with self.assertRaisesRegex(ValueError, "disk_clearance_bases"):
            DriverSettings(disk_clearance_bases=-1.0)
        self.assertEqual(DriverSettings(disk_clearance=0.01).disk_clearance, 0.01)  # "stop"
        # the disk rule is a trim: without trimming it is refused rather than left inactive
        with self.assertRaisesRegex(ValueError, "tip_trim"):
            DriverSettings(disk_contact="trim", tip_trim=False)
        self.assertFalse(DriverSettings(tip_trim=False).tip_trim)  # "stop"

    def test_the_clearance(self):
        drv, _ = self.driver(r_cut=0.02, disk_contact="trim")
        self.assertEqual(drv._disk_clearance({"r_jd": 0.03}), 0.1)
        self.assertAlmostEqual(drv._disk_clearance({"r_jd": 0.08}), 0.16, delta=1e-15)
        self.assertEqual(drv._disk_clearance({"r_jd": math.nan}), 0.1)
        self.assertEqual(drv._disk_clearance({}), 0.1)
        drv2, _ = self.driver(r_cut=0.02, disk_contact="trim", disk_clearance=0.2,
                              disk_clearance_bases=4.0)
        self.assertAlmostEqual(drv2._disk_clearance({"r_jd": 0.08}), 0.32, delta=1e-15)
        self.assertEqual(drv2._disk_clearance({"r_jd": 0.03}), 0.2)

    def test_a_downward_tip_near_the_disk_is_trimmed_clear_of_it(self):
        pb, jet = disk_problem()
        drv, out, m = self.setup(pb, disk_contact="trim")
        self.assertAlmostEqual(m["z_tipd"], -4.95, delta=1e-12)
        clearance = drv._disk_clearance(m)
        self.assertEqual(clearance, 0.1)
        old = pb.chains()
        after = drv._handle_events(m)
        e = self.events(out, "tip-trim")[0]
        self.assertEqual((e["jet"], e["trigger"], e["cap_rule"]), ("downward", "disk", "radius"))
        self.assertEqual((e["disk_clearance"], e["z_disk"]), (0.1, -5.0))
        self.assertAlmostEqual(e["disk_gap"], 0.05, delta=1e-12)
        # the cut: the first node from the tip at least the clearance plus r_trim above the disk
        # where the jet is r_trim wide; the new tip at least the clearance above the disk
        down = old[0].reversed()
        k = int(np.flatnonzero(down.z == e["z_cut_node"])[0])
        self.assertGreaterEqual(down.z[k] + 5.0, clearance + e["r_trim"])
        self.assertTrue(np.all((down.z[1:k] + 5.0 < clearance + e["r_trim"])
                               | (down.r[1:k] < e["r_trim"])))
        self.assertGreaterEqual(down.r[k], e["r_trim"])
        self.assertGreaterEqual(after["z_tipd"] + 5.0, clearance - 1e-12)
        self.assertGreater(e["cut_height"], e["clearance"])  # the base clearance still holds
        # the downward jet's counts, its removed tip kept for the free flight; the upward chain
        # and the jet base unchanged
        st = drv.state
        self.assertEqual((st.trims_up, st.trims_down, st.disk_trims), (0, 1, 1))
        self.assertEqual(e["removed_tip"]["z_tip"], m["z_tipd"])
        self.assertEqual(pb.rebuilds[0]["chains"][1],
                         list(zip(map(float, old[1].r), map(float, old[1].z))))
        self.assertAlmostEqual(after["z_bd"], m["z_bd"], delta=1e-12)
        # clear of the disk now: no further trim
        drv._handle_events(after)
        self.assertEqual(len(pb.rebuilds), 1)
        self.assertIsNone(drv._stop(after))

    def test_only_trims_at_the_disk_are_counted_as_such(self):
        # a long thin downward jet far from the disk, trimmed by the length rule
        pb, _ = downward_problem(LONG_JET)
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5, disk_contact="trim")
        m = drv.measure()
        self.assertGreater(m["z_tipd"] - m["z_disk"], drv._disk_clearance(m))
        drv._handle_events(m)
        e = self.events(out, "tip-trim")[0]
        self.assertEqual((e["jet"], e["trigger"], e["disk_trims"]), ("downward", "length", 0))
        self.assertEqual((drv.state.trims_down, drv.state.disk_trims), (1, 0))

    def test_with_the_default_the_jet_is_not_trimmed_and_the_run_stops_at_the_disk(self):
        pb, _ = disk_problem()
        drv, out, m = self.setup(pb)
        drv._handle_events(m)
        self.assertEqual(pb.rebuilds, [])
        self.assertIsNone(drv._stop(m))  # 0.05 above the disk
        pb, _ = disk_problem(length=0.64)  # 0.01 above the disk
        drv, out, m = self.setup(pb)
        stop = drv._stop(drv._handle_events(m))
        self.assertEqual((stop["reason"], stop["leading"]), ("downward-jet-at-disk", "jet"))

    def test_the_upward_jet_is_never_trimmed_at_the_disk(self):
        drv, _ = self.driver(r_cut=0.02, disk_contact="trim", trim_length=0.0)
        up, base = capped_jet(z_b=-5.5, length=0.45)  # an upward tip 0.05 below the disk height
        cand = {"jet": "upward", "chain": up, "base_index": base, "r_b": 0.01, "z_b": -5.5,
                "neck": None}
        self.assertIsNone(drv._trim_due({"h_focus": 5e-4, "z_disk": -5.0}, cand))
        self.assertEqual(drv._trim_due({"h_focus": 5e-4, "z_disk": -5.0},
                                       dict(cand, jet="downward"))["trigger"], "disk")

    def test_a_removed_tip_reaching_the_disk_is_recorded_not_a_stop(self):
        pb, _ = disk_problem(uz=-60.0)
        drv, out, m = self.setup(pb, disk_contact="trim")
        after = drv._handle_events(m)
        self.assertEqual(len(drv.state.removed_downward_tips), 1)
        drv._tau = lambda: 0.0005  # still above the disk: -4.95 - 0.03
        m2 = drv._handle_events(drv.measure())
        self.assertEqual(self.events(out, "removed-tip-at-disk"), [])
        self.assertIsNone(drv._stop(m2))
        drv._tau = lambda: 0.001  # -4.95 - 0.06 - 1e-7: at the disk
        m3 = drv.measure()
        self.assertLess(m3["z_tipd_ballistic"], -5.0)
        m3 = drv._handle_events(m3)
        ev = self.events(out, "removed-tip-at-disk")
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["removed_tip"], [0.0, m["z_tipd"], -60.0])
        self.assertAlmostEqual(ev[0]["gap"], -0.01 - 0.1 * 0.001**2, delta=1e-12)
        self.assertEqual(drv.state.removed_downward_tips, [])
        self.assertEqual(drv.state.removed_tips_at_disk, 1)
        self.assertTrue(math.isnan(m3["z_tipd_ballistic"]))
        self.assertIsNone(drv._stop(m3))
        # recorded once
        drv._handle_events(drv.measure())
        self.assertEqual(len(self.events(out, "removed-tip-at-disk")), 1)
        # with the default the same removed tip stops the run
        pb, _ = disk_problem(uz=-60.0)
        drv, out, m = self.setup(pb)
        drv.state.removed_downward_tips = [[0.0, m["z_tipd"], -60.0]]
        drv._tau = lambda: 0.001
        stop = drv._stop(drv._handle_events(drv.measure()))
        self.assertEqual((stop["reason"], stop["leading"]), ("downward-jet-at-disk",
                                                             "removed-tip"))

    def test_a_refused_disk_trim_still_stops_the_run_at_the_disk(self):
        # a jet narrower than the trim radius (the post-pinch floor, 0.005) everywhere
        pb, _ = disk_problem(R=0.004, length=0.64)
        drv, out, m = self.setup(pb, disk_contact="trim")
        after = drv._handle_events(m)
        self.assertEqual(pb.rebuilds, [])
        deferred = self.events(out, "trim-deferred")
        self.assertEqual((deferred[0]["trigger"], deferred[0]["jet"]), ("disk", "downward"))
        self.assertIn("nowhere as wide", deferred[0]["why"])
        stop = drv._stop(after)
        self.assertEqual((stop["reason"], stop["leading"], stop["disk_contact"]),
                         ("downward-jet-at-disk", "jet", "trim"))
        # further from the disk than the stop distance: deferred, and the run continues
        pb, _ = disk_problem(R=0.004, length=0.6)
        drv, out, m = self.setup(pb, disk_contact="trim")
        self.assertIsNone(drv._stop(drv._handle_events(m)))

    def test_with_trim_every_removed_tip_reaches_the_disk_across_restarts(self):
        # three removed tips, each behind the one before it and no faster: the first leads them all
        # the way down, so the stop at the disk keeps it alone, but with "trim" each reaches the
        # disk in turn and is recorded; the jet itself stays clear of the disk (0.35 above it)
        tips = [[0.0, -4.95, -60.0], [1e-4, -4.90, -60.0], [2e-4, -4.85, -59.0]]
        pb, _ = disk_problem(length=0.3, uz=-60.0)
        drv, out, m = self.setup(pb, disk_contact="trim")
        for tau, z, u in tips:
            rec = drv._record_removed_tip({"tau": tau, "z_tipd": z, "uz_tipd": u})
            self.assertTrue(rec["kept"])
        self.assertEqual(drv.state.removed_downward_tips, tips)
        self.assertEqual(rec["removed_tips_kept"], 3)
        self.assertEqual(drv._removed_tip_height(5e-4)[1], tips[0])  # the lowest is the first's
        # each from a state written and restored: the first reaches the disk by 0.001, the second
        # by 0.002, the third by 0.003
        arrivals = []
        for k, tau in enumerate((0.001, 0.002, 0.003)):
            meta = json.loads(json.dumps(asdict(drv.state)))
            drv, out, _ = self.setup(pb, disk_contact="trim")
            drv.restore(meta)
            self.assertEqual(drv.state.removed_downward_tips, tips[k:])
            drv._tau = lambda tau=tau: tau
            m = drv._handle_events(drv.measure())
            self.assertEqual(pb.rebuilds, [])
            ev = self.events(out, "removed-tip-at-disk")
            self.assertEqual(len(ev), 1)
            self.assertLessEqual(ev[0]["gap"], 0.0)
            arrivals.append(ev[0]["removed_tip"])
            self.assertEqual(drv.state.removed_tips_at_disk, k + 1)
            self.assertIsNone(drv._stop(m))
        self.assertEqual(arrivals, tips)
        self.assertEqual(drv.state.removed_downward_tips, [])
        # with the default the same records keep the leading tip only
        drv, _, _ = self.setup(pb)
        for tau, z, u in tips:
            drv._record_removed_tip({"tau": tau, "z_tipd": z, "uz_tipd": u})
        self.assertEqual(drv.state.removed_downward_tips, tips[:1])

    def test_the_rows_count_the_disk_events(self):
        pb, _ = disk_problem(uz=-60.0)
        drv, out, m = self.setup(pb, disk_contact="trim")
        drv._handle_events(m)
        drv._tau = lambda: 0.001
        m3 = drv._handle_events(drv.measure())
        drv._write_row(m3, 1e-6, 0.0)
        lines = (out / "collapse.txt").read_text().splitlines()
        rec = dict(zip(lines[0][2:].split("\t"), lines[-1].split("\t")))
        self.assertEqual((rec["disk_trims"], rec["removed_tips_at_disk"], rec["trims_down"]),
                         ("1", "1", "1"))
        self.assertGreater(float(rec["axis_margin"]), 0.0)


if __name__ == "__main__":
    unittest.main()
