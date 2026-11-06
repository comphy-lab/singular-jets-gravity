"""Software tests of the driver's liquid-side events (no pyoomph solve needed).

The trim of a jet replacing the jet-neck stop: its radius, base clearance and stop limit, the cut
where the jet is as wide as the trim radius, the length rule and the cut at the neck; the tip
records after a trim and the stop at the disk with the removed downward tips in free flight. The
opening of a thin liquid sheet in place of a refused merge, with its refusals, on either chain;
no trim after a refused fold. The gas pressure, switched off at the cut, stays off through trims
and openings and on a restart from a state written after them. The real event paths run on
a fake problem whose liquid is the region a polygon closes below (or above) each jet, so that the
pending chains, the deleted volumes and the refusals can be checked against exact geometry.
"""

import json
import math
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import PchipInterpolator

from gravity_collapse.driver import CollapseDriver, DriverSettings
from gravity_collapse.gas import GAS_COLUMNS, CavityGas
from gravity_collapse.geometry import Chain, find_jet_neck
from gravity_collapse.liquidevents import (plan_opening, plan_trim, polyline_distance,
                                           revolved_volume, trim_cut_index)
from gravity_collapse.selfcontact import inside_loop

from testCases.test_liquidevents import CRUMPLE, CRUMPLE_FOLD, rectangle, tongue


class EventHarness(unittest.TestCase):
    def driver(self, pb=None, **settings):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        drv = CollapseDriver(pb if pb is not None else SimpleNamespace(),
                             DriverSettings(**settings), Path(tmp.name))
        self.addCleanup(drv._rows.close)
        self.addCleanup(drv._events.close)
        drv.state.phase, drv.state.t_cut = "post", 0.0
        drv._t = lambda: 0.0
        drv._set_focus = lambda size, m: None
        return drv, Path(tmp.name)

    def events(self, out, kind=None):
        ev = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
        return [e for e in ev if kind is None or e["event"] == kind]

    def opening(self, pb, i, j, **settings):
        """A driver on ``pb`` and its measurement, with a closing fold between nodes ``i < j`` of
        the upper chain."""
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5, **settings)
        m = drv.measure()
        c = m["chains"][1]
        m.update(fold=(1, i, j), fold_score=0.5, fold_gap=float(np.hypot(c.r[i] - c.r[j],
                                                                         c.z[i] - c.z[j])))
        return drv, out, m


# ----------------------------------------------------------------------------- geometry


def jet_chain(controls, z_b, upward=True, dy=1e-3, outer_to=1.5):
    """A jet chain ordered from its tip on the axis: ``r(y)`` through ``controls`` ``[(y, r)]``
    (``y`` the distance from the base, at ``y = 0``, to the tip, the last control point, where
    ``r = 0``), at node spacing about ``dy``, then a surface rising (falling, for a downward jet)
    quadratically from the base out to ``r = outer_to``. Returns the chain and its base node."""
    y_c, r_c = zip(*controls)
    f = PchipInterpolator(y_c, r_c)
    n = int(round(y_c[-1] / dy))
    y = np.linspace(y_c[-1], 0.0, n + 1)
    r = np.maximum(f(y), 0.0)
    r[0] = 0.0
    x = r_c[0] + np.geomspace(dy, outer_to - r_c[0], 80)
    rr = np.concatenate([r, x])
    yy = np.concatenate([y, 0.2 * (x - r_c[0]) ** 2])
    zz = z_b + (yy if upward else -yy)
    return Chain(rr, zz, np.zeros(len(rr)), np.zeros(len(rr))), n


# a jet with a base of radius 0.04, a stem of radius 0.004 and a drop (head 0.012) beyond a neck
# of radius 0.0015 at 0.55 from the base
DROP_JET = [(0.0, 0.04), (0.02, 0.02), (0.06, 0.008), (0.15, 0.004), (0.5, 0.004),
            (0.55, 0.0015), (0.6, 0.012), (0.63, 0.0)]
# a jet without a drop whose stem (radius 0.004) is 0.5 long, 12.5 base radii
LONG_JET = [(0.0, 0.04), (0.02, 0.02), (0.06, 0.008), (0.15, 0.004), (0.6, 0.004),
            (0.63, 0.0)]


def cap_chain(z_tip, upward):
    """A smooth cap on the axis without a jet base, ordered from its tip outwards."""
    r = np.linspace(0.0, 1.5, 151)
    z = z_tip + (0.1 if upward else -0.1) * r**2
    return Chain(r, z, np.zeros(151), np.zeros(151))


def liquid_polygon(chain_from_tip, upward):
    """The liquid next to a chain ordered from its tip: below it for an upward jet, above it for a
    downward one, closed one unit beyond its outer end and along the axis."""
    P = np.column_stack([chain_from_tip.r, chain_from_tip.z])
    far = P[-1, 1] - 1.0 if upward else P[-1, 1] + 1.0
    return np.vstack([P, [(P[-1, 0], far), (0.0, far), tuple(P[0])]])


class FakeJetProblem:
    """A post-cut problem with two free-surface chains (lower: edge to downward tip; upper: upward
    tip outwards), uniform velocity ``(0, uz)`` in a liquid closed below the upper chain or above
    the lower one (``liquid_side``), and optional gas ``holes``. A rebuild takes the pending
    chains and recloses the liquid; the global volume is that of the liquid polygon."""

    def __init__(self, lower, upper, liquid_side="upper", uz=2.0, holes=()):
        self._chains = [lower, upper]
        self.liquid_side = liquid_side
        self.uz = uz
        self.holes = [np.asarray(h, dtype=float) for h in holes]
        self.phys = SimpleNamespace(disk_height=lambda t: -5.0, surface_tension=0.0, weber=None,
                                    gravity=0.2)
        self.mesh_settings = SimpleNamespace(h_interface=0.025)
        self.remesh_count = 0
        self.time_offset = 0.0
        self.template = SimpleNamespace(pending_chains=None, focus=None, pinched=True)
        self.rebuilds = []
        self.impulsive = []
        self.timestepper = SimpleNamespace(set_num_unsteady_steps_done=lambda k: None)

        class Interpolator:
            def __init__(self, old, new):
                self.bulk_locate_boundaries = set()

        self.mesh_interpolator = Interpolator

    def time(self):
        return 0.0

    def internal_time(self):
        return 0.0

    def chains(self):
        return list(self._chains)

    def liquid(self):
        if self.liquid_side == "upper":
            return liquid_polygon(self._chains[1], upward=True)
        return liquid_polygon(self._chains[0].reversed(), upward=False)

    def velocity_at(self, points):
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        ok = inside_loop(self.liquid(), pts)
        for h in self.holes:
            ok &= ~inside_loop(h, pts)
        ur = np.where(ok, 0.0, np.nan)
        uz = np.where(ok, self.uz, np.nan)
        return ur, uz, bool(ok.all())

    def observables(self):
        volume = revolved_volume(self.liquid())
        return {"volume": volume, "kinetic_energy": 0.5 * self.uz**2 * volume,
                "momentum_z": self.uz * volume, "potential_energy": 0.0, "dissipation": 0.0,
                "area": 0.0}

    def active_mesh_template(self):
        return self.template

    def force_remesh(self, interpolator=None):
        chains = self.template.pending_chains
        self.template.pending_chains = None
        self.rebuilds.append({"chains": chains, "interpolator": interpolator})
        if chains is not None:
            self._chains = [Chain(np.array([p[0] for p in c]), np.array([p[1] for p in c]),
                                  np.zeros(len(c)), np.zeros(len(c))) for c in chains]
        self.remesh_count += 1

    def assign_initial_values_impulsive(self, dt):
        self.impulsive.append(dt)


def upward_problem(controls, z_b=-2.0, **kw):
    upper, base = jet_chain(controls, z_b, upward=True)
    lower = cap_chain(-3.2, upward=False).reversed()  # edge -> downward tip, no jet
    return FakeJetProblem(lower, upper, liquid_side="upper", **kw), base


def downward_problem(controls, z_b=-3.0, **kw):
    jet, base = jet_chain(controls, z_b, upward=False)
    upper = cap_chain(-1.0, upward=True)
    return FakeJetProblem(jet.reversed(), upper, liquid_side="lower", **kw), base


def candidate(r_neck, r_head, r_b, z_neck, z_b, jet="upward"):
    """A jet candidate with a dummy chain (for the handling of a due trim, not its geometry)."""
    chain = Chain(np.zeros(10), np.linspace(0, -1, 10), np.zeros(10), np.zeros(10))
    from gravity_collapse.geometry import JetNeck
    return {"jet": jet, "chain": chain, "base_index": 9, "r_b": r_b, "z_b": z_b,
            "neck": JetNeck(index=4, r_neck=r_neck, z_neck=z_neck, r_head=r_head, head_index=2)}


# ----------------------------------------------------------------------------- trim radius


class TrimRadiusTests(EventHarness):
    def test_each_limit_binds_in_turn(self):
        drv, _ = self.driver(r_cut=2e-3, h_floor=2e-5, post_scale_floor=0.25)
        m = {"h_focus": 5e-5}
        floor = 0.25 * 2e-3
        # the post-pinch floor (the limit of the stop the trim replaces)
        self.assertEqual(drv._trim_radius(m, candidate(1e-4, 1e-3, 5e-4, 0, 0)), floor)
        # a tenth of a large head
        self.assertAlmostEqual(drv._trim_radius(m, candidate(1e-4, 1e-2, 5e-4, 0, 0)), 1e-3)
        # a quarter of a wide base
        self.assertAlmostEqual(drv._trim_radius(m, candidate(1e-4, 1e-3, 8e-3, 0, 0)), 2e-3)
        # four focus elements
        self.assertAlmostEqual(drv._trim_radius({"h_focus": 2e-4}, candidate(1e-4, 1e-3, 5e-4,
                                                                               0, 0)), 8e-4)
        # a jet without a neck has no head term
        cand = dict(candidate(1e-4, 1e-2, 5e-4, 0, 0), neck=None)
        self.assertEqual(drv._trim_radius(m, cand), floor)

    def test_the_trim_radius_covers_the_stop_it_replaces(self):
        for fraction in (0.1, 0.3):
            drv, _ = self.driver(r_cut=2e-3, h_floor=2e-5, trim_head_fraction=fraction)
            for r_head, h in ((1e-3, 2e-5), (2e-2, 2e-5), (1e-4, 1e-3), (1e-2, 5e-5)):
                cand = candidate(1e-5, r_head, math.nan, 0, 0)
                self.assertGreaterEqual(drv._trim_radius({"h_focus": h}, cand),
                                        drv._neck_stop_limit(r_head))
                self.assertEqual(drv._neck_stop_limit(r_head), max(4 * 2e-5, 5e-4, 0.1 * r_head))

    def test_a_head_fraction_below_that_of_the_stop_is_refused(self):
        # with 0.05 a neck of 7e-4 under a head of 1e-2 would lie between the trim radius (5e-4)
        # and the stop limit (1e-3): neither trimmed nor stopped
        with self.assertRaisesRegex(ValueError, "trim_head_fraction"):
            DriverSettings(r_cut=2e-3, trim_head_fraction=0.05)
        self.assertEqual(DriverSettings(trim_head_fraction=0.1).trim_head_fraction, 0.1)


# ----------------------------------------------------------------------------- trim handling


class TrimHandlingTests(EventHarness):
    def setup(self, cands, **settings):
        # the dummy chains of these candidates are no jets: the length rule is left out
        settings.setdefault("trim_length", 0.0)
        drv, out = self.driver(r_cut=2e-3, h_floor=2e-5, **settings)
        calls = []

        def fake_trim(m, cand, due):
            calls.append((cand["jet"], due["trigger"], due["r_trim"]))
            drv.state.trims += 1
            return dict(m, trimmed=True), None, {}

        drv._trim = fake_trim
        drv._jet_candidates = lambda m: [] if m.get("trimmed") else cands
        return drv, out, calls

    def test_a_neck_below_the_trim_radius_is_trimmed_not_stopped(self):
        cand = candidate(3.25e-4, 9.8e-4, 5.1e-4, z_neck=-2.28607, z_b=-2.28649)
        drv, _, calls = self.setup([cand])
        m = drv._handle_events({"h_focus": 5e-5, "fold_score": math.inf, "fold": None})
        self.assertEqual(calls, [("upward", "neck", 5e-4)])
        self.assertTrue(m["trimmed"])
        self.assertIsNone(drv._stop(dict(m, z_tipd=math.nan, z_disk=-5.4)))

    def test_a_neck_above_the_trim_radius_is_left(self):
        drv, _, calls = self.setup([candidate(6e-4, 1.9e-3, 5.1e-4, -2.28, -2.29)])
        m = {"h_focus": 5e-5}
        self.assertIs(drv._handle_trims(m), m)
        self.assertEqual(calls, [])

    def test_trims_are_bounded(self):
        # a neck below the stop limit (5e-4) cannot be trimmed: the run stops
        cand = candidate(3e-4, 9.8e-4, 5.1e-4, z_neck=-2.28, z_b=-2.29)
        drv, _, calls = self.setup([cand], max_trims=0)
        m = drv._handle_trims({"h_focus": 5e-5})
        self.assertEqual(calls, [])
        self.assertEqual(m["trim_refused"]["why"], "max_trims")

    def test_without_trimming_nothing_is_trimmed_and_the_stop_is_kept(self):
        cand = candidate(3.25e-4, 9.8e-4, 5.1e-4, z_neck=-2.28607, z_b=-2.28649)
        drv, _, calls = self.setup([cand], tip_trim=False)
        m = drv._handle_events({"h_focus": 5e-5, "fold_score": math.inf, "fold": None})
        self.assertEqual(calls, [])
        stop = drv._stop(dict(m, z_tipd=math.nan, z_disk=-5.4))
        self.assertEqual(stop["reason"], "jet-neck-approach")
        self.assertNotIn("trim_refused", stop)

    def test_a_restarted_run_with_a_neck_already_due_trims_before_its_first_step(self):
        cand = candidate(3.25e-4, 9.8e-4, 5.1e-4, z_neck=-2.28607, z_b=-2.28649)
        drv, out, calls = self.setup([cand], max_steps=10)
        drv.pb = SimpleNamespace(remesh_count=0, time_offset=0.0)
        # the trimmed state ends the run at once (its downward jet at the disk)
        drv.measure = lambda: {"h_focus": 5e-5, "fold_score": math.inf, "fold": None,
                               "z_tipd": -5.39, "z_disk": -5.4, "time": 0.0, "ell": 1.0,
                               "chains": []}
        drv._write_row = lambda *a, **k: None
        drv._snapshot = lambda *a, **k: None
        drv._maybe_snapshot = lambda *a, **k: None
        drv.save_state = lambda *a, **k: None
        result = drv.run()
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["stop"]["reason"], "downward-jet-at-disk")
        self.assertEqual(result["tip_trims"], 1)

    def test_no_trim_follows_a_refused_fold(self):
        cand = candidate(3.25e-4, 9.8e-4, 5.1e-4, z_neck=-2.2, z_b=-2.3)
        drv, out, calls = self.setup([cand])
        # the fold is refused: the run stops on it, from the state the step reached
        drv._merge = lambda m: drv._refuse_fold(m, "liquid sheet; the lobe crosses itself")
        m = {"h_focus": 5e-5, "fold_score": 0.5, "fold": (0, 1, 2), "fold_gap": 1e-6,
             "fold_r": 0.0, "fold_z": 0.0}
        after = drv._handle_events(m)
        self.assertEqual(calls, [])
        self.assertEqual(drv.state.trims, 0)
        self.assertEqual([e["event"] for e in self.events(out)], ["fold-refused"])
        stop = drv._stop(dict(after, z_tipd=math.nan, z_disk=-5.4))
        self.assertEqual(stop["reason"], "self-contact-approach")
        # without a closing fold the same neck is trimmed
        drv._handle_events(dict(m, fold_score=math.inf, fold=None))
        self.assertEqual(len(calls), 1)

    def test_a_deferred_trim_is_not_planned_again_at_the_same_state(self):
        drv, out = self.driver(r_cut=2e-3, h_floor=2e-5)
        cand = clearance_candidate(8e-4)  # deferred: its cuts lie within the base clearance
        drv._jet_candidates = lambda m: [cand]
        drv.pb = SimpleNamespace(remesh_count=5)
        planned = []
        trim = drv._trim
        drv._trim = lambda m, c, d: planned.append(d["trigger"]) or trim(m, c, d)
        m = {"h_focus": 5e-5, "fold_score": math.inf, "fold": None}
        # after a step, and again before the next one (the same state): planned once
        drv._handle_events(m)
        drv._handle_events(m)
        self.assertEqual(planned, ["neck"])
        # a rebuild, or a step, changes the state: planned again
        drv.pb.remesh_count += 1
        drv._handle_events(m)
        drv.state.step += 1
        drv._handle_events(m)
        self.assertEqual(len(planned), 3)
        self.assertEqual(len(self.events(out, "trim-deferred")), 1)


def clearance_candidate(r_neck):
    """The jet of the stop-limit check: r_cut 2e-3, a base of radius 4e-3 at z = -2.3, a neck of
    radius ``r_neck`` 1e-3 above it (a quarter of the base radius, inside the clearance of 2e-3)
    and a head of radius 2.5e-3 beyond it."""
    controls = [(0.0, 4e-3), (1e-3, r_neck), (3.5e-3, 2.5e-3), (6e-3, 0.0)]
    chain, base = jet_chain(controls, -2.3, dy=1e-5, outer_to=0.6)
    neck = find_jet_neck(chain, base)
    return {"jet": "upward", "chain": chain, "base_index": base, "r_b": 4e-3, "z_b": -2.3,
            "neck": neck}


class TrimStopLimitTests(EventHarness):
    """A neck inside the base clearance: the run stops only where it would without trimming."""

    def run_case(self, r_neck, **settings):
        drv, out = self.driver(r_cut=2e-3, h_floor=2e-5, **settings)
        cand = clearance_candidate(r_neck)
        self.assertAlmostEqual(cand["neck"].r_neck, r_neck, delta=1e-12)
        self.assertAlmostEqual(cand["neck"].z_neck, -2.299, delta=1e-9)
        drv._jet_candidates = lambda m: [cand]
        m = drv._handle_events({"h_focus": 5e-5, "fold_score": math.inf, "fold": None})
        return drv, out, cand, m, drv._stop(dict(m, z_tipd=math.nan, z_disk=-5.4))

    def test_a_neck_between_the_stop_limit_and_the_trim_radius_is_skipped(self):
        # stop limit max(8e-5, 5e-4, 2.5e-4) = 5e-4 < neck 8e-4 < trim radius 1e-3
        for cap in ("radius", "neck"):
            with self.subTest(trim_cap=cap):
                drv, out, cand, m, stop = self.run_case(8e-4, trim_cap=cap)
                self.assertAlmostEqual(drv._trim_radius({"h_focus": 5e-5}, cand), 1e-3)
                self.assertAlmostEqual(drv._neck_stop_limit(2.5e-3), 5e-4)
                self.assertIsNone(stop)
                self.assertNotIn("trim_refused", m)
                self.assertEqual(drv.state.trims, 0)
                deferred = self.events(out, "trim-deferred")
                self.assertEqual(len(deferred), 1)
                self.assertIn("clearance", deferred[0]["why"])
                # deferred once: the same reason is not recorded again at the next step
                drv._handle_trims({"h_focus": 5e-5})
                self.assertEqual(len(self.events(out, "trim-deferred")), 1)
        # as without trimming
        _, _, _, _, stop = self.run_case(8e-4, tip_trim=False)
        self.assertIsNone(stop)

    def test_a_neck_below_the_stop_limit_that_cannot_be_trimmed_stops_the_run(self):
        drv, out, _, m, stop = self.run_case(3e-4)
        self.assertEqual(stop["reason"], "jet-neck-approach")
        self.assertIn("clearance", stop["trim_refused"])
        refused = self.events(out, "trim-refused")
        self.assertEqual(len(refused), 1)
        self.assertAlmostEqual(refused[0]["clearance"], 2e-3)
        self.assertAlmostEqual(refused[0]["stop_limit"], 5e-4)
        # with the radius cut both cuts were refused: the radius cut for the clearance too
        self.assertIn("clearance", refused[0]["radius_cut_refused"])
        _, _, _, _, stop = self.run_case(3e-4, tip_trim=False)
        self.assertEqual(stop["reason"], "jet-neck-approach")


# ----------------------------------------------------------------------------- real trims


class TrimPathTests(EventHarness):
    """The real trim path on the fake problem: chains written back, volumes and refusals."""

    def trim(self, pb, **settings):
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5, **settings)
        m = drv.measure()
        before = pb.observables()["volume"]
        after = drv._handle_trims(m)
        return drv, out, m, after, before

    def check_trim(self, drv, out, m, pb, before, jet, trigger, cap_rule):
        ev = self.events(out, "tip-trim")
        self.assertEqual(len(ev), 1)
        e = ev[0]
        self.assertEqual((e["jet"], e["trigger"], e["cap_rule"]), (jet, trigger, cap_rule))
        # the deleted volume is the exact polygon volume, accumulated, and the global volume
        # falls by it exactly
        self.assertEqual(drv.state.trims, 1)
        self.assertEqual(drv.state.trimmed_volume, e["drop"]["volume"])
        self.assertAlmostEqual(pb.observables()["volume"] - before, -e["drop"]["volume"],
                               delta=1e-12 * before)
        self.assertAlmostEqual(e["after"]["volume"] - e["before"]["volume"],
                               -e["drop"]["volume"], delta=1e-12 * before)
        # sampled content: every sample in the liquid, moving at u_z = 2
        d = e["drop"]
        self.assertEqual(d["samples_outside"], 0)
        self.assertEqual(d["gas_volume_sampled"], 0.0)
        self.assertAlmostEqual(d["volume_sampled"], d["volume"], delta=0.05 * d["volume"])
        self.assertAlmostEqual(d["momentum_z"], 2.0 * d["volume_sampled"], delta=1e-12)
        self.assertAlmostEqual(d["kinetic_energy"], 2.0 * d["volume_sampled"], delta=1e-12)
        # the jet bases before and after are recorded, and the base is unchanged
        self.assertEqual(e["base_before"], drv._bases(m))
        key = ("r_j", "z_b") if jet == "upward" else ("r_jd", "z_bd")
        for k in key:
            self.assertAlmostEqual(e["base_after"][k], e["base_before"][k], delta=1e-12)
        # the history restarts impulsively after one rebuild through the located interpolator
        self.assertEqual(len(pb.rebuilds), 1)
        self.assertEqual(len(pb.impulsive), 1)
        self.assertTrue(drv.state.restart_bdf1)
        self.assertIn("interface", pb.rebuilds[0]["interpolator"](None, None)
                      .bulk_locate_boundaries)
        return e

    def test_an_upward_drop_is_trimmed_where_the_jet_is_the_trim_radius_wide(self):
        pb, base = upward_problem(DROP_JET)
        old = pb.chains()
        drv, out, m, after, before = self.trim(pb)
        e = self.check_trim(drv, out, m, pb, before, "upward", "neck", "radius")
        chains = pb.rebuilds[0]["chains"]
        # the lower chain is unchanged; the upper starts on the axis at the new tip, r_trim above
        # the cut node, then keeps the old nodes from the cut node outwards
        self.assertEqual(chains[0], list(zip(map(float, old[0].r), map(float, old[0].z))))
        upper = np.asarray(chains[1])
        self.assertEqual(upper[0, 0], 0.0)
        self.assertAlmostEqual(upper[0, 1], e["z_cut_node"] + e["r_trim"], delta=1e-15)
        self.assertAlmostEqual(e["cap_height"], e["r_trim"], delta=1e-15)
        self.assertGreaterEqual(e["r_cut_node"], e["r_trim"])
        self.assertGreaterEqual(e["cap_height"], 4 * m["h_focus"])  # trim_elements focus elements
        k = int(np.flatnonzero(old[1].z == e["z_cut_node"])[0])
        kept = np.column_stack([old[1].r[k:], old[1].z[k:]])
        np.testing.assert_array_equal(upper[-len(kept):], kept)
        # the whole drop and the stem below the neck went: the cut lies on the flank, outside the
        # clearance (half the base radius above the base)
        self.assertGreater(e["cut_height"], e["clearance"])
        self.assertLess(e["cut_height"], 0.15)
        self.assertGreater(e["z_neck"], e["z_cut_node"])
        self.assertAlmostEqual(e["drop"]["volume"], revolved_volume(
            np.vstack([np.column_stack([old[1].r[:k + 1], old[1].z[:k + 1]]),
                       upper[:len(upper) - len(kept)][::-1], [(0.0, old[1].z[0])]])),
            delta=1e-14)

    def test_a_downward_jet_keeps_the_orientation_of_its_chain(self):
        pb, base = downward_problem(DROP_JET)
        old = pb.chains()
        drv, out, m, after, before = self.trim(pb)
        e = self.check_trim(drv, out, m, pb, before, "downward", "neck", "radius")
        chains = pb.rebuilds[0]["chains"]
        lower = np.asarray(chains[0])
        # edge -> tip: the first node is the old edge end, the last the new tip on the axis,
        # r_trim below the cut node
        np.testing.assert_array_equal(lower[0], (old[0].r[0], old[0].z[0]))
        self.assertEqual(lower[-1, 0], 0.0)
        self.assertAlmostEqual(lower[-1, 1], e["z_cut_node"] - e["r_trim"], delta=1e-15)
        self.assertTrue(np.all(np.diff(lower[-20:, 0]) < 0))  # approaching the axis
        self.assertEqual(chains[1], list(zip(map(float, old[1].r), map(float, old[1].z))))

    def test_a_long_thin_jet_is_trimmed_by_the_length_rule(self):
        pb, _ = upward_problem(LONG_JET)
        drv, out, m, after, before = self.trim(pb)
        e = self.check_trim(drv, out, m, pb, before, "upward", "length", "radius")
        self.assertGreater(e["segment_length"], 10 * e["r_base"])
        self.assertNotIn("r_neck", e)
        # the trimmed jet is no longer due
        self.assertIsNone(drv._trim_due(after, drv._jet_candidates(after)[0]))

    def test_without_the_length_rule_a_long_jet_is_left(self):
        pb, _ = upward_problem(LONG_JET)
        drv, out, m, after, before = self.trim(pb, trim_length=0.0)
        self.assertEqual(self.events(out, "tip-trim"), [])
        self.assertIs(after, m)

    def test_the_neck_rule_cuts_at_the_neck_node(self):
        pb, _ = upward_problem(DROP_JET)
        drv, out, m, after, before = self.trim(pb, trim_cap="neck")
        e = self.check_trim(drv, out, m, pb, before, "upward", "neck", "neck")
        self.assertEqual(e["z_cut_node"], e["z_neck"])
        self.assertAlmostEqual(e["cap_height"], e["r_neck"], delta=1e-15)
        self.assertEqual(e["r_cut_node"], e["r_neck"])

    def test_a_radius_cap_leaving_the_liquid_falls_back_to_the_neck(self):
        pb, _ = upward_problem(DROP_JET)
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5)
        m = drv.measure()
        cand = drv._jet_candidates(m)[0]
        due = drv._trim_due(m, cand)
        c = cand["chain"]
        k = trim_cut_index(c.r, cand["neck"].index, cand["base_index"], due["r_trim"])
        plan = plan_trim(c.r, c.z, k, upward=True, spacing=1e-3, cap_radius=due["r_trim"])
        # gas around the middle of the radius cap, clear of the old surface
        p = plan.cap[len(plan.cap) // 2]
        self.assertGreater(polyline_distance([p], np.column_stack([c.r, c.z]))[0], 1e-3)
        pb.holes = [rectangle(p[0] - 3e-4, p[0] + 3e-4, p[1] - 3e-4, p[1] + 3e-4)]
        drv._handle_trims(m)
        e = self.events(out, "tip-trim")[0]
        self.assertEqual(e["cap_rule"], "neck")
        self.assertEqual(e["radius_cut_refused"], "the cap leaves the liquid")
        self.assertEqual(e["z_cut_node"], e["z_neck"])

    def test_a_cap_leaving_the_liquid_is_refused(self):
        pb, _ = upward_problem(DROP_JET)
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5, trim_cap="neck")
        m = drv.measure()
        jn = drv._jet_candidates(m)[0]["neck"]
        # gas inside the jet just above the neck, where the cap of the neck radius goes
        pb.holes = [rectangle(2e-4, 1.2e-3, jn.z_neck + 3e-4, jn.z_neck + 1.2e-3)]
        out_m = drv._handle_trims(m)
        self.assertEqual(drv.state.trims, 0)
        rec = self.events(out, "trim-refused") or self.events(out, "trim-deferred")
        self.assertEqual(rec[0]["why"], "the cap leaves the liquid")
        # the neck (1.5e-3) is below the stop limit (the floor, 5e-3): the run stops
        self.assertEqual(drv._stop(dict(out_m, z_tipd=math.nan, z_disk=-5.4))["reason"],
                         "jet-neck-approach")

    def test_a_deleted_region_not_liquid_throughout_is_refused(self):
        pb, _ = upward_problem(DROP_JET)
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5, trim_cap="neck")
        m = drv.measure()
        jn = drv._jet_candidates(m)[0]["neck"]
        # a gas bubble inside the drop's head, clear of its surface
        z_head = jn.z_neck + 0.05
        pb.holes = [rectangle(1e-3, 6e-3, z_head - 3e-3, z_head + 3e-3)]
        drv._handle_trims(m)
        self.assertEqual(drv.state.trims, 0)
        rec = self.events(out, "trim-refused")
        self.assertEqual(rec[0]["why"], "the deleted region is not liquid throughout")

    def test_points_outside_the_liquid_next_to_the_old_surface_are_excused(self):
        # gas in a band 1.5e-4 wide just inside the jet's surface, narrower than SLIVER node
        # spacings (2.5e-4 here): samples of the deleted region near the narrow neck and the tip,
        # and the cap points next to the cut node, fall in it, and the trim still goes ahead
        pb, base = upward_problem(DROP_JET)
        c = pb.chains()[1]
        surface = np.column_stack([c.r[:base + 1], c.z[:base + 1]])
        inner = np.column_stack([np.maximum(surface[:, 0] - 1.5e-4, 0.0), surface[:, 1]])
        pb.holes = [np.vstack([surface, inner[::-1], surface[:1]])]
        drv, out, m, after, before = self.trim(pb)
        self.assertGreater(drv.SLIVER * np.median(np.hypot(*np.diff(surface, axis=0).T)), 2e-4)
        e = self.events(out, "tip-trim")[0]
        self.assertEqual(e["cap_rule"], "radius")
        self.assertGreater(e["drop"]["samples_outside"], 0)
        self.assertEqual(e["drop"]["samples_outside_interior"], 0)
        self.assertGreater(e["drop"]["gas_volume_sampled"], 0.0)
        self.assertEqual(e["drop"]["gas_volume_interior"], 0.0)


# ----------------------------------------------------------------------------- trimmed tips


class TrimmedTipTests(EventHarness):
    """The tip records after a trim, and the stop at the disk with the downward jet trimmed."""

    def downward_trim(self):
        pb, _ = downward_problem(LONG_JET, z_b=-3.0)
        lower = pb._chains[0]
        # the downward jet's surface moving down at 60: its tip node's speed is the one recorded
        pb._chains[0] = Chain(lower.r, lower.z, lower.ur, np.full(len(lower), -60.0))
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5)
        m = drv.measure()
        after = drv._handle_trims(m)
        return pb, drv, out, m, after

    def test_the_removed_downward_tip_keeps_the_stop_at_the_disk(self):
        pb, drv, out, m, after = self.downward_trim()
        e = self.events(out, "tip-trim")[0]
        self.assertEqual((e["jet"], e["trigger"], e["jet_trims"]), ("downward", "length", 1))
        self.assertAlmostEqual(m["z_tipd"], -3.63, delta=1e-12)
        self.assertEqual(e["removed_tip"], {"tau": 0.0, "z_tip": m["z_tipd"], "uz_tip": -60.0,
                                            "kept": True, "removed_tips_kept": 1})
        self.assertEqual((drv.state.trims_up, drv.state.trims_down), (0, 1))
        # the trimmed tip lies about 0.6 above the old one; the estimate starts at the old tip
        self.assertGreater(after["z_tipd"], -3.1)
        self.assertEqual(after["z_tipd_ballistic"], m["z_tipd"])
        # in free flight, z_0 + u_0 s - s^2/(2 Fr) with 1/Fr = 0.2 here; the disk at -5
        drv._tau = lambda: 0.02
        m2 = drv.measure()
        self.assertAlmostEqual(m2["z_tipd_ballistic"], m["z_tipd"] - 1.2 - 0.1 * 0.02**2,
                               delta=1e-12)
        self.assertIsNone(drv._stop(m2))
        drv._tau = lambda: 0.023
        m3 = drv.measure()
        stop = drv._stop(m3)
        self.assertEqual((stop["reason"], stop["leading"]), ("downward-jet-at-disk", "removed-tip"))
        self.assertAlmostEqual(stop["gap"], m3["z_tipd_ballistic"] + 5.0, delta=1e-12)
        self.assertLess(stop["gap"], 0.02)
        self.assertGreater(stop["gap_jet"], 1.8)  # the trimmed tip alone would not stop the run
        self.assertEqual(stop["removed_tip"], [0.0, m["z_tipd"], -60.0])
        # the attached tip still stops the run when it leads
        self.assertEqual(drv._stop(dict(m2, z_tipd=-4.99))["leading"], "jet")

    def test_the_rows_mark_each_jets_trims(self):
        pb, drv, out, m, after = self.downward_trim()
        drv._write_row(after, 1e-6, 0.0)
        lines = (out / "collapse.txt").read_text().splitlines()
        names = lines[0][2:].split("\t")
        rec = dict(zip(names, lines[-1].split("\t")))
        self.assertEqual(names[-8:], ["trims_up", "trims_down", "z_tipd_ballistic", "pit_score",
                                      "pits", "axis_margin", "disk_trims", "removed_tips_at_disk"])
        self.assertEqual((rec["trims"], rec["trims_up"], rec["trims_down"]), ("1", "0", "1"))
        self.assertEqual(float(rec["z_tipd_ballistic"]), m["z_tipd"])

    def test_removed_tips_that_can_never_lead_are_not_kept(self):
        pb, _ = downward_problem(LONG_JET)
        drv, _ = self.driver(pb, r_cut=0.02, h_floor=2e-5)

        def record(tau, z, u):
            return drv._record_removed_tip({"tau": tau, "z_tipd": z, "uz_tipd": u})

        self.assertTrue(record(0.0, -3.0, -60.0)["kept"])
        # behind the first one and no faster: not kept
        self.assertFalse(record(0.01, -3.5, -58.0)["kept"])
        # ahead of it and faster: kept, and the first one dropped
        self.assertTrue(record(0.01, -3.7, -62.0)["kept"])
        self.assertEqual(drv.state.removed_downward_tips, [[0.01, -3.7, -62.0]])
        # behind it but faster: kept beside it, and the lower one once it has overtaken
        self.assertTrue(record(0.02, -4.2, -90.0)["kept"])
        self.assertEqual(len(drv.state.removed_downward_tips), 2)
        self.assertEqual(drv._removed_tip_height(0.02)[1], [0.01, -3.7, -62.0])
        self.assertEqual(drv._removed_tip_height(0.1)[1], [0.02, -4.2, -90.0])
        # a tip without a measured speed is not recorded
        self.assertIsNone(record(0.03, -4.0, math.nan))
        self.assertEqual(len(drv.state.removed_downward_tips), 2)

    def test_the_removed_tips_survive_a_restart(self):
        pb, drv, out, m, after = self.downward_trim()
        meta = json.loads(json.dumps(asdict(drv.state)))
        drv2, _ = self.driver(pb, r_cut=0.02, h_floor=2e-5)
        drv2.restore(meta)
        self.assertEqual(drv2.state.removed_downward_tips, drv.state.removed_downward_tips)
        self.assertEqual((drv2.state.trims_up, drv2.state.trims_down), (0, 1))
        self.assertEqual(drv2.measure()["z_tipd_ballistic"], after["z_tipd_ballistic"])


# ----------------------------------------------------------------------------- openings


def tongue_problem(holes=()):
    """An upper chain from the axis along z = 0 with a thin tongue of liquid standing at r = 1
    (thickness 0.01, height 0.3), liquid below; no jet stands on either chain."""
    pts, i, j = tongue()
    lead = np.column_stack([np.linspace(0.0, 0.5, 201)[:-1], np.zeros(200)])
    P = np.vstack([lead, pts])
    upper = Chain(P[:, 0], P[:, 1], np.zeros(len(P)), np.zeros(len(P)))
    lower = cap_chain(-3.2, upward=False).reversed()
    return FakeJetProblem(lower, upper, liquid_side="upper", holes=holes), 200 + i, 200 + j


def hanging_tongue_problem():
    """The tongue of :func:`tongue_problem` mirrored to hang down from ``z = 0`` on the lower chain
    (ordered from its outer edge to the axis), liquid above it. A long stretch on the axis side
    puts the tongue far from the middle of the chain, so that its nodes have different indices in
    the chain's two orders. Returns the problem and the fold ``i < j`` in the lower chain's
    order."""
    pts, i, j = tongue()
    lead = np.column_stack([np.linspace(0.0, 0.5, 1001)[:-1], np.zeros(1000)])
    P = np.vstack([lead, pts]) * np.array([1.0, -1.0])
    n = len(P)
    lower = Chain(P[::-1, 0].copy(), P[::-1, 1].copy(), np.zeros(n), np.zeros(n))
    upper = cap_chain(1.0, upward=True)
    return (FakeJetProblem(lower, upper, liquid_side="lower"), n - 1 - (1000 + j),
            n - 1 - (1000 + i))


class OpeningTests(EventHarness):
    def test_a_liquid_sheet_is_opened_and_its_lobe_deleted(self):
        pb, i, j = tongue_problem()
        drv, out, m = self.opening(pb, i, j)
        old = pb.chains()[1]
        before = pb.observables()["volume"]
        plan = plan_opening(old.r, old.z, i, j)
        after = drv._handle_folds(m)
        self.assertNotIn("fold_refused", after)
        ev = self.events(out, "sheet-opening")
        self.assertEqual(len(ev), 1)
        e = ev[0]
        self.assertEqual(pb.rebuilds[0]["chains"][1], plan.chain)
        self.assertEqual(e["liquid_removed"], plan.volume)
        self.assertEqual(drv.state.opened_volume, plan.volume)
        self.assertEqual(e["gas_converted_sampled"], 0.0)
        self.assertEqual(e["bridge_outside"], 0)
        self.assertAlmostEqual(e["liquid_removed_sampled"], plan.volume, delta=0.05 * plan.volume)
        self.assertAlmostEqual(pb.observables()["volume"] - before, -plan.volume,
                               delta=1e-12 * before)
        self.assertEqual(e["base_before"], drv._bases(m))
        self.assertIn("base_after", e)
        self.assertEqual(len(pb.impulsive), 1)

    def test_without_opening_a_liquid_sheet_is_refused(self):
        pb, i, j = tongue_problem()
        drv, out, m = self.opening(pb, i, j, sheet_open=False)
        after = drv._handle_folds(m)
        self.assertEqual(after["fold_refused"], "liquid sheet")
        stop = drv._stop(dict(after, z_tipd=math.nan, z_disk=-5.4))
        self.assertEqual(stop["reason"], "self-contact-approach")
        self.assertEqual(stop["fold_refused"], "liquid sheet")

    def test_a_thick_lobe_is_never_opened(self):
        pb, i, j = tongue_problem()
        drv, out, m = self.opening(pb, i, j, open_thickness=0.1)
        self.assertIn("thicker than a sheet", drv._handle_folds(m)["fold_refused"])

    def test_openings_are_bounded(self):
        pb, i, j = tongue_problem()
        drv, out, m = self.opening(pb, i, j, max_openings=0)
        self.assertIn("max_openings", drv._handle_folds(m)["fold_refused"])

    def test_a_lobe_not_liquid_throughout_is_refused(self):
        # a gas bubble filling the middle of the tongue above the cut
        pb, i, j = tongue_problem(holes=[rectangle(0.997, 1.003, 0.2, 0.28)])
        drv, out, m = self.opening(pb, i, j)
        why = drv._handle_folds(m)["fold_refused"]
        self.assertIn("not liquid throughout", why)
        self.assertEqual(self.events(out, "sheet-opening"), [])

    def test_a_bridge_through_gas_is_refused(self):
        pb, i, j = tongue_problem()
        c = pb.chains()[1]
        plan = plan_opening(c.r, c.z, i, j)
        apex = plan.bridge[len(plan.bridge) // 2]
        pb.holes = [rectangle(apex[0] - 2e-3, apex[0] + 2e-3, apex[1] - 1e-3, apex[1] + 1e-3)]
        drv, out, m = self.opening(pb, i, j)
        self.assertIn("bridge lies outside the liquid", drv._handle_folds(m)["fold_refused"])

    def test_samples_of_the_lobe_in_gas_are_refused(self):
        # a small gas pocket in the lobe between its probe points (on the tongue's centre line at
        # z = 0.157, 0.200, 0.244, 0.270 and 0.279) and clear of the bridge (z < 0.14): only the
        # samples find it, and their volume is recorded as gas the opening would make liquid
        pb, i, j = tongue_problem(holes=[rectangle(0.997, 1.003, 0.175, 0.185)])
        drv, out, m = self.opening(pb, i, j)
        self.assertIn("samples of the lobe lie outside the liquid",
                      drv._handle_folds(m)["fold_refused"])
        lobe = self.events(out, "fold-refused")[-1]["lobe"]
        self.assertGreater(lobe["samples_outside_interior"], 0)
        # the pocket's volume, to the resolution of the samples (four points across the tongue)
        gas = math.pi * (1.003**2 - 0.997**2) * 0.01
        self.assertAlmostEqual(lobe["gas_volume_interior"], gas, delta=0.15 * gas)
        self.assertEqual(self.events(out, "sheet-opening"), [])

    def test_a_lobe_near_a_jet_base_is_refused(self):
        pb, i, j = tongue_problem()
        drv, out, m = self.opening(pb, i, j)
        c = m["chains"][1]
        plan = plan_opening(c.r, c.z, i, j)
        # a base node on the removed part of the chain
        m1 = dict(m, up_index=(plan.i0 + plan.j0) // 2, r_j=0.01, z_b=0.0)
        self.assertIn("jet-base node lies on the lobe", drv._handle_folds(m1)["fold_refused"])
        # a base point (r_b, z_b) 0.015 beside the tongue's outer face, within the clearance of
        # half its radius
        m2 = dict(m, up_index=10, r_j=1.02, z_b=0.25)
        why = drv._handle_folds(m2)["fold_refused"]
        self.assertIn("within the clearance of the upward jet base", why)
        rec = self.events(out, "fold-refused")[-1]
        self.assertAlmostEqual(rec["base_distance"], 0.015, delta=1e-9)
        self.assertAlmostEqual(rec["clearance"], 0.51, delta=1e-12)
        self.assertEqual(rec["bases"]["r_j"], 1.02)
        # a base far from the lobe does not refuse it
        self.assertIsNone(drv._lobe_near_base(dict(m, up_index=10, r_j=0.04, z_b=0.0), 1, plan))
        self.assertEqual(self.events(out, "sheet-opening"), [])

    def test_a_narrow_base_keeps_the_clearance_of_the_post_pinch_floor(self):
        # floor 0.25 r_cut = 5e-3: the clearance is half of it, 2.5e-3, not half the base radius
        drv, _ = self.driver(r_cut=0.02, h_floor=2e-5)
        plan = SimpleNamespace(i0=100, j0=200, lobe=rectangle(1.8e-3, 2.2e-3, 2e-3, 6e-3))
        flat = Chain(np.zeros(300), np.zeros(300), np.zeros(300), np.zeros(300))
        m = {"chains": [flat, flat], "up_index": 10, "r_j": 5e-4, "z_b": 4e-3}
        near = drv._lobe_near_base(m, 1, plan)
        self.assertIn("within the clearance of the upward jet base", near["why"])
        self.assertAlmostEqual(near["base_distance"], 1.3e-3, delta=1e-12)
        self.assertAlmostEqual(near["clearance"], 2.5e-3, delta=1e-15)
        # farther than the floor's clearance: no refusal
        self.assertIsNone(drv._lobe_near_base(dict(m, z_b=9.5e-3), 1, plan))

    def test_a_downward_jet_base_on_a_lobe_of_the_lower_chain_is_refused(self):
        pb, i, j = hanging_tongue_problem()
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5)
        m = drv.measure()
        c = m["chains"][0]
        m.update(fold=(0, i, j), fold_score=0.5,
                 fold_gap=float(np.hypot(c.r[i] - c.r[j], c.z[i] - c.z[j])))
        plan = plan_opening(c.r, c.z, i, j)
        # the base node, in the lower chain's own order (edge -> tip), on the removed part; the
        # driver measures it on the reversed chain (tip -> edge)
        node = (plan.i0 + plan.j0) // 2
        down_index = len(c) - 1 - node
        self.assertFalse(plan.i0 < down_index < plan.j0)
        m1 = dict(m, down_index=down_index, r_jd=0.01, z_bd=0.0)
        why = drv._handle_folds(m1)["fold_refused"]
        self.assertIn("downward jet-base node lies on the lobe", why)
        self.assertEqual(self.events(out, "fold-refused")[-1]["base_node"], node)
        self.assertEqual(pb.rebuilds, [])
        # without a base there, the hanging sheet is opened, its lobe deleted from the lower chain
        before = pb.observables()["volume"]
        drv._handle_folds(m)
        e = self.events(out, "sheet-opening")[0]
        self.assertEqual((e["chain"], e["liquid_removed"]), (0, plan.volume))
        self.assertEqual(pb.rebuilds[0]["chains"][0], plan.chain)
        self.assertAlmostEqual(pb.observables()["volume"] - before, -plan.volume,
                               delta=1e-12 * before)

    def test_a_crumpled_lobe_is_refused_and_stops_the_run(self):
        # the crumpled sheet on the lower chain (edge -> tip), liquid on the axis side of it
        crumple = Chain(CRUMPLE[:, 0], CRUMPLE[:, 1], np.zeros(len(CRUMPLE)),
                        np.zeros(len(CRUMPLE)))
        pb = FakeJetProblem(crumple, cap_chain(-0.5, upward=True), liquid_side="lower")
        drv, out = self.driver(pb, r_cut=1e-2, h_floor=1e-5)
        i, j = CRUMPLE_FOLD
        mid = 0.5 * (CRUMPLE[i] + CRUMPLE[j])
        m = {"chains": pb.chains(), "fold": (0, i, j), "fold_score": 0.7,
             "fold_gap": float(np.hypot(*(CRUMPLE[i] - CRUMPLE[j]))), "fold_r": float(mid[0]),
             "fold_z": float(mid[1]), "h_focus": 1e-4}
        after = drv._handle_folds(m)
        self.assertIn("crosses itself", after["fold_refused"])
        stop = drv._stop(dict(after, z_tipd=math.nan, z_disk=-5.4))
        self.assertEqual(stop["reason"], "self-contact-approach")
        self.assertIn("crosses itself", stop["fold_refused"])
        # the record of what the crossing lobe holds: liquid it would remove and gas it would
        # make liquid, the net polygon volume their difference
        lobe = self.events(out, "fold-refused")[-1]["lobe"]
        self.assertGreater(lobe["samples_outside"], 0)
        self.assertGreater(lobe["gas_volume_sampled"], 0.0)
        self.assertGreater(lobe["volume_sampled"], lobe["volume_net"])
        self.assertAlmostEqual(lobe["volume_sampled"] - lobe["gas_volume_sampled"],
                               lobe["volume_net"], delta=0.1 * lobe["volume_net"])
        self.assertEqual(pb.rebuilds, [])


# ----------------------------------------------------------------------------- merges, settings


class MergeSwitchTests(EventHarness):
    def test_a_gas_fold_is_merged_with_the_surface_velocity_switch_passed_on(self):
        for keep in (False, True):
            with self.subTest(keep=keep):
                # the tongue is gas here: a pocket of gas the chain closes around
                pb, i, j = tongue_problem(holes=[rectangle(0.995, 1.005, 0.0, 0.3)])
                seen = []
                pb.still_liquid_in = lambda loop, keep_surface: seen.append(keep_surface) or 7
                drv, out, m = self.opening(pb, i, j, merge_keep_surface_velocity=keep)
                drv._handle_folds(m)
                self.assertEqual(seen, [keep])
                e = self.events(out, "fold-merge")[0]
                self.assertEqual((e["surface_velocity_kept"], e["stilled_nodes"]), (keep, 7))
                self.assertEqual(e["base_before"], drv._bases(m))
        self.assertFalse(DriverSettings().merge_keep_surface_velocity)


class PostCutGasTests(EventHarness):
    """The gas pressure after the cut, through the events that rebuild the post-cut geometry."""

    @staticmethod
    def applied_gas(pb, on=False):
        """An applied ``bernoulli1d`` gas on ``pb`` with tables built before the cut, switched
        off as the cut does (``on=False``) or as a freshly built air problem has it."""
        gas = CavityGas(density_ratio=1.2e-3, sound_speed=343.0, applied=True)
        gas.set_tables([-4.0, 0.0], [1.0, 1.0], [0.1, 0.1], [2.0, 2.0])
        if not on:
            gas.switch_off()
        pb.gas = gas
        return gas

    @staticmethod
    def tables(gas):
        return list(gas._z), {k: list(v) for k, v in gas._tab.items()}, gas.starts

    def check_off(self, gas, before, out):
        self.assertFalse(gas.on)
        self.assertEqual(gas.table_value("P0", 1.0, -1.0), 0.0)
        # no table was rebuilt after the cut and no gas event was recorded
        self.assertEqual(self.tables(gas), before)
        self.assertEqual([e["event"] for e in self.events(out) if e["event"].startswith("gas")],
                         [])

    def test_a_trim_keeps_the_gas_off_and_its_rows_carry_no_gas(self):
        pb, _ = downward_problem(LONG_JET, z_b=-3.0)
        gas = self.applied_gas(pb)
        before = self.tables(gas)
        drv, out = self.driver(pb, r_cut=0.02, h_floor=2e-5)
        after = drv._handle_trims(drv.measure())
        self.assertEqual((drv.state.trims, len(pb.impulsive)), (1, 1))
        self.check_off(gas, before, out)
        drv._write_row(after, 1e-6, 0.0)
        lines = (out / "collapse.txt").read_text().splitlines()
        rec = dict(zip(lines[0][2:].split("\t"), lines[-1].split("\t")))
        for k in GAS_COLUMNS:
            with self.subTest(column=k):
                if k in ("gas_power", "gas_force_z", "gas_power_next"):
                    self.assertEqual(float(rec[k]), 0.0)
                else:
                    self.assertTrue(math.isnan(float(rec[k])))

    def test_an_opening_keeps_the_gas_off(self):
        pb, i, j = tongue_problem()
        gas = self.applied_gas(pb)
        before = self.tables(gas)
        drv, out, m = self.opening(pb, i, j)
        drv._handle_folds(m)
        self.assertEqual((drv.state.openings, len(pb.impulsive)), (1, 1))
        self.check_off(gas, before, out)

    def test_a_restart_after_a_trim_switches_the_gas_off(self):
        pb, _ = downward_problem(LONG_JET, z_b=-3.0)
        gas = self.applied_gas(pb)
        drv, _ = self.driver(pb, r_cut=0.02, h_floor=2e-5)
        drv._handle_trims(drv.measure())
        meta = json.loads(json.dumps(dict(asdict(drv.state), gas=gas.state())))
        self.assertFalse(meta["gas"]["on"])
        # a state with gas tables and one without (written before the gas existed) alike
        for state in (meta, {k: v for k, v in meta.items() if k != "gas"}):
            with self.subTest(gas_tables="gas" in state):
                pb2, _ = downward_problem(LONG_JET, z_b=-3.0)
                gas2 = self.applied_gas(pb2, on=True)
                drv2, out2 = self.driver(pb2, r_cut=0.02, h_floor=2e-5)
                drv2.restore(state)
                self.assertFalse(gas2.on)
                self.assertEqual((drv2.state.trims, drv2.state.trims_down), (1, 1))
                self.assertEqual(self.events(out2, "restart")[0]["gas_on"], False)
        # the same state before the cut keeps the gas pressure of an air problem
        pb3, _ = downward_problem(LONG_JET, z_b=-3.0)
        gas3 = self.applied_gas(pb3, on=True)
        drv3, out3 = self.driver(pb3, r_cut=0.02, h_floor=2e-5)
        drv3.restore(dict(meta, phase="pre"))
        self.assertTrue(gas3.on)
        self.assertEqual(self.events(out3, "restart")[0]["gas_on"], True)


class SettingsTests(unittest.TestCase):
    def test_event_settings_refuse_invalid_values(self):
        for bad in ({"trim_base_fraction": -0.1}, {"trim_clearance": -1.0},
                    {"open_thickness": 0.0}, {"max_trims": -1}, {"max_openings": 1.5},
                    {"trim_cap": "ellipse"}, {"trim_length": -1.0},
                    {"trim_length": math.inf}, {"trim_head_fraction": 0.05}):
            with self.subTest(**bad), self.assertRaises(ValueError):
                DriverSettings(**bad)

    def test_dependent_switches_are_set_explicitly(self):
        # folds are examined only when merging is on: no sheet is opened without it
        s = DriverSettings(fold_merge=False)
        self.assertFalse(s.sheet_open)
        self.assertFalse(s.__dict__["sheet_open"])
        self.assertTrue(DriverSettings().sheet_open)
        # the length rule needs the radius cut
        s = DriverSettings(trim_cap="neck")
        self.assertEqual(s.trim_length, 0.0)
        self.assertEqual(DriverSettings().trim_length, 10.0)
        self.assertEqual(DriverSettings().trim_cap, "radius")


if __name__ == "__main__":
    unittest.main()
