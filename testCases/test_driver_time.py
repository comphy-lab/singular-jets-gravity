"""Software tests of the driver's clock, step recovery, precision stop and post-pinch scales (no
pyoomph needed).

A fake problem keeps pyoomph's time model: one double ``t_int`` advanced by ``t_int += dt`` per
accepted solve, plus the offset ``T`` of the absolute time, and a snapshot of that state.
"""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gravity_collapse.driver import (MIN_DT_FAILURE, CollapseDriver, DriverSettings,
                                     post_cut_scales)
from gravity_collapse.geometry import Chain
from gravity_collapse.timebase import elapsed, rebased


class FakeClockProblem:
    """The parts of DiskCavityProblem the driver's main loop, states and restarts touch."""

    def __init__(self, t_int=0.0, offset=0.0):
        self.t_int, self.offset = float(t_int), float(offset)
        self.dts = [1.0, 1.0]
        self.phys = SimpleNamespace(disk_speed=lambda t: 1.0, disk_height=lambda t: -t, weber=None)
        self.mesh_settings = SimpleNamespace(h_edge=1.0, h_interface=0.025)
        self.remesh_count = 0
        self.accepted_steps = 0
        self.accepted_dts = []
        self.offsets_set = []
        self.template = SimpleNamespace(focus=None, pinched=False)
        self.DTSF_minimum_dt = 0.0
        self.certified_tolerance = None
        self.last_solve_tolerance = math.nan
        self.fail = 0  # attempts still to fail at pyoomph's smallest step
        self.attempts = []  # (dt, DTSF_minimum_dt) of every run call
        self.substeps = None  # a scripted sequence of accepted sub-steps for the next run call
        self.restored = 0
        self.log = ""  # pyoomph's log file
        self.other_failure = 0  # attempts still to fail for a reason other than the smallest step

    # clock
    def internal_time(self):
        return self.t_int

    @property
    def time_offset(self):
        return self.offset

    def time(self):
        return self.t_int + self.offset

    def set_time_offset(self, offset):
        self.offsets_set.append(offset)
        self.offset = float(offset)

    def rebase_time(self):
        before = (self.offset, self.t_int)
        self.offset, self.t_int = rebased(self.offset, self.t_int)
        return {"offset_before": before[0], "internal_before": before[1],
                "offset_after": self.offset, "internal_after": self.t_int}

    def time_pt(self):
        return SimpleNamespace(dt=lambda i=0: self.dts[i])

    def _accept(self, dt):
        self.t_int += dt
        self.dts = [dt, self.dts[0]]
        self.accepted_steps += 1
        self.accepted_dts.append(dt)

    def run(self, endtime, timestep, **_):
        self.attempts.append((timestep, self.DTSF_minimum_dt))
        self.log += f"TRANSIENT SOLVE with nondim dt {timestep}\n"
        if self.other_failure:
            self.other_failure -= 1
            self.t_int += 0.25 * timestep
            raise RuntimeError("OomphException")  # with nothing about the minimum dt in the log
        if self.fail:
            self.fail -= 1
            self._accept(0.5 * timestep)  # a sub-step accepted before the failure ...
            self.t_int += 0.25 * timestep  # ... and a failed one that moved the time on
            self.dts = [0.25 * timestep, 0.5 * timestep]
            self.log += f"Tried to reduce dt to 1e-20 which is {MIN_DT_FAILURE} (1e-19).\n"
            raise RuntimeError("OomphException")
        if self.substeps is not None:
            for dt in self.substeps:
                self._accept(dt)
            self.substeps = None
            return
        while self.t_int < endtime:  # as pyoomph: time() += dt for each accepted step
            self._accept(timestep)

    def oomph_log_tail(self, size=1 << 16):
        return self.log[-size:]

    def oomph_log_offset(self):
        return len(self.log)

    def oomph_log_since(self, offset, size=1 << 16):
        return self.log[max(offset, len(self.log) - size):]

    # rollback
    def take_snapshot(self):
        return (self.t_int, self.offset, list(self.dts), self.remesh_count)

    def restore_snapshot(self, snap):
        if snap[3] != self.remesh_count:
            raise RuntimeError("snapshot of another mesh")
        self.t_int, self.offset, self.dts = snap[0], snap[1], list(snap[2])
        self.restored += 1

    # states and rebuilds
    def needs_remesh(self):
        return None

    def force_remesh(self, *args, **kwargs):
        self.remesh_count += 1

    def active_mesh_template(self):
        return self.template

    def save_state(self, path, quiet=True):
        Path(path).write_bytes(b"state")


def fake_measure(drv, h_focus, **extra):
    """A measurement for the main loop asking for steps of ``0.4 h_focus`` (the Courant limit)."""
    def measure():
        m = {"time": drv._t(), "tau": drv._tau(), "internal_time": drv.pb.internal_time(),
             "time_offset": drv.pb.time_offset, "z_disk": -drv._t(), "z_extent": 1.0,
             "r_n": math.nan, "r_j": math.nan, "z_tipd": math.nan, "h_focus": h_focus,
             "h_near": math.nan, "U": 1.0,
             "ell": 1.0, "ell_rate": 1.0, "rate_key": "pre", "S": 0.0, "fold_score": math.inf,
             "fold": None, "chains": []}
        m.update(extra)
        return m
    return measure


class DriverHarness(unittest.TestCase):
    def driver(self, pb, **settings):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        drv = CollapseDriver(pb, DriverSettings(**settings), Path(tmp.name))
        self.addCleanup(drv._rows.close)
        self.addCleanup(drv._events.close)
        return drv, Path(tmp.name)

    def events(self, out):
        return [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]

    def rows(self, out):
        names = (out / "collapse.txt").read_text().splitlines()[0][2:].split("\t")
        data = np.loadtxt(out / "collapse.txt", comments="#", ndmin=2)
        return {k: data[:, i] for i, k in enumerate(names)}


class DriverClockTests(DriverHarness):
    def run_small_steps(self, rebase_fraction, steps=40, dt=1e-14, t0=5.498986915148304):
        """Run the main loop with a measurement that asks for steps of ``dt`` near ``t0``."""
        pb = FakeClockProblem(t_int=t0)
        drv, out = self.driver(pb, max_steps=steps, dt0=1.0, courant=0.4, r_cut=None,
                               rebase_fraction=rebase_fraction, field_snapshots=False,
                               state_dt=1e9, precision_limit=None)
        drv.measure = fake_measure(drv, dt / 0.4)
        drv._snapshot = lambda m, reason: None
        result = drv.run()
        rows = self.rows(out)
        return pb, drv, out, result, rows["dt"][1:]

    def test_small_steps_are_kept_after_a_rebase(self):
        pb, drv, out, result, steps = self.run_small_steps(1e-6)
        self.assertEqual(result["time_rebases"], 1)
        rebase = [e for e in self.events(out) if e["event"] == "time-rebase"]
        self.assertEqual(len(rebase), 1)
        self.assertEqual(rebase[0]["internal_before"], 5.498986915148304)
        self.assertEqual(rebase[0]["offset_after"] + rebase[0]["internal_after"], 5.498986915148304)
        # every step is the requested one to round-off, and the absolute time advanced by them all
        np.testing.assert_allclose(steps, 1e-14, rtol=1e-9)
        self.assertAlmostEqual(pb.time() - 5.498986915148304, 40e-14, delta=2e-15)
        self.assertEqual(result["time_offset"], pb.offset)

    def test_without_rebase_the_steps_are_quantised(self):
        _, _, out, result, steps = self.run_small_steps(None)
        self.assertEqual(result["time_rebases"], 0)
        self.assertFalse([e for e in self.events(out) if e["event"] == "time-rebase"])
        # the spacing of the doubles near 5.5 is about 8.9e-16
        self.assertGreater(np.max(np.abs(steps / 1e-14 - 1)), 1e-2)

    def test_rows_record_the_split_of_the_time(self):
        pb, drv, out, result, _ = self.run_small_steps(1e-6, steps=5)
        rows = self.rows(out)
        np.testing.assert_array_equal(rows["time_offset"][-1], pb.offset)
        np.testing.assert_array_equal(rows["internal_time"][-1], pb.t_int)
        self.assertTrue(np.all(np.isnan(rows["tau"])))  # no cut
        np.testing.assert_array_equal(rows["substeps"][1:], 1)

    def test_no_rebase_while_the_step_is_resolved(self):
        pb = FakeClockProblem(t_int=5.499)
        drv, out = self.driver(pb)
        self.assertFalse(drv._maybe_rebase(1e-8, {"time": pb.time()}))
        self.assertTrue(drv._maybe_rebase(1e-10, {"time": pb.time()}))
        self.assertEqual(pb.t_int, 0.0)
        self.assertEqual(pb.time(), 5.499)

    def test_state_metadata_record_the_offset_and_a_restart_checks_it(self):
        pb = FakeClockProblem(t_int=3.0e-9, offset=5.498986915141902)
        drv, out = self.driver(pb)
        drv.state.phase, drv.state.span_prev = "post", 2.5e-14
        drv.state.t_cut, drv.state.cut_offset, drv.state.cut_internal = 5.4989869, 5.4989869, 1e-17
        drv.save_state("probe")
        meta = json.loads((out / "states" / "probe_0000.json").read_text())
        self.assertEqual(meta["time_offset"], 5.498986915141902)
        self.assertEqual(meta["internal_time"], 3.0e-9)
        self.assertEqual(meta["time"], pb.time())
        self.assertEqual(meta["span_prev"], 2.5e-14)
        self.assertEqual((meta["cut_offset"], meta["cut_internal"]), (5.4989869, 1e-17))
        # the loaded state carries the same offset: the restart continues the bookkeeping
        loaded = FakeClockProblem(t_int=3.0e-9, offset=5.498986915141902)
        drv2, out2 = self.driver(loaded)
        drv2.restore(meta)
        self.assertEqual(loaded.offsets_set, [])
        self.assertEqual(drv2.state.span_prev, 2.5e-14)
        self.assertEqual(drv2._tau(), elapsed(5.498986915141902, 3.0e-9, 5.4989869, 1e-17))
        restart = self.events(out2)[-1]
        self.assertEqual(restart["event"], "restart")
        self.assertEqual(restart["time_offset"], 5.498986915141902)
        self.assertNotIn("time_in_metadata", restart)
        # a dump whose offset differs from its JSON is refused
        other = FakeClockProblem(t_int=3.0e-9, offset=0.0)
        drv3, _ = self.driver(other)
        with self.assertRaises(ValueError):
            drv3.restore(meta)

    def test_a_state_without_an_offset_restarts_with_zero(self):
        pb = FakeClockProblem(t_int=5.4989, offset=0.0)
        drv, _ = self.driver(pb)
        drv.restore({"step": 7, "phase": "post", "time": 5.4989, "t_prev": 5.4988,
                     "t_cut": 5.4988})
        self.assertEqual(pb.offset, 0.0)
        self.assertTrue(math.isnan(drv.state.span_prev))  # the rate limit falls back on t - t_prev
        # the cut of an older state is absolute: tau is the plain difference, and stays exact
        # across a later rebase
        self.assertEqual((drv.state.cut_offset, drv.state.cut_internal), (5.4988, 0.0))
        self.assertEqual(drv._tau(), 5.4989 - 5.4988)
        pb.rebase_time()
        self.assertEqual(drv._tau(), 5.4989 - 5.4988)
        bad = FakeClockProblem(t_int=1e-9, offset=5.4989)
        drv2, _ = self.driver(bad)
        with self.assertRaises(ValueError):
            drv2.restore({"step": 7, "phase": "pre", "time": 5.4989})


class TauTests(unittest.TestCase):
    def test_the_time_since_the_cut_keeps_its_own_precision(self):
        t_cut = 5.498986915141902
        offset, internal = rebased(t_cut, 0.0)  # the cut rebases: internal time restarts at zero
        naive = []
        for k in range(1, 40):
            tau = k * 1.0137e-13
            with self.subTest(tau=tau):
                # pyoomph's time is resolved to its own spacing; the absolute time to 8.9e-16
                self.assertEqual(elapsed(offset, internal + tau, offset, internal), tau)
                naive.append(abs(((t_cut + tau) - t_cut) - tau) / tau)
                # a later rebase keeps it: the offsets differ exactly, the remainder is exact
                offset2, internal2 = rebased(offset, internal + tau)
                self.assertEqual(elapsed(offset2, internal2, offset, internal), tau)
        self.assertGreater(max(naive), 1e-3)


class StepRecoveryTests(DriverHarness):
    T0 = 1e-3

    def run_failing(self, fail, max_rescues=3, steps=4, h_focus=1e-6, **settings):
        pb = FakeClockProblem(t_int=self.T0)
        pb.fail = fail
        drv, out = self.driver(pb, max_steps=steps, dt0=1.0, r_cut=None, rebase_fraction=None,
                               field_snapshots=False, state_dt=1e9, max_rescues=max_rescues,
                               **settings)
        drv.state.dt_prev = 0.4 * h_focus
        drv.measure = fake_measure(drv, h_focus)
        drv._snapshot = lambda m, reason: None
        return pb, drv, out, drv.run()

    def test_a_failed_step_is_rolled_back_rebuilt_and_retried(self):
        pb, drv, out, result = self.run_failing(fail=1)
        dt = 0.4e-6  # growth caps at 1.2 dt_prev = 4.8e-7; the Courant limit gives 4e-7
        self.assertEqual(pb.restored, 1)
        self.assertEqual(pb.remesh_count, 1)
        rescue = [e for e in self.events(out) if e["event"] == "step-rescue"]
        self.assertEqual(len(rescue), 1)
        self.assertAlmostEqual(rescue[0]["dt_failed"], dt, delta=1e-20)
        # the retry: post_remesh_ratio times the smaller of the failed and the last accepted step
        self.assertAlmostEqual(rescue[0]["dt_retry"], 0.4 * dt, delta=1e-20)
        self.assertAlmostEqual(pb.attempts[1][0], 0.4 * dt, delta=1e-20)
        self.assertEqual(result["stop"]["reason"], "max-steps")
        self.assertEqual(result["rescues"], 1)
        rows = self.rows(out)
        # the failed attempt's sub-step and time are gone: the first row advanced by the retry only
        self.assertAlmostEqual(rows["time"][1], self.T0 + 0.4 * dt, delta=1e-18)
        self.assertEqual(rows["rescues"][-1], 1)
        self.assertEqual(rows["substeps"][1], 1)

    def test_rescues_are_bounded_and_the_final_state_is_the_restored_one(self):
        pb, drv, out, result = self.run_failing(fail=10, max_rescues=2)
        self.assertEqual(result["stop"]["reason"], "newton-failure-after-rescues")
        self.assertEqual(result["stop"]["rescues"], 2)
        self.assertEqual(pb.restored, 3)
        self.assertEqual(pb.remesh_count, 2)
        self.assertEqual(pb.t_int, self.T0)  # restored: the final state is where the step began
        final = json.loads((out / "states" / "final_0000.json").read_text())
        self.assertEqual(final["time"], self.T0)
        steps = [a[0] for a in pb.attempts]
        self.assertAlmostEqual(steps[1], 0.4 * steps[0], delta=1e-20)
        self.assertAlmostEqual(steps[2], 0.4 * steps[1], delta=1e-20)

    def test_a_stale_minimum_dt_message_does_not_classify_a_later_failure(self):
        # the first attempt fails at the smallest step and is rescued; the retry fails for
        # another reason while the earlier message is still in the log tail: it is re-raised from
        # the restored state, which is saved
        pb = FakeClockProblem(t_int=self.T0)
        pb.fail, pb.other_failure = 1, 0
        drv, out = self.driver(pb, max_steps=4, dt0=1.0, r_cut=None, rebase_fraction=None,
                               field_snapshots=False, state_dt=1e9, max_rescues=3)
        drv.state.dt_prev = 0.4e-6
        drv.measure = fake_measure(drv, 1e-6)
        drv._snapshot = lambda m, reason: None
        original = pb.force_remesh

        def remesh_then_break(*a, **k):
            original(*a, **k)
            pb.other_failure = 1
        pb.force_remesh = remesh_then_break
        with self.assertRaises(RuntimeError):
            drv.run()
        self.assertIn(MIN_DT_FAILURE, pb.oomph_log_tail())
        self.assertEqual(len(pb.attempts), 2)
        self.assertEqual(pb.t_int, self.T0)  # restored, not left at the failed iterate
        stop = [e for e in self.events(out) if e["event"] == "stop"]
        self.assertEqual(stop[-1]["reason"], "exception")
        self.assertTrue((out / "states" / "final_0000.json").exists())

    def test_without_rescues_the_failure_stops_at_once(self):
        pb, _, _, result = self.run_failing(fail=1, max_rescues=0)
        self.assertEqual(result["stop"]["reason"], "newton-failure-at-min-dt")
        self.assertEqual((pb.restored, pb.remesh_count, pb.t_int), (1, 0, self.T0))

    def test_a_retry_below_the_position_resolution_stops_there(self):
        # near |z| = 5.5 the doubles are 8.9e-16 apart: with precision_limit 0.1 no step below
        # 8.9e-15 is attempted
        pb = FakeClockProblem(t_int=5.4)
        pb.fail = 1
        drv, out = self.driver(pb, max_steps=4, dt0=1.0, r_cut=None, rebase_fraction=1e-6,
                               field_snapshots=False, state_dt=1e9)
        drv.state.dt_prev = 1.5e-14
        drv.measure = fake_measure(drv, 1.5e-14 / 0.4, z_extent=5.5)
        drv._snapshot = lambda m, reason: None
        result = drv.run()
        # a failed step whose retry the coordinates cannot resolve is a failure, not a declared
        # stop
        self.assertEqual(result["stop"]["reason"], "newton-failure-after-rescues")
        self.assertEqual(result["stop"]["retry_blocked"]["reason"], "precision-limit")
        self.assertEqual(result["stop"]["dt_attempted"], pb.attempts[0][0])
        # pyoomph was never allowed to halve below the resolved step
        self.assertGreaterEqual(pb.attempts[0][1], math.ulp(5.5) / 0.1)
        self.assertEqual(pb.time(), 5.4)

    def test_an_event_step_below_the_position_resolution_is_raised_within_the_strain_limit(self):
        pb = FakeClockProblem(t_int=5.4)
        drv, out = self.driver(pb, max_steps=1, dt0=1.0, r_cut=None, rebase_fraction=1e-6,
                               field_snapshots=False, state_dt=1e9)
        floor = math.ulp(5.5) / 0.1
        drv.state.restart_bdf1, drv.state.dt_event = True, 0.3 * floor
        drv.measure = fake_measure(drv, 1.0, z_extent=5.5, S=0.4 / (3 * floor))
        drv._snapshot = lambda m, reason: None
        result = drv.run()
        self.assertEqual(result["stop"]["reason"], "max-steps")
        self.assertAlmostEqual(pb.attempts[0][0], floor, delta=1e-30)
        raised = [e for e in self.events(out) if e["event"] == "event-step-raised"]
        self.assertEqual(len(raised), 1)
        # beyond the strain limit it is not raised: the precision stop refuses the step
        pb2 = FakeClockProblem(t_int=5.4)
        drv2, _ = self.driver(pb2, max_steps=1, dt0=1.0, r_cut=None, rebase_fraction=1e-6,
                              field_snapshots=False, state_dt=1e9)
        drv2.state.restart_bdf1, drv2.state.dt_event = True, 0.3 * floor
        drv2.measure = fake_measure(drv2, 1.0, z_extent=5.5, S=0.4 / (0.5 * floor))
        drv2._snapshot = lambda m, reason: None
        self.assertEqual(drv2.run()["stop"]["reason"], "precision-limit")
        self.assertEqual(pb2.attempts, [])

    def test_a_clamped_last_sub_step_below_the_resolution_is_rolled_back_and_retaken(self):
        # pyoomph halves 4e-14 to 2e-14, then clamps the last sub-step to the 5e-15 left of the
        # interval, below the 8.9e-15 the coordinates resolve at |z| = 5.5: the step is rolled back
        # and retaken as one step of the first accepted sub-step
        pb = FakeClockProblem(t_int=5.4)
        pb.substeps = [2e-14, 1.5e-14, 5e-15]
        drv, out = self.driver(pb, max_steps=1, dt0=1.0, r_cut=None, rebase_fraction=1e-6,
                               field_snapshots=False, state_dt=1e9)
        drv.state.dt_prev = 4e-14
        drv.measure = fake_measure(drv, 4e-14 / 0.4, z_extent=5.5)
        drv._snapshot = lambda m, reason: None
        result = drv.run()
        self.assertEqual(result["stop"]["reason"], "max-steps")
        self.assertEqual([a[0] for a in pb.attempts], [4e-14, 2e-14])
        retry = [e for e in self.events(out) if e["event"] == "precision-retry"]
        self.assertEqual(len(retry), 1)
        self.assertEqual(retry[0]["dt_retry"], 2e-14)
        rows = self.rows(out)
        self.assertLessEqual(rows["precision_ratio"][-1], 0.1)
        self.assertEqual(pb.restored, 1)

    def test_a_step_below_the_position_resolution_is_not_attempted(self):
        pb = FakeClockProblem(t_int=5.4)
        drv, out = self.driver(pb, max_steps=4, dt0=1.0, r_cut=None, rebase_fraction=1e-6,
                               field_snapshots=False, state_dt=1e9)
        drv.measure = fake_measure(drv, 2e-15 / 0.4, z_extent=5.5)
        drv._snapshot = lambda m, reason: None
        result = drv.run()
        self.assertEqual(result["stop"]["reason"], "precision-limit")
        self.assertAlmostEqual(result["stop"]["resolution"], math.ulp(5.5) / 2e-15, delta=1e-12)
        self.assertEqual(pb.attempts, [])
        # off: the step is attempted
        pb2 = FakeClockProblem(t_int=5.4)
        drv2, _ = self.driver(pb2, max_steps=2, dt0=1.0, r_cut=None, rebase_fraction=1e-6,
                              field_snapshots=False, state_dt=1e9, precision_limit=None)
        drv2.measure = fake_measure(drv2, 2e-15 / 0.4, z_extent=5.5)
        drv2._snapshot = lambda m, reason: None
        self.assertEqual(drv2.run()["stop"]["reason"], "max-steps")

    def test_a_halving_cascade_restarts_from_the_largest_substep(self):
        pb = FakeClockProblem(t_int=self.T0)
        pb.mesh_settings.h_edge = 100.0  # no disk-edge cap
        drv, out = self.driver(pb, max_steps=6, dt0=1.0, dt_max=10.0, r_cut=None,
                               rebase_fraction=None, field_snapshots=False, state_dt=1e9,
                               growth=1.2)
        drv.state.dt_prev = 1.0  # no growth limit on the first step
        drv.measure = fake_measure(drv, 1.0 / 0.4)
        drv._snapshot = lambda m, reason: None
        # the step of 1 was halved twice, then pyoomph's sub-steps grew and the last one was a
        # sliver of the remaining interval
        pb.substeps = [0.25, 0.5, 0.2499, 1e-4]
        drv.run()
        self.assertEqual(pb.attempts[0][0], 1.0)
        self.assertAlmostEqual(pb.attempts[1][0], 1.2 * 0.5, delta=1e-12)
        self.assertEqual(self.rows(out)["substeps"][1], 4)
        # a cascade whose sub-steps all stayed small restarts from cascade_restart of the step
        pb2 = FakeClockProblem(t_int=self.T0)
        pb2.mesh_settings.h_edge = 100.0
        drv2, _ = self.driver(pb2, max_steps=12, dt0=1.0, dt_max=10.0, r_cut=None,
                              rebase_fraction=None, field_snapshots=False, state_dt=1e9)
        drv2.state.dt_prev = 1.0
        drv2.measure = fake_measure(drv2, 1.0 / 0.4)
        drv2._snapshot = lambda m, reason: None
        pb2.substeps = [0.1] * 10
        drv2.run()
        self.assertAlmostEqual(pb2.attempts[1][0], 1.2 * 0.25, delta=1e-12)

    def test_a_changed_rate_scale_resets_the_shrinkage_reference(self):
        pb = FakeClockProblem(t_int=0.0)  # pyoomph's time at the cut: steps measured exactly
        drv, out = self.driver(pb, max_steps=3, dt0=1.0, r_cut=1.25e-6, rebase_fraction=None,
                               field_snapshots=False, state_dt=1e9, precision_limit=None)
        drv.state.phase, drv.state.t_cut = "post", 0.0
        drv.state.cut_offset, drv.state.cut_internal = 0.0, 0.0
        drv.state.dt_prev = 1e-12
        seq = iter([("post:--:0", 1.25e-6), ("post:u-:0", 4.3e-7), ("post:u-:0", 3.0e-7),
                    ("post:u-:0", 2.9e-7)])
        base = fake_measure(drv, 1.0 / 0.4)

        def measure():
            key, ell = next(seq)
            return dict(base(), rate_key=key, ell_rate=ell, ell=ell, jet_neck=None)

        drv.measure = measure
        drv._snapshot = lambda m, reason: None
        drv._jet_neck = lambda m: None
        drv.run()
        steps = [a[0] for a in pb.attempts]
        # the jet base appearing (r_cut -> base radius) is not read as shrinkage: growth only
        self.assertAlmostEqual(steps[1], 1.2 * steps[0], delta=1e-24)
        # the same scale shrinking by 30 per cent in a step limits the step again
        span = steps[1]
        self.assertAlmostEqual(steps[2], 0.04 * 3.0e-7 / ((4.3e-7 - 3.0e-7) / span),
                               delta=1e-9 * steps[2])
        self.assertLess(steps[2], steps[1])
        resets = [e for e in self.events(out) if e["event"] == "rate-scale-reset"]
        self.assertEqual([(e["before"], e["after"]) for e in resets], [("post:--:0", "post:u-:0")])

    def test_a_state_without_a_recorded_rate_scale_keeps_its_reference(self):
        pb = FakeClockProblem(t_int=0.0)
        drv, out = self.driver(pb, max_steps=8, dt0=1.0, r_cut=None, rebase_fraction=None,
                               field_snapshots=False, state_dt=1e9, precision_limit=None)
        drv.restore({"step": 7, "phase": "pre", "ell_prev": 4.3e-7, "t_prev": -1e-12,
                     "span_prev": 1e-12, "dt_prev": 1e-12})
        drv.measure = lambda: dict(fake_measure(drv, 1.0)(), ell_rate=3.0e-7)
        drv._snapshot = lambda m, reason: None
        drv.run()
        self.assertAlmostEqual(pb.attempts[0][0], 0.04 * 3.0e-7 / ((4.3e-7 - 3.0e-7) / 1e-12),
                               delta=1e-24)
        self.assertFalse([e for e in self.events(out) if e["event"] == "rate-scale-reset"])


class PostCutScaleTests(unittest.TestCase):
    nan = math.nan
    R_CUT = 1.25e-6
    TIP_FLOOR = 12 * 1e-8  # elements_per_scale h_floor

    def test_without_a_floor_the_former_rule(self):
        ell, rate = post_cut_scales((4e-7, self.nan), (3e-7, 2e-7), ref=self.R_CUT,
                                    tip_floor=self.TIP_FLOOR)
        self.assertEqual((ell, rate), (2e-7, 4e-7))
        # a tip without a measurable radius is resolved at the tip floor
        ell, _ = post_cut_scales((4e-7, self.nan), (self.nan, 2e-7), ref=self.R_CUT,
                                 tip_floor=self.TIP_FLOOR)
        self.assertEqual(ell, self.TIP_FLOOR)
        ell, _ = post_cut_scales((4e-7, 4.3e-7), (5e-8, self.nan), ref=self.R_CUT,
                                 tip_floor=self.TIP_FLOOR)
        self.assertEqual(ell, self.TIP_FLOOR)
        ell, rate = post_cut_scales((self.nan, self.nan), (self.nan, self.nan), ref=self.R_CUT,
                                    tip_floor=self.TIP_FLOOR)
        self.assertEqual((ell, rate), (self.TIP_FLOOR, self.R_CUT))

    def test_the_floor_bounds_both_scales_from_below(self):
        floor = 0.25 * self.R_CUT
        tip_floor = max(self.TIP_FLOOR, floor)
        ell, rate = post_cut_scales((4e-7, self.nan), (self.nan, 2e-7), ref=self.R_CUT,
                                    tip_floor=tip_floor, scale_floor=floor)
        self.assertEqual((ell, rate), (floor, 4e-7))
        # jet bases below the floor: the step's shrink-rate scale stops at the floor too
        ell, rate = post_cut_scales((1e-7, 2e-7), (3e-8, 3e-8), ref=self.R_CUT,
                                    tip_floor=tip_floor, scale_floor=floor)
        self.assertEqual((ell, rate), (floor, floor))
        # features above the floor are resolved as before, never above the cut radius
        ell, rate = post_cut_scales((8e-7, 9e-7), (5e-7, 6e-7), ref=self.R_CUT,
                                    tip_floor=tip_floor, scale_floor=floor)
        self.assertEqual((ell, rate), (5e-7, 8e-7))
        ell, rate = post_cut_scales((self.nan, self.nan), (2e-6, 3e-6), ref=self.R_CUT,
                                    tip_floor=tip_floor, scale_floor=floor)
        self.assertEqual((ell, rate), (self.R_CUT, self.R_CUT))

    def test_the_floor_is_a_fraction_of_the_cut_radius(self):
        drv = SimpleNamespace(s=DriverSettings(r_cut=2e-3, post_scale_floor=0.1))
        self.assertAlmostEqual(CollapseDriver._scale_floor(drv), 2e-4, delta=1e-18)
        drv = SimpleNamespace(s=DriverSettings(r_cut=None))
        self.assertEqual(CollapseDriver._scale_floor(drv), 0.0)

    def test_settings_refuse_invalid_values(self):
        for value in (-0.1, 1.5, math.nan):
            with self.subTest(post_scale_floor=value), self.assertRaises(ValueError):
                DriverSettings(post_scale_floor=value)
        for value in (-1e-6, math.nan):
            with self.subTest(rebase_fraction=value), self.assertRaises(ValueError):
                DriverSettings(rebase_fraction=value)
            with self.subTest(precision_limit=value), self.assertRaises(ValueError):
                DriverSettings(precision_limit=value)
        for value in (-1, 1.5):
            with self.subTest(max_rescues=value), self.assertRaises(ValueError):
                DriverSettings(max_rescues=value)
        for value in (0.0, 1.5, math.nan):
            with self.subTest(cascade_restart=value), self.assertRaises(ValueError):
                DriverSettings(cascade_restart=value)
        DriverSettings(post_scale_floor=0.0, rebase_fraction=None, precision_limit=None,
                       max_rescues=0)
        DriverSettings(post_scale_floor=1.0, rebase_fraction=0.0, precision_limit=0.0,
                       cascade_restart=1.0)


def parabola(tip_z, radius, sign, r_out, n=60):
    """A free-surface chain from its tip on the axis outwards, ``z = tip_z + sign r^2/(2 radius)``
    near the tip (curvature radius ``radius``), then flat, its node spacing growing geometrically
    (so that, read as quadratic elements, no edge bulges across the axis)."""
    r = np.concatenate([np.linspace(0.0, 4 * radius, 9), np.geomspace(5 * radius, r_out, n)])
    z = tip_z + sign * np.minimum(r, 4 * radius) ** 2 / (2 * radius)
    return Chain(r, z, np.zeros_like(r), np.zeros_like(r))


class FakeMeasureProblem:
    """A post-cut problem whose free surface is two smooth caps, each with a given tip radius and
    no jet base (a cap that rises monotonically from its tip)."""

    def __init__(self, tip_radius):
        upper = parabola(-1.0, tip_radius, +1.0, 3.0)  # upward cap: z grows away from the tip
        lower = parabola(-1.1, tip_radius, -1.0, 1.0).reversed()  # edge -> downward tip
        self._chains = [lower, upper]
        self.phys = SimpleNamespace(disk_height=lambda t: -5.5, surface_tension=0.0)
        self.mesh_settings = SimpleNamespace(h_interface=0.025)
        self.remesh_count = 0

    def time(self):
        return 5.5

    def internal_time(self):
        return 0.0

    time_offset = 5.5

    def chains(self):
        return self._chains

    def observables(self):
        return {k: 0.0 for k in ("volume", "kinetic_energy", "momentum_z", "potential_energy",
                                 "dissipation", "area")}


class MeasureFloorTests(DriverHarness):
    def measure(self, tip_radius, **settings):
        pb = FakeMeasureProblem(tip_radius)
        drv, _ = self.driver(pb, **settings)
        drv.state.phase, drv.state.t_cut = "post", 5.5
        drv.state.cut_offset, drv.state.cut_internal = 5.5, 0.0
        return drv.measure()

    def test_measure_floors_the_local_scale_after_the_cut(self):
        common = dict(r_cut=1.25e-6, h_floor=1e-8, elements_per_scale=12.0)
        # a tip sharper than the floor: the floor of 0.25 r_cut
        m = self.measure(1e-7, **common)
        self.assertTrue(math.isnan(m["r_j"]) and math.isnan(m["r_jd"]))
        self.assertAlmostEqual(m["R_tip"], 1e-7, delta=1e-12)
        self.assertAlmostEqual(m["R_tipd"], 1e-7, delta=1e-12)
        self.assertAlmostEqual(m["ell"], 0.25 * 1.25e-6, delta=1e-20)
        self.assertAlmostEqual(m["h_focus"], max(1e-8, 0.25 * 1.25e-6 / 12), delta=1e-20)
        self.assertEqual(m["rate_key"], "post:--:0")
        self.assertEqual(m["tau"], 0.0)
        self.assertEqual(m["z_extent"], 5.5)
        # without the floor the tip is resolved down to elements_per_scale h_floor
        m = self.measure(1e-7, post_scale_floor=0.0, **common)
        self.assertAlmostEqual(m["ell"], 12 * 1e-8, delta=1e-20)
        # a tip above the floor is resolved at its own radius
        m = self.measure(1e-6, **common)
        self.assertAlmostEqual(m["ell"], 1e-6, delta=1e-12)

    def test_without_trimming_a_jet_neck_below_the_floor_stops_the_run(self):
        pb = FakeMeasureProblem(1e-6)
        drv, _ = self.driver(pb, r_cut=1.25e-6, h_floor=1e-8, tip_trim=False)
        drv.state.phase, drv.state.cut_offset, drv.state.cut_internal = "post", 5.5, 0.0
        m = drv.measure()
        m["fold_score"] = math.inf
        floor = 0.25 * 1.25e-6
        for neck, head, stops in ((0.9 * floor, 2e-6, True), (1.1 * floor, 2e-6, False),
                                  (1.1 * floor, 4e-6, True)):
            drv._jet_neck = lambda m, neck=neck, head=head: (neck, head, "upward")
            stop = drv._stop(m)
            with self.subTest(neck=neck, head=head):
                self.assertEqual(stop is not None and stop["reason"] == "jet-neck-approach",
                                 stops)


if __name__ == "__main__":
    unittest.main()
