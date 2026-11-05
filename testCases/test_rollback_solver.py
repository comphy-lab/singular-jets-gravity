"""Solver tests of the step rollback, the per-solve Newton tolerance, the driver's step rescue and
its restart on a coarse mesh (needs pyoomph).

A snapshot restored after a step, or after a step that failed at pyoomph's smallest step, must
reproduce the state it was taken from bit for bit, and the step taken again from it must repeat the
first one. Every Newton solve inside pyoomph's halving is held to the tolerance of its own step. A
driver step that fails is rolled back, rebuilt and retried; when the rescues are exhausted the run
stops from the restored state. A restart reinstates the offset of the absolute time and refuses
metadata that disagree with the state.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import pyoomph  # noqa: F401
except ImportError:
    pyoomph = None

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "simulationCases" / "disk_cavity.json"
DT = 2e-4
# MKL's results may differ between identical runs at the level of round-off unless its conditional
# numerical reproducibility is switched on; a step taken again from a restored state is required to
# agree to that level (in practice it agrees bit for bit)
NOISE = 1e-13


def make_problem_class(base):
    class SabotagedProblem(base):
        """Counts its Newton solves; the solves numbered in ``sabotage`` cannot certify an update,
        so they reach the iteration limit and fail."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.sabotage: set[int] | None = set()
            self.solves = 0
            self.record = []  # (dt0, dt1, residual tolerance) of every solve

        def actions_before_newton_solve(self):
            super().actions_before_newton_solve()
            self.solves += 1
            tp = self.time_pt()
            self.record.append((float(tp.dt(0)), float(tp.dt(1)), self.last_solve_tolerance))
            bad = self.sabotage is None or self.solves in self.sabotage
            self.newton_certificate_dx = -1.0 if bad else 1e-2
    return SabotagedProblem


@unittest.skipIf(pyoomph is None, "pyoomph is not installed")
class RollbackSolverTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def problem(self, name):
        from gravity_collapse.mesh import MeshSettings
        from gravity_collapse.parameters import Physics
        from gravity_collapse.problem import DiskCavityProblem

        physics = Physics.from_case(json.loads(CASE.read_text())["physics"])
        cls = make_problem_class(DiskCavityProblem)
        pb = cls(physics, mesh=MeshSettings(h_interface=0.15, h_edge=0.04, h_max=2.0,
                                            initial_interface_points=61))
        pb.set_output_directory(str(self.out / name))
        pb.quiet()
        pb.certified_tolerance = 1e-10  # the update certificate on, as the driver runs it
        return pb

    @staticmethod
    def step(pb, dt=DT, tol=1e-10):
        pb.run(pb.internal_time() + dt, timestep=dt, maxstep=dt, outstep=False,
               temporal_error=1.0, newton_solver_tolerance=tol)

    @staticmethod
    def levels(pb):
        """The current values and every stored level of every degree of freedom."""
        return np.concatenate([np.asarray(pb.get_current_dofs()[0], float)]
                              + [np.asarray(pb.get_history_dofs(k), float) for k in range(1, 7)])

    def assert_repeats(self, a, b):
        self.assertEqual(a.shape, b.shape)
        self.assertLessEqual(np.max(np.abs(a - b)) / np.max(np.abs(a)), NOISE)

    def test_a_restored_snapshot_is_exact_and_a_retaken_step_repeats_the_first(self):
        pb = self.problem("retake")
        with pb:
            pb.initialise()
            self.step(pb)
            self.step(pb)
            snap = pb.take_snapshot()
            start = self.levels(pb)
            self.step(pb)
            first, first_snap = self.levels(pb), pb.take_snapshot()
            self.assertFalse(pb.snapshot_matches(snap))
            pb.restore_snapshot(snap)
            self.assertTrue(pb.snapshot_matches(snap))
            np.testing.assert_array_equal(self.levels(pb), start)
            self.assertEqual(pb.timestepper.get_num_unsteady_steps_done(), 2)
            self.step(pb)
            self.assert_repeats(first, self.levels(pb))
            self.assertEqual(pb.internal_time(), first_snap.time)
            self.assertEqual(pb.take_snapshot().dts, first_snap.dts)

    def test_a_step_failed_at_the_smallest_step_is_rolled_back_exactly(self):
        pb = self.problem("failed")
        with pb:
            pb.initialise()
            self.step(pb)
            self.step(pb)
            snap = pb.take_snapshot()
            self.step(pb)
            clean = self.levels(pb)
            pb.restore_snapshot(snap)
            # every Newton solve fails and the first halving is below pyoomph's smallest step
            pb.sabotage = None
            pb.DTSF_minimum_dt = 0.75 * DT
            with self.assertRaises(RuntimeError):
                self.step(pb)
            self.assertIn("less than the minimum dt", pb.oomph_log_tail()[-4000:])
            # the failure left pyoomph's time moved on and the history shifted
            self.assertGreater(pb.internal_time(), snap.time)
            self.assertFalse(pb.snapshot_matches(snap))
            pb.restore_snapshot(snap)
            self.assertTrue(pb.snapshot_matches(snap))
            pb.sabotage, pb.DTSF_minimum_dt = set(), 1e-12
            self.step(pb)
            self.assert_repeats(clean, self.levels(pb))

    def test_a_snapshot_is_refused_on_another_mesh_and_exact_on_the_rebuilt_one(self):
        pb = self.problem("remeshed")
        with pb:
            pb.initialise()
            self.step(pb)
            snap = pb.take_snapshot()
            pb.force_remesh()
            with self.assertRaises(RuntimeError):
                pb.restore_snapshot(snap)
            # the rebuilt mesh and its new interface meshes
            snap = pb.take_snapshot()
            for name, (_, lengths) in snap.elemental.items():
                self.assertEqual(len(lengths), pb.get_mesh(name).nelement())
            start = self.levels(pb)
            self.step(pb)
            pb.restore_snapshot(snap)
            self.assertTrue(pb.snapshot_matches(snap))
            np.testing.assert_array_equal(self.levels(pb), start)

    def test_each_halved_retry_is_held_to_the_tolerance_of_its_own_step(self):
        pb = self.problem("tolerance")
        with pb:
            pb.initialise()
            self.step(pb)
            self.step(pb)
            pb.record.clear()
            pb.accepted_dts.clear()
            pb.residual_tolerance, pb.residual_floor = 1e-8, 1e-6
            pb.certified_tolerance = 1.0  # certificate on; the tolerance itself follows each solve
            pb.sabotage = {pb.solves + 1}  # the first solve fails, pyoomph halves the step
            self.step(pb, tol=1.0)
            (d0, p0, tol0), (d1, p1, tol1) = pb.record[:2]
            self.assertEqual((d0, p0), (DT, DT))
            self.assertAlmostEqual(tol0, 1e-6 / DT, delta=1e-18)
            self.assertEqual((d1, p1), (DT / 2, DT))
            self.assertAlmostEqual(tol1, 1e-6 / (DT / 2), delta=1e-18)  # its own step, not DT
            # the accepted sub-steps, in order, cover the step
            self.assertEqual(len(pb.accepted_dts), len(pb.record) - 1)
            self.assertEqual(pb.accepted_dts[0], DT / 2)
            # (pyoomph lands the last sub-step 1e-5 of its length past the end)
            self.assertAlmostEqual(sum(pb.accepted_dts), DT, delta=1e-5 * DT)
            for (dt0, dt1, tol) in pb.record[2:]:
                self.assertAlmostEqual(tol, 1e-6 / min(dt0, dt1), delta=1e-12 * tol)

    # ------------------------------------------------------------------ the driver

    def run_driver(self, name, sabotage, **settings):
        from gravity_collapse.driver import CollapseDriver, DriverSettings

        pb = self.problem(name)
        defaults = dict(t_end=1.0, dt0=DT, dt_max=DT, r_cut=None, field_snapshots=False,
                        state_dt=1e9, snapshot_dt=1e9)
        defaults.update(settings)
        out = self.out / f"{name}-run"
        with pb:
            pb.initialise()
            pb.sabotage = sabotage
            drv = CollapseDriver(pb, DriverSettings(**defaults), out)
            try:
                result = drv.run()
            finally:
                drv._rows.close()
                drv._events.close()
        events = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
        rows = np.loadtxt(out / "collapse.txt", comments="#", ndmin=2)
        names = (out / "collapse.txt").read_text().splitlines()[0][2:].split("\t")
        return pb, result, events, {k: rows[:, i] for i, k in enumerate(names)}, out

    @staticmethod
    def final_state(out):
        (dump,) = sorted((out / "states").glob("final_*.dump"))
        return dump, json.loads(dump.with_suffix(".json").read_text())

    def test_the_driver_rolls_back_rebuilds_and_retries_a_failed_step(self):
        # the second solve fails; with retry_floor 0.75 pyoomph gives up at its first halving
        pb, result, events, rows, _ = self.run_driver("rescued", {2}, max_steps=4,
                                                      retry_floor=0.75, max_rescues=1)
        self.assertEqual(result["stop"]["reason"], "max-steps")
        self.assertEqual(result["rescues"], 1)
        rescue = [e for e in events if e["event"] == "step-rescue"]
        self.assertEqual(len(rescue), 1)
        self.assertAlmostEqual(rescue[0]["dt_retry"], 0.4 * DT, delta=1e-18)
        self.assertEqual(result["remesh_count"], 1)
        # the retried step starts where the first step ended and has the retry's length
        np.testing.assert_allclose(rows["dt"][1:3], [DT, 0.4 * DT], rtol=1e-9)
        self.assertTrue(np.all(np.diff(rows["time"]) > 0))
        np.testing.assert_array_equal(rows["rescues"][1:], [0, 1, 1, 1][:len(rows) - 1])
        np.testing.assert_array_equal(rows["substeps"][1:], 1)

    def test_exhausted_rescues_stop_from_the_restored_state(self):
        sabotage = set(range(2, 100))
        pb, result, events, rows, out = self.run_driver("exhausted", sabotage, max_steps=4,
                                                        retry_floor=0.75, max_rescues=1)
        self.assertEqual(result["stop"]["reason"], "newton-failure-after-rescues")
        self.assertEqual(result["stop"]["rescues"], 1)
        # the last Newton update of the failed attempt is recorded (the certificate refused it)
        self.assertTrue(np.isfinite(result["stop"]["newton_dx"]))
        rescue = [e for e in events if e["event"] == "step-rescue"]
        self.assertEqual(len(rescue), 1)
        self.assertTrue(np.isfinite(rescue[0]["newton_du"]))
        dump, final = self.final_state(out)
        # the final state is the state the failed step started from, after one step of DT
        self.assertEqual(final["time"], rows["time"][-1])
        self.assertAlmostEqual(final["time"], DT, delta=1e-15)
        fresh = self.problem("reload")
        with fresh:
            fresh.initialise()
            fresh.load_state(str(dump), quiet=True)
            self.assertEqual(fresh.time(), final["time"])
            self.assertTrue(np.all(np.isfinite(self.levels(fresh)[:fresh.ndof()])))

    def test_a_restart_reinstates_the_offset_and_refuses_mismatched_metadata(self):
        from gravity_collapse.driver import CollapseDriver, DriverSettings

        # rebase before every step that follows the first, so the state holds a non-zero offset
        pb, result, _, rows, out = self.run_driver("restart", set(), max_steps=3,
                                                   rebase_fraction=1e-30)
        self.assertGreater(result["time_rebases"], 0)
        dump, meta = self.final_state(out)
        self.assertNotEqual(meta["time_offset"], 0.0)
        fresh = self.problem("restarted")
        with fresh:
            fresh.initialise()
            fresh.load_state(str(dump), quiet=True)
            drv = CollapseDriver(fresh, DriverSettings(r_cut=None), self.out / "restarted-run")
            try:
                drv.restore(meta)
                self.assertEqual(fresh.time_offset, meta["time_offset"])
                self.assertEqual(fresh.internal_time(), meta["internal_time"])
                self.assertEqual(fresh.time(), meta["time"])
                self.assertEqual(drv.state.step, meta["step"])
                with self.assertRaises(ValueError):
                    drv.restore(dict(meta, time_offset=meta["time_offset"] + 1e-3))
            finally:
                drv._rows.close()
                drv._events.close()


if __name__ == "__main__":
    unittest.main()
