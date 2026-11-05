"""Solver test of the time rebase on a coarse mesh (needs pyoomph).

A run rebased twice (the second time with a non-zero offset, so that pyoomph's time keeps a rounding
remainder) must match an identical run without rebase to round-off. A state written after a rebase
must restore the offset, pyoomph's time and the step history; a state that stored the offset under
its earlier name must restore it through that name, and a state written without the offset (by an
older version of the problem) must load with a zero offset.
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


@unittest.skipIf(pyoomph is None, "pyoomph is not installed")
class TimeRebaseSolverTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def problem(self, name):
        from gravity_collapse.mesh import MeshSettings
        from gravity_collapse.parameters import Physics
        from gravity_collapse.problem import DiskCavityProblem

        physics = Physics.from_case(json.loads(CASE.read_text())["physics"])
        pb = DiskCavityProblem(physics, mesh=MeshSettings(h_interface=0.15, h_edge=0.04, h_max=2.0,
                                                          initial_interface_points=61))
        pb.set_output_directory(str(self.out / name))
        pb.quiet()
        return pb

    @staticmethod
    def step(pb):
        pb.run(pb.internal_time() + DT, timestep=DT, maxstep=DT, outstep=False,
               temporal_error=1.0, newton_solver_tolerance=1e-10)

    @staticmethod
    def levels(pb):
        return np.concatenate([np.asarray(pb.get_current_dofs()[0], float),
                               np.asarray(pb.get_history_dofs(1), float),
                               np.asarray(pb.get_history_dofs(2), float)])

    @staticmethod
    def dts(pb):
        tp = pb.time_pt()
        return [float(tp.dt(i)) for i in range(tp.ndt())]

    def run_steps(self, name, rebase_before=(), steps=4, save_before=None):
        pb = self.problem(name)
        info = []
        with pb:
            pb.initialise()
            self.assertEqual(list(pb.get_global_parameter_names()), ["_time_offset"])
            for k in range(steps):
                if k in rebase_before:
                    absolute, dts = pb.time(), self.dts(pb)
                    info.append(pb.rebase_time())
                    self.assertEqual(pb.time(), absolute)
                    self.assertEqual(self.dts(pb), dts)
                if k == save_before:
                    pb.save_state(str(self.out / f"{name}.dump"), quiet=True)
                self.step(pb)
            return self.levels(pb), pb.time(), pb.time_offset, info

    def test_a_rebased_run_matches_a_run_without_rebase(self):
        plain, t_plain, offset_plain, _ = self.run_steps("plain")
        rebased, t_rebased, offset, info = self.run_steps("rebased", rebase_before=(1, 3))
        self.assertEqual(offset_plain, 0.0)
        self.assertEqual(offset, info[1]["offset_after"])
        self.assertNotEqual(info[1]["offset_before"], 0.0)
        self.assertAlmostEqual(t_rebased, t_plain, delta=1e-15)
        self.assertEqual(plain.shape, rebased.shape)
        difference = np.max(np.abs(rebased - plain)) / np.max(np.abs(plain))
        self.assertLess(difference, 1e-12)

    def test_a_state_restores_the_offset_and_a_state_without_one_loads_with_zero(self):
        _, _, _, info = self.run_steps("saved", rebase_before=(1, 2), steps=3, save_before=2)
        written = info[1]  # the state was written right after the second rebase
        pb = self.problem("loaded")
        with pb:
            pb.initialise()
            pb.load_state(str(self.out / "saved.dump"), quiet=True)
            self.assertEqual(pb.time_offset, written["offset_after"])
            self.assertEqual(pb.internal_time(), written["internal_after"])
            self.assertEqual(self.dts(pb), [DT, DT])
            # an older state: the same problem written without the offset parameter
            pb._legacy_state = True
            try:
                pb.save_state(str(self.out / "legacy.dump"), quiet=True)
            finally:
                pb._legacy_state = False
            # a development state: the offset stored under its earlier name
            pb._state_alias = "time_offset"
            try:
                pb.save_state(str(self.out / "alias.dump"), quiet=True)
            finally:
                pb._state_alias = None
        from gravity_collapse.problem import TIME_OFFSET, TIME_OFFSET_ALIAS, state_stores_parameter
        self.assertTrue(state_stores_parameter(self.out / "alias.dump", TIME_OFFSET_ALIAS))
        self.assertFalse(state_stores_parameter(self.out / "alias.dump", TIME_OFFSET))
        self.assertFalse(state_stores_parameter(self.out / "saved.dump", TIME_OFFSET_ALIAS))
        aliased = self.problem("aliased")
        with aliased:
            aliased.initialise()
            aliased.load_state(str(self.out / "alias.dump"), quiet=True)
            self.assertEqual(aliased.time_offset, written["offset_after"])
            self.assertEqual(aliased.internal_time(), written["internal_after"])
            # no stray parameter under the earlier name
            self.assertEqual(list(aliased.get_global_parameter_names()), ["_time_offset"])
        legacy = self.problem("legacy")
        with legacy:
            legacy.initialise()
            # setting the offset moves the absolute time: the disk edge follows at once
            legacy.set_time_offset(0.25)
            edge = legacy.chains()[0]
            self.assertAlmostEqual(float(edge.z[0]), legacy.phys.disk_height(0.25), delta=1e-14)
            legacy.load_state(str(self.out / "legacy.dump"), quiet=True)
            self.assertEqual(legacy.time_offset, 0.0)
            self.assertEqual(legacy.internal_time(), written["internal_after"])


if __name__ == "__main__":
    unittest.main()
