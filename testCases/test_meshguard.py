"""Mesh validity checks, the repair of folded elements and the damped Newton guess."""

import unittest

import numpy as np

from gravity_collapse.meshguard import (GAUSS, NodalState, folded_elements, min_jacobian_ratio,
                                        orientation, p2_determinants, sliver_area,
                                        straightening_shifts)


def straight_triangle(p0, p1, p2):
    """Node positions of a straight six-node triangle (vertices, then midsides 01, 12, 20)."""
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    return np.array([p0, p1, p2, (p0 + p1) / 2, (p1 + p2) / 2, (p2 + p0) / 2], dtype=float)


class DeterminantTests(unittest.TestCase):
    def test_straight_triangle_has_twice_its_area_everywhere(self):
        xy = straight_triangle((0, 0), (2, 0), (0, 1))
        det = p2_determinants(xy, np.arange(6)[None, :], "all")
        # local (s1, s2) maps node 0 at s1 = 1 and node 1 at s2 = 1: |det| is twice the area
        np.testing.assert_allclose(np.abs(det), 2.0, rtol=1e-13)
        self.assertEqual(det.shape, (1, len(GAUSS) + 6))

    def test_gauss_points_lie_inside_the_reference_triangle(self):
        self.assertTrue(np.all(GAUSS > 0) and np.all(GAUSS.sum(axis=1) < 1))

    def test_orientation_follows_the_majority(self):
        xy = straight_triangle((0, 0), (1, 0), (0, 1))
        tri = np.arange(6)[None, :]
        flipped = tri[:, [1, 0, 2, 3, 5, 4]]
        self.assertEqual(orientation(xy, tri), -orientation(xy, flipped))


class FoldRepairTests(unittest.TestCase):
    def setUp(self):
        # two triangles sharing edge (1, 2); edge (0, 1) of the first is a free-surface edge
        self.xy = np.array([[0, 0], [1, 0], [0, 1], [0.5, 0], [0.5, 0.5], [0, 0.5],
                            [1, 1], [1, 0.5], [0.5, 1]], dtype=float)
        self.tri = np.array([[0, 1, 2, 3, 4, 5], [1, 6, 2, 7, 8, 4]])
        self.on_interface = np.zeros(len(self.xy), dtype=bool)
        self.on_interface[[0, 1, 3]] = True

    def test_valid_mesh_has_no_folded_element(self):
        self.assertEqual(len(folded_elements(self.xy, self.tri)), 0)

    def test_a_midside_pushed_across_the_element_folds_it_and_straightening_repairs_it(self):
        xy = self.xy.copy()
        xy[3] = [0.5, 0.9]  # the surface edge's midside crosses towards the opposite vertex
        self.assertEqual(folded_elements(xy, self.tri).tolist(), [0])
        shifts = straightening_shifts(xy, self.tri, [0], self.on_interface)
        self.assertIn(3, shifts)
        np.testing.assert_allclose(xy[3] + shifts[3], [0.5, 0.0])
        self.assertAlmostEqual(sliver_area(xy, self.tri, shifts, self.on_interface),
                               2.0 / 3.0 * 0.9 * 1.0)
        for k, d in shifts.items():
            xy[k] += d
        self.assertEqual(len(folded_elements(xy, self.tri)), 0)

    def test_a_surface_midside_off_a_surface_edge_is_left_alone(self):
        on_interface = self.on_interface.copy()
        on_interface[1] = False  # edge (0, 1) is no longer a surface edge, yet its midside is
        xy = self.xy.copy()
        xy[3] = [0.5, 0.9]
        self.assertNotIn(3, straightening_shifts(xy, self.tri, [0], on_interface))

    def test_jacobian_ratio_is_one_unchanged_and_negative_when_inverted(self):
        self.assertAlmostEqual(min_jacobian_ratio(self.xy, self.xy, self.tri), 1.0)
        bad = self.xy.copy()
        bad[2] = [0.0, -1.0]  # vertex 2 through edge (0, 1): the first element turns inside out
        bad[4] = (bad[1] + bad[2]) / 2
        bad[5] = (bad[2] + bad[0]) / 2
        self.assertLess(min_jacobian_ratio(bad, self.xy, self.tri), 0.0)


class FakeMesh:
    """save_nodal_state layout for two nodes, ntstorage 3, two values each."""

    def __init__(self):
        nt = 3
        self.nt = nt
        blocks = []
        for k in range(2):
            x = [10.0 * k + t for t in range(nt)]
            y = [20.0 * k + t for t in range(nt)]
            lag = [100.0 + k, 200.0 + k]
            vals = [1000.0 + 10 * v + t for v in range(2) for t in range(nt)]
            blocks.append(x + y + lag + vals)
        self.data = [v for b in blocks for v in b]
        self.lengths = [len(b) for b in blocks]

    def save_nodal_state(self):
        return list(self.data), list(self.lengths)

    def load_nodal_state(self, data, lengths):
        self.data, self.lengths = list(data), list(lengths)

    def node_pt(self, i):
        nt = self.nt

        class Node:
            def ntstorage(self):
                return nt
        return Node()


class NodalStateTests(unittest.TestCase):
    def test_layout_and_shift(self):
        mesh = FakeMesh()
        st = NodalState(mesh)
        np.testing.assert_array_equal(st.positions(0), [[0, 0], [10, 20]])
        np.testing.assert_array_equal(st.positions(2), [[2, 2], [12, 22]])
        np.testing.assert_array_equal(st.lagrangian(), [[100, 200], [101, 201]])
        st.shift({1: np.array([0.5, -1.0])})
        st.load(mesh)
        again = NodalState(mesh)
        # every history level and the Lagrangian coordinate move by the same displacement
        np.testing.assert_array_equal(again.positions(0), [[0, 0], [10.5, 19]])
        np.testing.assert_array_equal(again.positions(2), [[2, 2], [12.5, 21]])
        np.testing.assert_array_equal(again.lagrangian(), [[100, 200], [101.5, 200]])
        # the values are untouched
        self.assertEqual(again.data[again.starts[1] + 8], 1000.0)


class FakeGuessProblem:
    """Just enough of DiskCavityProblem for _damped_ratio: dofs and a volume-ratio law."""

    guard_guess = True
    guess_min_jacobian = 0.05
    guess_halvings = 4

    def __init__(self, jac):
        self.jac = jac
        self.dofs = None

    def _set_guess(self, h1, h2, ratio):
        from gravity_collapse.problem import DiskCavityProblem
        return DiskCavityProblem._set_guess(self, h1, h2, ratio)

    def set_current_dofs(self, d):
        self.dofs = np.asarray(d)

    def guess_jacobian(self):
        return self.jac(self.dofs)


try:
    import pyoomph  # noqa: F401
except ImportError:
    pyoomph = None


@unittest.skipIf(pyoomph is None, "pyoomph is not installed")
class DampedGuessTests(unittest.TestCase):
    def ratio(self, jac, full=1.0):
        from gravity_collapse.problem import DiskCavityProblem
        pb = FakeGuessProblem(jac)
        h1, h2 = np.array([1.0]), np.array([0.0])
        r = DiskCavityProblem._damped_ratio(pb, h1, h2, full)
        return r, pb.dofs

    def test_a_valid_guess_keeps_the_full_ratio(self):
        r, dofs = self.ratio(lambda d: 1.0)
        self.assertEqual(r, 1.0)
        np.testing.assert_array_equal(dofs, [2.0])

    def test_an_inverting_guess_is_halved_until_valid(self):
        # the volume ratio falls linearly with the extrapolation and vanishes at ratio 0.5
        r, dofs = self.ratio(lambda d: 1.0 - 2.0 * (d[0] - 1.0))
        self.assertEqual(r, 0.25)
        np.testing.assert_array_equal(dofs, [1.25])

    def test_an_always_invalid_guess_falls_back_to_the_last_solution(self):
        r, dofs = self.ratio(lambda d: -1.0 if d[0] > 1.0 else 0.5)
        self.assertEqual(r, 0.0)
        np.testing.assert_array_equal(dofs, [1.0])

    def test_a_poor_converged_mesh_lowers_the_threshold(self):
        # the last solution is at 0.04, the full guess at 0.03 (> half of 0.04): keep it
        r, _ = self.ratio(lambda d: 0.04 - 0.01 * (d[0] - 1.0))
        self.assertEqual(r, 1.0)

    def test_a_non_finite_guess_is_not_set(self):
        r, dofs = self.ratio(lambda d: 1.0, full=float("inf"))
        self.assertEqual(r, 0.0)
        np.testing.assert_array_equal(dofs, [1.0])


class FakeNewtonProblem:
    """Just enough of DiskCavityProblem for _backtrack_inverting_update."""

    newton_backtracks = 6

    def __init__(self, old, new, jac):
        self._dofs_before = np.asarray(old, dtype=float)
        self.dofs = np.asarray(new, dtype=float)
        self.jac = jac
        self.backtracked_updates = 0

    def get_current_dofs(self):
        # as pyoomph's binding: (values, is_positional)
        return np.array(self.dofs), np.zeros(len(self.dofs), dtype=bool)

    def _dof_values(self):
        from gravity_collapse.problem import DiskCavityProblem
        return DiskCavityProblem._dof_values(self)

    def set_current_dofs(self, d):
        self.dofs = np.asarray(d, dtype=float)

    def guess_jacobian(self):
        return self.jac(self.dofs)


@unittest.skipIf(pyoomph is None, "pyoomph is not installed")
class BacktrackTests(unittest.TestCase):
    def run_update(self, jac, old=(0.0,), new=(1.0,)):
        from gravity_collapse.problem import DiskCavityProblem
        pb = FakeNewtonProblem(old, new, jac)
        DiskCavityProblem._backtrack_inverting_update(pb)
        return pb

    def test_a_valid_update_is_kept(self):
        pb = self.run_update(lambda d: 1.0)
        np.testing.assert_array_equal(pb.dofs, [1.0])
        self.assertEqual(pb.backtracked_updates, 0)
        self.assertIsNone(pb._dofs_before)

    def test_an_inverting_update_is_halved_until_valid(self):
        pb = self.run_update(lambda d: 0.3 - d[0])  # valid below 0.3
        np.testing.assert_array_equal(pb.dofs, [0.25])
        self.assertEqual(pb.backtracked_updates, 1)

    def test_a_hopeless_update_ends_at_the_smallest_step(self):
        pb = self.run_update(lambda d: -1.0)
        np.testing.assert_array_equal(pb.dofs, [1.0 / 64.0])


@unittest.skipIf(pyoomph is None, "pyoomph is not installed")
class SolverFallbackTests(unittest.TestCase):
    def test_a_missing_mkl_keeps_the_default_solver(self):
        import importlib
        import sys
        import gravity_collapse.linsolve as linsolve
        from gravity_collapse.mesh import MeshSettings
        from gravity_collapse.parameters import Physics
        from gravity_collapse.problem import DiskCavityProblem

        class NoMKL:
            """pyoomph's Pardiso module, as it fails without MKL."""

            def find_spec(self, name, path=None, target=None):
                if name == "pyoomph.solvers.pardiso":
                    raise RuntimeError("Pardiso not found")
                return None

        available = linsolve.GuardedPardisoSolver is not None  # MKL present in this environment
        saved = sys.modules.pop("pyoomph.solvers.pardiso", None)
        finder = NoMKL()
        sys.meta_path.insert(0, finder)
        try:
            importlib.reload(linsolve)
            self.assertIsNone(linsolve.GuardedPardisoSolver)
            physics = Physics(froude=5.1, weber=None, reynolds=2e4)
            pb = DiskCavityProblem(physics, mesh=MeshSettings())
            self.assertNotEqual(type(pb._lasolver).__name__, "GuardedPardisoSolver")
        finally:
            sys.meta_path.remove(finder)
            if saved is not None:
                sys.modules["pyoomph.solvers.pardiso"] = saved
            importlib.reload(linsolve)
        # the cleanup restores whatever the environment provides
        self.assertEqual(linsolve.GuardedPardisoSolver is not None, available)


if __name__ == "__main__":
    unittest.main()
