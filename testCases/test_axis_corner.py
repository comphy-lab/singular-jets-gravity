"""Tests of the free surface where it meets the axis: the caps of the cut, the symmetry condition
at the surface node on the axis, and the transfer across the cut of the corners it creates.

The free surface is a spline through its nodes, whose tangent at the axis follows the chord to the
next node; the caps of the cut end in a flat top on the axis, so that the new surface meets the
axis at right angles. The kinematic condition tests the surface node on the axis with a weight that
vanishes with ``r``; the symmetry condition makes the surface meet the axis at right angles instead
(:class:`~gravity_collapse.problem.FreeSurfaceMeetsAxis`). The solver tests (they need pyoomph)
drive a column of liquid whose axial velocity is a little larger within one element of the axis
than elsewhere, and compare the surface at the axis with and without the condition.
"""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gravity_collapse.driver import CollapseDriver, corners_missing_from
from gravity_collapse.geometry import cap_point_count, plan_cut

try:
    import pyoomph  # noqa: F401
except ImportError:
    pyoomph = None


def neck_chain(a: float = 2.0, r_n: float = 0.001):
    """A pre-pinch chain from the disk edge side to the wall, with its neck at ``z = -0.5``."""
    z = np.linspace(-1.0, 0.0, 2001)
    r = r_n + a * (z + 0.5) ** 2
    return r, z


def flat_top_cap_volume(r0: float, height: float, flat: float) -> float:
    """Revolved volume between the splice height and a cap of width ``r0`` and height ``height``
    with a flat top ``flat`` wide on the axis: a quarter ellipse of the remaining width."""
    w = r0 - flat
    return math.pi * height * (flat**2 + w * (0.5 * math.pi * flat + 2.0 * w / 3.0))


class CutCapTests(unittest.TestCase):
    def setUp(self):
        self.r, self.z = neck_chain()
        self.neck = int(np.argmin(self.r))

    def test_the_caps_meet_the_axis_at_right_angles(self):
        for spacing in (None, 1e-3, 2e-4):
            plan = plan_cut(self.r, self.z, self.neck, r_cut=0.01, spacing=spacing)
            with self.subTest(spacing=spacing):
                lower, upper = np.asarray(plan.lower), np.asarray(plan.upper)
                # the last chord of each cap, from the axis to the next point, is level
                self.assertEqual(lower[-1, 0], 0.0)
                self.assertEqual(upper[0, 0], 0.0)
                self.assertGreater(lower[-2, 0], 0.0)
                self.assertGreater(upper[1, 0], 0.0)
                self.assertEqual(lower[-1, 1], lower[-2, 1])
                self.assertEqual(upper[0, 1], upper[1, 1])

    def test_the_caps_run_monotonically_from_the_splice_to_the_axis(self):
        plan = plan_cut(self.r, self.z, self.neck, r_cut=0.01, spacing=5e-4)
        lower = np.asarray(plan.lower)
        splice = next(i for i in range(len(lower) - 1, -1, -1)
                      if lower[i, 0] >= plan.r_splice_lower)
        cap = lower[splice:]  # the splice, the cap's points and the downward tip on the axis
        self.assertGreater(len(cap), 8 + 2)
        self.assertTrue(np.all(np.diff(cap[:, 1]) >= 0.0))  # rising towards the downward tip
        self.assertTrue(np.all(np.diff(cap[:, 0]) < 0.0))  # and closing onto the axis

    def test_with_a_spacing_the_points_are_about_that_far_apart(self):
        spacing = 5e-4
        plan = plan_cut(self.r, self.z, self.neck, r_cut=0.01, spacing=spacing)
        upper = np.asarray(plan.upper)
        k = next(i for i in range(len(upper)) if upper[i, 0] >= plan.r_splice_upper)
        cap = upper[:k + 1]
        gaps = np.hypot(np.diff(cap[:, 0]), np.diff(cap[:, 1]))
        self.assertLess(gaps.max(), 1.2 * spacing)
        self.assertGreater(len(cap), 8 + 2)
        # without a spacing: the minimum count, eight points and the axis
        coarse = np.asarray(plan_cut(self.r, self.z, self.neck, r_cut=0.01).upper)
        k = next(i for i in range(len(coarse)) if coarse[i, 0] >= plan.r_splice_upper)
        self.assertEqual(k, 9)

    def test_the_point_count_follows_the_spacing_within_its_bounds(self):
        self.assertEqual(cap_point_count(0.01, 0.005, None), 8)
        self.assertEqual(cap_point_count(0.01, 0.005, 1e-3), 16)
        self.assertEqual(cap_point_count(0.01, 0.02, 1e-3), 32)
        self.assertEqual(cap_point_count(0.01, 0.005, 1e-2), 8)
        self.assertEqual(cap_point_count(0.01, 0.005, 1e-5), 64)

    def test_the_removed_gas_is_the_neck_less_the_caps(self):
        spacing = 1e-4
        plan = plan_cut(self.r, self.z, self.neck, r_cut=0.01, spacing=spacing)
        nr, nz = (np.asarray(v) for v in plan.neck)
        neck = float(np.sum(math.pi * 0.5 * (nr[1:] ** 2 + nr[:-1] ** 2) * np.diff(nz)))
        caps = 0.0
        for chain, r0, z_tip in ((plan.lower, plan.r_splice_lower, plan.z_lower_tip),
                                 (plan.upper, plan.r_splice_upper, plan.z_upper_tip)):
            c = np.asarray(chain)
            z0 = float(c[np.argmin(np.abs(c[:, 0] - r0)), 1])
            n = cap_point_count(r0, abs(z_tip - z0), spacing)
            caps += flat_top_cap_volume(r0, abs(z_tip - z0), r0 / n)
        self.assertAlmostEqual(plan.gas_volume_removed, neck - caps, delta=2e-3 * caps)
        self.assertGreater(plan.gas_volume_removed, 0.0)


class FakeMesh:
    """An interface mesh with corners (co-dimension-2 meshes) and the number of its boundary
    elements on each boundary."""

    def __init__(self, corners=(), elements=None):
        self._interfacemeshes = {c: SimpleNamespace(name=c) for c in corners}
        self.elements = dict(elements or {})
        self._names = list(self.elements)

    def get_boundary_index(self, name):
        if name not in self._names:
            raise KeyError(name)
        return self._names.index(name)

    def nboundary_element(self, index):
        return self.elements[self._names[index]]


class FakeBulk:
    def __init__(self, interfaces):
        self._interfacemeshes = dict(interfaces)

    def get_mesh(self, name, return_None_if_not_found=False):
        return self._interfacemeshes.get(name)


class CornerTransferTests(unittest.TestCase):
    def test_corners_the_old_mesh_lacks_are_found(self):
        old = FakeBulk({"interface": FakeMesh(elements={"axis": 0, "disk": 1, "wall": 1})})
        new = FakeBulk({"interface": FakeMesh(corners=("axis", "disk"),
                                              elements={"axis": 2, "disk": 1, "wall": 1})})
        found = corners_missing_from(old, new)
        self.assertEqual([c for _, c in found], ["axis"])
        self.assertIs(found[0][0], new._interfacemeshes["interface"])
        # an old interface without that boundary at all, or no old interface
        old = FakeBulk({"interface": FakeMesh(elements={"disk": 1})})
        self.assertEqual([c for _, c in corners_missing_from(old, new)], ["axis"])
        self.assertEqual(sorted(c for _, c in corners_missing_from(FakeBulk({}), new)),
                         ["axis", "disk"])

    def test_corners_present_on_both_sides_are_transferred(self):
        old = FakeBulk({"interface": FakeMesh(elements={"axis": 2, "disk": 1})})
        new = FakeBulk({"interface": FakeMesh(corners=("axis", "disk"),
                                              elements={"axis": 2, "disk": 1})})
        self.assertEqual(corners_missing_from(old, new), [])

    def test_the_located_interpolator_leaves_them_out_and_puts_them_back(self):
        seen = []

        class Base:
            def __init__(self, old, new):
                self.old, self.new = old, new
                self.bulk_locate_boundaries = set()

            def interpolate(self):
                seen.append(sorted(self.new._interfacemeshes["interface"]._interfacemeshes))
                if self.fail:
                    raise RuntimeError("interpolation failed")

        driver = SimpleNamespace(pb=SimpleNamespace(mesh_interpolator=Base))
        cls = CollapseDriver._located_interpolator(driver)
        old = FakeBulk({"interface": FakeMesh(elements={"axis": 0, "disk": 1})})
        for fail in (False, True):
            new = FakeBulk({"interface": FakeMesh(corners=("axis", "disk"),
                                                  elements={"axis": 2, "disk": 1})})
            interp = cls(old, new)
            interp.fail = fail
            with self.subTest(fail=fail):
                self.assertEqual(interp.bulk_locate_boundaries, {"interface", "axis"})
                if fail:
                    with self.assertRaises(RuntimeError):
                        interp.interpolate()
                else:
                    interp.interpolate()
                self.assertEqual(seen[-1], ["disk"])  # the new corner is left out of the transfer
                self.assertEqual(sorted(new._interfacemeshes["interface"]._interfacemeshes),
                                 ["axis", "disk"])  # and put back afterwards


def column_problem(meets_axis: bool, n: int, spike: float):
    """A liquid column ``r <= 1``, ``-1 <= z <= 0``, with a free surface on top that ends on the
    axis, fed from below with the axial velocity ``1 + spike exp(-(r/w)^2)``, ``w`` half an
    element: the liquid within an element of the axis rises faster than the rest."""
    from pyoomph import Problem
    from pyoomph.equations.ALE import HyperelasticSmoothedMesh
    from pyoomph.equations.generic import (AxisymmetryBC, DirichletBC, InitialCondition,
                                           IntegralObservables)
    from pyoomph.equations.navier_stokes import NavierStokesEquations, NavierStokesFreeSurface
    from pyoomph.expressions import exp, var
    from pyoomph.meshes.simplemeshes import RectangularQuadMesh

    from gravity_collapse.problem import FreeSurfaceMeetsAxis

    w = 0.5 / n
    inflow = 1.0 + spike * exp(-(var("coordinate_x") / w) ** 2)

    class Column(Problem):
        def define_problem(self):
            self.set_coordinate_system("axisymmetric")
            self.add_mesh(RectangularQuadMesh(size=[1.0, 1.0], lower_left=[0, -1.0], N=[n, n],
                                              split_in_tris="alternate_left", name="liquid"))
            eqs = NavierStokesEquations(mass_density=1, dynamic_viscosity=1e-3)
            eqs += HyperelasticSmoothedMesh()
            eqs += InitialCondition(velocity_y=inflow)
            eqs += IntegralObservables(volume=1)
            eqs += AxisymmetryBC() @ "left"
            eqs += DirichletBC(velocity_x=0, velocity_y=inflow, mesh_y=True) @ "bottom"
            eqs += DirichletBC(velocity_x=0, mesh_x=True) @ "right"
            surface = NavierStokesFreeSurface(surface_tension=0)
            if meets_axis:
                surface += FreeSurfaceMeetsAxis() @ "left"
            eqs += surface @ "top"
            self.add_equations(eqs @ "liquid")

    return Column()


@unittest.skipIf(pyoomph is None, "pyoomph is not installed")
class FreeSurfaceMeetsAxisTests(unittest.TestCase):
    N = 8
    SPIKE = 0.3
    DT = 0.02
    STEPS = 5

    @classmethod
    def setUpClass(cls):
        from gravity_collapse.meshguard import boundary_mask

        cls.results = {}
        for meets_axis in (False, True):
            tmp = tempfile.TemporaryDirectory()
            pb = column_problem(meets_axis, cls.N, cls.SPIKE)
            pb.set_output_directory(str(Path(tmp.name) / "column"))
            pb.quiet()
            with pb:
                pb.initialise()
                bulk = pb.get_mesh("liquid")
                v0 = float(bulk.evaluate_observable("volume"))
                pb.run(cls.DT * cls.STEPS, timestep=cls.DT, maxstep=cls.DT, outstep=False,
                       temporal_error=1.0)
                v1 = float(bulk.evaluate_observable("volume"))
                idx = bulk.get_nodal_field_indices()
                nodes = list(bulk.nodes())
                xy = np.array([(nd.x(0), nd.x(1)) for nd in nodes])
                uz = np.array([nd.value(idx["velocity_y"]) for nd in nodes])
                top = boundary_mask(bulk, xy, "top")
                order = np.argsort(xy[top, 0])
                cls.results[meets_axis] = {"surface": xy[top][order], "uz": uz[top][order],
                                           "volume_change": v1 - v0}
            tmp.cleanup()

    def slope(self, meets_axis):
        """The tangent of the first surface element at the axis, from its three nodes:
        ``(-3 z0 + 4 z1 - z2) / (r2 - r0)``."""
        s = self.results[meets_axis]["surface"]
        return float((-3 * s[0, 1] + 4 * s[1, 1] - s[2, 1]) / (s[2, 0] - s[0, 0]))

    def test_without_the_condition_the_node_on_the_axis_leads(self):
        # the liquid on the axis rises faster, and nothing keeps the surface meeting the axis at
        # right angles: the first element tilts into a cone
        self.assertLess(self.slope(False), -1e-2)

    def test_with_it_the_surface_meets_the_axis_at_right_angles(self):
        # to the order of the node's remaining r-weighted kinematic term, the square of the
        # element length (an eighth here) times the mismatch, against a tangent of order one
        self.assertLess(abs(self.slope(True)), 1e-3)
        self.assertLess(abs(self.slope(True)), 1e-2 * abs(self.slope(False)))

    def test_the_volume_budget_is_kept(self):
        # the inflow through the bottom over the run, against the change of the revolved volume
        r = np.linspace(0.0, 1.0, 20001)
        w = 0.5 / self.N
        q = np.trapezoid(2 * math.pi * r * (1.0 + self.SPIKE * np.exp(-(r / w) ** 2)), r)
        inflow = q * self.DT * self.STEPS
        for meets_axis in (False, True):
            with self.subTest(meets_axis=meets_axis):
                change = self.results[meets_axis]["volume_change"]
                self.assertAlmostEqual(change / inflow, 1.0, delta=1e-3)
        self.assertAlmostEqual(self.results[True]["volume_change"],
                               self.results[False]["volume_change"],
                               delta=1e-4 * abs(self.results[False]["volume_change"]))

    def test_away_from_the_axis_the_surface_is_unchanged(self):
        a, b = self.results[False]["surface"], self.results[True]["surface"]
        far = a[:, 0] > 3.0 / self.N
        self.assertTrue(far.any())
        np.testing.assert_allclose(a[far, 1], b[far, 1], atol=1e-3 / self.N)


if __name__ == "__main__":
    unittest.main()
