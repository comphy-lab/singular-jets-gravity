"""Software tests of the free-surface geometry helpers (no pyoomph needed)."""

import math
import unittest

import numpy as np

from gravity_collapse.geometry import (Chain, alpha_from_weber_slope, cavity_wall_flux, find_neck,
                                       jet_base, local_slope, plan_cut)


def neck_chain(r_n=0.01, R=0.5, z_n=-2.0, n=401):
    """A parabolic neck r = r_n + (z - z_n)^2/(2R) from the disk edge upwards."""
    z = np.linspace(z_n - 1.0, z_n + 1.0, n)
    r = np.minimum(r_n + (z - z_n) ** 2 / (2 * R), 0.9)
    r[0] = 1.0  # the disk edge
    ur = -0.5 * np.ones(n)
    return Chain(r, z, ur, np.zeros(n))


class NeckTests(unittest.TestCase):
    def test_parabolic_neck_radius_position_and_curvature(self):
        neck = find_neck(neck_chain(r_n=0.01, R=0.5))
        self.assertIsNotNone(neck)
        self.assertAlmostEqual(neck.r_n, 0.01, delta=2e-4)
        self.assertAlmostEqual(neck.z_n, -2.0, delta=5e-3)
        self.assertAlmostEqual(neck.R_z, 0.5, delta=0.02)
        self.assertAlmostEqual(neck.ur_n, -0.5)

    def test_axial_curvature_survives_a_wiggling_node(self):
        # a slender neck sampled at the mesh scale, with one node displaced inwards near the
        # minimum: the fit window must not end at the first non-monotone node
        c = neck_chain(r_n=0.01, R=0.05, n=801)
        clean = find_neck(c).R_z
        i = int(np.argmin(c.r[1:]) + 1)
        c.r[i + 3] -= 0.002 * (c.r[i + 3] - 0.01)
        wiggly = find_neck(c).R_z
        self.assertAlmostEqual(clean, 0.05, delta=0.002)
        self.assertAlmostEqual(wiggly, clean, delta=0.02 * clean)

    def test_disk_edge_is_not_a_neck(self):
        z = np.linspace(0, 1, 50)
        c = Chain(np.ones(50), z, np.zeros(50), np.zeros(50))
        self.assertIsNone(find_neck(c))


class JetBaseTests(unittest.TestCase):
    def test_base_of_a_jet_standing_above_a_trough(self):
        # tip on the axis at z = 1, surface going down to a trough at r = 0.1, z = 0, then up
        s = np.linspace(0, 1, 201)
        r = 0.4 * s
        z = 1.0 - 10 * s + 25 * s**2  # minimum at s = 0.2: r = 0.08, z = 0
        c = Chain(r, z, np.zeros_like(r), np.ones_like(r))
        jb = jet_base(c, r_search=0.5, rise_tol=1e-3)
        self.assertTrue(jb.jet_born)
        self.assertAlmostEqual(jb.r_j, 0.08, delta=2e-3)
        self.assertAlmostEqual(jb.z_b, 0.0, delta=1e-3)

    def test_no_jet_while_the_tip_is_lowest(self):
        r = np.linspace(0, 0.5, 50)
        c = Chain(r, r**2, np.zeros(50), np.zeros(50))
        jb = jet_base(c, r_search=0.5, rise_tol=1e-3)
        self.assertFalse(jb.jet_born)
        self.assertEqual(jb.r_j, 0.0)


class CutTests(unittest.TestCase):
    def test_cut_splits_at_the_neck_and_ends_on_the_axis(self):
        c = neck_chain(r_n=5e-4, R=0.5)
        neck = find_neck(c)
        plan = plan_cut(c.r, c.z, neck.index, 2e-3)
        self.assertEqual(plan.lower[0], (1.0, float(c.z[0])))
        self.assertEqual(plan.lower[-1][0], 0.0)
        self.assertEqual(plan.upper[0][0], 0.0)
        self.assertLess(plan.z_lower_tip, plan.z_upper_tip)
        self.assertGreaterEqual(plan.r_splice_lower, 2e-3)
        self.assertGreaterEqual(plan.r_splice_upper, 2e-3)
        self.assertGreater(plan.removed_nodes, 0)
        self.assertGreater(plan.gas_volume_removed, 0)
        zl = [p[1] for p in plan.lower[-9:]]
        self.assertTrue(all(b >= a for a, b in zip(zl, zl[1:])))

    def test_cut_refused_when_the_neck_is_wider_than_the_cut(self):
        c = neck_chain(r_n=5e-3)
        neck = find_neck(c)
        with self.assertRaises(ValueError):
            plan_cut(c.r, c.z, neck.index, 2e-3)


class AxisTaperTests(unittest.TestCase):
    def test_taper_vanishes_on_the_axis_and_is_one_at_the_old_wall_and_outside(self):
        from gravity_collapse.geometry import axis_taper
        nz = np.linspace(-0.01, 0.01, 21)
        nr = 1e-3 + 10 * nz**2  # the removed neck, r_old(z)
        z = np.array([0.0, 0.0, 0.0, 0.005, 0.02, 0.0])
        r = np.array([0.0, 5e-4, 1e-3, 1.25e-3 - 1e-9, 1e-4, 2e-3])
        f = axis_taper(r, z, nr, nz)
        self.assertEqual(f[0], 0.0)  # on the axis
        self.assertAlmostEqual(f[1], 0.5)  # half-way to the old wall
        self.assertEqual(f[2], 1.0)  # at the old wall
        self.assertAlmostEqual(f[3], 1.0, places=5)
        self.assertEqual(f[4], 1.0)  # beyond the splice heights
        self.assertEqual(f[5], 1.0)  # in the old liquid

    def test_cut_plan_carries_the_removed_neck(self):
        c = neck_chain(r_n=5e-4, R=0.5)
        plan = plan_cut(c.r, c.z, find_neck(c).index, 2e-3)
        nr, nz = plan.neck
        self.assertEqual(len(nr), plan.removed_nodes + 2)
        self.assertGreaterEqual(min(nr[0], nr[-1]), 2e-3)
        self.assertLess(min(nr), 2e-3)


class SlopeTests(unittest.TestCase):
    def test_alpha_reference_values(self):
        self.assertAlmostEqual(float(alpha_from_weber_slope(0.0)), 2 / 3)
        self.assertAlmostEqual(float(alpha_from_weber_slope(-1.0)), 0.5)

    def test_local_slope_of_a_power_law(self):
        x = np.geomspace(1e-4, 1e-1, 200)
        g, s = local_slope(x, 3 * x**-1.0)
        self.assertTrue(len(g) > 0)
        self.assertTrue(np.allclose(s[np.isfinite(s)], -1.0, atol=1e-9))
        self.assertTrue(math.isfinite(float(np.nanmean(s))))



class NeckVelocityTests(unittest.TestCase):
    def _chain(self, left_long, shift):
        # three nodes around the minimum with unequal spacings, the true minimum displaced by
        # ``shift`` towards one neighbour; u_r varies linearly along the curve, so the
        # interpolated neck velocity equals u_r at the refined minimum's arclength
        if left_long:
            z = np.array([-0.5, -0.3, -0.1, 0.0, 0.02, 0.3, 0.5])
        else:
            z = np.array([-0.5, -0.3, -0.02, 0.0, 0.1, 0.3, 0.5])
        r = 0.01 + (z - shift) ** 2
        r[0] = 1.0
        c = Chain(r, z, np.zeros_like(z), np.zeros_like(z))
        s = c.arclength
        c.ur = -1.0 - 3.0 * s
        return c

    def test_interpolation_uses_the_spacing_on_the_side_of_the_minimum(self):
        for left_long in (True, False):
          for shift in (-0.004, 0.004):
            c = self._chain(left_long, shift)
            neck = find_neck(c)
            i = neck.index
            # recover the arclength of the refined minimum from the reported radius position
            s = c.arclength
            zs = np.interp(neck.z_n, c.z[i - 1:i + 2], s[i - 1:i + 2])
            self.assertAlmostEqual(neck.ur_n, -1.0 - 3.0 * zs, delta=2e-3,
                                   msg=f"left_long={left_long} shift={shift}")


class NeckFitTests(unittest.TestCase):
    """The height of the fitted neck minimum (the fit that gives R_z)."""

    @staticmethod
    def chain(offset, spacing=4e-3, r_n=0.01, R=0.05, c3=3.0, z0=-2.3):
        z = (np.arange(-200, 201) + offset) * spacing + z0
        dz = z - z0
        r = np.minimum(r_n + dz**2 / (2 * R) + c3 * dz**3, 0.9)
        return Chain(r[::-1], z[::-1], np.zeros_like(r), np.zeros_like(r))

    def test_the_fit_finds_the_minimum_of_an_asymmetric_neck_between_nodes(self):
        for offset in (0.0, 0.3, 0.5, 0.8):
            neck = find_neck(self.chain(offset))
            with self.subTest(offset=offset):
                # a cubic profile is within the quartic fit: its minimum is exact
                self.assertAlmostEqual(neck.z_fit, -2.3, delta=1e-10)
                if offset not in (0.0, 0.5):
                    self.assertGreater(abs(neck.z_n + 2.3), 1e-7)  # the 3-node parabola is not

    def test_no_fit_height_without_five_nodes(self):
        neck = find_neck(self.chain(0.3, spacing=0.05))
        self.assertTrue(math.isnan(neck.z_fit) and math.isnan(neck.R_z))


class CavityWallFluxTests(unittest.TestCase):
    def test_flux_along_a_sloped_wall_stops_at_the_surface(self):
        z = np.linspace(-2.0, 0.5, 251)
        r = 0.5 + 0.2 * z
        c = Chain(r, z, -np.ones_like(z), np.ones_like(z))
        q = cavity_wall_flux(c)
        n = int(np.sum(z < 0))
        self.assertEqual(len(q["z"]), n)
        self.assertLess(max(q["z"]), 0.0)
        np.testing.assert_allclose(q["q_u"], r[:n], rtol=1e-14)
        # -R dR/dt at fixed height: dR/dt = u_r - u_z dr/dz = -1.2
        np.testing.assert_allclose(q["q_t"], 1.2 * r[:n], rtol=1e-9)

    def test_no_rate_at_fixed_height_where_the_wall_is_horizontal(self):
        r = np.linspace(1.0, 2.0, 21)
        c = Chain(r, np.full(21, -1.0), np.zeros(21), np.ones(21))
        self.assertTrue(all(v is None for v in cavity_wall_flux(c)["q_t"]))


class TipAndJetNeckTests(unittest.TestCase):
    def test_tip_radius_of_a_parabolic_spike(self):
        from gravity_collapse.geometry import tip_curvature_radius
        r = np.linspace(0, 0.01, 50)
        c = Chain(r, -r**2 / (2 * 2e-3), np.zeros(50), np.zeros(50))
        self.assertAlmostEqual(tip_curvature_radius(c), 2e-3, delta=1e-6)

    def test_taper_is_not_a_neck_but_a_drop_is(self):
        from gravity_collapse.geometry import jet_neck
        z = np.linspace(0, 1, 200)
        taper = Chain(0.01 + 0.05 * z, -z, np.zeros(200), np.zeros(200))
        self.assertIsNone(jet_neck(taper, 150))
        head = 0.03 * np.exp(-((z - 0.1) / 0.05) ** 2) + 0.005 + 0.05 * np.clip(z - 0.3, 0, None)
        drop = Chain(head, -z, np.zeros(200), np.zeros(200))
        jn = jet_neck(drop, 190)
        self.assertIsNotNone(jn)
        self.assertGreater(jn[1], 3 * jn[0])

    def test_a_node_across_the_axis_at_the_tip_is_not_a_neck(self):
        from gravity_collapse.geometry import jet_neck
        z = np.linspace(0, 1, 200)
        r = 0.01 + 0.05 * z
        r[0], r[1], r[2], r[3] = 0.0, 1e-6, -7e-7, 2e-6  # tip on the axis, one node just across
        self.assertIsNone(jet_neck(Chain(r, -z, np.zeros(200), np.zeros(200)), 150))


if __name__ == "__main__":
    unittest.main()
