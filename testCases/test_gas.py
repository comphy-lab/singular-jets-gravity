"""Tests of the gas in the cavity: the flux, the unsteady Bernoulli pressure, the lumped cavity and
nozzle, their tables, the driver's use of them and, with pyoomph, the traction on the liquid and
the power of the disk.

The flux is exact on a shrinking cylinder and equals minus the rate of change of the gas volume
below a section. The incompressible law reproduces the analytic unsteady Bernoulli pressure in a
shrinking cylinder above an accelerating disk, with first-order convergence in the step of the
backward difference in time, and its mouth condition follows the direction of the flow there. The
nozzle law has the isentropic and normal-shock relations (a sonic throat at ``p*/p_0 = 0.5283``);
its cavity keeps its mass balance in both regimes and across a change of regime, follows the
adiabat of a sealed cavity to first order in the step, rings at the Helmholtz frequency of the
cavity and its column, and passes the textbook choked flux through a sonic throat with a shock and
the atmospheric pressure recovered at the mouth; the law tends to the incompressible one as the
speed of sound grows.
A rebuild at the same time keeps the rate and the cavity, and a restart continues from the stored
tables. On a flat liquid layer the traction sets the liquid pressure to the gauge pressure, and the
Jacobians of both tractions, with their implicit dependence on ``r`` and table slopes, match finite
differences of the residual. A gas of zero density reproduces the passive gas to the solver's
run-to-run noise, and the energy of the passive steps follows the power of the disk and of the
surface tension at its edge (with a sign the budget resolves). The driver records the gas power of
the tables that drove each step, before it rebuilds them. A section that would need more than the
sonic mass flux of its own stagnation state, an inflow or a constriction behind the shock of a
choked throat included, stops the nozzle; without one the tables pass the mass flux to rounding.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gravity_collapse.cases import case_problems
from gravity_collapse.driver import CollapseDriver, DriverSettings, edge_power
from gravity_collapse.gas import (GAS_COLUMNS, CavityGas, choked_flux_function, mach_from_flux,
                                  mass_flux_function, shock_mach_from_total_pressure_ratio,
                                  shock_total_pressure_ratio, static_pressure_ratio)
from gravity_collapse.geometry import (CavityFlux, Chain, cavity_flux, gas_neck_diagnostics,
                                       stagnation_height)
from gravity_collapse.parameters import Physics

try:
    import pyoomph  # noqa: F401
except ImportError:
    pyoomph = None

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "simulationCases" / "disk_cavity.json"


def cylinder(a, a_dot, z_d, top=0.5, n=401, rim=4.0, uz=0.0):
    """A cylinder of radius ``a`` from the disk edge at ``z_d`` up to ``top``, then a flat free
    surface out to ``rim``; the wall moves radially at ``a_dot``."""
    zw = np.linspace(z_d, top, n)
    rr = np.linspace(a, rim, 50)[1:]
    r = np.concatenate([np.full(n, a), rr])
    z = np.concatenate([zw, np.full(len(rr), top)])
    ur = np.concatenate([np.full(n, a_dot), np.zeros(len(rr))])
    return Chain(r, z, ur, np.full(len(r), uz))


class ShrinkingCylinder:
    """``a(t) = sqrt(1 - b t)`` above a disk moving down at ``V(t) = V0 + c t`` from ``z_d0``; the
    exact incompressible one-dimensional gas flow (gauge pressure over Lambda)."""

    def __init__(self, b=0.2, c=0.5, V0=1.0, zd0=-2.0, z_m=0.0):
        self.b, self.c, self.V0, self.zd0, self.z_m = b, c, V0, zd0, z_m

    def a(self, t):
        return math.sqrt(1 - self.b * t)

    def V(self, t):
        return self.V0 + self.c * t

    def z_d(self, t):
        return self.zd0 - (self.V0 * t + 0.5 * self.c * t * t)

    def chain(self, t, n=401):
        a = self.a(t)
        return cylinder(a, -self.b / (2 * a), self.z_d(t), n=n)

    def u(self, z, t):
        return -self.V(t) + self.b * (z - self.z_d(t)) / (1 - self.b * t)

    def pressure(self, z, t):
        b, s = self.b, 1 - self.b * t
        zd, zm = self.z_d(t), self.z_m
        inertia = ((-self.c + b * self.V(t) / s) * (zm - z)
                   + b * b / (2 * s * s) * ((zm - zd) ** 2 - (z - zd) ** 2))
        u_m = self.u(zm, t)
        mouth = 0.5 * u_m**2 if u_m >= 0 else 0.0  # static (outflow) or stagnation (inflow) p_a
        return inertia + mouth - 0.5 * self.u(z, t) ** 2


# ----------------------------------------------------------------------------- flux


class CavityFluxTests(unittest.TestCase):
    def test_flux_of_a_shrinking_cylinder_is_exact(self):
        a, a_dot, z_d, V = 1.0, -0.3, -2.0, 0.8
        f = cavity_flux(cylinder(a, a_dot, z_d), V, mouth_z=0.0)
        self.assertTrue(f.single_valued and f.mouth_found)
        self.assertEqual(f.outer_below_mouth, 0)
        self.assertEqual(f.z[-1], 0.0)
        exact = -math.pi * a**2 * V - 2 * math.pi * a * a_dot * (f.z - z_d)
        np.testing.assert_allclose(f.Q, exact, rtol=0, atol=1e-12)
        # no cavity while the disk edge is not below the mouth, and no gas table while the
        # cavity is shallower than a disk radius
        self.assertIsNone(cavity_flux(cylinder(a, a_dot, 0.0), V, mouth_z=0.0))
        gas = CavityGas(density_ratio=1e-3, sound_speed=343, applied=True)
        info = gas.update(cylinder(a, a_dot, -0.9), 0.5, V)
        self.assertTrue(gas.valid and not info["started"])
        self.assertEqual(gas.pressure(a, -0.5), 0.0)

    def test_a_small_dip_at_the_disk_edge_is_left_out_of_the_wall(self):
        # a static wall: the flux is the disk's displacement at every height
        a, z_d, V = 1.0, -2.0, 0.8
        c = cylinder(a, 0.0, z_d)
        c.r[1:3] += [0.004, 0.008]  # the surface leaves the edge outwards, 2e-5 below it
        c.z[1:3] = z_d - np.array([1e-5, 2e-5])
        f = cavity_flux(c, V)
        self.assertTrue(f.single_valued)
        self.assertEqual(f.z[0], z_d - 2e-5)
        np.testing.assert_allclose(f.Q, -math.pi * a**2 * V, rtol=0, atol=1e-12)
        c.z[1:3] = z_d - np.array([1e-3, 2e-3])  # deeper than EDGE_DIP: refused
        self.assertFalse(cavity_flux(c, V).single_valued)
        # a fold that first rises above the edge, then reverses by 4e-5
        c.z[1:3] = z_d + np.array([1.05e-3, 1.01e-3])
        f = cavity_flux(c, V)
        self.assertTrue(f.single_valued)
        self.assertEqual(f.z[0], z_d + 1.01e-3)
        d = cylinder(a, 0.0, z_d)
        d.z[200] = d.z[198]  # a reversal away from the edge: refused
        self.assertFalse(cavity_flux(d, V).single_valued)

    def test_flux_is_minus_the_rate_of_the_gas_volume_below(self):
        # a wavy wall r = R(z, t) moving radially, above a disk at z_d(t) moving down at V
        def R(z, t):
            return 1.0 + 0.2 * np.sin(3 * z) * (1 - 0.5 * t) + 0.1 * t * z

        def R_t(z):
            return -0.1 * np.sin(3 * z) + 0.1 * z

        def z_d(t):
            return -2.0 - 0.7 * t

        def chain(t, n=20001):
            z = np.linspace(z_d(t), 0.3, n)
            return Chain(R(z, t), z, R_t(z), np.zeros(n))

        def volume_below(zc, t, n=200001):
            z = np.linspace(z_d(t), zc, n)
            return float(np.trapezoid(math.pi * R(z, t) ** 2, z))

        t, h, zc = 0.6, 1e-4, -0.8
        f = cavity_flux(chain(t), V=0.7, mouth_z=0.0)
        q = float(np.interp(zc, f.z, f.Q))
        rate = (volume_below(zc, t + h) - volume_below(zc, t - h)) / (2 * h)
        self.assertAlmostEqual(q, -rate, delta=1e-6 * abs(rate))

    def test_neck_diagnostics_and_stagnation_height(self):
        a, a_dot, z_d, V = 1.0, -0.3, -2.0, 0.8
        f = cavity_flux(cylinder(a, a_dot, z_d), V)
        z_star = z_d - a * V / (2 * a_dot)  # where Q = 0
        d = gas_neck_diagnostics(f, r_n=0.25, z_n=-0.2, sound_speed=50.0)
        self.assertAlmostEqual(d["z_stag"], z_star, delta=1e-12)
        q = -math.pi * V - 2 * math.pi * a * a_dot * (-0.2 - z_d)
        self.assertAlmostEqual(d["Q_neck"], q, delta=1e-12)
        self.assertAlmostEqual(d["u_gas"], q / (math.pi * 0.0625), delta=1e-10)
        self.assertAlmostEqual(d["mach_neck"], abs(d["u_gas"]) / 50.0, delta=1e-12)
        # the flux keeps one sign below this neck
        self.assertTrue(math.isnan(gas_neck_diagnostics(f, 0.25, z_star - 0.1, 50.0)["z_stag"]))

    def test_the_stagnation_height_may_lie_in_the_segment_of_the_bound(self):
        # the crossing at z = -1.5 lies in the segment [-2, -1] that contains the bound -1.25
        f = CavityFlux(r=np.ones(3), z=np.array([-2.0, -1.0, 0.0]), Q=np.array([-1.0, 1.0, 3.0]),
                       single_valued=True, mouth_found=True, outer_below_mouth=0)
        self.assertAlmostEqual(stagnation_height(f, -1.25), -1.5, delta=1e-15)
        self.assertAlmostEqual(stagnation_height(f, -0.5), -1.5, delta=1e-15)
        # a bound below the crossing: none below it
        self.assertTrue(math.isnan(stagnation_height(f, -1.6)))
        # of two crossings, the highest below the bound
        g = CavityFlux(r=np.ones(5), z=np.array([-4.0, -3.0, -2.0, -1.0, 0.0]),
                       Q=np.array([-1.0, 1.0, -1.0, 1.0, 2.0]), single_valued=True,
                       mouth_found=True, outer_below_mouth=0)
        self.assertAlmostEqual(stagnation_height(g, 0.0), -1.5, delta=1e-15)
        self.assertAlmostEqual(stagnation_height(g, -1.75), -3.5, delta=1e-15)

    def test_a_free_surface_below_the_mouth_outside_the_cavity_is_refused(self):
        c = cylinder(1.0, -0.3, -2.0)
        c.z[-10:] = -0.05  # the outer surface dips just below the mouth near the cavity: allowed
        c.r[-10:] = np.linspace(1.05, 1.2, 10)
        self.assertEqual(cavity_flux(c, 1.0).outer_below_mouth, 0)
        c.z[-10:] = -0.5  # deeper than a tenth of the cavity depth: refused
        f = cavity_flux(c, 1.0)
        self.assertGreater(f.outer_below_mouth, 0)
        gas = CavityGas(density_ratio=1e-3, sound_speed=343, applied=True)
        gas.update(c, 1.0, 1.0)
        self.assertFalse(gas.valid)
        self.assertIn("outside the cavity", gas.reason)
        self.assertEqual(gas.table_value("Q", 1.0, -1.0), 0.0)


# ----------------------------------------------------------------------------- pressure law


class PressureLawTests(unittest.TestCase):
    def gas_after(self, case, t, dt, **kw):
        gas = CavityGas(density_ratio=1.0, sound_speed=343.0, applied=True, **kw)
        gas.update(case.chain(t - dt), t - dt, case.V(t - dt))
        gas.update(case.chain(t), t, case.V(t))
        return gas

    def error(self, case, t, dt):
        gas = self.gas_after(case, t, dt)
        a = case.a(t)
        z = np.linspace(case.z_d(t) + 0.05, -0.01, 40)
        return max(abs(gas.pressure(a, zz) - case.pressure(zz, t)) for zz in z)

    def test_unsteady_pressure_matches_the_analytic_flow(self):
        case, t = ShrinkingCylinder(), 1.0
        scale = max(abs(case.pressure(z, t)) for z in np.linspace(case.z_d(t), 0, 20))
        e1, e2, e3 = (self.error(case, t, dt) for dt in (4e-3, 2e-3, 1e-3))
        self.assertLess(e3, 2e-3 * scale)
        # first order in the step of the backward difference of d_t Q
        self.assertAlmostEqual(e1 / e2, 2.0, delta=0.2)
        self.assertAlmostEqual(e2 / e3, 2.0, delta=0.2)
        # at the mouth the gas enters: -u_m^2/2 (atmospheric stagnation pressure); zero above
        # the mouth, below the disk edge and away from the cavity wall
        gas = self.gas_after(case, t, 1e-3)
        u_m = case.u(0.0, t)
        self.assertLess(u_m, 0.0)
        self.assertAlmostEqual(gas.pressure(case.a(t), -1e-9), -0.5 * u_m**2, delta=1e-6)
        self.assertEqual(gas.pressure(case.a(t), 0.1), 0.0)
        self.assertEqual(gas.pressure(case.a(t), case.z_d(t) - 1e-6), 0.0)
        self.assertEqual(gas.pressure(1.3 * case.a(t), -0.5), 0.0)
        self.assertNotEqual(gas.pressure(1.2 * case.a(t), -0.5), 0.0)

    def test_the_first_table_has_no_time_derivative_of_the_flux(self):
        case, t = ShrinkingCylinder(c=0.0, b=0.0), 1.0  # rigid tube, steady disk: d_t Q = 0
        gas = CavityGas(density_ratio=1.0, sound_speed=343.0, applied=True)
        info = gas.update(case.chain(t), t, case.V(t))
        self.assertTrue(info["started"])
        self.assertEqual(gas.starts, 1)
        for z in (-1.5, -0.7, -0.1):
            self.assertAlmostEqual(gas.pressure(1.0, z), case.pressure(z, t), delta=1e-12)

    def test_quasi_steady_venturi_pressure(self):
        # a rigid converging pipe above a steady disk: P = Lambda (K_m - u^2/2), with
        # K_m = u_m^2/2 for gas leaving through the mouth (disk moving up) and 0 for gas entering
        z = np.linspace(-2.0, 0.5, 801)
        r = 1.0 - 0.6 * np.exp(-((z + 1.0) / 0.2) ** 2)
        c = Chain(r, z, np.zeros_like(z), np.zeros_like(z))
        for V in (1.0, -1.0):
            gas = CavityGas(density_ratio=1.2e-3, sound_speed=343.0, unsteady=False,
                            applied=True)
            gas.update(c, 0.0, V)
            u_m = -V / float(np.interp(0.0, z, r)) ** 2
            k_m = 0.5 * u_m**2 if V < 0 else 0.0
            for zz in (-1.8, -1.0, -0.6):
                rr = float(np.interp(zz, z, r))
                want = 1.2e-3 * (k_m - 0.5 * (V / rr**2) ** 2)
                self.assertAlmostEqual(gas.pressure(rr, zz), want, delta=1e-12)
            self.assertLess(gas.pressure(0.4, -1.0), 0.0)  # suction at the throat

    def test_mouth_condition_follows_the_direction_of_the_flow(self):
        # gas leaving the cavity: atmospheric static pressure at the mouth; gas entering it from
        # the atmosphere at rest: atmospheric stagnation pressure, P = -Lambda u_m^2/2
        z = np.linspace(-2.0, 0.5, 801)
        c = Chain(np.ones_like(z), z, np.zeros_like(z), np.zeros_like(z))
        for V, want in ((-1.0, 0.0), (1.0, -0.5 * 1.2e-3)):
            gas = CavityGas(density_ratio=1.2e-3, sound_speed=343.0, applied=True)
            gas.update(c, 0.0, V)
            self.assertAlmostEqual(gas.pressure(1.0, -1e-9), want, delta=1e-15)
            self.assertEqual(gas.pressure(1.0, 0.0), 0.0)  # atmospheric above the mouth


class TableTests(unittest.TestCase):
    def test_a_rebuild_keeps_the_rate_and_a_restart_continues(self):
        case = ShrinkingCylinder()
        gas = CavityGas(density_ratio=1e-3, sound_speed=343.0, applied=True)
        gas.update(case.chain(0.99), 0.99, case.V(0.99))
        gas.update(case.chain(1.0), 1.0, case.V(1.0))
        rate, tables = gas._dqdt.copy(), json.dumps(gas._tab)
        # the same time again (a rebuild, or a rescue's rebuild): the rate is kept bit for bit
        info = gas.update(case.chain(1.0), 1.0, case.V(1.0))
        self.assertFalse(info["started"])
        np.testing.assert_array_equal(gas._dqdt, rate)
        self.assertEqual(json.dumps(gas._tab), tables)
        # a rebuilt surface with other nodes: the same rate and pressure to interpolation accuracy
        p = gas.pressure(case.a(1.0), -0.8)
        gas.update(case.chain(1.0, n=257), 1.0, case.V(1.0))
        self.assertAlmostEqual(gas.pressure(case.a(1.0), -0.8), p, delta=1e-5 * abs(p))
        # a restart from the stored state reproduces the tables and continues the difference
        gas.update(case.chain(1.0), 1.0, case.V(1.0))
        stored = json.loads(json.dumps(gas.state()))
        other = CavityGas(density_ratio=1e-3, sound_speed=343.0, applied=True)
        other.load(stored)
        other.update(case.chain(1.0), 1.0, case.V(1.0))
        self.assertEqual(json.dumps(other._tab), json.dumps(gas._tab))
        for g in (gas, other):
            g.update(case.chain(1.01), 1.01, case.V(1.01))
        self.assertEqual(json.dumps(other._tab), json.dumps(gas._tab))
        self.assertEqual(other.starts, 1)

    def test_the_passive_gas_applies_nothing_and_reports_the_law(self):
        case = ShrinkingCylinder()
        gas = CavityGas(density_ratio=1e-3, sound_speed=343.0, applied=False)
        gas.update(case.chain(1.0), 1.0, case.V(1.0))
        self.assertFalse(gas.on)
        self.assertEqual(gas.table_value("P0", case.a(1.0), -1.0), 0.0)
        self.assertEqual(gas.table_slope("Q", case.a(1.0), -1.0), 0.0)
        self.assertNotEqual(gas.pressure(case.a(1.0), -1.0), 0.0)

    def test_switched_off_after_the_cut(self):
        case = ShrinkingCylinder()
        gas = CavityGas(density_ratio=1e-3, sound_speed=343.0, applied=True)
        gas.update(case.chain(1.0), 1.0, case.V(1.0))
        self.assertNotEqual(gas.table_value("Q", case.a(1.0), -1.0), 0.0)
        gas.switch_off()
        self.assertEqual(gas.table_value("Q", case.a(1.0), -1.0), 0.0)
        self.assertEqual(gas.table_slope("Q", case.a(1.0), -1.0), 0.0)


# ----------------------------------------------------------------------------- nozzle


def necked(r_t, z_d, z_t=-0.5, width=0.05, top=0.3, n=2001, rim=4.0, V=None):
    """A static cylinder of radius 1 from the disk edge at ``z_d`` to ``top`` with a constriction
    of radius ``r_t`` at ``z_t``, then a flat free surface out to ``rim``."""
    z = np.linspace(z_d, top, n)
    r = 1.0 - (1.0 - r_t) * np.exp(-(((z - z_t) / width) ** 2))
    rr = np.linspace(r[-1], rim, 50)[1:]
    return Chain(np.concatenate([r, rr]), np.concatenate([z, np.full(len(rr), top)]),
                 np.zeros(n + len(rr)), np.zeros(n + len(rr)))


def nozzle_gas(**kw):
    args = dict(density_ratio=1.2e-3, sound_speed=343.0, applied=True, law="nozzle")
    args.update(kw)
    return CavityGas(**args)


class NozzleTests(unittest.TestCase):
    G = 1.4

    def test_isentropic_and_normal_shock_relations(self):
        g = self.G
        fmax = choked_flux_function(g)
        self.assertAlmostEqual(fmax, 0.5787, places=4)
        # A/A* = 1: the sonic throat, p*/p_0 = 0.5283
        m_star = float(mach_from_flux(fmax, g))
        self.assertAlmostEqual(m_star, 1.0, delta=1e-6)
        self.assertAlmostEqual(float(static_pressure_ratio(1.0, g)), 0.5283, places=4)
        # both branches invert F(M) = A*/A
        for M in (0.05, 0.3, 0.8):
            self.assertAlmostEqual(float(mach_from_flux(mass_flux_function(M, g), g)), M,
                                   delta=1e-12)
        for M in (1.2, 2.0, 5.0):
            back = float(mach_from_flux(mass_flux_function(M, g), g, supersonic=True))
            self.assertAlmostEqual(back, M, delta=1e-9 * M)
        # A/A* of the textbook tables: 1.6875 at M = 2, 1.0382 at M = 0.8
        self.assertAlmostEqual(1 / float(mass_flux_function(2.0, g)) * fmax, 1.6875, places=4)
        self.assertAlmostEqual(1 / float(mass_flux_function(0.8, g)) * fmax, 1.0382, places=4)
        # normal shock: p_02/p_01 = 0.7209 at M = 2, and its inverse
        self.assertAlmostEqual(float(shock_total_pressure_ratio(2.0, g)), 0.7209, places=4)
        self.assertAlmostEqual(float(shock_total_pressure_ratio(1.0, g)), 1.0, delta=1e-15)
        self.assertAlmostEqual(shock_mach_from_total_pressure_ratio(0.7209, g), 2.0, delta=1e-3)

    def test_a_sealed_cavity_follows_the_adiabat_to_first_order_in_the_step(self):
        # a throat of radius 1e-5 seals the cavity; the disk moves up at 0.5 and compresses the gas
        # below it. The exact density follows rho V_b = const with the volume of the analytic wall,
        # and the backward Euler step of the cavity converges to it at first order.
        z_d0, V, t_end = -2.0, -0.5, 0.8
        zf = np.linspace(-2.5, -0.5, 400001)
        af = math.pi * (1.0 - (1.0 - 1e-5) * np.exp(-(((zf + 0.5) / 0.05) ** 2))) ** 2
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (af[1:] + af[:-1]) * np.diff(zf))])

        def volume(t):  # below the throat at z = -0.5, above the disk at z_d0 - V t
            return float(cum[-1] - np.interp(z_d0 - V * t, zf, cum))

        exact = math.log(volume(0.0) / volume(t_end))
        errors = []
        for n in (20, 40, 80):
            gas = nozzle_gas()
            for k in range(n + 1):
                t = t_end * k / n
                gas.update(necked(1e-5, z_d0 - V * t), t, V)
            self.assertAlmostEqual(gas._cav["t"], t_end, delta=1e-12)
            errors.append(gas._cav["x"] - exact)
        self.assertGreater(exact, 0.3)
        self.assertLess(abs(errors[-1]), 5e-3 * exact)
        self.assertAlmostEqual(errors[0] / errors[1], 2.0, delta=0.15)
        self.assertAlmostEqual(errors[1] / errors[2], 2.0, delta=0.1)

    def test_a_choked_throat_passes_the_textbook_choked_flux(self):
        # mdot* = A_t rho_0 c_0 (2/(gamma + 1))^((gamma + 1)/(2 (gamma - 1))), 0.578704 for 1.4,
        # with the stagnation state of the cavity; the cavity loses it, V_b d_t ln rho_b =
        # Q_t - mdot*/rho_b, and its density stays below that of a sealed cavity
        gas = nozzle_gas(sound_speed=20.0)
        prev, chokes = None, 0
        for k, rn in enumerate((0.2, 0.19, 0.18, 0.17, 0.16)):
            t = 1.0 + 0.005 * k
            info = gas.update(neck_cavity(r_n=rn), t, 1.0, r_n=rn, z_n=-1.0, ur_n=-2.0)
            cav = dict(gas._cav)
            if prev is not None and info["gas_choked"]:
                chokes += 1
                rho, A_t = cav["rho"], cav["At"]
                mstar = A_t * rho * gas.sound_speed * rho ** 0.2 * (2 / 2.4) ** 3
                self.assertAlmostEqual(info["mdot_neck"] / mstar, 1.0, delta=1e-12)
                q_t = float(gas.diagnostics["Q"][gas.diagnostics["throat"]])
                rate = cav["V"] * (cav["x"] - prev["x"]) / (t - prev["t"])
                self.assertAlmostEqual(rate, q_t - info["mdot_neck"] / rho,
                                       delta=1e-10 * abs(q_t))
                self.assertLess(rate, q_t)  # some gas leaves: less compressed than if sealed
            prev = cav
        self.assertGreaterEqual(chokes, 3)

    def choked_run(self, c=20.0):
        gas = nozzle_gas(sound_speed=c)
        infos = []
        for k, rn in enumerate((0.2, 0.19, 0.18, 0.17)):
            t = 1.0 + 0.005 * k
            infos.append((t, gas.update(neck_cavity(r_n=rn), t, 1.0, r_n=rn, z_n=-1.0,
                                        ur_n=-2.0), dict(gas._cav)))
        return gas, infos

    def test_a_choked_throat_has_a_shock_and_recovers_the_mouth_pressure(self):
        gas, infos = self.choked_run()
        t, info, cav = infos[-1]
        self.assertEqual(info["gas_choked"], 1.0)
        d, p_a = gas.diagnostics, gas.ambient_pressure
        it, M, z = d["throat"], d["M"], d["z"]
        self.assertEqual(M[it], 1.0)
        self.assertTrue(np.all(M[:it] < 1))
        # supersonic just above the throat, up to the shock; subsonic behind it
        js = int(np.searchsorted(z, info["z_shock"]))
        self.assertGreater(js, it + 1)
        self.assertTrue(np.all(M[it + 1:js] >= 1) and np.all(M[js:] < 1))
        self.assertAlmostEqual(gas._tab["P"][-1], 0.0, delta=1e-12 * p_a)  # p_a at the mouth
        self.assertAlmostEqual(d["mdot"][it], info["mdot_neck"], delta=0)
        self.assertGreater(info["p_cav"], 0.0)  # a choked throat needs p_b > p_a
        # the gas below the throat is compressed: the flux reverses closer to the neck
        self.assertGreater(info["z_stag"], infos[0][1]["z_stag"])

    def test_the_nozzle_tends_to_the_incompressible_law(self):
        # c0 -> infinity: the nozzle law (with the unsteady term) is the bernoulli1d law; the
        # compression of the cavity and the gas's compressibility vanish as 1/c0^2
        cases = [(ShrinkingCylinder(), [(0.999, None), (1.0, None)]),
                 (None, [(1.0, 0.2), (1.004, 0.19)])]
        for case, steps in cases:
            errors = []
            for c0 in (343e3, 343e4):
                m1 = CavityGas(density_ratio=1.2e-3, sound_speed=c0, applied=True)
                m2 = nozzle_gas(sound_speed=c0)
                for t, rn in steps:
                    ch = case.chain(t) if case else neck_cavity(r_n=rn)
                    V = case.V(t) if case else 1.0
                    o1 = m1.update(ch, t, V, r_n=rn or math.nan, z_n=-1.0)
                    o2 = m2.update(ch, t, V, r_n=rn or math.nan, z_n=-1.0)
                self.assertEqual(o2["gas_choked"], 0.0)
                zs, rw = np.asarray(m1._z), np.asarray(m1._tab["r"])
                scale = max(abs(m1.pressure(r, z)) for r, z in zip(rw[:-1], zs[:-1]))
                errors.append(max(abs(m2.pressure(r, z) - m1.pressure(r, z))
                                  for r, z in zip(rw[:-1], zs[:-1])) / scale)
            self.assertLess(errors[1], 1e-7)
            if errors[0] > 1e-11:  # above the rounding of the tables
                self.assertAlmostEqual(errors[0] / errors[1], 100.0, delta=5.0)
            # between nodes the nozzle table is linear in z where the incompressible law keeps
            # r^-4: they differ by the interpolation error, and the nozzle's linear term in r
            # carries the incompressible stiffness
            mids = max(abs(m2.pressure(1.001 * r, z) - m1.pressure(1.001 * r, z))
                       for r, z in zip(0.5 * (rw[1:-1] + rw[:-2]), 0.5 * (zs[1:-1] + zs[:-2])))
            self.assertLess(mids, 1e-3 * scale)
            if rn:  # the speed at the neck: interpolated in z (nozzle) or Q/(pi r_n^2)
                self.assertAlmostEqual(o2["u_gas"], o1["u_gas"], delta=1e-4 * abs(o1["u_gas"]))
                self.assertLess(o2["mach_neck"], 1e-5)

    def test_the_slope_in_r_is_that_of_the_area_mach_relation(self):
        # at a subsonic section, P(r) at fixed mass flux and stagnation state against K = dP/dr
        gas = nozzle_gas(sound_speed=40.0)
        gas.update(neck_cavity(r_n=0.2), 1.0, 1.0, r_n=0.2, z_n=-1.0)
        g, p_a = self.G, gas.ambient_pressure
        d = gas.diagnostics
        i = d["throat"] - 40
        r, P, K, M = gas._tab["r"][i], gas._tab["P"][i], gas._tab["K"][i], d["M"][i]
        self.assertTrue(0.1 < M < 0.9)
        p0 = (p_a + P) / float(static_pressure_ratio(M, g))
        phi = float(mass_flux_function(M, g))
        for eps in (1e-4, 5e-5):
            m_eps = float(mach_from_flux(phi / (1 + eps) ** 2, g))
            slope = (p0 * float(static_pressure_ratio(m_eps, g)) - p_a - P) / (eps * r)
            self.assertAlmostEqual(slope / K, 1.0, delta=3 * eps / (1 - M * M))
        self.assertAlmostEqual(gas.pressure(r * 1.01, d["z"][i]), P + K * 0.01 * r, delta=1e-12)

    def test_the_unchoked_cavity_keeps_its_mass_balance(self):
        # a neck closing at c0 = 343: the throat stays unchoked. At every step the throat passes
        # the kinematic flux less the compression of the cavity, V_b d_t rho_b = rho_b Q_t - mdot,
        # with Q_t measured independently from the wall, and gas leaves (so the cavity is less
        # compressed than a sealed one would be)
        gas = nozzle_gas()
        prev, compressed = None, 0
        for k, rn in enumerate(np.linspace(0.3, 0.12, 31)):
            t = 1.0 + 0.004 * k
            chain = neck_cavity(r_n=rn)
            info = gas.update(chain, t, 1.0, r_n=rn, z_n=-1.0, ur_n=-2.0)
            cav = dict(gas._cav)
            self.assertEqual(info["gas_choked"], 0.0)
            flux = cavity_flux(chain, 1.0)
            it = gas.diagnostics["throat"]
            q_t = float(flux.Q[it])
            self.assertAlmostEqual(info["mdot_neck"], cav["rho"] * (q_t - cav["D"]),
                                   delta=1e-12 * abs(q_t))
            self.assertEqual(info["Q_cav"], cav["D"])
            self.assertEqual(info["V_cav"], cav["V"])
            if prev is not None:
                dt = t - prev["t"]
                self.assertAlmostEqual(cav["V"] * (cav["x"] - prev["x"]) / dt,
                                       q_t - info["mdot_neck"] / cav["rho"],
                                       delta=1e-9 * abs(q_t))
                self.assertGreater(info["mdot_neck"], 0.0)
                compressed += cav["x"] > prev["x"]
            prev = cav
        self.assertGreater(compressed, 0)

    def test_the_cavity_and_its_column_ring_at_the_helmholtz_frequency(self):
        # a static cavity with a neck of radius 0.1 (no flux), started with a small overpressure:
        # it rings at omega = c0/sqrt(V_b L), L = int g/A dz from the disk edge to the mouth with
        # g the share of the compression flux, both from a fine quadrature of the analytic wall
        c0, r_t, z_d = 343.0, 0.1, -2.0
        zf = np.linspace(z_d, 0.0, 400001)
        af = math.pi * (1.0 - (1.0 - r_t) * np.exp(-(((zf + 0.5) / 0.05) ** 2))) ** 2
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (af[1:] + af[:-1]) * np.diff(zf))])
        v_b = float(np.interp(-0.5, zf, cum))
        share = np.where(zf <= -0.5, cum / v_b, 1.0)
        ell = float(np.sum(0.5 * (share[1:] / af[1:] + share[:-1] / af[:-1]) * np.diff(zf)))
        period = 2 * math.pi * math.sqrt(v_b * ell) / c0
        gas = nozzle_gas(sound_speed=c0)
        chain = necked(r_t, z_d)
        gas.update(chain, 0.0, 0.0)
        gas._cav.update(x=1e-6, rho=math.exp(1e-6))
        dt, xs = period / 400, [1e-6]
        for k in range(1, 1300):
            gas.update(chain, k * dt, 0.0)
            xs.append(gas._cav["x"])
        xs = np.asarray(xs)
        down = np.nonzero((xs[:-1] > 0) & (xs[1:] <= 0))[0]
        crossings = (down + xs[down] / (xs[down] - xs[down + 1])) * dt
        self.assertGreaterEqual(len(crossings), 3)
        measured = float(np.mean(np.diff(crossings)))
        self.assertAlmostEqual(measured / period, 1.0, delta=2e-3)
        self.assertLess(abs(xs[-200:]).max(), 1e-6)  # damped by the backward Euler step

    def test_leaving_the_choked_regime_keeps_the_mass_and_the_mouth_pressure(self):
        # c0 = 20: the throat chokes; then the neck opens and the closing slows, the cavity
        # expands below the pressure a choked throat needs and the throat unchokes. The mass
        # balance holds at every step, across both changes of regime, and while choked the mouth
        # is at the atmospheric pressure with a cavity above it
        gas = nozzle_gas(sound_speed=20.0)
        p_a, t, prev, regimes = gas.ambient_pressure, 1.0, None, []
        seq = ([(0.2, -2.0), (0.19, -2.0), (0.18, -2.0)]
               + [(r, -0.2) for r in (0.18, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7)])
        for rn, closing in seq:
            info = gas.update(neck_cavity(r_n=rn, closing=closing), t, 1.0, r_n=rn, z_n=-1.0,
                              ur_n=closing)
            cav = dict(gas._cav)
            regimes.append(cav["choked"])
            if cav["choked"]:
                self.assertAlmostEqual(gas._tab["P"][-1], 0.0, delta=1e-12 * p_a)
                self.assertGreater(info["p_cav"], 0.0)
            if prev is not None:
                q_t = float(gas.diagnostics["Q"][gas.diagnostics["throat"]])
                self.assertAlmostEqual(cav["V"] * (cav["x"] - prev["x"]) / (t - prev["t"]),
                                       q_t - info["mdot_neck"] / cav["rho"],
                                       delta=1e-9 * max(1.0, abs(q_t)))
            prev, t = cav, t + 0.005
        self.assertTrue(any(regimes))
        first = regimes.index(True)
        self.assertIn(False, regimes[first:])  # it unchokes

    def test_a_cavity_below_the_atmospheric_pressure_cannot_choke(self):
        # a choked cavity whose pressure has fallen below p_a: no shock can recover p_a at the
        # mouth, so the throat unchokes however fast the wall drives the gas; above p_a it stays
        # choked with p_a at the mouth
        for p_ratio, choked in ((0.8, 0.0), (1.3, 1.0)):
            gas = nozzle_gas(sound_speed=20.0)
            gas.update(neck_cavity(r_n=0.05), 1.0, 1.0, r_n=0.05, z_n=-1.0, ur_n=-2.0)
            x = math.log(p_ratio) / self.G
            gas._cav.update(x=x, rho=math.exp(x), D=0.0, Ddot=0.0, choked=True)
            info = gas.update(neck_cavity(r_n=0.049), 1.001, 1.0, r_n=0.049, z_n=-1.0,
                              ur_n=-2.0)
            self.assertEqual(info["gas_choked"], choked, p_ratio)
            if choked:
                self.assertAlmostEqual(gas._tab["P"][-1], 0.0, delta=1e-12 * gas.ambient_pressure)

    def test_the_nozzle_needs_a_gas_with_an_ambient_pressure(self):
        with self.assertRaises(ValueError):
            nozzle_gas(density_ratio=0.0)

    def test_a_rebuild_keeps_the_cavity_and_a_restart_continues(self):
        gas, infos = self.choked_run()
        cav = dict(gas._cav)
        tables = json.dumps(gas._tab)
        gas.update(neck_cavity(r_n=0.17), infos[-1][0], 1.0, r_n=0.17, z_n=-1.0)
        self.assertEqual(gas._cav["rho"], cav["rho"])
        self.assertEqual(json.dumps(gas._tab), tables)
        stored = json.loads(json.dumps(gas.state()))
        other = nozzle_gas(sound_speed=20.0)
        other.load(stored)
        for g in (gas, other):
            g.update(neck_cavity(r_n=0.16), infos[-1][0] + 0.005, 1.0, r_n=0.16, z_n=-1.0)
        self.assertEqual(json.dumps(other._tab), json.dumps(gas._tab))
        self.assertEqual(other._cav, gas._cav)
        # a state of the incompressible law starts the cavity again, unchoked
        m1 = CavityGas(density_ratio=1.2e-3, sound_speed=20.0, applied=True)
        m1.update(neck_cavity(r_n=0.2), 1.0, 1.0)
        fresh = nozzle_gas(sound_speed=20.0)
        fresh.load(json.loads(json.dumps(m1.state())))
        self.assertIsNone(fresh._cav)


def tilted_edge(theta, sigma, ur=0.0, uz=-1.0):
    s = np.linspace(0.0, 0.1, 5)
    r, z = 1.0 + s * math.sin(theta), -1.0 + s * math.cos(theta)
    return Chain(r, z, np.full(5, ur), np.full(5, uz))


class EdgePowerTests(unittest.TestCase):
    def test_surface_tension_power_at_the_pinned_edge(self):
        # the free surface leaves the edge at the angle theta from the vertical; the outward
        # tangent at its end is -(sin theta, cos theta), and the power 2 pi r_e sigma t_b . u_e
        # with u_e = (0, u_z) the velocity of the edge node, whatever the liquid's radial velocity
        sigma = 1 / 274.7
        for theta in (0.0, 0.3, -0.4, 1.4):
            want = 2 * math.pi * sigma * math.cos(theta)  # u_z = -1
            for ur in (0.0, 1.1):
                self.assertAlmostEqual(edge_power(tilted_edge(theta, sigma, ur=ur), sigma), want,
                                       delta=1e-14)
        self.assertEqual(edge_power(tilted_edge(0.3, sigma, ur=0.5, uz=0.0), sigma), 0.0)
        self.assertEqual(edge_power(tilted_edge(0.3, sigma), 0.0), 0.0)


# ----------------------------------------------------------------------------- parameters


class GasParameterTests(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(CASE.read_text())

    def test_the_default_case_is_passive(self):
        ph = Physics.from_case(self.case["physics"])
        self.assertEqual(ph.gas_model, "passive")
        self.assertFalse(ph.gas_applied)

    def test_gas_fields_are_validated_together(self):
        bad = {"gas_model": "euler", "gas_density_ratio": 1.5, "gas_sound_speed": 0,
               "gas_mach_limit": 2.0, "gas_unsteady": "yes", "gas_mouth_z": "top",
               "gas_gamma": 1.0, "gas_quasisteady_limit": -0.5}
        case = json.loads(json.dumps(self.case))
        case["physics"].update(bad)
        problems = case_problems(case)
        for name in bad:
            self.assertTrue(any(f"physics.{name}" in p for p in problems), (name, problems))
        good = json.loads(json.dumps(self.case))
        good["physics"].update(gas_model="bernoulli1d", gas_density_ratio=1.2e-3,
                               gas_sound_speed=343.0, gas_mach_limit=0.3, gas_unsteady=True,
                               gas_mouth_z=0.0)
        self.assertEqual(case_problems(good), [])
        self.assertTrue(Physics.from_case(good["physics"]).gas_applied)
        with self.assertRaises(ValueError):
            Physics.from_case({**good["physics"], "gas_mach_limit": 0.0})
        nozzle = {**good["physics"], "gas_model": "nozzle", "gas_gamma": 1.4,
                  "gas_quasisteady_limit": 0.5}
        self.assertEqual(case_problems({**good, "physics": nozzle}), [])
        ph = Physics.from_case(nozzle)
        self.assertTrue(ph.gas_applied)
        self.assertAlmostEqual(ph.gas_pressure, 1.2e-3 * 343.0**2 / 1.4, delta=1e-12)
        self.assertEqual(CavityGas.from_physics(ph).law, "nozzle")
        for bad_value in ({"gas_gamma": 3.5}, {"gas_quasisteady_limit": 0.0},
                          {"gas_density_ratio": 0.0}):
            with self.assertRaises(ValueError):
                Physics.from_case({**nozzle, **bad_value})
        # a gas of zero density is allowed with the incompressible law, not with the nozzle
        problems = case_problems({**good, "physics": {**nozzle, "gas_density_ratio": 0.0}})
        self.assertEqual(problems,
                         ["physics.gas_density_ratio must be positive with the nozzle gas"])
        self.assertEqual(case_problems({**good, "physics": {**good["physics"],
                                                            "gas_density_ratio": 0.0}}), [])

    def test_runner_and_schema_table_list_the_gas_fields(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "runner_gas", ROOT / "simulationCases" / "run_disk_cavity.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        table = (ROOT / "simulationCases" / "README.md").read_text()
        for name in ("gas_model", "gas_density_ratio", "gas_sound_speed", "gas_mach_limit",
                     "gas_unsteady", "gas_mouth_z", "gas_gamma", "gas_quasisteady_limit"):
            self.assertIn(f"physics.{name}", runner.CASE_FIELDS_USED)
            self.assertIn(f"`physics.{name}`", table)
        for model in ("passive", "bernoulli1d", "nozzle"):
            self.assertIn(f"`{model}`", table)
        for stop in ("gas-mach-limit", "gas-quasi-steady-limit", "gas-sonic-limit"):
            self.assertIn(stop, runner.DECLARED_STOPS)


# ----------------------------------------------------------------------------- driver


def neck_cavity(r_n=0.2, z_n=-1.0, z_d=-2.0, closing=-2.0, n=801):
    """A cavity from the disk edge with a neck of radius ``r_n`` at ``z_n``, its wall closing at
    ``closing``, open to a flat surface at ``z = 0.3``."""
    z = np.linspace(z_d, 0.3, n)
    r = r_n + (1 - r_n) * ((z - z_n) / (z_d - z_n)) ** 2
    rr = np.linspace(r[-1], 5.0, 60)[1:]
    return Chain(np.concatenate([r, rr]), np.concatenate([z, np.full(len(rr), 0.3)]),
                 np.concatenate([np.full(n, closing), np.zeros(len(rr))]),
                 np.zeros(n + len(rr)))


def still_neck_cavity(r_n=0.19, r_2=None, z_2=-0.3, width=0.05, z_n=-1.0, z_d=-2.0,
                      closing=-2.0, n=801):
    """The cavity of :func:`neck_cavity` with its wall closing at ``closing`` below the neck and
    still from the neck up, so that the gas flux is uniform above the throat; with ``r_2``, a
    Gaussian dip of the wall to the radius ``r_2`` at ``z_2`` adds a second, wider constriction
    above the neck."""
    z = np.linspace(z_d, 0.3, n)

    def shape(zz):
        return r_n + (1 - r_n) * ((zz - z_n) / (z_d - z_n)) ** 2

    r = shape(z)
    if r_2 is not None:
        r = r - (shape(z_2) - r_2) * np.exp(-(((z - z_2) / width) ** 2))
    rr = np.linspace(r[-1], 5.0, 60)[1:]
    return Chain(np.concatenate([r, rr]), np.concatenate([z, np.full(len(rr), 0.3)]),
                 np.concatenate([np.where(z < z_n, closing, 0.0), np.zeros(len(rr))]),
                 np.zeros(n + len(rr)))


class FakeGasProblem:
    """The parts of DiskCavityProblem a pre-pinch measurement, its states and stops touch."""

    def __init__(self, gas_model="bernoulli1d", sound_speed=343.0, t=1.0):
        self.phys = Physics(froude=5.1, weber=None, reynolds=2e4, gas_model=gas_model,
                            gas_sound_speed=sound_speed)
        self.gas = CavityGas.from_physics(self.phys)
        self.mesh_settings = SimpleNamespace(h_interface=0.025)
        self.remesh_count = 0
        self.t = t
        self.template = SimpleNamespace(focus=None, pinched=False)
        self.chain = neck_cavity()

    def time(self):
        return self.t

    def internal_time(self):
        return self.t

    time_offset = 0.0

    def chains(self):
        return [self.chain]

    # the gas power is stood in for by the applied pressure at a point of the wall, so that it
    # depends on the tables in force
    PROBE = (0.4, -1.5)

    def gas_power(self):
        return self.gas.pressure(*self.PROBE) if self.gas.on else 0.0

    def observables(self):
        out = {k: 0.0 for k in ("volume", "kinetic_energy", "momentum_z", "potential_energy",
                                "dissipation", "area", "gas_force_z")}
        out["gas_power"] = self.gas_power()
        return out

    def active_mesh_template(self):
        return self.template

    def save_state(self, path, quiet=True):
        Path(path).write_bytes(b"state")


class DriverGasTests(unittest.TestCase):
    def driver(self, pb, **settings):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        drv = CollapseDriver(pb, DriverSettings(**settings), Path(tmp.name))
        self.addCleanup(drv._rows.close)
        self.addCleanup(drv._events.close)
        return drv, Path(tmp.name)

    def events(self, out):
        return [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]

    def test_measurement_records_the_gas_and_the_mach_limit_stops_the_air_run(self):
        # sound speed chosen so that the neck is beyond the default Mach limit of 0.3
        pb = FakeGasProblem(sound_speed=10.0)
        drv, out = self.driver(pb)
        m = drv.measure()
        for k in GAS_COLUMNS:
            self.assertIn(k, m)
        self.assertGreater(m["mach_neck"], 0.3)
        self.assertLess(m["z_stag"], m["z_n"])
        self.assertLess(m["p_gas_neck"], 0.0)
        self.assertEqual(drv._stop(m)["reason"], "gas-mach-limit")
        self.assertEqual([e["event"] for e in self.events(out)], ["gas-start"])
        # the passive gas reports the same kinematics and never stops on them
        passive = FakeGasProblem(gas_model="passive", sound_speed=10.0)
        drv2, _ = self.driver(passive)
        m2 = drv2.measure()
        self.assertEqual(m2["mach_neck"], m["mach_neck"])
        self.assertIsNone(drv2._stop(m2))
        self.assertIn("mach_neck", CollapseDriver.COLUMNS)

    def test_the_nozzle_stops_at_its_quasi_steady_limit_and_not_on_the_mach_number(self):
        # c0 = 5: the acoustic time (1/5) is twice the closing time of the neck (0.2/2)
        pb = FakeGasProblem(gas_model="nozzle", sound_speed=5.0)
        drv, out = self.driver(pb)
        m = drv.measure()
        self.assertAlmostEqual(m["acoustic_ratio"], 2.0, delta=1e-6)
        self.assertGreater(m["mach_neck"], 0.3)
        stop = drv._stop(m)
        self.assertEqual(stop["reason"], "gas-quasi-steady-limit")
        # below the limit: no stop, whatever the Mach number (c0 = 60: no section clamped)
        pb2 = FakeGasProblem(gas_model="nozzle", sound_speed=60.0)
        drv2, _ = self.driver(pb2)
        m2 = drv2.measure()
        self.assertLess(m2["acoustic_ratio"], pb2.phys.gas_quasisteady_limit)
        self.assertGreater(m2["mach_neck"], 0.3)
        self.assertIsNone(drv2._stop(m2))
        for k in ("p_cav", "rho_cav", "mdot_neck", "gas_choked"):
            self.assertTrue(math.isfinite(m2[k]), k)

    def test_an_inflow_beyond_the_sonic_flux_of_a_section_stops_the_nozzle(self):
        # a narrow, nearly still neck while the disk sweeps the cavity open: the inflow through
        # the neck exceeds its sonic mass flux, which the law cannot choke
        pb = FakeGasProblem(gas_model="nozzle")
        pb.chain = neck_cavity(r_n=0.02, closing=-0.01)
        drv, _ = self.driver(pb)
        m = drv.measure()
        self.assertLess(m["acoustic_ratio"], pb.phys.gas_quasisteady_limit)
        self.assertGreater(pb.gas.clamped, 0)
        self.assertLess(pb.gas.diagnostics["mdot"][pb.gas.diagnostics["throat"]], 0.0)  # inflow
        stop = drv._stop(m)
        self.assertEqual(stop["reason"], "gas-sonic-limit")
        self.assertEqual(stop["clamped_sections"], pb.gas.clamped)
        # a closing neck at a Mach number of about 0.4 clamps nothing and does not stop
        pb2 = FakeGasProblem(gas_model="nozzle", sound_speed=60.0)
        drv2, _ = self.driver(pb2)
        m2 = drv2.measure()
        self.assertGreater(m2["mach_neck"], 0.3)
        self.assertIsNone(drv2._stop(m2))
        self.assertEqual(pb2.gas.clamped, 0)
        # a sonic neck the law does not choke (c0 = 25) clamps its sections and stops too
        pb3 = FakeGasProblem(gas_model="nozzle", sound_speed=25.0)
        drv3, _ = self.driver(pb3)
        m3 = drv3.measure()
        self.assertEqual(m3["gas_choked"], 0.0)
        self.assertGreater(pb3.gas.clamped, 0)
        self.assertEqual(drv3._stop(m3)["reason"], "gas-sonic-limit")

    def test_a_constriction_behind_the_shock_beyond_its_sonic_flux_stops_the_nozzle(self):
        # c0 = 20: the throat chokes at the second table, with a shock above it. The wall is still
        # from the neck up, so the mass flux is uniform there and every section above the throat
        # passes it at the cavity's stagnation state. Behind the shock the stagnation pressure is
        # the lower p_02, and a section there passes the flux only if its area is at least
        # A_t p_b/p_02: a second constriction narrower than that is clamped and stops the run
        def choke(r_2=None):
            pb = FakeGasProblem(gas_model="nozzle", sound_speed=20.0)
            pb.chain = still_neck_cavity(r_n=0.2, r_2=r_2)
            drv, _ = self.driver(pb)
            drv.measure()
            pb.t, pb.chain = 1.005, still_neck_cavity(r_n=0.19, r_2=r_2)
            m = drv.measure()
            self.assertEqual(m["gas_choked"], 1.0)
            self.assertLess(m["acoustic_ratio"], pb.phys.gas_quasisteady_limit)
            gas, d = pb.gas, pb.gas.diagnostics
            area = math.pi * np.asarray(gas._tab["r"]) ** 2
            # rho u A from the tabulated pressure, speed and Mach number (p = rho c^2/gamma),
            # against the mass flux the section must pass
            rho = (gas.gamma * (gas.ambient_pressure + np.asarray(gas._tab["P"])) * d["M"] ** 2
                   / (gas.density_ratio * d["u"] ** 2))
            deviation = rho * d["u"] * area / d["mdot"] - 1
            js = int(np.searchsorted(d["z"], m["z_shock"]))  # the first section behind the shock
            return drv, m, area, deviation, js

        drv, m, area, deviation, js = choke()
        gas, it = drv.pb.gas, drv.pb.gas.diagnostics["throat"]
        self.assertGreater(js, it + 1)
        self.assertLess(m["z_shock"], -0.3 - 3 * 0.05)  # below the second constriction
        self.assertEqual(gas.clamped, 0)
        self.assertIsNone(drv._stop(m))
        self.assertLess(np.max(np.abs(deviation[js:])), 1e-12)
        self.assertLess(np.max(np.abs(deviation)), 1e-12)
        # p_02/p_b from the static pressure p_a at the mouth and the cavity's pressure
        ratio = 1 / (float(static_pressure_ratio(gas.diagnostics["M"][-1], gas.gamma))
                     * (1 + m["p_cav"] / gas.ambient_pressure))
        self.assertLess(ratio, 0.9)
        # a second constriction whose area lies midway between A_t and A_t p_b/p_02
        r_t = math.sqrt(area[it] / math.pi)
        drv2, m2, area2, deviation2, js2 = choke(r_2=r_t * math.sqrt(0.5 * (1 + 1 / ratio)))
        gas2 = drv2.pb.gas
        self.assertEqual((gas2.diagnostics["throat"], js2), (it, js))  # the same throat and shock
        self.assertTrue(area[it] < np.min(area2[js2:]) < area[it] / ratio)
        self.assertGreater(gas2.clamped, 0)
        # the clamped sections are those behind the shock whose mass flux is not passed
        self.assertLess(np.max(np.abs(deviation2[:js2])), 1e-12)
        self.assertLess(np.min(deviation2), -0.05)
        self.assertEqual(int(np.count_nonzero(deviation2 < -1e-12)), gas2.clamped)
        stop = drv2._stop(m2)
        self.assertEqual(stop["reason"], "gas-sonic-limit")
        self.assertEqual(stop["clamped_sections"], gas2.clamped)

    def test_the_gas_power_of_a_row_is_that_of_the_tables_that_drove_its_step(self):
        # the first table (gas-start) drove no step: its row records no gas power, and the power
        # of the new tables as the power at the start of the next step
        pb = FakeGasProblem()
        drv, _ = self.driver(pb)
        m0 = drv.measure()
        self.assertEqual(m0["gas_power"], 0.0)
        self.assertNotEqual(m0["gas_power_next"], 0.0)
        self.assertEqual(m0["gas_power_next"], pb.gas.pressure(*pb.PROBE))
        # a step later the row records the old tables at the new surface, then rebuilds them
        pb.t, pb.chain = 1.002, neck_cavity(r_n=0.19)
        m1 = drv.measure()
        self.assertEqual(m1["gas_power"], m0["gas_power_next"])  # the probe is a fixed point
        self.assertEqual(m1["gas_power_next"], pb.gas.pressure(*pb.PROBE))
        self.assertNotEqual(m1["gas_power_next"], m1["gas_power"])
        # the passive gas applies nothing
        passive = FakeGasProblem(gas_model="passive")
        drv2, _ = self.driver(passive)
        m2 = drv2.measure()
        self.assertEqual((m2["gas_power"], m2["gas_power_next"]), (0.0, 0.0))

    def test_a_restart_from_a_choked_state_records_no_change_of_regime(self):
        pb = FakeGasProblem(gas_model="nozzle", sound_speed=20.0)
        drv, out = self.driver(pb)
        drv.measure()
        pb.t, pb.chain = 1.005, neck_cavity(r_n=0.19)
        self.assertEqual(drv.measure()["gas_choked"], 1.0)
        self.assertEqual([e["event"] for e in self.events(out)], ["gas-start", "gas-choked"])
        drv.save_state()
        meta = json.loads((out / "states" / "state_0000.json").read_text())
        again = FakeGasProblem(gas_model="nozzle", sound_speed=20.0, t=1.005)
        again.chain = neck_cavity(r_n=0.19)
        drv2, out2 = self.driver(again)
        drv2.restore(meta)
        self.assertTrue(again.gas.choked)
        drv2.measure()  # the same time: the cavity and its regime are kept
        again.t, again.chain = 1.01, neck_cavity(r_n=0.18)
        self.assertEqual(drv2.measure()["gas_choked"], 1.0)
        self.assertEqual([e["event"] for e in self.events(out2)
                          if e["event"].startswith("gas-")], [])

    def test_an_undefined_cavity_stops_the_air_run(self):
        pb = FakeGasProblem()
        # the outer surface deep below the mouth, at the cavity wall; the node before it halfway,
        # so that no quadratic edge of the chain bulges across the axis
        c = pb.chain
        c.z[-4:] = -0.6
        c.r[-4:] = np.linspace(0.35, 0.4, 4)
        c.r[-5], c.z[-5] = 0.5 * (c.r[-6] + 0.35), 0.5 * (c.z[-6] - 0.6)
        drv, _ = self.driver(pb)
        self.assertEqual(drv._stop(drv.measure())["reason"], "gas-cavity-undefined")

    def test_states_carry_the_tables_and_a_post_cut_restart_has_no_gas_pressure(self):
        pb = FakeGasProblem()
        drv, out = self.driver(pb)
        drv.measure()
        pb.t = 1.002
        pb.chain = neck_cavity(r_n=0.19)
        drv.measure()
        drv.save_state()
        meta = json.loads((out / "states" / "state_0000.json").read_text())
        self.assertEqual(meta["gas"]["prev"]["t"], 1.002)
        again = FakeGasProblem(t=1.002)
        again.chain = neck_cavity(r_n=0.19)
        drv2, out2 = self.driver(again)
        drv2.restore(meta)
        drv2.measure()  # the same time: tables rebuilt, the rate kept, no new start
        np.testing.assert_array_equal(again.gas._dqdt, pb.gas._dqdt)
        self.assertNotIn("gas-start", [e["event"] for e in self.events(out2)])
        post = FakeGasProblem(t=1.002)
        drv3, _ = self.driver(post)
        drv3.restore({**meta, "phase": "post"})
        self.assertFalse(post.gas.on)

    def test_states_carry_the_nozzle_cavity(self):
        pb = FakeGasProblem(gas_model="nozzle", sound_speed=20.0)
        drv, out = self.driver(pb)
        drv.measure()
        pb.t, pb.chain = 1.005, neck_cavity(r_n=0.19)
        m = drv.measure()
        self.assertEqual(m["gas_choked"], 1.0)
        drv.save_state()
        meta = json.loads((out / "states" / "state_0000.json").read_text())
        self.assertEqual(meta["gas"]["cavity"], pb.gas._cav)
        again = FakeGasProblem(gas_model="nozzle", sound_speed=20.0, t=1.005)
        again.chain = neck_cavity(r_n=0.19)
        drv2, _ = self.driver(again)
        drv2.restore(meta)
        m2 = drv2.measure()
        for k in ("p_cav", "rho_cav", "mdot_neck", "gas_choked", "p_gas_neck"):
            self.assertEqual(m2[k], m[k], k)


# ----------------------------------------------------------------------------- pyoomph


def flat_layer_problem(gas):
    """An axisymmetric liquid annulus ``0.5 <= r <= 1.5``, ``0 <= z <= 1``, free-slip side walls
    and bottom, the gas traction on its free top."""
    from pyoomph import Problem
    from pyoomph.equations.ALE import PseudoElasticMesh
    from pyoomph.equations.generic import DirichletBC
    from pyoomph.equations.navier_stokes import NavierStokesEquations, NavierStokesFreeSurface
    from pyoomph.meshes.simplemeshes import RectangularQuadMesh

    class Layer(Problem):
        def define_problem(self):
            self.set_coordinate_system("axisymmetric")
            self.add_mesh(RectangularQuadMesh(N=[6, 4], size=[1.0, 1.0], lower_left=[0.5, 0.0]))
            eqs = NavierStokesEquations(mass_density=1, dynamic_viscosity=1)
            eqs += PseudoElasticMesh()
            eqs += DirichletBC(velocity_x=0, mesh_x=True) @ "left"
            eqs += DirichletBC(velocity_x=0, mesh_x=True) @ "right"
            eqs += DirichletBC(velocity_y=0, mesh_y=True) @ "bottom"
            eqs += NavierStokesFreeSurface(surface_tension=0,
                                           additional_normal_traction=gas.traction()) @ "top"
            self.add_equations(eqs @ "domain")

    return Layer()


@unittest.skipIf(pyoomph is None, "pyoomph is not installed")
class TractionSolverTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def layer(self, gas, name):
        pb = flat_layer_problem(gas)
        pb.set_output_directory(str(self.out / name))
        pb.quiet()
        return pb

    @staticmethod
    def step(pb, dt=1e-2):
        t = pb.get_current_time(dimensional=False, as_float=True)
        pb.run(t + dt, timestep=dt, maxstep=dt, outstep=False, temporal_error=1.0)

    def test_a_uniform_gas_pressure_is_the_liquid_pressure_at_a_flat_surface(self):
        gas = CavityGas(density_ratio=0.5, sound_speed=343.0, mouth_z=5.0, applied=True)
        gas.set_tables([-1.0, 0.5, 2.0, 4.0], [3.0] * 4, [0.0] * 4, [10.0] * 4)
        pb = self.layer(gas, "sign")
        with pb:
            pb.initialise()
            self.step(pb)
            cache = pb.get_cached_mesh_data("domain", nondimensional=True, tesselate_tri=False)
            p = np.asarray(cache.get_data("pressure"))
            w = np.asarray(cache.get_data("velocity_y"))
        np.testing.assert_allclose(p, 1.5, rtol=0, atol=1e-12)  # +Lambda P_0: pushes on the liquid
        self.assertLess(np.max(np.abs(w)), 1e-12)

    def test_a_uniform_nozzle_pressure_is_the_liquid_pressure_at_a_flat_surface(self):
        gas = CavityGas(density_ratio=0.5, sound_speed=343.0, mouth_z=5.0, applied=True,
                        law="nozzle")
        gas.set_nozzle_tables([-1.0, 0.5, 2.0, 4.0], [1.5] * 4, [0.0] * 4, [10.0] * 4)
        pb = self.layer(gas, "sign-nozzle")
        with pb:
            pb.initialise()
            self.step(pb)
            cache = pb.get_cached_mesh_data("domain", nondimensional=True, tesselate_tri=False)
            p = np.asarray(cache.get_data("pressure"))
        np.testing.assert_allclose(p, 1.5, rtol=0, atol=1e-12)

    def test_the_jacobian_of_the_nozzle_traction_matches_finite_differences(self):
        gas = CavityGas(density_ratio=0.5, sound_speed=343.0, mouth_z=5.0, applied=True,
                        law="nozzle")
        z = [-1.0, 0.5, 2.0, 4.0]
        gas.set_nozzle_tables(z, [2 + 3 * v for v in z], [0.5 - 0.4 * v for v in z],
                              [10.0 + 0.5 * v for v in z])
        self.assertLess(self.jacobian_error(gas, "jacobian-nozzle"), 1e-6)

    def jacobian_error(self, gas, name):
        """Largest relative mismatch between the analytic Jacobian columns of the node positions
        and central finite differences of the residual."""
        pb = self.layer(gas, name)
        with pb:
            pb.initialise()
            self.step(pb)
            _, J = pb.assemble_jacobian(with_residual=True)
            x0, is_position = pb.get_current_dofs()
            x0 = np.asarray(x0, dtype=float)
            h, worst = 1e-6, 0.0
            for j in np.flatnonzero(np.asarray(is_position, dtype=bool)):
                res = []
                for sign in (1, -1):
                    x = x0.copy()
                    x[j] += sign * h
                    pb.set_current_dofs(x.tolist())
                    res.append(np.asarray(pb.assemble_jacobian(with_residual=True)[0]))
                fd = (res[0] - res[1]) / (2 * h)
                col = np.asarray(J[:, j].todense()).ravel()
                err = np.max(np.abs(fd - col)) / max(np.max(np.abs(col)), 1e-12)
                worst = max(worst, float(err))
            pb.set_current_dofs(x0.tolist())
        return worst

    def test_the_jacobian_of_the_traction_matches_finite_differences(self):
        gas = CavityGas(density_ratio=0.5, sound_speed=343.0, mouth_z=5.0, applied=True)
        z = [-1.0, 0.5, 2.0, 4.0]
        gas.set_tables(z, [2 + 3 * v for v in z], [1 + 2 * v for v in z], [10.0] * 4)
        pb = self.layer(gas, "jacobian")
        with pb:
            pb.initialise()
            self.step(pb)
            _, J = pb.assemble_jacobian(with_residual=True)
            x0, is_position = pb.get_current_dofs()
            x0 = np.asarray(x0, dtype=float)
            h, worst = 1e-6, 0.0
            for j in np.flatnonzero(np.asarray(is_position, dtype=bool)):
                res = []
                for sign in (1, -1):
                    x = x0.copy()
                    x[j] += sign * h
                    pb.set_current_dofs(x.tolist())
                    res.append(np.asarray(pb.assemble_jacobian(with_residual=True)[0]))
                fd = (res[0] - res[1]) / (2 * h)
                col = np.asarray(J[:, j].todense()).ravel()
                err = np.max(np.abs(fd - col)) / max(np.max(np.abs(col)), 1e-12)
                worst = max(worst, float(err))
            pb.set_current_dofs(x0.tolist())
        # (with the table slopes omitted from the Jacobian this measure is about 2e-2)
        self.assertLess(worst, 1e-6)


@unittest.skipIf(pyoomph is None, "pyoomph is not installed")
class PassiveEquivalenceTests(unittest.TestCase):
    """From one passive state with a cavity (the gas tables built), the driver with the gas of
    zero density repeats the passive steps to the run-to-run noise of the solver (bit for bit
    when that is deterministic, as it is with ``MKL_CBWR=COMPATIBLE`` on a short run), and the gas
    of air density changes them."""

    MESH = dict(h_interface=0.15, h_edge=0.04, h_max=2.0, initial_interface_points=61)
    NOISE = 1e-12  # relative; the solver's own run-to-run differences are below it

    def problem(self, out, **gas):
        from gravity_collapse.mesh import MeshSettings
        from gravity_collapse.problem import DiskCavityProblem

        physics = Physics.from_case({**json.loads(CASE.read_text())["physics"], **gas})
        pb = DiskCavityProblem(physics, mesh=MeshSettings(**self.MESH))
        pb.set_output_directory(str(out))
        pb.quiet()
        return pb

    def continue_from(self, state, out, steps, **gas):
        from pyoomph.output.states import copy_state_file

        meta = json.loads(state.with_suffix(".json").read_text())
        pb = self.problem(out, **gas)
        with pb:
            pb.initialise()
            drv = CollapseDriver(pb, DriverSettings(max_steps=meta["step"] + steps,
                                                    field_snapshots=False, state_dt=1e9,
                                                    dt_max=0.05), out)
            local = out / "restart.dump"
            copy_state_file(str(state), str(local))
            pb.load_state(str(local))
            drv.restore(meta)
            drv.run()
            drv._rows.close()
            drv._events.close()
            dofs = np.asarray(pb.get_current_dofs()[0], dtype=float)
        lines = (out / "collapse.txt").read_text().splitlines()
        names = lines[0][2:].split("\t")
        rows = np.array([[float(v) for v in line.split("\t")] for line in lines[1:]])
        keep = [i for i, k in enumerate(names)
                if k not in ("wall_s", "p_gas_neck", "p_gas_disk", "gas_power", "gas_force_z")]
        self.columns = [names[i] for i in keep]
        return dofs, rows[:, keep]

    def test_zero_gas_density_reproduces_the_passive_gas(self):
        from unittest import mock

        import gravity_collapse.gas as gas_module

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        # a shallow cavity is enough here: build the tables from a depth of 0.02
        with mock.patch.object(gas_module, "GAS_MIN_DEPTH", 0.02):
            pb = self.problem(root / "base")
            with pb:
                pb.initialise()
                drv = CollapseDriver(pb, DriverSettings(t_end=0.11, field_snapshots=False,
                                                        state_dt=1e9, dt_max=0.05), root / "base")
                drv.run()
                self.assertTrue(pb.gas.valid and pb.gas._z, "no gas table at the start state")
                drv.save_state("start")
                drv._rows.close()
                drv._events.close()
            state = next((root / "base" / "states").glob("start_*.dump"))
            dofs, rows = self.continue_from(state, root / "passive", 4)
            dofs0, rows0 = self.continue_from(state, root / "lambda0", 4, gas_model="bernoulli1d",
                                              gas_density_ratio=0.0)
            dofs1, _ = self.continue_from(state, root / "air", 4, gas_model="bernoulli1d")
        self.assertEqual(dofs0.shape, dofs.shape)
        scale = np.max(np.abs(dofs))
        self.assertLessEqual(np.max(np.abs(dofs0 - dofs)), self.NOISE * scale)
        np.testing.assert_allclose(rows0, rows, rtol=self.NOISE, atol=self.NOISE)
        self.assertEqual(dofs1.shape, dofs.shape)
        self.assertGreater(np.max(np.abs(dofs1 - dofs)), 1e3 * self.NOISE * scale)
        # the energy budget of the passive steps, dE/dt + D = disk_power + edge_power, closes to
        # the time-stepping error of this coarse mesh (a few per cent of the disk's work; a disk
        # power of the wrong sign would leave an error of order one). The edge term is too small
        # here to be resolved: test_the_budget_resolves_the_sign_of_the_edge_power checks it.
        residual, work, _ = self.budget(rows)
        self.assertGreater(work, 0.0)
        self.assertLess(abs(residual), 0.05 * work)

    def budget(self, rows):
        """Residual of ``dE + int D dt = int (disk_power + edge_power) dt`` over the rows, the
        work of the disk and edge, and that of the edge alone (trapezoidal rule)."""
        c = {k: rows[:, i] for i, k in enumerate(self.columns)}
        e = c["kinetic_energy"] + c["potential_energy"] + c["surface_energy"]
        t = c["time"]
        work = np.trapezoid(c["disk_power"] + c["edge_power"], t)  # no gas power: passive
        lost = np.trapezoid(c["dissipation"], t)
        return e[-1] - e[0] + lost - work, work, np.trapezoid(c["edge_power"], t)

    def test_the_budget_resolves_the_sign_of_the_edge_power(self):
        # with strong surface tension (We = 1) the work of the surface tension at the pinned edge
        # is about 40 per cent of the disk's: the budget closes with it to a small fraction of it,
        # and would miss it by about its size without it or twice that with the opposite sign
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        pb = self.problem(root / "base", weber=1.0)
        with pb:
            pb.initialise()
            drv = CollapseDriver(pb, DriverSettings(t_end=0.11, field_snapshots=False,
                                                    state_dt=1e9, dt_max=0.05), root / "base")
            drv.run()
            drv.save_state("start")
            drv._rows.close()
            drv._events.close()
        state = next((root / "base" / "states").glob("start_*.dump"))
        _, rows = self.continue_from(state, root / "strong", 4, weber=1.0)
        residual, work, edge = self.budget(rows)
        self.assertGreater(edge, 0.2 * work)
        self.assertLess(abs(residual), 0.15 * edge)
        self.assertGreater(abs(residual + edge), 0.8 * edge)  # without the edge term
        self.assertGreater(abs(residual + 2 * edge), 1.6 * edge)  # with its sign reversed


if __name__ == "__main__":
    unittest.main()
