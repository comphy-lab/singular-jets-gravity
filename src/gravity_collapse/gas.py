"""Gas in the cavity before pinch-off: two quasi-one-dimensional models of the air.

Below the mouth height ``z_m`` the gas fills the cavity between the disk and the free surface.
Both models are inviscid and one-dimensional along ``z``. The volume flux ``Q(z, t)`` through the
horizontal section at height ``z`` that the motion of the disk and the cavity wall displaces
(:func:`~gravity_collapse.geometry.cavity_flux`) sets the kinematic speed ``Q/A``, with
``A = pi r^2``. Pressures are gauge pressures in units of ``rho V0^2``; ``Lambda = rho_g/rho`` is
the ratio of the ambient gas density to the liquid density. The gas pushes on the liquid with the
traction ``-P_g n`` (``n`` out of the liquid): pyoomph's ``additional_normal_traction`` of the
free surface is ``+P_g`` (the free-surface residual adds ``P n . v`` to the bulk stress term, so
the liquid pressure at a flat surface equals ``P``).

Incompressible gas (``gas_model = "bernoulli1d"``). The axial momentum equation
``d_t u + d_z(u^2/2) = -d_z p/rho_g``, integrated from ``z`` to the mouth, gives

    P_g(z) = Lambda [ I(z) + K_m - u(z)^2/2 ],     I(z) = int_z^{z_m} d_t u dz',

with ``u = Q/A`` and, by continuity (``d_t A = -d_z Q``), ``d_t u = d_t Q/A + Q d_z Q/A^2`` at fixed
``z``. The mouth condition ``K_m`` depends on the direction of the flow there: gas leaving the
cavity leaves as a jet at atmospheric static pressure (``K_m = u_m^2/2``, so ``P_g(z_m) = 0``),
while gas entering it is drawn from the atmosphere at rest, at atmospheric stagnation pressure
(``K_m = 0``, so ``P_g(z_m) = -Lambda u_m^2/2``).

Lumped cavity and nozzle (``gas_model = "nozzle"``). The gas is a perfect gas of ratio of specific
heats ``gamma``, homentropic at the ambient state (density ``rho_a``, pressure
``p_a = rho_a c0^2/gamma``, enthalpy ``h_a = c0^2/(gamma - 1)``). The gas below the throat (the
narrowest section of the cavity wall) is a lumped adiabatic cavity of volume ``V_b`` and uniform
density ``rho_b``, with ``p_b = p_a (rho_b/rho_a)^gamma`` and enthalpy
``h_b = h_a (rho_b/rho_a)^(gamma - 1)``. Of the volume flux ``Q_t`` that the motion of the disk and
the wall displaces through the throat, the part ``D = V_b d_t ln rho_b`` compresses the cavity and
the rest leaves it, so that the mass flux through the throat is ``mdot = rho_b (Q_t - D)`` and the
cavity keeps its mass balance ``V_b d_t rho_b = rho_b Q_t - mdot`` (at a fixed section) in both
regimes below. Below the throat the compression flux is shared in proportion to the volume below
each section: the gas volume flux is ``Q_g = Q - g D``, with ``g = V(z)/V_b`` below the throat and
``g = 1`` above it. The flow through the cavity is a quasi-steady isentropic nozzle: at each
section the local Mach number ``M`` follows from the area-Mach relation
``mdot(z)/(A rho_0 c_0) = M (1 + (gamma - 1) M^2/2)^(-(gamma + 1)/(2 (gamma - 1)))`` for the local
stagnation density ``rho_0`` and sound speed ``c_0``, and the static pressure is
``p = p_0 (1 + (gamma - 1) M^2/2)^(-gamma/(gamma - 1))``. The mass flux is ``rho_b Q_g`` below the
throat, and the throat flux plus ``rho_a (Q - Q_t)`` above it. Two regimes:

* unchoked: the gas column from the disk edge to the mouth obeys the unsteady Bernoulli equation
  of the incompressible model for the gas volume flux, ``h_0(z) = h_a + K_m + I(z)`` with
  ``I(z) = int_z^{z_m} d_t(Q_g/A) dz' = I_kin(z) - L(z) d_t D - C(z) D``: ``I_kin`` is the
  inertia of the kinematic flux ``Q``, ``L(z) = int_z^{z_m} g/A dz'`` the inertance of the column
  and ``C(z) = int_z^{z_m} g d_zQ/A^2 dz'`` (the change of ``g`` in time is neglected), and
  ``K_m`` is the mouth condition for the gas speed ``(Q - D)/A`` there. At the disk edge the
  stagnation enthalpy is that of the cavity, ``h_0(z_0) = h_b``, which with ``V_b d_t ln rho_b = D``
  makes the cavity and its column a Helmholtz resonator: for small amplitudes its angular
  frequency is ``c0/sqrt(V_b L(z_0))``. The subsonic branch of the area-Mach relation holds
  everywhere. As ``c0 -> infinity``, ``D -> 0`` and this is the incompressible model.
* choked: the throat is sonic, ``mdot = mdot* = F(1) rho_b c_b A_t`` (``F(1) = 0.5787`` for
  ``gamma = 1.4``, ``c_b`` the cavity's speed of sound), so that ``V_b d_t ln rho_b = Q_t -
  mdot*/rho_b``. The stagnation state is that of the cavity, with no unsteady term (a declared
  simplification). Below the throat the flow is subsonic; above it, supersonic up to a normal
  shock, placed so that the stagnation pressure behind it, ``p_02``, recovers the atmospheric
  static pressure at the mouth, and subsonic from the shock to the mouth.

The regime is decided afresh at every table from the cavity of the previous one: the throat is
choked when the unchoked step would pass at least the choked flux of the stagnation state at the
throat and a normal shock can recover the atmospheric pressure at the mouth (``p_02 < p_b``);
otherwise it is unchoked. The density and the compression flux of the cavity carry over a change
of regime, so that no gas is created or lost there.

The stiffness of the nozzle pressure: at fixed mass flux and stagnation state,
``dP/dr = 2 rho u^2 / (r (1 - M^2))``, which diverges at the sonic point; ``|1 - M^2|`` is taken no
smaller than :data:`SONIC_BAND` there, a declared regularisation of a one-dimensional singularity.

Where the pressure acts. ``P_g`` acts on the cavity wall between the disk edge and the mouth: on
the points of the free surface in that height range that lie no farther from the axis than
``1 + CAVITY_MARGIN`` times the wall radius at their height. Elsewhere the pressure is atmospheric.
The tables are refused (no pressure, and the driver stops a run with an applied gas) when the wall
is not single-valued in ``z``, or when another part of the free surface comes within that margin
of it more than a tenth of the cavity depth below the mouth. While the disk edge is less than
``GAS_MIN_DEPTH`` (one disk radius) below the mouth the cavity is not slender and its gas not
one-dimensional: no table is built and no pressure applied (the gauge pressure there is of order
``Lambda V^2``).

Discretisation. Tables on the nodes of the cavity wall are built from the measured free surface
after every accepted step and after every rebuild, and are held fixed during the next step (one
step lagged). ``d_t Q`` is the backward difference at fixed ``z`` between the tables of the last
two accepted steps. The cavity of the nozzle law is advanced from one accepted table to the next
by the backward Euler method in ``ln rho_b`` and ``D``, with the tables of the new time (an
implicit step, stable for any step, whose numerical damping of the resonator is of first order in
the step); a rebuild at the same time keeps the tables' rate and the cavity. The first table
(``gas-start``) has ``d_t Q = 0``: it lacks the unsteady term ``int d_t Q/A dz`` of ``I``, which
enters from the next accepted step on, a transient of one step in the applied pressure. The cavity
of the nozzle law starts unchoked and uncompressed (``D = 0``), at the stagnation state of the
rigid column. During a step the traction at the current position ``(r, z)`` of each point of the
free surface is, with the tables interpolated linearly in ``z``,

    bernoulli1d:  Lambda [ P_0(z) - Q(z)^2 / (2 pi^2 r^4) ],   P_0 = I + K_m,
    nozzle:       P(z) + K(z) (r - r_w(z)),

where ``r_w`` is the wall radius of the table and ``K = dP/dr``: ``r^-4`` and the linear term in
``r`` are implicit, so that the stiffness of the suction enters the Jacobian, and the derivatives of
the tables with respect to ``z`` are those of their linear interpolants, read from the current
tables.

Validity. An incompressible gas is a model of air only while the gas speed is small against the
speed of sound; with ``bernoulli1d`` the driver stops once the Mach number at the neck reaches
``gas_mach_limit``. The nozzle law resolves the compression of the cavity but not the propagation
of sound in the gas column, which it treats as incompressible with a lumped inertia; it is a model
of the gas flow only while sound crosses the column above the neck in a short time against the
closing time of the neck. With ``nozzle`` the driver stops once
``acoustic_ratio = ((z_m - z_n)/c0) / (r_n/|u_r|)`` reaches ``gas_quasisteady_limit``. Its default,
1, is a choice rather than a derived bound: at that ratio sound crosses the column once in a
closing time, so that results approaching it, the choked regime included, lie at the edge of the
quasi-steady approximation. The law chokes only an outward flow at the throat; a table in which
any other section, or an inflow, would need more than the sonic mass flux of its own stagnation
state (behind a shock, the lower stagnation pressure ``p_02``) counts its clamped sections
(``clamped``), and the driver stops there (``gas-sonic-limit``). Where the wall closes at the
throat, the flux through the sections just above it grows linearly with height while their area
grows only quadratically, so once the throat chokes those sections need more than the sonic flux:
a run with a closing neck stops at the onset of choking, and the choked regime is not continued.
Neither model has viscous loss,
flow separation or wave propagation in the gas, and both are one-dimensional. After the cut
neither applies a pressure (a declared simplification: the trapped bubble and the gas above it are
at atmospheric pressure).
"""

from __future__ import annotations

import bisect
import math

import numpy as np

from .geometry import CAVITY_MARGIN, CavityFlux, Chain, cavity_flux, gas_neck_diagnostics, \
    stagnation_height

# the disk edge's depth below the mouth from which the cavity has tables and gas pressure
GAS_MIN_DEPTH = 1.0
GAS_COLUMNS = ("Q_neck", "u_gas", "mach_neck", "z_stag", "p_gas_neck", "p_gas_disk",
               "gas_power", "gas_force_z", "gas_power_next", "p_cav", "rho_cav", "mdot_neck",
               "gas_choked", "z_shock", "acoustic_ratio", "V_cav", "Q_cav")
# the smallest |1 - M^2| in the stiffness of the nozzle pressure (module docstring)
SONIC_BAND = 0.2
GAS_LAWS = ("bernoulli1d", "nozzle")

_CALLBACKS: tuple | None = None


# ----------------------------------------------------------------------------- isentropic flow


def mass_flux_function(M, gamma: float):
    """``F(M) = mdot/(A rho_0 c_0) = M (1 + (gamma-1) M^2/2)^(-(gamma+1)/(2(gamma-1)))``."""
    M = np.asarray(M, dtype=float)
    return M * (1 + 0.5 * (gamma - 1) * M * M) ** (-(gamma + 1) / (2 * (gamma - 1)))


def choked_flux_function(gamma: float) -> float:
    """``F(1)``, the largest mass flux per unit area of an isentropic flow (0.5787 for 1.4)."""
    return float((2 / (gamma + 1)) ** ((gamma + 1) / (2 * (gamma - 1))))


def static_pressure_ratio(M, gamma: float):
    """``p/p_0`` of an isentropic flow at the Mach number ``M``."""
    M = np.asarray(M, dtype=float)
    return (1 + 0.5 * (gamma - 1) * M * M) ** (-gamma / (gamma - 1))


def static_density_ratio(M, gamma: float):
    """``rho/rho_0`` of an isentropic flow at the Mach number ``M``."""
    M = np.asarray(M, dtype=float)
    return (1 + 0.5 * (gamma - 1) * M * M) ** (-1 / (gamma - 1))


def mach_from_flux(phi, gamma: float, supersonic: bool = False, iters: int = 90):
    """The Mach number with ``F(M) = phi`` on the subsonic (``M <= 1``) or supersonic branch, by
    bisection; ``phi`` is clipped to ``[0, F(1)]``."""
    fmax = choked_flux_function(gamma)
    phi = np.clip(np.asarray(phi, dtype=float), 0.0, fmax)
    if supersonic:
        lo, hi = np.zeros_like(phi), np.full_like(phi, math.log(1e3))  # log M
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            up = mass_flux_function(np.exp(mid), gamma) > phi  # F falls with M: go higher
            lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        return np.exp(0.5 * (lo + hi))
    lo, hi = np.zeros_like(phi), np.ones_like(phi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        up = mass_flux_function(mid, gamma) < phi
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    return 0.5 * (lo + hi)


def shock_total_pressure_ratio(M, gamma: float):
    """``p_02/p_01`` across a normal shock at the upstream Mach number ``M >= 1``."""
    M2 = np.asarray(M, dtype=float) ** 2
    g = gamma
    return (((g + 1) * M2 / ((g - 1) * M2 + 2)) ** (g / (g - 1))
            * ((g + 1) / (2 * g * M2 - (g - 1))) ** (1 / (g - 1)))


def shock_mach_from_total_pressure_ratio(ratio: float, gamma: float, iters: int = 90) -> float:
    """The upstream Mach number of the normal shock with ``p_02/p_01 = ratio`` (``0 < ratio < 1``),
    by bisection."""
    lo, hi = 1.0, 50.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if float(shock_total_pressure_ratio(mid, gamma)) > ratio:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _increasing_root(f, x0: float, lower: float, iters: int = 200) -> float:
    """The root of an increasing function ``f`` (which returns its value and slope) above
    ``lower``: Newton steps from ``x0``, replaced by bisection of the bracket found so far (or a
    step half-way to ``lower``) when they leave it."""
    lo, hi, x = lower, math.inf, x0
    for _ in range(iters):
        value, slope = f(x)
        if value == 0:
            return x
        if value > 0:
            hi = min(hi, x)
        else:
            lo = max(lo, x)
        new = x - value / slope if slope > 0 else math.nan
        if not (math.isfinite(new) and lo < new < hi):
            if math.isfinite(hi):
                new = 0.5 * (lo + hi)
            else:
                new = x + max(1.0, abs(x)) if not new <= lo else 0.5 * (lo + x)
        if abs(new - x) <= 4e-16 * max(abs(x), abs(new), 1e-300):
            return new
        x = new
    return x


# ----------------------------------------------------------------------------- callbacks


def _callback_classes():
    """pyoomph callback classes reading the live tables of a :class:`CavityGas` (built on first
    use, so that the table logic needs no pyoomph)."""
    global _CALLBACKS
    if _CALLBACKS is not None:
        return _CALLBACKS
    from pyoomph.expressions.cb import CustomMathExpression

    class Zero(CustomMathExpression):
        def get_id_name(self):
            return "CavityGasZero"

        def eval(self, arg):
            return 0.0

        def derivative(self, index):
            return Zero()

    class Slope(CustomMathExpression):
        """``d/dz`` of a table at ``(r, z)``."""

        def __init__(self, gas, key):
            super().__init__()
            self.gas, self.key = gas, key

        def get_id_name(self):
            return f"CavityGasSlope_{self.key}"

        def eval(self, arg):
            return self.gas.table_slope(self.key, float(arg[0]), float(arg[1]))

        def derivative(self, index):
            return Zero()  # second derivatives (Hessians) are not needed

    class Table(CustomMathExpression):
        """A table at ``(r, z)``; zero above the mouth, away from the cavity, or switched off."""

        def __init__(self, gas, key):
            super().__init__()
            self.gas, self.key = gas, key

        def get_id_name(self):
            return f"CavityGas_{self.key}"

        def eval(self, arg):
            return self.gas.table_value(self.key, float(arg[0]), float(arg[1]))

        def derivative(self, index):
            return Slope(self.gas, self.key) if index == 1 else Zero()

    _CALLBACKS = (Table, Slope, Zero)
    return _CALLBACKS


# ----------------------------------------------------------------------------- the gas


class CavityGas:
    """Lagged tables of the gas flux and pressure in the cavity, and their traction on the liquid
    (module docstring).

    ``law``: ``bernoulli1d`` or ``nozzle``, the pressure law of the tables. ``applied``: whether
    the pressure acts on the liquid; otherwise the tables still provide the diagnostics (the
    passive gas records the ``bernoulli1d`` law). ``on`` turns the traction off after the cut."""

    def __init__(self, *, density_ratio: float, sound_speed: float, mouth_z: float = 0.0,
                 unsteady: bool = True, applied: bool = False, law: str = "bernoulli1d",
                 gamma: float = 1.4):
        if law not in GAS_LAWS:
            raise ValueError(f"law must be one of {GAS_LAWS}")
        if law == "nozzle" and not density_ratio > 0:
            # the cavity's pressure and the shock are those of a gas with an ambient pressure
            raise ValueError("the nozzle law needs a positive density ratio")
        self.density_ratio = float(density_ratio)
        self.sound_speed = float(sound_speed)
        self.mouth_z = float(mouth_z)
        self.unsteady = bool(unsteady)
        self.applied = bool(applied)
        self.law = law
        self.gamma = float(gamma)
        self.on = self.applied
        self.valid = False  # whether the current tables describe a cavity
        self.reason = "no table yet"  # why they do not
        self.starts = 0  # tables started without a previous one (d_t Q = 0)
        self._z: list[float] = []
        self._tab: dict[str, list[float]] = {}
        self._prev: tuple[float, np.ndarray, np.ndarray] | None = None  # (t, z, Q)
        self._dqdt: np.ndarray | None = None  # d_t Q on the nodes of _prev
        # the lumped cavity of the nozzle law at the last table: time, log and value of the density
        # over rho_a, compression flux and its rate, volume, throat area and whether the throat
        # is choked
        self._cav: dict | None = None
        self.diagnostics: dict = {}  # arrays of the last nozzle table (Mach number, speed, ...)
        # sections of the last table whose mass flux exceeded the sonic flux of their stagnation
        # state
        self.clamped = 0
        self._callbacks: list = []

    @classmethod
    def from_physics(cls, phys) -> "CavityGas":
        return cls(density_ratio=phys.gas_density_ratio, sound_speed=phys.gas_sound_speed,
                   mouth_z=phys.gas_mouth_z, unsteady=phys.gas_unsteady,
                   applied=phys.gas_applied,
                   law="nozzle" if phys.gas_model == "nozzle" else "bernoulli1d",
                   gamma=getattr(phys, "gas_gamma", 1.4))

    @property
    def ambient_pressure(self) -> float:
        """``p_a = rho_a c0^2/gamma`` in units of ``rho V0^2``."""
        return self.density_ratio * self.sound_speed**2 / self.gamma

    @property
    def ambient_enthalpy(self) -> float:
        """``h_a = c0^2/(gamma - 1)`` in units of ``V0^2``."""
        return self.sound_speed**2 / (self.gamma - 1)

    # ------------------------------------------------------------------ tables

    def update(self, chain: Chain, t: float, V: float, r_n: float = math.nan,
               z_n: float = math.nan, ur_n: float = math.nan) -> dict:
        """Rebuild the tables from the pre-pinch chain (disk edge first) at time ``t``, the disk
        moving down at ``V``; returns the diagnostics (:data:`GAS_COLUMNS` except the observables)
        and ``started`` (no previous table: ``d_t Q = 0``). A later time takes ``d_t Q`` as the
        backward difference from the last table and advances the cavity, the same time (a
        rebuild) keeps both, and an earlier time starts again."""
        nan = math.nan
        out = {"Q_neck": nan, "u_gas": nan, "mach_neck": nan, "z_stag": nan,
               "p_gas_neck": nan, "p_gas_disk": nan, "p_cav": nan, "rho_cav": nan,
               "mdot_neck": nan, "gas_choked": 0.0, "z_shock": nan,
               "acoustic_ratio": self.acoustic_ratio(r_n, z_n, ur_n), "V_cav": nan,
               "Q_cav": nan, "started": False}
        flux = cavity_flux(chain, V, self.mouth_z)
        if flux is None or self.mouth_z - flux.z[0] < GAS_MIN_DEPTH:
            # no slender cavity yet: no gas pressure and no table
            self.valid, self.reason = True, ""
            self._clear()
            return out
        reason = None
        if not flux.mouth_found:
            reason = "the free surface does not reach the mouth"
        elif not flux.single_valued:
            reason = "the cavity wall is not single-valued in z"
        elif flux.outer_below_mouth:
            reason = "free surface below the mouth outside the cavity"
        if reason is not None:
            self.valid, self.reason = False, reason
            self._clear()
            return out
        z, Q = flux.z, flux.Q
        prev = self._prev
        if prev is None or t < prev[0]:
            dqdt = np.zeros_like(z)
            self.starts += 1
            self._cav = None
            out["started"] = True
        elif t > prev[0]:
            dqdt = (Q - np.interp(z, prev[1], prev[2])) / (t - prev[0])
        else:
            dqdt = (np.interp(z, prev[1], self._dqdt) if self._dqdt is not None
                    else np.zeros_like(z))
        self._prev, self._dqdt = (float(t), z.copy(), Q.copy()), dqdt
        self._z = z.tolist()
        self.valid, self.reason = True, ""
        out.update(gas_neck_diagnostics(flux, r_n, z_n, self.sound_speed))
        if self.law == "nozzle":
            self._nozzle_tables(flux, t, dqdt, out, z_n)
        else:
            inertia = self._inertia(flux.r, z, Q, dqdt)
            k_m = self.mouth_constant(flux.r, Q)
            self._tab = {"P0": (inertia + k_m).tolist(), "Q": Q.tolist(), "r": flux.r.tolist()}
        if math.isfinite(r_n) and math.isfinite(z_n):
            out["p_gas_neck"] = self.pressure(r_n, z_n)
        out["p_gas_disk"] = self.pressure(float(flux.r[0]), float(z[0]))
        return out

    @property
    def choked(self) -> bool:
        """Whether the throat of the nozzle law is choked at the last table (stored in states)."""
        return bool(self._cav is not None and self._cav["choked"])

    def acoustic_ratio(self, r_n: float, z_n: float, ur_n: float) -> float:
        """The time sound takes from the neck to the mouth over the closing time ``r_n/|u_r|``
        of the neck (NaN without a closing neck)."""
        if not (math.isfinite(r_n) and math.isfinite(z_n) and math.isfinite(ur_n)) or ur_n >= 0:
            return math.nan
        return (self.mouth_z - z_n) / self.sound_speed * abs(ur_n) / r_n

    def _inertia(self, r, z, Q, dqdt) -> np.ndarray:
        """``I(z) = int_z^{z_m} d_t u dz'`` on the table nodes by the midpoint rule on each
        segment, ``int d_t Q/A dz + int Q dQ/A^2`` (no division by the segment height); zero
        without the unsteady term."""
        if not self.unsteady:
            return np.zeros_like(z)
        rm = 0.5 * (r[1:] + r[:-1])
        am = math.pi * rm**2
        seg = (0.5 * (dqdt[1:] + dqdt[:-1]) * np.diff(z) / am
               + 0.5 * (Q[1:] + Q[:-1]) * np.diff(Q) / am**2)
        return np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])

    @staticmethod
    def mouth_constant(r, Q) -> float:
        """``K_m``: ``u_m^2/2`` while the gas leaves the cavity (atmospheric static pressure at the
        mouth), zero while it enters (atmospheric stagnation pressure)."""
        u_m = Q[-1] / (math.pi * r[-1] ** 2)
        return 0.5 * u_m**2 if Q[-1] >= 0 else 0.0

    # ------------------------------------------------------------------ nozzle

    @staticmethod
    def _mouth_k(Q_m: float, A_m: float, D: float) -> tuple[float, float]:
        """``K_m`` for the gas volume flux ``Q_m - D`` at the mouth (:meth:`mouth_constant`) and
        its derivative with respect to ``D``."""
        q = Q_m - D
        if q >= 0:
            return 0.5 * (q / A_m) ** 2, -q / A_m**2
        return 0.0, 0.0

    def _column(self, r, z, Q, dqdt, share) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``I_kin(z)``, ``L(z) = int g/A dz'`` and ``C(z) = int g d_zQ/A^2 dz'`` from ``z`` to the
        mouth on the table nodes (midpoint rule on each segment), ``g`` the share ``share`` of the
        compression flux; all zero without the unsteady term."""
        if not self.unsteady:
            zero = np.zeros_like(z)
            return zero, zero, zero
        am = math.pi * (0.5 * (r[1:] + r[:-1])) ** 2
        gm = 0.5 * (share[1:] + share[:-1])

        def from_top(seg):
            return np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])

        return (self._inertia(r, z, Q, dqdt), from_top(gm * np.diff(z) / am),
                from_top(gm * np.diff(Q) / am**2))

    def _stagnation(self, h_rel):
        """``log(h_0/h_a)`` (never below ``log 0.1``), the stagnation density over ``rho_a`` and
        the stagnation speed of sound for the stagnation enthalpy ``h_a + h_rel``."""
        lx = np.log1p(np.maximum(np.asarray(h_rel, dtype=float) / self.ambient_enthalpy, -0.9))
        return lx, np.exp(lx / (self.gamma - 1)), self.sound_speed * np.exp(0.5 * lx)

    def _unchoked_step(self, cav: dict, dt: float, geo: dict) -> tuple[float, float]:
        """``(x, D)`` of the unchoked cavity at the end of a step ``dt`` from ``cav``: the backward
        Euler step of ``V_b d_t x = D`` and ``L_0 d_t D = K_m(D) + I_kin(z_0) - C_0 D - (h_b -
        h_a)``, ``x = ln(rho_b/rho_a)`` and ``h_b - h_a = h_a expm1((gamma - 1) x)``, solved for
        ``y = h_b - h_a``."""
        g1, h_a = self.gamma - 1, self.ambient_enthalpy
        a = geo["V"] / dt
        x_old, D_old = cav["x"], cav["D"]
        I0, L0, C0 = geo["I0"], geo["L0"], geo["C0"]

        def residual(y):
            x = math.log1p(y / h_a) / g1
            D = a * (x - x_old)
            km, dkm = self._mouth_k(geo["Qm"], geo["Am"], D)
            value = y - km - I0 + L0 * (D - D_old) / dt + C0 * D
            slope = 1.0 + (L0 / dt + C0 - dkm) * a / (g1 * (h_a + y))
            return value, slope

        y = _increasing_root(residual, h_a * math.expm1(g1 * x_old), lower=-0.9 * h_a)
        x = math.log1p(y / h_a) / g1
        return x, a * (x - x_old)

    def _choked_step(self, cav: dict, dt: float, geo: dict) -> tuple[float, float]:
        """``(x, D)`` of the choked cavity at the end of a step ``dt`` from ``cav``: the backward
        Euler step of ``V_b d_t x = Q_t - mdot*/rho_b`` with ``mdot*/rho_b = F(1) c_b A_t`` and
        ``c_b = c0 exp((gamma - 1) x/2)``."""
        half = 0.5 * (self.gamma - 1)
        k = choked_flux_function(self.gamma) * self.sound_speed * geo["At"]
        b = dt / geo["V"]
        x_old, Q_t = cav["x"], geo["Qt"]

        def residual(x):
            e = math.exp(half * x)
            return x - x_old - b * (Q_t - k * e), 1.0 + b * k * half * e

        x = _increasing_root(residual, x_old, lower=-700.0)
        return x, Q_t - k * math.exp(half * x)

    def _shock_ratio(self, x: float, mdot_m: float, A_m: float) -> float:
        """``p_02/p_b``: the stagnation pressure behind a normal shock above a choked throat, over
        that of the cavity ``x = ln(rho_b/rho_a)``, for which the subsonic flow of the mass flux
        ``mdot_m`` (over ``rho_a``) leaves the mouth (area ``A_m``) at the atmospheric pressure;
        at least 1 when no shock can recover it."""
        g = self.gamma
        rho_b = math.exp(x)
        c_b = self.sound_speed * math.exp(0.5 * (g - 1) * x)
        inv_pb = math.exp(-g * x)  # p_a/p_b
        ratio = inv_pb
        for _ in range(60):
            phi = abs(mdot_m) / (A_m * rho_b * ratio * c_b)
            new = inv_pb / float(static_pressure_ratio(mach_from_flux(phi, g), g))
            done = abs(new - ratio) <= 1e-14 * ratio
            ratio = new
            if done:
                break
        return ratio

    def _advance_cavity(self, t: float, geo: dict) -> dict:
        """The cavity at ``t`` from the cavity of the last table (module docstring, the nozzle law):
        ``geo`` holds the volume ``V`` below the throat, the throat area ``At`` and kinematic flux
        ``Qt``, the flux ``Qm`` and area ``Am`` at the mouth, and the column integrals at the disk
        edge (``I0``, ``L0``, ``C0``) and at the throat (``It``, ``Lt``, ``Ct``)."""
        g1, h_a = self.gamma - 1, self.ambient_enthalpy
        cav = self._cav
        base = {"t": float(t), "V": float(geo["V"]), "At": float(geo["At"])}
        if cav is None or t < cav["t"]:
            # a first table: the quasi-steady state of the rigid column, without compression
            km, _ = self._mouth_k(geo["Qm"], geo["Am"], 0.0)
            x = math.log1p(max(km + geo["I0"], -0.9 * h_a) / h_a) / g1
            return {**base, "x": x, "rho": math.exp(x), "D": 0.0, "Ddot": 0.0, "choked": False}
        if t == cav["t"]:  # a rebuild: the cavity and the regime are kept
            return {**base, **{k: cav[k] for k in ("x", "rho", "D", "Ddot", "choked")}}
        dt = t - cav["t"]
        x, D = self._unchoked_step(cav, dt, geo)
        # the throat flux of the unchoked step against the choked flux of its stagnation state
        ddot = (D - cav["D"]) / dt
        km, _ = self._mouth_k(geo["Qm"], geo["Am"], D)
        _, rho0_t, c0_t = self._stagnation(km + geo["It"] - ddot * geo["Lt"] - D * geo["Ct"])
        q_t = geo["Qt"] - D
        choked = False
        if q_t > 0 and math.exp(x) * q_t >= choked_flux_function(self.gamma) * float(
                rho0_t * c0_t) * geo["At"]:
            xc, Dc = self._choked_step(cav, dt, geo)
            mstar = math.exp(xc) * (geo["Qt"] - Dc)
            # sonic only if a shock can recover the atmospheric pressure at the mouth
            if self._shock_ratio(xc, mstar + geo["Qm"] - geo["Qt"], geo["Am"]) < 1:
                x, D, choked = xc, Dc, True
        return {**base, "x": x, "rho": math.exp(x), "D": D, "Ddot": (D - cav["D"]) / dt,
                "choked": choked}

    def _nozzle_tables(self, flux: CavityFlux, t: float, dqdt: np.ndarray, out: dict,
                       z_n: float) -> None:
        """Tables ``P``, ``K`` (``dP/dr``) and ``r`` of the nozzle law at time ``t``."""
        g, c0 = self.gamma, self.sound_speed
        p_a = self.ambient_pressure
        fmax = choked_flux_function(g)
        r, z, Q = flux.r, flux.z, flux.Q
        A = math.pi * r**2
        it = int(np.argmin(r))  # the throat
        vol = np.concatenate([[0.0], np.cumsum(0.5 * (A[1:] + A[:-1]) * np.diff(z))])
        A_t, Q_t = float(A[it]), float(Q[it])
        V_b = float(vol[it]) if vol[it] > 0 else A_t * 1e-12
        above = np.arange(len(z)) > it
        share = np.where(above, 1.0, vol / V_b)  # of the compression flux, at each section
        I_kin, L, C = self._column(r, z, Q, dqdt, share)
        geo = {"V": V_b, "At": A_t, "Qt": Q_t, "Qm": float(Q[-1]), "Am": float(A[-1]),
               "I0": float(I_kin[0]), "L0": float(L[0]), "C0": float(C[0]),
               "It": float(I_kin[it]), "Lt": float(L[it]), "Ct": float(C[it])}
        cav = self._advance_cavity(t, geo)
        self._cav = cav
        x, D, choked = cav["x"], cav["D"], cav["choked"]
        rho_b = math.exp(x)
        z_shock = math.nan
        if not choked:
            km, _ = self._mouth_k(geo["Qm"], geo["Am"], D)
            lx, rho0, c0s = self._stagnation(km + I_kin - cav["Ddot"] * L - D * C)
            lp0 = g / (g - 1) * lx  # log(p_0/p_a)
            mdot = np.where(above, rho_b * (Q_t - D) + (Q - Q_t), rho_b * (Q - D * share))
            phi = np.abs(mdot) / (A * rho0 * c0s)
            M = mach_from_flux(phi, g)
        else:
            c_b = c0 * math.exp(0.5 * (g - 1) * x)
            mstar = rho_b * (Q_t - D)  # = fmax rho_b c_b A_t
            mdot = np.where(above, mstar + (Q - Q_t), rho_b * (Q - D * share))
            mdot[it] = mstar
            rho0 = np.full_like(z, rho_b)
            c0s = np.full_like(z, c_b)
            lp0 = np.full_like(z, g * x)
            phi = np.abs(mdot) / (A * rho_b * c_b)  # at the cavity's stagnation state
            M = np.empty_like(z)
            M[:it] = mach_from_flux(phi[:it], g)
            M[it] = 1.0
            # the stagnation pressure behind the shock that recovers p_a at the mouth (over p_b);
            # without one (a rebuild keeps the regime) the flow above the throat is subsonic at
            # the cavity's stagnation state
            ratio = self._shock_ratio(x, float(mdot[-1]), float(A[-1]))
            shock = ratio < 1
            m_shock = shock_mach_from_total_pressure_ratio(ratio, g) if shock else 1.0
            down = np.arange(it + 1, len(z))
            js = it + 1  # the first node behind the shock
            if shock and len(down):
                m_sup = mach_from_flux(phi[down], g, supersonic=True)
                past = np.nonzero(m_sup >= m_shock)[0]
                js = int(down[past[0]]) if len(past) else len(z)
                M[it + 1:js] = m_sup[:js - it - 1]
                if js < len(z):
                    z_shock = float(z[js])
                    rho0[js:] = rho_b * ratio
                    lp0[js:] += math.log(ratio)
            if js < len(z):
                # from the shock (the throat, without one) to the mouth, at the stagnation
                # density there
                phi[js:] = np.abs(mdot[js:]) / (A[js:] * rho0[js:] * c_b)
                M[js:] = mach_from_flux(phi[js:], g)
        # the sections whose mass flux exceeds the sonic flux of their final stagnation state
        # (behind a shock, the lower one), which the inversion clips; a choked throat is sonic by
        # construction
        over = phi > fmax
        if choked:
            over[it] = False
        self.clamped = int(np.count_nonzero(over))
        # gauge pressure p_a (p/p_a - 1), with log(p/p_a) = log(p_0/p_a) + log(p/p_0)
        P = p_a * np.expm1(lp0 - g / (g - 1) * np.log1p(0.5 * (g - 1) * M * M))
        rho_s = rho0 * static_density_ratio(M, g)
        c_s = c0s / np.sqrt(1 + 0.5 * (g - 1) * M * M)
        u = np.sign(mdot) * M * c_s
        d = 1 - M * M
        d = np.where(np.abs(d) < SONIC_BAND, np.where(M <= 1, SONIC_BAND, -SONIC_BAND), d)
        K = 2 * self.density_ratio * rho_s * u * u / (r * d)
        self._tab = {"P": P.tolist(), "K": K.tolist(), "r": r.tolist(), "Q": Q.tolist()}
        self.diagnostics = {"M": M, "u": u, "mdot": mdot, "z": z, "throat": it, "Q": Q,
                            "share": share, "L": L, "C": C}
        out.update(p_cav=p_a * math.expm1(g * x), rho_cav=rho_b, mdot_neck=float(mdot[it]),
                   gas_choked=1.0 if choked else 0.0, z_shock=z_shock, V_cav=V_b, Q_cav=D)
        if math.isfinite(z_n) and z[0] <= z_n <= z[-1]:
            out["mach_neck"] = float(np.interp(z_n, z, M))
            out["u_gas"] = float(np.interp(z_n, z, u))
            mflux = CavityFlux(r=r, z=z, Q=mdot, single_valued=True, mouth_found=True,
                               outer_below_mouth=0)
            out["z_stag"] = stagnation_height(mflux, z_n)

    # ------------------------------------------------------------------ direct tables

    def set_tables(self, z, p0, q, r) -> None:
        """Set the ``bernoulli1d`` tables directly (verification problems without a cavity):
        heights ``z``, the tables ``P_0`` and ``Q`` and the wall radius ``r`` there."""
        self._set(z, {"P0": p0, "Q": q, "r": r})

    def set_nozzle_tables(self, z, p, k, r) -> None:
        """Set the ``nozzle`` tables directly: heights ``z``, the gauge pressure ``P``, its slope
        ``K = dP/dr`` and the wall radius ``r`` there."""
        self._set(z, {"P": p, "K": k, "r": r})

    def _set(self, z, tables: dict) -> None:
        z = [float(v) for v in z]
        if (len(z) < 2 or any(b <= a for a, b in zip(z, z[1:]))
                or any(len(v) != len(z) for v in tables.values())):
            raise ValueError("tables need at least two strictly increasing heights")
        self._z = z
        self._tab = {k: [float(x) for x in v] for k, v in tables.items()}
        self.valid, self.reason = True, ""

    def _clear(self) -> None:
        self._z, self._tab = [], {}

    def switch_off(self) -> None:
        """No gas pressure from now on (after the cut)."""
        self.on = False

    def _index(self, r: float, z: float) -> int | None:
        """Segment of the table holding ``z``; None for a point that is not on the cavity wall
        (:func:`~gravity_collapse.geometry.cavity_member`: below the disk edge, at or above the
        mouth, or farther from the axis than ``1 + CAVITY_MARGIN`` times the wall radius at its
        height)."""
        zs = self._z
        if not zs or z >= self.mouth_z or z < zs[0]:
            return None
        i = min(bisect.bisect_right(zs, z) - 1, len(zs) - 2)
        rw = self._tab["r"]
        wall = rw[i] + (z - zs[i]) / (zs[i + 1] - zs[i]) * (rw[i + 1] - rw[i])
        return i if r <= (1 + CAVITY_MARGIN) * wall else None

    def _interp(self, key: str, r: float, z: float) -> float:
        i = self._index(r, z)
        if i is None:
            return 0.0
        zs, vals = self._z, self._tab[key]
        w = (z - zs[i]) / (zs[i + 1] - zs[i])
        return vals[i] + w * (vals[i + 1] - vals[i])

    def table_value(self, key: str, r: float, z: float) -> float:
        """Table ``key`` at the point ``(r, z)`` of the free surface; zero when the traction is
        off, above the mouth or away from the cavity."""
        return self._interp(key, r, z) if self.on else 0.0

    def table_slope(self, key: str, r: float, z: float) -> float:
        """``d/dz`` of :meth:`table_value` (that of the linear interpolant; zero outside)."""
        if not self.on:
            return 0.0
        i = self._index(r, z)
        if i is None:
            return 0.0
        zs, vals = self._z, self._tab[key]
        return (vals[i + 1] - vals[i]) / (zs[i + 1] - zs[i])

    def pressure(self, r: float, z: float) -> float:
        """The gauge pressure of the law at ``(r, z)`` with the current tables, whether or not it is
        applied (a diagnostic in the passive model)."""
        if self._index(r, z) is None or not r > 0:
            return 0.0
        if self.law == "nozzle":
            return self._interp("P", r, z) + self._interp("K", r, z) * (r - self._interp("r", r, z))
        q = self._interp("Q", r, z)
        return self.density_ratio * (self._interp("P0", r, z) - q * q / (2 * math.pi**2 * r**4))

    # ------------------------------------------------------------------ pyoomph

    def traction(self):
        """The gauge pressure ``P_g`` as a pyoomph expression, for ``additional_normal_traction``
        of the free surface."""
        from pyoomph.expressions import var

        Table, _, _ = _callback_classes()
        x, y = var("coordinate_x"), var("coordinate_y")
        if self.law == "nozzle":
            p, k, rw = Table(self, "P"), Table(self, "K"), Table(self, "r")
            self._callbacks = [p, k, rw]  # kept alive with the problem
            return p(x, y) + k(x, y) * (x - rw(x, y))
        p0, q = Table(self, "P0"), Table(self, "Q")
        self._callbacks = [p0, q]
        return self.density_ratio * (p0(x, y) - q(x, y) ** 2 / (2 * math.pi**2 * x**4))

    # ------------------------------------------------------------------ states

    def state(self) -> dict:
        """What a restart needs to continue the finite difference in time and the cavity."""
        prev = self._prev
        return {"on": self.on, "starts": self.starts, "law": self.law,
                "prev": None if prev is None else {"t": prev[0], "z": prev[1].tolist(),
                                                   "Q": prev[2].tolist()},
                "dqdt": None if self._dqdt is None else self._dqdt.tolist(),
                "cavity": None if self._cav is None else dict(self._cav)}

    def load(self, data: dict) -> None:
        """Continue from :meth:`state`; the tables are rebuilt at the next :meth:`update`. Whether
        the traction acts is not taken from the state: it follows the model and the phase. A state
        of another law, or without a cavity, starts the cavity in the unchoked state."""
        self.starts = int(data.get("starts", 0))
        cav = data.get("cavity") if data.get("law", "bernoulli1d") == self.law else None
        if cav is not None:
            # a state without the compression flux (an earlier version) continues with none
            x = float(cav["x"]) if "x" in cav else math.log(float(cav["rho"]))
            cav = {"t": float(cav["t"]), "x": x, "rho": math.exp(x), "V": float(cav["V"]),
                   "At": float(cav["At"]), "D": float(cav.get("D", 0.0)),
                   "Ddot": float(cav.get("Ddot", 0.0)), "choked": bool(cav["choked"])}
        self._cav = cav
        prev = data.get("prev")
        if prev is None:
            self._prev, self._dqdt = None, None
            return
        self._prev = (float(prev["t"]), np.asarray(prev["z"], dtype=float),
                      np.asarray(prev["Q"], dtype=float))
        dqdt = data.get("dqdt")
        self._dqdt = None if dqdt is None else np.asarray(dqdt, dtype=float)
