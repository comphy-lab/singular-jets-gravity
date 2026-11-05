"""Physical parameters of the disk cavity in inertial units.

Lengths are scaled by the disk radius ``R0``, velocities by the disk speed ``V0``, times by
``R0/V0`` and pressures by ``rho V0^2``. These scales stay regular as surface tension tends to
zero. The dimensionless groups are

* ``Fr = V0^2/(g R0)``, the convention of Gekle et al. (2009); gravity is ``-1/Fr`` in ``z``;
* ``We = rho V0^2 R0/gamma``; the surface-stress coefficient is ``1/We``, or zero when
  ``We`` is ``None`` (no surface tension);
* ``Re = V0 R0/nu``; the dynamic viscosity is ``1/Re``.

The disk, of zero thickness, starts in the undisturbed free surface ``z = 0`` and moves down with
speed ``V(t) = 1 - exp(-t/t_r)``. Its height is ``z_d(t) = -(t - t_r (1 - exp(-t/t_r)))``. The
short ramp ``t_r`` replaces the impulsive start of the inviscid calculations by a smooth one; its
effect is a displacement deficit of ``t_r`` that is negligible once ``t >> t_r``.

Gas in the cavity (``gas_model``); every model acts only below the mouth height ``gas_mouth_z``
and only before the cut (:mod:`~gravity_collapse.gas`):

* ``passive`` (default): the gas is at zero (atmospheric) pressure everywhere. The gas flux, its
  speed and Mach number at the neck and the gauge pressure the ``bernoulli1d`` law would give are
  still recorded, as diagnostics of the liquid's kinematics.
* ``bernoulli1d``: incompressible, inviscid, quasi-one-dimensional gas, with the unsteady
  Bernoulli equation integrated from the mouth, where the static pressure is atmospheric while
  the gas leaves the cavity and the stagnation pressure is atmospheric while it enters.
  ``gas_sound_speed`` is used for the Mach number only, and the run stops once the gas at the
  neck reaches the Mach number ``gas_mach_limit``, beyond which an incompressible gas is no longer
  a model of air.
* ``nozzle``: the gas below the neck is a lumped adiabatic cavity, whose density follows the mass
  it exchanges through the neck; the cavity and the inertia of the gas column above it form a
  Helmholtz resonator, and the flow through the neck is a quasi-steady isentropic nozzle that
  chokes at sonic speed, with a normal shock and pressure recovery above it. The run stops once
  the time sound takes from the neck to the mouth reaches ``gas_quasisteady_limit`` times the
  closing time of the neck, beyond which a quasi-steady nozzle is no longer a model of the gas
  flow. The default, 1 (the two times equal), is a choice rather than a derived bound: results
  approaching it lie at the edge of the quasi-steady approximation. ``gas_density_ratio`` must be
  positive with this model.

``gas_density_ratio`` is ``rho_gas/rho`` of the ambient gas, ``gas_sound_speed`` its speed of
sound ``c0/V0`` (the default, 343, is that of air for ``V0 = 1 m/s``), ``gas_gamma`` its ratio of
specific heats, and ``gas_unsteady`` keeps the unsteady term of the gas momentum equation. The
ambient pressure follows as ``p_a = rho_gas c0^2/gamma``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DISK_SLIP = ("no-slip", "free-slip")
EDGE_VELOCITY = ("solid", "free")
GAS_MODELS = ("passive", "bernoulli1d", "nozzle")


@dataclass(frozen=True)
class Physics:
    froude: float
    weber: float | None
    reynolds: float
    disk_radius: float = 1.0
    disk_slip: str = "free-slip"
    disk_ramp_time: float = 0.01
    container_radius: float = 12.0
    container_depth: float = 20.0
    edge_velocity: str = "solid"
    gas_model: str = "passive"
    gas_density_ratio: float = 1.2e-3
    gas_sound_speed: float = 343.0
    gas_mach_limit: float = 0.3
    gas_unsteady: bool = True
    gas_mouth_z: float = 0.0
    gas_gamma: float = 1.4
    gas_quasisteady_limit: float = 1.0

    def __post_init__(self):
        if not (self.froude > 0 and math.isfinite(self.froude)):
            raise ValueError("froude must be positive")
        if self.weber is not None and not (self.weber > 0 and math.isfinite(self.weber)):
            raise ValueError("weber must be positive or None")
        if not (self.reynolds > 0 and math.isfinite(self.reynolds)):
            raise ValueError("reynolds must be positive")
        if self.disk_radius != 1.0:
            raise ValueError("lengths are scaled by the disk radius, which must be 1")
        if self.disk_slip not in DISK_SLIP:
            raise ValueError(f"disk_slip must be one of {DISK_SLIP}")
        if self.edge_velocity not in EDGE_VELOCITY:
            raise ValueError(f"edge_velocity must be one of {EDGE_VELOCITY}")
        if self.disk_slip == "no-slip" and self.edge_velocity != "solid":
            raise ValueError("a no-slip disk holds the edge at the disk velocity")
        if not self.disk_ramp_time > 0:
            raise ValueError("disk_ramp_time must be positive")
        if not self.container_radius > 2 * self.disk_radius:
            raise ValueError("container_radius must exceed twice the disk radius")
        if not self.container_depth > 2:
            raise ValueError("container_depth must exceed two disk radii")
        if self.gas_model not in GAS_MODELS:
            raise ValueError(f"gas_model must be one of {GAS_MODELS}")
        if not (math.isfinite(self.gas_density_ratio) and 0 <= self.gas_density_ratio < 1):
            raise ValueError("gas_density_ratio must lie in [0, 1)")
        if self.gas_model == "nozzle" and not self.gas_density_ratio > 0:
            raise ValueError("gas_density_ratio must be positive with the nozzle gas")
        if not (self.gas_sound_speed > 0 and math.isfinite(self.gas_sound_speed)):
            raise ValueError("gas_sound_speed must be positive")
        if not 0 < self.gas_mach_limit <= 1:
            raise ValueError("gas_mach_limit must lie in (0, 1]")
        if not isinstance(self.gas_unsteady, bool):
            raise ValueError("gas_unsteady must be true or false")
        if not math.isfinite(self.gas_mouth_z):
            raise ValueError("gas_mouth_z must be finite")
        if not (math.isfinite(self.gas_gamma) and 1 < self.gas_gamma <= 3):
            raise ValueError("gas_gamma must lie in (1, 3]")
        if not (self.gas_quasisteady_limit > 0 and math.isfinite(self.gas_quasisteady_limit)):
            raise ValueError("gas_quasisteady_limit must be positive")

    @classmethod
    def from_case(cls, physics: dict) -> "Physics":
        return cls(froude=float(physics["froude"]),
                   weber=None if physics.get("weber") is None else float(physics["weber"]),
                   reynolds=float(physics["reynolds"]),
                   disk_radius=float(physics.get("disk_radius", 1.0)),
                   disk_slip=str(physics.get("disk_slip", "free-slip")),
                   disk_ramp_time=float(physics.get("disk_ramp_time", 0.01)),
                   container_radius=float(physics.get("container_radius", 12.0)),
                   container_depth=float(physics.get("container_depth", 20.0)),
                   edge_velocity=str(physics.get("edge_velocity", "solid")),
                   gas_model=str(physics.get("gas_model", "passive")),
                   gas_density_ratio=float(physics.get("gas_density_ratio", 1.2e-3)),
                   gas_sound_speed=float(physics.get("gas_sound_speed", 343.0)),
                   gas_mach_limit=float(physics.get("gas_mach_limit", 0.3)),
                   gas_unsteady=physics.get("gas_unsteady", True),
                   gas_mouth_z=float(physics.get("gas_mouth_z", 0.0)),
                   gas_gamma=float(physics.get("gas_gamma", 1.4)),
                   gas_quasisteady_limit=float(physics.get("gas_quasisteady_limit", 1.0)))

    @property
    def gravity(self) -> float:
        return 1.0 / self.froude

    @property
    def surface_tension(self) -> float:
        return 0.0 if self.weber is None else 1.0 / self.weber

    @property
    def gas_applied(self) -> bool:
        """Whether the gas pressure acts on the liquid (``bernoulli1d`` or ``nozzle``)."""
        return self.gas_model in ("bernoulli1d", "nozzle")

    @property
    def gas_pressure(self) -> float:
        """The ambient gas pressure ``p_a = rho_gas c0^2/gamma`` in units of ``rho V0^2``."""
        return self.gas_density_ratio * self.gas_sound_speed**2 / self.gas_gamma

    @property
    def viscosity(self) -> float:
        return 1.0 / self.reynolds

    def disk_height(self, t: float) -> float:
        tr = self.disk_ramp_time
        return -(t - tr * (1.0 - math.exp(-t / tr)))

    def disk_speed(self, t: float) -> float:
        return 1.0 - math.exp(-t / self.disk_ramp_time)
