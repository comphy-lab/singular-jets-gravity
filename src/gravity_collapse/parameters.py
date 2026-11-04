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
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DISK_SLIP = ("no-slip", "free-slip")
EDGE_VELOCITY = ("solid", "free")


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
                   edge_velocity=str(physics.get("edge_velocity", "solid")))

    @property
    def gravity(self) -> float:
        return 1.0 / self.froude

    @property
    def surface_tension(self) -> float:
        return 0.0 if self.weber is None else 1.0 / self.weber

    @property
    def viscosity(self) -> float:
        return 1.0 / self.reynolds

    def disk_height(self, t: float) -> float:
        tr = self.disk_ramp_time
        return -(t - tr * (1.0 - math.exp(-t / tr)))

    def disk_speed(self, t: float) -> float:
        return 1.0 - math.exp(-t / self.disk_ramp_time)
