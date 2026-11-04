"""pyoomph problem: a disk pulled down through a free surface at constant speed.

Incompressible Navier-Stokes equations in the laboratory frame, in inertial units
(:mod:`~gravity_collapse.parameters`): density 1, dynamic viscosity ``1/Re`` and gravity ``-1/Fr``
along ``z``. Coordinates are ``(r, z) = (x, y)`` with pyoomph's axisymmetric measure.

Boundary conditions:

* ``disk``: the nodes move with the disk, ``z = z_d(t)`` at fixed ``r``; the liquid has the disk's
  vertical velocity ``-V(t)``. With ``free-slip`` the radial velocity is free (no shear stress);
  with ``no-slip`` it vanishes.
* ``interface``: kinematic condition and the normal-stress balance with a passive gas at zero
  pressure and the surface-stress coefficient ``1/We`` (zero without surface tension). At the disk
  edge both node coordinates are prescribed, so the free surface is pinned to the edge and pyoomph
  pins the kinematic multiplier there. The edge node keeps the disk's velocity in both variants:
  the contact point belongs to the solid.
* ``axis``: axisymmetry; ``wall`` and ``bottom``: free slip, with the contact line sliding along the
  wall.

Mesh motion is hyperelastic smoothing; the mesh is rebuilt from the live free surface whenever
elements become too distorted, and whenever the driver changes the focus resolution or cuts the
neck.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pyoomph import Problem
from pyoomph.equations.ALE import HyperelasticSmoothedMesh
from pyoomph.equations.generic import (AxisymmetryBC, DirichletBC, InitialCondition,
                                       IntegralObservables, RemeshingOptions, RemeshWhen)
from pyoomph.equations.navier_stokes import (NavierStokesEquations, NavierStokesFreeSurface,
                                             NavierStokesFreeSurfaceBalancedEnd)
from pyoomph.expressions import dot, double_dot, exp, grad, transpose, var, vector
from pyoomph.meshes.zeta import (AssignZetaCoordinatesByArclength,
                                 AssignZetaCoordinatesByEulerianCoordinate)

from .geometry import Chain
from .mesh import DiskCavityMesh, MeshSettings
from .parameters import Physics


class DiskCavityProblem(Problem):
    def __init__(self, physics: Physics, *, mesh: MeshSettings, remesh: bool = True):
        super().__init__()
        self.phys = physics
        self.mesh_settings = mesh
        self.remesh = remesh
        self.remesh_count = 0
        self.mesh_template: DiskCavityMesh | None = None
        # Start each Newton solve from the linear extrapolation of the last two time levels:
        # a fast jet tip then moves with the guess instead of inverting its elements.
        self.extrapolate_guess = True
        self.accepted_steps = 0  # transient solves accepted by pyoomph, counted by the driver

    def define_problem(self):
        ph = self.phys
        self.set_coordinate_system("axisymmetric")
        self.mesh_template = DiskCavityMesh(ph.container_radius, ph.container_depth,
                                            ph.disk_height, self.mesh_settings)
        self.add_mesh(self.mesh_template)

        t = var("time")
        u = var("velocity")
        z = var("coordinate_y")
        tr = ph.disk_ramp_time
        z_disk = -(t - tr * (1 - exp(-t / tr)))
        v_disk = -(1 - exp(-t / tr))

        eqs = NavierStokesEquations(mass_density=1, dynamic_viscosity=ph.viscosity,
                                    gravity=vector(0, -ph.gravity))
        eqs += InitialCondition(pressure=-ph.gravity * z)  # hydrostatic, a Newton guess only
        eqs += HyperelasticSmoothedMesh()
        if self.remesh:
            # The driver decides every rebuild between converged steps (needs_remesh), so that the
            # step after a rebuild can be limited; pyoomph's own trigger stays inactive.
            eqs += RemeshWhen(RemeshingOptions(active=False))

        eqs += AxisymmetryBC() @ "axis"
        if ph.disk_slip == "no-slip":
            eqs += DirichletBC(velocity_x=0, velocity_y=v_disk, mesh_x=True, mesh_y=z_disk) @ "disk"
        else:
            eqs += DirichletBC(velocity_y=v_disk, mesh_x=True, mesh_y=z_disk) @ "disk"
            if ph.edge_velocity == "solid":
                eqs += DirichletBC(velocity_x=0) @ "interface/disk"  # the contact point moves with the disk
        eqs += DirichletBC(velocity_x=0, mesh_x=True) @ "wall"
        eqs += DirichletBC(velocity_y=0, mesh_y=True) @ "bottom"

        eqs += AssignZetaCoordinatesByEulerianCoordinate("y") @ "axis"
        eqs += AssignZetaCoordinatesByEulerianCoordinate("y") @ "wall"
        eqs += AssignZetaCoordinatesByEulerianCoordinate("x") @ "bottom"
        eqs += AssignZetaCoordinatesByEulerianCoordinate("x") @ "disk"
        eqs += AssignZetaCoordinatesByArclength(start_near_point=(0.0, -1000.0)) @ "interface"

        strain = (grad(u) + transpose(grad(u))) / 2
        eqs += IntegralObservables(volume=1, kinetic_energy=dot(u, u) / 2,
                                   momentum_z=var("velocity_y"),
                                   potential_energy=ph.gravity * z,
                                   dissipation=2 * ph.viscosity * double_dot(strain, strain))
        surf = NavierStokesFreeSurface(surface_tension=ph.surface_tension)
        surf += IntegralObservables(area=1)
        eqs += surf @ "interface"
        if ph.edge_velocity == "free":
            # liquid leaves the free-slip disk round its edge; no unbalanced surface-tension force
            # acts on the pinned contact point
            eqs += NavierStokesFreeSurfaceBalancedEnd() @ "interface/disk"
        self.add_equations(eqs @ "liquid")

    # ------------------------------------------------------------------ readback

    def time(self) -> float:
        return float(self.get_current_time(dimensional=False, as_float=True))

    def active_mesh_template(self) -> DiskCavityMesh:
        """The template the liquid mesh is remeshed from (a sibling after ``load_state``)."""
        sibling = getattr(self.get_mesh("liquid"), "_templatemesh", None)
        return sibling if isinstance(sibling, DiskCavityMesh) else self.mesh_template

    def observables(self) -> dict[str, float]:
        bulk = self.get_mesh("liquid")
        surf = self.get_mesh("liquid/interface")
        out = {name: float(bulk.evaluate_observable(name))
               for name in ("volume", "kinetic_energy", "momentum_z", "potential_energy",
                            "dissipation")}
        out["area"] = float(surf.evaluate_observable("area"))
        return out

    def chains(self) -> list[Chain]:
        """Free-surface chains: one (edge -> wall) before the cut; lower (edge -> downward tip)
        and upper (upward tip -> wall) after it."""
        cache = self.get_cached_mesh_data("liquid/interface", nondimensional=True,
                                          tesselate_tri=False)
        xy = cache.get_coordinates()
        segs, _ = cache.get_interface_line_segments()
        ur, uz = cache.get_data("velocity_x"), cache.get_data("velocity_y")
        z_d = self.phys.disk_height(self.time())
        out = []
        for seg in segs:
            seg = list(seg)
            r, z = xy[0, seg], xy[1, seg]
            out.append(Chain(r, z, ur[seg], uz[seg]))
        pinched = self.active_mesh_template().pinched
        if not pinched:
            if len(out) != 1:
                raise RuntimeError(f"free surface split into {len(out)} segments before the cut")
            c = out[0]
            if np.hypot(c.r[-1] - 1.0, c.z[-1] - z_d) < np.hypot(c.r[0] - 1.0, c.z[0] - z_d):
                c = c.reversed()
            return [c]
        if len(out) != 2:
            raise RuntimeError(f"expected two free-surface chains after the cut, got {len(out)}")
        d = [min(np.hypot(c.r[0] - 1.0, c.z[0] - z_d), np.hypot(c.r[-1] - 1.0, c.z[-1] - z_d))
             for c in out]
        lower, upper = (out[0], out[1]) if d[0] < d[1] else (out[1], out[0])
        if np.hypot(lower.r[-1] - 1.0, lower.z[-1] - z_d) < np.hypot(lower.r[0] - 1.0,
                                                                       lower.z[0] - z_d):
            lower = lower.reversed()
        if upper.r[0] > upper.r[-1]:
            upper = upper.reversed()
        return [lower, upper]

    def velocity_at(self, points) -> tuple[np.ndarray, np.ndarray, bool]:
        """``(u_r, u_z)`` at ``(r, z)`` points inside the liquid; the flag is False if any is not
        found."""
        bulk = self.get_mesh("liquid")
        idx = bulk.get_nodal_field_indices()
        cr, cz = 1 + idx["velocity_x"], 1 + idx["velocity_y"]
        rows = bulk.evaluate_at_points([[float(r), float(z)] for r, z in points], lagrangian=False)
        found = all(row[0] == 1.0 for row in rows)
        ur = np.array([row[cr] if row[0] == 1.0 else np.nan for row in rows], dtype=float)
        uz = np.array([row[cz] if row[0] == 1.0 else np.nan for row in rows], dtype=float)
        return ur, uz, found

    def needs_remesh(self, max_expansion: float = 1.75, min_expansion: float = 0.6,
                     min_quality_decrease: float = 0.2) -> str | None:
        """Why the liquid mesh should be rebuilt (pyoomph's RemeshWhen criteria), or None."""
        for e in self.get_mesh("liquid").elements():
            isize = e.get_initial_cartesian_nondim_size()
            if isize > 0:
                ratio = e.get_current_cartesian_nondim_size() / isize
                if ratio > max_expansion:
                    return f"element expanded by {ratio:.3f}"
                if ratio < min_expansion:
                    return f"element shrunk by {ratio:.3f}"
            iq = e.get_initial_quality_factor()
            if iq > 0 and e.get_quality_factor() / iq < min_quality_decrease:
                return "element quality decreased"
        return None

    def oomph_log_tail(self, size: int = 1 << 16) -> str:
        """The last ``size`` bytes of the problem's log file, or ``""`` without one."""
        from pyoomph import _pyoomph_core

        _pyoomph_core._write_to_log_file("")
        if self.logfile_name is None:
            return ""
        path = Path(self.get_output_directory(self.logfile_name))
        try:
            with path.open("rb") as fh:
                fh.seek(max(0, path.stat().st_size - size))
                return fh.read().decode(errors="replace")
        except OSError:
            return ""

    def actions_before_newton_solve(self):
        super().actions_before_newton_solve()
        if not self.extrapolate_guess:
            return
        tp = self.time_pt()
        dt0, dt1 = float(tp.dt(0)), float(tp.dt(1))
        if not (dt0 > 0 and dt1 > 0 and np.isfinite(dt0) and np.isfinite(dt1)):
            return
        h1 = np.asarray(self.get_history_dofs(1), dtype=float)
        h2 = np.asarray(self.get_history_dofs(2), dtype=float)
        if h1.shape != h2.shape or not h1.size:
            return
        guess = h1 + (dt0 / dt1) * (h1 - h2)
        if np.all(np.isfinite(guess)):
            self.set_current_dofs(guess.tolist())

    def actions_after_transient_solve(self):
        super().actions_after_transient_solve()
        self.accepted_steps += 1

    def actions_after_remeshing(self):
        super().actions_after_remeshing()
        self.remesh_count += 1
