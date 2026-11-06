"""pyoomph problem: a disk pulled down through a free surface at constant speed.

Incompressible Navier-Stokes equations in the laboratory frame, in inertial units
(:mod:`~gravity_collapse.parameters`): density 1, dynamic viscosity ``1/Re`` and gravity ``-1/Fr``
along ``z``. Coordinates are ``(r, z) = (x, y)`` with pyoomph's axisymmetric measure.

Boundary conditions:

* ``disk``: the nodes move with the disk, ``z = z_d(t)`` at fixed ``r``; the liquid has the disk's
  vertical velocity ``-V(t)``. With ``free-slip`` the radial velocity is free (no shear stress);
  with ``no-slip`` it vanishes. The power of the disk on the liquid, the traction of the liquid's
  stress on the disk face times the liquid velocity there, is the observable ``disk_power``.
* ``interface``: kinematic condition and the normal-stress balance with the gas pressure and the
  surface-stress coefficient ``1/We`` (zero without surface tension). The gas is passive, at zero
  pressure, or, with ``gas_model`` ``bernoulli1d`` or ``nozzle``, pushes on the cavity wall below
  the mouth with the gauge pressure of :mod:`~gravity_collapse.gas`, whose power and axial force on
  the liquid are the interface observables ``gas_power`` and ``gas_force_z``. At the disk
  edge both node coordinates are prescribed, so the free surface is pinned to the edge and pyoomph
  pins the kinematic multiplier there. The edge node keeps the disk's velocity in both variants:
  the contact point belongs to the solid. Where the free surface meets the axis (the jet tips
  after the cut) it meets it at right angles (:class:`FreeSurfaceMeetsAxis`).
* ``axis``: axisymmetry; ``wall`` and ``bottom``: free slip, with the contact line sliding along the
  wall.

Mesh motion is hyperelastic smoothing; the mesh is rebuilt from the live free surface whenever
elements become too distorted, and whenever the driver changes the focus resolution or cuts the
neck.

Time: the disk motion and every reading of :meth:`DiskCavityProblem.time` use the absolute time
``t = T + t_int``, where ``t_int`` is pyoomph's time and ``T`` the global parameter
``_time_offset`` (:mod:`~gravity_collapse.timebase`; pyoomph leaves parameters whose names start
with an underscore out of its per-step log). :meth:`DiskCavityProblem.rebase_time` moves ``T`` so
that ``t_int`` restarts near zero, which keeps the lengths of very small steps resolved far from
``t = 0``; node coordinates are absolute and keep the resolution of the doubles at their position.
pyoomph stores ``T`` in its state files with the other global parameters. A state written before the
offset existed is loaded with ``T = 0``, and one that stored it under its earlier name
``time_offset`` is loaded through that name.

Newton tolerance: with ``residual_floor`` set, every Newton solve, including each retry with a
halved step inside pyoomph's adaptive step, accepts a residual below
``max(residual_tolerance, residual_floor / min(dt0, dt1))``, from the two step sizes of the solve's
own BDF stencil. The residual of a converged step can be limited by round-off in the time
derivatives of absolute coordinates and values, a floor that grows as the inverse of the smallest
step in the stencil, so a tolerance fixed from the full step cannot be met by a sufficiently halved
one.

Rollback: :meth:`DiskCavityProblem.take_snapshot` records everything a step changes, and
:meth:`DiskCavityProblem.restore_snapshot` puts it back exactly, on the same mesh: the nodal data of
the liquid mesh (positions and values at every stored level, Lagrangian coordinates), the elemental
data of the liquid mesh and its interface meshes, pyoomph's time, step sizes and count of unsteady
steps, the offset ``T`` and the first-step flags of pyoomph's run loop. The interface meshes share
the bulk nodes and hold no data of their own beyond their elemental data; boundary charts are
recomputed from positions at every rebuild.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyoomph import Problem
from pyoomph.equations.ALE import HyperelasticSmoothedMesh
from pyoomph.equations.generic import (AxisymmetryBC, DirichletBC, InitialCondition,
                                       IntegralObservables, RemeshingOptions, RemeshWhen)
from pyoomph.equations.navier_stokes import (NavierStokesEquations, NavierStokesFreeSurface,
                                             NavierStokesFreeSurfaceBalancedEnd)
from pyoomph.expressions import (dot, double_dot, exp, grad, testfunction, transpose, var,
                                 var_and_test, vector, weak)
from pyoomph.expressions.coordsys import CartesianCoordinateSystem
from pyoomph.generic.codegen import InterfaceEquations
from pyoomph.meshes.zeta import AssignZetaCoordinatesByEulerianCoordinate

from .chart import ProjectedArclengthChart
from .gas import CavityGas
from .geometry import Chain, axis_taper
from .mesh import DiskCavityMesh, MeshSettings
from .meshguard import (NodalState, boundary_mask, element_nodes, folded_elements,
                        min_jacobian_ratio, sliver_area, straightening_shifts)
from .parameters import Physics
from .timebase import rebased

TIME_OFFSET = "_time_offset"  # name of the global parameter holding T
# the name an earlier development version stored T under; states holding it are loaded through it
TIME_OFFSET_ALIAS = "time_offset"


def state_stores_parameter(path, name: str) -> bool:
    """Whether the pyoomph state file ``path`` stores the global parameter ``name``.

    pyoomph writes each global parameter by name, as a little-endian 64-bit length followed by the
    ASCII name, in a section whose entry count must match the problem's; this looks for that
    record."""
    key = struct.pack("<q", len(name)) + name.encode("ascii")
    tail = b""
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 22):
            if key in tail + chunk:
                return True
            tail = chunk[-(len(key) - 1):]
    return False


class FreeSurfaceMeetsAxis(InterfaceEquations):
    """The symmetry condition where a free surface meets the axis: its tangent there is radial.

    Applied to the end points of the free surface on the axis (``interface/axis``). The kinematic
    condition of :class:`~pyoomph.equations.navier_stokes.NavierStokesFreeSurface` tests the normal
    velocity mismatch at each surface node with that node's shape function times ``r``. At the node
    on the axis this weight vanishes with ``r`` and, along a straight quadratic edge, integrates to
    zero over the first element, so the node's own equation hardly ties it to the flow; and no
    equation makes the surface meet the axis at right angles. The node is then free to lead or lag
    its neighbours by a fraction of an element, a one-element cone or pit at the tip that the flow
    of the tip can amplify. Here the kinematic multiplier of that node enforces instead that the
    outward tangent ``N`` of the surface at the axis has no axial component, ``N_z = 0``, tested
    without the ``r`` weight, and its reaction acts on the node's axial position. The node's
    r-weighted kinematic term stays in that equation, so the tangent is radial up to that term:
    the square of the length of the first element times the normal velocity mismatch over it. The
    other surface nodes keep their kinematic condition, and the node on the axis follows the
    quadratic surface through its two neighbours with zero slope.

    The condition adds no unknowns: it uses the multiplier field of the free surface and the mesh
    position. Before the cut the free surface does not reach the axis and the condition is not
    assembled anywhere."""

    required_parent_type = NavierStokesFreeSurface

    def define_residuals(self):
        surface = self.get_parent_equations(NavierStokesFreeSurface)
        name = surface.kinbc_name if isinstance(surface, NavierStokesFreeSurface) else "_kin_bc"
        lam, lam_test = var_and_test(name)
        cartesian = CartesianCoordinateSystem()  # a point on the axis: no 2 pi r weight
        tangent = var("normal")  # on an end point of the surface: its outward tangent
        self.add_residual(weak(tangent[1], lam_test, coordsys=cartesian))
        self.add_residual(weak(lam, testfunction("mesh")[1], coordsys=cartesian))


@dataclass(frozen=True)
class SolverSnapshot:
    """Everything a step changes, as :meth:`DiskCavityProblem.take_snapshot` found it."""

    remesh_count: int
    nodal: tuple[np.ndarray, np.ndarray]  # liquid mesh: (data, block lengths) in node order
    elemental: dict  # mesh name -> (data, block lengths) in element order
    time: float
    dts: tuple[float, ...]
    steps_done: int
    time_offset: float
    flags: dict  # pyoomph's run-loop flags and the Newton tolerance in force


class DiskCavityProblem(Problem):
    def __init__(self, physics: Physics, *, mesh: MeshSettings, remesh: bool = True):
        super().__init__()
        self.phys = physics
        self.mesh_settings = mesh
        # the gas in the cavity: its tables are updated by the driver; its pressure acts on the
        # liquid only with gas_model "bernoulli1d" or "nozzle"
        self.gas = CavityGas.from_physics(physics)
        self.remesh = remesh
        self.remesh_count = 0
        self.mesh_template: DiskCavityMesh | None = None
        # Start each Newton solve from the linear extrapolation of the last two time levels:
        # a fast jet tip then moves with the guess instead of inverting its elements.
        self.extrapolate_guess = True
        # The guess must leave every element a valid map at its Gauss points: otherwise the
        # extrapolation ratio is halved (at most ``guess_halvings`` times, then the last converged
        # configuration is used).
        self.guard_guess = True
        self.guess_min_jacobian = 0.05
        self.guess_halvings = 4
        self.guess_dampings = 0  # Newton solves whose extrapolated guess had to be damped
        self.last_guess_ratio = float("nan")
        self.accepted_steps = 0  # transient solves accepted by pyoomph, counted by the driver
        self.last_repair: dict | None = None  # the repair of the last rebuilt mesh, if any
        self._rebuilding = False  # inside force_remesh (not a state load, which also remeshes)
        self.repaired_elements = 0  # folded elements repaired after rebuilds, cumulative
        # The size of the last Newton update of each solve: the largest nodal displacement over the
        # local element size, and the largest velocity change over the local speed (floored at
        # 1e-3 of the largest speed). A residual tolerance alone says little on elements whose
        # area is 1e-10 of the domain's.
        # With ``certified_tolerance`` set (the driver sets it before each step) a solve is accepted
        # only once both measures of its last update are below ``newton_certificate_dx`` and
        # ``newton_certificate_du`` and the residual is below ``certified_tolerance``: otherwise
        # Newton iterates again. Newton converges quadratically here (a second update is a few
        # tenths of the square of the first), so a last update of 1e-2 leaves an error of order
        # 1e-4 of the element size and of the local speed.
        self.newton_certificate = True
        self.newton_certificate_dx: float | None = 1e-2
        self.newton_certificate_du: float | None = 1e-2
        self.certified_tolerance: float | None = None
        self.last_newton_update = (float("nan"), float("nan"))
        self.last_newton_iterations = 0
        self._newton_before: tuple | None = None
        # A Newton update that turns an element inside out (the hyperelastic mesh law is then
        # undefined) is halved, at most ``newton_backtracks`` times, before the residual is taken.
        self.newton_backtracking = True
        self.newton_backtracks = 6
        self.backtracked_updates = 0  # cumulative
        self._dofs_before: np.ndarray | None = None
        self._tri_cache: tuple | None = None
        self.interface_chart: ProjectedArclengthChart | None = None
        self._time_offset = None  # the global parameter T, defined with the equations
        self._legacy_state = False  # loading a state written without T
        self._state_alias: str | None = None  # loading a state that stored T under this name
        # The Newton tolerance of each solve follows the steps of its own BDF stencil when
        # residual_floor is set (the driver sets both before each step); see the module docstring.
        self.residual_tolerance = 1e-8
        self.residual_floor: float | None = None
        self.last_solve_tolerance = float("nan")
        # the step of every transient solve accepted by pyoomph, in order (the driver reads the
        # sub-steps of a step from it and may clear it)
        self.accepted_dts: list[float] = []
        from .linsolve import guarded_pardiso
        solver = guarded_pardiso(self)
        if solver is not None:  # without MKL, pyoomph's default solver is kept
            self.set_linear_solver(solver)

    def define_problem(self):
        ph = self.phys
        self.set_coordinate_system("axisymmetric")
        self.mesh_template = DiskCavityMesh(ph.container_radius, ph.container_depth,
                                            ph.disk_height, self.mesh_settings)
        self.add_mesh(self.mesh_template)

        # absolute time: pyoomph's time plus the offset T (see rebase_time)
        self._time_offset = self.define_global_parameter(**{TIME_OFFSET: 0.0})
        t = var("time") + self._time_offset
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
        # absolute arclength from the disk edge; a rebuild charts the new nodes by projection onto
        # the old surface (chart.py)
        self.interface_chart = ProjectedArclengthChart(start_near_point=(0.0, -1000.0))
        eqs += self.interface_chart @ "interface"

        strain = (grad(u) + transpose(grad(u))) / 2
        eqs += IntegralObservables(volume=1, kinetic_energy=dot(u, u) / 2,
                                   momentum_z=var("velocity_y"),
                                   potential_energy=ph.gravity * z,
                                   dissipation=2 * ph.viscosity * double_dot(strain, strain))
        # the power of the disk on the liquid: the traction sigma . n of the liquid's stress on the
        # disk face (n out of the liquid; the bulk velocity gradient, not the surface gradient)
        ub = var("velocity", domain="..")
        strain_b = (grad(ub) + transpose(grad(ub))) / 2
        n_d = var("normal")
        traction_d = -var("pressure", domain="..") * n_d + 2 * ph.viscosity * dot(strain_b, n_d)
        eqs += IntegralObservables(disk_power=dot(traction_d, ub)) @ "disk"
        if ph.gas_applied:
            # gauge pressure of the gas: the traction on the liquid is -P_g n, n out of the liquid
            p_gas = self.gas.traction()
            surf = NavierStokesFreeSurface(surface_tension=ph.surface_tension,
                                           additional_normal_traction=p_gas)
            n = var("normal")
            surf += IntegralObservables(area=1, gas_power=-p_gas * dot(n, u),
                                        gas_force_z=-p_gas * dot(n, vector(0, 1)))
        else:
            surf = NavierStokesFreeSurface(surface_tension=ph.surface_tension)
            surf += IntegralObservables(area=1)
        # after the cut the free surface ends on the axis at the jet tips, at right angles
        surf += FreeSurfaceMeetsAxis() @ "axis"
        eqs += surf @ "interface"
        if ph.edge_velocity == "free":
            # liquid leaves the free-slip disk round its edge; no unbalanced surface-tension force
            # acts on the pinned contact point
            eqs += NavierStokesFreeSurfaceBalancedEnd() @ "interface/disk"
        self.add_equations(eqs @ "liquid")

    # ------------------------------------------------------------------ readback

    def time(self) -> float:
        """The absolute time ``T + t_int``."""
        return float(self.internal_time() + self.time_offset)

    def internal_time(self) -> float:
        """pyoomph's time ``t_int``: the time that :meth:`run` end times refer to."""
        return float(self.get_current_time(dimensional=False, as_float=True))

    @property
    def time_offset(self) -> float:
        """The offset ``T`` between the absolute and pyoomph's time (zero before ``initialise``)."""
        return 0.0 if self._time_offset is None else float(self._time_offset.value)

    def set_time_offset(self, offset: float) -> None:
        """Set ``T`` exactly, keeping pyoomph's time: the absolute time changes with it, so the
        prescribed disk position and velocity are evaluated again, as pyoomph does before each
        Newton solve: at the current and the previous level, not at the oldest BDF2 level."""
        offset = float(offset)
        if self._time_offset is None:
            raise RuntimeError("the time offset exists once the problem is initialised")
        if offset == self.time_offset:
            return
        self._time_offset.value = offset
        self._refresh_dirichlet()

    def _refresh_dirichlet(self) -> None:
        """Evaluate the prescribed values again, as pyoomph does before each Newton solve (at the
        first ``ndt`` levels)."""
        for k in range(self.nsub_mesh()):
            mesh = self.mesh_pt(k)
            if hasattr(mesh, "setup_Dirichlet_conditions"):
                mesh.setup_Dirichlet_conditions(True)
        self.invalidate_cached_mesh_data()

    def rebase_time(self) -> dict[str, float]:
        """Move ``T`` by pyoomph's current time, which restarts near zero (at most half a spacing of
        the new ``T``); the absolute time, the stored step sizes and every nodal value are
        unchanged.
        Returns the offsets and internal times before and after."""
        if self._time_offset is None:
            raise RuntimeError("the time offset exists once the problem is initialised")
        before_offset, before_internal = self.time_offset, self.internal_time()
        absolute = self.time()
        offset, internal = rebased(before_offset, before_internal)
        self._time_offset.value = offset
        self.set_current_time(internal, dimensional=False)
        if self.time() != absolute:  # two-sum guarantees this; refuse silently drifting time
            self._time_offset.value = before_offset
            self.set_current_time(before_internal, dimensional=False)
            raise RuntimeError("time rebase changed the absolute time")
        return {"offset_before": before_offset, "internal_before": before_internal,
                "offset_after": offset, "internal_after": internal}

    def get_global_parameter_names(self):
        names = list(super().get_global_parameter_names())
        if self._legacy_state:
            names = [n for n in names if n != TIME_OFFSET]
        elif self._state_alias is not None:
            names = sorted(self._state_alias if n == TIME_OFFSET else n for n in names)
        return names

    def get_global_parameter(self, name):
        # pyoomph creates a parameter it does not know; a state's earlier name for T must not
        if self._state_alias is not None and name == self._state_alias:
            name = TIME_OFFSET
        return super().get_global_parameter(name)

    def load_state(self, fname, *args, **kwargs):
        """pyoomph's ``load_state``. A state file written without ``T`` (an older version of this
        problem) is loaded with ``T = 0``, its time being the absolute time; one that stored ``T``
        under its earlier name ``time_offset`` is loaded through that name."""
        if isinstance(fname, Path):
            fname = str(fname)
        legacy, alias = False, None
        if isinstance(fname, str):
            path = fname
            if kwargs.get("relative_to_output", args[1] if len(args) > 1 else False):
                path = self.get_output_directory(fname)
            if not state_stores_parameter(path, TIME_OFFSET):
                if state_stores_parameter(path, TIME_OFFSET_ALIAS):
                    alias = TIME_OFFSET_ALIAS
                else:
                    legacy = True
        if legacy or alias:
            if not self.is_initialised():
                self.initialise()
            self._time_offset.value = 0.0
        self._legacy_state, self._state_alias = legacy, alias
        try:
            return super().load_state(fname, *args, **kwargs)
        finally:
            self._legacy_state, self._state_alias = False, None

    # ------------------------------------------------------------------ rollback

    _RUN_FLAGS = ("_first_step", "_taken_already_an_unsteady_step", "_suggested_next_dt")

    def take_snapshot(self) -> SolverSnapshot:
        """Everything a step changes on the current mesh (module docstring, Rollback)."""
        bulk = self.get_mesh("liquid")
        data, lengths = bulk.save_nodal_state()
        elemental = {}
        for mesh in [bulk, *self._interfacemeshes]:
            edata, elengths = mesh.save_elemental_state()
            elemental[mesh.get_full_name()] = (np.array(edata, dtype=float),
                                               np.array(elengths, dtype=np.int64))
        tp = self.time_pt()
        flags = {k: getattr(self, k) for k in self._RUN_FLAGS if hasattr(self, k)}
        flags["newton_solver_tolerance"] = float(self.newton_solver_tolerance)
        return SolverSnapshot(
            remesh_count=self.remesh_count,
            nodal=(np.array(data, dtype=float), np.array(lengths, dtype=np.int64)),
            elemental=elemental, time=float(tp.time()),
            dts=tuple(float(tp.dt(i)) for i in range(tp.ndt())),
            steps_done=int(self.timestepper.get_num_unsteady_steps_done()),
            time_offset=self.time_offset, flags=flags)

    def restore_snapshot(self, snap: SolverSnapshot) -> None:
        """Put back a snapshot of the current mesh exactly; refused after a rebuild."""
        if snap.remesh_count != self.remesh_count:
            raise RuntimeError("a snapshot can only be restored on the mesh it was taken on")
        bulk = self.get_mesh("liquid")
        bulk.load_nodal_state(snap.nodal[0].tolist(), snap.nodal[1].tolist())
        for name, (edata, elengths) in snap.elemental.items():
            self.get_mesh(name).load_elemental_state(edata.tolist(), elengths.tolist())
        tp = self.time_pt()
        tp.set_time(snap.time)
        for i, dt in enumerate(snap.dts):
            tp.set_dt(i, dt)
        self.timestepper.set_weights()
        self.timestepper.set_num_unsteady_steps_done(snap.steps_done)
        if self._time_offset is not None:
            self._time_offset.value = snap.time_offset
        for k, v in snap.flags.items():
            if k == "newton_solver_tolerance":
                self.newton_solver_tolerance = v
            else:
                setattr(self, k, v)
        self.invalidate_cached_mesh_data()

    def snapshot_matches(self, snap: SolverSnapshot) -> bool:
        """Whether the current state equals ``snap`` bitwise (a check for tests and diagnostics)."""
        now = self.take_snapshot()
        same = (now.remesh_count == snap.remesh_count and now.time == snap.time
                and now.dts == snap.dts and now.steps_done == snap.steps_done
                and now.time_offset == snap.time_offset
                and np.array_equal(now.nodal[0], snap.nodal[0])
                and np.array_equal(now.nodal[1], snap.nodal[1])
                and now.elemental.keys() == snap.elemental.keys())
        return same and all(np.array_equal(now.elemental[k][0], snap.elemental[k][0])
                            and np.array_equal(now.elemental[k][1], snap.elemental[k][1])
                            for k in snap.elemental)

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
        out["disk_power"] = float(self.get_mesh("liquid/disk").evaluate_observable("disk_power"))
        for name in ("gas_power", "gas_force_z"):
            out[name] = float(surf.evaluate_observable(name)) if self.phys.gas_applied else 0.0
        return out

    def gas_power(self) -> float:
        """The power of the gas pressure on the liquid with the current gas tables (zero without
        an applied gas): measured after the tables are rebuilt, it is the power at the start of
        the next step."""
        if not self.phys.gas_applied:
            return 0.0
        return float(self.get_mesh("liquid/interface").evaluate_observable("gas_power"))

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

    def taper_cut_velocity(self, neck_r, neck_z) -> int:
        """Scale the radial velocity in the former gas thread by ``r / r_old(z)``
        (:func:`~gravity_collapse.geometry.axis_taper`); returns the number of nodes changed."""
        bulk = self.get_mesh("liquid")
        iu = bulk.get_nodal_field_indices()["velocity_x"]
        nodes = list(bulk.nodes())
        r = np.array([n.x(0) for n in nodes])
        z = np.array([n.x(1) for n in nodes])
        f = axis_taper(r, z, neck_r, neck_z)
        changed = 0
        for n, k in zip(nodes, f):
            if k < 1.0:
                n.set_value(iu, n.value(iu) * float(k))
                changed += 1
        return changed

    def still_liquid_in(self, loop, keep_surface: bool = False) -> int:
        """Set the velocity of the nodes inside the closed polygon ``loop`` (a merged gas pocket,
        now liquid) to zero; returns the number of nodes changed. The polygon of a merged pocket
        never includes a jet tip, so it has no edge on the axis; for a closed pit, whose polygon
        has one, see :meth:`still_pit_liquid`.

        Without ``keep_surface`` (the default) every node the inside test places in the polygon is
        set to rest. With it the free-surface nodes keep their velocity: the new surface spanning
        the former pocket lies on the polygon's own boundary, where the inside test is ambiguous,
        so that some of its nodes would otherwise be at rest between neighbours moving with the
        flow."""
        from .selfcontact import inside_loop
        bulk = self.get_mesh("liquid")
        idx = bulk.get_nodal_field_indices()
        iu, iv = idx["velocity_x"], idx["velocity_y"]
        nodes = list(bulk.nodes())
        pts = np.array([(n.x(0), n.x(1)) for n in nodes])
        mask = inside_loop(np.asarray(loop), pts)
        if keep_surface:
            mask &= ~boundary_mask(bulk, pts, "interface")
        for k in np.flatnonzero(mask):
            nodes[k].set_value(iu, 0.0)
            nodes[k].set_value(iv, 0.0)
        return int(mask.sum())

    def still_pit_liquid(self, plan, tol: float) -> int:
        """Set the velocity of the new liquid of a closed pit (the plan of
        :func:`~gravity_collapse.liquidevents.plan_pit_closure`) to zero; returns the number of
        nodes changed.

        The nodes are those of :func:`~gravity_collapse.liquidevents.pit_liquid_nodes`: inside the
        pit polygon, and on the part of its boundary that was gas, the axis between the old tip
        and the new one (the new tip included) and the cap, within ``tol``. Unlike a merged
        pocket (:meth:`still_liquid_in`), the pit polygon has an edge on the axis, which a strict
        inside test leaves out."""
        from .liquidevents import pit_liquid_nodes
        bulk = self.get_mesh("liquid")
        idx = bulk.get_nodal_field_indices()
        iu, iv = idx["velocity_x"], idx["velocity_y"]
        nodes = list(bulk.nodes())
        pts = np.array([(n.x(0), n.x(1)) for n in nodes])
        mask = pit_liquid_nodes(plan, pts, boundary_mask(bulk, pts, "axis"),
                                boundary_mask(bulk, pts, "interface"), tol)
        for k in np.flatnonzero(mask):
            nodes[k].set_value(iu, 0.0)
            nodes[k].set_value(iv, 0.0)
        return int(mask.sum())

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

    def _log_path(self) -> Path | None:
        from pyoomph import _pyoomph_core

        _pyoomph_core._write_to_log_file("")
        if self.logfile_name is None:
            return None
        return Path(self.get_output_directory(self.logfile_name))

    def oomph_log_tail(self, size: int = 1 << 16) -> str:
        """The last ``size`` bytes of the problem's log file, or ``""`` without one."""
        path = self._log_path()
        if path is None:
            return ""
        try:
            with path.open("rb") as fh:
                fh.seek(max(0, path.stat().st_size - size))
                return fh.read().decode(errors="replace")
        except OSError:
            return ""

    def oomph_log_offset(self) -> int:
        """The current length of the problem's log file in bytes (0 without one)."""
        path = self._log_path()
        try:
            return path.stat().st_size if path is not None else 0
        except OSError:
            return 0

    def oomph_log_since(self, offset: int, size: int = 1 << 16) -> str:
        """What the log file gained after ``offset`` (its last ``size`` bytes at most)."""
        path = self._log_path()
        if path is None:
            return ""
        try:
            with path.open("rb") as fh:
                end = path.stat().st_size
                fh.seek(max(offset, end - size))
                return fh.read().decode(errors="replace")
        except OSError:
            return ""

    def _certifying(self) -> bool:
        return (self.newton_certificate and self.certified_tolerance is not None
                and self.newton_certificate_dx is not None
                and self.newton_certificate_du is not None)

    def solve_tolerance(self) -> float | None:
        """The residual tolerance of the solve about to start, from the two step sizes of its BDF
        stencil (pyoomph sets the step of a halved retry before the solve); None without a
        ``residual_floor``. While ``residual_floor`` is set this replaces any tolerance passed to
        ``run`` or ``solve``; it is meant to be used together with the update certificate, which
        then decides acceptance once the residual is at its round-off level."""
        if self.residual_floor is None:
            return None
        tp = self.time_pt()
        steps = [float(tp.dt(i)) for i in range(min(2, tp.ndt()))]
        steps = [d for d in steps if d > 0 and math.isfinite(d)]
        if not steps:
            return float(self.residual_tolerance)
        return max(float(self.residual_tolerance), float(self.residual_floor) / min(steps))

    def actions_before_newton_solve(self):
        super().actions_before_newton_solve()
        self.last_newton_update = (float("nan"), float("nan"))
        self.last_newton_iterations = 0
        tol = self.solve_tolerance()
        if tol is not None:
            self.last_solve_tolerance = tol
            self.newton_solver_tolerance = tol
            if self.certified_tolerance is not None:
                self.certified_tolerance = tol
        if self._certifying():
            self.newton_solver_tolerance = 0.0  # until an update is certified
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
        full = dt0 / dt1
        ratio = self._damped_ratio(h1, h2, full)
        if ratio != full:
            self.guess_dampings += 1
        self.last_guess_ratio = ratio

    def _set_guess(self, h1: np.ndarray, h2: np.ndarray, ratio: float) -> bool:
        guess = h1 + ratio * (h1 - h2) if ratio else h1
        if not np.all(np.isfinite(guess)):
            return False
        self.set_current_dofs(guess.tolist())
        return True

    def _damped_ratio(self, h1: np.ndarray, h2: np.ndarray, full: float) -> float:
        """Set the extrapolated guess with the largest ratio (``full``, halved at most
        ``guess_halvings`` times, or 0) whose volume ratio stays above the threshold: the smaller of
        ``guess_min_jacobian`` and half that of the last converged configuration."""
        if not self._set_guess(h1, h2, full):
            self._set_guess(h1, h2, 0.0)
            return 0.0
        if not self.guard_guess:
            return full
        j_full = self.guess_jacobian()
        if j_full > self.guess_min_jacobian:
            return full
        self._set_guess(h1, h2, 0.0)
        j0 = self.guess_jacobian()
        floor = min(self.guess_min_jacobian, 0.5 * j0) if j0 > 0 else self.guess_min_jacobian
        if j_full > floor:
            self._set_guess(h1, h2, full)
            return full
        ratio = full
        for _ in range(self.guess_halvings):
            ratio *= 0.5
            self._set_guess(h1, h2, ratio)
            if self.guess_jacobian() > floor:
                return ratio
        self._set_guess(h1, h2, 0.0)
        return 0.0

    def _element_nodes(self) -> np.ndarray:
        bulk = self.get_mesh("liquid")
        key = (self.remesh_count, bulk.nnode(), bulk.nelement())
        if self._tri_cache is None or self._tri_cache[0] != key:
            self._tri_cache = (key, element_nodes(bulk))
        return self._tri_cache[1]

    def guess_jacobian(self) -> float:
        """Smallest volume ratio (current over Lagrangian Jacobian) of the current configuration
        at the Gauss points of the liquid mesh."""
        state = NodalState(self.get_mesh("liquid"))
        return min_jacobian_ratio(state.positions(), state.lagrangian(), self._element_nodes())

    def repair_folded_elements(self) -> dict:
        """Straighten the curved edges of elements whose Jacobian changes sign (a rebuilt
        element on an under-resolved cusp can fold over its own vertices).

        The midside nodes move by the same displacement at every history level and in their
        Lagrangian coordinates. Returns the counts, the largest shift and the
        planar sliver area removed from the free surface."""
        bulk = self.get_mesh("liquid")
        state = NodalState(bulk)
        xy = state.positions()
        tri = self._element_nodes()
        bad = folded_elements(xy, tri)
        out = {"folded": int(len(bad)), "straightened": 0, "remaining": 0,
               "max_shift": 0.0, "sliver_area": 0.0}
        if not len(bad):
            return out
        on_interface = boundary_mask(bulk, xy, "interface")
        shifts = straightening_shifts(xy, tri, bad, on_interface)
        if shifts:
            out["straightened"] = len(shifts)
            out["max_shift"] = float(max(np.hypot(*d) for d in shifts.values()))
            out["sliver_area"] = sliver_area(xy, tri, shifts, on_interface)
            out["where"] = [float(v) for v in xy[next(iter(shifts))]]
            state.shift(shifts)
            state.load(bulk)
            self.invalidate_cached_mesh_data()
        out["remaining"] = int(len(folded_elements(NodalState(bulk).positions(), tri)))
        return out

    def _newton_state(self) -> tuple[np.ndarray, np.ndarray]:
        bulk = self.get_mesh("liquid")
        state = NodalState(bulk)
        idx = bulk.get_nodal_field_indices()
        base = state.starts + state.ndim * state.nt + state.ndim
        u = np.column_stack([state.data[base + idx[f] * state.nt]
                             for f in ("velocity_x", "velocity_y")])
        return state.positions(), u

    def actions_before_newton_step(self):
        super().actions_before_newton_step()
        if self.newton_certificate:
            self._newton_before = self._newton_state()
        if self.newton_backtracking:
            self._dofs_before = self._dof_values()

    def _dof_values(self) -> np.ndarray:
        """The current degrees of freedom (pyoomph returns them with an is-position mask)."""
        return np.asarray(self.get_current_dofs()[0], dtype=float)

    def _backtrack_inverting_update(self):
        """Halve the last Newton update while it leaves an element inside out."""
        old, self._dofs_before = self._dofs_before, None
        if old is None or self.guess_jacobian() > 0:
            return
        new = self._dof_values()
        if new.shape != old.shape:
            return
        self.backtracked_updates += 1
        step = new - old
        if not np.all(np.isfinite(step)):
            return
        lam = 1.0
        for _ in range(self.newton_backtracks):
            lam *= 0.5
            self.set_current_dofs((old + lam * step).tolist())
            if self.guess_jacobian() > 0:
                return

    def actions_after_newton_step(self):
        super().actions_after_newton_step()
        self.last_newton_iterations += 1
        if self.newton_backtracking:
            self._backtrack_inverting_update()
        if not (self.newton_certificate and self._newton_before is not None):
            return
        x0, u0 = self._newton_before
        x1, u1 = self._newton_state()
        self._newton_before = None
        if x0.shape != x1.shape:
            return
        tri = self._element_nodes()
        p = x1[tri[:, :3]]
        edge = np.min(np.stack([np.hypot(*(p[:, 1] - p[:, 0]).T), np.hypot(*(p[:, 2] - p[:, 1]).T),
                                np.hypot(*(p[:, 0] - p[:, 2]).T)]), axis=0)
        h = np.full(len(x1), np.inf)
        np.minimum.at(h, tri.ravel(), np.repeat(edge, tri.shape[1]))
        speed = np.hypot(*u1.T)
        floor = 1e-3 * float(speed.max()) if speed.size else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            dx = np.hypot(*(x1 - x0).T) / h
            du = np.hypot(*(u1 - u0).T) / np.maximum(speed, floor)
        dx = dx[np.isfinite(dx)] if np.all(np.isfinite(x1)) else np.array([np.inf])
        du = du[np.isfinite(du)] if np.all(np.isfinite(u1)) else np.array([np.inf])
        self.last_newton_update = (float(dx.max()) if dx.size else 0.0,
                                   float(du.max()) if du.size else 0.0)
        if self._certifying():
            # oomph-lib tests the residual against this tolerance right after this hook
            certified = (self.last_newton_update[0] <= self.newton_certificate_dx
                         and self.last_newton_update[1] <= self.newton_certificate_du)
            self.newton_solver_tolerance = self.certified_tolerance if certified else 0.0

    def actions_after_newton_solve(self):
        if self._certifying():
            self.newton_solver_tolerance = self.certified_tolerance
        super().actions_after_newton_solve()

    def actions_after_transient_solve(self):
        super().actions_after_transient_solve()
        self.accepted_steps += 1
        self.accepted_dts.append(float(self.time_pt().dt(0)))

    def force_remesh(self, *args, **kwargs):
        self._rebuilding = True
        try:
            return super().force_remesh(*args, **kwargs)
        finally:
            self._rebuilding = False

    def actions_after_remeshing(self):
        super().actions_after_remeshing()
        self.remesh_count += 1
        if not self._rebuilding:
            return  # a state being loaded keeps its mesh exactly
        repair = self.repair_folded_elements()
        self.repaired_elements += repair["folded"]
        self.last_repair = repair if repair["folded"] else None
