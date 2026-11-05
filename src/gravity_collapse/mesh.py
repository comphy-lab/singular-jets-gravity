"""Unstructured triangular mesh of the liquid around the moving disk, rebuilt from the live surface.

The meridional liquid domain lies below the free surface and outside the cavity, inside a
cylindrical container ``0 <= r <= R_c``, ``z >= -H``. Named boundaries:

* ``axis``: the symmetry axis below the disk, and after pinch-off also the liquid bridge between
  the two jet tips;
* ``disk``: the lower face of the zero-thickness disk, ``0 <= r <= 1`` at ``z = z_d(t)``;
* ``interface``: the free surface, attached to the disk edge ``(1, z_d)``; one chain to the wall
  before pinch-off, two chains (disk edge to the downward tip, upward tip to the wall) after it;
* ``wall`` (``r = R_c``) and ``bottom`` (``z = -H``).

The first mesh puts the free surface at ``z = 0``. Every rebuild passes splines through the current
interface nodes, with the disk at its current height. A pending :class:`~gravity_collapse.geometry.CutPlan`
is consumed by the next rebuild, which then builds the two post-pinch chains and the liquid
bridge on the axis; pending replacement chains (a merged fold) are consumed the same way.

The element size is the smallest of four graded fields: distance from the whole free surface
(``h_interface``), from the disk edge (``h_edge``), from the focus attractors (interface nodes
within the focus radius of the axis, set by the driver) and the cap ``h_max``. Each grows linearly
with distance at its own grading rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from pyoomph.meshes.gmsh import GmshTemplate

from .geometry import CutPlan
from .selfcontact import check_simple


@dataclass(frozen=True)
class MeshSettings:
    h_interface: float = 0.025
    h_edge: float = 0.004
    h_max: float = 0.8
    grading: float = 0.25
    edge_grading: float = 0.2
    initial_interface_points: int = 241

    def __post_init__(self):
        if min(self.h_interface, self.h_edge, self.h_max, self.grading, self.edge_grading) <= 0:
            raise ValueError("mesh sizes and gradings must be positive")
        if self.initial_interface_points < 3:
            raise ValueError("need at least three initial interface points")


@dataclass(frozen=True)
class Focus:
    size: float  # element size on the focus attractors
    radius: float  # interface nodes with r <= radius are attractors
    grading: float  # growth rate of the element size away from them


def decimate(chain: list[tuple[float, float]], target, keep_fraction: float = 0.6
             ) -> list[tuple[float, float]]:
    """Drop interior points closer (along the curve) than ``keep_fraction`` times the target size.

    ``target(x, y)`` is the desired element size at a point. The spline of every rebuild passes
    through the kept points, and its elements cannot be longer than their spacing, so without
    this the free surface could only ever be refined. Ends are always kept.
    """
    if len(chain) <= 3:
        return list(chain)
    out = [chain[0]]
    acc = 0.0
    for i in range(1, len(chain) - 1):
        x0, y0 = chain[i - 1]
        x1, y1 = chain[i]
        acc += float(np.hypot(x1 - x0, y1 - y0))
        lx, ly = out[-1]
        if acc >= keep_fraction * min(target(lx, ly), target(x1, y1)):
            out.append(chain[i])
            acc = 0.0
    # do not leave a sliver before the last point
    xe, ye = chain[-1]
    xp, yp = chain[-2]
    remaining = acc + float(np.hypot(xe - xp, ye - yp))
    if len(out) > 1 and remaining < 0.3 * keep_fraction * target(xe, ye):
        out.pop()
    out.append(chain[-1])
    return out


class DiskCavityMesh(GmshTemplate):
    def __init__(self, container_radius: float, container_depth: float,
                 disk_height: Callable[[float], float], settings: MeshSettings,
                 domain_name: str = "liquid"):
        super().__init__()
        self.Rc = float(container_radius)
        self.H = float(container_depth)
        self.disk_height = disk_height
        self.settings = settings
        self.domain_name = domain_name
        self.focus: Focus | None = None  # set by the driver before a resolution-driven rebuild
        self.pending_cut: CutPlan | None = None  # consumed by the next rebuild
        self.pending_chains: list | None = None  # replacement chains (a merged fold), likewise
        self.pinched = False  # whether the free surface has been cut at the neck

    # ------------------------------------------------------------------ current boundaries

    def _now(self) -> float:
        """The absolute time of the problem (pyoomph's time plus the problem's time offset)."""
        problem = self.get_problem()
        if hasattr(problem, "time_offset"):
            return float(problem.time())
        return float(problem.get_current_time(dimensional=False, as_float=True))

    def _current_chains(self, z_d: float) -> list[list[tuple[float, float]]]:
        """The current interface polylines, each starting at its end nearer the disk edge."""
        segs = self.get_boundary_coordinates(self.domain_name + "/interface",
                                             start_near_point=(1.0, z_d), nondimensional=True)
        chains = [[(float(x), float(y)) for x, y in seg] for seg in segs]
        if not self.pinched:
            if len(chains) != 1:
                raise RuntimeError(f"free surface split into {len(chains)} segments before the cut")
            return chains
        if len(chains) != 2:
            raise RuntimeError(f"expected two free-surface chains after the cut, got {len(chains)}")
        # lower chain: the one touching the disk edge; orient it edge -> tip
        d0 = [np.hypot(c[0][0] - 1.0, c[0][1] - z_d) for c in chains]
        lower = chains[int(np.argmin(d0))]
        upper = chains[1 - int(np.argmin(d0))]
        if upper[0][0] > upper[-1][0]:
            upper = upper[::-1]
        return [lower, upper]

    def _target_size(self, chains, z_d: float, focus: Focus | None):
        """Desired element size on the free surface, the same fields as the background mesh."""
        s = self.settings
        if focus is not None:
            att = np.array([(x, y) for c in chains for (x, y) in c if x <= focus.radius])
        else:
            att = np.empty((0, 2))

        def size(x: float, y: float) -> float:
            h = min(s.h_max, s.h_interface,
                    s.h_edge + s.edge_grading * float(np.hypot(x - 1.0, y - z_d)))
            if len(att):
                d = float(np.min(np.hypot(att[:, 0] - x, att[:, 1] - y)))
                h = min(h, focus.size + focus.grading * d)
            return h
        return size

    # ------------------------------------------------------------------ geometry

    def define_geometry(self):
        s = self.settings
        focus = self.focus if self.is_remeshing() else None
        self.mesh_mode = "tris"
        self.set_gmsh_parameter("General.NumThreads", 1)  # deterministic meshes
        h_min = min(s.h_interface, s.h_edge, focus.size if focus is not None else s.h_edge)
        self.set_gmsh_parameter("Mesh.MeshSizeMin", h_min)
        self.set_gmsh_parameter("Mesh.MeshSizeMax", s.h_max)
        self.set_gmsh_parameter("Mesh.MeshSizeFromCurvature", 0)
        self.set_gmsh_parameter("Mesh.MeshSizeFromPoints", 0)
        self.set_gmsh_parameter("Mesh.MeshSizeExtendFromBoundary", 0)
        self.set_gmsh_parameter("Mesh.Algorithm", 6)
        self.default_resolution = s.h_max

        if self.is_first_time():
            z_d = 0.0
            r = np.linspace(1.0, self.Rc, s.initial_interface_points)
            chains = [[(float(x), 0.0) for x in r]]
        else:
            z_d = self.disk_height(self._now())
            if self.pending_cut is not None:
                plan = self.pending_cut
                chains = [plan.lower, plan.upper]
                self.pending_cut = None
                self.pinched = True
            elif self.pending_chains is not None:
                chains = [list(c) for c in self.pending_chains]
                self.pending_chains = None
            else:
                chains = self._current_chains(z_d)

        if not self.is_first_time():
            chains = [decimate(c, self._target_size(chains, z_d, focus)) for c in chains]
            # a crossing control polygon cannot be meshed; refuse it here, with its location
            check_simple(chains)

        edge = (1.0, z_d)
        # snap the chain ends onto their boundaries
        chains[0][0] = edge
        wall_end = chains[-1][-1]
        chains[-1][-1] = (self.Rc, wall_end[1])
        if self.pinched:
            chains[0][-1] = (0.0, chains[0][-1][1])
            chains[1][0] = (0.0, chains[1][0][1])
        z_surface = chains[-1][-1][1]

        pts_chains = [[self.point(x, y) for x, y in c] for c in chains]
        curves = [self.spline(p, name="interface") for p in pts_chains]
        p_edge = pts_chains[0][0]
        p_wall_top = pts_chains[-1][-1]
        p_disk_axis = self.point(0.0, z_d)
        p_bottom_axis = self.point(0.0, -self.H)
        p_bottom_wall = self.point(self.Rc, -self.H)
        self.line(p_wall_top, p_bottom_wall, name="wall")
        self.line(p_bottom_wall, p_bottom_axis, name="bottom")
        self.line(p_bottom_axis, p_disk_axis, name="axis")
        self.line(p_disk_axis, p_edge, name="disk")
        if self.pinched:
            self.line(pts_chains[0][-1], pts_chains[1][0], name="axis")
        self.plane_surface("interface", "wall", "bottom", "axis", "disk", name=self.domain_name)
        del z_surface

        d_if = self.add_mesh_size_field("Distance", CurvesList=curves, Sampling=4000)
        size_if = self.add_mesh_size_field(
            "MathEval", F=f"min({s.h_max!r}, {s.h_interface!r} + {s.grading!r}*F{d_if})")
        d_edge = self.add_mesh_size_field("Distance", PointsList=[p_edge])
        size_edge = self.add_mesh_size_field(
            "MathEval", F=f"min({s.h_max!r}, {s.h_edge!r} + {s.edge_grading!r}*F{d_edge})")
        fields = [size_if, size_edge]
        if focus is not None:
            attractors = [pt for pc, c in zip(pts_chains, chains)
                          for pt, (x, _) in zip(pc, c) if x <= focus.radius]
            if attractors:
                d_f = self.add_mesh_size_field("Distance", PointsList=attractors)
                fields.append(self.add_mesh_size_field(
                    "MathEval",
                    F=f"min({s.h_max!r}, {focus.size!r} + {focus.grading!r}*F{d_f})"))
        self.set_mesh_size_background_field(self.add_mesh_size_field("Min", FieldsList=fields))
