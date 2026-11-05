"""The free-surface chart used to transfer interface data across a mesh rebuild.

pyoomph transfers the fields of a boundary node through a chart ``zeta`` shared by the old and the
new boundary. The default arclength chart is normalised to ``[0, 1]`` on each segment, so a
rebuild that changes the length of the free surface anywhere (for instance by re-shaping an
under-resolved stretch far from the neck) moves every node's chart position by ``zeta dL``. Near
pinch-off that offset is many neck radii: the neck then reads the velocity of a point well up the
cavity wall.

:class:`ProjectedArclengthChart` removes the offset. The old boundary is parameterised by its
absolute arclength, and each node of the new boundary takes the arclength coordinate of its
orthogonal projection onto the old boundary (pyoomph's ``assign_zetas_by_polyline_projection``),
so a node reads the old data where it actually lies. pyoomph re-charts the new boundary when it
maps the new mesh, between the interpolation hook and the transfer itself; the projection is
therefore kept until the rebuild ends and re-applied after every mapping. If the projection is
refused (a new node further from the old boundary than half the segment it hits, or a chart that
is not monotone along an element) the absolute arclength chart is used instead and the fallback
is counted.
"""

from __future__ import annotations

import numpy as np
from pyoomph.meshes.mesh import InterfaceMesh
from pyoomph.meshes.meshdatacache import MeshDataCacheEntry, MeshDataCacheKey
from pyoomph.meshes.zeta import (AssignZetaCoordinatesBase, AssignZetaCoordinatesByArclength,
                                 _check_zeta_is_invertible, assign_zetas_by_polyline_projection)


class ProjectedArclengthChart(AssignZetaCoordinatesByArclength):
    """Absolute arclength from the point nearest ``start_near_point``; across a rebuild, the new
    nodes take the arclength of their projection onto the old free surface."""

    def __init__(self, start_near_point, tol_factor: float = 0.5):
        super().__init__(start_near_point=start_near_point, normalized=False)
        self.tol_factor = tol_factor
        self.projected = 0  # rebuilds transferred through the projected chart
        self.fallbacks = 0  # rebuilds that fell back to the plain absolute chart
        self.last_fallback: str | None = None
        # largest difference between the projected and the plain chart of the last rebuild: how
        # far the plain chart would have displaced the transferred data along the surface
        self.last_offset = 0.0
        self._pending: list[tuple[np.ndarray, np.ndarray]] | None = None
        self._failed = False

    def _old_polylines(self, old_mesh) -> list[tuple[np.ndarray, np.ndarray]] | None:
        """``(points (M, 2), zeta (M,))`` along every segment of the old boundary, or None for a
        closed loop (whose chart is periodic)."""
        cache = MeshDataCacheEntry(old_mesh, MeshDataCacheKey(nondimensional=True,
                                                              tesselate_tri=True))
        period, zetas = self._compute_zetas(old_mesh, cache, whole_interface=True)
        if period > 0:
            return None
        pts = cache.get_coordinates()
        segs, _ = cache.get_interface_line_segments()
        zeta = dict(zetas)
        return [(np.asarray(pts[:, list(seg)], dtype=float).T.copy(),
                 np.array([zeta[i] for i in seg], dtype=float)) for seg in segs]

    @staticmethod
    def _zetas(mesh, bind: int) -> np.ndarray:
        return np.array([e.node_pt(k).get_coordinates_on_boundary(bind)[0]
                         for e in mesh.elements() for k in range(e.nnode())], dtype=float)

    def _apply(self, mesh):
        """Chart ``mesh`` by projection onto the pending old boundary, or plainly if refused."""
        bulk = mesh.get_bulk_mesh()
        bind = bulk.get_boundary_index(mesh.get_name())
        self.assign_zetas(mesh)
        if self._failed:
            return
        try:
            if self._pending is None:
                raise RuntimeError("the old free surface is a closed loop")
            plain = self._zetas(mesh, bind)
            # one zeta per segment of the old surface, no discontinuity within a chain
            assign_zetas_by_polyline_projection(mesh, bind, self._pending,
                                                tol_factor=self.tol_factor, jump_factor=np.inf)
            bulk.boundary_coordinate_bool(bind)
            bulk.set_boundary_zeta_period(bind, 0.0)
            mesh.update_zeta_in_buffer()
            _check_zeta_is_invertible(mesh, bind, "ProjectedArclengthChart", 0.0)
            projected = self._zetas(mesh, bind)
            if len(projected) == len(plain) and len(plain):
                self.last_offset = float(np.max(np.abs(projected - plain)))
        except RuntimeError as exc:
            self._failed = True
            self.fallbacks += 1
            self.projected -= 1
            self.last_fallback = str(exc)[:400]
            self.assign_zetas(mesh)

    def _before_mesh_to_mesh_interpolation(self, eqtree, interpolator):
        new_mesh = eqtree.get_mesh()
        located = new_mesh.get_name() in getattr(interpolator, "bulk_locate_boundaries", ())
        overridden = (new_mesh._zeta_chart_overridden
                      or new_mesh.get_full_name() in interpolator.zeta_overridden_boundaries)
        if located or overridden:
            # the nodes are found by position (or by another handler's chart): the plain chart
            self._pending = None
            return super()._before_mesh_to_mesh_interpolation(eqtree, interpolator)
        old_mesh = interpolator.old.get_mesh(new_mesh.get_name())
        self.assign_zetas(old_mesh)
        self._failed = False
        self.last_offset = 0.0
        self.projected += 1
        try:
            self._pending = self._old_polylines(old_mesh)
        except RuntimeError as exc:
            self._pending = None
            self._failed = True
            self.fallbacks += 1
            self.projected -= 1
            self.last_fallback = str(exc)[:400]
        self._apply(new_mesh)
        # skip the base class, which would re-chart both meshes by plain arclength
        return super(AssignZetaCoordinatesBase, self)._before_mesh_to_mesh_interpolation(
            eqtree, interpolator)

    def after_mapping_on_macro_elements(self):
        mesh = self.get_mesh()
        if (self._pending is not None and isinstance(mesh, InterfaceMesh)
                and not mesh._zeta_chart_overridden):
            # pyoomph re-charts the new mesh here, before the transfer: keep the projection
            self._apply(mesh)
            return super(AssignZetaCoordinatesBase, self).after_mapping_on_macro_elements()
        return super().after_mapping_on_macro_elements()

    def after_remeshing(self, eqtree):
        self._pending = None  # the transfer is over; the mesh takes its own chart back
        return super().after_remeshing(eqtree)
