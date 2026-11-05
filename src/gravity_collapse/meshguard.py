"""Validity of the six-node (P2) liquid mesh.

An element is valid when the Jacobian determinant of its map from the reference triangle keeps one
sign. The residual is integrated with the seven-point rule ``TGauss<2,3>``, the default of
oomph-lib's ``TElement<2,3>``. Where the determinant changes sign at one of those points, the
integral over that element is wrong. If the current determinant has a different sign from the
reference (Lagrangian) one there, the hyperelastic mesh law, which contains ``J^(-2/3)``, is not
defined.

Three uses:

* after a rebuild, an element whose curved free-surface edge folds over its own vertices is
  repaired by straightening the edge (:func:`straightening_shifts`). The mesh generator can leave
  such an element on an under-resolved cusp;
* before each Newton solve, the extrapolated guess is checked (:func:`min_jacobian_ratio`) and
  damped towards the last converged configuration until it is valid;
* the bulk nodal state is read and written through pyoomph's ``Mesh.save_nodal_state`` and
  ``Mesh.load_nodal_state`` (:class:`NodalState`), one pass over the nodes.

Local node order is oomph-lib's and gmsh's ``triangle6`` order: vertices 0, 1, 2, then the
midside nodes of edges 01, 12 and 20.
"""

from __future__ import annotations

import numpy as np

# TGauss<2,3> (oomph-lib integral.cc): seven points in the local coordinates (s1, s2)
GAUSS = np.array([[0.1012865073235, 0.1012865073235], [0.7974269853531, 0.1012865073235],
                  [0.1012865073235, 0.7974269853531], [0.4701420641051, 0.0597158717898],
                  [0.4701420641051, 0.4701420641051], [0.0597158717898, 0.4701420641051],
                  [1.0 / 3.0, 1.0 / 3.0]])
# the six nodes in the same local coordinates
NODES = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.5, 0.5], [0.0, 0.5], [0.5, 0.0]])
# (vertex, vertex, midside) local indices of the three edges
EDGES = np.array([[0, 1, 3], [1, 2, 4], [2, 0, 5]])


def _shape_derivatives(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """d psi / d s1 and d psi / d s2 of the six shape functions at ``points``, each ``(P, 6)``."""
    s1, s2 = points[:, 0], points[:, 1]
    s3 = 1.0 - s1 - s2
    zero = np.zeros_like(s1)
    d1 = np.stack([4 * s1 - 1, zero, -(4 * s3 - 1), 4 * s2, -4 * s2, 4 * (s3 - s1)], axis=1)
    d2 = np.stack([zero, 4 * s2 - 1, -(4 * s3 - 1), 4 * s1, 4 * (s3 - s2), -4 * s1], axis=1)
    return d1, d2


_D_GAUSS = _shape_derivatives(GAUSS)
_D_ALL = _shape_derivatives(np.vstack([GAUSS, NODES]))


def p2_determinants(xy: np.ndarray, tri: np.ndarray, samples: str = "gauss") -> np.ndarray:
    """Jacobian determinant of every element at its sample points, ``(T, P)``.

    ``samples`` is ``"gauss"`` (the seven integration points) or ``"all"`` (those plus the six
    nodes)."""
    d1, d2 = _D_GAUSS if samples == "gauss" else _D_ALL
    x = np.asarray(xy, dtype=float)[np.asarray(tri)]  # (T, 6, 2)
    a = np.einsum("pk,tkc->tpc", d1, x)
    b = np.einsum("pk,tkc->tpc", d2, x)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def orientation(xy: np.ndarray, tri: np.ndarray) -> float:
    """+1 or -1: the sign of the majority of the straight vertex triangles."""
    p = np.asarray(xy, dtype=float)[np.asarray(tri)[:, :3]]
    area = ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
            - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    return 1.0 if np.count_nonzero(area > 0) >= np.count_nonzero(area < 0) else -1.0


def folded_elements(xy: np.ndarray, tri: np.ndarray, rel_tol: float = 1e-3) -> np.ndarray:
    """Indices of the elements whose determinant, oriented by :func:`orientation`, falls below
    ``rel_tol`` times its own largest value at any Gauss point or node."""
    det = p2_determinants(xy, tri, "all") * orientation(xy, tri)
    scale = np.max(np.abs(det), axis=1)
    return np.flatnonzero(np.min(det, axis=1) <= rel_tol * scale)


def min_jacobian_ratio(xy: np.ndarray, ref: np.ndarray, tri: np.ndarray) -> float:
    """Smallest ``det(current) / det(reference)`` over all Gauss points: the volume ratio the
    hyperelastic mesh law sees. Non-positive means it is undefined somewhere."""
    cur = p2_determinants(xy, tri)
    rf = p2_determinants(ref, tri)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = cur / rf
    ratio[~np.isfinite(ratio)] = -np.inf
    return float(ratio.min()) if ratio.size else 1.0


def straightening_shifts(xy: np.ndarray, tri: np.ndarray, elements, on_interface: np.ndarray,
                         ) -> dict[int, np.ndarray]:
    """Displacements that move the midside node of each curved edge of ``elements`` to its chord
    midpoint.

    A free-surface edge (both vertices and the midside node on the interface) changes the surface
    by a sliver of area of order (2/3) |shift| (edge length); an interior edge does not change the
    geometry at all. Returns ``{node index: shift}``."""
    shifts: dict[int, np.ndarray] = {}
    xy = np.asarray(xy, dtype=float)
    for e in np.atleast_1d(elements):
        nodes = tri[int(e)]
        for a, b, m in EDGES:
            ia, ib, im = int(nodes[a]), int(nodes[b]), int(nodes[m])
            if on_interface[im] and not (on_interface[ia] and on_interface[ib]):
                continue  # not a free-surface edge after all; leave the surface node alone
            d = 0.5 * (xy[ia] + xy[ib]) - xy[im]
            if np.any(d != 0.0):
                shifts[im] = d
    return shifts


def sliver_area(xy: np.ndarray, tri: np.ndarray, shifts: dict[int, np.ndarray],
                on_interface: np.ndarray) -> float:
    """Planar area between the curved and the straightened free-surface edges in ``shifts``."""
    total = 0.0
    seen = set()
    for row in np.asarray(tri):
        for a, b, m in EDGES:
            im = int(row[m])
            if im in shifts and on_interface[im] and im not in seen:
                seen.add(im)
                chord = np.hypot(*(xy[int(row[b])] - xy[int(row[a])]))
                total += 2.0 / 3.0 * float(np.hypot(*shifts[im])) * chord
    return total


class NodalState:
    """The bulk nodal state of a pyoomph mesh as one flat array.

    Block layout per node (pyoomph ``Mesh::save_nodal_state``): positions ``[ndim][ntstorage]``,
    Lagrangian coordinates ``[ndim]``, then the values ``[nvalue][ntstorage]``."""

    def __init__(self, mesh, ndim: int = 2):
        data, lengths = mesh.save_nodal_state()
        self.data = np.asarray(data, dtype=float)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.ndim = ndim
        self.nt = int(mesh.node_pt(0).ntstorage()) if len(self.lengths) else 0
        self.starts = np.zeros(len(self.lengths), dtype=np.int64)
        if len(self.lengths) > 1:
            self.starts[1:] = np.cumsum(self.lengths)[:-1]

    def positions(self, level: int = 0) -> np.ndarray:
        return np.column_stack([self.data[self.starts + i * self.nt + level]
                                for i in range(self.ndim)])

    def lagrangian(self) -> np.ndarray:
        base = self.starts + self.ndim * self.nt
        return np.column_stack([self.data[base + i] for i in range(self.ndim)])

    def shift(self, shifts: dict[int, np.ndarray]):
        """Move nodes by the same displacement at every history level (the mesh velocity is
        unchanged) and in their Lagrangian coordinates (on a freshly built mesh, where the two
        coincide, the reference stays the current configuration)."""
        for k, d in shifts.items():
            s = self.starts[k]
            for i in range(self.ndim):
                self.data[s + i * self.nt: s + (i + 1) * self.nt] += d[i]
                self.data[s + self.ndim * self.nt + i] += d[i]

    def load(self, mesh):
        mesh.load_nodal_state(self.data.tolist(), self.lengths.tolist())


def element_nodes(mesh) -> np.ndarray:
    """``(T, 6)`` node indices of every element, in the mesh's node order."""
    flat, stride = mesh.get_element_node_indices()
    tri = np.asarray(flat, dtype=np.int64).reshape(-1, int(stride))
    if int(stride) != 6:
        raise RuntimeError(f"expected six-node triangles, got {stride} nodes per element")
    return tri


def boundary_mask(mesh, xy: np.ndarray, boundary: str) -> np.ndarray:
    """Which nodes (in node order, positions ``xy``) lie on ``boundary``, matched by their exact
    coordinates."""
    index = {(float(x), float(y)): i for i, (x, y) in enumerate(np.asarray(xy, dtype=float))}
    mask = np.zeros(len(xy), dtype=bool)
    for n in mesh.boundary_nodes(boundary):
        i = index.get((float(n.x(0)), float(n.x(1))))
        if i is not None:
            mask[i] = True
    return mask
