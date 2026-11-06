"""Liquid-side topology changes after pinch-off: trimming a jet and opening a thin sheet.

Both operate on the free-surface polylines ``(r, z)`` of :mod:`~gravity_collapse.geometry`, in the
meridional half-plane ``r >= 0``. Each removes a region of liquid from the domain and returns its
boundary as a closed polygon, so that the removed volume, axial momentum and kinetic energy can be
integrated from the fields before the rebuild (:func:`region_samples`).

* **Trim** (:func:`plan_trim`): a jet, on a chain ordered from its tip on the axis outwards, is
  cut at a node; the jet between that node and its tip (in three dimensions a liquid body on the
  axis) is removed and a cap closes the jet on the axis. With a cap radius the cap is a cubic
  tangent to the old surface at the cut node and perpendicular to the axis at the new tip, as wide
  as the jet at the node and as high as the cap radius; the node is chosen where the jet is at
  least that wide (:func:`trim_cut_index`, :func:`jet_thin_segment`). Without one, for a cut at a
  neck node where the surface is vertical, the cap is a quarter ellipse, vertical at the node, of
  the neck radius in width and height. Either cap is at most half as high as the distance from
  the node to the old tip. A cap that crosses the removed surface is refused; whether the cap lies
  in the old liquid is checked against the fields by the caller.
* **Thin segment** (:func:`jet_thin_segment`): the stretch of a jet next to its base that is
  narrower than a given radius, with its arclength and the first node beyond it towards the base.
* **Disk cut** (:func:`disk_cut_index`): the node of a downward jet where a trim keeps the jet
  clear of the disk: the first node from the tip at least a given height above the disk where the
  jet is at least a given radius wide.
* **Pit closure** (:func:`plan_pit_closure`): a tip whose wall closes onto the axis (a pit or
  slit on the axis, found by :func:`~gravity_collapse.selfcontact.axis_fold`) is closed at the
  contact node: the chain from the tip to that node is removed and the radius cap of the trim,
  tangent to the pit's wall and as wide as the node's radius, joins the node to the axis, turned
  towards the bottom of the pit. Unlike a trim, the region it encloses is the pit's gas, which
  becomes liquid; the mesh nodes of that new liquid, those on its axis edge and on the cap
  included, are selected by :func:`pit_liquid_nodes`.
* **Opening** (:func:`plan_opening`): two nodes of one chain that are close in space, far apart
  along the curve and separated by liquid bound a thin liquid tongue (in three dimensions an
  annular sheet). The tongue is cut where its two faces are closest: the nodes near that point and
  the lobe beyond it are removed, and a cubic bridge tangent to both faces closes the cut end with
  a rounded rim. The detached lobe is isolated liquid and is deleted. A lobe whose polygon crosses
  itself is refused: part of its bridge would then run through gas, which would become liquid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .selfcontact import _crossings, inside_loop, plan_merge

# control-arm fraction of the cubic Bezier closest to a quarter circle
KAPPA = 0.5522847498307936


def revolved_volume(loop) -> float:
    """Volume swept by the closed polygon ``loop`` (``(n, 2)``, ``(r, z)``, ``r >= 0``) about the
    axis: the sum over its edges of ``pi (r0^2 + r0 r1 + r1^2)(z1 - z0)/3``, exact for a polygon
    (the frustum of each edge), as an absolute value. For a polygon that crosses itself it is the
    net of its oppositely oriented parts."""
    P = np.asarray(loop, dtype=float)
    if len(P) < 3:
        return 0.0
    if not np.array_equal(P[0], P[-1]):
        P = np.vstack([P, P[:1]])
    r0, r1 = P[:-1, 0], P[1:, 0]
    dz = np.diff(P[:, 1])
    return abs(float(np.sum(math.pi * (r0 * r0 + r0 * r1 + r1 * r1) * dz / 3.0)))


def region_samples(loop, cells: int = 64, min_cells: int = 16, max_rows: int = 4000,
                   order: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Points and weights for ``int f dV`` over the solid swept by the closed polygon ``loop``.

    Scan lines at the midpoints of rows in ``z``: at least ``cells`` rows, and at least
    ``min_cells`` per width of the polygon's bounding box along its height (at most ``max_rows``).
    On each line, ``order`` Gauss-Legendre points span every interval inside the polygon (even-odd
    rule), each weighing ``2 pi r`` times its share of the interval times the row height. The
    volume is exact along each line, so a slender region is resolved however thin it is; the
    error is that of the midpoint rule in ``z``."""
    P = np.asarray(loop, dtype=float)
    if len(P) < 3:
        return np.empty((0, 2)), np.empty(0)
    if not np.array_equal(P[0], P[-1]):
        P = np.vstack([P, P[:1]])
    lo, hi = P.min(axis=0), P.max(axis=0)
    span = hi - lo
    if not np.all(span > 0):
        return np.empty((0, 2)), np.empty(0)
    rows = int(min(max_rows, max(cells, math.ceil(min_cells * span[1] / span[0]))))
    dz = float(span[1]) / rows
    x0, y0, x1, y1 = P[:-1, 0], P[:-1, 1], P[1:, 0], P[1:, 1]
    gx, gw = np.polynomial.legendre.leggauss(order)
    pts, wts = [], []
    for z in lo[1] + dz * (np.arange(rows) + 0.5):
        cross = (y0 > z) != (y1 > z)
        if not cross.any():
            continue
        xc = np.sort(x0[cross] + (z - y0[cross]) * (x1[cross] - x0[cross])
                     / (y1[cross] - y0[cross]))
        m = len(xc) // 2
        a, b = xc[0:2 * m:2], xc[1:2 * m:2]
        half, mid = 0.5 * (b - a), 0.5 * (a + b)
        r = (mid[:, None] + half[:, None] * gx[None, :]).ravel()
        w = (2.0 * math.pi * dz * half[:, None] * gw[None, :]).ravel() * r
        pts.append(np.column_stack([r, np.full(len(r), z)]))
        wts.append(w)
    if not pts:
        return np.empty((0, 2)), np.empty(0)
    return np.vstack(pts), np.concatenate(wts)


def polyline_distance(pts, poly, chunk: int = 256) -> np.ndarray:
    """Distance of each point of ``pts`` (``(m, 2)``) to the polyline ``poly`` (``(n, 2)``)."""
    q = np.asarray(pts, dtype=float).reshape(-1, 2)
    P = np.asarray(poly, dtype=float).reshape(-1, 2)
    if not len(q):
        return np.empty(0)
    if len(P) == 1:
        return np.hypot(*(q - P[0]).T)
    a, b = P[:-1], P[1:]
    ab = b - a
    L2 = np.maximum(np.sum(ab**2, axis=1), 1e-300)
    aab = np.sum(a * ab, axis=1)
    out = np.empty(len(q))
    for k in range(0, len(q), chunk):
        x = q[k:k + chunk]
        t = np.clip((x @ ab.T - aab) / L2, 0.0, 1.0)
        d = np.hypot(x[:, None, 0] - (a[None, :, 0] + t * ab[None, :, 0]),
                     x[:, None, 1] - (a[None, :, 1] + t * ab[None, :, 1]))
        out[k:k + chunk] = d.min(axis=1)
    return out


def region_distance(point, loop) -> float:
    """Distance from ``point`` to the region enclosed by the closed polygon ``loop``: zero inside
    it, otherwise the distance to its boundary."""
    P = np.asarray(loop, dtype=float)
    x = np.asarray(point, dtype=float).reshape(1, 2)
    if inside_loop(P, x)[0]:
        return 0.0
    return float(polyline_distance(x, P)[0])


def inscribed_radius(loop, grid: int = 40) -> float:
    """Approximate radius of the largest disc inside the closed polygon: the largest distance to the
    boundary over a grid of interior points (zero when no grid point is inside)."""
    P = np.asarray(loop, dtype=float)
    lo, hi = P.min(axis=0), P.max(axis=0)
    X, Y = np.meshgrid(np.linspace(lo[0], hi[0], grid), np.linspace(lo[1], hi[1], grid))
    pts = np.column_stack([X.ravel(), Y.ravel()])
    pts = pts[inside_loop(P, pts)]
    if not len(pts):
        return 0.0
    a, b = P[:-1], P[1:]
    ab = b - a
    L2 = np.maximum(np.sum(ab**2, axis=1), 1e-300)
    t = np.clip((np.einsum("pk,ek->pe", pts, ab) - np.sum(a * ab, axis=1)) / L2, 0.0, 1.0)
    d = np.hypot(pts[:, None, 0] - (a[None, :, 0] + t * ab[None, :, 0]),
                 pts[:, None, 1] - (a[None, :, 1] + t * ab[None, :, 1])).min(axis=1)
    return float(d.max())


def local_spacing(r, z, i: int, half: int = 3) -> float:
    """Median node spacing of the polyline within ``half`` segments of node ``i``."""
    ds = np.hypot(np.diff(np.asarray(r, float)), np.diff(np.asarray(z, float)))
    seg = ds[max(0, i - half):i + half]
    return float(np.median(seg)) if len(seg) else float(np.median(ds))


# ----------------------------------------------------------------------------- trim


@dataclass(frozen=True)
class TrimPlan:
    """A jet cut at a node; chains are ordered from the tip on the axis outwards."""

    chain: list  # the trimmed chain, (r, z) points: the new cap from the axis to the cut node,
    # then the kept nodes from the cut node outwards
    cap: list  # the cap's points from the cut node (excluded) to the axis
    drop: np.ndarray  # closed polygon of the removed liquid, (n, 2)
    drop_volume: float  # exact revolved volume of that polygon
    splice: tuple[float, float]  # the cut node, the first kept node
    cap_height: float
    removed_nodes: int  # nodes between the old tip and the cut node, the tip included
    z_tip_old: float
    z_tip_new: float
    cap_rule: str = "neck"  # "neck": quarter ellipse of the node's radius; "radius": tangent cubic
    cap_width: float = math.nan  # radius of the jet at the cut node
    cut_index: int = -1


@dataclass(frozen=True)
class ThinSegment:
    """The stretch of a jet next to its base narrower than a radius (chain from the tip)."""

    start: int  # the node of the stretch nearest the tip
    end: int  # the node of the stretch nearest the base
    length: float  # arclength from ``start`` to ``end``
    cut: int  # the first node beyond ``end`` towards the base, at least the radius wide


def jet_thin_segment(r, z, base_index: int, radius: float) -> ThinSegment | None:
    """The stretch of a jet next to its base where it is narrower than ``radius``.

    The chain ``r, z`` is ordered from the tip (node 0, on the axis) to the base node
    ``base_index``. The stretch ends at the node nearest the base with ``r < radius`` and extends
    towards the tip over every contiguous node with ``r < radius`` (to the tip itself when the jet
    has no wider head). None when no node between the tip and the base is narrower than
    ``radius``."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    b = int(base_index)
    if not 0 < b < len(r):
        return None
    below = np.flatnonzero(r[:b] < radius)
    if not len(below):
        return None
    end = int(below[-1])
    start = end
    while start > 0 and r[start - 1] < radius:
        start -= 1
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r[:end + 1]), np.diff(z[:end + 1])))])
    return ThinSegment(start=start, end=end, length=float(s[end] - s[start]), cut=end + 1)


def trim_cut_index(r, start: int, base_index: int, radius: float) -> int | None:
    """The first node from ``start`` towards the base node ``base_index`` (both included) where
    the jet is at least ``radius`` wide, on a chain ordered from the tip; None if there is none."""
    r = np.asarray(r, dtype=float)
    k0, b = max(int(start), 1), min(int(base_index), len(r) - 2)
    idx = np.flatnonzero(r[k0:b + 1] >= radius)
    return int(k0 + idx[0]) if len(idx) else None


def disk_cut_index(r, z, z_disk: float, height: float, base_index: int,
                   radius: float) -> int | None:
    """The first node of a downward jet, from its tip towards the base node ``base_index`` (on a
    chain ordered from the tip), that lies at least ``height`` above the disk at ``z_disk`` and
    where the jet is at least ``radius`` wide; None if there is none."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    b = min(int(base_index), len(r) - 2)
    if b < 1:
        return None
    idx = np.flatnonzero((z[1:b + 1] - z_disk >= height) & (r[1:b + 1] >= radius))
    return int(1 + idx[0]) if len(idx) else None


def plan_pit_closure(r, z, contact: int, upward: bool, spacing: float) -> TrimPlan:
    """Close a pit at the tip of a jet whose wall closes onto the axis at the node ``contact`` of
    its chain ``r, z``, ordered from the tip (node 0, on the axis) outwards; ``upward`` for a jet
    pointing to ``+z``.

    The axis counterpart of joining a closing gas fold: the nodes from the tip to the contact are
    removed, and the contact node is joined to the axis by the radius cap of :func:`plan_trim`,
    turned towards the bottom of the pit: a cubic tangent at the node to the old surface running
    down the pit's wall, as wide as the node's radius, meeting the axis at right angles. Its
    height is the node's radius, but at most a quarter of the rise of the wall from the previous
    node to the contact (and half the depth of the contact above the tip): the cubic's control
    points then lie on the gas side of that last segment of the wall and above the rest of it, so
    that the cap never cuts through the liquid. The new tip lies just below the contact (above it
    for a downward jet), and the pit's gas below the contact is enclosed by ``drop``, whose
    revolved volume is ``drop_volume``. Removed nodes across the axis (``r < 0``) are taken on
    it, so that ``drop`` is the pit's part in the meridional half-plane. Raises ``ValueError``
    when the tip does not lie below the contact (above it for a downward jet), i.e. there is no
    pit, when the wall does not rise from the previous node to the contact, or as
    :func:`plan_trim` does."""
    r = np.array(r, dtype=float)
    z = np.asarray(z, dtype=float)
    k = int(contact)
    if not 0 < k < len(z) - 1:
        raise ValueError("the contact node must be an interior node")
    sgn = 1.0 if upward else -1.0
    if not sgn * (float(z[k]) - float(z[0])) > 0:
        raise ValueError("the tip does not lie below the contact (above it for a downward jet): "
                         "there is no pit")
    rise = sgn * (float(z[k]) - float(z[k - 1]))
    if not rise > 0:
        raise ValueError("the wall of the pit does not rise to the contact")
    r[:k] = np.maximum(r[:k], 0.0)
    return plan_trim(r, z, k, upward=not upward, spacing=spacing,
                     cap_radius=min(float(r[k]), 0.25 * rise))


def pit_liquid_nodes(plan: TrimPlan, pts, on_axis, on_surface, tol: float) -> np.ndarray:
    """Which of the mesh nodes ``pts`` (``(m, 2)``), on the mesh rebuilt with a pit closure
    ``plan`` (:func:`plan_pit_closure`), lie in the pit's new liquid: the closed pit polygon
    ``plan.drop`` without the old surface on its boundary.

    These are the nodes strictly inside the polygon, the nodes on the axis (``on_axis``) beyond
    the old tip, from it towards the new tip and up to the new tip (within ``tol``), and the
    free-surface nodes (``on_surface``) within ``tol`` of the cap (the contact node and the cap's
    points) that lie nearer to it than to the kept surface beyond the contact. The axis edge of the
    polygon lies on its bounding box and the cap on its boundary, where :func:`~gravity_collapse.
    selfcontact.inside_loop` (strict) leaves them out; the old tip and the contact, on the old
    surface, are not included."""
    P = np.asarray(pts, dtype=float).reshape(-1, 2)
    mask = inside_loop(np.asarray(plan.drop), P)
    if not len(P):
        return mask
    z_old, z_new = float(plan.z_tip_old), float(plan.z_tip_new)
    sgn = 1.0 if z_new > z_old else -1.0
    axis = (np.asarray(on_axis, dtype=bool) & (np.abs(P[:, 0]) <= tol)
            & (sgn * (P[:, 1] - z_old) > 0) & (sgn * (P[:, 1] - z_new) <= tol))
    cap = np.vstack([[plan.splice], np.asarray(plan.cap, dtype=float).reshape(-1, 2)])
    kept = np.asarray(plan.chain[len(plan.cap):], dtype=float).reshape(-1, 2)
    surface = np.asarray(on_surface, dtype=bool).copy()
    if surface.any():
        d_cap = polyline_distance(P[surface], cap)
        d_kept = polyline_distance(P[surface], kept)
        surface[surface] = (d_cap <= tol) & (d_cap < d_kept)
    return mask | axis | surface


def plan_trim(r, z, cut_index: int, upward: bool, spacing: float,
              cap_radius: float | None = None) -> TrimPlan:
    """Cut a jet at the node ``cut_index`` of its chain ``r, z``, ordered from the tip (node 0, on
    the axis) outwards; ``upward`` for a jet pointing to ``+z``.

    The nodes from the tip to the cut node are removed, and a cap with about ``spacing`` between
    its points joins the cut node to the axis. Its height is ``h = cap_radius`` (without
    ``cap_radius``, the radius of the cut node), at most half the distance from the node to the old
    tip. Without ``cap_radius`` (a cut at a neck, where the surface is vertical) the cap is a
    quarter ellipse of width the node's radius and height ``h``, vertical at the node. With it, the
    cap is the cubic Bezier from the node, tangent there to the old surface towards the tip, to the
    axis at height ``h``, where it is perpendicular to the axis; its control arms are those of the
    quarter ellipse of the node's radius and ``h`` (``KAPPA`` of each semi-axis, the arm at the
    node turned along the old surface with the same axial length). Raises ``ValueError`` when the
    node is not interior, lies on the axis or beyond the tip, the old surface at the node does not
    run towards the tip (with ``cap_radius``), the cap reaches the axis before its end, or the
    trimmed chain or the removed region's polygon crosses itself."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(r)
    k = int(cut_index)
    if not 0 < k < n - 1:
        raise ValueError("the cut node must be an interior node")
    rk, zk = float(r[k]), float(z[k])
    if not rk > 0:
        raise ValueError("the cut node lies on the axis")
    sgn = 1.0 if upward else -1.0
    reach = sgn * (float(z[0]) - zk)
    if not reach > 0:
        raise ValueError("the cut node does not lie between the base and the tip")
    if cap_radius is None:
        rule = "neck"
        h = min(rk, 0.5 * reach)
        count = int(np.clip(math.ceil(1.6 * max(rk, h) / max(spacing, 1e-300)), 4, 32))
        theta = np.linspace(0.0, 0.5 * math.pi, count + 1)[1:]
        cap = [(float(rk * math.cos(t)), float(zk + sgn * h * math.sin(t))) for t in theta]
    else:
        if not cap_radius > 0:
            raise ValueError("the cap radius must be positive")
        rule = "radius"
        h = min(float(cap_radius), 0.5 * reach)
        t0 = np.array([float(r[k - 1]) - rk, float(z[k - 1]) - zk])
        if not sgn * t0[1] > 0:
            raise ValueError("the old surface at the cut node does not run towards the tip")
        t0 = t0 / abs(t0[1])  # axial component +-1
        b0 = np.array([rk, zk])
        b3 = np.array([0.0, zk + sgn * h])
        b1 = b0 + KAPPA * h * t0
        b2 = b3 + np.array([KAPPA * rk, 0.0])
        count = int(np.clip(math.ceil(1.6 * max(rk, h) / max(spacing, 1e-300)), 4, 64))
        t = np.linspace(0.0, 1.0, count + 1)[1:, None]
        pts = ((1 - t) ** 3 * b0 + 3 * (1 - t) ** 2 * t * b1 + 3 * (1 - t) * t ** 2 * b2
               + t ** 3 * b3)
        if np.any(pts[:-1, 0] <= 0.0):
            raise ValueError("the cap reaches the axis before its tip")
        cap = [(float(a), float(b)) for a, b in pts]
    cap[-1] = (0.0, float(zk + sgn * h))
    kept = [(float(a), float(b)) for a, b in zip(r[k:], z[k:])]
    chain = cap[::-1] + kept
    if _crossings(np.asarray(chain)):
        raise ValueError("the trimmed chain crosses itself")
    old = np.column_stack([r[:k + 1], z[:k + 1]])  # tip ... cut node
    drop = np.vstack([old, np.asarray(cap), old[:1]])
    if _crossings(drop):
        raise ValueError("the cap crosses the removed drop's surface")
    return TrimPlan(chain=chain, cap=cap, drop=drop, drop_volume=revolved_volume(drop),
                    splice=(rk, zk), cap_height=float(h), removed_nodes=k,
                    z_tip_old=float(z[0]), z_tip_new=float(zk + sgn * h), cap_rule=rule,
                    cap_width=rk, cut_index=k)


# ----------------------------------------------------------------------------- opening


@dataclass(frozen=True)
class OpeningPlan:
    chain: list  # the opened chain, (r, z) points in the original order
    lobe: np.ndarray  # closed polygon of the removed liquid lobe, (n, 2)
    volume: float  # exact revolved volume of the lobe polygon
    gap: float  # distance between the two faces at the cut
    inradius: float  # radius of the largest disc inside the lobe
    removed: int  # nodes removed
    i0: int
    j0: int
    bridge: np.ndarray | None = None  # the new points closing the cut, from i0 to j0, (m, 2)
    surface: np.ndarray | None = None  # the old surface bounding the lobe, nodes i0..j0, (n, 2)


class LobeCrossing(ValueError):
    """An opening refused because its lobe's polygon crosses itself; ``plan`` is the refused
    plan, kept for the record of what it would have removed."""

    def __init__(self, message: str, plan: OpeningPlan):
        super().__init__(message)
        self.plan = plan


def plan_opening(r, z, i: int, j: int, trim: float | None = None) -> OpeningPlan:
    """Open the liquid tongue between nodes ``i < j`` of one chain, whose faces are closest there.

    Nodes within ``trim`` of the midpoint of the pair (by default the gap plus two local node
    spacings) and everything between them along the chain are removed, and the kept ends are joined
    by the tangent cubic bridge of :func:`~gravity_collapse.selfcontact.plan_merge`, which here
    turns back across the tongue as a rounded rim. The removed loop is the lobe of the tongue
    beyond the cut. Raises ``ValueError`` as :func:`~gravity_collapse.selfcontact.plan_merge`
    does, and :class:`LobeCrossing` when the lobe's polygon (the removed surface closed by the
    bridge) crosses itself: the bridge then runs partly outside the tongue, and the gas it encloses
    would become liquid."""
    P = np.column_stack([np.asarray(r, float), np.asarray(z, float)])
    gap = float(np.hypot(*(P[i] - P[j])))
    if trim is None:
        h = 0.5 * (local_spacing(P[:, 0], P[:, 1], i) + local_spacing(P[:, 0], P[:, 1], j))
        trim = gap + 2.0 * h
    plan = plan_merge(P[:, 0], P[:, 1], i, j, trim=trim)
    nb = len(plan.chain) - (plan.i0 + 1) - (len(P) - plan.j0)
    bridge = np.asarray(plan.chain[plan.i0 + 1:plan.i0 + 1 + nb], dtype=float).reshape(-1, 2)
    out = OpeningPlan(chain=plan.chain, lobe=plan.loop, volume=revolved_volume(plan.loop), gap=gap,
                      inradius=inscribed_radius(plan.loop), removed=plan.removed, i0=plan.i0,
                      j0=plan.j0, bridge=bridge, surface=P[plan.i0:plan.j0 + 1].copy())
    crossings = _crossings(plan.loop)
    if crossings:
        raise LobeCrossing(f"the lobe crosses itself ({len(crossings)} crossing segment pairs "
                           "found): its bridge runs through gas", out)
    return out
