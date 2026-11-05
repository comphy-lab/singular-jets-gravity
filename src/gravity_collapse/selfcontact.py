"""Self-contact of the free surface: folds that are closing, and polylines that cross themselves.

A **fold** is a pair of nodes of one chain that are close in space but far apart along the curve:
distance ``D`` with ``ratio * D`` smaller than their arclength separation. Near the axis after the
cut this is, for example, the collapsing cavity wall closing onto the flank of a young jet, which
traps a ring of gas. :func:`plan_merge` joins the two sides of such a fold and removes the trapped
gas, as the cut does for the gas thread at pinch-off.

A rebuilt geometry whose spline control polygon crosses itself cannot be meshed (the mesh generator
otherwise retries indefinitely); :func:`check_simple` refuses it with its location.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


class InterfaceSelfIntersection(RuntimeError):
    """The free-surface polyline crosses itself."""


@dataclass(frozen=True)
class Fold:
    score: float  # gap divided by the local element length sum; inf without a fold
    gap: float
    r: float
    z: float
    arc: float
    i: int = -1  # the two nodes of the pair, i < j
    j: int = -1


NO_FOLD = Fold(math.inf, math.nan, math.nan, math.nan, math.nan)


def fold_gap(r, z, r_max: float, ratio: float = 4.0, search_elements: float = 6.0) -> Fold:
    """The closing fold among nodes with ``r <= r_max`` whose gap is smallest in element lengths.

    Each node searches ``search_elements`` times its local spacing (the node spacing of the
    quadratic elements, so half an element). The score of a pair is ``D / (spacing_i + spacing_j)``,
    i.e. the gap in element lengths.
    """
    P = np.column_stack([np.asarray(r, float), np.asarray(z, float)])
    if len(P) < 5:
        return NO_FOLD
    ds = np.hypot(*np.diff(P, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(ds)])
    spacing = np.empty(len(P))
    spacing[0], spacing[-1] = ds[0], ds[-1]
    spacing[1:-1] = 0.5 * (ds[:-1] + ds[1:])
    sel = np.flatnonzero(P[:, 0] <= r_max)
    if len(sel) < 5:
        return NO_FOLD
    tree = cKDTree(P[sel])
    best, pair = math.inf, None
    for start in range(0, len(sel), 256):
        nodes = sel[start:start + 256]
        neigh = tree.query_ball_point(P[nodes], search_elements * spacing[nodes])
        i = np.repeat(nodes, [len(n) for n in neigh])
        if not len(i):
            continue
        j = sel[np.concatenate(neigh).astype(int)]
        # search radii differ between nodes, so a pair may be found from either end only:
        # keep it from both and order it, so the result does not depend on chain orientation
        keep = i != j
        i, j = np.minimum(i[keep], j[keep]), np.maximum(i[keep], j[keep])
        D = np.hypot(*(P[i] - P[j]).T)
        A = np.abs(s[i] - s[j])
        fold = ratio * D < A
        if not fold.any():
            continue
        score = D / (spacing[i] + spacing[j])
        k = np.flatnonzero(fold)[np.argmin(score[fold])]
        if score[k] < best:
            best, pair = float(score[k]), (int(i[k]), int(j[k]))
    if pair is None:
        return NO_FOLD
    i, j = pair
    return Fold(best, float(np.hypot(*(P[i] - P[j]))), float(0.5 * (P[i, 0] + P[j, 0])),
                float(0.5 * (P[i, 1] + P[j, 1])), float(abs(s[i] - s[j])), int(i), int(j))


@dataclass(frozen=True)
class MergePlan:
    chain: list  # the joined chain, (r, z) points in the original order
    gas_volume: float  # revolved volume of the removed loop (the trapped gas)
    removed: int  # nodes removed
    i0: int  # last node kept before the bridge
    j0: int  # first node kept after it
    loop: np.ndarray | None = None  # closed polygon of the trapped gas, (n, 2)


def interior_points(loop: np.ndarray, count: int = 5, grid: int = 40) -> np.ndarray:
    """Up to ``count`` points strictly inside the closed polygon, farthest from its edges first."""
    lo, hi = loop.min(axis=0), loop.max(axis=0)
    X, Y = np.meshgrid(np.linspace(lo[0], hi[0], grid), np.linspace(lo[1], hi[1], grid))
    pts = np.column_stack([X.ravel(), Y.ravel()])
    pts = pts[inside_loop(loop, pts)]
    if not len(pts):
        return pts
    a, b = loop[:-1], loop[1:]
    ab = b - a
    L2 = np.maximum(np.sum(ab**2, axis=1), 1e-300)
    t = np.clip(np.einsum("pk,ek->pe", pts, ab) - np.sum(a * ab, axis=1), 0, None) / L2
    t = np.clip(t, 0, 1)
    d = np.hypot(pts[:, None, 0] - (a[None, :, 0] + t * ab[None, :, 0]),
                 pts[:, None, 1] - (a[None, :, 1] + t * ab[None, :, 1])).min(axis=1)
    return pts[np.argsort(-d)[:count]]


def inside_loop(loop: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Points strictly inside the closed polygon ``loop`` (even-odd rule)."""
    pts = np.asarray(pts, float)
    out = np.zeros(len(pts), dtype=bool)
    if loop is None or len(loop) < 4 or not len(pts):
        return out
    lo, hi = loop.min(axis=0), loop.max(axis=0)
    cand = np.flatnonzero(np.all((pts > lo) & (pts < hi), axis=1))
    if not len(cand):
        return out
    x, y = pts[cand, 0][:, None], pts[cand, 1][:, None]
    x0, y0 = loop[:-1, 0][None, :], loop[:-1, 1][None, :]
    x1, y1 = loop[1:, 0][None, :], loop[1:, 1][None, :]
    straddle = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    crossings = np.sum(straddle & (x < xc), axis=1)
    out[cand] = crossings % 2 == 1
    return out


def plan_merge(r, z, i: int, j: int, trim: float | None = None) -> MergePlan:
    """Join the two sides of a closing fold between nodes ``i < j`` of one chain.

    The nodes within ``trim`` of the contact (by default twice the gap plus eight local node
    spacings) on both sides, and everything between them along the chain, are removed. The kept
    ends are joined by a cubic Hermite bridge, at the local node spacing, tangent to the chain at
    both ends: a smooth concave fillet across the corner where the two sides met, like the
    meniscus bridge that forms when two liquid bodies coalesce. The removed loop is the gas trapped
    by the fold; its revolved volume is returned. Raises ``ValueError`` when the trimmed ends reach
    the chain ends or the joined chain crosses itself.
    """
    P = np.column_stack([np.asarray(r, float), np.asarray(z, float)])
    n = len(P)
    if not 0 < i < j < n - 1:
        raise ValueError("the fold nodes must be interior and ordered")
    ds = np.hypot(*np.diff(P, axis=0).T)
    h = float(np.median(np.concatenate([ds[max(0, i - 3):i + 3], ds[max(0, j - 3):j + 3]])))
    mid = 0.5 * (P[i] + P[j])
    gap = float(np.hypot(*(P[i] - P[j])))
    if trim is None:
        trim = 2.0 * gap + 8.0 * h
    i0 = i
    while i0 > 0 and np.hypot(*(P[i0] - mid)) < trim:
        i0 -= 1
    j0 = j
    while j0 < n - 1 and np.hypot(*(P[j0] - mid)) < trim:
        j0 += 1
    if i0 == 0 or j0 == n - 1:
        raise ValueError("the fold reaches the end of its chain")
    span = float(np.hypot(*(P[j0] - P[i0])))
    t0 = P[i0] - P[i0 - 1]
    t1 = P[j0 + 1] - P[j0]
    t0 = t0 / max(np.hypot(*t0), 1e-300)
    t1 = t1 / max(np.hypot(*t1), 1e-300)
    # tangent length: the span for a straight continuation, twice the span for a U-turn (the
    # cubic that best follows a half circle)
    turn = math.acos(float(np.clip(np.dot(t0, t1), -1.0, 1.0)))
    t0, t1 = t0 * span * (1 + turn / math.pi), t1 * span * (1 + turn / math.pi)
    k = max(16, int(math.ceil(1.6 * span / h)))  # a U-turn bridge is ~1.6 spans long
    bridge = []
    for t in np.linspace(0, 1, k + 1)[1:-1]:
        h00, h10 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t
        h01, h11 = -2 * t**3 + 3 * t**2, t**3 - t**2
        bridge.append(tuple(map(float, h00 * P[i0] + h10 * t0 + h01 * P[j0] + h11 * t1)))
    chain = ([tuple(map(float, p)) for p in P[:i0 + 1]] + bridge
             + [tuple(map(float, p)) for p in P[j0:]])
    loop = np.vstack([P[i0:j0 + 1], np.asarray(bridge[::-1]).reshape(-1, 2), P[i0:i0 + 1]])
    vol = abs(float(np.sum(math.pi * 0.5 * (loop[1:, 0] ** 2 + loop[:-1, 0] ** 2)
                           * np.diff(loop[:, 1]))))
    if _crossings(np.asarray(chain)):
        raise ValueError("the joined chain crosses itself")
    return MergePlan(chain=chain, gas_volume=vol, removed=int(j0 - i0 - 1), i0=int(i0), j0=int(j0),
                     loop=loop)


def _cross(u, v) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def _crossings(P: np.ndarray, limit: int = 4) -> list[tuple[int, int]]:
    """Pairs of non-adjacent segments of the polyline ``P`` that intersect."""
    a, b = P[:-1], P[1:]
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    out = []
    n = len(a)
    for k in range(n):
        cand = np.flatnonzero((lo[k + 2:, 0] <= hi[k, 0]) & (hi[k + 2:, 0] >= lo[k, 0])
                              & (lo[k + 2:, 1] <= hi[k, 1]) & (hi[k + 2:, 1] >= lo[k, 1])) + k + 2
        if k == 0:
            cand = cand[cand != n - 1] if np.allclose(P[0], P[-1]) else cand
        for m in cand:
            p, q, x, y = a[k], b[k], a[m], b[m]
            d1 = _cross(q - p, x - p)
            d2 = _cross(q - p, y - p)
            d3 = _cross(y - x, p - x)
            d4 = _cross(y - x, q - x)
            if d1 * d2 < 0 and d3 * d4 < 0:
                out.append((k, int(m)))
                if len(out) >= limit:
                    return out
    return out


def _pair_crossings(A: np.ndarray, B: np.ndarray, limit: int = 4) -> list[tuple[int, int]]:
    """Pairs (segment of A, segment of B) that intersect."""
    a0, a1, b0, b1 = A[:-1], A[1:], B[:-1], B[1:]
    alo, ahi = np.minimum(a0, a1), np.maximum(a0, a1)
    blo, bhi = np.minimum(b0, b1), np.maximum(b0, b1)
    out = []
    for k in range(len(a0)):
        cand = np.flatnonzero((blo[:, 0] <= ahi[k, 0]) & (bhi[:, 0] >= alo[k, 0])
                              & (blo[:, 1] <= ahi[k, 1]) & (bhi[:, 1] >= alo[k, 1]))
        for m in cand:
            p, q, x, y = a0[k], a1[k], b0[m], b1[m]
            if (_cross(q - p, x - p) * _cross(q - p, y - p) < 0
                    and _cross(y - x, p - x) * _cross(y - x, q - x) < 0):
                out.append((k, int(m)))
                if len(out) >= limit:
                    return out
    return out


def check_simple(chains) -> None:
    """Refuse chains that cross themselves or each other, naming the location."""
    polys = [np.asarray(c, float) for c in chains]
    for idx, P in enumerate(polys):
        bad = _crossings(P)
        if bad:
            k = bad[0][0]
            raise InterfaceSelfIntersection(
                f"free-surface chain {idx} crosses itself near r={P[k, 0]:.6g}, z={P[k, 1]:.6g}")
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            bad = _pair_crossings(polys[i], polys[j])
            if bad:
                k = bad[0][0]
                P = polys[i]
                raise InterfaceSelfIntersection(
                    f"free-surface chains {i} and {j} cross near r={P[k, 0]:.6g}, z={P[k, 1]:.6g}")
