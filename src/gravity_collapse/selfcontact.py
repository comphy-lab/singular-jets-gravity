"""Self-contact of the free surface: folds that are closing, and polylines that cross themselves.

A **fold** is a pair of nodes of one chain that are close in space but far apart along the curve:
distance ``D`` with ``ratio * D`` smaller than their arclength separation. Near the axis after the
cut this is, for example, the rim of a retracting cap closing onto the collapsing cavity wall, which
would trap a ring of gas. The driver does not change the topology there; it stops before the fold
closes, at a gap measured in local element lengths.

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
                float(0.5 * (P[i, 1] + P[j, 1])), float(abs(s[i] - s[j])))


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
