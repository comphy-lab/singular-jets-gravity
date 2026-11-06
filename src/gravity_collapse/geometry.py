"""Geometry of the collapsing disk cavity and of its jets, from ordered free-surface polylines.

Coordinates are ``(r, z)`` in units of the disk radius ``R0``, with ``z`` pointing upwards and the
undisturbed free surface at ``z = 0``. Nothing assumes that ``z`` is a function of ``r`` or the
reverse.

Before pinch-off the free surface is one chain from the disk edge ``(1, z_d)`` to the container
wall. After pinch-off it is two chains: the *lower* chain from the disk edge to the tip of the
downward jet on the axis, and the *upper* chain from the tip of the upward jet on the axis to the
wall.

Definitions, chosen to match those used for other CoMPhy singular-jet calculations:

* **Neck**: the narrowest interior local minimum of ``r`` along the pre-pinch chain, refined by a
  parabola through the neighbouring nodes. ``r_n`` is its radius and ``z_n`` its height. The
  axial radius of curvature ``R_z`` is that of a quartic fit of ``r(z)`` over the contiguous nodes
  with ``r <= curvature_window r_n``, at its minimum, and ``z_fit`` is the height of that minimum:
  a neck height that does not move with the node nearest to the minimum.
* **Jet base** (upper chain): the lowest point of the chain within ``r_search`` of the axis. ``r_j``
  is its radius and ``z_b`` its height. While the tip on the axis is the lowest point, no jet
  stands and ``r_j = 0``; the jet is born once the tip stands above the base by ``rise_tol``. The
  downward jet of the lower chain uses the highest point instead.
* **Jet-base flux** ``Q_j = 2 pi int_0^{r_j} u_z(r, z_b) r dr`` through the horizontal disc at the
  base; the mean jet speed is ``V_j = Q_j/(pi r_j^2)``.
* **Weber numbers** use the inertial scales: ``We_n = We (dr_n/dt)^2 r_n`` and
  ``We_j = We V_j^2 r_j``, with ``We = rho V0^2 R0/gamma``. Without surface tension the
  scale-free products ``(dr_n/dt)^2 r_n`` and ``V_j^2 r_j`` are reported instead.

The cut (:func:`plan_cut`) replaces the neck nodes narrower than the cut radius by two
quarter-ellipse caps that meet the axis at right angles. It removes the thin gas thread, which
becomes liquid, and leaves the two tips on the axis.

**Cavity-wall flux** (:func:`cavity_wall_flux`): along the pre-pinch cavity wall, the product
``q_u = -r u_r`` of the radius and the radial velocity of the surface, and ``q_t = -R dR/dt`` with
``dR/dt`` the rate of change of the cavity radius at fixed height. ``q_t`` is the input of the
jet-base model of Gekle et al. (2009, Phys. Rev. Lett. 102, 034502); the two agree where the wall is
vertical.

**Gas flux before pinch-off** (:func:`cavity_flux`): the gas in the cavity is taken as
incompressible and one-dimensional. With no flow through the disk and the cavity wall, the upward
volume flux through the horizontal section at height ``z`` is

    Q(z) = -pi r_0^2 V + 2 pi int_0^s r (u_z dr - u_r dz)

along the wall from the disk edge (radius ``r_0``, moving down at ``V``) to the point at height
``z``: the second term is the volume the wall below ``z`` displaces into the gas
(``u . n_l dA`` with ``n_l`` the normal out of the liquid). Its mean speed is ``u = Q/(pi r^2)``;
the stagnation height is where ``Q`` changes sign below the neck.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Chain:
    """One free-surface polyline with nodal velocities, in a fixed orientation."""

    r: np.ndarray
    z: np.ndarray
    ur: np.ndarray
    uz: np.ndarray

    def __post_init__(self):
        self.r = np.asarray(self.r, dtype=float)
        self.z = np.asarray(self.z, dtype=float)
        self.ur = np.asarray(self.ur, dtype=float)
        self.uz = np.asarray(self.uz, dtype=float)
        n = len(self.r)
        if not (len(self.z) == len(self.ur) == len(self.uz) == n):
            raise ValueError("chain arrays must have equal length")

    def reversed(self) -> "Chain":
        return Chain(self.r[::-1], self.z[::-1], self.ur[::-1], self.uz[::-1])

    @property
    def arclength(self) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(self.r), np.diff(self.z)))])

    def __len__(self) -> int:
        return len(self.r)


# ----------------------------------------------------------------------------- pre-pinch neck


@dataclass
class Neck:
    r_n: float
    z_n: float
    index: int
    ur_n: float  # radial velocity of the surface at the neck (negative while it closes)
    uz_n: float
    R_z: float  # axial radius of curvature at the neck; NaN when the fit is not possible
    z_fit: float = float("nan")  # height of the minimum of the fit of R_z; NaN without one


def _parabola_vertex(s: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """Vertex ``(s*, y*)`` of the parabola through three points, or None when it opens downwards."""
    c = np.polyfit(s - s[1], y, 2)
    if c[0] <= 0:
        return None
    ds = float(np.clip(-c[1] / (2 * c[0]), s[0] - s[1], s[2] - s[1]))
    return ds, float(np.polyval(c, ds))


def find_neck(chain: Chain, skip: int = 2, r_max: float = 0.95,
              curvature_window: float = 3.0) -> Neck | None:
    """The narrowest interior local minimum of ``r`` along the chain, or None.

    Minima within ``skip`` nodes of either end, or wider than ``r_max``, are ignored so that the
    disk edge (``r = 1``) never counts as a neck.
    """
    r, z = chain.r, chain.z
    best = None
    for i in range(max(1, skip), len(r) - max(1, skip)):
        if r[i] < r[i - 1] and r[i] <= r[i + 1] and r[i] < r_max:
            if best is None or r[i] < r[best]:
                best = i
    if best is None:
        return None
    i = best
    s = chain.arclength[i - 1:i + 2]
    vr = _parabola_vertex(s, r[i - 1:i + 2])
    if vr is None:
        ds, r_n = 0.0, float(r[i])
    else:
        ds, r_n = vr
    cz = np.polyfit(s - s[1], z[i - 1:i + 2], 2)
    z_n = float(np.polyval(cz, ds))
    step = (s[2] - s[1]) if ds >= 0 else (s[1] - s[0])  # spacing to the neighbour on that side
    w = float(np.clip(ds / max(step, 1e-300), -1, 1))
    j = i + 1 if w >= 0 else i - 1
    frac = abs(w)
    ur_n = float((1 - frac) * chain.ur[i] + frac * chain.ur[j])
    uz_n = float((1 - frac) * chain.uz[i] + frac * chain.uz[j])

    R_z, z_fit = _axial_fit(r, z, i, z_n, curvature_window * r_n)
    return Neck(r_n=r_n, z_n=z_n, index=i, ur_n=ur_n, uz_n=uz_n, R_z=R_z, z_fit=z_fit)


def _axial_curvature_radius(r: np.ndarray, z: np.ndarray, i: int, z_n: float,
                            r_max: float) -> float:
    """Radius of curvature of ``r(z)`` at the neck (:func:`_axial_fit`)."""
    return _axial_fit(r, z, i, z_n, r_max)[0]


def _axial_fit(r: np.ndarray, z: np.ndarray, i: int, z_n: float,
               r_max: float) -> tuple[float, float]:
    """``(R_z, z_fit)``: radius of curvature of ``r(z)`` at the neck and the height of the fitted
    minimum, from a fit over every contiguous node around node ``i`` with ``r <= r_max``: a quartic
    about ``z_n`` (a quadratic with fewer than seven nodes), evaluated at its lowest stationary
    point within the window. A node that is not monotone in ``r`` does not end the window. ``R_z``
    is NaN when fewer than five nodes are available or the fit is not convex there; ``z_fit`` is
    NaN when fewer than five nodes are available or the fit has no stationary point in the
    window."""
    nan = float("nan")
    lo, hi = i, i
    while lo > 0 and r[lo - 1] <= r_max:
        lo -= 1
    while hi < len(r) - 1 and r[hi + 1] <= r_max:
        hi += 1
    count = hi - lo + 1
    if count < 5:
        return nan, nan
    dz = z[lo:hi + 1] - z_n
    scale = float(np.max(np.abs(dz)))
    if not scale > 0:
        return nan, nan
    x = dz / scale
    c = np.polyfit(x, r[lo:hi + 1], 4 if count >= 7 else 2)
    roots = np.roots(np.polyder(c))
    roots = roots[np.isreal(roots)].real
    roots = roots[np.abs(roots) <= 1.0]
    x0 = float(roots[np.argmin(np.polyval(c, roots))]) if len(roots) else 0.0
    z_fit = float(z_n + x0 * scale) if len(roots) else nan
    curv = float(np.polyval(np.polyder(c, 2), x0)) / scale**2
    return (1.0 / curv if curv > 0 else nan), z_fit


# ----------------------------------------------------------------------------- post-pinch jets


@dataclass
class JetBase:
    r_j: float
    z_b: float
    index: int
    jet_born: bool
    z_tip: float
    uz_tip: float


def _refine_extremum(chain: Chain, i: int, sign: float) -> tuple[float, float]:
    """``(r, z)`` at the extremum of ``sign*z`` near node ``i`` (minimum for ``sign = +1``)."""
    if i <= 0 or i >= len(chain) - 1:
        return float(chain.r[i]), float(chain.z[i])
    s = chain.arclength[i - 1:i + 2]
    v = _parabola_vertex(s, sign * chain.z[i - 1:i + 2])
    if v is None:
        return float(chain.r[i]), float(chain.z[i])
    ds, zz = v
    cr = np.polyfit(s - s[1], chain.r[i - 1:i + 2], 2)
    return float(np.polyval(cr, ds)), float(sign * zz)


def jet_base(chain: Chain, r_search: float, rise_tol: float, upward: bool = True) -> JetBase:
    """Base of the jet on a chain ordered from its tip on the axis outwards.

    For the upward jet (``upward``) the base is the lowest node within ``r_search`` of the axis;
    for the downward jet the highest.
    """
    sign = 1.0 if upward else -1.0
    idx = np.nonzero(chain.r <= r_search)[0]
    if len(idx) == 0:
        idx = np.array([0])
    i = int(idx[np.argmin(sign * chain.z[idx])])
    r_b, z_b = _refine_extremum(chain, i, sign)
    born = i > 0 and sign * (chain.z[0] - z_b) > rise_tol
    if not born:
        r_b = 0.0 if i == 0 else r_b
    return JetBase(r_j=float(r_b), z_b=float(z_b), index=i, jet_born=bool(born),
                   z_tip=float(chain.z[0]), uz_tip=float(chain.uz[0]))


def tip_curvature_radius(chain: Chain, nodes: int = 6) -> float:
    """Radius of curvature of the chain at its first node, which lies on the axis.

    From ``z = c0 + c1 r^2 + c2 r^4`` through the nearest nodes before ``r`` first turns back;
    NaN with fewer than three such nodes.
    """
    dr = np.diff(chain.r)
    stop = int(np.argmax(dr <= 0)) + 1 if np.any(dr <= 0) else len(chain.r)
    m = min(nodes, stop)
    if m < 3:
        return float("nan")
    r2 = chain.r[:m] ** 2
    cols = [np.ones(m), r2] + ([r2**2] if m >= 4 else [])
    coef, *_ = np.linalg.lstsq(np.column_stack(cols), chain.z[:m], rcond=None)
    curv = abs(2.0 * coef[1])
    return float(1.0 / curv) if curv > 0 else float("inf")


@dataclass(frozen=True)
class JetNeck:
    """The narrowest neck of a jet, on a chain ordered from the tip (node 0) outwards."""

    index: int  # the neck node
    r_neck: float
    z_neck: float
    r_head: float  # the widest radius between the neck and the tip
    head_index: int


def find_jet_neck(chain: Chain, base_index: int, head_ratio: float = 3.0) -> JetNeck | None:
    """The narrowest neck on the jet between its tip (node 0) and its base, or None.

    A neck is a local minimum of ``r`` and counts only when the head between it and the tip is at
    least ``head_ratio`` times wider, which separates a drop about to detach from the taper of a
    young jet. A node at or across the axis next to the tip (``r <= 0``) is not a neck.
    """
    if base_index < 6:
        return None
    r = chain.r[:base_index + 1]
    best = None
    for i in range(2, len(r) - 2):
        if r[i] > 0 and r[i] < r[i - 1] and r[i] <= r[i + 1]:
            h = int(np.argmax(r[:i]))
            head = float(r[h])
            if head > 0 and head >= head_ratio * r[i] and (best is None or r[i] < best.r_neck):
                best = JetNeck(index=i, r_neck=float(r[i]), z_neck=float(chain.z[i]),
                               r_head=head, head_index=h)
    return best


def jet_neck(chain: Chain, base_index: int, head_ratio: float = 3.0) -> tuple[float, float] | None:
    """``(r_neck, r_head)`` of :func:`find_jet_neck`, or None."""
    jn = find_jet_neck(chain, base_index, head_ratio)
    return None if jn is None else (jn.r_neck, jn.r_head)


def cavity_wall_flux(chain: Chain, dz_min: float = 0.1) -> dict:
    """The cavity wall of a pre-pinch chain (disk edge to wall) and its radial flux.

    The wall runs from the disk edge while ``z < 0`` (below the undisturbed surface). Returns lists
    ``r``, ``z``, ``u_r``, ``u_z``, ``q_u = -r u_r`` and ``q_t = -r (u_r - u_z dr/dz)``: ``q_t`` is
    ``-R dR/dt`` at fixed height, from the kinematic condition, with the wall slope ``dr/dz`` from
    the arclength derivatives; it is NaN where the wall is within ``asin(dz_min)`` of horizontal.
    """
    above = np.flatnonzero(chain.z >= 0.0)
    stop = int(above[0]) if len(above) else len(chain)
    r, z = chain.r[:stop], chain.z[:stop]
    ur, uz = chain.ur[:stop], chain.uz[:stop]
    q_u = -r * ur
    q_t = np.full(len(r), np.nan)
    if len(r) >= 3:
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(r), np.diff(z)))])
        if np.all(np.diff(s) > 0):
            drds, dzds = np.gradient(r, s), np.gradient(z, s)
            ok = np.abs(dzds) > dz_min
            q_t[ok] = -r[ok] * (ur[ok] - uz[ok] * drds[ok] / dzds[ok])
    def as_list(a):
        return [float(x) if math.isfinite(x) else None for x in a]

    return {"r": as_list(r), "z": as_list(z), "u_r": as_list(ur), "u_z": as_list(uz),
            "q_u": as_list(q_u), "q_t": as_list(q_t)}


def gauss_disc_points(r_j: float, n: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Radii and weights for ``2 pi int_0^{r_j} f(r) r dr`` by Gauss-Legendre in ``r``."""
    x, w = np.polynomial.legendre.leggauss(n)
    rr = 0.5 * r_j * (x + 1.0)
    return rr, 2.0 * math.pi * 0.5 * r_j * w * rr


def local_slope(x: np.ndarray, y: np.ndarray, fac: float = 1.5, npts: int = 25,
                min_points: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares slope of ``ln y`` against ``ln x`` in windows ``[c/sqrt(fac), c sqrt(fac)]``.

    Returns the window centres and slopes (NaN where a window holds fewer than ``min_points``).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[ok], y[ok]
    if len(x) < min_points or x.max() / x.min() < fac:
        return np.array([]), np.array([])
    lx, ly = np.log(x), np.log(y)
    g = np.geomspace(x.min() * math.sqrt(fac), x.max() / math.sqrt(fac), npts)
    out = []
    for c in g:
        w = (x >= c / math.sqrt(fac)) & (x <= c * math.sqrt(fac))
        out.append(np.polyfit(lx[w], ly[w], 1)[0] if w.sum() >= min_points else np.nan)
    return g, np.array(out)


def alpha_from_weber_slope(s: np.ndarray) -> np.ndarray:
    """Local exponent ``alpha`` of ``r ~ tau^alpha`` from ``s = dln We/dln r``.

    With ``r ~ tau^alpha`` and a speed ``~ r/tau``, ``We ~ r^3/tau^2 ~ r^(3 - 2/alpha)``, so
    ``alpha = 2/(3 - s)``: ``s = 0`` is ``alpha = 2/3`` and ``s = -1`` is ``alpha = 1/2``.
    """
    s = np.asarray(s, dtype=float)
    return 2.0 / (3.0 - s)


# ----------------------------------------------------------------------------- the cut


@dataclass
class CutPlan:
    """Interface chains after a cut, ordered like the pre-pinch chain (disk edge first)."""

    lower: list[tuple[float, float]]  # from the disk edge to the downward tip on the axis
    upper: list[tuple[float, float]]  # from the upward tip on the axis to the wall
    z_lower_tip: float
    z_upper_tip: float
    r_splice_lower: float
    r_splice_upper: float
    removed_nodes: int
    gas_volume_removed: float  # revolved gas volume between the removed neck and the caps
    # removed neck (r, z), splice to splice
    neck: tuple[tuple[float, ...], tuple[float, ...]] = ((), ())


def axis_taper(r: np.ndarray, z: np.ndarray, neck_r, neck_z) -> np.ndarray:
    """Factor ``r / r_old(z)`` for points inside the removed neck (the former gas thread between
    the splice heights), 1 elsewhere.

    Multiplying the radial velocity transferred into the former gas thread by this factor makes
    it vanish on the axis like the stagnation-point flow that replaces the closing neck
    (``u_r`` proportional to ``r``), and leaves it unchanged at the old wall.
    """
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    nr = np.asarray(neck_r, dtype=float)
    nz = np.asarray(neck_z, dtype=float)
    out = np.ones_like(r)
    if len(nr) < 2:
        return out
    order = np.argsort(nz)
    inside = (z > nz.min()) & (z < nz.max())
    r_old = np.interp(z, nz[order], nr[order])
    sel = inside & (r < r_old) & (r_old > 0)
    out[sel] = r[sel] / r_old[sel]
    return out


def _cap(r0: float, z0: float, height: float, n: int, upward: bool) -> list[tuple[float, float]]:
    """Cap from the splice ``(r0, z0)`` to the axis, vertical at the splice and meeting the axis at
    right angles: ``n`` points of a quarter ellipse of width ``r0 (1 - 1/n)`` and height
    ``height``, horizontal at its top, followed by a flat top ``r0/n`` wide on the axis (the last
    point). The free surface is a spline through these points, whose tangent at the axis follows
    the last chord: without the flat top that chord, from the axis to the next point of the
    ellipse, would be inclined and the new surface would meet the axis as a cone."""
    flat = r0 / max(int(n), 1)
    th = np.linspace(0.0, 0.5 * math.pi, n + 1)[1:]
    sgn = 1.0 if upward else -1.0
    cap = [(float(flat + (r0 - flat) * math.cos(t)), float(z0 + sgn * height * math.sin(t)))
           for t in th]
    cap.append((0.0, float(z0 + sgn * height)))
    return cap


def cap_point_count(width: float, height: float, spacing: float | None,
                    minimum: int = 8, maximum: int = 64) -> int:
    """Points of a cap ``width`` wide and ``height`` high with about ``spacing`` between them (the
    rule of the trim caps, :func:`~gravity_collapse.liquidevents.plan_trim`), at least ``minimum``
    and at most ``maximum``; ``minimum`` without a spacing."""
    if spacing is None or not spacing > 0:
        return int(minimum)
    return int(np.clip(math.ceil(1.6 * max(width, height) / spacing), minimum, maximum))


def _revolved_volume_between(r: np.ndarray, z: np.ndarray) -> float:
    """``pi int r^2 dz`` along a polyline (signed by the direction of ``z``)."""
    return float(np.sum(math.pi * 0.5 * (r[1:] ** 2 + r[:-1] ** 2) * np.diff(z)))


def plan_cut(r: np.ndarray, z: np.ndarray, neck_index: int, r_cut: float,
             cap_points: int = 8, spacing: float | None = None) -> CutPlan:
    """Split the pre-pinch chain at its neck where it is narrower than ``r_cut``.

    ``r``, ``z`` run from the disk edge to the wall. The splice nodes are the nearest nodes on each
    side of the neck with ``r >= r_cut``; the nodes between them are removed and replaced by caps
    whose height is the splice radius, reduced when the two caps would otherwise come closer than
    half a splice radius. Each cap (:func:`_cap`) is vertical at its splice and meets the axis at
    right angles; it has ``cap_points`` points, or with ``spacing`` about that many between them
    (:func:`cap_point_count`, at least ``cap_points``). The removed gas is the revolved volume of
    the removed neck less that of the caps' polylines. The removed neck is returned with the plan,
    for the velocity taper in the former gas thread.
    """
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    n = len(r)
    if not (0 < neck_index < n - 1):
        raise ValueError("the neck must be an interior node")
    if r[neck_index] >= r_cut:
        raise ValueError("the neck is not narrower than the cut radius")
    lo = neck_index
    while lo > 0 and r[lo] < r_cut:
        lo -= 1
    hi = neck_index
    while hi < n - 1 and r[hi] < r_cut:
        hi += 1
    if r[lo] < r_cut or r[hi] < r_cut or lo == 0 or hi == n - 1:
        raise ValueError("no splice node on one side of the neck")
    r_lo, z_lo, r_hi, z_hi = r[lo], z[lo], r[hi], z[hi]
    gap = z_hi - z_lo
    if gap <= 0:
        raise ValueError("the splice nodes are not ordered upwards across the neck")
    h_lo, h_hi = r_lo, r_hi
    spare = gap - (h_lo + h_hi)
    min_gap = 0.25 * (r_lo + r_hi)
    if spare < min_gap:
        scale = max(gap - min_gap, 0.2 * gap) / (h_lo + h_hi)
        h_lo, h_hi = h_lo * scale, h_hi * scale
    lower_cap = _cap(r_lo, z_lo, h_lo, cap_point_count(r_lo, h_lo, spacing, cap_points),
                     upward=True)
    upper_cap = _cap(r_hi, z_hi, h_hi, cap_point_count(r_hi, h_hi, spacing, cap_points),
                     upward=False)
    lower = [(float(a), float(b)) for a, b in zip(r[:lo + 1], z[:lo + 1])] + lower_cap
    upper = upper_cap[::-1] + [(float(a), float(b)) for a, b in zip(r[hi:], z[hi:])]
    lower[-1] = (0.0, lower[-1][1])
    upper[0] = (0.0, upper[0][1])
    # gas between the removed neck and the caps: the neck's revolved volume minus the caps', each
    # the solid of revolution between its polyline (from the splice) and the splice height
    neck_vol = _revolved_volume_between(r[lo:hi + 1], z[lo:hi + 1])
    caps = sum(abs(_revolved_volume_between(*np.asarray([(r0, z0)] + cap, dtype=float).T))
               for r0, z0, cap in ((r_lo, z_lo, lower_cap), (r_hi, z_hi, upper_cap)))
    gas = neck_vol - caps
    return CutPlan(lower=lower, upper=upper, z_lower_tip=float(lower[-1][1]),
                   z_upper_tip=float(upper[0][1]), r_splice_lower=float(r_lo),
                   r_splice_upper=float(r_hi), removed_nodes=int(hi - lo - 1),
                   gas_volume_removed=float(gas),
                   neck=(tuple(float(x) for x in r[lo:hi + 1]),
                         tuple(float(x) for x in z[lo:hi + 1])))


# ----------------------------------------------------------------------------- gas flux


@dataclass
class CavityFlux:
    """The cavity wall from the disk edge to the mouth, with the gas flux through each section.

    ``r``, ``z`` run from the disk edge to the first crossing of the mouth height, which is
    interpolated and included as the last node; a shallow fold of the free surface next to the
    edge (``EDGE_DIP``) is left out, so that the wall then starts at the fold's lowest node. ``Q``
    is the upward volume flux through the horizontal section at each node (module docstring)."""

    r: np.ndarray
    z: np.ndarray
    Q: np.ndarray
    single_valued: bool  # z strictly increasing from the disk edge to the mouth
    mouth_found: bool
    # chain nodes past the mouth that lie near the cavity wall (cavity_member) more than
    # depth_tolerance of the cavity depth below the mouth: another free surface that the position
    # alone could not tell apart from the cavity wall
    outer_below_mouth: int


# a point of the free surface below the mouth belongs to the cavity wall when it lies within this
# fraction of the wall radius outside the wall at its height
CAVITY_MARGIN = 0.25
# the cavity wall starts after a fold of the free surface within EDGE_DIP_NODES nodes of the disk
# edge whose height reverses by at most EDGE_DIP
EDGE_DIP_NODES = 8
EDGE_DIP = 1e-3


def cavity_member(r, z, wall_z, wall_r, mouth_z: float, margin: float = CAVITY_MARGIN):
    """Whether points ``(r, z)`` belong to the cavity wall ``wall_r(wall_z)`` (``wall_z``
    increasing from the disk edge to the mouth): between the disk edge and the mouth heights, and
    no farther from the axis than ``1 + margin`` times the wall radius at their height."""
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    inside = (z >= wall_z[0]) & (z < mouth_z)
    return inside & (r <= (1 + margin) * np.interp(z, wall_z, wall_r))


def cavity_flux(chain: Chain, V: float, mouth_z: float = 0.0,
                depth_tolerance: float = 0.1) -> CavityFlux | None:
    """Gas flux along the pre-pinch chain (disk edge first) up to the mouth height ``mouth_z``.

    None when the chain does not start below the mouth. The flux uses the trapezoidal rule on the
    polyline of interface nodes (midside nodes included)."""
    r, z, ur, uz = chain.r, chain.z, chain.ur, chain.uz
    if len(r) < 2 or not z[0] < mouth_z:
        return None
    above = np.nonzero(z >= mouth_z)[0]
    mouth_found = len(above) > 0
    k = int(above[0]) if mouth_found else len(r) - 1
    rr, zz, uur, uuz = r[:k + 1].copy(), z[:k + 1].copy(), ur[:k + 1].copy(), uz[:k + 1].copy()
    if mouth_found:
        # the crossing of the mouth height on the segment (k-1, k)
        w = (mouth_z - z[k - 1]) / (z[k] - z[k - 1])
        for a, src in ((rr, r), (uur, ur), (uuz, uz)):
            a[-1] = src[k - 1] + w * (src[k] - src[k - 1])
        zz[-1] = mouth_z
    dr, dz = np.diff(rr), np.diff(zz)
    rm = 0.5 * (rr[1:] + rr[:-1])
    urm, uzm = 0.5 * (uur[1:] + uur[:-1]), 0.5 * (uuz[1:] + uuz[:-1])
    dF = 2 * math.pi * rm * (uzm * dr - urm * dz)
    Q = -math.pi * rr[0] ** 2 * V + np.concatenate([[0.0], np.cumsum(dF)])
    # a shallow fold of the free surface where it leaves the pinned edge (nearly horizontally
    # while the liquid there moves outwards) is left out of the wall, which then starts at the
    # lowest node of the fold; its displacement stays in the flux
    bad = np.nonzero(dz <= 0)[0]
    if len(bad) and bad[-1] < EDGE_DIP_NODES:
        lead = zz[:bad[-1] + 2]
        if np.max(np.maximum.accumulate(lead) - lead) <= EDGE_DIP:
            start = int(bad[-1]) + 1
            rr, zz, Q, dz = rr[start:], zz[start:], Q[start:], dz[start:]
    single = bool(np.all(dz > 0))
    outer = 0
    if mouth_found and single:
        rest = slice(k + 1, None)
        deep = z[rest] < mouth_z - depth_tolerance * (mouth_z - zz[0])
        outer = int(np.count_nonzero(deep & cavity_member(r[rest], z[rest], zz, rr, mouth_z)))
    return CavityFlux(r=rr, z=zz, Q=Q, single_valued=single, mouth_found=mouth_found,
                      outer_below_mouth=outer)


def stagnation_height(flux: CavityFlux, z_below: float) -> float:
    """Highest height below ``z_below`` where the gas flux turns from downwards to upwards, by
    linear interpolation between nodes (the crossing may lie in the segment that contains
    ``z_below``); NaN when the flux keeps one sign there."""
    z, Q = flux.z, flux.Q
    # the wall rises monotonically, so the crossings are met from the highest down
    for j in range(len(z) - 1, 0, -1):
        if z[j - 1] >= z_below:
            continue
        if Q[j - 1] < 0 <= Q[j]:
            zc = float(z[j - 1] + (z[j] - z[j - 1]) * (-Q[j - 1]) / (Q[j] - Q[j - 1]))
            if zc < z_below:
                return zc
    return float("nan")


def gas_neck_diagnostics(flux: CavityFlux | None, r_n: float, z_n: float,
                         sound_speed: float) -> dict:
    """Gas flux ``Q_neck`` through the neck, its mean speed ``u_gas = Q_neck/(pi r_n^2)``, the
    Mach number ``|u_gas|/c`` (``c`` in units of the disk speed) and the stagnation height
    ``z_stag``; NaN where a quantity is not defined."""
    nan = float("nan")
    out = {"Q_neck": nan, "u_gas": nan, "mach_neck": nan, "z_stag": nan}
    if flux is None or not flux.single_valued:
        return out
    if math.isfinite(z_n) and flux.z[0] <= z_n <= flux.z[-1]:
        out["z_stag"] = stagnation_height(flux, z_n)
        if math.isfinite(r_n) and r_n > 0:
            q = float(np.interp(z_n, flux.z, flux.Q))
            out["Q_neck"] = q
            out["u_gas"] = q / (math.pi * r_n**2)
            out["mach_neck"] = abs(out["u_gas"]) / sound_speed
    return out
