"""Time stepping, resolution control, the cut at pinch-off and the observables of the disk cavity.

Each driver step advances the solution by ``dt`` in one BDF2 step, unless a failed Newton solve
makes pyoomph halve it. The step is the smallest of ``dt_max``, a Courant limit ``courant h_focus/U``
with ``U`` the largest free-surface speed in the focus region, a capillary limit
``capillary sqrt(We ell^3)`` (with surface tension), a limit keeping the relative decrease of the
local scale ``ell`` per step to ``scale_rate``, and ``growth`` times the previous step. After the
cut the shrink-rate limit compares two values of the same rate scale only: when its definition
changes (the cut, a jet base appearing or disappearing, a merge) the reference is reset rather than
read as shrinkage, and a ``rate-scale-reset`` event is recorded. The first step after a rebuild is
at most ``post_remesh_ratio`` times the previous one, because its Newton guess extrapolates the
freshly transferred history. With ``newton_certificate`` a solve is accepted only once its last
Newton update is small against the local element size and speed. Its residual must be below
``max(newton_tolerance, newton_floor/dt)``, with ``dt`` the smaller step of the solve's own BDF
stencil, so a step halved by pyoomph is held to its own tolerance (see
:class:`~gravity_collapse.problem.DiskCavityProblem`).

When pyoomph halves a step, the step that follows grows from the largest sub-step it accepted, but
from no less than ``cascade_restart`` of the whole step: the last sub-step is often a sliver set by
the remainder of the interval and says nothing about the step the state allows.

Step recovery: before each step the full solver state is recorded
(:meth:`~gravity_collapse.problem.DiskCavityProblem.take_snapshot`). When pyoomph's halving
reaches its smallest step without a converged solve, the state is restored exactly, the mesh is
rebuilt (with the repair of folded elements) and the step retried at ``post_remesh_ratio`` times
the smaller of the failed step and the last accepted one; at most ``max_rescues`` times per step,
each recorded as a ``step-rescue`` event. The run then stops (``newton-failure-after-rescues``, or
``newton-failure-at-min-dt`` without rescues) from the restored state, so the final state is the
state the failed step started from, never a failed Newton iterate.

Precision: node coordinates are absolute doubles (:mod:`~gravity_collapse.timebase`). Before each
step the spacing of the doubles at the largest ``|z|`` of the disk and the free surface is
compared with the disk displacement ``V dt`` over the step; when the ratio exceeds
``precision_limit`` the run stops with ``precision-limit`` instead of attempting the step, and
pyoomph never halves a step below the corresponding size. pyoomph shortens its last sub-step to what
is left of the interval; a step whose shortest accepted sub-step falls below that size is rolled
back and retaken as one step of its first accepted sub-step (``precision-retry``).

Each row of ``collapse.txt`` ends with the solver health of its step: the extrapolation ratio used,
the Newton iterations and the last update, running counts of rejected non-finite linear systems and
refused chart projections, the largest shift of the transfer chart at the last rebuild against the
plain arclength chart, running counts of repaired elements and backtracked Newton updates, the time
since the cut ``tau``, pyoomph's time and the offset, the accepted solves of the step, the running
count of rescues, the residual tolerance of the last solve and the position resolution of the
shortest accepted solve of the step. The running counts include attempts that a rescue later rolled
back. Then come the powers of the disk and of the surface tension at its edge (``disk_power``,
``edge_power``) and the gas columns (see Gas and Energy budget below), the neck height
``z_n_fit`` of the quartic fit that gives ``R_z``
(:func:`~gravity_collapse.geometry.find_neck`), the running counts of trims and sheet openings,
the running counts of the trims of the upward and of the downward jet (``trims_up``,
``trims_down``) and the free-flight height of the removed downward tips (``z_tipd_ballistic``; see
jet trimming below), the smaller score of the folds across the axis at the two tips
(``pit_score``) and the running count of closed pits (``pits``; see pits at the jet tips below),
the smallest ratio of the radius of a free-surface node, or of the innermost point of a quadratic
free-surface edge, to the local element length (``axis_margin``; see the axis guard below), and
the running counts of the trims of the downward jet at the disk and of the removed downward tips
that reached the disk (``disk_trims``, ``removed_tips_at_disk``; see the downward jet at the disk
below).

The cut record ``cut_diagnostics.json`` also holds, along the cavity wall just before the cut,
``q_u = -r u_r`` and ``q_t = -R dR/dt`` at fixed height
(:func:`~gravity_collapse.geometry.cavity_wall_flux`).

The local scale ``ell`` is the neck radius ``r_n`` before the cut. After it, ``ell`` is the smallest
of the jet-base radii, the tip radii of curvature and the cut radius ``r_cut``, but never below
``post_scale_floor r_cut`` (:func:`post_cut_scales`): this is the declared regularisation scale of
the post-pinch flow, below which features are not resolved further; a tip without a measurable
radius is resolved at that floor or at ``elements_per_scale h_floor``, whichever is larger. Once
``ell`` falls below ``focus_start``, the interface nodes within ``focus_factor ell`` of the axis
become focus attractors with element size ``ell/elements_per_scale``, clipped below by
``h_floor``. The mesh is rebuilt when the free-surface spacing near the axis departs from the target
by more than ``refine_ratio`` (refining by at most ``max_refine_factor`` per rebuild) or less than
``coarsen_ratio`` (coarsening by at most ``max_coarsen_factor``).

The cut: when the neck radius falls below ``cut_landing r_cut``, the neck nodes narrower than
``r_cut`` are replaced by two caps on the axis (:func:`~gravity_collapse.geometry.plan_cut`) in an
immediate rebuild, at the element size ``max(h_floor, min(h_focus, r_cut/elements_per_scale))``.
The caps' points are about that size apart and each cap ends in a flat top on the axis, so that
the new free surface, a spline through these points whose tangent at an end follows the last
chord, meets the axis at right angles. A cap meeting the axis as a cone puts a kink on the axis
into the pressure of the impulsive start below it, and with it a radial inflow onto the axis that
drives the liquid on the axis ahead of its neighbours. After the cut the free surface keeps meeting
the axis at right angles (:class:`~gravity_collapse.problem.FreeSurfaceMeetsAxis`); the transfer
leaves out the new corners of the surface with the axis, which hold no unknowns of their own
(:func:`corners_missing_from`). pyoomph transfers the fields; nodes in the former gas thread take
the nearest old wall velocity, and their radial velocity is then tapered linearly to zero on the
axis (``cut_taper``), the regular form of the stagnation-point flow that replaces the closing neck.
The history is then made impulsive and the next step is a BDF1 step of at most ``dt_cut`` and
at most ``event_courant h_focus/U``, so the incompressibility constraint and the pressure absorb
the transfer. Global budgets (volume, kinetic, potential and surface energy, axial momentum) are
recorded on both sides of the cut. Without ``r_cut`` the run stops at the pinch-off approach.

After the cut the cavity wall keeps converging and can close onto the flank of a jet, trapping a
ring of gas. A fold of the free surface narrower than ``fold_stop`` element lengths whose gap is
gas is joined (``fold_merge``): the trapped gas is removed, the liquid replacing it starts at rest
(every node inside the pocket's polygon; with ``merge_keep_surface_velocity`` the nodes of the new
free surface across the pocket keep the velocity transferred to them instead), and the history
restarts impulsively as after the cut. Each merge records the removed gas volume, the jet-base
radii and heights and the global budgets on both sides.

A fold whose gap is liquid is a thin sheet. With ``sheet_open`` it is opened where its two faces
are closest, and the lobe of liquid beyond the cut, isolated by it, is deleted
(:mod:`~gravity_collapse.liquidevents`). Folds are examined only with ``fold_merge``: without it
``sheet_open`` is set to False and every closing fold stops the run. The opening is refused, and
the run stops (``self-contact-approach``, with the reason), when the lobe's polygon crosses
itself; when a jet-base node lies on the removed part of the chain, or a jet base ``(r_b, z_b)``
lies within ``trim_clearance`` base radii (at least the post-pinch floor) of the lobe; when the
lobe is not liquid at its interior probe points or is thicker than a sheet (inscribed radius above
``open_thickness`` gaps); or when a point of the bridge closing the cut, or a sample of the lobe,
lies outside the liquid. Points outside the liquid within ``SLIVER`` (a quarter) node spacings of
the old surface are counted but excepted: they may lie between the polyline through the surface
nodes and the curved surface of the quadratic elements. A refusal for a crossing lobe records the
sampled liquid and gas that lobe holds. Each opening records the removed liquid
(the lobe's exact polygon volume, and its sampled volume), the sampled volume of any lobe samples
outside the liquid (gas the opening would turn into liquid), the jet-base radii and heights and
the global budgets on both sides.

Jet trimming (``tip_trim``), a declared regularisation of the jet tips. The trim radius
``r_trim`` of a jet (:meth:`CollapseDriver._trim_radius`) is the largest of the limits of the
jet-neck stop it replaces (four ``h_floor``, the post-pinch floor and, for a jet with a neck,
``trim_head_fraction`` of the head radius), ``trim_base_fraction`` of the jet's base radius and
``trim_elements`` focus element sizes ``h_focus``; ``trim_head_fraction`` is at least the head
fraction of that stop (``NECK_STOP_HEAD_FRACTION``), so that the trim radius is never below the
stop limit and a neck narrower than that limit is always either trimmed or stops the run. A jet is
due for trimming when it carries a neck
(a local minimum of ``r`` with a head at least three times wider between it and the tip) narrower
than ``r_trim``, or, with ``trim_cap = "radius"``, when the stretch next to its base that is
narrower than ``r_trim`` is longer, along the surface, than ``trim_length`` base radii
(``trim_length = 0``: never). With ``trim_cap = "radius"`` (the default) the jet is cut at the
first node, from the neck or from the base end of that stretch towards the base, where it is at
least ``r_trim`` wide, and closed by a cap tangent there to the old surface, as wide as the jet at
that node and ``r_trim`` high (at most half the distance to the old tip): the new tip is at least
``trim_elements`` focus elements wide, and as high unless the old tip was nearer to the cut node
than ``2 r_trim``. Everything beyond the cut node is deleted, the drop and the thin stretch below
it alike. When that cut is refused for a neck, the neck is cut at its own node instead, with a
quarter-ellipse cap of the neck radius in width and height (the event records ``cap_rule =
"neck"`` and the reason); that new tip is only as finely resolved as the neck was. With
``trim_cap = "neck"`` every trim is of that kind and there is no length rule (``trim_length`` is set
to 0). A cut is refused closer to the jet base, in height, than ``trim_clearance`` times the base
radius (at least the post-pinch floor), where its cap or a sample of the deleted region lies outside
the liquid (``SLIVER`` node spacings of the old surface excepted), or where the plan fails. A neck
whose trim is refused stops the run (``jet-neck-approach``) only when it is narrower than the
stop limit it replaces (:meth:`CollapseDriver._neck_stop_limit`), as without trimming; otherwise,
and for the length rule, the trim is skipped (a ``trim-deferred`` event) and the run continues.
Each trim records the deleted region's exact polygon volume and its sampled volume, axial momentum
and kinetic energy (from the fields before the rebuild), the tip state before it, the jet-base
radii and heights and the global budgets on both sides, and restarts the history impulsively. These
per-event quantities are sampled; the global budgets also change by the transfer error of the
rebuild. No trim is made in a step whose fold was refused: the run stops on that fold from the
state the step reached.

Tip positions and speeds after a trim are those of the trimmed jet, not of an untrimmed one: the
running counts ``trims_up`` and ``trims_down`` mark the rows where a jet's tip columns follow a
trimmed tip. The downward tip removed by each trim is carried on in free flight from its height
``z_0`` and axial speed ``u_0`` just before the trim, ``z_0 + u_0 s - s^2/(2 Fr)`` at the time
``s`` since the trim (an estimate: it ignores the capillary retraction and the deceleration of the
removed liquid), and ``z_tipd_ballistic`` is the lowest of these heights. The stop at the disk
(``downward-jet-at-disk``) takes the lower of the downward tip and that estimate, so trimming the
downward jet does not move the stop to a later time. With ``disk_contact = "stop"`` a removed tip
that lies behind another and moves no faster can never lead and is not kept. A state written
before these records existed restarts with none.

The downward jet at the disk (``disk_contact``). With ``"stop"`` (the default) the stop at the disk
above ends the run. With ``"trim"``, a declared simplification for following the jet bases further,
the downward jet is trimmed (trigger ``"disk"``) whenever its tip lies less than the disk
clearance ``max(disk_clearance, disk_clearance_bases r_jd)`` above the disk: with the trim radius
and cap of the radius rule (whatever ``trim_cap``), at the first node from the tip where the jet is
at least ``r_trim`` wide and which lies at least the clearance plus ``r_trim`` above the disk, so
that the new tip lies at least the clearance above it; the base clearance and the other refusals
of a trim apply unchanged, and a refused disk trim is deferred. The removed tips are carried on in
free flight as above, all of them (none is left out for lying behind another); each whose height
reaches the disk is recorded (``removed-tip-at-disk``) and no longer carried, instead of stopping
the run. The impact of the downward jet's liquid on
the disk is therefore not represented. The upward jet is not affected. The run still stops at the
disk (``downward-jet-at-disk``) if the attached downward tip comes within the stop distance of
the disk, which happens only when it is not trimmed clear of it: when its disk trim is refused,
when the jet has no base node and is no candidate for trimming, or when a neck or length trigger
of the jet comes first and its trim is deferred. ``"trim"`` needs ``tip_trim``.

Pits at the jet tips (``tip_pit``), a declared regularisation of the jet tips. Each chain after the
cut is joined to its own mirror image through its tip on the axis
(:func:`~gravity_collapse.selfcontact.axis_fold`) and the fold criterion is applied to pairs of a
mirrored node and a node of the chain: a node closer to the axis than a quarter of its arclength
from the tip, within ``fold_stop`` element lengths of its image. A tip meeting the axis at right
angles never meets it, whatever its shape (a rounded tip, a cap of a trim or of the cut); a pit
whose wall closes onto the axis does. Such a pit is closed as a closing gas fold is merged: the
chain from the tip to the contact node (the farthest node of the closing pairs short of the rim
of the pit, the first local maximum of the height along the chain from the tip; when that node
lies on or across the axis, the first node beyond it off the axis, which can be the rim itself)
is deleted, a cap tangent there to the pit's wall, as wide as the contact node's radius and at
most as high, joins that node to the axis at right angles
(:func:`~gravity_collapse.liquidevents.plan_pit_closure`), the region the cap encloses with the
old surface (the pit polygon) becomes liquid, every mesh node inside it or on its edge along the
axis or its cap (the new tip included, within ``SLIVER`` node spacings;
:func:`~gravity_collapse.liquidevents.pit_liquid_nodes`) is set to rest, and the history restarts
impulsively. The pit polygon is bounded by the polyline through the surface nodes, whereas the
liquid is bounded by the curved edges of the quadratic elements: for a pit narrower than an
element much of the polygon can already be liquid, and no mesh node may lie inside it (the new
tip, on its boundary, is still set to rest), so that such a closure re-meshes the tip element
rather than converting gas. A closure is refused (a ``tip-pit-refused`` event, and the run
continues) when the tip does not lie below the contact (above it for the downward jet) or when a
sample of the pit polygon lies in the liquid farther than ``SLIVER`` node spacings from the old
surface. Each closure records the score, the contact, the pit polygon's revolved volume
(``pit_volume``) and its sampled gas and liquid volumes, the nodes set to rest, the jet-base
radii and heights and the global budgets on both sides, and the transfer error of the rebuild:
the change of the global volume beyond the pit polygon's volume, and of the kinetic energy and
axial momentum. Two closures made in one rebuild (see the axis guard below) share the budgets and
the transfer error, beyond both polygons' volumes, and name each other (``closed_with``). The
summary adds up both volumes (``pit_volume`` and ``pit_gas_volume_sampled``). The dynamics of the
tips, which these closures and the trims regularise, are outside the comparisons the solver is
built for.

Axis guard: a free-surface node, or the innermost point of a quadratic free-surface edge, more
than ``axis_tolerance`` local element lengths across the axis (``r < -axis_tolerance h``, ``h``
two node spacings, or the element's length; :func:`axis_crossings`) stops the run
(``axis-crossing``) from the state in which it is found: the axisymmetric weight ``2 pi r`` of
liquid across the axis is negative, so the run never continues on it, and no mesh is built from
it. Only the pit closures that replace the parts of the surface across the axis are made first,
all in one rebuild, and only when every crossing lies on such a part (in a pit about to be
closed, between its tip and its contact node) and none of those closures is refused or beyond
``max_pits``; otherwise no pit is closed and nothing is rebuilt (the stop record names the refused
closures). No merge, opening or trim is made while the surface crosses the axis.

Time: every time the driver compares, stores or writes is the absolute time ``T + t_int``
(:mod:`~gravity_collapse.timebase`); pyoomph steps in its own time ``t_int``, and step lengths are
measured on that clock. Before a step whose length is less than ``1/rebase_fraction`` spacings of
the doubles at ``t_int``, the problem is rebased (``t_int`` restarts near zero, ``T`` absorbs it,
the absolute time and the step history are unchanged) and a ``time-rebase`` event is recorded. The
cut always rebases, and the time since the cut ``tau`` is evaluated from the offsets and pyoomph's
times on both sides (:func:`~gravity_collapse.timebase.elapsed`), so it keeps its own relative
precision instead of the spacing of the doubles at the absolute time. State metadata record ``T``;
a restart refuses a state whose offset disagrees with its metadata.

Gas: before the cut every measurement rebuilds the gas tables of
:class:`~gravity_collapse.gas.CavityGas` from the free surface (after every accepted step, every
rebuild and a rescue's rebuild; never during a step, so a rolled-back attempt leaves them as they
were) and records the gas flux, speed and Mach number at the neck, the stagnation height, the gauge
pressure of the law at the neck and at the disk edge and, with the ``nozzle`` law, the state of
the lumped cavity (gauge pressure ``p_cav``, density ``rho_cav`` over the ambient density, volume
``V_cav``, the volume flux ``Q_cav`` its compression absorbs, the mass flux through the throat over
the ambient density, whether the throat is choked and the height of the shock); with the passive
gas these are diagnostics of the liquid's kinematics under the ``bernoulli1d`` law and the gas
power and force are zero. The first table of a run (a fresh start, or a state written without gas
tables) takes ``d_t Q = 0`` and records a ``gas-start`` event: that table lacks the unsteady term
of the gas inertia, which enters from the next accepted step on (a one-step transient in the
applied pressure). The throat of the nozzle law records ``gas-choked`` and ``gas-unchoked``
events against the regime of the last table, which states store with the tables and the cavity
a restart needs. With ``bernoulli1d`` the run stops (``gas-mach-limit``) before a step that would
start from a Mach number at the neck of at least ``gas_mach_limit``; with ``nozzle`` it stops
(``gas-quasi-steady-limit``) before a step that would start from an ``acoustic_ratio`` of at least
``gas_quasisteady_limit``, and (``gas-sonic-limit``) before a step whose tables would need a
section other than a choked throat to carry more than the sonic mass flux of its own stagnation
state (an inflow, a section behind a shock or one next to a closing throat); with either it
refuses to continue (``gas-cavity-undefined``) when the
cavity wall no longer defines the tables. The cut switches the gas pressure off (``gas-off``):
after it the gas is at atmospheric pressure, a declared simplification. It stays off through every
later topology change (merges, sheet openings and trims), so their rebuilds and impulsive restarts
carry no gas tables and their budgets no gas work, and the gas columns of the rows after the cut
are empty (NaN) except for the powers and the force, which are zero. Whether the pressure acts is
not read from a state: a restart from any state written after the cut, with or without gas tables,
switches it off as it loads the state, and its ``restart`` event records whether it acts
(``gas_on``).

Energy budget: with ``E`` the kinetic, potential and surface energy of the liquid and ``D`` the
viscous dissipation, ``dE/dt + D = disk_power + edge_power + gas_power``. ``disk_power`` is the
power of the stress on the disk face, ``edge_power = 2 pi r_e gamma t_b . u_e`` that of the surface
tension at the pinned edge (``t_b`` the outward tangent of the free surface there, ``u_e`` the
velocity of the edge node, that of the disk): the free surface carries no line force at the edge,
which the disk takes up. The gas tables are held fixed over a step and the time stepping
evaluates the traction at the end of the step, so ``gas_power`` (and ``gas_force_z``) are
measured there with the tables that drove the step, before they are rebuilt, and
``gas_power_next`` with the rebuilt tables, the power at the start of the next step. The work of
the gas over a step follows, to first order in the step, from the trapezoidal rule on
``gas_power`` of successive rows, as for the other powers, or on ``gas_power_next`` of the
previous row and ``gas_power`` of the row; the two differ by the change of the lagged tables over
the step. The budget holds for the semi-discrete equations up to the error of the time stepping
and of the transfer at rebuilds.

Outputs in the run folder: ``collapse.txt`` (one row per step), ``events.jsonl``, free-surface
profiles with velocities in ``profiles/`` (every ``snapshot_dt`` and whenever ``ell`` changes by
``snapshot_decades``), compact field snapshots for visualisation in ``fields/`` (``npz`` with the
tessellated mesh, velocity and pressure) and pyoomph states in ``states/``.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .gas import GAS_COLUMNS
from .geometry import (Chain, cavity_wall_flux, find_jet_neck, find_neck, gauss_disc_points,
                       jet_base, plan_cut, tip_curvature_radius)
from .liquidevents import (LobeCrossing, disk_cut_index, jet_thin_segment, local_spacing,
                           plan_opening, plan_pit_closure, plan_trim, polyline_distance,
                           region_distance, region_samples, trim_cut_index)
from .selfcontact import axis_fold, fold_gap, interior_points, plan_merge
from .timebase import elapsed, needs_rebase, position_resolution, smallest_resolved_step

MIN_DT_FAILURE = "less than the minimum dt"
# the jet-neck stop: a neck narrower than this fraction of its head radius (or than four h_floor,
# or the post-pinch floor) stops a run without trimming (CollapseDriver._neck_stop_limit)
NECK_STOP_HEAD_FRACTION = 0.1
# the stop at the disk: the downward tip (or a removed one, in free flight) less than this above
# the disk ends the run (with disk_contact "trim", the attached tip only, when its trim is refused)
DISK_STOP_GAP = 0.02


def corners_missing_from(old, new) -> list[tuple]:
    """The corners of the new mesh's interfaces that the old mesh does not have:
    ``[(interface mesh, corner name), ...]``.

    A corner is a co-dimension-2 mesh (``interface/axis``) on which equations are defined. pyoomph's
    interpolator transfers each corner of the new mesh from the same corner of the old one, and
    fails when the old interface has no elements on that boundary: the cut creates the corners of
    the free surface with the axis, which the surface before it never reaches. Corners on which
    only equations are defined (:class:`~gravity_collapse.problem.FreeSurfaceMeetsAxis`) hold no
    unknowns of their own, so there is nothing to transfer to them."""
    out = []
    for name, imsh in new._interfacemeshes.items():
        old_imsh = old.get_mesh(name, return_None_if_not_found=True)
        for corner in list(imsh._interfacemeshes.keys()):
            try:
                empty = (old_imsh is None
                         or old_imsh.nboundary_element(old_imsh.get_boundary_index(corner)) == 0)
            except Exception:  # the old interface does not have that boundary at all
                empty = True
            if empty:
                out.append((imsh, corner))
    return out


def axis_crossings(chains, tolerance: float, post: bool) -> tuple[float, list[dict]]:
    """The free surface across the axis, at its nodes and along its quadratic edges:
    ``(margin, crossings)``.

    The nodes of a chain include the midside nodes of the quadratic elements, so that each element
    is a vertex, a midside node and a vertex, from the first node of the chain on; its edge is the
    parabola through them in the element coordinate. Such an edge can bulge across the axis between
    nodes that lie off it, as the edge from a tip on the axis does when its far vertex lies more
    than four times as far from the axis as its midside node. ``margin`` is the smallest ``r/h``
    over the nodes of ``chains``, with ``h`` the local element length (two node spacings), leaving
    out the tip node of each chain on the axis after the cut (``post``), which lies on it by
    construction, and over the minima of ``r`` inside the edges, with ``h`` the element's length
    (the two spacings of its nodes). ``crossings`` lists every node and every edge minimum with
    ``r < -tolerance h``, worst first, as ``{"chain", "node", "edge", "r", "z", "h",
    "r_over_h"}``; for an edge minimum ``edge`` is True and ``node`` is the element's midside
    node."""
    margin, out = math.inf, []
    for k, c in enumerate(chains):
        n = len(c)
        if n < 2:
            continue
        ds = np.hypot(np.diff(c.r), np.diff(c.z))
        h = np.empty(n)
        h[0], h[-1] = 2 * ds[0], 2 * ds[-1]
        h[1:-1] = ds[:-1] + ds[1:]
        idx = np.arange(n)
        if post:
            idx = idx[:-1] if k == 0 else idx[1:]  # the lower chain ends, the upper starts, on it
        if len(idx):
            rel = c.r[idx] / np.maximum(h[idx], 1e-300)
            margin = min(margin, float(np.min(rel)))
            for q in idx[rel < -tolerance]:
                out.append({"chain": k, "node": int(q), "edge": False, "r": float(c.r[q]),
                            "z": float(c.z[q]), "h": float(h[q]),
                            "r_over_h": float(c.r[q] / max(h[q], 1e-300))})
        # the edges: r(s) = r1 + b s + a s^2 through (r0, r1, r2) at s = -1, 0, 1; a minimum
        # inside the element where a > 0 and |s*| < 1, s* = -b/(2a)
        mid = np.arange(1, n - 1, 2)
        if not len(mid):
            continue
        r0, r1, r2 = c.r[mid - 1], c.r[mid], c.r[mid + 1]
        a, b = 0.5 * (r0 - 2 * r1 + r2), 0.5 * (r2 - r0)
        inside = a > 0
        s_min = np.zeros(len(mid))
        s_min[inside] = -b[inside] / (2 * a[inside])
        inside &= np.abs(s_min) < 1
        if not inside.any():
            continue
        q, s_q = mid[inside], s_min[inside]
        r_min = r1[inside] + b[inside] * s_q + a[inside] * s_q**2
        z0, z1, z2 = c.z[q - 1], c.z[q], c.z[q + 1]
        z_min = z1 + 0.5 * (z2 - z0) * s_q + 0.5 * (z0 - 2 * z1 + z2) * s_q**2
        length = np.maximum(ds[q - 1] + ds[q], 1e-300)
        rel = r_min / length
        margin = min(margin, float(np.min(rel)))
        for e in np.flatnonzero(rel < -tolerance):
            out.append({"chain": k, "node": int(q[e]), "edge": True, "r": float(r_min[e]),
                        "z": float(z_min[e]), "h": float(length[e]), "r_over_h": float(rel[e])})
    out.sort(key=lambda d: d["r_over_h"])
    return margin, out


def edge_power(chain: Chain, surface_tension: float) -> float:
    """``2 pi r_e gamma t_b . u_e`` at the first node of ``chain`` (the disk edge): ``t_b`` is the
    outward tangent of the free surface at its end, from the quadratic element through the first
    three nodes (vertex, midside, vertex), and ``u_e = (0, u_z)`` the velocity of the edge node,
    which moves with the disk (with a free edge velocity the liquid there may also move radially,
    along the surface; the surface itself, whose energy is recorded, is pinned to the edge)."""
    if surface_tension == 0 or len(chain) < 3:
        return 0.0
    tr = -3 * chain.r[0] + 4 * chain.r[1] - chain.r[2]
    tz = -3 * chain.z[0] + 4 * chain.z[1] - chain.z[2]
    norm = math.hypot(tr, tz)
    if not norm > 0:
        return math.nan
    return float(-2 * math.pi * chain.r[0] * surface_tension * tz * chain.uz[0] / norm)


def post_cut_scales(bases, tips, *, ref: float, tip_floor: float,
                    scale_floor: float = 0.0) -> tuple[float, float]:
    """The local scale ``ell`` and the scale of the step's shrink-rate limit after the cut.

    ``bases`` are the jet-base radii and ``tips`` the tip radii of curvature, each NaN where it is
    not measurable; ``ref`` is the cut radius. A tip is resolved down to ``tip_floor``, and a tip
    without a measurable radius at ``tip_floor``. ``ell`` is the smallest of the bases, the tips and
    ``ref``; the rate scale follows the bases and ``ref`` only, which are smooth in time. Neither is
    taken below ``scale_floor``.
    """
    b = [float(x) for x in bases if math.isfinite(x) and x > 0]
    t = [max(float(x), tip_floor) if math.isfinite(x) and x > 0 else tip_floor for x in tips]
    ell_rate = max(min(b + [ref]), scale_floor)
    ell = max(min(b + t + [ref]), scale_floor)
    return ell, ell_rate


@dataclass(frozen=True)
class DriverSettings:
    t_end: float = 8.0
    t_post_end: float = 0.12
    max_steps: int = 200000
    max_wall_s: float | None = None
    dt0: float = 2e-4
    dt_max: float = 0.01
    # The run stops when the step falls below dt_min, which lies well below the steps a collapse
    # needs to reach its declared stop (about 1e-12 at r_n = 1e-6). pyoomph may halve a rejected
    # step down to retry_floor times the step it was asked for.
    dt_min: float = 1e-15
    retry_floor: float = 1e-4
    dt_cut: float = 1e-7  # largest BDF1 step after a cut or merge
    # ... and at most this fraction of the time the focus speed U needs to cross h_focus
    event_courant: float = 0.05
    growth: float = 1.2
    courant: float = 0.4
    edge_courant: float = 0.5  # disk displacement per step, in edge element sizes
    remesh_step_factor: float = 0.5  # extra reduction of the first step after a remesh
    # the first step after a rebuild is at most this fraction of the previous step, so the guess
    # extrapolates the freshly transferred history over a short interval
    post_remesh_ratio: float = 0.4
    capillary: float = 0.25
    scale_rate: float = 0.04
    elements_per_scale: float = 12.0
    h_floor: float = 2e-5
    # after the cut, the local scale and the tip floor are at least this fraction of r_cut
    post_scale_floor: float = 0.25
    focus_start: float = 0.25
    focus_factor: float = 4.0
    focus_grading: float = 0.12
    refine_ratio: float = 1.4
    coarsen_ratio: float = 0.45
    max_refine_factor: float = 2.0
    max_coarsen_factor: float = 1.5
    min_steps_between_remesh: int = 2
    r_cut: float | None = 2e-3
    cut_landing: float = 0.8
    cut_taper: bool = True  # taper u_r to zero on the axis in the former gas thread
    neck_stop: float = 1e-4
    rise_tol_factor: float = 0.05
    fold_stop: float = 2.0  # act when a closing fold is narrower than this many element lengths
    fold_merge: bool = True  # join a closing gas fold (the trapped gas removed) instead of stopping
    max_merges: int = 2000
    # the liquid replacing a merged gas pocket starts at rest; with this, the free-surface nodes
    # across the former pocket keep the velocity transferred to them instead (off: every node
    # inside the pocket's polygon is set to rest, as in the released solver)
    merge_keep_surface_velocity: bool = False
    # jet trimming (CollapseDriver._handle_trims): a jet with a neck narrower than the trim radius
    # (CollapseDriver._trim_radius), or with trim_cap "radius" a stretch next to its base narrower
    # than the trim radius and longer than trim_length base radii (0: never), is cut and the part
    # beyond the cut deleted, instead of stopping the run; never closer to the jet base, in
    # height, than trim_clearance times the base radius (at least the post-pinch floor).
    # trim_cap "radius": cut where the jet is at least the trim radius wide, with a cap of that
    # height; "neck": cut at the neck node with a cap of the neck radius (no length rule).
    # trim_head_fraction is at least NECK_STOP_HEAD_FRACTION, so that the trim radius covers the
    # limit of the jet-neck stop
    tip_trim: bool = True
    trim_cap: str = "radius"
    trim_length: float = 10.0
    trim_base_fraction: float = 0.25
    trim_head_fraction: float = 0.1
    trim_elements: float = 4.0
    trim_clearance: float = 0.5
    max_trims: int = 2000
    # (with trim_cap "neck", trim_length is set to 0 here.)
    # a closing fold whose gap is liquid (a thin sheet) is opened where its faces are closest and
    # the lobe beyond deleted, when that lobe is thin: its inscribed radius at most open_thickness
    # gaps. Folds are examined only with fold_merge: without it sheet_open is set to False here
    # and every closing fold stops the run
    sheet_open: bool = True
    open_thickness: float = 4.0
    max_openings: int = 200
    # a pit at a jet tip whose wall closes onto the axis (CollapseDriver._handle_pits): found by the
    # fold criterion across the axis (selfcontact.axis_fold, scored against fold_stop) and closed
    # at its contact node, the pit polygon becoming liquid (its mesh nodes at rest); off: the pit is
    # left (and the run stops on axis-crossing once its wall crosses the axis)
    tip_pit: bool = True
    max_pits: int = 2000
    # a free-surface node, or the innermost point of a quadratic free-surface edge, more than this
    # fraction of the local element length across the axis (r < -axis_tolerance h) stops the run
    # (axis-crossing)
    axis_tolerance: float = 0.01
    # the downward jet at the disk: "stop" ends the run (downward-jet-at-disk); "trim" trims the
    # downward jet whenever its tip comes within the disk clearance, max(disk_clearance,
    # disk_clearance_bases r_jd), of the disk, and records removed tips reaching it (needs
    # tip_trim)
    disk_contact: str = "stop"
    disk_clearance: float = 0.1
    disk_clearance_bases: float = 2.0
    snapshot_dt: float = 0.05
    snapshot_dt_post: float = 0.002
    snapshot_decades: float = 0.1
    field_snapshots: bool = True
    state_dt: float = 0.25
    newton_tolerance: float = 1e-8
    newton_floor: float = 1e-13
    # accept a Newton solve only once its last update is small against the local element size and
    # speed (DiskCavityProblem.newton_certificate_dx and _du), not on the residual alone
    newton_certificate: bool = True
    # rebase the time when the spacing of the doubles at pyoomph's time exceeds this fraction of
    # the step about to be taken (None or 0: only at the cut, which always rebases)
    rebase_fraction: float | None = 1e-6
    # stop before a step over which the disk moves by less than 1/precision_limit spacings of the
    # doubles at the largest |z| of the disk and free surface (None or 0: never)
    precision_limit: float | None = 0.1
    # rollback, rebuild and retry of a step whose Newton solve fails at pyoomph's smallest step
    max_rescues: int = 3
    # after a halving cascade the next step grows from at least this fraction of the whole step
    cascade_restart: float = 0.25

    def __post_init__(self):
        if self.r_cut is not None and not (0 < self.r_cut < self.focus_start):
            raise ValueError("r_cut must be positive and below focus_start")
        if not 0 < self.cut_landing <= 1:
            raise ValueError("cut_landing must lie in (0, 1]")
        if not 0 <= self.post_scale_floor <= 1:
            raise ValueError("post_scale_floor must lie in [0, 1]")
        if self.rebase_fraction is not None and not self.rebase_fraction >= 0:
            raise ValueError("rebase_fraction must be non-negative or None")
        if self.precision_limit is not None and not self.precision_limit >= 0:
            raise ValueError("precision_limit must be non-negative or None")
        if not (isinstance(self.max_rescues, int) and self.max_rescues >= 0):
            raise ValueError("max_rescues must be a non-negative integer")
        if not 0 < self.cascade_restart <= 1:
            raise ValueError("cascade_restart must lie in (0, 1]")
        for name in ("trim_base_fraction", "trim_head_fraction", "trim_elements",
                     "trim_clearance"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be non-negative")
        if not self.trim_head_fraction >= NECK_STOP_HEAD_FRACTION:
            # below it the trim radius can fall under the stop limit, and a neck between the two
            # would be neither trimmed nor stopped
            raise ValueError(f"trim_head_fraction must be at least {NECK_STOP_HEAD_FRACTION}, the "
                             "head fraction of the jet-neck stop the trim replaces")
        if self.trim_cap not in ("radius", "neck"):
            raise ValueError("trim_cap must be 'radius' or 'neck'")
        if not (math.isfinite(self.trim_length) and self.trim_length >= 0):
            raise ValueError("trim_length must be finite and non-negative")
        if self.trim_cap == "neck" and self.trim_length > 0:
            # the length rule cuts where the jet is the trim radius wide: it needs that cut
            object.__setattr__(self, "trim_length", 0.0)
        if not self.open_thickness > 0:
            raise ValueError("open_thickness must be positive")
        if self.disk_contact not in ("stop", "trim"):
            raise ValueError("disk_contact must be 'stop' or 'trim'")
        for name in ("disk_clearance", "disk_clearance_bases", "axis_tolerance"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.disk_contact == "trim" and not self.tip_trim:
            # the disk trigger is a trim of the downward jet: without trimming "trim" would leave
            # the run to the stop at the disk it is meant to replace
            raise ValueError("disk_contact 'trim' trims the downward jet and needs tip_trim")
        if self.disk_contact == "trim" and not self.disk_clearance > DISK_STOP_GAP:
            # the trim must act before the attached tip reaches the stop it replaces
            raise ValueError(f"disk_clearance must exceed the stop distance {DISK_STOP_GAP} with "
                             "disk_contact 'trim'")
        if self.sheet_open and not self.fold_merge:
            # folds are examined only when merging is on: a sheet is never opened without it
            object.__setattr__(self, "sheet_open", False)
        for name in ("max_trims", "max_openings", "max_merges", "max_pits"):
            value = getattr(self, name)
            if not (isinstance(value, int) and value >= 0):
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("dt0", "dt_max", "courant", "scale_rate", "elements_per_scale", "h_floor",
                     "focus_factor", "focus_grading", "growth", "t_end", "t_post_end"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")


@dataclass
class DriverState:
    step: int = 0
    phase: str = "pre"  # "pre" before the cut, "post" after it
    t_cut: float = math.nan
    dt_prev: float | None = None
    ell_prev: float = math.nan
    t_prev: float = math.nan
    span_prev: float = math.nan  # length of the last step, measured on pyoomph's clock
    last_remesh_step: int = -10**9
    last_snapshot_t: float = -math.inf
    last_snapshot_ell: float = math.nan
    last_state_t: float = -math.inf
    snapshots: int = 0
    fields: int = 0
    states: int = 0
    up_born: bool = False
    down_born: bool = False
    neck_seen: bool = False
    restart_bdf1: bool = False
    dt_event: float = math.nan  # the BDF1 step after the last cut or merge
    remesh_count_seen: int = 0
    chart_fallbacks_seen: int = 0
    merges: int = 0
    merged_gas: float = 0.0
    rebases: int = 0
    # the split T + t_int of the absolute time at the cut: tau = elapsed(T, t_int, cut_offset,
    # cut_internal)
    cut_offset: float = math.nan
    cut_internal: float = math.nan
    rate_key: str = ""  # definition of the rate scale ell_prev belongs to
    rescues: int = 0  # cumulative
    trims: int = 0
    trimmed_volume: float = 0.0
    trims_up: int = 0  # trims of the upward jet
    trims_down: int = 0  # trims of the downward jet
    # the downward tips removed by trims, [tau, z, u_z] of each just before its trim, carried on in
    # free flight (CollapseDriver._removed_tip_height): with disk_contact "stop" those that may
    # still lead the downward jet, with "trim" every one until it reaches the disk
    removed_downward_tips: list = field(default_factory=list)
    openings: int = 0
    opened_volume: float = 0.0
    pits: int = 0  # pits closed at a jet tip
    pit_volume: float = 0.0  # the revolved volume of their pit polygons, now liquid
    pit_gas_volume: float = 0.0  # the sampled gas volume of their pit polygons
    disk_trims: int = 0  # trims of the downward jet at the disk (disk_contact "trim")
    removed_tips_at_disk: int = 0  # removed downward tips whose free flight reached the disk


class CollapseDriver:
    COLUMNS = ("step", "time", "dt", "phase", "z_disk", "r_n", "z_n", "ur_n", "uz_n", "R_z",
               "r_j", "z_b", "Q_j", "V_j", "z_tip", "uz_tip",
               "r_jd", "z_bd", "Q_jd", "V_jd", "z_tipd", "uz_tipd",
               "ell", "h_focus", "h_near", "focus_radius", "U", "volume", "kinetic_energy",
               "momentum_z", "potential_energy", "surface_energy", "dissipation", "area",
               "remesh_count", "wall_s", "R_tip", "R_tipd", "S", "fold_score", "fold_gap",
               "guess_ratio", "newton_iters", "newton_dx", "newton_du", "nonfinite_solves",
               "chart_fallbacks", "chart_offset", "repaired_elements", "backtracked_updates",
               "tau", "internal_time", "time_offset", "substeps", "rescues", "newton_tol",
               "precision_ratio", "disk_power", "edge_power") + GAS_COLUMNS + (
               "z_n_fit", "trims", "openings", "trims_up", "trims_down", "z_tipd_ballistic",
               "pit_score", "pits", "axis_margin", "disk_trims", "removed_tips_at_disk")

    def __init__(self, problem, settings: DriverSettings, out: Path):
        self.pb = problem
        self.s = settings
        self.out = Path(out)
        self.state = DriverState()
        for sub in ("profiles", "fields", "states"):
            (self.out / sub).mkdir(parents=True, exist_ok=True)
        self._rows = (self.out / "collapse.txt").open("a", buffering=1)
        if (self.out / "collapse.txt").stat().st_size == 0:
            self._rows.write("# " + "\t".join(self.COLUMNS) + "\n")
        self._events = (self.out / "events.jsonl").open("a", buffering=1)
        self._fold_refusal: str | None = None  # why the last merge or opening was refused
        self._deferred: dict = {}  # per jet: the last trim-deferred reason recorded
        # per jet: the state (step, rebuild count) and trigger at which its trim was last deferred;
        # the same state gives the same refusal, so it is not planned again
        self._deferred_at: dict = {}
        # per jet: the last refused pit closure recorded, and the state it was refused at
        self._pit_refused: dict = {}
        self._pit_refused_at: dict = {}

    # ------------------------------------------------------------------ measurement

    def _t(self) -> float:
        return self.pb.time()

    def _tau(self) -> float:
        """Time since the cut, from the split of the absolute time on both sides; NaN before it."""
        st = self.state
        if st.phase != "post":
            return math.nan
        if not math.isfinite(st.cut_offset):
            return self._t() - st.t_cut
        return elapsed(self.pb.time_offset, self.pb.internal_time(), st.cut_offset,
                       st.cut_internal)

    def _flux(self, r_j: float, z_b: float) -> tuple[float, float]:
        if not (r_j > 0 and math.isfinite(r_j)):
            return math.nan, math.nan
        rr, ww = gauss_disc_points(r_j)
        _, uz, found = self.pb.velocity_at([(r, z_b) for r in rr])
        if not found or not np.all(np.isfinite(uz)):
            return math.nan, math.nan
        q = float(np.sum(ww * uz))
        return q, q / (math.pi * r_j**2)

    def measure(self) -> dict:
        s, st = self.s, self.state
        chains = self.pb.chains()
        m: dict = {"time": self._t(), "z_disk": self.pb.phys.disk_height(self._t()),
                   "tau": self._tau(), "internal_time": self.pb.internal_time(),
                   "time_offset": self.pb.time_offset}
        # before the gas tables are rebuilt: the gas power and force are those of the tables that
        # drove the step just taken
        obs = self.pb.observables()
        nan = math.nan
        for k in ("r_n", "z_n", "ur_n", "uz_n", "R_z", "z_n_fit", "r_j", "z_b", "Q_j", "V_j",
                  "z_tip", "uz_tip", "r_jd", "z_bd", "Q_jd", "V_jd", "z_tipd", "uz_tipd", "R_tip",
                  "R_tipd"):
            m[k] = nan
        m["neck_index"] = -1
        if st.phase == "pre":
            c = chains[0]
            neck = find_neck(c)
            if neck is not None:
                m.update(r_n=neck.r_n, z_n=neck.z_n, ur_n=neck.ur_n, uz_n=neck.uz_n, R_z=neck.R_z,
                         z_n_fit=neck.z_fit, neck_index=neck.index)
            ell = min(m["r_n"], 1.0) if math.isfinite(m["r_n"]) else 1.0
            ell_rate = ell
            m["rate_key"] = "pre"  # the neck radius, or 1 before a neck is found
            self._measure_gas(c, m)
        else:
            lower, upper = chains
            ref = s.r_cut if s.r_cut is not None else s.h_floor
            up = jet_base(upper, r_search=0.5, rise_tol=s.rise_tol_factor * ref, upward=True)
            dn = jet_base(lower.reversed(), r_search=0.5, rise_tol=s.rise_tol_factor * ref,
                          upward=False)
            m.update(z_tip=up.z_tip, uz_tip=up.uz_tip, z_tipd=dn.z_tip, uz_tipd=dn.uz_tip)
            m["up_born"], m["down_born"] = up.jet_born, dn.jet_born
            if up.jet_born:
                q, v = self._flux(up.r_j, up.z_b)
                m.update(r_j=up.r_j, z_b=up.z_b, Q_j=q, V_j=v)
            if dn.jet_born:
                q, v = self._flux(dn.r_j, dn.z_b)
                m.update(r_jd=dn.r_j, z_bd=dn.z_b, Q_jd=q, V_jd=v)
            down = lower.reversed()
            m["R_tip"] = tip_curvature_radius(upper)
            m["R_tipd"] = tip_curvature_radius(down)
            m["z_tipd_ballistic"] = self._removed_tip_height(m["tau"])[0]
            m["up_index"], m["down_index"] = up.index, dn.index
            # Mesh scale: the jet-base radii and the tip radii (resolved down to elements_per_scale
            # floor elements), never above the cut radius and never below post_scale_floor r_cut.
            scale_floor = self._scale_floor()
            tip_floor = max(s.elements_per_scale * s.h_floor, scale_floor)
            ell, ell_rate = post_cut_scales((m["r_j"], m["r_jd"]), (m["R_tip"], m["R_tipd"]),
                                            ref=ref, tip_floor=tip_floor, scale_floor=scale_floor)
            # the rate scale is the smallest jet-base radius: its definition changes with the set of
            # bases present, and with every merge (which restarts the history)
            m["rate_key"] = (f"post:{'u' if math.isfinite(m['r_j']) else '-'}"
                             f"{'d' if math.isfinite(m['r_jd']) else '-'}:"
                             f"{st.merges + st.openings}")
        m["ell"] = ell
        m["ell_rate"] = ell_rate
        h_focus = float(np.clip(ell / s.elements_per_scale, s.h_floor,
                                self.pb.mesh_settings.h_interface))
        m["h_focus"] = h_focus
        radius = max(s.focus_factor * ell, 4 * h_focus)
        if st.phase == "post":
            # the whole thin part of both jets and their bases
            radius = max(radius, s.focus_factor * max(m["r_j"] if math.isfinite(m["r_j"]) else 0,
                                                      m["r_jd"] if math.isfinite(m["r_jd"]) else 0))
        m["focus_radius"] = radius
        spacing, speeds, strain = [], [1.0], [0.0]
        for c in chains:
            sel = c.r <= radius
            seg = np.hypot(np.diff(c.r), np.diff(c.z))
            near = sel[1:] & sel[:-1]
            if near.any():
                spacing.extend(seg[near].tolist())
                du = np.hypot(np.diff(c.ur), np.diff(c.uz))
                strain.append(float(np.max(du[near] / np.maximum(seg[near], 1e-300))))
            if sel.any():
                speeds.append(float(np.max(np.hypot(c.ur[sel], c.uz[sel]))))
        # rate at which the free surface near the axis is stretched or compressed: the mesh
        # follows the surface, so its rigid translation (a fast jet tip) does not distort it
        m["S"] = max(strain)
        # interface nodes include the midside nodes of the quadratic elements: an element is
        # two node spacings long
        m["h_near"] = 2.0 * float(np.median(spacing)) if len(spacing) >= 3 else math.nan
        m["fold_score"], m["fold_gap"], m["fold_r"], m["fold_z"] = math.inf, math.nan, math.nan, math.nan
        m["fold"] = None
        m["pit_score"], m["tip_folds"] = math.inf, {}
        if st.phase == "post":
            for k, c in enumerate(chains):
                f = fold_gap(c.r, c.z, r_max=radius)
                if f.score < m["fold_score"]:
                    m["fold_score"], m["fold_gap"], m["fold_r"], m["fold_z"] = f.score, f.gap, f.r, f.z
                    m["fold"] = (k, f.i, f.j)
            # each chain against its own mirror image through its tip on the axis: a pit whose
            # wall closes onto the axis (module docstring, Pits at the jet tips)
            for jet, c in (("upward", chains[1]), ("downward", chains[0].reversed())):
                f = axis_fold(c.r, c.z, r_max=radius, stop=s.fold_stop, upward=jet == "upward")
                m["tip_folds"][jet] = f
                m["pit_score"] = min(m["pit_score"], f.score)
        # the guard against a free surface across the axis (module docstring, Axis guard)
        m["axis_margin"], m["axis_crossing"] = axis_crossings(chains, s.axis_tolerance,
                                                              post=st.phase == "post")
        m["U"] = max(speeds)
        # the largest |z| of the moving boundary nodes whose positions set the mesh velocity of the
        # disk and the free surface (bulk nodes deeper in the container have coarser coordinates,
        # but move more slowly; the measure is that of the disk and the free surface)
        m["z_extent"] = max([abs(m["z_disk"])]
                            + [float(np.max(np.abs(c.z))) for c in chains if len(c.z)])
        m.update(obs)
        for k in ("gas_power", "gas_force_z", "gas_power_next"):
            m.setdefault(k, 0.0)
        m["edge_power"] = edge_power(chains[0], self.pb.phys.surface_tension)
        m["surface_energy"] = self.pb.phys.surface_tension * obs["area"]
        m["remesh_count"] = self.pb.remesh_count
        m["chains"] = chains
        return m

    def _measure_gas(self, chain: Chain, m: dict) -> None:
        """Rebuild the gas tables from the pre-pinch chain and record the gas diagnostics in
        ``m`` (module docstring, Gas); records a ``gas-start`` event for a first table."""
        gas = getattr(self.pb, "gas", None)
        if gas is None:
            return
        was_choked = gas.choked  # the regime of the last table (a restored state's included)
        info = gas.update(chain, m["time"], self.pb.phys.disk_speed(m["time"]),
                          r_n=m["r_n"], z_n=m["z_n"], ur_n=m["ur_n"])
        m.update({k: v for k, v in info.items() if k != "started"})
        m["gas_valid"], m["gas_reason"] = gas.valid, gas.reason
        # the power of the rebuilt tables, which drive the next step
        m["gas_power_next"] = self.pb.gas_power() if gas.on else 0.0
        if info["started"]:
            self._event("gas-start", m, applied=gas.on, starts=gas.starts,
                        mach_neck=info["mach_neck"])
        if gas.choked != was_choked:
            self._event("gas-choked" if gas.choked else "gas-unchoked", m,
                        mach_neck=info["mach_neck"], p_cav=info["p_cav"],
                        mdot_neck=info["mdot_neck"], Q_neck=info["Q_neck"],
                        clamped_sections=gas.clamped)

    def _scale_floor(self) -> float:
        """The smallest local scale resolved after the cut: ``post_scale_floor r_cut``."""
        s = self.s
        return s.post_scale_floor * s.r_cut if s.r_cut is not None else 0.0

    def _free_flight(self, tip, tau: float) -> tuple[float, float]:
        """Height and axial speed at ``tau`` of a removed tip ``[tau_0, z_0, u_0]`` in free flight
        under gravity: ``z_0 + u_0 s - s^2/(2 Fr)`` and ``u_0 - s/Fr``, ``s = tau - tau_0``."""
        t0, z0, u0 = (float(x) for x in tip)
        s, g = tau - t0, self.pb.phys.gravity
        return z0 + u0 * s - 0.5 * g * s * s, u0 - g * s

    def _removed_tip_height(self, tau: float) -> tuple[float, list | None]:
        """The lowest free-flight height at ``tau`` of the removed downward tips, with that tip's
        record ``[tau_0, z_0, u_0]``; ``(NaN, None)`` without one."""
        tips = self.state.removed_downward_tips
        if not tips or not math.isfinite(tau):
            return math.nan, None
        heights = [self._free_flight(tip, tau)[0] for tip in tips]
        k = int(np.argmin(heights))
        return float(heights[k]), list(tips[k])

    def _record_removed_tip(self, m: dict) -> dict | None:
        """Keep the downward tip of ``m`` (just before a trim of the downward jet) for the
        free-flight estimate. With ``disk_contact = "stop"`` only the lowest of these tips matters
        (the stop at the disk): a new tip is not kept when a tip kept already lies no higher and
        moves down no slower (it then leads it at every later time), and tips the new one so
        dominates are dropped. With ``"trim"`` every removed tip is kept until it reaches the disk,
        where each is recorded (:meth:`_removed_tips_at_disk`). Returns the record for the trim
        event, or None when the tip is not measured."""
        tau, z0, u0 = m.get("tau"), m.get("z_tipd"), m.get("uz_tipd")
        if not all(isinstance(v, float) and math.isfinite(v) for v in (tau, z0, u0)):
            return None
        st = self.state
        if self.s.disk_contact == "trim":
            st.removed_downward_tips = list(st.removed_downward_tips) + [[tau, z0, u0]]
            return {"tau": tau, "z_tip": z0, "uz_tip": u0, "kept": True,
                    "removed_tips_kept": len(st.removed_downward_tips)}
        moved = [self._free_flight(tip, tau) for tip in st.removed_downward_tips]
        led = any(z <= z0 and u <= u0 for z, u in moved)
        if not led:
            st.removed_downward_tips = [
                tip for tip, (z, u) in zip(st.removed_downward_tips, moved)
                if not (z0 <= z and u0 <= u)] + [[tau, z0, u0]]
        return {"tau": tau, "z_tip": z0, "uz_tip": u0, "kept": not led,
                "removed_tips_kept": len(st.removed_downward_tips)}

    # ------------------------------------------------------------------ records

    def _event(self, kind: str, m: dict, **extra):
        rec = {"event": kind, "step": self.state.step, "time": m.get("time", self._t())}
        for k in ("tau", "r_n", "z_n", "r_j", "z_b", "r_jd", "z_bd", "ell", "h_near", "h_focus"):
            v = m.get(k)
            if isinstance(v, float) and math.isfinite(v):
                rec[k] = v
        rec.update(extra)
        self._events.write(json.dumps(rec, default=float) + "\n")

    def _solver_health(self) -> dict:
        pb = self.pb
        solver = getattr(pb, "_lasolver", None)
        rejections = getattr(solver, "rejections", None)
        chart = getattr(pb, "interface_chart", None)
        dx, du = getattr(pb, "last_newton_update", (math.nan, math.nan))
        return {"guess_ratio": float(getattr(pb, "last_guess_ratio", math.nan)),
                "newton_iters": int(getattr(pb, "last_newton_iterations", 0)),
                "newton_dx": float(dx), "newton_du": float(du),
                "nonfinite_solves": sum(rejections.values()) if rejections else 0,
                "chart_fallbacks": chart.fallbacks if chart is not None else 0,
                "chart_offset": float(chart.last_offset) if chart is not None else math.nan,
                "repaired_elements": int(getattr(pb, "repaired_elements", 0)),
                "backtracked_updates": int(getattr(pb, "backtracked_updates", 0))}

    def _after_rebuild(self, m: dict, kind: str):
        """Record a repair of folded elements, and any refused chart projection, of the rebuild
        just made."""
        pb = self.pb
        repair = getattr(pb, "last_repair", None)
        if repair:
            self._event("mesh-repair", m, rebuild=kind, **repair)
            pb.last_repair = None
        chart = getattr(pb, "interface_chart", None)
        if chart is not None and chart.fallbacks > self.state.chart_fallbacks_seen:
            self._event("chart-fallback", m, rebuild=kind, fallbacks=chart.fallbacks,
                        reason=chart.last_fallback)
            self.state.chart_fallbacks_seen = chart.fallbacks

    def _write_row(self, m: dict, dt: float, wall: float, step: dict | None = None):
        st = self.state
        vals = {"step": st.step, "dt": dt, "phase": 0 if st.phase == "pre" else 1, "wall_s": wall,
                "rescues": st.rescues, "trims": st.trims, "openings": st.openings,
                "trims_up": st.trims_up, "trims_down": st.trims_down, "pits": st.pits,
                "disk_trims": st.disk_trims, "removed_tips_at_disk": st.removed_tips_at_disk,
                "newton_tol": float(getattr(self.pb, "last_solve_tolerance", math.nan))}
        vals.update(self._solver_health())
        vals.update(step or {"substeps": 0, "precision_ratio": math.nan})
        row = []
        for k in self.COLUMNS:
            v = vals[k] if k in vals else m.get(k, math.nan)
            row.append(f"{v:.16e}" if isinstance(v, float) else str(v))
        self._rows.write("\t".join(row) + "\n")

    def _snapshot(self, m: dict, reason: str):
        st = self.state
        name = f"profile_{st.snapshots:05d}"
        header = {"time": m["time"], "phase": st.phase, "reason": reason, "step": st.step,
                  "z_disk": m["z_disk"], "t_cut": st.t_cut,
                  "time_offset": m.get("time_offset"), "internal_time": m.get("internal_time"),
                  "chains": [len(c) for c in m["chains"]]}
        for k in ("tau", "r_n", "z_n", "ur_n", "R_z", "r_j", "z_b", "V_j", "r_jd", "z_bd", "V_jd",
                  "ell"):
            v = m.get(k)
            header[k] = v if isinstance(v, float) and math.isfinite(v) else None
        with (self.out / "profiles" / f"{name}.txt").open("w") as fh:
            fh.write("# " + json.dumps(header) + "\n")
            fh.write("# chain\tr\tz\tu_r\tu_z\n")
            for k, c in enumerate(m["chains"]):
                for a, b, cc, d in zip(c.r, c.z, c.ur, c.uz):
                    fh.write(f"{k}\t{a:.16e}\t{b:.16e}\t{cc:.16e}\t{d:.16e}\n")
        st.snapshots += 1
        st.last_snapshot_t = m["time"]
        st.last_snapshot_ell = m["ell"]
        if self.s.field_snapshots:
            self._field_snapshot(m, reason)

    def _field_snapshot(self, m: dict, reason: str):
        st = self.state
        try:
            cache = self.pb.get_cached_mesh_data("liquid", nondimensional=True, tesselate_tri=True)
            xy = cache.get_coordinates()
            tri = np.asarray(cache.elem_indices)
            data = {k: cache.get_data(k) for k in ("velocity_x", "velocity_y", "pressure")}
        except Exception as exc:  # visualisation output must never stop the run
            self._event("field-snapshot-failed", m, error=repr(exc))
            return
        np.savez_compressed(
            self.out / "fields" / f"field_{st.fields:05d}.npz",
            time=m["time"], tau=m.get("tau", math.nan), time_offset=m.get("time_offset", math.nan),
            internal_time=m.get("internal_time", math.nan), phase=st.phase, reason=reason,
            z_disk=m["z_disk"],
            x=xy[0].astype(np.float32), y=xy[1].astype(np.float32), tri=tri.astype(np.int32),
            ur=np.asarray(data["velocity_x"], dtype=np.float32),
            uz=np.asarray(data["velocity_y"], dtype=np.float32),
            p=np.asarray(data["pressure"], dtype=np.float32))
        st.fields += 1

    def _maybe_snapshot(self, m: dict, forced: str | None = None):
        s, st = self.s, self.state
        dt_snap = s.snapshot_dt if st.phase == "pre" else s.snapshot_dt_post
        if forced is not None:
            self._snapshot(m, forced)
        elif m["time"] - st.last_snapshot_t >= dt_snap:
            self._snapshot(m, "time")
        elif (math.isfinite(st.last_snapshot_ell) and m["ell"] > 0
              and abs(math.log10(m["ell"] / st.last_snapshot_ell)) >= s.snapshot_decades):
            self._snapshot(m, "scale")

    def save_state(self, label: str = "state"):
        st = self.state
        path = self.out / "states" / f"{label}_{st.states:04d}.dump"
        self.pb.save_state(str(path), quiet=True)
        meta = asdict(st)
        tmpl = self.pb.active_mesh_template()
        focus = tmpl.focus
        gas = getattr(self.pb, "gas", None)
        if gas is not None:
            meta["gas"] = gas.state()
        meta.update(time=self._t(), time_offset=self.pb.time_offset,
                    internal_time=self.pb.internal_time(), remesh_count=self.pb.remesh_count,
                    pinched=tmpl.pinched,
                    focus=None if focus is None else {"size": focus.size, "radius": focus.radius,
                                                      "grading": focus.grading})
        path.with_suffix(".json").write_text(json.dumps(meta, default=float, indent=1))
        st.states += 1
        st.last_state_t = self._t()

    def restore(self, meta: dict):
        """Continue the bookkeeping of the run that wrote a state (its JSON beside the dump).

        pyoomph restores its own time and, for a state that holds it, the offset ``T``; a state
        written before the offset existed has ``T = 0``. The metadata must agree: a state whose
        offset differs from its JSON is refused rather than moved to another absolute time. The
        gas continues from the tables and cavity the state holds; its pressure follows the phase,
        never the state: it is switched off for any state written after the cut (module
        docstring, Gas)."""
        st = self.state
        expected = float(meta.get("time_offset", 0.0))
        if self.pb.time_offset != expected:
            raise ValueError(f"the loaded state has the time offset {self.pb.time_offset!r}, its "
                             f"metadata {expected!r}: the dump and the JSON do not belong together")
        for k in DriverState.__dataclass_fields__:
            if k in meta:
                setattr(st, k, meta[k])
        if st.phase == "post" and not math.isfinite(st.cut_offset):
            # a state written before the split was recorded at the cut: its cut time is absolute
            st.cut_offset, st.cut_internal = float(st.t_cut), 0.0
        st.states = 0
        st.snapshots = 0
        st.fields = 0
        st.last_state_t = self._t()
        self.pb.remesh_count = int(meta.get("remesh_count", 0))
        tmpl = self.pb.active_mesh_template()
        tmpl.pinched = bool(meta.get("pinched", st.phase == "post"))
        gas = getattr(self.pb, "gas", None)
        if gas is not None:
            if meta.get("gas") is not None:
                gas.load(meta["gas"])
            if st.phase == "post":
                gas.switch_off()
        focus = meta.get("focus")
        if focus:
            from .mesh import Focus
            tmpl.focus = Focus(size=float(focus["size"]), radius=float(focus["radius"]),
                               grading=float(focus["grading"]))
        rec = {"event": "restart", "time": self._t(), "phase": st.phase, "step": st.step,
               "pinched": tmpl.pinched, "focus": focus, "time_offset": self.pb.time_offset,
               "internal_time": self.pb.internal_time()}
        if gas is not None:
            rec["gas_on"] = gas.on
        if "time" in meta and meta["time"] != self._t():
            rec["time_in_metadata"] = meta["time"]
        self._events.write(json.dumps(rec, default=float) + "\n")

    # ------------------------------------------------------------------ resolution

    def _set_focus(self, size: float, m: dict):
        from .mesh import Focus
        self.pb.active_mesh_template().focus = Focus(size=size, radius=m["focus_radius"],
                                                     grading=self.s.focus_grading)

    def _maybe_remesh(self, m: dict) -> bool:
        s, st = self.s, self.state
        if m["ell"] >= s.focus_start or not math.isfinite(m["h_near"]):
            return False
        if st.step - st.last_remesh_step < s.min_steps_between_remesh:
            return False
        target = m["h_focus"]
        if m["h_near"] > s.refine_ratio * target:
            size = max(target, m["h_near"] / s.max_refine_factor)
        elif m["h_near"] < s.coarsen_ratio * target:
            size = min(target, s.max_coarsen_factor * m["h_near"])
        else:
            return False
        self._set_focus(size, m)
        self.pb.force_remesh()
        self._after_rebuild(m, "resolution")
        st.last_remesh_step = st.step
        after = self.measure()
        self._event("remesh", m, focus_size=size, h_near_before=m["h_near"],
                    h_near_after=after["h_near"], focus_radius=m["focus_radius"])
        return True

    # ------------------------------------------------------------------ the cut

    def _cut(self, m: dict) -> dict:
        s, st, pb = self.s, self.state, self.pb
        before = {k: m[k] for k in ("volume", "kinetic_energy", "momentum_z", "potential_energy",
                                    "surface_energy", "area")}
        self.save_state("precut")
        self._snapshot(m, "precut")
        c = m["chains"][0]
        q_c = cavity_wall_flux(c)
        # the element size of the rebuild, and about the spacing of the caps' points
        h_cut = max(s.h_floor, min(m["h_focus"], s.r_cut / s.elements_per_scale))
        try:
            plan = plan_cut(c.r, c.z, m["neck_index"], s.r_cut, spacing=h_cut)
        except ValueError as exc:
            self._event("cut-deferred", m, error=str(exc))
            return m
        gas = getattr(pb, "gas", None)
        if gas is not None and gas.on:
            # declared: no gas pressure after the cut
            gas.switch_off()
            self._event("gas-off", m, why="cut", mach_neck=m.get("mach_neck", math.nan))
        tmpl = pb.active_mesh_template()
        tmpl.pending_cut = plan
        self._set_focus(h_cut, m)
        # Across the cut the interface chart restarts on each new chain, so locate interface and
        # axis nodes in the old bulk by position; nodes in the former gas get pyoomph's blend.
        pb.force_remesh(interpolator=self._located_interpolator())
        self._after_rebuild(m, "cut")
        # Nodes in the former gas thread took the nearest wall velocity, an inward u_r right up to
        # the axis where it must vanish; the first solve would turn that line sink into a singular
        # axial plug. Taper it like the stagnation-point flow that replaces the closing neck.
        ke_transfer = pb.observables()["kinetic_energy"]
        tapered = pb.taper_cut_velocity(*plan.neck) if s.cut_taper else 0
        ke_tapered = pb.observables()["kinetic_energy"]
        st.dt_event = self._event_dt(m)
        pb.assign_initial_values_impulsive(st.dt_event)
        pb.timestepper.set_num_unsteady_steps_done(0)
        # restart pyoomph's time at the cut, so that it measures the time since the cut
        info = pb.rebase_time()
        st.rebases += 1
        self._event("time-rebase", m, dt=st.dt_event, rebases=st.rebases, at="cut", **info)
        st.phase = "post"
        st.t_cut = self._t()
        st.cut_offset, st.cut_internal = pb.time_offset, pb.internal_time()
        st.restart_bdf1 = True
        st.dt_prev = st.dt_event
        st.last_remesh_step = st.step
        st.ell_prev = math.nan
        after = self.measure()
        rec = {"r_cut": s.r_cut, "scale_floor": self._scale_floor(), "time_at_cut": m["time"],
               "r_n_at_cut": m["r_n"], "z_n_at_cut": m["z_n"], "z_n_fit_at_cut": m["z_n_fit"],
               "ur_n_at_cut": m["ur_n"], "R_z_at_cut": m["R_z"],
               "z_lower_tip": plan.z_lower_tip, "z_upper_tip": plan.z_upper_tip,
               "r_splice_lower": plan.r_splice_lower, "r_splice_upper": plan.r_splice_upper,
               "removed_nodes": plan.removed_nodes, "gas_volume_removed": plan.gas_volume_removed,
               "tapered_nodes": tapered, "kinetic_energy_transferred": ke_transfer,
               "kinetic_energy_tapered": ke_tapered,
               "before": before,
               "after": {k: after[k] for k in before},
               # Gekle's jet-base model input along the cavity wall just before the cut
               "q_c": dict(definition="cavity wall from the disk edge while z < 0, before the cut: "
                                      "q_u = -r u_r; q_t = -R dR/dt at fixed height",
                           **q_c)}
        (self.out / "cut_diagnostics.json").write_text(json.dumps(rec, indent=1, default=float))
        self._event("cut", m, **{k: v for k, v in rec.items() if not isinstance(v, dict)})
        self._snapshot(after, "postcut")
        self.save_state("postcut")
        return after

    def _event_dt(self, m: dict) -> float:
        """The BDF1 step after a cut or merge: ``dt_cut``, or less where the focus region moves
        faster (a cut near 1e-6 needs steps of order 1e-12)."""
        s = self.s
        u, h = m.get("U", math.nan), m.get("h_focus", math.nan)
        if math.isfinite(u) and u > 0 and math.isfinite(h) and h > 0:
            return min(s.dt_cut, s.event_courant * h / u)
        return s.dt_cut

    def _event_step(self, m: dict) -> float:
        """The BDF1 step to take now after a cut or merge: the event step, raised to the smallest
        step the coordinates resolve when that is still within the strain limit (a step below it
        would end the run on the precision stop for a reason that has nothing to do with the
        flow); otherwise the event step, which the precision stop then refuses."""
        st, s = self.state, self.s
        dt = st.dt_event if math.isfinite(st.dt_event) else s.dt_cut
        if s.precision_limit:
            floor = self._smallest_step(m)
            strain = s.courant / max(m.get("S", math.nan), 1e-300) if math.isfinite(
                m.get("S", math.nan)) else math.inf
            if dt < floor <= strain:
                self._event("event-step-raised", m, dt_event=dt, dt=floor, strain_limit=strain)
                dt = floor
        return dt

    def _located_interpolator(self):
        """pyoomph's interpolator, locating free-surface and axis nodes in the old bulk mesh by
        position: needed whenever the free surface changes topology, so its chart does too. Corners
        of the new interfaces that the old mesh does not have (the free surface on the axis, created
        by the cut) are left out of the transfer (:func:`corners_missing_from`)."""
        base = self.pb.mesh_interpolator

        class LocatedInterpolator(base):
            def __init__(self, old, new):
                super().__init__(old, new)
                self.bulk_locate_boundaries |= {"interface", "axis"}

            def interpolate(self):
                hidden = [(imsh, corner, imsh._interfacemeshes.pop(corner))
                          for imsh, corner in corners_missing_from(self.old, self.new)]
                try:
                    return super().interpolate()
                finally:
                    for imsh, corner, mesh in hidden:
                        imsh._interfacemeshes[corner] = mesh

        return LocatedInterpolator

    def _refuse_fold(self, m: dict, why: str, **extra) -> None:
        """Record a refused merge or opening. The fold is left as it is, and the run stops on it
        (``self-contact-approach``) with ``why`` in the stop record."""
        self._fold_refusal = why
        self._event("fold-refused", m, why=why, **extra)

    @staticmethod
    def _bases(m: dict) -> dict:
        """The jet-base radii and heights of a measurement (None where a jet has no base)."""
        out = {}
        for k in ("r_j", "z_b", "r_jd", "z_bd"):
            v = m.get(k)
            out[k] = float(v) if isinstance(v, float) and math.isfinite(v) else None
        return out

    def _merge(self, m: dict) -> dict | None:
        """Join the two sides of a closing gas fold, removing the trapped gas; None if refused.

        A fold whose gap lies in the liquid is a thinning liquid sheet, not a closing gas gap: it is
        opened (:meth:`_open_sheet`) with ``sheet_open``, and refused otherwise (the run then stops
        there). The liquid that replaces the trapped gas starts at rest: every node inside the
        pocket's polygon is set to rest, except, with ``merge_keep_surface_velocity``, the nodes of
        the new free surface across the former pocket, which keep the velocity transferred to them.
        After the rebuild the history is made impulsive and the next step is a BDF1 step, as after
        the cut.
        """
        s, st, pb = self.s, self.state, self.pb
        if m.get("fold") is None:
            return None
        k, i, j = m["fold"]
        c = m["chains"][k]
        mid = (0.5 * (c.r[i] + c.r[j]), 0.5 * (c.z[i] + c.z[j]))
        _, _, in_liquid = pb.velocity_at([mid])
        if in_liquid:
            if s.sheet_open:
                return self._open_sheet(m, k, i, j, mid)
            self._refuse_fold(m, "liquid sheet", fold_r=mid[0], fold_z=mid[1])
            return None
        if st.merges >= s.max_merges:
            self._refuse_fold(m, "max_merges", fold_r=mid[0], fold_z=mid[1])
            return None
        try:
            plan = plan_merge(c.r, c.z, i, j)
        except ValueError as exc:
            self._refuse_fold(m, str(exc), fold_r=mid[0], fold_z=mid[1])
            return None
        # the loop that is cut off must enclose gas: a liquid lobe would be deleted instead
        probe = interior_points(plan.loop)
        if len(probe):
            ur, _, _ = pb.velocity_at([tuple(q) for q in probe])
            if np.any(np.isfinite(ur)):
                self._refuse_fold(m, "liquid lobe", fold_r=mid[0], fold_z=mid[1])
                return None
        before = {key: m[key] for key in self._BUDGETS}
        chains = [list(zip(map(float, ch.r), map(float, ch.z))) for ch in m["chains"]]
        chains[k] = plan.chain
        tmpl = pb.active_mesh_template()
        tmpl.pending_chains = chains
        self._set_focus(m["h_focus"], m)
        pb.force_remesh(interpolator=self._located_interpolator())
        self._after_rebuild(m, "merge")
        # The pocket held gas, no mass and no momentum: its new liquid starts at rest, so the merge
        # is an inelastic contact rather than a source of kinetic energy.
        ke_transfer = pb.observables()["kinetic_energy"]
        keep = s.merge_keep_surface_velocity
        stilled = pb.still_liquid_in(plan.loop, keep_surface=keep)
        ke_stilled = pb.observables()["kinetic_energy"]
        self._restart_impulsive(m)
        st.merges += 1
        st.merged_gas += plan.gas_volume
        after = self.measure()
        self._event("fold-merge", m, chain=k, fold_r=mid[0], fold_z=mid[1], gap=m["fold_gap"],
                    gas_volume=plan.gas_volume, removed_nodes=plan.removed, merges=st.merges,
                    stilled_nodes=stilled, surface_velocity_kept=keep,
                    kinetic_energy_transferred=ke_transfer, kinetic_energy_stilled=ke_stilled,
                    base_before=self._bases(m), base_after=self._bases(after),
                    before=before, after={key: after[key] for key in self._BUDGETS})
        return after

    def _restart_impulsive(self, m: dict):
        """After an event rebuild: an impulsive history and a BDF1 step of :meth:`_event_dt`."""
        st, pb = self.state, self.pb
        st.dt_event = self._event_dt(m)
        pb.assign_initial_values_impulsive(st.dt_event)
        pb.timestepper.set_num_unsteady_steps_done(0)
        st.restart_bdf1 = True
        st.dt_prev = st.dt_event
        st.last_remesh_step = st.step
        st.ell_prev = math.nan

    _BUDGETS = ("volume", "kinetic_energy", "momentum_z", "potential_energy", "surface_energy",
                "area")
    # an event point or sample outside the liquid but within this many node spacings of the old
    # free surface may lie between the polyline through the surface nodes and the curved surface
    # of the quadratic elements; it is counted but does not refuse the event
    SLIVER = 0.25

    def _sliver(self, surface) -> float:
        """``SLIVER`` times the median node spacing of the polyline ``surface``."""
        P = np.asarray(surface, dtype=float).reshape(-1, 2)
        if len(P) < 2:
            return 0.0
        return self.SLIVER * float(np.median(np.hypot(*np.diff(P, axis=0).T)))

    def _points_outside(self, points, surface, tol: float) -> tuple[int, int]:
        """``(outside, far)``: how many of ``points`` lie outside the liquid, and how many of those
        lie farther than ``tol`` from the polyline ``surface``."""
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        if not len(pts):
            return 0, 0
        ur, _, _ = self.pb.velocity_at([tuple(q) for q in pts])
        out = ~np.isfinite(np.asarray(ur, dtype=float))
        if not out.any():
            return 0, 0
        far = polyline_distance(pts[out], surface) > tol if surface is not None else out[out]
        return int(out.sum()), int(np.sum(far))

    def _region_content(self, loop, surface=None, tol: float = 0.0) -> dict:
        """Volume, axial momentum and kinetic energy of the liquid in the solid swept by the closed
        polygon ``loop``, from the current fields (:func:`~gravity_collapse.liquidevents.
        region_samples`), as sampled quantities.

        Samples outside the liquid are left out of these sums; they are counted, with their volume
        (``gas_volume_sampled``: gas the event would turn into liquid). Those farther than ``tol``
        from the old free surface ``surface`` (a polyline; without it, all of them) are counted
        again (``samples_outside_interior``, ``gas_volume_interior``): nearer ones may lie between
        the polyline through the surface nodes and the curved surface of the elements."""
        pts, w = region_samples(loop)
        rec = {"samples": int(len(pts)), "samples_outside": 0, "samples_outside_interior": 0,
               "volume_sampled": 0.0, "gas_volume_sampled": 0.0, "gas_volume_interior": 0.0,
               "momentum_z": 0.0, "kinetic_energy": 0.0}
        if not len(pts):
            return rec
        ur, uz, _ = self.pb.velocity_at([tuple(q) for q in pts])
        ur, uz = np.asarray(ur, dtype=float), np.asarray(uz, dtype=float)
        ok = np.isfinite(ur) & np.isfinite(uz)
        out = ~ok
        interior = out.copy()
        if out.any() and surface is not None:
            interior[out] = polyline_distance(pts[out], surface) > tol
        rec.update(samples_outside=int(out.sum()), samples_outside_interior=int(interior.sum()),
                   volume_sampled=float(np.sum(w[ok])), gas_volume_sampled=float(np.sum(w[out])),
                   gas_volume_interior=float(np.sum(w[interior])),
                   momentum_z=float(np.sum(w[ok] * uz[ok])),
                   kinetic_energy=float(0.5 * np.sum(w[ok] * (ur[ok] ** 2 + uz[ok] ** 2))))
        return rec

    def _base_points(self, m: dict) -> list[tuple[str, int, int, float, float]]:
        """``(jet, chain, node, r_b, z_b)`` of each jet with a base: the chain (0 lower, 1 upper)
        and the base node in that chain's own order."""
        chains = m.get("chains") or []
        if len(chains) != 2:
            return []
        out = []
        n_lower = len(chains[0])
        down = m.get("down_index", -1)
        for jet, k, idx, r_b, z_b in (
                ("upward", 1, m.get("up_index", -1), m.get("r_j"), m.get("z_b")),
                ("downward", 0, n_lower - 1 - down if down is not None and down >= 0 else -1,
                 m.get("r_jd"), m.get("z_bd"))):
            if (isinstance(r_b, float) and math.isfinite(r_b) and isinstance(z_b, float)
                    and math.isfinite(z_b)):
                out.append((jet, k, int(idx), float(r_b), float(z_b)))
        return out

    def _lobe_near_base(self, m: dict, k: int, plan) -> dict | None:
        """Why a lobe about to be deleted from chain ``k`` touches a jet base, or None: a base node
        on the removed part of the chain, or a base point ``(r_b, z_b)`` within the trim clearance
        (``trim_clearance`` times the base radius, at least the post-pinch floor) of the lobe."""
        for jet, chain, idx, r_b, z_b in self._base_points(m):
            clearance = self.s.trim_clearance * max(r_b, self._scale_floor())
            if chain == k and plan.i0 < idx < plan.j0:
                return {"why": f"liquid sheet; the {jet} jet-base node lies on the lobe",
                        "base_node": idx, "i0": plan.i0, "j0": plan.j0}
            d = region_distance((r_b, z_b), plan.lobe)
            if d < clearance:
                return {"why": f"liquid sheet; the lobe lies within the clearance of the {jet} "
                               "jet base", "base_distance": d, "clearance": clearance}
        return None

    def _open_sheet(self, m: dict, k: int, i: int, j: int, mid) -> dict | None:
        """Open the thin liquid sheet between nodes ``i < j`` of chain ``k`` where its faces are
        closest (:func:`~gravity_collapse.liquidevents.plan_opening`); None if refused.

        The lobe beyond the cut is isolated liquid (in three dimensions an annulus detached from
        the sheet) and is deleted, with its volume, axial momentum and kinetic energy recorded. The
        opening is refused when the lobe's polygon crosses itself, a jet-base node lies on the
        removed part of the chain or a jet base lies within the trim clearance of the lobe, the
        lobe is not liquid at its interior probe points, it is thicker than a sheet (inscribed
        radius above ``open_thickness`` gaps), a point of the bridge closing the cut lies outside
        the liquid, or a sample of the lobe does (points within ``SLIVER`` node spacings of the old
        surface excepted). The removed liquid (the lobe's exact polygon volume, with its sampled
        volume) and the gas the opening would turn into liquid (the sampled volume of lobe samples
        outside the liquid) are recorded separately, with the jet-base radii and heights before
        and after. After the rebuild the history restarts impulsively, as after a merge."""
        s, st, pb = self.s, self.state, self.pb
        where = {"fold_r": float(mid[0]), "fold_z": float(mid[1]), "gap": m.get("fold_gap")}
        if st.openings >= s.max_openings:
            self._refuse_fold(m, "liquid sheet; max_openings", **where)
            return None
        c = m["chains"][k]
        try:
            plan = plan_opening(c.r, c.z, i, j)
        except LobeCrossing as exc:
            # what the crossing lobe holds: liquid it would remove, gas it would make liquid
            bad = exc.plan
            lobe = {"volume_net": bad.volume,
                    **self._region_content(bad.lobe, bad.surface, self._sliver(bad.surface))}
            self._refuse_fold(m, f"liquid sheet; {exc}", **where, lobe=lobe)
            return None
        except ValueError as exc:
            self._refuse_fold(m, f"liquid sheet; {exc}", **where)
            return None
        near = self._lobe_near_base(m, k, plan)
        if near is not None:
            why = near.pop("why")
            self._refuse_fold(m, why, **where, **near, bases=self._bases(m))
            return None
        probe = interior_points(plan.lobe)
        ur, _, _ = pb.velocity_at([tuple(q) for q in probe]) if len(probe) else ([], None, None)
        if not len(probe) or not np.all(np.isfinite(ur)):
            self._refuse_fold(m, "liquid sheet; the lobe is not liquid throughout", **where)
            return None
        if plan.inradius > s.open_thickness * plan.gap:
            self._refuse_fold(m, "liquid sheet; the lobe is thicker than a sheet",
                              inradius=plan.inradius, sheet_gap=plan.gap, **where)
            return None
        tol = self._sliver(plan.surface)
        near_surface = np.column_stack([c.r, c.z])[max(0, plan.i0 - 4):plan.j0 + 5]
        bridge_out, bridge_far = self._points_outside(plan.bridge, near_surface, tol)
        if bridge_far:
            self._refuse_fold(m, "liquid sheet; a point of the bridge lies outside the liquid",
                              bridge_points=int(len(plan.bridge)), bridge_outside=bridge_out,
                              bridge_outside_far=bridge_far, **where)
            return None
        lobe = {"volume": plan.volume, **self._region_content(plan.lobe, plan.surface, tol)}
        if lobe["samples_outside_interior"]:
            self._refuse_fold(m, "liquid sheet; samples of the lobe lie outside the liquid",
                              lobe=lobe, **where)
            return None
        before = {key: m[key] for key in self._BUDGETS}
        chains = [list(zip(map(float, ch.r), map(float, ch.z))) for ch in m["chains"]]
        chains[k] = plan.chain
        pb.active_mesh_template().pending_chains = chains
        self._set_focus(m["h_focus"], m)
        pb.force_remesh(interpolator=self._located_interpolator())
        self._after_rebuild(m, "opening")
        self._restart_impulsive(m)
        st.openings += 1
        st.opened_volume += plan.volume
        after = self.measure()
        self._event("sheet-opening", m, chain=k, **where, sheet_gap=plan.gap,
                    inradius=plan.inradius, removed_nodes=plan.removed, openings=st.openings,
                    liquid_removed=plan.volume, liquid_removed_sampled=lobe["volume_sampled"],
                    gas_converted_sampled=lobe["gas_volume_sampled"],
                    bridge_outside=bridge_out, lobe=lobe,
                    base_before=self._bases(m), base_after=self._bases(after),
                    before=before, after={key: after[key] for key in self._BUDGETS})
        return after

    def _handle_folds(self, m: dict, max_per_step: int = 4) -> dict:
        """Join closing gas folds near the axis (the trapped gas removed), or open thin liquid
        sheets, rather than stopping; both jets may close one at the same time. Returns the
        measurement after the last event, or ``m`` unchanged when merging is off or nothing is
        closing, or with the reason in ``m["fold_refused"]`` when an event is refused."""
        s, st = self.s, self.state
        if st.phase != "post" or not s.fold_merge:
            return m
        self._fold_refusal = None
        for _ in range(max_per_step):
            if m["fold_score"] >= s.fold_stop:
                break
            merged = self._merge(m)
            if merged is None:
                if self._fold_refusal is not None:
                    m = dict(m, fold_refused=self._fold_refusal)
                break
            m = merged
        return m

    def _jet_candidates(self, m: dict) -> list[dict]:
        """Each jet after the cut: its chain ordered from its tip, its base node, base radius and
        height (NaN before it is born) and its neck with a wider head (:func:`~gravity_collapse.
        geometry.find_jet_neck`; None without one)."""
        chains = m.get("chains") or []
        if self.state.phase != "post" or len(chains) != 2:
            return []
        lower, upper = chains
        out = []
        for name, chain, idx, r_b, z_b in (
                ("upward", upper, m.get("up_index", -1), m.get("r_j"), m.get("z_b")),
                ("downward", lower.reversed(), m.get("down_index", -1), m.get("r_jd"),
                 m.get("z_bd"))):
            if idx is None or idx < 1:
                continue
            out.append({"jet": name, "chain": chain, "neck": find_jet_neck(chain, idx),
                        "base_index": idx, "r_b": r_b, "z_b": z_b})
        return out

    def _jet_necks(self, m: dict) -> list[dict]:
        """The jets of :meth:`_jet_candidates` that have a neck."""
        return [c for c in self._jet_candidates(m) if c["neck"] is not None]

    def _jet_neck(self, m: dict) -> tuple[float, float, str] | None:
        """Narrowest neck with a wider head on either jet: ``(r_neck, r_head, jet)`` or None."""
        out = None
        for cand in self._jet_necks(m):
            jn = cand["neck"]
            if out is None or jn.r_neck < out[0]:
                out = (jn.r_neck, jn.r_head, cand["jet"])
        return out

    def _neck_stop_limit(self, r_head: float) -> float:
        """The jet-neck stop without trimming: a neck narrower than this stops the run (four
        ``h_floor``, the post-pinch floor, a tenth of the head radius)."""
        s = self.s
        return max(4 * s.h_floor, self._scale_floor(), NECK_STOP_HEAD_FRACTION * r_head)

    def _trim_radius(self, m: dict, cand: dict) -> float:
        """The trim radius of a jet: the largest of the limits of the jet-neck stop it replaces
        (four ``h_floor``, the post-pinch floor and, for a jet with a neck, ``trim_head_fraction``
        of its head radius), ``trim_base_fraction`` of the jet's base radius and ``trim_elements``
        focus element sizes ``h_focus``."""
        s = self.s
        r_b = cand.get("r_b")
        r_b = r_b if isinstance(r_b, float) and math.isfinite(r_b) else 0.0
        h = m.get("h_focus", math.nan)
        h = h if isinstance(h, float) and math.isfinite(h) else s.h_floor
        head = cand["neck"].r_head if cand.get("neck") is not None else 0.0
        return max(4 * s.h_floor, self._scale_floor(), s.trim_head_fraction * head,
                   s.trim_base_fraction * r_b, s.trim_elements * h)

    def _trim_clearance(self, cand: dict) -> float:
        """No cut closer to the jet base (in height) than this."""
        r_b = cand.get("r_b")
        r_b = r_b if isinstance(r_b, float) and math.isfinite(r_b) else 0.0
        return self.s.trim_clearance * max(r_b, self._scale_floor())

    @staticmethod
    def _base_height(cand: dict) -> float:
        """The height of a jet's base: ``z_b``, or that of its base node before it is born."""
        z_b = cand.get("z_b")
        if isinstance(z_b, float) and math.isfinite(z_b):
            return z_b
        return float(cand["chain"].z[cand["base_index"]])

    def _disk_clearance(self, m: dict) -> float:
        """How close to the disk the downward tip may come with ``disk_contact = "trim"``:
        ``max(disk_clearance, disk_clearance_bases r_jd)``, the first term alone while the
        downward jet has no base."""
        s = self.s
        r_jd = m.get("r_jd")
        r_jd = r_jd if isinstance(r_jd, float) and math.isfinite(r_jd) else 0.0
        return max(s.disk_clearance, s.disk_clearance_bases * r_jd)

    def _trim_due(self, m: dict, cand: dict) -> dict | None:
        """Whether a jet is to be trimmed, and why: a neck narrower than its trim radius
        (``"neck"``), or, with ``trim_cap = "radius"``, a stretch next to its base narrower than
        the trim radius and longer than ``trim_length`` base radii (``"length"``), or, with
        ``disk_contact = "trim"``, a downward tip less than the disk clearance
        (:meth:`_disk_clearance`) above the disk (``"disk"``)."""
        s = self.s
        r_trim = self._trim_radius(m, cand)
        jn = cand["neck"]
        if jn is not None and jn.r_neck < r_trim:
            return {"trigger": "neck", "r_trim": r_trim, "segment": None}
        r_b = cand.get("r_b")
        if (s.trim_cap == "radius" and s.trim_length > 0 and isinstance(r_b, float)
                and math.isfinite(r_b) and r_b > 0):
            seg = jet_thin_segment(cand["chain"].r, cand["chain"].z, cand["base_index"], r_trim)
            if seg is not None and seg.length > s.trim_length * r_b:
                return {"trigger": "length", "r_trim": r_trim, "segment": seg}
        z_disk = m.get("z_disk")
        if (cand["jet"] == "downward" and s.disk_contact == "trim" and isinstance(z_disk, float)
                and math.isfinite(z_disk)):
            clearance = self._disk_clearance(m)
            gap = float(cand["chain"].z[0]) - z_disk
            if gap < clearance:
                return {"trigger": "disk", "r_trim": r_trim, "segment": None,
                        "disk_clearance": clearance, "disk_gap": gap}
        return None

    def _handle_trims(self, m: dict, max_per_step: int = 2) -> dict:
        """Trim each jet that is due (:meth:`_trim_due`, :meth:`_trim`), necks first.

        A neck that cannot be trimmed is recorded in ``m["trim_refused"]``, which stops the run
        (``jet-neck-approach``), only when it is narrower than the stop limit the trim replaces
        (:meth:`_neck_stop_limit`), as it would stop the run without trimming. Otherwise, and for
        the length rule, the trim is skipped and the run continues; a ``trim-deferred`` event
        records it (once until the reason changes or the jet is trimmed). Returns the measurement
        after the last trim."""
        s, st = self.s, self.state
        if st.phase != "post" or not s.tip_trim:
            return m
        for _ in range(max_per_step):
            due = []
            for cand in self._jet_candidates(m):
                d = self._trim_due(m, cand)
                if d is not None:
                    due.append((cand, d))
            due.sort(key=lambda cd: (cd[1]["trigger"] != "neck",
                                     cd[0]["neck"].r_neck if cd[1]["trigger"] == "neck" else 0.0))
            trimmed = None
            # the state the measurement belongs to: no step and no rebuild since a deferral at the
            # same state means the same plan and the same refusal
            at = (st.step, getattr(self.pb, "remesh_count", None))
            for cand, d in due:
                if self._deferred_at.get(cand["jet"]) == (at, d["trigger"]):
                    continue
                if st.trims >= s.max_trims:
                    why, info = "max_trims", {}
                else:
                    trimmed, why, info = self._trim(m, cand, d)
                if trimmed is not None:
                    break
                jn = cand["neck"]
                rec = {"jet": cand["jet"], "trigger": d["trigger"], "r_trim": d["r_trim"],
                       "why": why, **info}
                if jn is not None:
                    rec.update(r_neck=jn.r_neck, r_head=jn.r_head, z_neck=jn.z_neck)
                if d["segment"] is not None:
                    rec["segment_length"] = d["segment"].length
                if d["trigger"] == "neck" and jn.r_neck < self._neck_stop_limit(jn.r_head):
                    rec["stop_limit"] = self._neck_stop_limit(jn.r_head)
                    self._event("trim-refused", m, **rec)
                    m = dict(m)
                    m["trim_refused"] = rec
                    return m
                key = (d["trigger"], why)
                self._deferred_at[cand["jet"]] = (at, d["trigger"])
                if self._deferred.get(cand["jet"]) != key:
                    self._deferred[cand["jet"]] = key
                    self._event("trim-deferred", m, **rec)
            if trimmed is None:
                return m
            m = trimmed
        return m

    def _trim(self, m: dict, cand: dict, due: dict) -> tuple[dict | None, str | None, dict]:
        """Cut a jet that is due and delete the part beyond the cut; ``(measurement, None, {})``,
        or ``(None, reason, details)`` if refused.

        With ``trim_cap = "radius"`` the cut node is the first node, from the neck or from the base
        end of the thin stretch towards the base, where the jet is at least the trim radius wide
        (:func:`~gravity_collapse.liquidevents.trim_cut_index`), and the cap is ``r_trim`` high
        (:func:`~gravity_collapse.liquidevents.plan_trim` with ``cap_radius``). A neck whose
        radius cut is refused is cut at its own node instead, with the quarter-ellipse cap of the
        neck radius (``cap_rule = "neck"``, the reason in ``radius_cut_refused``); with
        ``trim_cap = "neck"`` every cut is of that kind. A cut is refused closer to the jet base
        (in height) than the clearance, where the plan is refused, where a point of the cap lies
        outside the liquid, or where a sample of the deleted region does (points within
        ``SLIVER`` node spacings of the old surface excepted)."""
        s = self.s
        jn, chain = cand["neck"], cand["chain"]
        r_trim = due["r_trim"]
        clearance = self._trim_clearance(cand)
        z_b = self._base_height(cand)
        info: dict = {"clearance": clearance}
        if due["trigger"] == "disk":
            # the first node, from the tip, where the jet is r_trim wide and its cap (at most r_trim
            # high) leaves the new tip at least the disk clearance above the disk
            info.update(disk_clearance=due["disk_clearance"], disk_gap=due["disk_gap"],
                        z_disk=m["z_disk"])
            k = disk_cut_index(chain.r, chain.z, m["z_disk"], due["disk_clearance"] + r_trim,
                               cand["base_index"], r_trim)
            if k is None:
                return None, ("the jet is nowhere as wide as the trim radius at the disk "
                              "clearance and the trim radius above the disk"), info
            cut, why = self._plan_cut(cand, k, z_b, clearance, cap_radius=r_trim)
            if cut is None:
                return None, why, info
            return self._apply_trim(m, cand, due, cut, info), None, {}
        if s.trim_cap == "radius":
            start = jn.index if due["trigger"] == "neck" else due["segment"].cut
            k = trim_cut_index(chain.r, start, cand["base_index"], r_trim)
            if k is None:
                why = "the jet is nowhere as wide as the trim radius below the cut"
            else:
                cut, why = self._plan_cut(cand, k, z_b, clearance, cap_radius=r_trim)
                if cut is not None:
                    return self._apply_trim(m, cand, due, cut, info), None, {}
            if due["trigger"] != "neck":
                return None, why, info
            info["radius_cut_refused"] = why
        cut, why = self._plan_cut(cand, jn.index, z_b, clearance, cap_radius=None)
        if cut is None:
            return None, why, info
        return self._apply_trim(m, cand, due, cut, info), None, info

    def _plan_cut(self, cand: dict, k: int, z_b: float, clearance: float,
                  cap_radius: float | None) -> tuple[tuple | None, str | None]:
        """The cut of a jet at node ``k`` of its chain: ``((plan, drop, height), None)`` or
        ``(None, reason)``."""
        chain = cand["chain"]
        height = abs(float(chain.z[k]) - z_b)
        if height < clearance:
            return None, "the cut lies within the clearance of the jet base"
        spacing = local_spacing(chain.r, chain.z, k)
        try:
            plan = plan_trim(chain.r, chain.z, k, upward=cand["jet"] == "upward",
                             spacing=spacing, cap_radius=cap_radius)
        except ValueError as exc:
            return None, str(exc)
        # the cap must lie in the old liquid, so that every new node reads the old fields and no
        # gas becomes liquid
        surface = np.column_stack([chain.r[:k + 1], chain.z[:k + 1]])
        tol = self._sliver(surface)
        _, far = self._points_outside(plan.cap[:-1] or plan.cap, surface, tol)
        if far:
            return None, "the cap leaves the liquid"
        drop = {"volume": plan.drop_volume, **self._region_content(plan.drop, surface, tol)}
        if drop["samples_outside_interior"]:
            return None, "the deleted region is not liquid throughout"
        return (plan, drop, height), None

    def _apply_trim(self, m: dict, cand: dict, due: dict, cut: tuple, info: dict) -> dict:
        """Rebuild with a planned trim, restart the history impulsively and record the
        ``tip-trim`` event: the deleted region's exact polygon volume and its sampled volume,
        axial momentum and kinetic energy (from the fields before the rebuild), the sampled gas
        it holds, the tip state before it, the jet-base radii and heights before and after, and
        the global budgets on both sides."""
        st, pb = self.state, self.pb
        plan, drop, height = cut
        jn, chain = cand["neck"], cand["chain"]
        upward = cand["jet"] == "upward"
        suffix = "" if upward else "d"
        tip = {"z_tip": m.get("z_tip" + suffix), "uz_tip": m.get("uz_tip" + suffix),
               "R_tip": m.get("R_tip" + suffix)}
        if jn is not None:
            tip.update(r_head=jn.r_head, z_head=float(chain.z[jn.head_index]))
        before = {key: m[key] for key in self._BUDGETS}
        chains = [list(zip(map(float, ch.r), map(float, ch.z))) for ch in m["chains"]]
        if upward:
            chains[1] = plan.chain
        else:
            chains[0] = plan.chain[::-1]
        pb.active_mesh_template().pending_chains = chains
        self._set_focus(m["h_focus"], m)
        pb.force_remesh(interpolator=self._located_interpolator())
        self._after_rebuild(m, "trim")
        self._restart_impulsive(m)
        st.trims += 1
        st.trimmed_volume += plan.drop_volume
        if upward:
            st.trims_up += 1
            removed_tip = None
        else:
            st.trims_down += 1
            if due["trigger"] == "disk":
                st.disk_trims += 1
            # the removed tip, carried on in free flight for the stop at the disk
            removed_tip = self._record_removed_tip(m)
        self._deferred.pop(cand["jet"], None)
        self._deferred_at.pop(cand["jet"], None)
        after = self.measure()
        rec = dict(jet=cand["jet"], trigger=due["trigger"], cap_rule=plan.cap_rule,
                   r_trim=due["r_trim"], cut_height=height, clearance=self._trim_clearance(cand),
                   r_base=cand.get("r_b"), r_cut_node=plan.cap_width, z_cut_node=plan.splice[1],
                   cap_height=plan.cap_height, z_tip_new=plan.z_tip_new,
                   removed_nodes=plan.removed_nodes, trims=st.trims,
                   jet_trims=st.trims_up if upward else st.trims_down, disk_trims=st.disk_trims)
        if removed_tip is not None:
            rec["removed_tip"] = removed_tip
        if jn is not None:
            rec.update(r_neck=jn.r_neck, z_neck=jn.z_neck,
                       neck_height=abs(jn.z_neck - self._base_height(cand)))
        if due["segment"] is not None:
            rec.update(segment_length=due["segment"].length,
                       segment_nodes=due["segment"].end - due["segment"].start + 1)
        rec.update({k: v for k, v in info.items() if k != "clearance"})
        self._event("tip-trim", m, **rec, tip=tip, drop=drop, base_before=self._bases(m),
                    base_after=self._bases(after), before=before,
                    after={key: after[key] for key in self._BUDGETS})
        return after

    # ------------------------------------------------------------------ pits at the jet tips

    def _handle_pits(self, m: dict) -> dict:
        """Close each pit at a jet tip whose wall closes onto the axis, at most one per tip.

        While the surface crosses the axis (``m["axis_crossing"]``), the pits that hold the
        crossings are closed first, together in one rebuild (:meth:`_close_pits_across_axis`), so
        that no mesh is built from a surface across the axis. When a crossing lies anywhere but
        between the tip and the contact node of a pit due for closing (:meth:`_pits_across_axis`),
        or when one of those closures is refused or would exceed ``max_pits``, nothing is rebuilt
        and the run stops on the crossing from this state. Any other pit due for closing is then
        closed on its own (:meth:`_close_pit`). A pit whose closure is refused is left, with a
        ``tip-pit-refused`` event (once until the reason changes or a pit of that jet is closed);
        it is not planned again at the same state. Returns the measurement after the last
        closure."""
        s, st = self.s, self.state
        if st.phase != "post" or not s.tip_pit:
            return m
        done: tuple = ()
        crossing = m.get("axis_crossing")
        if crossing:
            jets = self._pits_across_axis(m, crossing)
            if jets is None:
                return m
            m = self._close_pits_across_axis(m, jets)
            if m.get("axis_crossing"):
                return m
            done = jets
        for jet in ("upward", "downward"):
            f = (m.get("tip_folds") or {}).get(jet)
            if jet in done or f is None or not f.score < s.fold_stop:
                continue
            at = (st.step, getattr(self.pb, "remesh_count", None))
            if self._pit_refused_at.get(jet) == at:
                continue
            if st.pits >= s.max_pits:
                closed, why, info = None, "max_pits", {}
            else:
                closed, why, info = self._close_pit(m, jet, f)
            if closed is not None:
                m = closed
                continue
            self._refuse_pit(m, jet, f, why, info, at)
        return m

    def _refuse_pit(self, m: dict, jet: str, f, why: str, info: dict, at) -> None:
        """Record a refused pit closure at the state ``at`` (step, rebuild count): a
        ``tip-pit-refused`` event, once until the reason changes or a pit of that jet is
        closed."""
        self._pit_refused_at[jet] = at
        if self._pit_refused.get(jet) != why:
            self._pit_refused[jet] = why
            self._event("tip-pit-refused", m, jet=jet, why=why, score=f.score, gap=f.gap,
                        pair=[f.i, f.j], **{"contact": f.contact, **info})

    @staticmethod
    def _pit_contact(chain, f, upward: bool) -> tuple[int, int]:
        """The contact node at which the pit found by the fold ``f`` across the axis is closed,
        and the pit's rim, on ``chain`` ordered from its tip: ``(contact, rim)``.

        The rim is the first local maximum of the height along the chain from the tip (of the
        depth, for the downward jet); the contact is the farthest node of the closing pairs short
        of the rim, or, when that node lies on or across the axis, the first node beyond it off
        the axis (which can be the rim)."""
        n = len(chain)
        height = chain.z if upward else -chain.z
        rim = next((k for k in range(1, n - 1) if height[k] >= height[k + 1]), n - 1)
        c = min(f.contact, rim - 1)
        if c < 1:
            c = max(f.i, f.j)
        while 0 < c < n - 2 and not chain.r[c] > 0:
            c += 1  # a contact node on or across the axis: the first node beyond it off the axis
        return int(c), int(rim)

    def _pits_across_axis(self, m: dict, crossing: list[dict]) -> tuple[str, ...] | None:
        """The jets whose pits hold every node and edge across the axis in ``crossing``
        (:func:`axis_crossings`), in the order upward, downward; None when a crossing lies anywhere
        but between the tip and the contact node (:meth:`_pit_contact`) of a pit that is due for
        closing (a fold across the axis at its tip scoring below ``fold_stop``), so that no
        closure replaces it. An edge is located by its midside node."""
        s = self.s
        chains = m.get("chains") or []
        if len(chains) != 2:
            return None
        contacts = {}
        for d in crossing:
            jet = "downward" if d["chain"] == 0 else "upward"
            if jet not in contacts:
                f = (m.get("tip_folds") or {}).get(jet)
                if f is None or not f.score < s.fold_stop:
                    return None
                up = jet == "upward"
                chain = chains[1] if up else chains[0].reversed()
                contacts[jet] = self._pit_contact(chain, f, up)[0]
            n = len(chains[d["chain"]])
            q = d["node"] if jet == "upward" else n - 1 - d["node"]  # counted from the tip
            if not q < contacts[jet]:
                return None
        return tuple(jet for jet in ("upward", "downward") if jet in contacts)

    def _close_pits_across_axis(self, m: dict, jets: tuple[str, ...]) -> dict:
        """Close the pits of ``jets`` that hold the surface across the axis, all in one rebuild
        (:meth:`_apply_pits`), and return the measurement after it. When any of them is refused
        (:meth:`_plan_pit`; a refusal at this state already recorded counts as such) or the
        closures would exceed ``max_pits``, none is made: ``m`` is returned without a rebuild,
        with the reasons in ``m["pit_refused"]``, and the run stops on the crossing."""
        s, st = self.s, self.state
        at = (st.step, getattr(self.pb, "remesh_count", None))
        refused = {jet: self._pit_refused.get(jet) for jet in jets
                   if self._pit_refused_at.get(jet) == at}
        if refused:  # refused at this state already: the same plans, not made again
            return dict(m, pit_refused=refused)
        plans = []
        for jet in jets:
            f = m["tip_folds"][jet]
            if st.pits + len(jets) > s.max_pits:
                pit, why, info = None, "max_pits", {}
            else:
                pit, why, info = self._plan_pit(m, jet, f)
            if pit is None:
                refused[jet] = why
                self._refuse_pit(m, jet, f, why, info, at)
            else:
                plans.append(pit)
        if refused:
            return dict(m, pit_refused=refused)
        return self._apply_pits(m, plans)

    def _close_pit(self, m: dict, jet: str, f) -> tuple[dict | None, str | None, dict]:
        """Close the pit at the tip of ``jet`` (``"upward"`` or ``"downward"``) found by the fold
        ``f`` across the axis (:meth:`_plan_pit`, :meth:`_apply_pits`); ``(measurement, None,
        {})``, or ``(None, reason, details)`` if refused."""
        pit, why, info = self._plan_pit(m, jet, f)
        if pit is None:
            return None, why, info
        return self._apply_pits(m, [pit]), None, {}

    def _plan_pit(self, m: dict, jet: str, f) -> tuple[dict | None, str | None, dict]:
        """Plan the closure of the pit at the tip of ``jet`` found by the fold ``f`` across the
        axis, without changing anything; ``(plan, None, {})``, or ``(None, reason, details)`` if
        refused.

        The chain from the tip to the contact node (:meth:`_pit_contact`) is to be replaced by the
        cap of :func:`~gravity_collapse.liquidevents.plan_pit_closure`, which meets the axis at
        right angles. Refused when there is no pit (the tip does not lie below the contact, above
        it for the downward jet), when the plan fails, and when a sample of the pit polygon lies in
        the liquid farther than ``SLIVER`` node spacings from the old surface (the region would not
        be the pit's gas). The pit polygon's volume and its sampled gas and liquid volumes are
        part of the plan."""
        pb = self.pb
        up = jet == "upward"
        chain = m["chains"][1] if up else m["chains"][0].reversed()
        c, rim = self._pit_contact(chain, f, up)
        info: dict = {"contact": int(c), "rim": int(rim)}
        try:
            plan = plan_pit_closure(chain.r, chain.z, c, upward=up,
                                    spacing=local_spacing(chain.r, chain.z, c))
        except ValueError as exc:
            return None, str(exc), info
        surface = np.column_stack([chain.r[:c + 5], chain.z[:c + 5]])
        tol = self._sliver(surface)
        pts, w = region_samples(plan.drop)
        pit = {"volume": plan.drop_volume, "samples": int(len(pts)), "samples_in_liquid": 0,
               "samples_in_liquid_interior": 0, "gas_volume_sampled": float(np.sum(w)),
               "liquid_volume_sampled": 0.0}
        if len(pts):
            ur, _, _ = pb.velocity_at([tuple(q) for q in pts])
            liquid = np.isfinite(np.asarray(ur, dtype=float))
            interior = np.zeros(len(pts), dtype=bool)
            if liquid.any():
                interior[liquid] = polyline_distance(pts[liquid], surface) > tol
            pit.update(samples_in_liquid=int(liquid.sum()),
                       samples_in_liquid_interior=int(interior.sum()),
                       gas_volume_sampled=float(np.sum(w[~liquid])),
                       liquid_volume_sampled=float(np.sum(w[liquid])))
        if pit["samples_in_liquid_interior"]:
            info["pit"] = pit
            return None, "the region the closure encloses is not the pit's gas", info
        return {"jet": jet, "fold": f, "chain": chain, "contact": c, "plan": plan, "pit": pit,
                "tol": tol}, None, {}

    def _apply_pits(self, m: dict, pits: list[dict]) -> dict:
        """Make the planned pit closures ``pits`` (:meth:`_plan_pit`, at most one per jet) in one
        rebuild, restart the history impulsively and record a ``tip-pit`` event for each; returns
        the measurement after the rebuild.

        The pit polygon each cap encloses with the old surface becomes liquid at rest
        (:meth:`~gravity_collapse.problem.DiskCavityProblem.still_pit_liquid`): every mesh node
        inside it and on its axis edge and cap, the new tip included, within ``SLIVER`` node
        spacings (a pit narrower than an element may hold no node inside it). Each event records
        the score, the contact, the pit polygon's volume and its sampled gas and liquid volumes,
        the nodes set to rest, the jet-base radii and heights and the global budgets on both sides
        of the rebuild, and its transfer error: the change of the global volume beyond the pit
        polygons' volumes, and of the kinetic energy and axial momentum. Closures made in the same
        rebuild share the budgets and the transfer error, and name each other (``closed_with``)."""
        st, pb = self.state, self.pb
        before = {key: m[key] for key in self._BUDGETS}
        chains = [list(zip(map(float, ch.r), map(float, ch.z))) for ch in m["chains"]]
        for p in pits:
            if p["jet"] == "upward":
                chains[1] = p["plan"].chain
            else:
                chains[0] = p["plan"].chain[::-1]
        pb.active_mesh_template().pending_chains = chains
        self._set_focus(m["h_focus"], m)
        pb.force_remesh(interpolator=self._located_interpolator())
        self._after_rebuild(m, "pit")
        # the pit's gas carried no mass and no momentum: the new liquid starts at rest, as after a
        # merge; stilled before the impulsive restart, which copies the current values into the
        # history
        transferred = {key: pb.observables()[key] for key in ("volume", "kinetic_energy",
                                                             "momentum_z")}
        stilled = [pb.still_pit_liquid(p["plan"], p["tol"]) for p in pits]
        self._restart_impulsive(m)
        for p in pits:
            st.pit_volume += p["plan"].drop_volume
            st.pit_gas_volume += p["pit"]["gas_volume_sampled"]
            self._pit_refused.pop(p["jet"], None)
            self._pit_refused_at.pop(p["jet"], None)
        first = st.pits
        st.pits += len(pits)
        after = self.measure()
        # the closures add the pit polygons' volume of liquid at rest, less the part of them that
        # was liquid already (which a polygon narrower than an element can hold); beyond the
        # polygons' volume the global volume changes by minus that part and by the transfer error
        # of the rebuild, the other budgets by the transfer error alone
        added = sum(p["plan"].drop_volume for p in pits)
        transfer = {"volume": after["volume"] - before["volume"] - added,
                    "kinetic_energy": after["kinetic_energy"] - before["kinetic_energy"],
                    "momentum_z": after["momentum_z"] - before["momentum_z"]}
        for k, (p, nodes) in enumerate(zip(pits, stilled)):
            f, chain, c, plan = p["fold"], p["chain"], p["contact"], p["plan"]
            extra = {}
            if len(pits) > 1:
                extra["closed_with"] = [q["jet"] for q in pits if q is not p]
            self._event("tip-pit", m, jet=p["jet"], score=f.score, gap=f.gap, pair=[f.i, f.j],
                        contact=c, r_contact=float(chain.r[c]), z_contact=float(chain.z[c]),
                        z_tip_before=float(chain.z[0]), depth=abs(float(chain.z[c] - chain.z[0])),
                        z_tip_new=plan.z_tip_new, cap_height=plan.cap_height,
                        removed_nodes=plan.removed_nodes,
                        nodes_across_axis_removed=int(np.sum(chain.r[1:c] < 0)),
                        pit_volume=plan.drop_volume, pit=p["pit"], stilled_nodes=nodes,
                        transferred=transferred, transfer_error=transfer, pits=first + k + 1,
                        base_before=self._bases(m), base_after=self._bases(after),
                        before=before, after={key: after[key] for key in self._BUDGETS}, **extra)
        return after

    def _removed_tips_at_disk(self, m: dict) -> dict:
        """With ``disk_contact = "trim"``: record each removed downward tip whose free-flight
        height has reached the disk (``removed-tip-at-disk``) and stop carrying it; the impact of
        its liquid on the disk is not represented. Returns ``m`` with ``z_tipd_ballistic``
        updated."""
        s, st = self.s, self.state
        if st.phase != "post" or s.disk_contact != "trim" or not st.removed_downward_tips:
            return m
        tau, z_disk = m.get("tau", math.nan), m.get("z_disk", math.nan)
        if not (isinstance(tau, float) and math.isfinite(tau) and math.isfinite(z_disk)):
            return m
        keep = []
        for tip in st.removed_downward_tips:
            z, u = self._free_flight(tip, tau)
            if z <= z_disk:
                st.removed_tips_at_disk += 1
                self._event("removed-tip-at-disk", m, removed_tip=list(tip), z_free_flight=z,
                            uz_free_flight=u, z_disk=z_disk, gap=z - z_disk,
                            removed_tips_at_disk=st.removed_tips_at_disk)
            else:
                keep.append(tip)
        if len(keep) == len(st.removed_downward_tips):
            return m
        st.removed_downward_tips = keep
        return dict(m, z_tipd_ballistic=self._removed_tip_height(tau)[0])

    def _handle_events(self, m: dict, rounds: int = 4) -> dict:
        """Pit closures, merges, sheet openings and trims until none acts (at most ``rounds``
        passes), then, with ``disk_contact = "trim"``, the removed tips reaching the disk. A
        surface still across the axis after the pits are closed, a refused fold or a refused trim
        ends the passes: the run stops on it (:meth:`_stop`), so no further event changes the
        state it stops from, and no mesh is built from a surface across the axis: the pits that
        hold it are closed in one rebuild that replaces every part of the surface across it, or
        not at all (:meth:`_handle_pits`)."""
        st = self.state
        for _ in range(rounds):
            count = (st.merges, st.openings, st.trims, st.pits)
            m = self._handle_pits(m)
            if m.get("axis_crossing"):
                break
            m = self._handle_folds(m)
            if "fold_refused" in m or "trim_refused" in m:
                break
            m = self._handle_trims(m)
            if (st.merges, st.openings, st.trims, st.pits) == count:
                break
        return self._removed_tips_at_disk(m)

    # ------------------------------------------------------------------ stops

    def _stop(self, m: dict) -> dict | None:
        s, st = self.s, self.state
        crossing = m.get("axis_crossing")
        if crossing:
            # a free-surface node or edge across the axis, which no pit closure removed: liquid at
            # r < 0 carries a negative axisymmetric weight, so the run never continues on it
            worst = crossing[0]
            edges = sum(1 for d in crossing if d.get("edge"))
            rec = {"reason": "axis-crossing", "nodes": len(crossing) - edges, "edges": edges,
                   "worst": worst,
                   "axis_tolerance": s.axis_tolerance,
                   "jet": ("downward" if worst["chain"] == 0 else "upward")
                   if st.phase == "post" else None}
            if m.get("pit_refused"):
                # the closures that would have removed it, refused (_close_pits_across_axis)
                rec["pit_refused"] = m["pit_refused"]
            return rec
        if st.phase == "pre":
            r_n = m["r_n"]
            gas = getattr(self.pb, "gas", None)
            if gas is not None and gas.on:
                if not m.get("gas_valid", True):
                    return {"reason": "gas-cavity-undefined", "why": m.get("gas_reason")}
                phys = self.pb.phys
                if gas.law == "nozzle":
                    ratio = m.get("acoustic_ratio", math.nan)
                    if math.isfinite(ratio) and ratio >= phys.gas_quasisteady_limit:
                        return {"reason": "gas-quasi-steady-limit", "acoustic_ratio": ratio,
                                "r_n": r_n, "mach_neck": m.get("mach_neck"),
                                "gas_choked": m.get("gas_choked"), "p_cav": m.get("p_cav")}
                    if gas.clamped:
                        # a section other than a choked throat would carry more than the sonic
                        # mass flux of its own stagnation state: outside the law
                        return {"reason": "gas-sonic-limit", "clamped_sections": gas.clamped,
                                "r_n": r_n, "mach_neck": m.get("mach_neck"),
                                "gas_choked": m.get("gas_choked"), "Q_cav": m.get("Q_cav")}
                else:
                    mach = m.get("mach_neck", math.nan)
                    if math.isfinite(mach) and mach >= phys.gas_mach_limit:
                        return {"reason": "gas-mach-limit", "mach_neck": mach, "r_n": r_n,
                                "u_gas": m.get("u_gas"), "Q_neck": m.get("Q_neck")}
            if math.isfinite(r_n):
                if s.r_cut is None and r_n < s.neck_stop:
                    return {"reason": "pinch-off-approach", "r_n": r_n}
        else:
            tau = self._tau()
            if tau >= s.t_post_end:
                return {"reason": "post-cut-end", "t_after_cut": tau}
            # the downward jet reaching the disk ends the single-bubble geometry: the lower of its
            # tip and the free-flight estimate of the tips trims removed from it. With
            # disk_contact "trim" the jet is trimmed clear of the disk instead and removed tips
            # reaching it are recorded (_removed_tips_at_disk): only an attached tip whose trim was
            # refused stops the run there
            z_jet = m["z_tipd"]
            z_removed = m.get("z_tipd_ballistic", math.nan)
            z_removed = z_removed if isinstance(z_removed, float) else math.nan
            if s.disk_contact == "trim":
                z_removed = math.nan
            if math.isfinite(z_removed) and not (math.isfinite(z_jet) and z_jet <= z_removed):
                z_lead, leading = z_removed, "removed-tip"
            else:
                z_lead, leading = z_jet, "jet"
            if math.isfinite(z_lead) and z_lead - m["z_disk"] < DISK_STOP_GAP:
                rec = {"reason": "downward-jet-at-disk", "gap": z_lead - m["z_disk"],
                       "leading": leading, "disk_contact": s.disk_contact}
                if leading == "removed-tip":
                    rec["removed_tip"] = self._removed_tip_height(m.get("tau", self._tau()))[1]
                    rec["gap_jet"] = z_jet - m["z_disk"] if math.isfinite(z_jet) else None
                return rec
            # a fold still closing near the axis: merging is off, or the merge or opening was
            # refused
            if m["fold_score"] < s.fold_stop:
                rec = {"reason": "self-contact-approach", "fold_score": m["fold_score"],
                       "fold_gap": m["fold_gap"], "fold_r": m["fold_r"], "fold_z": m["fold_z"]}
                if m.get("fold_refused"):
                    rec["fold_refused"] = m["fold_refused"]
                return rec
            # a jet shedding a drop, or a neck below the post-pinch scale floor, which is no
            # longer resolved: trimmed (_handle_trims) unless trimming is off, or the trim is
            # refused for a neck below the stop limit
            if s.tip_trim:
                refused = m.get("trim_refused")
                if refused:
                    return {"reason": "jet-neck-approach", "jet": refused["jet"],
                            "r_neck": refused["r_neck"], "r_head": refused["r_head"],
                            "trim_refused": refused["why"]}
                return None
            jn = self._jet_neck(m)
            if jn is not None and jn[0] < self._neck_stop_limit(jn[1]):
                return {"reason": "jet-neck-approach", "jet": jn[2], "r_neck": jn[0],
                        "r_head": jn[1]}
        return None

    # ------------------------------------------------------------------ time

    def _maybe_rebase(self, dt: float, m: dict) -> bool:
        """Rebase the problem's time when pyoomph's time no longer resolves ``rebase_fraction`` of
        the step ``dt`` about to be taken; records a ``time-rebase`` event."""
        if not needs_rebase(self.pb.internal_time(), dt, self.s.rebase_fraction):
            return False
        info = self.pb.rebase_time()
        self.state.rebases += 1
        self._event("time-rebase", m, dt=dt, rebases=self.state.rebases, **info)
        return True

    # ------------------------------------------------------------------ steps

    def _smallest_step(self, m: dict) -> float:
        """The smallest step whose disk displacement the coordinates still resolve
        (``precision_limit``), at the state measured by ``m``."""
        return smallest_resolved_step(m["z_extent"], self._precision_speed(m),
                                      self.s.precision_limit)

    def _precision_speed(self, m: dict) -> float:
        return max(self.pb.phys.disk_speed(m["time"]), 0.05)

    def _precision_stop(self, dt: float, m: dict) -> dict | None:
        limit = self._smallest_step(m)
        if dt < limit:
            return {"reason": "precision-limit", "dt": dt, "smallest_resolved_dt": limit,
                    "z_extent": m["z_extent"],
                    "resolution": position_resolution(m["z_extent"], self._precision_speed(m), dt)}
        return None

    def _rate_limited(self, dt: float, t: float, m: dict) -> float:
        """``dt`` limited by the relative shrinkage of the rate scale per step, when the last step
        measured the same rate scale; a changed definition resets the reference."""
        s, st = self.s, self.state
        if not math.isfinite(st.ell_prev):
            return dt
        # (a state written before the definition was recorded keeps the reference it had)
        if st.rate_key and st.rate_key != m["rate_key"]:
            self._event("rate-scale-reset", m, before=st.rate_key, after=m["rate_key"],
                        ell_rate_before=st.ell_prev, ell_rate_after=m["ell_rate"])
            return dt
        # the last step's length on pyoomph's clock (absolute times near t = 5 are spaced by about
        # 1e-15)
        span = st.span_prev if st.span_prev > 0 else t - st.t_prev
        rate = (st.ell_prev - m["ell_rate"]) / span if span > 0 else 0.0
        if rate > 0:
            dt = min(dt, s.scale_rate * m["ell_rate"] / rate)
        return dt

    def _advance(self, dt: float, m: dict) -> tuple[dict | None, dict, dict]:
        """Take one driver step of length ``dt`` from the state measured by ``m``.

        On a Newton failure at pyoomph's smallest step the state is restored, the mesh rebuilt and
        the step retried, at most ``max_rescues`` times. Returns ``(stop, m, info)``: a stop record
        (the state then restored to the start of the failed attempt) or None, the measurement of the
        state the accepted attempt started from (changed by a rescue rebuild), and the attempt's
        record (``t_int``, ``dt``, the accepted sub-steps, the precision ratio)."""
        s, st, pb = self.s, self.state, self.pb
        rescues = 0
        precision_retries = 0
        while True:
            snap = pb.take_snapshot()
            t_int = pb.internal_time()
            first = len(pb.accepted_dts)
            # the per-solve tolerance follows the stencil of each solve (problem.solve_tolerance);
            # the value from the whole step is pyoomph's starting value. It loosens with the step,
            # so it is used only together with the update certificate.
            pb.residual_tolerance = s.newton_tolerance
            pb.residual_floor = s.newton_floor if s.newton_certificate else None
            tol = max(s.newton_tolerance, s.newton_floor / dt)
            pb.certified_tolerance = tol if s.newton_certificate else None
            pb.DTSF_minimum_dt = max(s.retry_floor * dt, self._smallest_step(m))
            info = {"t_int": t_int, "dt": dt, "first": first}
            log_from = pb.oomph_log_offset()
            try:
                pb.run(t_int + dt, timestep=dt, maxstep=dt, outstep=False, temporal_error=1.0,
                       newton_solver_tolerance=tol)
                subs = info["substeps"] = pb.accepted_dts[first:]
                # of the shortest accepted solve: pyoomph's last sub-step lands on the end of the
                # interval and may be shorter than its smallest halving
                info["precision_ratio"] = position_resolution(
                    m["z_extent"], self._precision_speed(m), min(subs) if subs else dt)
                floor = self._smallest_step(m) if s.precision_limit else 0.0
                if not (subs and min(subs) < floor):
                    return None, m, info
                # pyoomph clamps its last sub-step to what is left of the interval, below the
                # smallest step it may halve to: roll back and take the first accepted sub-step
                # (which converged from this state) as the whole step
                pb.restore_snapshot(snap)
                resolved = [d for d in subs if d >= floor]
                if not resolved or precision_retries >= 2:
                    stop = self._precision_stop(min(subs), m) or {"reason": "precision-limit"}
                    return {**stop, "substeps": list(subs)}, m, info
                precision_retries += 1
                self._event("precision-retry", m, dt=dt, substeps=list(subs),
                            smallest_resolved_dt=floor, dt_retry=resolved[0])
                dt = resolved[0]
                continue
            except Exception as exc:
                # only this attempt's part of the log decides whether pyoomph gave up at its
                # smallest step (a message of an earlier, rescued attempt must not match)
                if not (type(exc) is RuntimeError and exc.args == ("OomphException",)
                        and MIN_DT_FAILURE in pb.oomph_log_since(log_from)):
                    # anything else: put the state back to where the step began, keep it, re-raise
                    pb.restore_snapshot(snap)
                    self._event("stop", m, reason="exception", error=repr(exc)[:400])
                    self.save_state("final")
                    raise
            # the last Newton update of the failed attempt (which test kept it iterating)
            dx, du = getattr(pb, "last_newton_update", (math.nan, math.nan))
            # the failed attempt left shifted history levels and an unconverged iterate
            pb.restore_snapshot(snap)
            failure = {"dt_attempted": dt, "minimum_dt": pb.DTSF_minimum_dt, "phase": st.phase,
                       "r_n": m["r_n"], "r_j": m["r_j"], "rescues": rescues,
                       "newton_dx": float(dx), "newton_du": float(du)}
            if rescues >= s.max_rescues:
                reason = "newton-failure-after-rescues" if rescues else "newton-failure-at-min-dt"
                return {"reason": reason, **failure}, m, info
            rescues += 1
            st.rescues += 1
            pb.force_remesh()
            self._after_rebuild(m, "rescue")
            st.last_remesh_step = st.step
            st.remesh_count_seen = pb.remesh_count
            after = self.measure()
            base = min(dt, st.dt_prev) if st.dt_prev is not None else dt
            retry = s.post_remesh_ratio * base
            self._event("step-rescue", m, rescue=rescues, dt_failed=dt, dt_retry=retry,
                        minimum_dt=failure["minimum_dt"], newton_dx=failure["newton_dx"],
                        newton_du=failure["newton_du"], h_near_before=m["h_near"],
                        h_near_after=after["h_near"])
            m = after
            stop = self._precision_stop(retry, m)
            if stop is None and retry < s.dt_min:
                stop = {"reason": "dt-floor", "dt": retry}
            if stop is not None:
                # the retry would be shorter than the coordinates resolve (or the absolute floor):
                # still a failed step, not a declared stop
                return {"reason": "newton-failure-after-rescues", **failure,
                        "retry_blocked": stop}, m, info
            dt = retry

    # ------------------------------------------------------------------ main loop

    def run(self) -> dict:
        s, st, pb = self.s, self.state, self.pb
        wall_start = time.time()
        m = self.measure()
        self._write_row(m, 0.0, 0.0)
        self._maybe_snapshot(m, "start")
        stop = {"reason": "end-time"}
        while True:
            t = self._t()
            if s.t_end - t <= 1e-12:
                break
            if st.step >= s.max_steps:
                stop = {"reason": "max-steps"}
                break
            if s.max_wall_s is not None and time.time() - wall_start > s.max_wall_s:
                stop = {"reason": "wall-time"}
                break
            # a measured axis crossing is stopped on before any rebuild, a due cut included: the
            # cut would mesh the rest of the surface, crossing and all
            if (st.phase == "pre" and s.r_cut is not None and math.isfinite(m["r_n"])
                    and m["r_n"] < s.cut_landing * s.r_cut and not m.get("axis_crossing")):
                m = self._cut(m)
                if st.phase == "pre" and m["r_n"] < 0.2 * s.r_cut:
                    stop = {"reason": "cut-impossible", "r_n": m["r_n"]}
                    break
            # a fold already closing, or a jet neck already due, at the start (a restart, or right
            # after the cut) is handled before the stop check, as after a solve
            m = self._handle_events(m)
            geometry_stop = self._stop(m)
            if geometry_stop is not None:
                stop = geometry_stop
                break
            if st.restart_bdf1:
                dt = self._event_step(m)
            else:
                if st.phase == "pre":
                    dt = min(s.dt_max, s.courant * m["h_focus"] / m["U"], s.t_end - t)
                else:
                    dt = min(s.dt_max, s.courant / max(m["S"], 1e-12), s.t_end - t)
                if self.pb.phys.weber is not None:
                    dt = min(dt, s.capillary * math.sqrt(self.pb.phys.weber * m["ell"] ** 3))
                dt = self._rate_limited(dt, t, m)
                dt = min(dt, s.growth * st.dt_prev) if st.dt_prev is not None else min(dt, s.dt0)
            # The disk nodes move by V dt at the start of a step while their neighbours wait for
            # Newton: keep that below a fraction of the edge element size. Right after a remesh
            # the mesh-velocity history (and with it pyoomph's predictor) is lost, so the first
            # step is reduced further.
            v_disk = max(self.pb.phys.disk_speed(t + dt), 0.05)
            cap = s.edge_courant * self.pb.mesh_settings.h_edge / v_disk
            rebuilt = self.pb.remesh_count != st.remesh_count_seen
            if rebuilt:
                cap *= s.remesh_step_factor
                st.remesh_count_seen = self.pb.remesh_count
            if not st.restart_bdf1:
                dt = min(dt, cap)
                # the extrapolated guess and the BDF2 history after a rebuild are the transferred
                # ones; extrapolate them over a short step (the disk-edge cap above does not bind
                # once the steps are far below the disk's time scale)
                if rebuilt and st.dt_prev is not None:
                    dt = min(dt, s.post_remesh_ratio * st.dt_prev)
            precision_stop = self._precision_stop(dt, m)
            if precision_stop is not None:
                stop = precision_stop
                break
            if dt < s.dt_min:
                stop = {"reason": "dt-floor", "dt": dt}
                break
            self._maybe_rebase(dt, m)
            st.ell_prev, st.t_prev, st.rate_key = m["ell_rate"], t, m["rate_key"]
            wall0 = time.time()
            failure, m, info = self._advance(dt, m)
            if failure is not None:
                # m measures the restored state the failed attempt started from; it is the final
                # state written below
                stop = failure
                break
            st.restart_bdf1 = False
            # pyoomph halves a rejected step and keeps solving to t + dt, so one driver step may
            # hold several accepted solves; it is measured at its end. Count them all.
            subs = info["substeps"]
            st.step += max(1, len(subs))
            dt = pb.internal_time() - info["t_int"]
            st.span_prev = dt
            if len(subs) > 1:
                # a halving cascade: grow from the largest accepted sub-step, not from the last one
                # (a sliver set by the remainder of the interval), and from no less than
                # cascade_restart of the whole step
                st.dt_prev = min(dt, max(max(subs), s.cascade_restart * dt))
            else:
                last = float(pb.time_pt().dt(0))
                st.dt_prev = last if 0 < last <= dt else dt
            pb.accepted_dts.clear()
            m = self.measure()
            self._write_row(m, dt, time.time() - wall0,
                            {"substeps": len(subs), "precision_ratio": info["precision_ratio"]})
            if st.phase == "pre" and math.isfinite(m["r_n"]) and not st.neck_seen:
                st.neck_seen = True
                self._event("neck", m)
            if st.phase == "post":
                if m.get("up_born") and not st.up_born:
                    st.up_born = True
                    self._event("upward-jet-born", m)
                if m.get("down_born") and not st.down_born:
                    st.down_born = True
                    self._event("downward-jet-born", m)
            m = self._handle_events(m)
            # act on a stop reached by this step before rebuilding the terminal geometry
            geometry_stop = self._stop(m)
            if geometry_stop is not None:
                stop = geometry_stop
                break
            self._maybe_snapshot(m)
            if self._maybe_remesh(m):
                m = self.measure()
            else:
                why = pb.needs_remesh()
                if why is not None:
                    pb.force_remesh()
                    self._event("remesh-distortion", m, why=why)
                    self._after_rebuild(m, "distortion")
                    m = self.measure()
            if self._t() - st.last_state_t >= s.state_dt:
                self.save_state()
        self._event("stop", m, **stop)
        self._snapshot(m, "stop")
        self.save_state("final")
        return {"stop": stop, "steps": st.step, "remesh_count": pb.remesh_count,
                "t_cut": st.t_cut, "phase": st.phase, "snapshots": st.snapshots,
                "fold_merges": st.merges, "merged_gas_volume": st.merged_gas,
                "tip_trims": st.trims, "trimmed_volume": st.trimmed_volume,
                "tip_trims_up": st.trims_up, "tip_trims_down": st.trims_down,
                "disk_trims": st.disk_trims, "removed_tips_at_disk": st.removed_tips_at_disk,
                "tip_pits": st.pits, "pit_volume": st.pit_volume,
                "pit_gas_volume_sampled": st.pit_gas_volume,
                "sheet_openings": st.openings, "opened_volume": st.opened_volume,
                "time_rebases": st.rebases, "time_offset": pb.time_offset,
                "rescues": st.rescues, "wall_s": time.time() - wall_start}
