"""Time stepping, resolution control, the cut at pinch-off and the observables of the disk cavity.

Each driver step advances the solution by ``dt`` in one BDF2 step, unless a failed Newton solve
makes pyoomph halve it. The step is the smallest of ``dt_max``, a Courant limit ``courant h_focus/U``
with ``U`` the largest free-surface speed in the focus region, a capillary limit
``capillary sqrt(We ell^3)`` (with surface tension), a limit keeping the relative decrease of the
local scale ``ell`` per step to ``scale_rate``, and ``growth`` times the previous step.

The local scale ``ell`` is the neck radius ``r_n`` before the cut and the narrowest jet-base radius
after it (the cut radius until a jet base exists). Once ``ell`` falls below ``focus_start``, the
interface nodes within ``focus_factor ell`` of the axis become focus attractors with element size
``ell/elements_per_scale``, clipped below by ``h_floor``. The mesh is rebuilt when the free-surface
spacing near the axis departs from the target by more than ``refine_ratio`` (refining by at most
``max_refine_factor`` per rebuild) or less than ``coarsen_ratio`` (coarsening by at most
``max_coarsen_factor``).

The cut: when the neck radius falls below ``cut_landing r_cut``, the neck nodes narrower than
``r_cut`` are replaced by two caps on the axis (:func:`~gravity_collapse.geometry.plan_cut`) in an
immediate rebuild. pyoomph transfers the fields; nodes in the former gas thread take a blend of
the nearest old nodes. The history is then made impulsive and the next step is a BDF1 step of
size ``dt_cut``, so the incompressibility constraint and the pressure absorb the transfer. Global
budgets (volume, kinetic, potential and surface energy, axial momentum) are recorded on both sides
of the cut. Without ``r_cut`` the run stops at the pinch-off approach.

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

from .geometry import (Chain, find_neck, gauss_disc_points, jet_base, jet_neck, plan_cut,
                       tip_curvature_radius)
from .selfcontact import fold_gap

MIN_DT_FAILURE = "less than the minimum dt"


@dataclass(frozen=True)
class DriverSettings:
    t_end: float = 8.0
    t_post_end: float = 0.12
    max_steps: int = 200000
    max_wall_s: float | None = None
    dt0: float = 2e-4
    dt_max: float = 0.01
    dt_min: float = 1e-11
    dt_cut: float = 1e-7
    growth: float = 1.2
    courant: float = 0.4
    edge_courant: float = 0.5  # disk displacement per step, in edge element sizes
    remesh_step_factor: float = 0.5  # extra reduction of the first step after a remesh
    capillary: float = 0.25
    scale_rate: float = 0.04
    elements_per_scale: float = 12.0
    h_floor: float = 2e-5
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
    neck_stop: float = 1e-4
    rise_tol_factor: float = 0.05
    fold_stop: float = 2.0  # stop when a closing fold is narrower than this many element lengths
    snapshot_dt: float = 0.05
    snapshot_dt_post: float = 0.002
    snapshot_decades: float = 0.1
    field_snapshots: bool = True
    state_dt: float = 0.25
    newton_tolerance: float = 1e-8
    newton_floor: float = 1e-13

    def __post_init__(self):
        if self.r_cut is not None and not (0 < self.r_cut < self.focus_start):
            raise ValueError("r_cut must be positive and below focus_start")
        if not 0 < self.cut_landing <= 1:
            raise ValueError("cut_landing must lie in (0, 1]")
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
    remesh_count_seen: int = 0


class CollapseDriver:
    COLUMNS = ("step", "time", "dt", "phase", "z_disk", "r_n", "z_n", "ur_n", "uz_n", "R_z",
               "r_j", "z_b", "Q_j", "V_j", "z_tip", "uz_tip",
               "r_jd", "z_bd", "Q_jd", "V_jd", "z_tipd", "uz_tipd",
               "ell", "h_focus", "h_near", "focus_radius", "U", "volume", "kinetic_energy",
               "momentum_z", "potential_energy", "surface_energy", "dissipation", "area",
               "remesh_count", "wall_s", "R_tip", "R_tipd", "S", "fold_score", "fold_gap")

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

    # ------------------------------------------------------------------ measurement

    def _t(self) -> float:
        return self.pb.time()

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
        m: dict = {"time": self._t(), "z_disk": self.pb.phys.disk_height(self._t())}
        nan = math.nan
        for k in ("r_n", "z_n", "ur_n", "uz_n", "R_z", "r_j", "z_b", "Q_j", "V_j", "z_tip",
                  "uz_tip", "r_jd", "z_bd", "Q_jd", "V_jd", "z_tipd", "uz_tipd", "R_tip", "R_tipd"):
            m[k] = nan
        m["neck_index"] = -1
        if st.phase == "pre":
            c = chains[0]
            neck = find_neck(c)
            if neck is not None:
                m.update(r_n=neck.r_n, z_n=neck.z_n, ur_n=neck.ur_n, uz_n=neck.uz_n, R_z=neck.R_z,
                         neck_index=neck.index)
            ell = min(m["r_n"], 1.0) if math.isfinite(m["r_n"]) else 1.0
            ell_rate = ell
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
            m["up_index"], m["down_index"] = up.index, dn.index
            # Mesh scale: the jet-base radii and, once a jet stands, its tip radius (resolved down
            # to elements_per_scale floor elements), never above the cut radius. The step's
            # shrink-rate limit follows the jet-base radii only, which are smooth in time.
            tip_floor = s.elements_per_scale * s.h_floor
            bases = [x for x in (m["r_j"], m["r_jd"]) if math.isfinite(x) and x > 0]
            tips = [max(x, tip_floor) for x, born in ((m["R_tip"], up.jet_born),
                                                      (m["R_tipd"], dn.jet_born))
                    if born and math.isfinite(x) and x > 0]
            ell_rate = min(bases + [ref])
            ell = min(bases + tips + [ref])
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
        if st.phase == "post":
            for c in chains:
                f = fold_gap(c.r, c.z, r_max=radius)
                if f.score < m["fold_score"]:
                    m["fold_score"], m["fold_gap"], m["fold_r"], m["fold_z"] = f.score, f.gap, f.r, f.z
        m["U"] = max(speeds)
        obs = self.pb.observables()
        m.update(obs)
        m["surface_energy"] = self.pb.phys.surface_tension * obs["area"]
        m["remesh_count"] = self.pb.remesh_count
        m["chains"] = chains
        return m

    # ------------------------------------------------------------------ records

    def _event(self, kind: str, m: dict, **extra):
        rec = {"event": kind, "step": self.state.step, "time": m.get("time", self._t())}
        for k in ("r_n", "z_n", "r_j", "z_b", "r_jd", "z_bd", "ell", "h_near", "h_focus"):
            v = m.get(k)
            if isinstance(v, float) and math.isfinite(v):
                rec[k] = v
        rec.update(extra)
        self._events.write(json.dumps(rec, default=float) + "\n")

    def _write_row(self, m: dict, dt: float, wall: float):
        st = self.state
        vals = {"step": st.step, "dt": dt, "phase": 0 if st.phase == "pre" else 1, "wall_s": wall}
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
                  "chains": [len(c) for c in m["chains"]]}
        for k in ("r_n", "z_n", "ur_n", "R_z", "r_j", "z_b", "V_j", "r_jd", "z_bd", "V_jd", "ell"):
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
            time=m["time"], phase=st.phase, reason=reason, z_disk=m["z_disk"],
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
        meta.update(time=self._t(), remesh_count=self.pb.remesh_count, pinched=tmpl.pinched,
                    focus=None if focus is None else {"size": focus.size, "radius": focus.radius,
                                                      "grading": focus.grading})
        path.with_suffix(".json").write_text(json.dumps(meta, default=float, indent=1))
        st.states += 1
        st.last_state_t = self._t()

    def restore(self, meta: dict):
        """Continue the bookkeeping of the run that wrote a state (its JSON beside the dump)."""
        st = self.state
        for k in DriverState.__dataclass_fields__:
            if k in meta:
                setattr(st, k, meta[k])
        st.states = 0
        st.snapshots = 0
        st.fields = 0
        st.last_state_t = self._t()
        self.pb.remesh_count = int(meta.get("remesh_count", 0))
        tmpl = self.pb.active_mesh_template()
        tmpl.pinched = bool(meta.get("pinched", st.phase == "post"))
        focus = meta.get("focus")
        if focus:
            from .mesh import Focus
            tmpl.focus = Focus(size=float(focus["size"]), radius=float(focus["radius"]),
                               grading=float(focus["grading"]))
        self._events.write(json.dumps({"event": "restart", "time": self._t(), "phase": st.phase,
                                       "step": st.step, "pinched": tmpl.pinched,
                                       "focus": focus}, default=float) + "\n")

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
        try:
            plan = plan_cut(c.r, c.z, m["neck_index"], s.r_cut)
        except ValueError as exc:
            self._event("cut-deferred", m, error=str(exc))
            return m
        tmpl = pb.active_mesh_template()
        tmpl.pending_cut = plan
        self._set_focus(max(s.h_floor, min(m["h_focus"], s.r_cut / s.elements_per_scale)), m)
        # Across the cut the interface chart restarts on each new chain, so locate interface and
        # axis nodes in the old bulk by position; nodes in the former gas get pyoomph's blend.
        base = pb.mesh_interpolator

        class CutInterpolator(base):
            def __init__(self, old, new):
                super().__init__(old, new)
                self.bulk_locate_boundaries |= {"interface", "axis"}

        pb.force_remesh(interpolator=CutInterpolator)
        pb.assign_initial_values_impulsive(s.dt_cut)
        pb.timestepper.set_num_unsteady_steps_done(0)
        st.phase = "post"
        st.t_cut = self._t()
        st.restart_bdf1 = True
        st.dt_prev = s.dt_cut
        st.last_remesh_step = st.step
        st.ell_prev = math.nan
        after = self.measure()
        rec = {"r_cut": s.r_cut, "r_n_at_cut": m["r_n"], "z_n_at_cut": m["z_n"],
               "ur_n_at_cut": m["ur_n"], "R_z_at_cut": m["R_z"],
               "z_lower_tip": plan.z_lower_tip, "z_upper_tip": plan.z_upper_tip,
               "r_splice_lower": plan.r_splice_lower, "r_splice_upper": plan.r_splice_upper,
               "removed_nodes": plan.removed_nodes, "gas_volume_removed": plan.gas_volume_removed,
               "before": before,
               "after": {k: after[k] for k in before}}
        (self.out / "cut_diagnostics.json").write_text(json.dumps(rec, indent=1, default=float))
        self._event("cut", m, **{k: v for k, v in rec.items() if not isinstance(v, dict)})
        self._snapshot(after, "postcut")
        self.save_state("postcut")
        return after

    def _jet_neck(self, m: dict) -> tuple[float, float, str] | None:
        """Narrowest neck with a wider head on either jet: ``(r_neck, r_head, jet)`` or None."""
        out = None
        lower, upper = m["chains"]
        for name, chain, idx in (("upward", upper, m.get("up_index", -1)),
                                 ("downward", lower.reversed(), m.get("down_index", -1))):
            jn = jet_neck(chain, idx)
            if jn is not None and (out is None or jn[0] < out[0]):
                out = (jn[0], jn[1], name)
        return out

    # ------------------------------------------------------------------ stops

    def _stop(self, m: dict) -> dict | None:
        s, st = self.s, self.state
        if st.phase == "pre":
            r_n = m["r_n"]
            if math.isfinite(r_n):
                if s.r_cut is None and r_n < s.neck_stop:
                    return {"reason": "pinch-off-approach", "r_n": r_n}
        else:
            if self._t() - st.t_cut >= s.t_post_end:
                return {"reason": "post-cut-end", "t_after_cut": self._t() - st.t_cut}
            # the downward jet reaching the disk ends the single-bubble geometry
            if math.isfinite(m["z_tipd"]) and m["z_tipd"] - m["z_disk"] < 0.02:
                return {"reason": "downward-jet-at-disk", "gap": m["z_tipd"] - m["z_disk"]}
            # a fold closing near the axis (a cap rim meeting the cavity wall) would trap gas: a
            # topology change this driver does not make
            if m["fold_score"] < s.fold_stop:
                return {"reason": "self-contact-approach", "fold_score": m["fold_score"],
                        "fold_gap": m["fold_gap"], "fold_r": m["fold_r"], "fold_z": m["fold_z"]}
            # a jet shedding a drop is a topology change this driver does not make
            jn = self._jet_neck(m)
            if jn is not None and jn[0] < max(4 * s.h_floor, 0.1 * jn[1]):
                return {"reason": "jet-neck-approach", "jet": jn[2], "r_neck": jn[0], "r_head": jn[1]}
        return None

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
            if (st.phase == "pre" and s.r_cut is not None and math.isfinite(m["r_n"])
                    and m["r_n"] < s.cut_landing * s.r_cut):
                m = self._cut(m)
                if st.phase == "pre" and m["r_n"] < 0.2 * s.r_cut:
                    stop = {"reason": "cut-impossible", "r_n": m["r_n"]}
                    break
            geometry_stop = self._stop(m)
            if geometry_stop is not None:
                stop = geometry_stop
                break
            if st.restart_bdf1:
                dt = s.dt_cut
            else:
                if st.phase == "pre":
                    dt = min(s.dt_max, s.courant * m["h_focus"] / m["U"], s.t_end - t)
                else:
                    dt = min(s.dt_max, s.courant / max(m["S"], 1e-12), s.t_end - t)
                if self.pb.phys.weber is not None:
                    dt = min(dt, s.capillary * math.sqrt(self.pb.phys.weber * m["ell"] ** 3))
                if math.isfinite(st.ell_prev) and st.t_prev < t:
                    rate = (st.ell_prev - m["ell_rate"]) / (t - st.t_prev)
                    if rate > 0:
                        dt = min(dt, s.scale_rate * m["ell_rate"] / rate)
                dt = min(dt, s.growth * st.dt_prev) if st.dt_prev is not None else min(dt, s.dt0)
            # The disk nodes move by V dt at the start of a step while their neighbours wait for
            # Newton: keep that below a fraction of the edge element size. Right after a remesh
            # the mesh-velocity history (and with it pyoomph's predictor) is lost, so the first
            # step is reduced further.
            v_disk = max(self.pb.phys.disk_speed(t + dt), 0.05)
            cap = s.edge_courant * self.pb.mesh_settings.h_edge / v_disk
            if self.pb.remesh_count != st.remesh_count_seen:
                cap *= s.remesh_step_factor
                st.remesh_count_seen = self.pb.remesh_count
            if not st.restart_bdf1:
                dt = min(dt, cap)
            if dt < s.dt_min:
                stop = {"reason": "dt-floor", "dt": dt}
                break
            st.ell_prev, st.t_prev = m["ell_rate"], t
            wall0 = time.time()
            solves_before = pb.accepted_steps
            tol = max(s.newton_tolerance, s.newton_floor / dt)
            try:
                pb.run(t + dt, timestep=dt, maxstep=dt, outstep=False, temporal_error=1.0,
                       newton_solver_tolerance=tol)
            except RuntimeError as exc:
                if type(exc) is RuntimeError and exc.args == ("OomphException",):
                    error = pb.oomph_log_tail()[-4000:]
                    if MIN_DT_FAILURE in error:
                        stop = {"reason": "newton-failure-at-min-dt", "dt_attempted": dt,
                                "phase": st.phase, "r_n": m["r_n"], "r_j": m["r_j"]}
                        break
                raise
            st.restart_bdf1 = False
            # pyoomph halves a rejected step and keeps solving to t + dt, so one driver step may
            # hold several accepted solves; it is measured at its end. Count them all, and let the
            # next step grow from the last accepted solve rather than from the whole interval.
            substeps = max(1, pb.accepted_steps - solves_before)
            st.step += substeps
            dt = self._t() - t
            last = float(pb.time_pt().dt(0))
            st.dt_prev = last if 0 < last <= dt else dt
            m = self.measure()
            self._write_row(m, dt, time.time() - wall0)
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
                    m = self.measure()
            if self._t() - st.last_state_t >= s.state_dt:
                self.save_state()
        self._event("stop", m, **stop)
        self._snapshot(m, "stop")
        self.save_state("final")
        return {"stop": stop, "steps": st.step, "remesh_count": pb.remesh_count,
                "t_cut": st.t_cut, "phase": st.phase, "snapshots": st.snapshots,
                "wall_s": time.time() - wall_start}
