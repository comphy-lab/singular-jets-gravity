"""disk_cavity: a disk pulled through a free surface, its cavity, pinch-off and jets.

The case file supplies the physics (:mod:`gravity_collapse.parameters`); the options supply every
numerical parameter and the stop criterion, and the run manifest records both. The default case
is ``simulationCases/disk_cavity.json``.

    python simulationCases/run_disk_cavity.py simulationCases/disk_cavity.json --out <folder> [options]

Before it creates anything, the runner refuses an invalid case or option and an output
folder that already holds anything, for a fresh run and a restart alike. A restart
(``--restart-from``) continues a state of the same case into its own new folder; the run
list joins it to its parent with ``continues``. ``run-manifest.json`` is written before any
other output and is never replaced. ``--check`` stops after these checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gravity_collapse.cases import validate_case  # noqa: E402
from gravity_collapse.provenance import (  # noqa: E402
    MANIFEST, component_commit, create_run_manifest, pyoomph_revision, require_pinned_revision)

RUNNER_SCHEMA = "pyoomph-runner-manifest-v1"
CASE_FIELDS_USED = ["schema", "case_id", "physics.froude", "physics.weber", "physics.reynolds",
                    "physics.disk_radius", "physics.disk_slip", "physics.disk_ramp_time",
                    "physics.container_radius", "physics.container_depth", "physics.edge_velocity",
                    "physics.gas_model", "physics.gas_density_ratio", "physics.gas_sound_speed",
                    "physics.gas_mach_limit", "physics.gas_unsteady", "physics.gas_mouth_z",
                    "physics.gas_gamma", "physics.gas_quasisteady_limit"]
UNITS = "inertial: lengths R0 (disk radius), velocities V0 (disk speed), time R0/V0, pressure rho V0^2"
STOP_STATUSES = ("reached_stop",)
# the driver's declared stops: the end of the interval, the approach of a feature the method does
# not resolve (pinch-off without a cut, a jet neck, self-contact, the jet at the disk), the step
# below which the node coordinates no longer resolve the disk's displacement, and the limits of
# the gas models: with the bernoulli1d gas the Mach number at the neck beyond which an
# incompressible gas is not a model of air, with the nozzle gas the ratio of the acoustic time to
# the closing time of the neck beyond which a quasi-steady nozzle is not a model of the gas flow,
# and the sonic mass flux of a section that the nozzle law cannot choke. The axis guard
# (axis-crossing: the free surface across the axis, which no pit closure removed) is a failure of
# the method, not a declared stop
DECLARED_STOPS = frozenset({"end-time", "post-cut-end", "pinch-off-approach",
                            "downward-jet-at-disk", "self-contact-approach", "jet-neck-approach",
                            "precision-limit", "gas-mach-limit", "gas-quasi-steady-limit",
                            "gas-sonic-limit"})


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exit_status(summary: dict) -> int:
    """0 only for a run that reached its declared stop; any other ending is a non-zero exit."""
    return 0 if summary.get("status") in STOP_STATUSES else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", type=Path, help="pyoomph-case-v1 case file")
    parser.add_argument("--out", type=Path, required=True,
                        help="new or empty output folder; never one that already holds a run")
    parser.add_argument("--restart-from", type=Path, default=None,
                        help="state written by an earlier run of the same case; continues into --out")
    parser.add_argument("--t-end", type=float, default=8.0, help="stop time")
    parser.add_argument("--t-post-end", type=float, default=0.12,
                        help="stop this long after the cut")
    parser.add_argument("--max-steps", type=int, default=200000, help="refuse to take more steps")
    parser.add_argument("--max-wall-s", type=float, default=None, help="stop after this wall time")
    parser.add_argument("--r-cut", type=float, default=2e-3,
                        help="cut radius of the neck; 0 stops at the pinch-off approach instead")
    parser.add_argument("--no-cut-taper", action="store_true",
                        help="keep the transferred radial velocity in the former gas thread")
    parser.add_argument("--no-fold-merge", action="store_true",
                        help="stop at a closing gas fold instead of joining it; folds are then "
                             "not examined at all, so a closing liquid sheet is not opened "
                             "either (as with --no-sheet-open)")
    parser.add_argument("--merge-keep-surface-velocity", action="store_true",
                        help="after a merge, keep the transferred velocity on the free-surface "
                             "nodes across the former gas pocket; by default every node inside "
                             "the pocket's polygon starts at rest")
    parser.add_argument("--no-tip-trim", action="store_true",
                        help="stop at a jet neck instead of trimming the jet")
    parser.add_argument("--trim-cap", choices=("radius", "neck"), default="radius",
                        help="radius: cut a jet that is due for trimming at the first node, from "
                             "its neck or from the base end of its thin stretch towards the base, "
                             "where it is at least the trim radius wide, with a cap tangent to the "
                             "old surface there and the trim radius high (at most half the "
                             "distance to the old tip), so that the new tip is at least four "
                             "focus elements wide, and as high unless the old tip was nearer than "
                             "twice the trim radius (a neck whose cut is refused is cut at its "
                             "own node as with 'neck'); neck: cut at the "
                             "neck node with a quarter-ellipse cap of the neck radius, and no "
                             "length rule")
    parser.add_argument("--trim-length", type=float, default=10.0,
                        help="with --trim-cap radius, also trim a jet whose stretch next to its "
                             "base narrower than the trim radius is longer than this many base "
                             "radii; 0 never")
    parser.add_argument("--trim-clearance", type=float, default=0.5,
                        help="no trim cut and no deleted sheet lobe closer to a jet base than "
                             "this many base radii (at least the post-pinch floor)")
    parser.add_argument("--no-sheet-open", action="store_true",
                        help="stop at a closing liquid sheet instead of opening it")
    parser.add_argument("--no-tip-pit", action="store_true",
                        help="leave a pit at a jet tip instead of closing it. A pit is found by "
                             "joining each chain to its mirror image through its tip on the axis: "
                             "a node closer to the axis than a quarter of its arclength from the "
                             "tip, within two element lengths of its image (the fold criterion), "
                             "marks a wall closing onto the axis. By default the pit is closed at "
                             "the farthest such node short of the pit's rim (or, when that node "
                             "lies on or across the axis, at the first node beyond it off the "
                             "axis) by a cap meeting the axis at right angles, and the region the "
                             "cap encloses with the old surface becomes liquid, its mesh nodes, on "
                             "the axis and the cap included, at rest (a regularisation of the jet "
                             "tip; for a pit narrower than an element this mainly re-meshes the "
                             "tip element). A free-surface node, or the innermost point of a "
                             "quadratic free-surface edge, more than 0.01 local element lengths "
                             "across the axis stops the run (axis-crossing, a failure), unless "
                             "every such point lies in a pit that is then closed (pits at both "
                             "tips together, in one rebuild, or neither)")
    parser.add_argument("--disk-contact", choices=("stop", "trim"), default="stop",
                        help="stop: end the run when the downward jet, or the free-flight estimate "
                             "of a tip trimmed from it, comes within 0.02 of the disk; trim: trim "
                             "the downward jet whenever its tip comes within the disk clearance of "
                             "the disk, at the first node at least the clearance plus the trim "
                             "radius above the disk where the jet is at least the trim radius "
                             "wide, and record each removed tip reaching the disk instead of "
                             "stopping (the impact of that liquid on the disk is not represented; "
                             "needs trimming, so not with --no-tip-trim)")
    parser.add_argument("--disk-clearance", type=float, default=0.1,
                        help="with --disk-contact trim, the disk clearance is the larger of this "
                             "(in disk radii, above 0.02) and --disk-clearance-bases downward "
                             "base radii")
    parser.add_argument("--disk-clearance-bases", type=float, default=2.0,
                        help="with --disk-contact trim, the disk clearance in downward jet-base "
                             "radii (see --disk-clearance)")
    parser.add_argument("--h-interface", type=float, default=0.025)
    parser.add_argument("--h-edge", type=float, default=0.004)
    parser.add_argument("--h-max", type=float, default=0.8)
    parser.add_argument("--grading", type=float, default=0.25)
    parser.add_argument("--elements-per-scale", type=float, default=12.0)
    parser.add_argument("--h-floor", type=float, default=2e-5)
    parser.add_argument("--post-scale-floor", type=float, default=0.25,
                        help="after the cut, resolve no feature below this fraction of the "
                             "cut radius")
    parser.add_argument("--focus-start", type=float, default=0.25)
    parser.add_argument("--courant", type=float, default=0.4)
    parser.add_argument("--dt-max", type=float, default=0.01)
    parser.add_argument("--scale-rate", type=float, default=0.04)
    parser.add_argument("--edge-courant", type=float, default=0.5,
                        help="disk displacement per step in edge element sizes")
    parser.add_argument("--snapshot-dt", type=float, default=0.05)
    parser.add_argument("--snapshot-dt-post", type=float, default=0.002)
    parser.add_argument("--no-field-snapshots", action="store_true")
    parser.add_argument("--no-extrapolate", action="store_true",
                        help="start each Newton solve from the previous step instead of extrapolating")
    parser.add_argument("--check", action="store_true",
                        help="validate the case, options and output folder, then exit without output")
    return parser


def option_problems(args: argparse.Namespace) -> list[str]:
    """Every invalid option; empty when all are valid."""
    problems = []
    if not math.isfinite(args.t_end) or args.t_end <= 0:
        problems.append("--t-end must be finite and positive")
    if args.max_steps < 1:
        problems.append("--max-steps must be at least 1")
    for name in ("t_post_end", "h_interface", "h_edge", "h_max", "grading", "elements_per_scale",
                 "h_floor", "focus_start", "courant", "dt_max", "scale_rate", "edge_courant", "snapshot_dt",
                 "snapshot_dt_post"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            problems.append(f"--{name.replace('_', '-')} must be finite and positive")
    if not math.isfinite(args.post_scale_floor) or not 0 <= args.post_scale_floor <= 1:
        problems.append("--post-scale-floor must lie in [0, 1]")
    if not math.isfinite(args.r_cut) or args.r_cut < 0:
        problems.append("--r-cut must be finite and non-negative")
    elif args.r_cut >= args.focus_start:
        problems.append("--r-cut must be below --focus-start")
    for name in ("trim_length", "trim_clearance", "disk_clearance", "disk_clearance_bases"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            problems.append(f"--{name.replace('_', '-')} must be finite and non-negative")
    if args.disk_contact == "trim" and args.no_tip_trim:
        problems.append("--disk-contact trim trims the downward jet and cannot be combined with "
                        "--no-tip-trim")
    if args.disk_contact == "trim" and not args.disk_clearance > 0.02:
        problems.append("--disk-clearance must exceed 0.02, the stop distance at the disk, with "
                        "--disk-contact trim")
    if args.max_wall_s is not None and (not math.isfinite(args.max_wall_s) or args.max_wall_s <= 0):
        problems.append("--max-wall-s must be finite and positive")
    return problems


def output_problems(out: Path) -> list[str]:
    """A run, fresh or restart, needs a new folder or an empty one."""
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        return [f"{out} already holds a run or other files; every run, including a restart, "
                "needs its own new output folder"]
    return []


def parent_run(state: Path) -> Path | None:
    """The nearest folder holding a run manifest, from the state's folder up two levels."""
    folder = state.resolve().parent
    for candidate in (folder, *list(folder.parents)[:2]):
        if (candidate / MANIFEST).is_file():
            return candidate
    return None


def check_restart(state: Path, out: Path, case_sha256: str) -> dict:
    """Refuse a state that is missing, unattributable or of another case; return its record."""
    if not state.is_file():
        raise SystemExit(f"refused: restart state {state} does not exist")
    parent = parent_run(state)
    if parent is None:
        raise SystemExit(f"refused: restart state {state} cannot be checked: no {MANIFEST} in its run folder")
    try:
        record = json.loads((parent / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit("refused: restart parent manifest is unreadable") from exc
    if not isinstance(record, dict):
        raise SystemExit("refused: restart parent manifest must be an object")
    if record.get("case_sha256") != case_sha256:
        raise SystemExit(f"refused: restart state {state} belongs to another case (case_sha256 differs)")
    if out.resolve().is_relative_to(parent):
        raise SystemExit("refused: a restart writes to its own folder, not inside its parent run")
    return {"path": str(state.resolve()), "sha256": sha256(state),
            "parent_manifest": {"path": str(parent / MANIFEST), "sha256": sha256(parent / MANIFEST)}}


def driver_settings(args: argparse.Namespace):
    """The driver settings the options select (``--no-fold-merge`` also turns sheet opening off,
    and ``--trim-cap neck`` the length rule; the recorded settings show the values in effect)."""
    from gravity_collapse.driver import DriverSettings

    return DriverSettings(
        t_end=args.t_end, t_post_end=args.t_post_end, max_steps=args.max_steps,
        max_wall_s=args.max_wall_s, r_cut=args.r_cut if args.r_cut > 0 else None,
        cut_taper=not args.no_cut_taper, fold_merge=not args.no_fold_merge,
        merge_keep_surface_velocity=args.merge_keep_surface_velocity,
        tip_trim=not args.no_tip_trim, trim_cap=args.trim_cap,
        trim_length=args.trim_length, trim_clearance=args.trim_clearance,
        sheet_open=not args.no_sheet_open, tip_pit=not args.no_tip_pit,
        disk_contact=args.disk_contact, disk_clearance=args.disk_clearance,
        disk_clearance_bases=args.disk_clearance_bases,
        elements_per_scale=args.elements_per_scale, h_floor=args.h_floor,
        post_scale_floor=args.post_scale_floor, focus_start=args.focus_start,
        courant=args.courant, dt_max=args.dt_max,
        scale_rate=args.scale_rate, edge_courant=args.edge_courant, snapshot_dt=args.snapshot_dt,
        snapshot_dt_post=args.snapshot_dt_post, field_snapshots=not args.no_field_snapshots)


def solve(args: argparse.Namespace, case: dict, restart: dict | None) -> dict:
    """Build the pyoomph problem from the case and options, run it into ``args.out`` and summarise.

    Returns ``{"status": "reached_stop"}`` when the run met one of the driver's declared stops.
    """
    from gravity_collapse.driver import CollapseDriver
    from gravity_collapse.mesh import MeshSettings
    from gravity_collapse.parameters import Physics
    from gravity_collapse.problem import DiskCavityProblem

    physics = Physics.from_case(case["physics"])
    mesh = MeshSettings(h_interface=args.h_interface, h_edge=args.h_edge, h_max=args.h_max,
                        grading=args.grading)
    settings = driver_settings(args)
    out = args.out.resolve()
    (out / "parameters.json").write_text(json.dumps(
        {"physics": physics.__dict__, "mesh": mesh.__dict__, "driver": settings.__dict__},
        indent=1, default=str) + "\n")
    problem = DiskCavityProblem(physics, mesh=mesh)
    problem.extrapolate_guess = not args.no_extrapolate
    problem.set_output_directory(str(out))
    with problem:
        problem.initialise()
        driver = CollapseDriver(problem, settings, out)
        if restart is not None:
            from pyoomph.output.states import copy_state_file

            state = Path(restart["path"])
            local = out / "restart" / state.name
            local.parent.mkdir(exist_ok=True)
            copy_state_file(str(state), str(local))
            problem.load_state(str(local))
            meta = json.loads(state.with_suffix(".json").read_text(encoding="utf-8"))
            driver.restore(meta)
        result = driver.run()
    (out / "summary.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    reason = result["stop"]["reason"]
    return {"status": "reached_stop" if reason in DECLARED_STOPS else "stopped_early", **result}


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw)
    case_path = args.case.resolve()
    try:
        case = json.loads(case_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"refused: cannot read case {args.case}: {exc}") from exc
    validate_case(case)
    problems = option_problems(args) + output_problems(args.out)
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    case_sha256 = sha256(case_path)
    restart = None
    if args.restart_from is not None:
        restart = check_restart(args.restart_from, args.out, case_sha256)
    if args.check:
        print(json.dumps({"check": "passed", "case_id": case["case_id"], "case_sha256": case_sha256}))
        return 0
    try:
        import pyoomph
    except ImportError as exc:
        raise SystemExit("refused: pyoomph is not importable; use the pinned environment "
                         "(pyproject.toml, uv.lock)") from exc

    revision = require_pinned_revision(ROOT, pyoomph_revision())
    args.out.mkdir(parents=True, exist_ok=True)
    commit = component_commit(ROOT)
    manifest = {
        "schema": RUNNER_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "case_file": str(case_path),
        "case_sha256": case_sha256,
        "case_id": case["case_id"],
        "case_fields_used": CASE_FIELDS_USED,
        "units": UNITS,
        "argv": [str(Path(__file__).resolve()), *raw],
        "cwd": str(Path.cwd()),
        "out": str(args.out.resolve()),
        "runner": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        "component_commit": commit,
        "pyoomph": revision,
        "pyoomph_module": getattr(pyoomph, "__file__", None),
    }
    if restart is not None:
        manifest["restart_from"] = restart
    try:
        create_run_manifest(args.out, manifest)
    except FileExistsError as exc:
        raise SystemExit(f"refused: {args.out / MANIFEST} exists; a run manifest is never replaced") from exc
    with (args.out / "progress.jsonl").open("a", encoding="utf-8") as stream:
        cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        stream.write(json.dumps({"event": "start", "case_id": case["case_id"], "component_commit": commit,
                                 "cpus_allowed": cpus,
                                 "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}) + "\n")
    summary = solve(args, case, restart)
    with (args.out / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "end", "status": summary.get("status")}) + "\n")
    return exit_status(summary)


if __name__ == "__main__":
    raise SystemExit(main())
