"""disk_cavity: validate a case and record provenance; the solve step is not implemented.

The case file supplies the physics; the options supply every numerical parameter and the
stop criterion, and the run manifest records both. The default case is
``simulationCases/disk_cavity.json``.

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
# Envelope identity only; define the physical input inventory when implementing solve().
# Numerical options are recorded through argv and do not yet govern a calculation.
CASE_FIELDS_USED = ["schema", "case_id"]
UNITS = "nondimensional, with the scales declared in the case's nondimensionalization"
STOP_STATUSES = ("reached_stop",)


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
    parser.add_argument("--t-end", type=float, default=1.0, help="stop time")
    parser.add_argument("--max-steps", type=int, default=100000, help="refuse to take more steps")
    parser.add_argument("--max-wall-s", type=float, default=None, help="stop after this wall time")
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


def solve(args: argparse.Namespace, case: dict, restart: dict | None) -> dict:
    """Build the pyoomph problem from the case and options, run it into ``args.out`` and summarise.

    Replace this body with a call into the solver in ``src/gravity_collapse/``. Return
    ``{"status": "reached_stop"}`` only when the declared stop criterion was met.
    """
    raise NotImplementedError("define the disk_cavity solver in src/gravity_collapse/ and call it from solve()")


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
        stream.write(json.dumps({"event": "start", "case_id": case["case_id"], "component_commit": commit}) + "\n")
    summary = solve(args, case, restart)
    with (args.out / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "end", "status": summary.get("status")}) + "\n")
    return exit_status(summary)


if __name__ == "__main__":
    raise SystemExit(main())
