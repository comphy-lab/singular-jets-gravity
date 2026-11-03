"""Validation of ``pyoomph-case-v1`` case files before a run.

A case supplies the physics of one simulation; every numerical parameter and the stop
criterion come from the runner's options, which the run manifest records. Every runner
validates the whole case before it creates any output, and the validator names every
problem, so a malformed case fails before a run starts rather than part-way.
"""

from __future__ import annotations

import math
import re
from typing import Any

SCHEMA = "pyoomph-case-v1"
CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
COORDINATES = {"planar": ["x", "y"], "axisymmetric": ["r", "z"]}
FRAMES = ("laboratory", "lagrangian", "co-moving")


def _number(value: Any) -> bool:
    """A finite int or float; booleans and integers too large for a float are not numbers here."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _positive(value: Any) -> bool:
    return _number(value) and value > 0


def physics_problems(physics: dict) -> list[str]:
    """Every way ``physics`` departs from what the runners read.

    Add one check for each physics field a runner reads (``_number`` and ``_positive``
    help with numbers), list that field in the runner's ``CASE_FIELDS_USED`` and in the
    case-schema table of ``simulationCases/README.md``. Append every problem; never stop
    at the first.
    """
    problems = []
    if not isinstance(physics.get("problem"), str) or not physics["problem"].strip():
        problems.append("physics.problem must be a non-empty string")
    return problems


def case_problems(case: Any) -> list[str]:
    """Every way ``case`` departs from the schema the runners support; empty when it is valid."""
    if not isinstance(case, dict):
        return ["the case is not a JSON object"]
    problems = []
    if case.get("schema") != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}")
    case_id = case.get("case_id")
    if not isinstance(case_id, str) or not CASE_ID.fullmatch(case_id):
        problems.append("case_id must be 1-80 letters, digits, '.', '_' or '-', starting with a letter or digit")
    geometry = case.get("geometry")
    if not isinstance(geometry, dict):
        problems.append("geometry must be an object")
    else:
        kind = geometry.get("kind")
        if not isinstance(kind, str) or kind not in COORDINATES:
            problems.append("geometry.kind must be 'planar' or 'axisymmetric'")
        elif geometry.get("coordinates") != COORDINATES[kind]:
            problems.append(f"geometry.coordinates must be {COORDINATES[kind]} for {kind} geometry")
        if geometry.get("frame") not in FRAMES:
            problems.append("geometry.frame must be one of " + ", ".join(FRAMES))
    scales = case.get("nondimensionalization")
    if not isinstance(scales, dict) or not scales:
        problems.append("nondimensionalization must be a non-empty object")
    physics = case.get("physics")
    if not isinstance(physics, dict) or not physics:
        problems.append("physics must be a non-empty object")
    else:
        problems.extend(physics_problems(physics))
    return problems


def validate_case(case: Any) -> None:
    """Refuse a case that :func:`case_problems` rejects, naming every problem."""
    problems = case_problems(case)
    if problems:
        raise SystemExit("invalid case: " + "; ".join(problems))
