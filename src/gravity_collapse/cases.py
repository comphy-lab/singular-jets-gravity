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
    if physics.get("problem") != "disk_cavity":
        problems.append("physics.problem must be 'disk_cavity'")
    return problems + _disk_physics_problems(physics)


def disk_geometry_problems(geometry: Any) -> list[str]:
    """The disk-cavity solver supports only the axisymmetric laboratory-frame geometry."""
    if not isinstance(geometry, dict):
        return []
    problems = []
    if geometry.get("kind") != "axisymmetric" or geometry.get("coordinates") != ["r", "z"]:
        problems.append("disk_cavity requires geometry.kind 'axisymmetric' with coordinates ['r', 'z']")
    if geometry.get("frame") != "laboratory":
        problems.append("disk_cavity requires geometry.frame 'laboratory'")
    return problems


def _disk_physics_problems(physics: dict) -> list[str]:
    problems = []
    if not _positive(physics.get("froude")):
        problems.append("physics.froude must be a positive number")
    if physics.get("weber") is not None and not _positive(physics.get("weber")):
        problems.append("physics.weber must be a positive number or null (no surface tension)")
    if not _positive(physics.get("reynolds")):
        problems.append("physics.reynolds must be a positive number")
    if physics.get("disk_radius", 1.0) != 1.0:
        problems.append("physics.disk_radius must be 1 (lengths are scaled by it)")
    if physics.get("disk_slip", "free-slip") not in ("free-slip", "no-slip"):
        problems.append("physics.disk_slip must be 'free-slip' or 'no-slip'")
    if physics.get("edge_velocity", "solid") not in ("solid", "free"):
        problems.append("physics.edge_velocity must be 'solid' or 'free'")
    if physics.get("disk_slip", "free-slip") == "no-slip" and physics.get("edge_velocity", "solid") != "solid":
        problems.append("physics.edge_velocity must be 'solid' for a no-slip disk")
    if not _positive(physics.get("disk_ramp_time", 0.01)):
        problems.append("physics.disk_ramp_time must be a positive number")
    rc = physics.get("container_radius", 12.0)
    if not _positive(rc) or rc <= 2.0:
        problems.append("physics.container_radius must exceed 2")
    depth = physics.get("container_depth", 20.0)
    if not _positive(depth) or depth <= 2.0:
        problems.append("physics.container_depth must exceed 2")
    if physics.get("gas_model", "passive") not in ("passive", "bernoulli1d", "nozzle"):
        problems.append("physics.gas_model must be 'passive', 'bernoulli1d' or 'nozzle'")
    ratio = physics.get("gas_density_ratio", 1.2e-3)
    if not _number(ratio) or not 0 <= ratio < 1:
        problems.append("physics.gas_density_ratio must be a number in [0, 1)")
    elif physics.get("gas_model") == "nozzle" and not ratio > 0:
        problems.append("physics.gas_density_ratio must be positive with the nozzle gas")
    if not _positive(physics.get("gas_sound_speed", 343.0)):
        problems.append("physics.gas_sound_speed must be a positive number")
    mach = physics.get("gas_mach_limit", 0.3)
    if not _positive(mach) or mach > 1:
        problems.append("physics.gas_mach_limit must be a number in (0, 1]")
    if not isinstance(physics.get("gas_unsteady", True), bool):
        problems.append("physics.gas_unsteady must be true or false")
    if not _number(physics.get("gas_mouth_z", 0.0)):
        problems.append("physics.gas_mouth_z must be a number")
    gamma = physics.get("gas_gamma", 1.4)
    if not _number(gamma) or not 1 < gamma <= 3:
        problems.append("physics.gas_gamma must be a number in (1, 3]")
    if not _positive(physics.get("gas_quasisteady_limit", 1.0)):
        problems.append("physics.gas_quasisteady_limit must be a positive number")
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
    problems.extend(disk_geometry_problems(geometry))
    return problems


def validate_case(case: Any) -> None:
    """Refuse a case that :func:`case_problems` rejects, naming every problem."""
    problems = case_problems(case)
    if problems:
        raise SystemExit("invalid case: " + "; ".join(problems))
