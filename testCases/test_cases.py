"""Every committed case is valid, and the case validator names each defect."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from gravity_collapse.cases import SCHEMA, case_problems, validate_case

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASE = ROOT / "simulationCases" / "disk_cavity.json"
CASE_FOLDERS = ("simulationCases", "validationCases", "verificationCases", "modelComparisonCases")


def committed_cases() -> list[tuple[Path, dict]]:
    """Every ``pyoomph-case-v1`` file in the case-owning folders; other JSON is skipped."""
    cases = []
    for folder in CASE_FOLDERS:
        for path in sorted((ROOT / folder).rglob("*.json")):
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict) and value.get("schema") == SCHEMA:
                cases.append((path, value))
    return cases


class CommittedCaseTests(unittest.TestCase):
    def test_default_case_is_committed(self) -> None:
        self.assertTrue(DEFAULT_CASE.is_file())

    def test_every_committed_case_is_valid(self) -> None:
        cases = committed_cases()
        self.assertTrue(cases)
        for path, case in cases:
            with self.subTest(case=str(path.relative_to(ROOT))):
                self.assertEqual(case_problems(case), [])


class ValidatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case = json.loads(DEFAULT_CASE.read_text(encoding="utf-8"))

    def test_each_defect_is_named(self) -> None:
        defects = {
            "schema": lambda c: c.update(schema="other"),
            "case_id": lambda c: c.update(case_id=""),
            "geometry.kind": lambda c: c["geometry"].update(kind="spherical"),
            "geometry.coordinates": lambda c: c["geometry"].update(
                coordinates=list(reversed(c["geometry"]["coordinates"]))),
            "geometry.frame": lambda c: c["geometry"].update(frame="rotating"),
            "nondimensionalization": lambda c: c.update(nondimensionalization={}),
            "physics.problem": lambda c: c["physics"].update(problem=""),
        }
        for name, spoil in defects.items():
            case = copy.deepcopy(self.case)
            spoil(case)
            with self.subTest(defect=name):
                problems = case_problems(case)
                self.assertTrue(any(name in problem for problem in problems), problems)
                with self.assertRaises(SystemExit):
                    validate_case(case)

    def test_every_problem_is_reported_together(self) -> None:
        problems = case_problems({"schema": "other", "geometry": {}, "physics": {}})
        for field in ("schema", "case_id", "geometry.kind", "geometry.frame",
                      "nondimensionalization", "physics"):
            self.assertTrue(any(field in problem for problem in problems), (field, problems))

    def test_a_non_object_is_refused(self) -> None:
        self.assertEqual(case_problems([]), ["the case is not a JSON object"])

    def test_unhashable_geometry_kinds_name_all_problems(self) -> None:
        for kind in ([], {}, ["axisymmetric"]):
            case = copy.deepcopy(self.case)
            case["geometry"]["kind"] = kind
            case["physics"]["problem"] = ""
            problems = case_problems(case)
            self.assertTrue(any("geometry.kind" in p for p in problems))
            self.assertTrue(any("physics.problem" in p for p in problems))


class DiskGeometryTests(unittest.TestCase):
    def _case(self):
        import json
        from pathlib import Path as _P
        return json.loads((_P(__file__).resolve().parents[1] / "simulationCases" / "disk_cavity.json").read_text())

    def test_default_case_is_valid(self):
        from gravity_collapse.cases import case_problems
        self.assertEqual(case_problems(self._case()), [])

    def test_planar_geometry_and_other_frames_are_refused(self):
        from gravity_collapse.cases import case_problems
        planar = self._case()
        planar["geometry"].update(kind="planar", coordinates=["x", "y"])
        self.assertTrue(any("axisymmetric" in p for p in case_problems(planar)))
        moving = self._case()
        moving["geometry"]["frame"] = "co-moving"
        self.assertTrue(any("laboratory" in p for p in case_problems(moving)))


if __name__ == "__main__":
    unittest.main()
