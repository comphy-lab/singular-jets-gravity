"""Runner contracts that need no solver run: refusal paths, the manifest and run scripts.

The runner refuses an invalid case, and an output folder that already holds anything,
for a fresh run and a restart alike, before it creates anything. It writes its manifest
before any other output and never replaces it. Every ``run_*.sh`` must parse against the
options of the runner it calls.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "simulationCases" / "run_disk_cavity.py"
CASE = ROOT / "simulationCases" / "disk_cavity.json"
SCRIPT_FOLDERS = ("simulationCases", "validationCases", "verificationCases", "modelComparisonCases")


def load(path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(f"runner_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runner_calls(script: Path) -> list[tuple[str, list[str]]]:
    """Each ``run_*.py`` invocation in a shell script: the runner's file name and its arguments."""
    text = re.sub(r"\\\n", " ", script.read_text(encoding="utf-8"))
    calls = []
    for line in text.splitlines():
        tokens = shlex.split(line, comments=True)
        for index, token in enumerate(tokens):
            if re.fullmatch(r"run_[A-Za-z0-9_-]+\.py", Path(token).name):
                arguments = [item for item in tokens[index + 1:] if item not in {"$@", "${@}"}]
                calls.append((Path(token).name, arguments))
                break
    return calls


def resolve_runner(script: Path, name: str) -> Path:
    """The runner a script calls: beside the script, then in simulationCases/, then unique elsewhere."""
    for candidate in (script.parent / name, ROOT / "simulationCases" / name):
        if candidate.is_file():
            return candidate
    matches = [path for folder in SCRIPT_FOLDERS for path in (ROOT / folder).rglob(name)]
    if len(matches) != 1:
        raise AssertionError(f"{script.name}: cannot identify runner {name}: {matches}")
    return matches[0]


class RefusalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runner = load(RUNNER)

    def refused(self, *argv: str) -> str:
        with self.assertRaises(SystemExit) as stop:
            self.runner.main(list(argv))
        return str(stop.exception)

    def parent_run(self, folder: Path, case: Path = CASE) -> Path:
        """A finished run folder of ``case`` with one state file."""
        folder.mkdir(parents=True)
        (folder / "run-manifest.json").write_text(json.dumps({"case_sha256": sha256(case)}), encoding="utf-8")
        state = folder / "state_0001.dump"
        state.write_bytes(b"state")
        return state

    def test_exit_status_is_zero_only_at_the_declared_stop(self) -> None:
        self.assertEqual(self.runner.exit_status({"status": "reached_stop"}), 0)
        self.assertIn("precision-limit", self.runner.DECLARED_STOPS)
        for failure in ("newton-failure-at-min-dt", "newton-failure-after-rescues", "dt-floor",
                        "wall-time", "max-steps", "cut-impossible"):
            self.assertNotIn(failure, self.runner.DECLARED_STOPS)
        for status in ("wall_limit", "step_limit", "newton_failure", "running", None):
            self.assertEqual(self.runner.exit_status({"status": status}), 1, status)

    def test_invalid_case_is_refused_before_any_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad, out = Path(tmp) / "bad.json", Path(tmp) / "out"
            bad.write_text(json.dumps({"schema": "other"}), encoding="utf-8")
            self.assertIn("invalid case", self.refused(str(bad), "--out", str(out)))
            self.assertFalse(out.exists())

    def test_invalid_option_is_refused_before_any_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            self.assertIn("--t-end", self.refused(str(CASE), "--out", str(out), "--t-end", "-1"))
            for floor in ("-0.1", "1.5", "nan"):
                self.assertIn("--post-scale-floor",
                              self.refused(str(CASE), "--out", str(out), "--post-scale-floor",
                                           floor))
            self.assertFalse(out.exists())

    def test_fresh_run_into_an_existing_run_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "run-manifest.json").write_text("{}", encoding="utf-8")
            self.assertIn("own new output folder", self.refused(str(CASE), "--out", str(out)))
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["run-manifest.json"])

    def test_restart_into_an_existing_run_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = self.parent_run(Path(tmp) / "parent")
            out = Path(tmp) / "continuation"
            out.mkdir()
            (out / "progress.jsonl").write_text("", encoding="utf-8")
            message = self.refused(str(CASE), "--out", str(out), "--restart-from", str(state))
            self.assertIn("own new output folder", message)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["progress.jsonl"])

    def test_restart_state_must_exist_and_belong_to_this_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "continuation"
            missing = Path(tmp) / "missing.dump"
            self.assertIn("does not exist", self.refused(str(CASE), "--out", str(out), "--restart-from", str(missing)))
            orphan = Path(tmp) / "orphan" / "state.dump"
            orphan.parent.mkdir()
            orphan.write_bytes(b"state")
            self.assertIn("cannot be checked", self.refused(str(CASE), "--out", str(out), "--restart-from", str(orphan)))
            other = Path(tmp) / "other.json"
            other.write_text(json.dumps({"case_id": "other"}), encoding="utf-8")
            foreign = self.parent_run(Path(tmp) / "foreign", case=other)
            self.assertIn("another case", self.refused(str(CASE), "--out", str(out), "--restart-from", str(foreign)))
            state = self.parent_run(Path(tmp) / "parent")
            nested = state.parent / "continuation"
            self.assertIn("not inside its parent", self.refused(str(CASE), "--out", str(nested), "--restart-from", str(state)))
            self.assertFalse(out.exists() or nested.exists())

    def test_check_creates_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(self.runner.main([str(CASE), "--out", str(out), "--check"]), 0)
            self.assertEqual(json.loads(printed.getvalue())["check"], "passed")
            self.assertFalse(out.exists())

    def test_manifest_is_written_first_and_never_replaced(self) -> None:
        stand_in = types.ModuleType("pyoomph")
        pin = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["uv"]["sources"]["pyoomph"]["rev"]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.dict(sys.modules, {"pyoomph": stand_in}), \
                mock.patch.object(self.runner, "pyoomph_revision", return_value={"version": "test", "url": "test", "commit": pin}), \
                mock.patch.object(self.runner, "solve", side_effect=RuntimeError("solver stopped")):
            out = Path(tmp) / "out"
            with self.assertRaises(RuntimeError):
                self.runner.main([str(CASE), "--out", str(out)])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["progress.jsonl", "run-manifest.json"])
            manifest = json.loads((out / "run-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["case_sha256"], sha256(CASE))
            self.assertEqual(manifest["case_id"], json.loads(CASE.read_text(encoding="utf-8"))["case_id"])
            self.assertEqual(manifest["case_fields_used"], self.runner.CASE_FIELDS_USED)
            self.assertIn(str(CASE), manifest["argv"])
            self.assertEqual(set(manifest["pyoomph"]), {"version", "url", "commit"})
            self.assertTrue(manifest["component_commit"])
            before = (out / "run-manifest.json").read_bytes()
            self.assertIn("own new output folder", self.refused(str(CASE), "--out", str(out)))
            self.assertEqual((out / "run-manifest.json").read_bytes(), before)

    def test_unknown_or_wrong_dependency_commit_is_refused_before_output(self) -> None:
        for commit in (None, "0" * 40):
            with tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.dict(sys.modules, {"pyoomph": types.ModuleType("pyoomph")}), \
                    mock.patch.object(self.runner, "pyoomph_revision", return_value={"commit": commit}):
                out = Path(tmp) / "out"
                self.assertIn("project pin", self.refused(str(CASE), "--out", str(out)))
                self.assertFalse(out.exists())

    def test_corrupt_parent_manifest_is_refused_before_output(self) -> None:
        for contents in ("{", "[]"):
            with tempfile.TemporaryDirectory() as tmp:
                state = self.parent_run(Path(tmp) / "parent")
                (state.parent / "run-manifest.json").write_text(contents)
                out = Path(tmp) / "out"
                self.assertIn("parent manifest", self.refused(str(CASE), "--out", str(out), "--restart-from", str(state)))
                self.assertFalse(out.exists())


class OptionTests(unittest.TestCase):
    def settings(self, *options):
        runner = load(RUNNER)
        return runner.driver_settings(runner.build_parser().parse_args(
            [str(CASE), "--out", "x", *options]))

    def test_the_liquid_event_switches_reach_the_driver(self) -> None:
        on = self.settings()
        self.assertTrue(on.tip_trim and on.sheet_open and on.fold_merge)
        self.assertEqual((on.trim_cap, on.trim_length, on.trim_clearance), ("radius", 10.0, 0.5))
        self.assertFalse(on.merge_keep_surface_velocity)
        off = self.settings("--no-tip-trim", "--no-sheet-open")
        self.assertFalse(off.tip_trim or off.sheet_open)
        self.assertTrue(off.fold_merge)
        rule = self.settings("--trim-cap", "neck", "--trim-clearance", "1.0",
                             "--merge-keep-surface-velocity")
        self.assertEqual((rule.trim_cap, rule.trim_clearance), ("neck", 1.0))
        self.assertTrue(rule.merge_keep_surface_velocity)
        self.assertEqual(rule.trim_length, 0.0)  # no length rule with the neck cut
        self.assertEqual(self.settings("--trim-length", "0").trim_length, 0.0)

    def test_without_merging_no_sheet_is_opened(self) -> None:
        s = self.settings("--no-fold-merge")
        self.assertFalse(s.fold_merge or s.sheet_open)
        self.assertFalse(s.__dict__["sheet_open"])  # as recorded in parameters.json

    def test_invalid_trim_options_are_refused(self) -> None:
        runner = load(RUNNER)
        for option in (["--trim-length", "-1"], ["--trim-clearance", "nan"]):
            with self.subTest(option=option):
                args = runner.build_parser().parse_args([str(CASE), "--out", "x", *option])
                self.assertTrue(runner.option_problems(args))

    def test_the_pit_and_disk_options_reach_the_driver(self) -> None:
        on = self.settings()
        self.assertTrue(on.tip_pit)
        self.assertEqual((on.disk_contact, on.disk_clearance, on.disk_clearance_bases),
                         ("stop", 0.1, 2.0))
        self.assertEqual(on.axis_tolerance, 0.01)
        off = self.settings("--no-tip-pit", "--disk-contact", "trim", "--disk-clearance", "0.2",
                            "--disk-clearance-bases", "4")
        self.assertFalse(off.tip_pit)
        self.assertEqual((off.disk_contact, off.disk_clearance, off.disk_clearance_bases),
                         ("trim", 0.2, 4.0))

    def test_invalid_disk_options_are_refused(self) -> None:
        runner = load(RUNNER)
        parse = runner.build_parser().parse_args
        for option in (["--disk-clearance", "-1"], ["--disk-clearance-bases", "nan"],
                       ["--disk-contact", "trim", "--disk-clearance", "0.02"],
                       ["--disk-contact", "trim", "--no-tip-trim"]):
            with self.subTest(option=option):
                self.assertTrue(runner.option_problems(parse([str(CASE), "--out", "x", *option])))
        self.assertFalse(runner.option_problems(parse([str(CASE), "--out", "x",
                                                        "--disk-clearance", "0.02"])))
        self.assertFalse(runner.option_problems(parse([str(CASE), "--out", "x",
                                                        "--no-tip-trim"])))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse([str(CASE), "--out", "x", "--disk-contact", "bounce"])


class RunScriptTests(unittest.TestCase):
    def test_every_run_script_parses_against_its_runner(self) -> None:
        scripts = sorted(path for folder in SCRIPT_FOLDERS for path in (ROOT / folder).rglob("run_*.sh"))
        if not scripts:
            self.skipTest("no run_*.sh scripts yet")
        for script in scripts:
            with self.subTest(script=str(script.relative_to(ROOT))):
                if shutil.which("bash"):
                    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
                    self.assertEqual(syntax.returncode, 0, syntax.stderr)
                calls = runner_calls(script)
                self.assertTrue(calls, "the script never calls a run_*.py runner")
                for name, arguments in calls:
                    runner = load(resolve_runner(script, name))
                    try:
                        args = runner.build_parser().parse_args(arguments)
                    except SystemExit:
                        self.fail(f"{script.name}: {name} rejects {arguments}")
                    case = str(args.case).replace("${here}", str(script.parent)).replace("$here", str(script.parent))
                    case = case.replace("${root}", str(ROOT)).replace("$root", str(ROOT))
                    if "$" not in case:
                        self.assertTrue(Path(case).is_file(), f"{script.name}: case {case} is missing")


if __name__ == "__main__":
    unittest.main()
