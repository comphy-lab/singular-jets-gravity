# Solver instructions

Read `README.md` first. This is a scaffold, not an implemented cavity solver.
The default case and `--check` establish only the case envelope and runner
options, not valid physics. Select the physical scales, moving-solid and gas
models, boundary conditions and verification problem before implementing a
solver. Normal execution reaches `NotImplementedError` after the pyoomph
import and manifest creation.

Keep library code in `src/gravity_collapse/`, the runner and case schema in
`simulationCases/`, and software tests in `testCases/`. Keep case validation,
the case-schema description and the runner's recorded fields aligned. Run
tests from the root with `python3 -m unittest discover -s testCases -t .`.
The package is not installed by the project configuration, so retain the
existing test and runner import setup.

Distinguish independent code verification, code-to-code comparisons and
comparison with physical observations. A moving solid and a topology change
need their own transfer and balance checks. pyoomph's coordinate-aware
axisymmetric integrals already include the $2\pi r$ measure.

All component content is public-candidate. Keep run output, provisional
results and operational records outside this repository. Preserve the pinned
dependency in `pyproject.toml` and `uv.lock` unless it is deliberately changed
through the appropriate pinned-environment workflow.
