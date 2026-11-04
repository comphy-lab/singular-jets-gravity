# Solver instructions

Read `README.md` first. Keep library code in `src/gravity_collapse/`, the runner and case
schema in `simulationCases/`, and software tests in `testCases/`. Keep case validation
(`cases.py`), the case-schema table (`simulationCases/README.md`) and the runner's
`CASE_FIELDS_USED` aligned. Run tests from the root with
`python -m unittest discover -s testCases -t .`; the package is not installed by the project
configuration, so retain the existing test and runner import setup.

The driver, not pyoomph's own trigger, decides every mesh rebuild, so that the step after a
rebuild can be limited: a rebuild loses the mesh-velocity history, and an unlimited first
step lets the prescribed disk motion invert the elements at its edge. Keep that coupling when
changing remeshing or the step rules.

Distinguish independent code verification, code-to-code comparisons and comparison with
physical observations. The cut at pinch-off is a modelling step: report transfer budgets and
cut-radius sensitivity with any post-pinch result. pyoomph's coordinate-aware axisymmetric
integrals already include the $2\pi r$ measure.

All component content is public-candidate. Keep run output, provisional results and
operational records outside this repository. Preserve the pinned dependency in
`pyproject.toml` and `uv.lock` unless it is deliberately changed through the pinned-environment
workflow.
