# disk_cavity

[`run_disk_cavity.py`](run_disk_cavity.py) checks the case envelope, options and
output folder. A normal invocation requires the pinned pyoomph installation,
writes `run-manifest.json` and a start event, then raises `NotImplementedError`.
The solve step is not implemented and produces no solver output.
[`disk_cavity.json`](disk_cavity.json) is the default case.

```bash
python simulationCases/run_disk_cavity.py simulationCases/disk_cavity.json --out <new folder> [options]
python simulationCases/run_disk_cavity.py simulationCases/disk_cavity.json --out <new folder> --check
```

**Case envelope** (`pyoomph-case-v1`). Physical fields and scales remain to be
specified. Numerical options are recorded but do not yet govern a calculation.

| Field | Meaning |
|---|---|
| `schema` | `pyoomph-case-v1` |
| `case_id` | identifier of the case: letters, digits, `.`, `_` or `-` |
| `geometry.kind`, `.coordinates` | `planar` with `["x", "y"]` or `axisymmetric` with `["r", "z"]` |
| `geometry.frame` | `laboratory`, `lagrangian` or `co-moving` |
| `nondimensionalization` | the scale of each dimensional quantity |
| `physics.problem` | descriptive problem identifier; no model is implemented |

The runner refuses an invalid case or option, and an output folder that already holds
anything, before it writes. For a restart (`--restart-from <state>`), the runner checks
the state lineage and case; continuation of that state is unimplemented.
