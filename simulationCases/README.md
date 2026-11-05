# disk_cavity

[`run_disk_cavity.py`](run_disk_cavity.py) runs one case: a disk pulled through a free surface,
the collapse of its cavity and, after the cut at pinch-off, the jets.
[`disk_cavity.json`](disk_cavity.json) is the default case.

```bash
python simulationCases/run_disk_cavity.py simulationCases/disk_cavity.json --out <new folder> [options]
python simulationCases/run_disk_cavity.py simulationCases/disk_cavity.json --out <new folder> --check
```

**Case** (`pyoomph-case-v1`), in inertial units (lengths `R0`, velocities `V0`, time `R0/V0`,
pressure `rho V0^2`):

| Field | Meaning |
|---|---|
| `schema` | `pyoomph-case-v1` |
| `case_id` | identifier of the case: letters, digits, `.`, `_` or `-` |
| `geometry.kind`, `.coordinates` | `axisymmetric` with `["r", "z"]` |
| `geometry.frame` | `laboratory` |
| `nondimensionalization` | the scale of each dimensional quantity |
| `physics.problem` | `disk_cavity` |
| `physics.froude` | `Fr = V0^2/(g R0)` |
| `physics.weber` | `We = rho V0^2 R0/gamma`, or `null` for no surface tension |
| `physics.reynolds` | `Re = V0 R0/nu` |
| `physics.disk_radius` | `1` (lengths are scaled by it) |
| `physics.disk_slip` | `free-slip` or `no-slip` on the lower face of the disk |
| `physics.edge_velocity` | `solid`: the pinned contact point moves with the disk; `free`: its radial velocity is free (free-slip disk only) |
| `physics.disk_ramp_time` | time scale `t_r` of the start, `V(t) = 1 - exp(-t/t_r)` |
| `physics.container_radius`, `.container_depth` | container size below the undisturbed surface |

The options set every numerical parameter and the stop criterion: mesh sizes
(`--h-interface`, `--h-edge`, `--h-max`, `--grading`), resolution of the collapse
(`--elements-per-scale`, `--h-floor`, `--focus-start`), the smallest scale resolved after the
cut as a fraction of the cut radius (`--post-scale-floor`), step limits (`--courant`,
`--edge-courant`, `--scale-rate`, `--dt-max`), the cut radius (`--r-cut`, `0` stops before
pinch-off instead), the velocity taper in the former gas thread (`--no-cut-taper`), the joining of
closing gas folds after the cut (`--no-fold-merge`), output cadence and stop times. The runner
refuses an invalid case or option, and an output folder that already holds anything, before it
writes. A restart
(`--restart-from <state>`) continues a state of the same case into its own new folder.
