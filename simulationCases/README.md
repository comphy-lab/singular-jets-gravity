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
| `physics.gas_model` | gas in the cavity below the mouth before the cut: `passive` (default), at atmospheric pressure; `bernoulli1d`, incompressible quasi-one-dimensional gas obeying the unsteady Bernoulli equation, with atmospheric static pressure at the mouth while gas leaves the cavity and atmospheric stagnation pressure while it enters; `nozzle`, a lumped adiabatic cavity below the neck, which with the inertia of the gas column above it forms a Helmholtz resonator, discharging through a quasi-steady isentropic nozzle that chokes at sonic speed, with a normal shock and pressure recovery above the neck |
| `physics.gas_density_ratio` | ambient `rho_gas/rho` (default `1.2e-3`), positive with `nozzle` |
| `physics.gas_sound_speed` | ambient speed of sound over the disk speed, `c0/V0` (default `343`, air for `V0 = 1 m/s`); sets the Mach number, and with `nozzle` the ambient pressure `rho_gas c0^2/gamma` |
| `physics.gas_gamma` | ratio of specific heats of the gas, in `(1, 3]` (default `1.4`); used by `nozzle` |
| `physics.gas_mach_limit` | `bernoulli1d` stops once the gas at the neck reaches this Mach number, in `(0, 1]` (default `0.3`) |
| `physics.gas_quasisteady_limit` | `nozzle` stops once the time sound takes from the neck to the mouth reaches this multiple of the closing time of the neck, its radius over its closing speed (default `1`, a choice: results approaching it lie at the edge of the quasi-steady approximation) |
| `physics.gas_unsteady` | `true` (default) keeps the unsteady term of the gas momentum equation |
| `physics.gas_mouth_z` | mouth height, above which the pressure is atmospheric (default `0`, the undisturbed surface) |

The options set every numerical parameter and the stop criterion: mesh sizes
(`--h-interface`, `--h-edge`, `--h-max`, `--grading`), resolution of the collapse
(`--elements-per-scale`, `--h-floor`, `--focus-start`), the smallest scale resolved after the
cut as a fraction of the cut radius (`--post-scale-floor`), step limits (`--courant`,
`--edge-courant`, `--scale-rate`, `--dt-max`), the cut radius (`--r-cut`, `0` stops before
pinch-off instead), the velocity taper in the former gas thread (`--no-cut-taper`), the joining of
closing gas folds after the cut (`--no-fold-merge`; folds are then not examined at all, so it also
turns the opening of liquid sheets off) and the velocity of the free surface across a merged pocket
(`--merge-keep-surface-velocity`; by default the whole pocket starts at rest), jet trimming
(`--no-tip-trim`, `--trim-cap`, `--trim-length`, `--trim-clearance`), the opening of a closing
liquid sheet (`--no-sheet-open`), the closure of a pit at a jet tip (`--no-tip-pit`), the
downward jet at the disk (`--disk-contact`, `--disk-clearance`, `--disk-clearance-bases`),
output cadence and stop times. With `--trim-cap radius` (the
default) a jet that has a neck narrower than its trim radius, or a stretch next to its base
narrower than the trim radius and longer than `--trim-length` base radii, is cut at the first node
towards the base where it is at least the trim radius wide, under a cap of that height; with
`--trim-cap neck` it is cut at the neck node under a cap of the neck radius, and there is no length
rule. After a jet's first trim its tip columns in `collapse.txt` follow the trimmed tip; the
columns `trims_up` and `trims_down` count each jet's trims, and `z_tipd_ballistic` is the lowest
free-flight height of the tips removed from the downward jet, which the stop at the disk takes
into account: with `--disk-contact stop` (the default) the run ends when the downward tip or that
estimate comes within 0.02 of the disk. With `--disk-contact trim`, a declared simplification,
the downward jet is trimmed whenever its tip comes within the disk clearance of the disk, the
larger of `--disk-clearance` (default 0.1, in disk radii, above 0.02) and `--disk-clearance-bases`
(default 2) downward jet-base radii: it is cut at the first node at least the clearance plus the
trim radius above the disk where it is at least the trim radius wide, under the radius cap, and
each removed tip reaching the disk in free flight is recorded (`removed-tip-at-disk` events,
column `removed_tips_at_disk`) instead of ending the run; the impact of that liquid on the disk
is not represented, the upward jet is not affected, and the column `disk_trims` counts these
trims. A
pit at a jet tip whose wall closes onto the axis (the fold criterion applied to the chain from
its tip to the pit's rim and its mirror image through the tip: a node closer to the axis than a
quarter of its arclength from the tip, within two element lengths of its image; column
`pit_score`, the gap in element lengths) is closed at the contact node by a cap meeting the axis
at right angles, the region the cap encloses with the old surface becoming liquid, its mesh nodes
at rest, those on the axis and on the cap included; for a pit narrower than an element this
mainly re-meshes the tip element (column `pits`; `--no-tip-pit` leaves it). A free-surface node,
or the innermost point of a quadratic free-surface edge, more than 0.01 local element lengths
across the axis (column `axis_margin`, the smallest ratio of radius to local element length)
stops the run with `axis-crossing`, which the runner treats as a failure, not a declared stop,
unless every such point lies in a pit that is then closed; pits at both tips are then closed
together in one rebuild, or neither is. `--disk-contact trim` needs trimming and is
refused with `--no-tip-trim`. `parameters.json` records the settings in
effect. The runner
refuses an invalid case or option, and an output folder that already holds anything, before it
writes. A restart
(`--restart-from <state>`) continues a state of the same case into its own new folder.
