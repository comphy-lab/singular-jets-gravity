"""Library code for the disk_cavity simulations.

- ``gravity_collapse.cases``: validation of ``pyoomph-case-v1`` case files, run before any output.
- ``gravity_collapse.provenance``: the component commit, the installed pyoomph revision and the
  exclusive run manifest.

Solver modules belong here as well. Runners in ``simulationCases/`` and in the evidence
folders parse options, validate the case and call this package; they hold no solver code.
"""
