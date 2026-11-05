"""MKL Pardiso with a finiteness guard.

A Jacobian with non-finite entries (a mesh element turned inside out by a Newton update gives NaN in
the hyperelastic mesh law) must not reach Pardiso's analysis phase. Its value-dependent scaling
and matching is reused by every later numeric refactorisation of the same sparsity pattern, so
after one such system every retry with a smaller step also returns NaN. The guard rejects a
non-finite matrix, right-hand side or solution, discards the factorisation, and raises a
``SolverError``, which pyoomph reports to the time stepper as a failed Newton solve: the step is
retried with half the size, from a fresh analysis. Where MKL cannot be loaded the guard is not
available and :func:`guarded_pardiso` returns None.
"""

from __future__ import annotations

import numpy as np
from pyoomph.solvers.generic import SolverError

try:
    from pyoomph.solvers.pardiso import PardisoSolver
except (ImportError, RuntimeError):  # pyoomph raises RuntimeError when MKL cannot be loaded
    PardisoSolver = None


class NonFiniteLinearSystem(SolverError):
    """A linear system or its solution contained NaN or infinity."""


def guarded_pardiso(problem):
    """A :class:`GuardedPardisoSolver` for ``problem``, or None where MKL Pardiso is unavailable
    (pyoomph's default solver is then kept)."""
    return None if GuardedPardisoSolver is None else GuardedPardisoSolver(problem)


if PardisoSolver is None:
    GuardedPardisoSolver = None
else:
    class GuardedPardisoSolver(PardisoSolver):
        def __init__(self, problem, verbose: bool = False):
            super().__init__(problem, verbose=verbose)
            self.rejections = {"matrix": 0, "rhs": 0, "solution": 0}

        def _reject(self, what: str):
            self.rejections[what] += 1
            self._invalidate_factorisation()
            raise NonFiniteLinearSystem(f"non-finite {what} in the Newton system; the "
                                        "factorisation was discarded")

        def solve_serial(self, op_flag, n, nnz, nrhs, values, rowind, colptr, b, ldb, transpose):
            if op_flag == 1 and not np.all(np.isfinite(values)):
                self._reject("matrix")
            if op_flag == 2 and not np.all(np.isfinite(b)):
                self._reject("rhs")
            status = super().solve_serial(op_flag, n, nnz, nrhs, values, rowind, colptr, b, ldb,
                                          transpose)
            if op_flag == 2 and not np.all(np.isfinite(b)):
                self._reject("solution")
            return status
