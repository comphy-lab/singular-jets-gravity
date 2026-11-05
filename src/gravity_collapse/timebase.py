"""Absolute time as an offset plus pyoomph's internal time, and the resolution of node positions.

pyoomph advances a single double-precision time. The spacing of the doubles near ``t = 5`` is
``2**-50``, about ``8.9e-16``, so a step of ``1e-14`` taken there is quantised to about ten per
cent, and so are pyoomph's end time of a step, the time of a retried one and the step sizes the
BDF weights are built from. The problem therefore splits the absolute time into ``t = T + t_int``:
``T`` is a global parameter of the pyoomph problem that enters the prescribed disk motion, and
``t_int`` is pyoomph's time. A rebase moves ``T`` by the current ``t_int``, so that ``t_int``
restarts near zero and the step lengths are again resolved far below the step.

The split is exact (Knuth's two-sum): after a rebase ``T + t_int`` is the same real number as before
and its double rounding, the absolute time the driver reads, is bitwise unchanged. oomph-lib stores
the time of the current level and the sizes of the previous steps, not the times of the previous
levels, so the step history and with it the weights of the BDF schemes are untouched.

The rebase resolves time only. Node coordinates remain absolute doubles: a node near ``|z| = 5.5``
is stored to a spacing of about ``8.9e-16``, and the prescribed disk position is rounded to that
spacing whatever the split of its time. A node moving at unit speed over a step ``dt`` is displaced
by ``dt``, so the mesh velocity the BDF formula derives from its positions carries a relative error
of order ``ulp(z)/dt``: about ten per cent at ``dt = 1e-14`` and of order one at ``dt = 1e-15``.
:func:`position_resolution` is that ratio; the driver declares a stop before a step it cannot
resolve.
"""

from __future__ import annotations

import math


def two_sum(a: float, b: float) -> tuple[float, float]:
    """``(s, e)`` with ``s = fl(a + b)`` and ``a + b = s + e`` exactly (round-to-nearest)."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def rebased(offset: float, internal: float) -> tuple[float, float]:
    """The new ``(offset, internal)`` pair: the offset absorbs the internal time, and the internal
    time keeps only the rounding remainder (at most half a spacing of the new offset), so
    ``offset + internal`` is unchanged as a real number."""
    return two_sum(offset, internal)


def needs_rebase(internal: float, dt: float, fraction: float | None) -> bool:
    """Whether the spacing of the doubles at the internal time exceeds ``fraction`` of the step
    ``dt`` about to be taken; never when ``fraction`` is ``None`` or not positive."""
    if fraction is None or not fraction > 0 or not (dt > 0 and math.isfinite(dt)):
        return False
    return math.ulp(abs(internal)) > fraction * dt


def elapsed(offset: float, internal: float, offset0: float, internal0: float) -> float:
    """``(offset + internal) - (offset0 + internal0)``, correctly rounded.

    The four terms are summed exactly (``math.fsum``) before the single rounding, so the elapsed
    time keeps a relative precision of one rounding of itself, rather than the spacing of the
    doubles at the absolute time that the difference of two rounded absolute times would carry,
    whatever the split of either time."""
    return math.fsum((offset, internal, -offset0, -internal0))


def position_resolution(extent: float, speed: float, dt: float) -> float:
    """``ulp(extent) / (speed dt)``: the spacing of the doubles at the coordinate ``extent`` against
    the displacement of a node moving at ``speed`` over the step ``dt``; infinite for a step or
    speed that is not positive."""
    if not (dt > 0 and speed > 0):
        return math.inf
    return math.ulp(abs(extent)) / (speed * dt)


def smallest_resolved_step(extent: float, speed: float, limit: float | None) -> float:
    """The step below which :func:`position_resolution` exceeds ``limit``; zero when ``limit`` is
    ``None`` or not positive."""
    if limit is None or not limit > 0 or not speed > 0:
        return 0.0
    return math.ulp(abs(extent)) / (speed * limit)
