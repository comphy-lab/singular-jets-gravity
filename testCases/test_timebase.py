"""Software tests of the absolute-time split ``t = T + t_int`` (no pyoomph needed)."""

import math
import unittest
from fractions import Fraction

from gravity_collapse.timebase import (elapsed, needs_rebase, position_resolution, rebased,
                                       smallest_resolved_step, two_sum)


class TwoSumTests(unittest.TestCase):
    CASES = [(5.498986915141902, 1.5366777867581416e-13), (0.0, 5.499), (5.499, 0.0),
             (0.0006000000000000001, 0.0008), (1e16, 1.0), (-3.25, 1e-30), (2.0**-60, -7.0)]

    def test_the_split_is_exact(self):
        for a, b in self.CASES:
            with self.subTest(a=a, b=b):
                s, e = two_sum(a, b)
                self.assertEqual(Fraction(s) + Fraction(e), Fraction(a) + Fraction(b))
                self.assertEqual(s, a + b)
                self.assertLessEqual(abs(e), 0.5 * math.ulp(s))

    def test_a_rebase_keeps_the_absolute_time_bitwise(self):
        for offset, internal in self.CASES:
            with self.subTest(offset=offset, internal=internal):
                new_offset, new_internal = rebased(offset, internal)
                self.assertEqual(new_offset + new_internal, offset + internal)
                self.assertEqual(Fraction(new_offset) + Fraction(new_internal),
                                 Fraction(offset) + Fraction(internal))

    def test_after_a_rebase_small_steps_are_resolved(self):
        # Far from t = 0 a step of 1e-14 is quantised by the spacing of the doubles; after a
        # rebase the internal time restarts near zero and the same step is kept to round-off.
        t, dt = 5.498986915148304, 1e-14
        self.assertGreater(abs((t + dt) - t - dt) / dt, 1e-2)
        offset, internal = rebased(0.0, t)
        self.assertLess(abs((internal + dt) - internal - dt) / dt, 1e-15)
        # and the absolute time still advances by the step
        self.assertAlmostEqual((Fraction(offset) + Fraction(internal + dt)) - Fraction(t), dt,
                               delta=1e-15 * dt)


class NeedsRebaseTests(unittest.TestCase):
    def test_threshold_on_the_spacing_of_the_internal_time(self):
        t = 5.499  # spacing 2**-50, about 8.9e-16
        self.assertTrue(needs_rebase(t, 1e-10, 1e-6))
        self.assertFalse(needs_rebase(t, 1e-8, 1e-6))
        self.assertFalse(needs_rebase(1e-6, 1e-14, 1e-6))  # an internal time near zero

    def test_off_when_disabled_or_without_a_step(self):
        for fraction in (None, 0.0, -1.0):
            self.assertFalse(needs_rebase(5.499, 1e-14, fraction))
        for dt in (0.0, -1e-14, math.nan, math.inf):
            self.assertFalse(needs_rebase(5.499, dt, 1e-6))


class ElapsedTests(unittest.TestCase):
    def test_elapsed_time_is_exact_across_rebases(self):
        t0 = 5.498986915141902
        for offset0, internal0 in ((0.0, t0), rebased(0.0, t0), rebased(t0, 3e-16)):
            # a later state, rebased again: (T, t_int) with T + t_int = t0 + tau in exact arithmetic
            for tau in (1e-15, 7.3e-14, 2.5e-9, 0.12):
                total = Fraction(offset0) + Fraction(internal0) + Fraction(tau)
                offset = float(total)
                internal = float(total - Fraction(offset))
                with self.subTest(offset0=offset0, internal0=internal0, tau=tau):
                    got = elapsed(offset, internal, offset0, internal0)
                    self.assertLessEqual(abs(Fraction(got) - Fraction(tau)), math.ulp(tau))


class PositionResolutionTests(unittest.TestCase):
    def test_the_ratio_of_the_coordinate_spacing_to_the_displacement(self):
        spacing = 2.0**-50  # the doubles in [4, 8)
        self.assertEqual(position_resolution(-5.5, 1.0, 1e-14), spacing / 1e-14)
        self.assertEqual(position_resolution(5.5, 2.0, 1e-14), spacing / 2e-14)
        self.assertEqual(position_resolution(5.5, 1.0, 0.0), math.inf)
        self.assertEqual(position_resolution(5.5, 0.0, 1e-14), math.inf)

    def test_the_smallest_resolved_step(self):
        dt = smallest_resolved_step(-5.5, 1.0, 0.1)
        self.assertEqual(dt, 2.0**-50 / 0.1)
        self.assertAlmostEqual(position_resolution(-5.5, 1.0, dt), 0.1, delta=1e-15)
        for limit in (None, 0.0, -1.0):
            self.assertEqual(smallest_resolved_step(-5.5, 1.0, limit), 0.0)


if __name__ == "__main__":
    unittest.main()
