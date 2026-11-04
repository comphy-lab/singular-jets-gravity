"""Software test of the free-surface decimation used by every mesh rebuild (needs pyoomph)."""

import unittest

import numpy as np

try:
    from gravity_collapse.mesh import decimate
except ImportError:  # pyoomph is not installed
    decimate = None


@unittest.skipIf(decimate is None, "pyoomph is not installed")
class DecimateTests(unittest.TestCase):
    def test_keeps_ends_and_reaches_target_spacing(self):
        x = np.linspace(0.0, 1.0, 1001)
        chain = [(float(a), 0.0) for a in x]
        out = decimate(chain, lambda px, py: 0.05)
        self.assertEqual(out[0], chain[0])
        self.assertEqual(out[-1], chain[-1])
        gaps = np.diff([p[0] for p in out])
        self.assertTrue(np.all(gaps >= 0.6 * 0.05 - 1e-12) or len(out) <= 3)
        self.assertLess(len(out), 40)

    def test_fine_target_keeps_points(self):
        chain = [(float(a), 0.0) for a in np.linspace(0.0, 1.0, 11)]
        self.assertEqual(decimate(chain, lambda px, py: 1e-3), chain)

    def test_graded_target(self):
        x = np.linspace(0.0, 1.0, 2001)
        chain = [(float(a), 0.0) for a in x]
        out = np.array([p[0] for p in decimate(chain, lambda px, py: 0.002 + 0.1 * px)])
        self.assertLess(np.diff(out[:5]).max(), 0.01)
        self.assertGreater(np.diff(out[-5:-1]).min(), 0.03)


if __name__ == "__main__":
    unittest.main()
