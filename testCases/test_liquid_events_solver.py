"""Solver tests of the liquid-side event helpers of the problem on a coarse mesh (needs pyoomph).

The liquid that replaces a merged gas pocket starts at rest: by default every node inside the
pocket's polygon, the free surface on its boundary included; with ``keep_surface`` the free surface
spanning the former pocket keeps its velocity (the polygon has that surface on its boundary, where
an inside test is ambiguous).
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import pyoomph  # noqa: F401
except ImportError:
    pyoomph = None

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "simulationCases" / "disk_cavity.json"


@unittest.skipIf(pyoomph is None, "pyoomph is not installed")
class StillLiquidTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_a_stilled_pocket_keeps_its_free_surface_velocity_only_when_asked(self):
        from gravity_collapse.mesh import MeshSettings
        from gravity_collapse.meshguard import boundary_mask
        from gravity_collapse.parameters import Physics
        from gravity_collapse.problem import DiskCavityProblem
        from gravity_collapse.selfcontact import inside_loop

        physics = Physics.from_case(json.loads(CASE.read_text())["physics"])
        pb = DiskCavityProblem(physics, mesh=MeshSettings(h_interface=0.15, h_edge=0.04,
                                                          h_max=2.0, initial_interface_points=61))
        pb.set_output_directory(str(self.out / "still"))
        pb.quiet()
        with pb:
            pb.initialise()
            bulk = pb.get_mesh("liquid")
            idx = bulk.get_nodal_field_indices()
            iu, iv = idx["velocity_x"], idx["velocity_y"]
            nodes = list(bulk.nodes())
            xy = np.array([(n.x(0), n.x(1)) for n in nodes])
            surface = boundary_mask(bulk, xy, "interface")
            # a polygon whose upper edge runs along the undisturbed free surface z = 0, as the
            # bridge of a merge does along its own polygon; raised by a round-off-sized amount, so
            # that the inside test places the surface nodes in it, as it can do for a bridge
            top = 1e-9
            loop = np.array([(3.0, -0.6), (6.0, -0.6), (6.0, top), (3.0, top), (3.0, -0.6)])
            inside = inside_loop(loop, xy)
            interior = (xy[:, 0] > 3.0) & (xy[:, 0] < 6.0) & (xy[:, 1] > -0.6) & (xy[:, 1] < 0.0)
            on_edge = (xy[:, 0] > 3.0) & (xy[:, 0] < 6.0) & (np.abs(xy[:, 1]) < 1e-12)
            self.assertTrue(np.any(on_edge & surface & inside))
            for keep in (False, True):
                with self.subTest(keep_surface=keep):
                    for n in nodes:
                        n.set_value(iu, 1.0)
                        n.set_value(iv, 2.0)
                    changed = pb.still_liquid_in(loop, keep_surface=keep)
                    u = np.array([(n.value(iu), n.value(iv)) for n in nodes])
                    at_rest = np.all(u == 0.0, axis=1)
                    self.assertEqual(changed, int(at_rest.sum()))
                    self.assertTrue(np.all(at_rest[interior & ~surface]))
                    if keep:
                        np.testing.assert_array_equal(u[surface],
                                                      np.tile([1.0, 2.0], (surface.sum(), 1)))
                    else:
                        # every node the inside test places in the polygon, surface included
                        np.testing.assert_array_equal(at_rest, inside)
                        self.assertTrue(np.any(at_rest & surface))

if __name__ == "__main__":
    unittest.main()
