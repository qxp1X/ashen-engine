"""Rows of shared vertices are those of a mesh that shares none.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from types import SimpleNamespace
import unittest

import numpy as np

from studio.flatten import BLOCK, flatten


class Corners(unittest.TestCase):
    def items(self, order):
        """One mesh with shared vertices, and the same with each corner written out. Every point, colour and
        kind of surface is another one, and nobody uses the first vertex, which has no normal."""
        n = BLOCK+500
        rng = np.random.default_rng(4)
        values = dict(positions=rng.random((n, 3), "f4"), normals=rng.random((n, 3), "f4")+.1, surface=rng.random((n, 6), "f4"),
                      smoke=rng.random(n, "f4"))
        values["normals"][0] = 0
        material = SimpleNamespace(linear_rgb=lambda: (.1, .2, .3), roughness=.4, metallic=.5, grain=.6, reflection=.7)
        for shared in (True, False):
            mesh = SimpleNamespace(**(values if shared else {k: v[order] for k, v in values.items()}), corners=order if shared else None)
            plain = SimpleNamespace(positions=mesh.positions, normals=mesh.normals, corners=mesh.corners)
            yield [SimpleNamespace(mesh=m, material=material, transform=np.diag((1., 2., .5)), position=np.array((k, 0, 1.)),
                                   casts_shadow=k != 1) for k, m in enumerate((mesh, plain, mesh))]

    def test_same_rows(self):
        order = np.random.default_rng(5).integers(1, BLOCK+500, 3*4000)
        for kind in ("u4", "i8"):
            shared, written = self.items(order.astype(kind))
            for local in (False, True):
                a, b = (flatten(SimpleNamespace(objects=o), True, local, optics=True) for o in (shared, written))
                self.assertEqual(a[0].shape, (3*len(order), 19 if local else 16))
                np.testing.assert_allclose(a[0][:, :6], b[0][:, :6], rtol=1e-6)  # how a product is rounded depends on its place
                np.testing.assert_array_equal(a[0][:, 6:], b[0][:, 6:])
                np.testing.assert_allclose(a[1], b[1], rtol=1e-6)

    def test_a_corner_without_a_vertex(self):
        order = np.array((1, 2, 3, 1, 2, BLOCK+500))
        with self.assertRaises(IndexError):
            flatten(SimpleNamespace(objects=next(self.items_shared(order))), False, optics=True)

    def items_shared(self, order):
        shared = self.items(np.minimum(order, 5))
        first = next(shared)
        for item in first:
            item.mesh.corners = order
        yield first


if __name__ == "__main__":
    unittest.main()
