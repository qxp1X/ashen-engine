"""Swarm packing shared by Linux OpenGL and Warp.

Modified 2026-12-28 by qxp1X, unofficial Linux work: tests of shared corners.
"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


class SwarmPacking(unittest.TestCase):
    def test_indexed_copies_across_batches(self):
        from studio import flatten
        from studio.swarm import Swarm, turns
        points = np.array([[0,0,0], [1,0,0], [1,0,1], [0,0,1]], "f4")
        order = np.array([0,1,2,0,2,3])
        mesh = SimpleNamespace(positions=points, normals=np.ones_like(points), corners=order,
                               surface=np.arange(24, dtype="f4").reshape(4, 6))
        places = np.arange(15).reshape(5, 3)
        spin = turns([0,1,0], np.arange(5)*.2)
        crowd = Swarm(mesh, places, spin, scale=[1,2,3], emission=np.arange(5))
        scene = SimpleNamespace(objects=[crowd])
        for optics in (False, True):
            expected, shadow = flatten.flatten(scene, local=True, optics=optics)
            np.testing.assert_array_equal(shadow, expected[:, :3])
            self.assertTrue(shadow.flags.c_contiguous)
            for size in (3, 13):
                # One mesh larger than the batch, then two copies and a tail.
                with self.subTest(optics=optics, size=size), patch.object(flatten, "BATCH", size):
                    rows, casters = flatten.flatten(scene, local=True, optics=optics)
                    np.testing.assert_array_equal(rows, expected)
                    np.testing.assert_array_equal(casters, shadow)
                    for copy in rows.reshape(5, 6, -1):
                        np.testing.assert_array_equal(copy[:, -3:], points[order])
                        np.testing.assert_array_equal(copy[:, 6:12], mesh.surface[order])

    def test_shared_matrices_keep_individual_translations_and_materials(self):
        from studio import flatten
        from studio.swarm import Swarm, turns
        rng = np.random.default_rng(71)
        mesh = SimpleNamespace(positions=rng.normal(size=(4, 3)), normals=rng.normal(size=(4, 3)),
                               corners=np.array([0, 1, 2, 0, 2, 3]))
        crowd = Swarm(mesh, rng.normal(size=(9, 3)), turns([1, 2, 3], .4), scale=[.4, 2, 3],
                      color=rng.random((9, 3)), emission=np.arange(9), tag=np.arange(9)+1)
        rows = crowd.records
        rows[:, 27] = np.arange(9)
        rows[:, 28:31] = rng.random((9, 3))
        # Three copies per batch. The next two batches differ only in one
        # normal matrix or one position matrix, respectively.
        rows[5, 12] *= -1
        rows[8, 0] *= -1
        scene = SimpleNamespace(objects=[crowd])
        for optics in (False, True):
            with patch.object(flatten, "BATCH", 6):
                single, shadow = flatten.flatten(scene, local=True, optics=optics)
            with patch.object(flatten, "BATCH", 18):
                packed, casters = flatten.flatten(scene, local=True, optics=optics)
            np.testing.assert_array_equal(packed, single)
            np.testing.assert_array_equal(casters, shadow)
            copies = packed.reshape(9, 6, -1)
            np.testing.assert_array_equal(copies[:, 0, 6:9], rows[:, 24:27])
            np.testing.assert_array_equal(copies[:, 0, 9:12], rows[:, 28:31])
            np.testing.assert_array_equal(copies[:, 0, 12:15], rows[:, 15:24:4])
            if optics:
                np.testing.assert_array_equal(copies[:, 0, 15], rows[:, 27])

    def test_shadow_selection_and_empty_swarms(self):
        from studio.flatten import flatten
        from studio.swarm import Swarm
        mesh = SimpleNamespace(positions=np.eye(3), normals=np.eye(3))
        empty = Swarm(mesh, [])
        visible = Swarm(mesh, [[1,2,3], [4,5,6]])
        skipped = Swarm(mesh, [[7,8,9]], shadow=False)
        for parts in ([empty], [skipped], [empty, skipped]):
            self.assertIsNone(flatten(SimpleNamespace(objects=parts))[1])
        scene = SimpleNamespace(objects=[skipped, empty, visible, skipped])
        rows, casters = flatten(scene)
        np.testing.assert_array_equal(casters, rows[3:9, :3])
        self.assertIsNone(flatten(scene, shadows=False)[1])

    def test_mixed_shadow_runs_and_normal_lengths(self):
        from studio.flatten import flatten
        from studio.swarm import Swarm, turns
        rng = np.random.default_rng(37)
        mesh = SimpleNamespace(positions=rng.normal(size=(9, 3)), normals=rng.normal(size=(9, 3)))
        crowd = Swarm(mesh, rng.normal(size=(7, 3)), turns([0,1,0], rng.random(7)),
                      scale=rng.uniform(.1, 3, (7, 3)))
        gap = Swarm(mesh, [[0,0,0]], shadow=False)
        tail = Swarm(mesh, [[1,2,3]])
        scene = SimpleNamespace(objects=[crowd, tail, gap, Swarm(mesh, []), tail])
        rows, casters = flatten(scene)
        self.assertTrue(casters.flags.c_contiguous)
        np.testing.assert_array_equal(casters, np.concatenate([rows[:72, :3], rows[81:, :3]]))
        matrices = crowd.records[:, 12:24].reshape(-1, 3, 4)[:, :, :3]
        expected = (mesh.normals @ matrices.transpose(0, 2, 1)).reshape(-1, 3).astype("f4")
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_array_equal(rows[:len(expected), 3:6], expected)

    def test_single_objects_on_both_sides_of_swarm(self):
        from studio.direct import Stage
        from studio.flatten import flatten
        stage = Stage(0, 1)
        stage.add("box", scale=(2,3,4))
        stage.add("box", scale=(.1,.3,.4))
        stage.swarm("box", [[0,0,0], [2,3,4]], scale=(1,1,2))
        stage.add("box", scale=(.2,.25,.3))
        rows, _ = flatten(stage.scene, optics=True)
        np.testing.assert_allclose(np.linalg.norm(rows[:, 3:6], axis=1), 1, atol=1e-6)

    def test_repeated_painted_parts_keep_transform_precision_and_order(self):
        from ashen_core.scene import Instance
        from studio import flatten
        from studio.scene import Surface
        from studio.swarm import Swarm, turns
        rng = np.random.default_rng(42)
        material = Surface("#54a6af", emission=.2, tag=17)
        mesh = SimpleNamespace(positions=rng.normal(size=(4,3)).astype("f4"),
                               normals=rng.normal(size=(4,3)).astype("f4"),
                               corners=np.array([0,1,2,2,3,0]), paint=object())
        items = []
        for i in range(15):
            turn = turns([1,2,3], i*.31) @ np.diag([.2, -1.2, 3])
            pos = rng.normal(size=3) + [128.000001,0,0]
            if i == 6:
                items.append(Swarm(mesh, [[0,1,2],[3,4,5]]))
            if i == 11:
                turn = turn.astype("f4")
            items.append(Instance(mesh, material if i != 9 else Surface("#ff4400"), pos, turn, i not in (3,4)))
        scene = SimpleNamespace(objects=items)
        with patch.object(flatten, "BATCH", 13):
            with patch.object(mesh, "paint", None):
                expected = flatten.flatten(scene, local=True, optics=True)
            with patch.object(flatten, "_copies", wraps=flatten._copies) as copies:
                actual = flatten.flatten(scene, local=True, optics=True)
                self.assertGreater(copies.call_count, 1)
            for left, right in zip(actual, expected):
                np.testing.assert_array_equal(left, right)


class SharedCorners(unittest.TestCase):
    """A vertex that several corners share is worked out once. The rows are those of every corner on its own."""

    def meshes(self):
        rng = np.random.default_rng(8)
        def mesh(count, order, **more):
            normals = rng.normal(size=(count, 3)).astype("f4")
            normals[[0, 2]] = 0  # no corner uses the first vertex. The third gives rows without a direction
            return SimpleNamespace(positions=rng.normal(size=(count, 3)).astype("f4"), normals=normals, corners=order, **more)
        order = rng.integers(1, 40, 240)
        order[0] = 2
        looks = rng.random((40, 6)).astype("f4")
        looks[:20, 5] = -rng.integers(1, 9, 20)  # skin, hair and eyes
        return dict(plain=mesh(40, order), few=mesh(400, order), alone=mesh(39, None), one=mesh(40, order.astype("u8")),
                    figure=mesh(40, order.astype("u4"), surface=looks), smoke=mesh(40, order, smoke=rng.random(40)),
                    layer=mesh(40, order, alive=.7), painted=mesh(40, order.astype("u4"), paint=object()))

    def rows(self, item, **asked):
        """The object with vertices of its own for every corner, which are laid out one by one."""
        from copy import copy
        from studio import flatten
        alone, mesh = copy(item), copy(item.mesh)
        for name in ("positions", "normals", "surface", "smoke"):
            if hasattr(mesh, name) and mesh.corners is not None:
                setattr(mesh, name, getattr(mesh, name)[mesh.corners])
        mesh.corners = None
        object.__setattr__(alone, "mesh", mesh)
        return flatten.flatten(SimpleNamespace(objects=[alone]), **asked)[0]

    def test_rows_are_the_same_to_the_bit(self):
        from ashen_core.scene import Instance
        from studio import flatten
        from studio.scene import Surface
        from studio.swarm import Swarm, turns
        rng = np.random.default_rng(9)
        meshes, looks = self.meshes(), (Surface("#54a6af", emission=.2, tag=17), Surface("#ff4400", metallic=.5))
        def placed(name, k, scale=(1, 1, 1)):
            return Instance(meshes[name], looks[k % 2], rng.normal(size=3)*50, turns([1, 2, 3], k*.31) @ np.diag(scale), k % 3 != 1)
        for optics, more in ((False, {}), (True, {}), (True, dict(data=True, matter=True))):
            names = [n for n in meshes if optics or n not in ("smoke", "painted")]
            items = [placed(n, k) for k, n in enumerate(names)] + [placed(n, k, (.2, -1.2, 3)) for k, n in enumerate(names)]
            items.insert(5, Swarm(meshes["plain"], rng.normal(size=(5, 3)), scale=[1, 2, 3]))
            if optics:  # copies next to each other are placed together
                items += [Instance(meshes["painted"], looks[0], rng.normal(size=3), turns([0, 1, 0], k*.2)*(k+1), True) for k in range(7)]
            for local in (False, True):
                for batch in (13, 500, flatten.BATCH):
                    asked = dict(local=local, optics=optics, **more)
                    with self.subTest(**asked, batch=batch), patch.object(flatten, "BATCH", batch), np.errstate(invalid="ignore"):
                        expected = [self.rows(i, **asked) for i in items]
                        rows, casters = flatten.flatten(SimpleNamespace(objects=items), **asked)
                        self.assertTrue(np.isnan(rows).any())
                        self.assertEqual(rows.tobytes(), np.concatenate(expected).tobytes())
                        casts = [e[:, :3] for i, e in zip(items, expected) if i.casts_shadow]
                        self.assertEqual(casters.tobytes(), np.concatenate(casts).tobytes())

    def test_a_shared_vertex_is_worked_out_once(self):
        from ashen_core.scene import Instance
        from studio import flatten
        from studio.scene import Surface
        meshes = self.meshes()
        for name, copies, lengths in (("plain", 1, 40), ("painted", 6, 240), ("few", 1, 240), ("alone", 1, 39)):
            items = [Instance(meshes[name], Surface("#ff4400"), np.zeros(3), np.eye(3), True)]*copies
            with self.subTest(name), patch.object(flatten, "_normalize", wraps=flatten._normalize) as normalize, np.errstate(invalid="ignore"):
                flatten.flatten(SimpleNamespace(objects=items), optics=True)
                self.assertEqual(sum(len(call.args[0]) for call in normalize.call_args_list), lengths)

    def test_a_corner_without_a_vertex(self):
        from ashen_core.scene import Instance
        from studio import flatten
        from studio.scene import Surface
        mesh = self.meshes()["plain"]
        mesh.corners = np.append(mesh.corners, 40)
        with self.assertRaises(IndexError):
            flatten.flatten(SimpleNamespace(objects=[Instance(mesh, Surface("#ff4400"), np.zeros(3), np.eye(3), True)]))
