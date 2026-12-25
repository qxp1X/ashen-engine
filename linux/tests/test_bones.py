"""Checks for bodies that bend by their bones, drawn by renderers whose GPU does not bend them.

Added 2026-12-24 by qxp1X, unofficial Linux work.
Modified 2026-12-25 by qxp1X, unofficial Linux work: the skin, cloth, eyes and hair of sculptures.
"""
import unittest
from unittest.mock import Mock, patch

import numpy as np


def tube(sides=16, rows=21):
    """A standing tube of radius .1 from 0 to 1 with one bone below its middle and one above."""
    from studio.bones import BIND, outer
    from studio.sculpt import Figure, indices
    a = np.linspace(-np.pi, np.pi, sides)
    z, a = np.meshgrid(np.linspace(0, 1, rows), a, indexing="ij")
    n = np.stack((np.cos(a), np.sin(a), 0*a), -1).reshape(-1, 3).astype("f4")
    p = n*np.float32(.1)
    p[:, 2] = z.ravel()
    surface = np.tile(np.array([.8, .3, .1, 0, 0, -5], "f4"), (len(p), 1))
    rest = Figure(p, n, surface, indices(rows, sides).astype("u4").ravel())
    upper = np.clip((p[:, 2]-.35)/.3, 0, 1)
    bind = np.zeros(len(p), BIND)
    bind["weight"][:, 0], bind["weight"][:, 1] = np.round(65535*(1-upper)), np.round(65535*upper)
    bind["bone"][:, 1] = 1
    bind["middle"][:, 2] = p[:, 2]
    return rest, bind, outer(p, bind, 2)


def pose(angle, whole=False):
    """The tube with its upper bone, or both, turned about X at half its height."""
    from studio.bones import Bent, told
    from studio.sculpt import rotate
    rest, bind, some = tube()
    turn, pivot = rotate(angle).astype(float), np.array([0, 0, .5])
    R = np.stack((turn if whole else np.eye(3), turn))
    T = np.stack([pivot-r@pivot for r in R])
    return rest, Bent(rest, bind, told(R, T), some), turn, pivot


def scene(mesh, **place):
    from studio.direct import Stage
    s = Stage(0, 1)
    s.camera((3, -2, 1), (0, 0, .5), 30)
    s.light((1, -.6, .8), 2, fog=0)
    s.add(mesh, "#ffffff", **place)
    return s


class Bones(unittest.TestCase):
    def test_a_rigid_turn_is_the_turned_mesh(self):
        rest, bent, turn, pivot = pose(50, whole=True)
        body = bent.whole()
        np.testing.assert_allclose(body.positions, (rest.positions-pivot)@turn.T+pivot, atol=1e-5)
        np.testing.assert_allclose(body.normals, rest.normals@turn.T, atol=2e-3)

    def test_a_bend_keeps_the_ends_and_faces_with_its_triangles(self):
        from studio.bones import facing
        rest, bent, turn, pivot = pose(70)
        body = bent.whole()
        low, high = rest.positions[:, 2] < .3, rest.positions[:, 2] > .7
        np.testing.assert_allclose(body.positions[low], rest.positions[low], atol=1e-5)
        np.testing.assert_allclose(body.positions[high], ((rest.positions-pivot)@turn.T+pivot)[high], atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(body.normals, axis=1), 1, atol=1e-5)
        inner = (rest.positions[:, 2] > .02) & (rest.positions[:, 2] < .98)
        inner &= np.abs(rest.positions[:, 1]) < .0999  # the seam has triangles on one side only
        way = facing(body.positions, body.corners)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        self.assertGreater((way*body.normals).sum(1)[inner].min(), .97)

    def test_the_reach_for_the_camera_stays(self):
        """Framing uses a few points. They have to lie on the whole body."""
        _, bent, _, _ = pose(70)
        some = bent.positions
        self.assertLess(len(some), len(bent.rest.positions))
        gap = np.linalg.norm(some[:, None]-bent.whole().positions[None], axis=2).min(1)
        self.assertLess(gap.max(), 1e-5)

    def test_it_draws_like_the_same_mesh_turned_as_an_object(self):
        from ashen_core import Renderer
        rest, bent, turn, pivot = pose(50, whole=True)
        with Renderer(160, 90, 256, 1) as r:
            a = scene(bent)
            b = scene(rest, pos=pivot-turn@pivot, rot=(50, 0, 0))
            a, b = (r.render(s.scene, s.view).astype(int) for s in (a, b))
        self.assertGreater((a != a[0, 0]).any(axis=2).mean(), .03)
        self.assertLess(np.abs(a-b).mean(), .1)

    def test_a_scene_with_a_figure_becomes_triangles(self):
        """It stopped with an IndexError. The tube stands in for a picture, which takes a minute to bring in."""
        from studio import figures
        from studio.flatten import flatten
        from studio.surfaces import Refinement
        from studio.scene import Shot
        rest, bent, turn, pivot = pose(70)
        bent.joints = {}
        tube = Mock(skins=[{"f": rest.corners}]*2)
        tube.mesh.return_value = bent
        with patch.object(figures, "load", return_value=tube):
            shot = Shot({"version": "1", "duration": 2, "materials": {"floor": {"color": "#bbaa99"}},
                         "camera": {"eye": [0, -4, 1], "target": [0, 0, .5]},
                         "objects": {"fox": {"shape": "figure", "figure": "fox", "material": "floor"}}})
        scene, _ = shot.frame(0)
        Refinement(shot.data, 360).apply(scene, shot.meshes)  # part of every still and movie
        rows, casters = flatten(scene)
        np.testing.assert_array_equal(rows[:, :3], bent.whole().positions[rest.corners])
        np.testing.assert_array_equal(casters, rows[:, :3])
        np.testing.assert_allclose(rows[:, 6:12], np.tile(np.array([.8, .3, .1, .57, 0, 0], "f4"), (len(rows), 1)))

        # OpenGL knows the kinds of a character (-5) and of a picture (-8), and shades those of a sculpture (from -9 on) as
        # the same thing of a character. Warp knows none.
        for kind, shown in ((-5, -5), (-8, -8), (-9, -1), (-9.3, -2), (-12, -5)):
            rest.surface[:, 5] = kind
            np.testing.assert_allclose(flatten(scene, optics=True)[0][:, 9:12],
                                       np.tile((0, 0, shown), (len(rows), 1)), atol=1e-6)
            self.assertEqual(flatten(scene)[0][:, 11].min(), 0)

    def test_an_eye_of_a_sculpture_has_a_pupil_and_a_white(self):
        from studio.direct import Stage
        from studio.flatten import flatten
        from studio.sculpt import Figure
        surface = np.zeros((4, 6), "f4")
        surface[:, :3], surface[:, 3], surface[:, 5] = (.1, .3, .5), (0, .6, 1.5, 0), (-10, -10, -10, -5)
        points = np.array([(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1)], "f4")
        stage = Stage(0, 1)
        stage.add(Figure(points, points+1, surface, np.arange(4, dtype="u4")[[0, 1, 2, 3, 2, 1]]))
        kept = surface.copy()
        rows = flatten(stage.scene)[0]  # Warp has them in the colours of the points
        self.assertLess(rows[0, 6:9].max(), .01)
        np.testing.assert_allclose(rows[1, 6:9], (.1, .3, .5), atol=1e-6)
        self.assertGreater(rows[2, 6:9].min(), .4)
        np.testing.assert_allclose(rows[:4, 9:12], np.tile((.57, 0, 0), (4, 1)), atol=1e-6)
        rows = flatten(stage.scene, optics=True)[0]  # OpenGL draws them itself, from the place on the iris
        np.testing.assert_allclose(rows[:4, 6:9], surface[:4, :3], atol=1e-6)
        np.testing.assert_allclose(rows[:4, 9:12], [(0, 0, -4), (.6, 0, -4), (1.5, 0, -4), (0, 0, -5)], atol=1e-6)
        np.testing.assert_array_equal(surface, kept)  # the next frame starts from the same sculpture

    def test_a_hair_turns_to_the_eye_and_is_no_row_of_dots(self):
        """Hairs far thinner than a pixel, seen on their edge."""
        from ashen_core import Renderer
        from studio.direct import Stage
        from studio.flatten import flatten
        from studio.strands import ribbons
        n = 40
        high = np.linspace(-9, 9, 9)
        lines = np.stack((np.zeros((n, 9)), np.linspace(-8, 8, n)[:, None]+.1*high, np.tile(high, (n, 1))), 2)
        hair = ribbons(lines, .02, np.tile((.8, .1, .05), (n, 1)))
        s = Stage(0, 1)
        s.camera((1, 0, 0), (0, 0, 0), 12)
        s.light((1, -.3, .2), 2, ambient=.3, fog=0)
        s.add(hair, scale=2)
        rows = flatten(s.scene, optics=True)[0]
        np.testing.assert_allclose(abs(rows[:, 10]).max(), .0002, rtol=.02)  # half its width in metres, twice as large
        np.testing.assert_allclose(abs(rows[:, 4:6]@(.1, 1))/1.01**.5, 1, atol=1e-5)  # the way it runs
        with Renderer(160, 160, samples=4) as r:
            seen = np.asarray(r.render(s.scene, s.view, shadows=False))[..., :3].astype(int)
        red = seen[..., 0]-seen[..., 2] > 20  # against a blue sky
        crossed = (np.diff(red.astype(int), axis=1) > 0).sum(1)
        self.assertGreater(np.median(crossed), 15)  # a row of the picture meets most of the hairs in view

    def test_a_scene_without_hair_is_drawn_by_the_programs_it_always_had(self):
        """One more line in a shader, even one that is never reached, moves pixels elsewhere by a level."""
        from hashlib import sha256
        from ashen_core import Renderer, renderer
        from studio.direct import Stage
        from studio.strands import ribbons
        parts = renderer.sections(renderer.SOURCE.read_text(), ("film", "screen"))
        said = sha256()
        for stage in sorted({s for part in (renderer.PROGRAMS, renderer.EXTRA, renderer.FILM, renderer.SCREEN) for pair in part.values() for s in pair}):
            for k in range(16):
                defines = {f"ASHEN_{word}": k >> i & 1 for i, word in enumerate(("LINEAR", "FILM", "SCREEN", "MANY"))} | {"ASHEN_PAINT": 0}
                text = renderer.stage_source(parts, stage, defines)
                self.assertNotIn("//// +", text)
                for name in renderer.HAIR:
                    self.assertNotIn(parts[name].strip(), text)
                said.update(text.encode())
        # The programs of commit f58c4d2. This number changes only together with the pictures that everything is compared with.
        self.assertEqual(said.hexdigest()[:32], "f1928fb3902da46cf57e55e57a0e2671")
        lines = np.stack((np.zeros((9, 5)), np.linspace(-8, 8, 9)[:, None]+np.zeros(5), np.tile(np.linspace(-9, 9, 5), (9, 1))), 2)
        for hair in (False, True):
            s = Stage(0, 1)
            s.camera((1, 0, 0), (0, 0, 0), 20)
            s.add("sphere", "#8899aa", scale=.05)
            if hair:
                s.add(ribbons(lines, .1, np.ones((9, 3))*.5))
            with Renderer(32, 32, samples=1) as r:
                r.render(s.scene, s.view)
                self.assertEqual("surface hair" in r.programs, hair)


if __name__ == "__main__":
    unittest.main()
