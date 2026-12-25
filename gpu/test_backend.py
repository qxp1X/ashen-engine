"""Run Ashen's original renderer tests and headless-specific checks on one device.

Modified 2026-12-25 by qxp1X, unofficial Linux work: lamps, pictures and shader hooks stop with a message, and
painted triangles, pixel edges and the mirror image are where they belong.
"""
import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "gpu"), str(ROOT / "mac"), str(ROOT / "Ashen Core/tests")]

from ashen_core import Camera, Material, Scene, Sun, box
import test_core
import test_shadow_receivers
import backend
from video import stream
from studio import agent
from studio.schema import Problem
from studio_backend import WarpStudio


class HeadlessTests(unittest.TestCase):
    def test_empty_scene_clipping_and_lifetime(self):
        s = Scene()
        cam = Camera.look_at((0, -2, 1), (0, 0, 1), near=1, far=3)
        with self.renderer(41, 27, samples=2) as r:
            sky = r.render(s, cam)
            self.assertEqual(sky.dtype, np.uint8)
            self.assertFalse(np.array_equal(sky[0], sky[-1]))
            s.add(box(.2, .2, 2), Material("#dd3300"), (0, -1.6, 0))
            s.add(box(.2, .2, 2), Material("#dd3300"), (0, 2, 0))
            np.testing.assert_array_equal(sky, r.render(s, cam))
            s.add(box(.2, .2, 2), Material("#dd3300"))
            self.assertFalse(np.array_equal(sky, r.render(s, cam)))
        with self.assertRaisesRegex(RuntimeError, "closed"):
            r.render(s, cam)

    def test_frozen_geometry_tracks_camera_light_and_shadows(self):
        from copy import copy
        scene = Scene()
        scene.add(box(9, 9, .2), Material("#927b60"), (0, 0, -.2), casts_shadow=False)
        scene.add(box(2, 2, 2), Material("#af8058"))
        camera = Camera.look_at((5, -7, 4), (0, 0, 1))
        other = Camera.look_at((6, -4, 5), (0, 0, 1))
        later = copy(scene)
        later.ambient = .12
        with self.renderer(96, 54, samples=1) as r:
            first = r.render(scene, camera)
            moved = r.render(later, other)
            unshadowed = r.render(later, other, shadows=False)
            self.assertFalse(np.array_equal(first, moved))
            self.assertFalse(np.array_equal(moved, unshadowed))
            scene._static_token = later._static_token = object()
            with patch.object(backend, "mesh", wraps=backend.mesh) as build:
                np.testing.assert_array_equal(r.render(scene, camera), first)
                np.testing.assert_array_equal(r.render(later, other), moved)
                self.assertEqual(build.call_count, 2)  # geometry and the one caster
                np.testing.assert_array_equal(r.render(later, other, shadows=False), unshadowed)
                self.assertEqual(build.call_count, 3)
                np.testing.assert_array_equal(r.render(scene, camera), first)
                self.assertEqual(build.call_count, 5)
                empty = Scene()
                empty._static_token = object()
                sky = r.render(empty, camera)
                self.assertFalse(np.array_equal(first, sky))
                np.testing.assert_array_equal(r.render(scene, camera), first)
                self.assertEqual(build.call_count, 7)
        self.assertIsNone(r._frozen)

    def test_material_tracks_refresh_without_rebuilding_fixed_meshes(self):
        from studio.scene import Shot
        data = dict(version="1", duration=1, camera=dict(eye=[2,-6,3], target=[0,0,0], fov=40),
                    materials=dict(gold=dict(color="#fa8030"), blue=dict(color="#1266aa")),
                    objects=dict(a=dict(shape="box", material="gold", position=[-.8,0,0]),
                                 b=dict(shape="box", material="blue", position=[.8,0,0])),
                    tracks={"materials.gold.emission": [[0,0], [1,2]],
                            "materials.blue.roughness": [[0,.1], [1,.9]]})
        shot = Shot(data)
        self.assertFalse(shot.static)
        frames = [shot.frame(t) for t in (0, .5, 1, 0)]
        studio = WarpStudio(self.device)
        with self.renderer(96,54,samples=1) as fresh:
            expected = [fresh.render(*frame) for frame in frames]
        self.assertFalse(np.array_equal(expected[0], expected[2]))
        for reuse in (True, False):
            _, settings = studio.resolve(dict(reuse=reuse, samples=1), "render", "draft", 96,54,4,24)
            with self.renderer(96,54,**settings) as r, patch.object(backend, "mesh", wraps=backend.mesh) as build:
                for frame, pixels in zip(frames, expected):
                    np.testing.assert_array_equal(r.render(*frame), pixels)
                self.assertEqual(build.call_count, 1 if reuse else 4)

    def test_mesh_reuse_checks_placement_order_and_shadow_membership(self):
        from studio.world import settle
        scene = Scene()
        cam = Camera.look_at((1,-6,3), (0,0,0))
        shape = settle(box(1,1,1))
        a = scene.add(shape, Material("#fa8030"), (-1,0,0))
        scene.add(shape, Material("#1266aa"), (1,0,0))
        with self.renderer(80,48,reuse_meshes=True) as r, patch.object(backend, "flatten", wraps=backend.flatten) as pack:
            first = r.render(scene, cam)
            a.position[2] += .5
            moved = r.render(scene, cam)
            self.assertFalse(np.array_equal(first, moved))
            a.transform[0,0] *= .5
            r.render(scene, cam)
            scene.objects.reverse()
            r.render(scene, cam)
            a.casts_shadow = False
            r.render(scene, cam)
            self.assertEqual(pack.call_count, 5)
            a.mesh = box(1,1,1)
            r.render(scene, cam)
            r.render(scene, cam)
            self.assertEqual(pack.call_count, 7)

    def test_swarm_material_changes_and_in_place_motion(self):
        from studio.swarm import Swarm
        from studio.world import settle
        cam = Camera.look_at((0,-5,2), (0,0,.3))
        scene = Scene()
        shape = settle(box(.4,.4,.4))
        scene.add(shape, Material("#1266aa"), (1.5,0,.4), casts_shadow=False)
        crowd = Swarm(shape, [[-1,0,.4],[0,0,.4]], color="#ee5500")
        scene.objects.extend([Swarm(shape, []), crowd])
        with self.renderer(96,54,samples=1) as fresh, self.renderer(96,54,samples=1,reuse_meshes=True) as r:
            def check():
                expected = fresh.render(scene, cam)
                with patch.object(backend, "mesh", wraps=backend.mesh) as build:
                    np.testing.assert_array_equal(r.render(scene, cam), expected)
                    return build.call_count, expected

            count, first = check()
            self.assertEqual(count, 2)
            crowd.records[0,24:27] = (0,1,0)
            crowd.records[1,19] = .8
            crowd.records[1,28:31] = (.2,.8,.1)
            count, lit = check()
            self.assertFalse(np.array_equal(first, lit))
            self.assertEqual(count, 0)
            crowd.records[1,19] = np.nan
            with self.assertRaisesRegex(ValueError, "finite"):
                r.render(scene, cam)
            crowd.records[1,19] = .8
            self.assertEqual(check()[0], 0)
            crowd.records[1,3] += .4
            self.assertEqual(check()[0], 2)
            crowd.records[0,12] *= -1
            self.assertEqual(check()[0], 2)
            crowd.casts_shadow = False
            self.assertEqual(check()[0], 1)
            scene.objects[-1] = crowd.subset([1])
            self.assertEqual(check()[0], 1)

    def test_device_and_shader_boundaries(self):
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            backend.device_for("cuda:999999")
        with self.assertRaisesRegex(ValueError, "Metal.*MATERIAL.*run.sh shot"):
            self.renderer(source=b"custom Metal code")
        with self.assertRaises(ValueError):
            self.renderer(samples=8)

    def test_what_is_not_drawn_does_not_go_missing_unseen(self):
        from studio.scene import glow
        scene = Scene()
        shape = scene.add(box(1, 1, 1), Material("#dd3300")).mesh
        camera = Camera.look_at((0, -3, 1), (0, 0, 0))
        with self.renderer(16, 9, samples=1) as r:
            r.render(scene, camera)
            scene.lamps = [glow((0, -1, 1))]
            with self.assertRaisesRegex(ValueError, "lamps.*run.sh"):
                r.render(scene, camera)
            scene.lamps = []
            shape.paint = object()
            with self.assertRaisesRegex(ValueError, "pictures.*run.sh"):
                r.render(scene, camera)
        start = json.loads((ROOT / "examples/start.json").read_text())
        name = next(iter(start["objects"]))
        flat = {**start["objects"][name], "shape": "picture", "picture": "none.png"}
        studio = WarpStudio(self.device)
        for path, data in (("$.lamps", {**start, "lamps": {"bulb": {"position": [0, 0, 2]}}}),
                           (f"$.objects.{name}", {**start, "objects": {**start["objects"], name: flat}})):
            with self.subTest(path), self.assertRaises(Problem) as told:
                studio.render(SimpleNamespace(data=data), "preview", {"dry_run": True}, "")
            self.assertEqual(told.exception.path, path)
        reply = agent.tool_result("ashen_preview", {"scene": {**start, "lamps": {"bulb": {"position": [0, 0, 2]}}}, "dry_run": True}, backend=studio)
        self.assertTrue(reply["isError"])
        self.assertIn("lamps", reply["content"][0]["text"])

    def glowing(self, corners, colours, size, samples):
        """Draw triangles that only glow. The picture shows x and z from -1 to 1 of the plane y = 0."""
        rows = np.zeros((len(corners), 15), "f4")
        rows[:, 0], rows[:, 2], rows[:, 4] = *np.transpose(corners), -1
        rows[:, 6:9], rows[:, 9], rows[:, 13] = colours, 1, 1  # colour, roughness, emission
        dark = Scene(Sun(power=0), ambient=0, fog=0, horizon=(0, 0, 0), zenith=(0, 0, 0))
        with patch.object(backend, "flatten", return_value=(rows, None)), self.renderer(size, size, samples=samples) as r:
            return r.render(dark, Camera.look_at((0, -1, 0), (0, 0, 0), fov=90))

    def test_a_painted_triangle_blends_its_corners(self):
        size, corners = 60, np.array([(-.9, -.9), (.9, -.9), (0, .9)])
        picture = self.glowing(corners, np.eye(3), size, 1)
        for x, y in ((8, 55), (51, 55), (30, 8), (30, 40), (20, 45)):
            point = (2*x+1)/size-1, 1-(2*y+1)/size
            share = np.linalg.solve(np.vstack((corners.T, np.ones(3))), (*point, 1))
            np.testing.assert_allclose(picture[y, x], 255*(1-np.exp(-share))**(1/2.2), atol=1.5, err_msg=f"{x}, {y}")

    def test_samples_lie_where_opengl_has_them(self):
        """Spots that each hold one of the four samples, counted from the lower left corner of a pixel."""
        half, size = .08, 8
        spots = np.array([(.375, .125), (.875, .375), (.125, .625), (.625, .875)])
        square = np.array([(-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)])*half
        corners = np.concatenate([(np.array((2*i, 3))+spot+square)*2/size-1 for i, spot in enumerate(spots)])
        picture = self.glowing(corners, 1, size, 4)
        lit = np.zeros((size, size), int)
        lit[size-1-3, ::2] = round(255*(1-np.exp(-1))**(1/2.2)/4)
        np.testing.assert_allclose(picture[..., 0], lit, atol=1)

    def test_the_floor_mirrors_a_body_but_no_other_mirror(self):
        from studio.scene import Surface
        camera = Camera.look_at((0, -5, 1.6), (0, 0, .2), fov=40)

        def draw(z, floor=True, reflection=0):
            scene = Scene(Sun(power=0), ambient=0, fog=0, horizon=(0, 0, 0), zenith=(0, 0, 0), reflection_z=0. if floor else None)
            if floor:
                scene.add(box(20, 20, .1), Surface("#000000", reflection=1), (0, 0, -.1))
            scene.add(box(.5, .5, .5), Surface("#ff3300", emission=2, reflection=reflection), (.5, 0, z))
            with self.renderer(160, 90, samples=1) as r:
                return r.render(scene, camera)[..., 0] > 20

        body, below = draw(.8, floor=False), draw(-1.3, floor=False)  # a box stands on its position
        self.assertFalse((body & below).any())
        shown = draw(.8) & ~body
        where = lambda mask: np.array([axis.mean() for axis in np.nonzero(mask)])
        np.testing.assert_allclose(where(shown), where(below), atol=1.5)
        self.assertAlmostEqual(shown.sum()/below.sum(), 1, delta=.1)
        self.assertFalse((draw(.8, reflection=.5) & ~body).any())

    def test_painted_figures_stay_painted_when_geometry_is_kept(self):
        from studio.sculpt import Figure
        shape = box(1, 1, 1)
        surface = np.zeros((len(shape.positions), 6), "f4")
        surface[:, :3], surface[:, 3] = np.abs(shape.positions), .6
        scene = Scene()
        scene.add(Figure(shape.positions, shape.normals, surface, np.arange(len(surface), dtype="u4")), Material("#ffffff"), (0, 0, .5))
        plain = Scene()
        plain.add(shape, Material("#ffffff"), (0, 0, .5))
        camera = Camera.look_at((2, -3, 2), (0, 0, .5))
        with self.renderer(64, 36, samples=1) as fresh, self.renderer(64, 36, samples=1, reuse_meshes=True) as r:
            expected, white = fresh.render(scene, camera), fresh.render(plain, camera)
            self.assertFalse(np.array_equal(expected, white))
            scene._static_token = object()
            for _ in range(2):
                np.testing.assert_array_equal(r.render(scene, camera), expected)
            np.testing.assert_array_equal(r.render(plain, camera), white)

    def test_studio_plan_and_capabilities(self):
        studio = WarpStudio(self.device)
        caps = agent.run("capabilities", {}, backend=studio)
        self.assertEqual(caps["backend"], "CPU" if self.device == "cpu" else "CUDA")
        args = {"scene": "start", "size": "4k", "fps": 60, "dry_run": True}
        plan = agent.run("render", args, backend=studio)["plan"]
        self.assertEqual(plan["internal"], [3840, 2160])
        self.assertEqual((plan["quality"], plan["codec"], plan["samples"]), ("standard", "h264", 4))
        for option in ({"quality": "cinema"}, {"codec": "hdr"}, {"scale": "performance"}):
            result = agent.tool_result("ashen_render", {**args, **option}, backend=studio)
            self.assertTrue(result["isError"])
        self.assertIn("hdr", agent.inputs("render")["properties"]["codec"]["enum"])

    def test_failed_stream_does_not_publish(self):
        def broken(t):
            raise ValueError("invalid frame")
        with tempfile.TemporaryDirectory() as folder:
            movie = Path(folder) / "film.mp4"
            with self.assertRaisesRegex(ValueError, "invalid frame"):
                stream(movie, broken, 2, 24, 16, 16)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_movies_keep_their_colors(self):
        """A player that takes HD video as BT.709 shows the color that was drawn, and the file names it."""
        red = np.full((64, 64, 3), (200, 30, 0), np.uint8)
        for name in ("film.mp4", "film.mov"):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                movie = Path(folder) / name
                stream(movie, lambda t: lambda: red, 3, 24, 64, 64)
                shown = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(movie), "-frames:v", "1",
                                        "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"], capture_output=True)
                y, u, v = np.frombuffer(shown.stdout, np.uint8).reshape(3, 64, 64)[:, 32, 32].astype(float)
                y, u, v = (y - 16) / 219, (u - 128) / 224, (v - 128) / 224
                rgb = 255 * np.array([y + 1.5748 * v, y - .1873 * u - .4681 * v, y + 1.8556 * u])
                np.testing.assert_allclose(rgb, (200, 30, 0), atol=3)
                # Named once, bt709 covers the matrix, the primaries and the transfer.
                self.assertRegex(shown.stderr.decode(), r"Stream #0:0.*[( ]bt709, progressive\)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    renderer = partial(backend.Renderer, device=args.device)
    # Bind the shared contract tests without changing the release trees.
    test_core.Renderer = test_shadow_receivers.Renderer = renderer
    HeadlessTests.renderer = staticmethod(renderer)
    HeadlessTests.device = args.device
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m)
                               for m in (test_core, test_shadow_receivers, sys.modules[__name__]))
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
