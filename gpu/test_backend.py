"""Run Ashen's original renderer tests and headless-specific checks on one device.

Modified 2026-12-24 by qxp1X, unofficial Linux work: lamps and shader hooks stop with
a message, and painted triangles, pixel edges and the mirror image are where they belong.
"""
import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import tempfile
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

    def test_device_and_shader_boundaries(self):
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            backend.device_for("cuda:999999")
        with self.assertRaisesRegex(ValueError, "Metal.*MATERIAL.*run.sh shot"):
            self.renderer(source=b"custom Metal code")
        with self.assertRaises(ValueError):
            self.renderer(samples=8)

    def test_lamps_do_not_go_missing_unseen(self):
        """This renderer does not draw the lamps of a scene, and says so."""
        from studio.scene import glow
        scene = Scene()
        scene.add(box(1, 1, 1), Material("#dd3300"))
        camera = Camera.look_at((0, -3, 1), (0, 0, 0))
        with self.renderer(16, 9, samples=1) as r:
            r.render(scene, camera)
            scene.lamps = [glow((0, -1, 1))]
            with self.assertRaisesRegex(ValueError, "lamps"):
                r.render(scene, camera)
        data = {**json.loads((ROOT / "examples/start.json").read_text()), "lamps": {"bulb": {"position": [0, 0, 2]}}}
        reply = agent.tool_result("ashen_preview", {"scene": data, "dry_run": True}, backend=WarpStudio(self.device))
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
