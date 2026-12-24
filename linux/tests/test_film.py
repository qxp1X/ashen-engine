"""Checks for the film path on Linux: subframes, shutter, exposure and the film curve."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

# White objects without shading on a black sky. What is left is coverage.
FLAT = {"GLSL_SKY": "sky = vec3(0);", "GLSL_SURFACE": "rgb = vec3(1);"}


def curve(light):
    """The Mac's film curve for a grey, from linear light to an 8-bit level."""
    x = np.maximum(np.asarray(light, float)-.34, 0)
    # A grey takes the same path through the shoulder and the hue branch.
    return np.round(255*(np.minimum(light, .34)+.66*x/(x+.66))**(1/2.2))


def stage(t=1, boxes=((0, 0, .2),), water=False):
    from studio.direct import Stage
    s = Stage(t, 2)
    s.camera((0, -5, 2), (0, 0, .5), 45)
    for place in boxes:
        s.add("box", "#cc7722", place, .8, roughness=.3)
    if water:
        s.water(0, 20)
    return s.scene, s.view


def renderer(hooks=None, size=(96, 54), samples=1, depth=8, **values):
    from ashen_core import Renderer
    from studio.direct import shader
    return Renderer(*size, 256, samples, source=shader(hooks or {}), features={"quality": 1}, values=values,
                    depth=depth)


def edges(picture, reach):
    """Pixels at most reach away from a jump in brightness."""
    luma = picture.astype(int).sum(axis=2)
    mask = np.zeros(luma.shape, bool)
    across, down = np.abs(np.diff(luma, axis=1)) > 12, np.abs(np.diff(luma, axis=0)) > 12
    mask[:, 1:] |= across
    mask[:, :-1] |= across
    mask[1:] |= down
    mask[:-1] |= down
    for _ in range(reach):
        wide = mask.copy()
        wide[1:] |= mask[:-1]
        wide[:-1] |= mask[1:]
        wide[:, 1:] |= mask[:, :-1]
        wide[:, :-1] |= mask[:, 1:]
        mask = wide
    return mask


class Settings(unittest.TestCase):
    SHAPE = "render", "draft", 640, 360, 48, 24

    def setUp(self):
        from studio.opengl import OpenGLStudio
        self.backend = OpenGLStudio()

    def test_ranges_are_the_macs(self):
        from studio.opengl import FEATURES
        from studio.quality import OPTIONS
        for name in ("subframes", "shutter", "exposure"):
            for bound in ("type", "minimum", "maximum"):
                self.assertEqual(FEATURES[name][bound], OPTIONS[name][bound], name)

    def test_the_plan_is_the_macs(self):
        """Film fills in what was left out like the Mac does, from subframes to the open time of the shutter."""
        from studio import quality
        keys = "subframes", "shutter", "shutter_seconds", "scene_samples", "sampling_fps", "exposure"
        device = dict(device="test", ray_tracing=True, metalfx_spatial=True, hevc_hardware_1080p=True)
        with patch.object(quality, "capabilities", lambda: device):
            for args in ({"quality": "film"}, {"quality": "film", "subframes": 16}, {"quality": "film", "shutter": 0},
                         {"quality": "film", "subframes": 1}, {"shutter": 270}, {"subframes": 6},
                         {"subframes": 2, "shutter": 90, "exposure": -1.5}):
                mac = quality.resolve(args, *self.SHAPE)[0]
                linux, settings = self.backend.resolve(args, *self.SHAPE)
                self.assertEqual({k: linux[k] for k in keys}, {k: mac[k] for k in keys}, args)
                self.assertEqual((linux["quality"], settings["features"]["quality"]), ("film", 1))
                self.assertEqual(settings["values"]["subframes"], mac["subframes"])

    def test_neutral_values_stay_standard(self):
        plain = self.backend.resolve({}, *self.SHAPE)
        self.assertEqual(plain[0]["quality"], "standard")
        self.assertNotIn("subframes", plain[0])
        self.assertEqual(self.backend.resolve({"quality": "standard", "exposure": 0}, *self.SHAPE), plain)

    def test_contradictions_are_named(self):
        from studio.schema import Problem
        for args, path in (({"quality": "standard", "subframes": 4}, "quality"),
                           ({"quality": "standard", "exposure": 1}, "quality"),
                           ({"quality": "film", "subframes": 1, "shutter": 90}, "subframes")):
            with self.assertRaises(Problem) as caught:
                self.backend.resolve(args, *self.SHAPE)
            self.assertEqual(caught.exception.path, path)

    def test_renderer_checks_its_values(self):
        from ashen_core import Renderer
        for values in ({"subframes": 0}, {"subframes": 33}, {"subframes": 2.0}, {"exposure": 7}):
            with self.assertRaises(ValueError):
                Renderer(8, 8, 8, 1, features={"quality": 1}, values=values)
        for values in ({"subframes": 2}, {"exposure": 1}):
            with self.assertRaises(ValueError):
                Renderer(8, 8, 8, 1, values=values)


class Picture(unittest.TestCase):
    def test_curve_and_exposure(self):
        """A ramp in display colour comes back through linear light, exposure and the film curve."""
        ramp = (np.arange(96)+.5)/96*1.5
        for stops in (0, 1, -2):
            with renderer({"GLSL_SKY": "sky = vec3(ndc.x*.5+.5)*1.5;".replace("ndc", "fragIn.ndc")},
                          exposure=stops) as r:
                row = r.render(*stage(boxes=()))[20, :, 0].astype(int)
            light = ramp**2.2*2.**stops
            self.assertLessEqual(np.abs(row-curve(light)).max(), 1, stops)

    def test_16_bits_hold_more_than_8(self):
        """A dark ramp has its own level in every pixel, and rounds to the 8-bit picture."""
        dark = {"GLSL_SKY": "sky = vec3(mix(.04, .14, fragIn.ndc.x*.5+.5));"}
        for subframes, samples in ((1, 1), (4, 1), (2, 4)):
            pictures = []
            for depth in (8, 16):
                with renderer(dark, size=(960, 8), samples=samples, subframes=subframes, depth=depth) as r:
                    pictures.append(r.render(*stage(boxes=())))
            plain, deep = pictures
            self.assertEqual((plain.dtype, deep.dtype), (np.uint8, np.uint16))
            row = deep[4, :, 1].astype(int)
            light = (.04+.1*(np.arange(960)+.5)/960)
            self.assertLess(np.abs(row/65535-light).max(), .25/1023, "a quarter of a 10-bit step")
            self.assertEqual(len(np.unique(np.round(row/65535*1023))), 103)
            self.assertEqual(len(np.unique(plain[4, :, 1])), 27)
            # An exact store is off by at most half a step. Direct3D, which draws for WSL, may choose the
            # neighbour until .6 (D3D12_FLOAT32_TO_INTEGER_TOLERANCE_IN_ULP), in steps of either depth.
            # Cutting off instead of rounding would reach 1.
            self.assertLessEqual(np.abs(deep/257-plain).max(), .6*(1+1/257))

    def test_depth_needs_film(self):
        from ashen_core import Renderer
        for options in ({"depth": 16}, {"depth": 10, "features": {"quality": 1}}):
            with self.assertRaises(ValueError):
                Renderer(8, 8, 8, 1, **options)

    def test_one_subframe_keeps_the_framing(self):
        from ashen_core import Renderer
        from studio.direct import shader
        pose = stage(water=True)
        with Renderer(96, 54, 256, 1, source=shader(FLAT)) as r:
            standard = r.render(*pose)
        with renderer(FLAT, subframes=1) as r:
            film = r.render(*pose)
        self.assertEqual(sorted(set(standard.flat)), [0, 255])
        np.testing.assert_array_equal(film > 0, standard > 0)
        self.assertEqual(film.max(), curve(1))

    def test_more_subframes_only_change_edges(self):
        pose = stage()
        pictures = {}
        for count in (1, 4, 16):
            with renderer(subframes=count) as r:
                pictures[count] = r.render(*pose)
        near = edges(pictures[1], 1)
        self.assertGreater(near.sum(), 50)
        self.assertLess(near.mean(), .5)
        for a, b in ((1, 4), (4, 16)):
            gap = np.abs(pictures[a].astype(int)-pictures[b]).max(axis=2)
            self.assertGreater(gap[near].max(), 10)
            self.assertLessEqual(gap[~near].max(), 2)

    def test_edges_mix_in_linear_light(self):
        """Shares of a white box land on the film curve, not on a straight line between display levels."""
        with renderer(FLAT, subframes=4) as r:
            levels = set(r.render(*stage()).flat)
        self.assertLessEqual(levels, set(curve(np.arange(5)/4)))
        self.assertGreater(len(levels), 3)

    def test_frames_repeat(self):
        """The mean starts again with each frame, whatever was drawn before."""
        a, b = stage(water=True), stage(boxes=((.6, 0, .5),), water=True)
        with renderer(subframes=8, samples=4) as r:
            first = r.render(*a)
            r.render(*b)
            np.testing.assert_array_equal(r.render(*a), first)
        with renderer(subframes=8, samples=4) as r:
            np.testing.assert_array_equal(r.render(*a), first)

    def test_water_mirrors_the_same_light(self):
        """The reflection of a flat grey box has the colour a mix of box and water should have."""
        flat = {"GLSL_SKY": "sky = vec3(0);", "GLSL_SURFACE": "rgb = fragIn.reflection > 0. ? rgb : vec3(.6);"}
        pictures = {}
        for quality in (0, 1):
            from ashen_core import Renderer
            from studio.direct import Stage, shader
            s = Stage(0, 1)
            s.camera((0, -5, 1), (0, 0, .3), 45)
            s.light(power=0, ambient=0, fog=0)
            s.add("box", pos=(0, 1, .02), scale=(2, 1, 1))
            s.water(0, 20)
            with Renderer(96, 54, 64, 1, source=shader(flat), features={"quality": quality}) as r:
                pictures[quality] = r.render(s.scene, s.view)
        # Leave out the outline, which the mirror image filters in linear light.
        water = (pictures[0].max(axis=2) < 150) & (pictures[0].min(axis=2) > 20) & ~edges(pictures[0], 2)
        self.assertGreater(water.sum(), 60)
        # Below the shoulder the two paths agree, because the mix happens in display colour in both.
        np.testing.assert_allclose(pictures[1][water].astype(int), pictures[0][water], atol=1)


class Shutter(unittest.TestCase):
    def test_poses_share_the_exposure(self):
        """A box that spends one subframe of four on the right leaves a quarter of its light there."""
        left, right = ((-1.2, 0, .2),), ((1.2, 0, .2),)
        with renderer(FLAT, subframes=4) as r:
            blurred = r.submit((stage(boxes=b) for b in (left, left, left, right)), 1)()
            still = r.render(*stage(boxes=left))
        core = (still[:, :48] == curve(1)).all(axis=2)
        self.assertGreater(core.sum(), 50)
        self.assertEqual(set(blurred[:, :48][core].flat), {curve(.75)})
        self.assertEqual(blurred[:, 48:].max(), curve(.25))

    def test_post_runs_once_at_the_time_of_the_frame(self):
        with renderer({"GLSL_POST": "color = vec3(t);"}, subframes=4) as r:
            picture = r.submit((stage(t) for t in (.2, .3, .6, .9)), .4)()
        self.assertEqual(set(picture.flat), {round(.4*255)})

    def test_static_geometry_is_packed_once(self):
        from ashen_core import renderer as module
        from studio.flatten import flatten
        calls = []
        def count(*args, **columns):
            calls.append(args)
            return flatten(*args, **columns)
        still, moving = object(), lambda: None
        def poses(token):
            for _ in range(4):
                scene, camera = stage()
                scene._static_token = token()
                yield scene, camera
        with patch.object(module, "flatten", count), renderer(subframes=4) as r:
            for draw, expected in ((lambda: r.render(*stage()), 1), (lambda: r.submit(poses(lambda: still), 1), 1),
                                   (lambda: r.submit(poses(moving), 1), 4), (lambda: r.submit(poses(object), 1), 4)):
                calls.clear()
                draw()
                self.assertEqual(len(calls), expected)


class Studio(unittest.TestCase):
    """The shared loop poses the scene at shutter times. Only moving things blur."""

    def setUp(self):
        from studio import opengl, render
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for change in (patch.dict(render.SIZES, draft=(96, 54)), patch.object(render, "TAKES", Path(folder.name))):
            change.start()
            self.addCleanup(change.stop)
        self.backend = opengl.OpenGLStudio()

    def still(self, scene, *argv):
        """Returns (pixels, receipt)."""
        from PIL import Image
        from studio import agent
        out = StringIO()
        with redirect_stdout(out), patch.object(agent, "STORE", Path(agent.TAKES)/"scenes"), \
                patch.object(agent, "save", agent.digest):
            status = agent.main(["preview", scene, "--fps", "24", *argv], backend=self.backend)
        reply = json.loads(out.getvalue())
        self.assertEqual(status, 0, reply)
        with Image.open(reply["file"]) as image:
            return np.array(image), json.loads(Path(reply["receipt"]).read_text())

    def test_only_moving_scenes_blur(self):
        frozen, _ = self.still("keyfall", "--at", ".2", "--quality", "film", "--shutter", "0")
        blurred, receipt = self.still("keyfall", "--at", ".2", "--quality", "film", "--shutter", "360")
        self.assertGreater((np.abs(frozen.astype(int)-blurred).max(axis=2) > 12).mean(), .02)
        plan, device = receipt["plan"], receipt["device"]
        self.assertEqual((plan["quality"], plan["subframes"], plan["shutter"], plan["scene_samples"]),
                         ("film", 4, 360, 4))
        self.assertAlmostEqual(plan["shutter_seconds"], 1/24)
        self.assertEqual(device["features"]["quality"], 1)
        self.assertEqual({k: device["values"][k] for k in ("subframes", "shutter", "exposure")},
                         {"subframes": 4, "shutter": 360, "exposure": 0})
        fixed = '{"tracks": null}'
        a, _ = self.still("glass", "--patch", fixed, "--at", "1", "--quality", "film", "--shutter", "0")
        b, _ = self.still("glass", "--patch", fixed, "--at", "1", "--quality", "film", "--shutter", "360")
        np.testing.assert_array_equal(a, b)

    def test_a_focus_distance_leaves_no_lens_note(self):
        _, receipt = self.still("reverse", "--at", "1", "--quality", "film")
        self.assertNotEqual(receipt["plan"].get("focus"), "scene")


if __name__ == "__main__":
    unittest.main()
