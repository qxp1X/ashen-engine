"""Checks for lens blur on Linux: thin-lens blur widths, the focal plane and focus pulls."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

# Light at the knee of the film curve on a black sky. Up to there the curve keeps every level.
KNEE = .34
FLAT = {"GLSL_SKY": "sky = vec3(0);", "GLSL_SURFACE": f"rgb = vec3({KNEE**(1/2.2)});"}
WIDTH, HEIGHT, FOV = 160, 90, 45
PIXELS = HEIGHT/2/np.tan(np.radians(FOV/2))  # focal length in pixels


def stage(*edges, focus=None, target=1):
    """Sheets facing the camera. Each edge is (distance, x of its left side, low, high) in metres."""
    from studio.direct import Stage
    s = Stage(0, 1)
    s.camera((0, 0, 0), (0, target, 0), FOV, near=.02, focus=focus)
    for distance, left, low, high in edges:
        s.add("box", pos=(left+5, distance+.0005, low), scale=(10, .001, high-low))
    return s.scene, s.view


def half(distance):
    """A sheet that covers the right half of the picture from any distance."""
    return distance, 0, -5, 5


def draw(pose, hooks=FLAT, **values):
    from ashen_core import Renderer
    from studio.direct import shader
    values = {"subframes": 32, **values}
    with Renderer(WIDTH, HEIGHT, 64, 1, source=shader(hooks), features={"quality": 1}, values=values) as r:
        return r.render(*pose)


def coverage(picture, row=HEIGHT//2):
    """How much of each pixel along a row is covered, from 0 to 1."""
    return (picture[row, :, 0]/255)**2.2/KNEE


def width(picture, row=HEIGHT//2):
    """Diameter in pixels of the disk that blurs an edge.

    Seen edge on, a disk of light spreads with a deviation of a quarter of its diameter. The
    pixel and the jitter inside it add a twelfth of a square pixel each.
    """
    step = np.diff(coverage(picture, row)).clip(0)
    step /= step.sum()
    at = np.arange(len(step))
    spread = (step*(at-(step*at).sum())**2).sum()
    return 4*np.sqrt(max(0, spread-2/12))


class ThinLens(unittest.TestCase):
    def test_blur_follows_the_formula(self):
        for distance, focus, aperture in ((.5, 1, 100), (2, 1, 100), (4, 1, 100), (.6, .4, 40), (1, 3, 150)):
            expected = aperture/1000*PIXELS*abs(1/distance-1/focus)
            measured = width(draw(stage(half(distance)), aperture=aperture, focus=focus))
            with self.subTest(distance=distance, focus=focus, expected=round(expected, 2)):
                self.assertGreater(expected, 3)
                self.assertAlmostEqual(measured, expected, delta=1)

    def test_the_focal_plane_stays_sharp(self):
        """A sheet at the focus distance looks as it does through a pinhole, across the whole picture."""
        for left in (0, -.3, .35):
            pose = stage((1, left, -.2, 5))
            sharp, focused, off = (coverage(draw(pose, **lens), slice(None)) for lens in
                                   ({}, {"aperture": 150, "focus": 1}, {"aperture": 150, "focus": 2}))
            # Rounding may tip one of the 32 samples of a pixel over the edge.
            self.assertLess(np.abs(focused-sharp).max(), 1.5/32)
            self.assertGreater(np.abs(off-sharp).max(), .3)

    def test_focus_moves_the_sharp_zone(self):
        """Three sheets one above the other. Each is the sharpest when the focus is at its distance."""
        places = (.6, 1, 2.4)
        # Rows 15, 45 and 75 look up, ahead and down. Keep dark gaps between the sheets.
        sheets = [(d, 0, d*(up-10)/PIXELS, d*(up+10)/PIXELS) for d, up in zip(places, (30, 0, -30))]
        rows = 15, 45, 75
        for k, focus in enumerate(places):
            for pose, values in ((stage(*sheets), {"focus": focus}), (stage(*sheets, focus=focus), {}),
                                 (stage(*sheets, target=focus), {}), (stage(*sheets, focus=5), {"focus": focus})):
                picture = draw(pose, aperture=60, **values)
                widths = [width(picture, row) for row in rows]
                self.assertEqual(int(np.argmin(widths)), k, widths)
                self.assertLess(widths[k], .5)
                self.assertGreater(sorted(widths)[1], 2)

    def test_default_level_hides_its_copies(self):
        """An edge blurred over ten pixels rises like through a perfect lens, without a jump to a second copy."""
        from ashen_core.renderer import _pupil
        from studio.opengl import LENS
        aperture = 10/PIXELS*1000
        profile = coverage(draw(stage(half(.5)), subframes=LENS, aperture=aperture, focus=1))
        inside = profile[(profile > .005) & (profile < .995)]
        at = np.linspace(-.5, .5, len(inside))*(len(inside)-1)/5
        at = at.clip(-1, 1)
        perfect = .5+(at*np.sqrt(1-at**2)+np.arcsin(at))/np.pi
        self.assertLess(np.abs(inside-perfect).max(), .1)
        self.assertLess(np.diff(inside).max(), .2)
        # Whatever way an edge runs, neighbouring copies of it are at most two of the ten pixels apart.
        for angle in np.linspace(0, np.pi, 60):
            across = np.sort(_pupil(LENS, 10) @ (np.cos(angle), np.sin(angle)))
            self.assertLess(np.diff(across).max(), 2)

    def test_positions_fill_the_disk(self):
        from ashen_core.renderer import _pupil, _scattered
        for total in range(2, 33):
            at = _pupil(total, .1)
            radius = np.hypot(*at.T)
            self.assertLess(radius.max(), .05)
            self.assertEqual(sorted(_scattered(total)), list(range(total)))
            if total % 2 == 0:
                np.testing.assert_allclose(at.sum(axis=0), 0, atol=1e-12)
            if total >= 8:
                # The lens does not open or close as the shutter runs.
                self.assertLess(abs(np.corrcoef(np.arange(total), radius[_scattered(total)])[0, 1]), .5, total)

    def test_reflections_blur_with_the_length_of_their_path(self):
        """The mirror image of a sheet two metres away in water blurs like the sheet itself."""
        from studio.direct import Stage
        s = Stage(0, 1)
        s.camera((0, 0, .3), (0, 1, .3), FOV, near=.02)
        s.light(power=0, ambient=0, fog=0)
        s.add("box", pos=(5, 2.0005, .01), scale=(10, .001, 2))
        s.water(0, 20)
        hooks = {**FLAT, "GLSL_SURFACE": f"if (fragIn.reflection == 0.) {FLAT['GLSL_SURFACE']}"}
        picture = draw((s.scene, s.view), hooks, aperture=100, focus=1)
        expected = .1*PIXELS*(1-1/2)
        # Water mirrors more light toward the sides, so stay near the edge.
        near = picture[:, WIDTH//2-8:WIDTH//2+8]
        self.assertGreater(near[70].max(), 90)
        for row in (35, 70):  # the sheet, then its reflection
            self.assertAlmostEqual(width(near, row), expected, delta=1)


class Settings(unittest.TestCase):
    SHAPE = "render", "draft", 640, 360, 48, 24

    def setUp(self):
        from studio.opengl import OpenGLStudio
        self.backend = OpenGLStudio()

    def test_ranges_are_the_macs(self):
        from studio.opengl import FEATURES
        from studio.quality import OPTIONS
        for name in ("aperture", "focus"):
            for bound in ("type", "minimum", "maximum"):
                self.assertEqual(FEATURES[name][bound], OPTIONS[name][bound], name)

    def test_an_aperture_selects_film(self):
        from studio import quality
        from studio.opengl import LENS
        device = dict(device="test", ray_tracing=True, metalfx_spatial=True, hevc_hardware_1080p=True)
        keys = "subframes", "shutter", "shutter_seconds", "aperture", "focus"
        with patch.object(quality, "capabilities", lambda: device):
            for args in ({"aperture": 4}, {"aperture": 4, "focus": 2}, {"aperture": 4, "quality": "film"},
                         {"aperture": 4, "subframes": 32, "shutter": 90}):
                linux, settings = self.backend.resolve(args, *self.SHAPE)
                mac = quality.resolve({"subframes": LENS, **args}, *self.SHAPE)[0]
                self.assertEqual({k: linux[k] for k in keys}, {k: mac[k] for k in keys}, args)
                self.assertEqual((linux["quality"], settings["features"]["quality"]), ("film", 1))
                self.assertEqual(settings["values"]["aperture"], 4)
                self.assertEqual(settings["values"].get("focus"), args.get("focus"))

    def test_contradictions_are_named(self):
        from studio.schema import Problem
        for args, path in (({"focus": 2}, "focus"), ({"focus": 2, "aperture": 0, "quality": "film"}, "focus"),
                           ({"aperture": 4, "subframes": 1}, "subframes"),
                           ({"aperture": 4, "quality": "standard"}, "quality")):
            with self.assertRaises(Problem) as caught:
                self.backend.resolve(args, *self.SHAPE)
            self.assertEqual(caught.exception.path, path)

    def test_renderer_checks_its_values(self):
        from ashen_core import Renderer
        for values in ({"aperture": 4}, {"aperture": 151, "subframes": 2}, {"aperture": -1, "subframes": 2},
                       {"focus": 2, "subframes": 2}, {"focus": 0, "aperture": 4, "subframes": 2}):
            with self.assertRaises(ValueError):
                Renderer(8, 8, 8, 1, features={"quality": 1}, values=values)


class Studio(unittest.TestCase):
    """The focus of a scene and its tracks pull through the shared loop."""

    def setUp(self):
        from studio import opengl, render
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for change in (patch.dict(render.SIZES, draft=(WIDTH, HEIGHT)),
                       patch.object(render, "TAKES", Path(folder.name))):
            change.start()
            self.addCleanup(change.stop)
        self.backend = opengl.OpenGLStudio()

    def still(self, *argv):
        """Returns (pixels, receipt)."""
        from PIL import Image
        from studio import agent
        out = StringIO()
        with redirect_stdout(out), patch.object(agent, "save", agent.digest):
            status = agent.main(["preview", *argv], backend=self.backend)
        reply = json.loads(out.getvalue())
        self.assertEqual(status, 0, reply)
        with Image.open(reply["file"]) as image:
            return np.array(image).astype(int), json.loads(Path(reply["receipt"]).read_text())

    def test_closed_lens_is_the_standard_picture(self):
        plain, receipt = self.still("reverse", "--at", "0.9")
        closed, same = self.still("reverse", "--at", "0.9", "--aperture", "0")
        np.testing.assert_array_equal(plain, closed)
        self.assertEqual(receipt["plan"], same["plan"])
        self.assertEqual((same["plan"]["quality"], same["plan"]["aperture"]), ("standard", 0))
        self.assertNotIn("focus", same["plan"])

    def test_the_focus_track_pulls_from_the_face_to_the_cup(self):
        softened = {}
        for at in ("0.9", "2.2"):
            sharp, _ = self.still("reverse", "--at", at, "--quality", "film", "--shutter", "0", "--subframes", "16")
            pulled, receipt = self.still("reverse", "--at", at, "--aperture", "150")
            plan = receipt["plan"]
            self.assertEqual((plan["focus"], plan["aperture"], plan["subframes"], plan["shutter"]),
                             ("scene", 150, 16, 0))
            self.assertEqual(receipt["device"]["values"]["aperture"], 150)
            left, top, right, bottom = receipt["framing"]["cup"]["box"]
            cup = np.zeros((HEIGHT, WIDTH), bool)
            cup[int(top*HEIGHT)-1:int(bottom*HEIGHT)+2, int(left*WIDTH)-1:int(right*WIDTH)+2] = True
            gap = np.abs(sharp-pulled).max(axis=2)
            softened[at] = gap[cup].mean(), gap[~cup].mean()
        (cup, rest), (cup_later, rest_later) = softened["0.9"], softened["2.2"]
        self.assertGreater(cup, 2*cup_later)
        self.assertGreater(cup/rest, 3*cup_later/rest_later)


if __name__ == "__main__":
    unittest.main()
