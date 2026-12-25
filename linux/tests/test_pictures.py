"""Pictures on Linux: what a panel shows without a graphics card, and the way from a picture to a figure that walks.
Every picture here is made by the test itself.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from copy import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
from zlib import crc32

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
RED, GREEN, BLUE, WHITE = (200, 20, 20), (20, 200, 20), (20, 20, 200), (200, 200, 200)


def quarters(side=64):
    """Red and green above, blue and white below."""
    a = np.zeros((side, side, 3), "u1")
    k = side//2
    a[:k, :k], a[:k, k:], a[k:, :k], a[k:, k:] = RED, GREEN, BLUE, WHITE
    return a


def draw(stage, size=(96, 96), samples=1, **options):
    from ashen_core import Renderer
    from studio.direct import shader
    with Renderer(*size, 256, samples, source=shader({"GLSL_SURFACE": "rgb = coreGamma(base);"}), **options) as r:
        picture = r.render(stage.scene, stage.view).astype(int)
        assert r.ctx.error == "GL_NO_ERROR"
    return picture


class Panels(unittest.TestCase):
    """llvmpipe read where a picture lies as nothing, and drew a grey panel without a word."""

    CORNERS = (30, 32), (30, 64), (66, 32), (66, 64)

    def stage(self, *panels):
        from studio.direct import Stage
        s = Stage(0, 4)
        s.camera((0, -6, 1), (0, 0, 1), 24)
        s.light((0, -1, .3), 1.6, ambient=.4, fog=0, horizon=(.5, .5, .5), zenith=(.5, .5, .5))
        for source, options in panels:
            s.picture(source, **{"width": 2, **options})
        return s

    def assertColor(self, seen, color, off=10):
        self.assertLessEqual(np.abs(np.asarray(seen)-color).max(), off, f"{seen} is not {color}")

    def test_a_panel_shows_its_picture_upright(self):
        look = draw(self.stage((quarters(), {})))
        for at, color in zip(self.CORNERS, (RED, GREEN, BLUE, WHITE)):
            self.assertColor(look[at], color)

    def test_what_lies_behind_a_cut_out_shows_through_its_hole(self):
        front = np.dstack((quarters(), np.full((64, 64), 255, "u1")))
        front[:32, :32, 3] = 0
        look = draw(self.stage((np.full((8, 8, 3), WHITE, "u1"), dict(pos=(0, .5, 0))), (front, {})), samples=4)
        for at, color in zip(self.CORNERS, (WHITE, GREEN, BLUE, WHITE)):
            self.assertColor(look[at], color)

    def test_two_soft_panels_do_not_cover_the_same_samples(self):
        """Each layer picks its samples by its triangle's number, which counts from the start of its own mesh."""
        veil = np.dstack((np.full((64, 64, 3), RED, "u1"), np.full((64, 64), 128, "u1")))
        look = draw(self.stage((np.full((8, 8, 3), BLUE, "u1"), dict(pos=(0, .5, 0))), (veil, {})), samples=4)[24:72, 28:68].reshape(-1, 3).mean(0)
        self.assertGreater(look[0], 70)
        self.assertGreater(look[2], 70)

    def test_a_picture_that_keeps_its_own_light_shows_its_colours(self):
        """The finish of figures and places. Its colour comes from the picture, not only from the material."""
        from studio.scene import pictured
        s = self.stage()
        from studio.pictures import panel
        layer = copy(panel(quarters(), 2))
        layer.alive = 8
        s.scene.add(layer, pictured(), casts_shadow=False)
        from ashen_core import Renderer
        from studio.direct import shader
        with Renderer(96, 96, 256, 1, source=shader({})) as r:
            look = r.render(s.scene, s.view).astype(int)
        for at, color in zip(self.CORNERS, (RED, GREEN, BLUE, WHITE)):
            self.assertColor(look[at], color, 14)


def doll():
    """Somebody in blue with a red cap who holds the arms out, on a plain backdrop, 380 pixels tall."""
    im = Image.new("RGB", (400, 460), (225, 222, 210))
    d = ImageDraw.Draw(im)
    for line, wide in (([(200, 170), (110, 225)], 34), ([(200, 170), (290, 225)], 34), ([(180, 300), (170, 405)], 40), ([(220, 300), (230, 405)], 40)):
        d.line(line, (40, 70, 160), wide)
        d.ellipse([line[1][0]-wide/2, line[1][1]-wide/2, line[1][0]+wide/2, line[1][1]+wide/2], (60, 40, 30))
    d.rounded_rectangle([155, 140, 245, 320], 30, (40, 70, 160))
    d.ellipse([155, 45, 245, 150], (230, 180, 150))
    d.pieslice([153, 40, 247, 140], 180, 360, (200, 30, 30))
    return im


JOINTS = {"body": [[200, 300], [200, 230], [200, 165]], "head": [[200, 145], [200, 95]], "right_arm": [[170, 178], [138, 208], [112, 224]],
          "left_arm": [[230, 178], [262, 208], [288, 224]], "right_leg": [[180, 305], [175, 360], [170, 405]], "left_leg": [[220, 305], [225, 360], [230, 405]]}


class Bench(unittest.TestCase):
    """Folders of its own for all that `agent bring` writes."""

    def setUp(self):
        from studio import agent, bring, figures, places, render
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for module, name, value in ((render, "TAKES", self.folder), (agent, "TAKES", self.folder), (agent, "STORE", self.folder/"scenes"), (bring, "STORE", self.folder/"built"),
                                    (figures, "HOME", self.folder/"figures"), (places, "HOME", self.folder/"places")):
            change = patch.object(module, name, value)
            change.start()
            self.addCleanup(change.stop)

    def run_(self, action, way="cli", backend=None, **params):
        from studio import agent
        from studio.opengl import OpenGLStudio
        return agent.run(action, params, backend=backend or OpenGLStudio(), way=way, local=way == "cli")

    def refused(self, words, action="bring", **params):
        from studio.schema import Problem
        with self.assertRaises(Problem) as caught:
            self.run_(action, **params)
        self.assertIn(words, str(caught.exception))

    def look(self, scene, at=0, size="160x160"):
        with Image.open(self.run_("preview", scene=scene, at=at, size=size, quality="standard")["file"]) as im:
            return np.asarray(im.convert("RGB")).astype(int)


class Figures(Bench):
    """The whole way of `agent bring` for a figure, from a file to a sheet, a scene and a step."""

    def test_from_a_picture_to_a_figure_that_walks(self):
        from studio import quality
        file = self.folder/"My Doll.png"
        doll().save(file)
        first = self.run_("bring", picture=str(file), kind="person")
        self.assertEqual((first["figure"], first["ready"], first["kind"]), ("my-doll", False, "person"))
        self.assertIn("1 of 3", first["step"])
        self.assertLessEqual({"body", "head", "left_arm", "right_leg"}, set(first["points"]))
        # What the draft placed is one thing, what the user points at another. Extra parts of the draft go.
        change = {**{k: None for k in first["points"]}, **JOINTS}
        with patch.object(quality, "sheet", lambda: dict(size="480x270", samples=1)):
            last = self.run_("bring", picture="my-doll", set=change, height=1.5)
        self.assertTrue(last["ready"], last.get("do"))
        self.assertGreater(last["match"], .85)
        self.assertLessEqual({"walk", "wave", "hop"}, set(last["can"]))
        with Image.open(last["look"]) as im:
            sheet = np.asarray(im.convert("RGB")).astype(int)
        sides = sheet[:270, -480:]
        blue = sides[..., 2]-sides[..., 0] > 60
        self.assertEqual([bool(blue[:, k*120:k*120+120].sum() > 100) for k in range(4)], [True]*4)              # from every side
        scene = self.run_("read", scene=last["scene"])["scene"]
        scene["objects"]["figure_0"].update(do=[{"move": "walk"}], rotation=[0, 0, 90], life=0)
        a, b = self.look(scene, 0), self.look(scene, 2)
        worn = lambda a: np.argwhere((a[..., 2]-a[..., 0] > 60))
        self.assertGreater(len(worn(a)), 60)
        self.assertGreater(abs(worn(a)[:, 1].mean()-worn(b)[:, 1].mean()) if len(worn(b)) else 99, 5)             # it got somewhere
        # Without an arm the engine finds what is not covered, and says how to put it right.
        less = self.run_("bring", way="call", picture="my-doll", set={"left_arm": None})
        self.assertIn("2 of 3", less["step"])
        self.assertIn("extra_1", less["next"]["set"])

    def test_a_sheet_is_lighter_only_without_a_graphics_card(self):
        from studio import quality
        for device, lighter in (("llvmpipe (LLVM 21.1.8, 256 bits)", True), ("D3D12 (NVIDIA GeForce RTX 5060)", False), ("NVIDIA GeForce RTX 5060/PCIe/SSE2", False)):
            quality.sheet.cache_clear()
            with patch.object(quality, "capabilities", lambda: dict(device=device)), self.subTest(device):
                self.assertEqual(bool(quality.sheet()), lighter)
        quality.sheet.cache_clear()

    def test_what_is_no_picture_is_told_in_words(self):
        """Before its dots are read. A few bytes can stand for a picture of any size."""
        from studio import figures
        def file(name, data):
            (self.folder/name).write_bytes(data)
            return str(self.folder/name)
        head = lambda w, h: b"\x89PNG\r\n\x1a\n"+struct.pack(">I4sIIBBBBBI", 13, b"IHDR", w, h, 8, 2, 0, 0, 0, 0)
        self.refused("is not a picture Ashen can read", picture=file("words.png", b"hello"))
        self.refused("is not a picture Ashen can read", picture=file("page.png", b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 100 100\n"))
        self.refused("No picture at", picture=str(self.folder/"none.png"))
        self.refused("No figure called nobody", picture="nobody", kind="person")
        Image.new("RGB", (400, 400), (90, 90, 90)).save(self.folder/"empty.png")
        self.refused("Nothing stands out", picture=str(self.folder/"empty.png"), kind="person")
        for w, h in ((9000, 9000), (60000, 60000)):
            big = bytearray(head(w, h))+b"\0\0\1\0IDAT"
            big[29:33] = struct.pack(">I", crc32(big[12:29]))
            with patch.object(Image.Image, "load", side_effect=AssertionError("opened")):
                self.refused("Save it smaller", picture=file("big.png", bytes(big)))
        with patch.object(figures, "WHOLE", 300*300):
            doll().resize((800, 920)).save(self.folder/"photo.jpg", quality=90)
            self.assertEqual(figures.opened(self.folder/"photo.jpg").size, (200, 230))

    def test_names_and_points_stay_where_they_belong(self):
        """A name never leads out of the folder of figures, and a point has to be near the picture."""
        from studio import figures
        for name in ("../../etc/passwd", "/etc", "..", "a/../../b"):
            with self.subTest(name):
                self.refused("No figure called", picture=name, kind="person")
        doll().save(self.folder/"doll.png")
        for bad, words in (([[200, 1e9], [200, 100]], "far outside the picture"), ([[200, 300, 1e8], [200, 100]], "far outside the picture"), ([["a", 1]], "Points are [x, y]")):
            with self.assertRaisesRegex(ValueError, words.replace("[", r"\[").replace("]", r"\]")):
                figures.tidy({"kind": "person", "parts": {"body": bad}}, (460, 400, 4))
        self.assertFalse(list(self.folder.glob("figures/*")))

    def test_a_renderer_without_pictures_says_so(self):
        from studio.headless import HeadlessStudio

        class Plain(HeadlessStudio):
            def __init__(self):
                pass
        self.refused("Linux OpenGL launcher", backend=Plain(), picture="fox")
        self.assertFalse(HeadlessStudio.pictures)


if __name__ == "__main__":
    unittest.main()
