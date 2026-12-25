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

    def keep(self):
        """A figure as the first step leaves it. Drafting one takes half a minute on two cores."""
        from studio import figures
        here = figures.HOME/"doll"
        here.mkdir(parents=True)
        doll().save(here/"picture.png")
        figures.write(here/"reading.json", {"kind": "person", "height": 1.7, "parts": {n: {"points": p} for n, p in JOINTS.items()}})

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

    def test_a_name_never_leads_out_of_the_folder_of_figures(self):
        from studio import figures
        for name in ("../../etc/passwd", "/etc", "..", "a/../../b"):
            with self.subTest(name):
                self.refused("is not a picture" if Path(name).is_file() else "No figure called", picture=name, kind="person")
        self.assertFalse(list(self.folder.glob("figures/*")))

    def test_every_number_of_a_part_is_looked_at(self):
        """One wide limb would ask for a grid of terabytes. Each of these stops at once, and nothing of it is kept."""
        from studio import figures
        self.keep()
        kept = (figures.HOME/"doll/reading.json").read_text()
        ok = [[112, 224], [80, 230]]
        for part, words in (
                ([[200, 1e9], [200, 100]], "far outside"), ([[200, float("nan")], [200, 100]], "Points are"), ([[200, float("inf")]], "Points are"), ([["a", 1]], "Points are"), ([[1, 2, 3, 4, 5]], "Points are"),
                ([[200, 300, 1e8], [200, 100]], "third number"), ([[200, 300, 0]], "third number"), ([[200, 300, -5]], "third number"), ([[200, 300, 9, 1e7]], "fourth number"), ([[1, 1]]*101, "up to 100 points"),
                (dict(points=ok, near=1e12), "in front"), (dict(points=ok, near=float("nan")), "in front"), (dict(points=ok, near="x"), "in front"), (dict(points=ok, near=True), "in front"),
                (dict(points=ok, flat=0), "sheet"), (dict(points=ok, flat=-1), "sheet"), (dict(points=ok, flat=1e6), "sheet"), (dict(points=ok, flat=float("inf")), "sheet"),
                (dict(like="head", shift=[1e9, 0]), "Use [x, y]"), (dict(like="head", shift=[0]), "Use [x, y]"), (dict(like="head", shift=5), "Use [x, y]"),
                (dict(points=ok, on=["body"]), "name of a part"), (dict(points=ok, on="wing"), "Choose"), (dict(points=5), "name of a part"), (dict(points=ok, behind="maybe"), "true or false"),
                (dict(points=ok, back="/etc/passwd"), "colour"), (dict(points=ok, wing=1), "Use points, on"), ("words", "Give it points"), (7, "Give it points"), (dict(points=ok, on="odd"), "grow from each other"),
                (dict(like="odd"), "like itself")):
            with self.subTest(part=str(part)[:60]):
                self.refused(words, picture="doll", set={"odd": part})
        self.refused("up to 60 parts", picture="doll", set={f"p{k}": ok for k in range(70)})
        self.refused("points of the picture", picture="doll", set={"background": [[1e9, 0]]})
        self.assertEqual((figures.HOME/"doll/reading.json").read_text(), kept)

    def test_a_grid_past_its_budget_is_refused_before_it_is_made(self):
        from studio import bring
        for hi in ((1e6, 1e6, 1e6), (float("nan"), 1, 1), (float("inf"), 1, 1), (8000, 8000, 8000)):
            with self.subTest(hi=hi), patch.object(bring.np, "meshgrid", side_effect=AssertionError("made")), self.assertRaisesRegex(ValueError, "far too large"):
                bring.mesh(lambda p: p[:, 0], np.zeros(3), np.array(hi, float), 1.)

    def test_a_client_opens_pictures_and_nothing_else(self):
        """Over MCP `bring` takes the path of a picture. No other file is opened, and no message holds a word of one."""
        from studio import agent
        from studio.opengl import OpenGLStudio
        call = lambda **q: agent.tool_result("ashen_bring", q, backend=OpenGLStudio())
        secret = "password=hunter2"
        (self.folder/"notes.txt").write_text(secret)
        (self.folder/"notes.png").write_text(secret)
        (self.folder/"link.png").symlink_to(self.folder/"notes.txt")
        Image.new("RGB", (400, 400), (90, 90, 90)).save(self.folder/"flat.tiff")
        (self.folder/"folder.png").mkdir()
        for name, words in (("notes.txt", "Pass the path of a PNG"), ("flat.tiff", "Pass the path of a PNG"), ("notes.png", "is not a picture"), ("link.png", "is not a picture"), ("folder.png", "No picture at")):
            reply = call(picture=str(self.folder/name), kind="person")
            with self.subTest(name):
                self.assertTrue(reply["isError"])
                self.assertIn(words, reply["content"][0]["text"])
                self.assertNotIn("hunter2", json.dumps(reply))
        doll().save(self.folder/"doll.png")
        good = call(picture=str(self.folder/"doll.png"), kind="thing")
        self.assertEqual((good["isError"], [c["type"] for c in good["content"]]), (False, ["text", "image"]))
        scene = {"version": "1", "duration": 1, "camera": {"eye": [0, -4, 1], "target": [0, 0, 1]}, "materials": {"m": {"color": "#888888"}},
                 "objects": {"p": {"shape": "picture", "picture": str(self.folder/"doll.png"), "material": "m"}}}
        reply = agent.tool_result("ashen_preview", {"scene": scene}, backend=OpenGLStudio())
        self.assertTrue(reply["isError"])
        self.assertIn("on the command line", reply["content"][0]["text"])

    def test_the_folder_a_second_picture_gets_is_looked_at_too(self):
        """Another picture of the same name goes to doll-2, and what lies there may be a link as well."""
        from studio import figures
        self.keep()
        mine = self.folder/"mine.png"
        doll().rotate(5).save(mine)
        there = figures.HOME/"doll-2"
        there.mkdir()
        (there/"picture.png").symlink_to(mine)
        doll().transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(self.folder/"doll.png")
        before = mine.read_bytes()
        self.refused("unlinked", picture=str(self.folder/"doll.png"), kind="person")
        self.assertEqual((mine.read_bytes(), [p.name for p in there.iterdir()]), (before, ["picture.png"]))

    def test_a_mask_is_one_the_engine_made(self):
        """In what is sent and in a reading that was kept, and it is measured before it is opened."""
        from studio import place, places
        from studio.schema import Problem
        rgb = np.asarray(doll(), float)/255
        size = 400, 460
        Image.new("L", size, 255).save(self.folder/"secret.png")
        Image.new("L", (50, 50), 255).save(self.folder/"mask-small.png")
        Image.new("L", size, 255).save(self.folder/"mask-one.png")
        (self.folder/"mask-link.png").symlink_to(self.folder/"secret.png")
        for name in ("secret.png", "../secret.png", str(self.folder/"secret.png"), "mask-../secret.png", "mask-link.png", "mask-none.png", "mask-small.png", 5):
            with self.subTest(name), self.assertRaisesRegex(Problem, "Its mask is not"), patch.object(Image.Image, "load", side_effect=AssertionError("opened")):
                place.mask_of({"mask": name}, rgb, self.folder, "one")
        self.assertEqual(place.mask_of({"mask": "mask-one.png"}, rgb, self.folder, "one").min(), 1)
        for change in ({"one": {"mask": "secret.png"}}, {"two": {"mask": "secret.png", "outline": [[0, 0], [9, 0], [9, 9]]}}):
            with self.assertRaisesRegex(Problem, "makes its masks itself"):
                places.edit({"things": {"one": {"mask": "mask-one.png"}}}, change, size)

    def test_points_of_the_backdrop_have_one_limit_for_all_requests(self):
        from studio import bring, figures
        self.keep()
        file = figures.HOME/"doll/reading.json"
        reading = json.loads(file.read_text())
        figures.write(file, {**reading, "background": [[5, 5]]*60})
        self.refused("up to 100 points", picture="doll", set={"background": [[6, 6]]*60})
        figures.write(file, {**reading, "background": [[5, 5]]*101})
        self.refused("up to 100 points", picture="doll")
        with self.assertRaisesRegex(ValueError, "up to 100 points"):
            figures.load("doll")
        # A hundred of them take the memory of one.
        import tracemalloc
        rgba, parts = np.asarray(doll().convert("RGBA"), float)/255, {n: {"points": [[*c, 20] for c in p]} for n, p in JOINTS.items()}
        peaks = []
        for points in ([[5, 5]], [[5, 5]]*100):
            tracemalloc.start()
            bring.cut_out(rgba, parts, beyond=points)
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        self.assertLess(peaks[1], peaks[0]*1.2)

    def test_the_points_of_a_figure_have_one_limit_together(self):
        """They are settled at once, in a table with three columns for each. Parts that are like another count too."""
        from studio import figures
        self.keep()
        line = [[200, 100+k] for k in range(50)]
        with patch.object(figures, "settle", side_effect=AssertionError("settled")):
            self.refused("150 points for the whole", picture="doll", set={f"p{k}": line for k in range(3)})
            self.refused("150 points for the whole", picture="doll", set={"p0": line, "p1": {"like": "p0"}, "p2": {"like": "p1"}})

    def test_links_among_what_is_kept_are_not_followed(self):
        from studio import figures, places
        self.keep()
        mine = self.folder/"mine.json"
        mine.write_text("{}")
        for name in ("reading.json", "sheet.png", "cut.png"):
            here = figures.HOME/"doll"/name
            old = here.read_bytes() if here.exists() else None
            here.unlink(missing_ok=True)
            here.symlink_to(mine)
            with self.subTest(name), patch.object(places, "HOME", figures.HOME):
                self.refused("unlinked", picture="doll", kind="person")
                with self.assertRaisesRegex(ValueError, "unlinked"):
                    figures.load("doll")
                with self.assertRaisesRegex(ValueError, "unlinked"), patch.object(places, "drawn", lambda: None):
                    places.load("doll")
                with self.assertRaisesRegex(ValueError, "unlinked"), patch.object(places, "drawn", lambda: None):
                    places.advance("doll")
            here.unlink()
            if old is not None:
                here.write_bytes(old)
        self.assertEqual(mine.read_text(), "{}")

    def test_a_renderer_without_pictures_says_so(self):
        from studio.headless import HeadlessStudio

        class Plain(HeadlessStudio):
            def __init__(self):
                pass
        self.refused("Linux OpenGL launcher", backend=Plain(), picture="fox")
        self.assertFalse(HeadlessStudio.pictures)


class Offered(Bench):
    """What the guide, describe and the tools name is what works."""

    def test_a_place_stops_with_words_and_never_becomes_a_grey_panel(self):
        from studio import places
        from studio.schema import Problem
        words = "A whole scene as a place needs a Mac"
        self.refused(words, picture="citadel")
        self.refused(words, picture=str(ROOT/"examples/places/citadel/picture.png"))
        with self.assertRaisesRegex(Problem, words):
            places.load("citadel")
        self.refused(words, "preview", scene={"version": "1", "duration": 1, "camera": {"eye": [0, -4, 1], "target": [0, 0, 1]}, "materials": {"m": {"color": "#888888"}},
                                              "objects": {"p": {"shape": "place", "place": "citadel", "material": "m"}}})
        self.assertFalse(list(self.folder.glob("places/*")))

    def test_the_guide_and_the_tools_offer_what_works(self):
        from studio import agent
        from studio.headless import HeadlessStudio
        from studio.opengl import OpenGLStudio

        class Plain(HeadlessStudio):
            custom = "none"

            def __init__(self):
                pass
        ours, plain = OpenGLStudio(), Plain()
        self.assertEqual(set(agent.offered()), set(agent.ACTIONS))
        self.assertEqual(set(agent.offered(ours)), set(agent.ACTIONS))
        self.assertEqual(set(agent.ACTIONS)-set(agent.offered(plain)), {"film", "bring", "sculpt"})
        self.assertIn("needs a Mac", agent.direct_request(["describe"], backend=ours)["actions"]["bring"])
        self.assertIn("needs a Mac", agent.direct_request(["describe", "bring"], backend=ours)["description"])
        guide = ours.guide(agent.GUIDE)
        self.assertLessEqual({"model", "picture", "sculpture", "movie"}, set(guide))
        self.assertFalse({"model", "picture", "sculpture", "movie"} & set(plain.guide(agent.GUIDE)))
        self.assertIn("Shapes place and text need a Mac", guide["shapes"])
        self.assertNotIn("Shape place draws", guide["shapes"])
        self.assertNotIn("Shape text stands", guide["shapes"])
        self.assertNotIn("citadel", guide["picture"])


if __name__ == "__main__":
    unittest.main()
