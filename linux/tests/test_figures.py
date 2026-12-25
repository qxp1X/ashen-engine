"""Figures on Linux: the way from one picture to somebody who walks, what a part may not ask for, and which files are
opened. Every picture here is made by the test itself.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import warnings
from zlib import crc32

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]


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
        # From 89 million dots on Pillow warns by itself, with the whole path. Here only our own words come, and elsewhere it still may.
        big = bytearray(head(10000, 10000))+b"\0\0\1\0IDAT"
        big[29:33] = struct.pack(">I", crc32(big[12:29]))
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            self.refused("10,000 by 10,000 pixels", picture=file("wide.png", bytes(big)))
            self.assertEqual([str(w.message) for w in said], [])
            Image.open(self.folder/"wide.png").close()
            self.assertEqual([w.category for w in said], [Image.DecompressionBombWarning])
        with patch.object(figures, "WHOLE", 300*300):
            doll().resize((800, 920)).save(self.folder/"photo.jpg", quality=90)
            self.assertEqual(figures.opened(self.folder/"photo.jpg").size, (200, 230))

    def test_a_name_never_leads_out_of_the_folder_of_figures(self):
        from studio import figures
        for name in ("../../etc/passwd", "/etc", "..", "a/../../b"):
            with self.subTest(name):
                self.refused("is not a picture" if Path(name).is_file() else "Only a Mac" if Path(name).is_dir() else "No figure called", picture=name, kind="person")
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

    def test_a_client_names_what_was_brought_in_and_no_file(self):
        """Over MCP and in JSON requests. Whether a file is there, and what it holds, is nobody's business."""
        from studio import agent, figures
        from studio.opengl import OpenGLStudio
        call = lambda **q: agent.tool_result("ashen_bring", q, backend=OpenGLStudio())
        doll().save(self.folder/"doll.png")
        (self.folder/"notes.txt").write_text("password=hunter2")
        with patch.object(Image, "open", side_effect=AssertionError("opened")):
            for what in (str(self.folder/"doll.png"), str(self.folder/"notes.txt"), str(self.folder), "linux", "../doll", "/etc/passwd", "none.png"):
                for change in ({}, {"kind": "person"}, {"kind": "place"}):
                    reply = call(picture=what, **change)
                    with self.subTest(what, **change):
                        self.assertTrue(reply["isError"])
                        self.assertIn("on the command line", reply["content"][0]["text"])
                        self.assertNotIn("hunter2", json.dumps(reply))
            self.refused("on the command line", way="call", picture=str(self.folder/"doll.png"))
        self.keep()
        with patch.object(figures, "advance", lambda name, *more: {"figure": name}):
            self.assertFalse(call(picture="doll", set={"left_arm": None})["isError"])
        scene = {"version": "1", "duration": 1, "camera": {"eye": [0, -4, 1], "target": [0, 0, 1]}, "materials": {"m": {"color": "#888888"}},
                 "objects": {"p": {"shape": "picture", "picture": str(self.folder/"doll.png"), "material": "m"}}}
        reply = agent.tool_result("ashen_preview", {"scene": scene}, backend=OpenGLStudio())
        self.assertTrue(reply["isError"])
        self.assertIn("on the command line", reply["content"][0]["text"])

    def test_every_kind_that_is_named_opens_upright(self):
        from studio import figures
        exif = Image.Exif()
        exif[0x0112] = 6                                                       # the camera was held on its side
        for name, more in (("a.png", {}), ("a.jpg", {"quality": 95}), ("a.webp", {"lossless": True})):
            doll().transpose(Image.Transpose.ROTATE_90).save(self.folder/name, exif=exif, **more)
            for sent in (False, True):
                with self.subTest(name, sent=sent):
                    seen = figures.opened(self.folder/name, sent)
                    self.assertEqual(seen.size, (400, 460))
                    self.assertLess(np.abs(np.asarray(seen.convert("RGB")).astype(int)-np.asarray(doll())).mean(), 3)

    def test_sixteen_bits_of_grey_are_not_cut_to_white(self):
        from studio import figures, places
        steps = np.repeat(np.linspace(0, 255, 256).round()[None], 80, 0)
        for name, data in (("deep", (steps*257).astype("u2")), ("low", steps.astype("u2")), ("wide", (steps*257).astype("i4"))):
            file = self.folder/f"{name}.{'tif' if name == 'wide' else 'png'}"
            Image.fromarray(data).save(file)
            with self.subTest(name), Image.open(file) as im:
                self.assertTrue(im.mode.startswith("I"), im.mode)
                for seen in (figures.opened(file), *([figures.opened(file, True), places.whole(file)] if name != "wide" else [])):
                    np.testing.assert_array_equal(np.asarray(seen.convert("RGB")), np.repeat(steps[..., None], 3, 2))
        upright = Image.Exif()
        upright[0x112] = 6                                      # and one that lies on its side is turned first
        Image.fromarray((steps*257).astype("u2")).save(self.folder/"side.png", exif=upright)
        side = np.asarray(figures.opened(self.folder/"side.png").convert("L"))
        self.assertEqual((side.shape, side[0].max(), side[-1].min()), ((256, 80), 0, 255))
        self.assertEqual(self.run_("bring", picture=str(self.folder/"deep.png"), kind="place")["place"], "deep")
        with Image.open(places.HOME/"deep/picture.png") as im:
            self.assertEqual(im.convert("L").getextrema(), (0, 255))
            self.assertEqual(im.convert("L").getpixel((128, 5)), 128)

    def test_every_way_to_use_a_picture_reads_sixteen_bits_of_grey_alike(self):
        """What is drawn after a picture, painted from it or shown beside it is the same whether its grey has 8 bits or 16."""
        from types import SimpleNamespace
        from studio import around, clay, eyes, pictures, sculpture, sides, whole
        low = np.repeat(np.linspace(40, 200, 400).round().astype("u1")[None], 400, 0)
        for folder, data in (("eight", low), ("deep", low.astype("u2")*257), ("low", low.astype("u2"))):       # `low` has 8-bit numbers in 16 bits
            (self.folder/folder).mkdir()
            Image.fromarray(data).save(self.folder/folder/"front.png")
        spots = {"left": [-3, -2.6, 5], "right": [3, -2.6, 5], "top": [0, -2.6, 8], "low": [0, -2.6, 2], "nose": [0, -4, 5]}
        points = {k: [200+40*x, 400-40*z] for k, (x, _, z) in spots.items()}

        def ball(file):
            doc = {"parts": {"body": {"color": "#808080", "ball": {"add": "ball", "at": [0, 0, 5], "size": 4}}}, "spots": spots, "match": {"front": {"picture": str(file), "points": points, "paint": True}}}
            return doc, sculpture.build(doc)

        def colours(call, *q):
            """The pictures as the colours of a sculpture are read from them."""
            seen = {}
            with patch.object(whole.match_, "colours", lambda images, *q, **k: seen.update(images) or {}):
                call(*q)
            return next(iter(seen.values()))

        def painted(file):
            doc, made = ball(file)
            (self.folder/"kept").rename(self.folder/f"kept-{file.parent.name}")     # it was painted when it was built
            return colours(sculpture.tinted, doc, made.made, made.shape, made.views)

        def sheet(file):
            return np.asarray(sculpture.matching("ball", ball(file)[1], 200))

        def dressed(file):
            one = np.zeros((1, 3))
            fig = SimpleNamespace(tied=lambda: {"a": [one]}, meshes={"a": SimpleNamespace(positions=one, normals=one)})
            with patch.object(whole, "stood"), patch.object(whole, "bent", lambda p, *q: p), patch.object(whole.match_, "View"):
                return colours(whole.painted, {"parts": {"a": {"from": "body"}}, "match": {"body": {"picture": str(file), "paint": True}}}, {"a": (one, one, np.zeros((1, 6)))}, fig, {"body": dict(view=0, far=0, mid=0, pose={})})

        def face(file):
            seen = []
            with patch.object(eyes, "head_of", lambda im: seen.append(np.asarray(im))):
                eyes.agree({"parts": {}}, {"face": {"picture": str(file)}})
            return seen[0]

        def side(file):
            with patch.object(around, "notice", lambda rgb: ([], {})):
                return around.Picture(file, 0).rgb

        def brought(file):
            with patch.object(sides, "nobody", None):
                sides.advance(str(file.parent), None, None, "cli", lambda *q, **k: {}, None)
            with Image.open(self.folder/"figures"/file.parent.name/"around/front.jpg") as im:
                return np.asarray(im.convert("RGB"))

        def panel(file):
            return pictures.held(file, .5, 0).paint.pictures[0]                 # as a scene or a shot asks for it

        plain = lambda shot, tile, **more: Image.new("RGB", (tile, tile))
        with patch.object(clay, "KEPT", self.folder/"kept"), patch.object(sculpture, "draw", plain):
            for way in (painted, sheet, dressed, face, side, brought, panel):
                with self.subTest(way.__name__):
                    eight, deep, low = (np.asarray(way(self.folder/name/"front.png")).astype(float) for name in ("eight", "deep", "low"))
                    self.assertGreater(np.ptp(eight), .1)
                    np.testing.assert_array_equal(deep, eight)
                    np.testing.assert_array_equal(low, eight)

    def test_what_is_kept_is_opened_as_a_picture_and_nothing_else(self):
        """A file in takes says png and may be anything. No message holds a word of it."""
        from studio import figures
        from studio.schema import Problem
        (self.folder/"notes.png").write_text("password=hunter2")
        Image.new("RGB", (40, 40)).save(self.folder/"flat.png", format="TIFF")
        for name in ("notes.png", "flat.png"):
            with self.subTest(name), self.assertRaisesRegex(Problem, "is not a picture") as caught:
                figures.opened(self.folder/name, True)
            self.assertNotIn("hunter2", str(caught.exception))

    def test_several_sides_of_one_figure_need_a_mac(self):
        """It is said in one sentence, before a picture is opened, with the line to run instead."""
        from studio import figures
        sides = self.folder/"my sides"
        sides.mkdir()
        for name in ("back-180", "right-90", "front-0", "left-90"):
            doll().save(sides/f"{name}.png")
        with patch.object(Image, "open", side_effect=AssertionError("opened")):
            for more in ({}, {"kind": "person"}):
                self.refused(f"Only a Mac makes one figure from pictures of several sides, so bring in a single one here, such as ./run.sh agent bring '{sides}/front-0.png' --kind person", picture=str(sides), **more)
        here = figures.HOME/"worn"
        here.mkdir(parents=True)
        (here/"reading.json").write_text(json.dumps({"around": {"front-0.jpg": 0}, "height": 1.7}))
        self.refused("Only a Mac makes one figure", picture="worn")
        with self.assertRaisesRegex(ValueError, "Only a Mac makes one figure"):
            figures.load("worn")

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
                with self.assertRaisesRegex(ValueError, "unlinked"):
                    places.load("doll")
                with self.assertRaisesRegex(ValueError, "unlinked"):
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
        self.refused("does not draw imported models or pictures", backend=Plain(), picture="fox")
        Plain.models = True
        self.refused("draws no figures and places", backend=Plain(), picture="fox")
        self.assertFalse(HeadlessStudio.pictures)


if __name__ == "__main__":
    unittest.main()
