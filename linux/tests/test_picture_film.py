"""Pictures as shots, a folder of pictures as a film, and corrections of one shot by its name.

Every picture is made here. Films are 192 x 108 and last a few seconds.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from PIL import Image, ImageCms

import encode
from test_encode import Fresh

SHAPE = 192, 108
SMALL = {"size": "192x108", "fps": 24}
RED, GREEN, BLUE, SAND, PINK = (200, 60, 50), (50, 170, 70), (60, 80, 190), (190, 160, 90), (210, 110, 170)
BOX = '''
DURATION = 1

def build(s, t):
    s.camera((0, -4, 1), (0, 0, .5), 45)
    s.add("box", "#30ff10", (0, 0, .5), (.6, .6, .5))
'''


def plain(colour, size=(320, 180)):
    return Image.new("RGB", size, colour)


def squares(size, colour=(150, 120, 90)):
    """Fine squares, all of them brighter than the background or an empty place."""
    y, x = np.mgrid[:size[1], :size[0]]
    return Image.fromarray(np.clip(np.array(colour)+50*((x//7+y//7) % 2)[..., None], 0, 255).astype(np.uint8))


class Pictures(Fresh):
    def setUp(self):
        super().setUp()
        from studio import film, picture_film
        self.studio, self.own = film, picture_film
        film.python.__globals__["_settle"].cache_clear()
        encode.ffmpeg()                                # puts it on PATH, as main.py does
        os.environ["ASHEN_ENCODER"] = "libx264"
        self.photos = self.folder/"Our trip"
        self.photos.mkdir()
        # Short films. Other processes read all of this from the list.
        for change in (patch.object(film, "FILMS", self.folder/"films"),
                       patch.multiple(picture_film, LENGTHS=(1, .8), REST=1.2, ALONE=1.5, FADE_IN=.25, FADE_OUT=.25, BLEND=.25)):
            change.start()
            self.addCleanup(change.stop)

    def save(self, name, image, **options):
        image.save(self.photos/name, **options)
        return self.photos/name

    def film(self, name=None, change=None, **more):
        """One run of agent film, waited for."""
        return self.studio.advance(str(name or self.photos), change, wait=240, **more)

    def follow(self, change=None):
        """The report and the shots once the list has caught up with the folder. Nothing is drawn."""
        name = self.own.belongs(self.studio, self.photos)
        home = self.studio.FILMS/name
        report = self.own.follow(self.studio, name, home, self.photos, self.studio.read(home/"pictures.json"), change or {}, False)
        return report, json.loads((home/"film.json").read_text())["shots"]

    def frames(self, movie):
        import media
        return [f.astype(float) for f in media.frames(movie, *SHAPE)]

    def moving(self, image, seconds=1, size=SHAPE, fps=24, name="one.png", **draw):
        self.save(name, image)
        return self.own.Moving(dict(file=str(self.photos/name), seconds=seconds, **draw), size, fps)

    def problem(self, call, *some, **more):
        from studio.schema import Problem
        with self.assertRaises(Problem) as caught:
            call(*some, **more)
        return str(caught.exception)


class Camera(Pictures):
    """The part of a picture that is in view."""

    def ways(self):
        for size in ((1600, 900), (1200, 900), (900, 1200), (4000, 700), (90, 64), (333, 1001)):
            for shape in ((1920, 1080), (1080, 1920), (1080, 1080)):
                for move in self.own.MOVES:
                    for look in (None, [0, 0], [.9, .15], "right"):
                        for fit in (None, "fill", "whole"):
                            if fit != "whole" or look is None or move == "into":
                                camera = {"move": move, **({"look": look} if look is not None else {})}
                                yield size, shape, look, self.own.Way(size, shape, 5, camera, fit)

    def test_no_view_goes_past_the_sheet_or_changes_its_shape(self):
        for size, shape, look, way in self.ways():
            for u in np.linspace(0, 1, 9):
                x, y, w, h = way(u)
                slack = 1e-6*max(way.sheet)
                self.assertTrue(-slack <= x and -slack <= y and x+w <= way.sheet[0]+slack and y+h <= way.sheet[1]+slack, (size, shape, look, way.move, u))
                self.assertAlmostEqual(w/h, shape[0]/shape[1], places=6)
            if not way.whole:
                self.assertEqual(way.sheet, size)

    def test_what_it_looks_at_stays_in_view(self):
        """A head at the edge of the picture is never cut away."""
        for size, shape, look, way in self.ways():
            if isinstance(look, list):
                px, py = way.corner[0]+look[0]*size[0], way.corner[1]+look[1]*size[1]
                for u in (0, .5, 1):
                    x, y, w, h = way(u)
                    self.assertTrue(x-1e-6 <= px <= x+w+1e-6 and y-1e-6 <= py <= y+h+1e-6, (size, shape, look, way.move, u))

    def test_a_whole_picture_is_whole_in_every_frame(self):
        seen = 0
        for size, shape, look, way in self.ways():
            if way.whole and way.move != "into":
                seen += 1
                for u in np.linspace(0, 1, 5):
                    x, y, w, h = way(u)
                    self.assertTrue(x <= way.corner[0]+1e-6 and y <= way.corner[1]+1e-6
                                    and x+w >= way.corner[0]+size[0]-1e-6 and y+h >= way.corner[1]+size[1]-1e-6, (size, shape, way.move, u))
        self.assertGreater(seen, 20)

    def test_each_move_does_what_it_is_called(self):
        def ends(move, **more):
            way = self.own.Way((1600, 1200), (1920, 1080), 5, {"move": move, **more})
            return way(0), way(1)
        (_, _, w0, _), (_, _, w1, _) = ends("push")
        self.assertAlmostEqual(w0/w1, 1.11, places=6)
        (_, _, w0, _), (_, _, w1, _) = ends("pull")
        self.assertAlmostEqual(w1/w0, 1.11, places=6)
        (_, _, w0, _), (_, _, w1, _) = ends("into", amount=1)
        self.assertAlmostEqual(w0/w1, 2)
        for way, sign in (("right", 1), ("left", -1)):
            a, b = ends("drift", way=way)
            self.assertGreater(sign*(b[0]-a[0]), 100)
            self.assertEqual(a[1:], b[1:])
        for way, sign in (("up", -1), ("down", 1)):
            a, b = ends("rise", way=way)
            self.assertGreater(sign*(b[1]-a[1]), 50)
            self.assertEqual((a[0], *a[2:]), (b[0], *b[2:]))
        self.assertLess(ends("rise")[1][1], ends("rise")[0][1])
        self.assertEqual(*ends("still"))

    def test_slow_moves_are_smooth_to_a_fraction_of_a_pixel(self):
        """A soft spot is found again in every frame, where the camera should have it."""
        y, x = np.mgrid[:360, :640]
        spot = 40+200*np.exp(-((x-330.3)**2+(y-170.6)**2)/(2*14**2))
        image = Image.fromarray(np.repeat(np.rint(spot).astype(np.uint8)[..., None], 3, 2))
        rows, columns = np.mgrid[:SHAPE[1], :SHAPE[0]]+.5
        for move in ("push", "drift", "rise", "into"):
            with self.subTest(move):
                camera = self.moving(image, 4, camera={"move": move, "amount": .06})
                found, wanted = [], []
                for k in range(0, camera.count, 3):
                    light = camera(k)[..., 0]-40.
                    light[light < 4] = 0
                    found.append([(light*columns).sum()/light.sum(), (light*rows).sum()/light.sum()])
                    left, top, w, h = camera.way(k/(camera.count-1))
                    wanted.append([(330.8-left)/w*SHAPE[0], (171.1-top)/h*SHAPE[1]])
                off = np.array(found)-wanted
                self.assertLess(np.abs(off).max(), .06, "in the wrong place")
                self.assertLess(np.abs(np.diff(off, axis=0)).max(), .03, "trembles")
                steps = np.diff(wanted, axis=0)
                self.assertTrue((steps.min(0)*steps.max(0) >= -1e-12).all(), "goes back")


class Reading(Pictures):
    """What a file holds and what arrives in the frame."""

    def middle(self, name, image, **options):
        self.save(name, image, **options)
        shown = self.own.Moving(dict(file=str(self.photos/name), seconds=1, camera={"move": "still"}, background="#406080"), SHAPE, 24)(0)
        self.assertEqual((shown.shape, shown.dtype), ((108, 192, 3), np.uint8))
        return shown

    def test_colours_arrive_unchanged(self):
        for name, options in (("a.png", {}), ("a.webp", {"lossless": True})):
            self.assertTrue((self.middle(name, plain(SAND), **options) == SAND).all(), name)
        self.assertLess(np.abs(self.middle("a.jpg", plain(SAND), quality=95).astype(int)-SAND).max(), 3)

    def test_other_kinds_of_pixels(self):
        clear = Image.new("RGBA", (320, 180), (*RED, 0))
        self.assertTrue((self.middle("clear.png", clear) == (0x40, 0x60, 0x80)).all())
        half = Image.new("RGBA", (320, 180), (200, 200, 200, 128))
        self.assertLess(np.abs(self.middle("half.png", half).astype(int)-[132, 148, 164]).max(), 2)
        self.assertTrue((self.middle("palette.png", plain(BLUE).convert("P", palette=Image.Palette.ADAPTIVE)) == BLUE).all())
        self.assertTrue((self.middle("grey.png", Image.new("L", (320, 180), 90)) == 90).all())
        self.assertTrue((self.middle("deep.png", Image.fromarray(np.full((180, 320), 90*257, np.uint16))) == 90).all())
        self.assertLess(np.abs(self.middle("print.jpg", Image.new("CMYK", (320, 180), (0, 255, 255, 0)), quality=95).astype(int)-(255, 0, 0)).max(), 6)

    def test_a_wide_colour_profile_is_taken_into_account(self):
        """The profile of the file swaps nothing but the curve, so the grey it means is a known one."""
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        self.assertTrue((self.middle("own.png", plain(SAND), icc_profile=profile) == SAND).all())
        linear = bytearray(profile)
        for tag in (b"rTRC", b"gTRC", b"bTRC"):         # every curve becomes a straight line
            at = 132+12*next(k for k in range(struct.unpack(">I", profile[128:132])[0]) if profile[132+12*k:136+12*k] == tag)
            start, = struct.unpack(">I", profile[at+4:at+8])
            linear[start:start+12] = b"curv"+bytes(8)
            linear[at+8:at+12] = struct.pack(">I", 12)
        linear = bytes(linear).replace("sRGB".encode("utf-16-be"), "Test".encode("utf-16-be"))
        shown = self.middle("linear.png", plain((55, 55, 55)), icc_profile=linear)
        self.assertLess(abs(float(shown.mean())-128), 2)
        self.assertTrue((self.middle("broken.png", plain(SAND), icc_profile=b"no profile") == SAND).all())

    def test_the_camera_was_held_on_its_side(self):
        wanted = np.array(Image.fromarray(np.uint8([[RED, GREEN], [BLUE, SAND], [PINK, RED]])).resize((200, 300), 0))
        exif = Image.Exif()
        for way, back in ((3, 3), (6, 2), (8, 4), (2, 0), (4, 1), (5, 5), (7, 6)):      # how the file lies
            exif[0x0112] = way
            file = self.save("turned.png", Image.fromarray(wanted).transpose(back), exif=exif)
            self.assertEqual(self.own.measure(file)[0], (200, 300))
            np.testing.assert_array_equal(np.array(self.own.decode(file)), wanted, f"orientation {way}")

    def test_a_large_picture_is_reduced_and_a_huge_one_never_decoded(self):
        large = self.moving(squares((2400, 1350)), size=(64, 36))
        self.assertLess(large.picture.width, 200)
        head = lambda kind, data: struct.pack(">I", len(data))+kind+data+struct.pack(">I", zlib.crc32(kind+data))
        for name, w, h in (("huge.png", 60000, 60000), ("big.png", 11000, 11000)):
            (self.photos/name).write_bytes(b"\x89PNG\r\n\x1a\n"+head(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))+head(b"IDAT", zlib.compress(bytes(99)))+head(b"IEND", b""))
            with patch.object(Image.Image, "load", side_effect=AssertionError("decoded")), self.assertRaises(self.own.Unusable) as caught:
                self.own.decode(self.photos/name)
            self.assertIn("100 million pixels", str(caught.exception))

    def test_a_whole_picture_stands_on_its_background(self):
        shown = self.moving(plain(RED, (100, 300)), camera={"move": "still"}, background="#204060")(0)
        self.assertTrue((shown[:, :60] == (0x20, 0x40, 0x60)).all() and (shown[:, -60:] == (0x20, 0x40, 0x60)).all())
        self.assertTrue((shown[20:-20, 86:106] == RED).all())
        filled = self.moving(plain(RED, (100, 300)), camera={"move": "still"}, fit="fill")(0)
        self.assertTrue((filled == RED).all())

    def test_no_frame_shows_a_place_outside_the_picture(self):
        for size in ((320, 180), (400, 180), (240, 180), (80, 64)):
            for move in self.own.MOVES:
                for look in ([0, 0], [1, 1]):
                    camera = self.moving(squares(size), camera={"move": move, "look": look})
                    for k in (0, camera.count//2, camera.count-1):
                        self.assertGreater(camera(k)[..., 0].min(), 135, (size, move, look, k))


class Folder(Pictures):
    """What becomes of the files of a folder. Nothing is drawn."""

    def names(self, shots):
        return [Path(s["scene"]).name for s in shots]

    def test_numbers_are_read_as_numbers(self):
        for some in (["1.png", "2.png", "10.png"], ["001 a.png", "02 b.png", "3 c.png", "0010 d.png"], ["img9.png", "IMG10.png", "img11.png"]):
            self.assertEqual(sorted(reversed(some), key=self.own.in_order), some)

    def test_a_list_like_any_other(self):
        for n in range(1, 11):
            self.save(f"{n}.png", squares((320, 180+20*(n % 3)), (90+9*n, 100, 90)))
        report, shots = self.follow()
        self.assertEqual(self.names(shots), [f"{n}.png" for n in range(1, 11)])
        moves = [s["camera"]["move"] for s in shots]
        self.assertTrue(all(a != b for a, b in zip(moves, moves[1:])), moves)
        self.assertGreater(len(set(moves)), 2)
        self.assertGreater(len({s["seconds"] for s in shots}), 1)
        fades = [s.get("fade", 0) for s in shots]
        self.assertTrue(fades[0] and 0 < sum(map(bool, fades[1:])) < 5, fades)
        doc = json.loads((self.folder/"films/Our-trip/film.json").read_text())
        self.studio.validate(doc, self.studio.FILM)
        self.assertEqual((doc["title"], bool(doc["fade_out"])), ("Our trip", True))
        self.assertFalse(any(s.get("titles") for s in shots))
        self.assertEqual((report["left_out"], report["news"]), ({}, {}))

    def test_what_is_left_out_is_named(self):
        for n in (1, 2, 3, 4):
            self.save(f"{n}.png", squares((640, 360+8*n), (80+20*n, 100, 90)))
        small = squares((640, 368), (100, 100, 90)).resize((160, 92))
        self.save("5.png", small)
        self.save("6 overview.png", plain(RED))
        self.save("cover.png", plain(BLUE))
        self.save("7.png", plain(GREEN, (32, 32)))
        (self.photos/"8.heic").write_bytes(b"x")
        (self.photos/"9.png").symlink_to(self.photos/"1.png")
        (self.photos/"notes.txt").write_text("no picture")
        self.save(".hidden.png", plain(RED))
        (self.photos/"below.png").mkdir()
        (self.photos/"more").mkdir()
        self.save("more/10.png", plain(RED))
        report, shots = self.follow()
        self.assertEqual(self.names(shots), ["1.png", "2.png", "3.png", "4.png"])
        out = report["left_out"]
        self.assertEqual(list(out), ["5.png", "6 overview.png", "7.png", "8.heic", "9.png", "cover.png"])
        for name, why in (("5.png", "small copy of 1.png"), ("6 overview.png", "overview"), ("7.png", "32 x 32"), ("8.heic", "HEIC"), ("9.png", "link"), ("cover.png", "no number")):
            self.assertIn(why, out[name])
        _, shots = self.follow({"pictures": {"cover.png": True, "2.png": False}})
        self.assertEqual(self.names(shots), ["1.png", "3.png", "4.png", "cover.png"])
        self.assertEqual(self.names(self.follow()[1]), ["1.png", "3.png", "4.png", "cover.png"])
        self.assertIn("There is no there.png", self.problem(self.follow, {"pictures": {"there.png": True}}))

    def test_a_damaged_file_is_named_and_can_be_left_out(self):
        self.save("1.png", squares((320, 180)))
        whole = self.save("2 it's.jpg", squares((320, 180))).read_bytes()
        for broken in (whole[:len(whole)//2], b"", b"\xff\xd8\xff\xe0 nothing"):
            (self.photos/"2 it's.jpg").write_bytes(broken)
            said = self.problem(self.follow)
            self.assertIn("2 it's.jpg is damaged", said)
            self.assertFalse((self.folder/"films").exists())
        import shlex
        words = shlex.split(said[said.index("./run.sh"):])
        self.assertEqual(words[:4], ["./run.sh", "agent", "film", str(self.photos)])
        report, shots = self.follow(json.loads(words[5]))
        self.assertEqual(self.names(shots), ["1.png"])
        self.assertIn("as you asked", report["left_out"]["2 it's.jpg"])

    def test_a_png_with_one_wrong_byte_is_named(self):
        """It decodes without an error, into a slightly wrong picture. Only its checksum tells."""
        self.save("1.png", squares((320, 180)))
        file = self.save("2.png", squares((320, 180)))
        whole, right = file.read_bytes(), np.asarray(squares((320, 180)))

        def wrong(at):
            file.write_bytes(whole[:at]+bytes([whole[at] ^ 0x55])+whole[at+1:])
            try:
                with Image.open(file) as image:
                    return not np.array_equal(np.asarray(image.convert("RGB")), right)
            except (OSError, SyntaxError):
                return False                                           # most wrong bytes stop the decoder
        self.assertTrue(any(wrong(at) for at in range(whole.index(b"IDAT")+6, len(whole)-16)))
        self.assertIn("2.png is damaged", self.problem(self.follow))
        file.write_bytes(whole)
        self.assertEqual(self.names(self.follow()[1]), ["1.png", "2.png"])

    def test_folders_without_pictures(self):
        self.assertIn("Put PNG, JPEG or WebP", self.problem(self.film))
        (self.photos/"a.heic").write_bytes(b"x")
        self.assertIn("a.heic is a HEIC file", self.problem(self.film))
        self.assertFalse((self.folder/"films").exists())
        self.assertIn("There is no folder", self.problem(self.film, self.folder/"nowhere"))
        with patch.object(self.own, "MOST", 2):
            for n in range(3):
                self.save(f"{n}.png", squares((320, 180), (90+30*n, 90, 90)))
            self.assertIn("holds 3 pictures, and a film takes 2", self.problem(self.film))

    def test_strange_names(self):
        """They go into a list and never through a shell."""
        strange = ["-rf.png", "a\nb.png", "$(touch x);.png", "řeka „1“.png", "'\".png", "čaj.png", os.fsdecode(b"\xff\xfe.png")]
        for k, name in enumerate(strange):
            self.save(name, squares((320, 180), (80+20*k, 90, 100)))
        report, shots = self.follow()
        self.assertEqual(sorted(self.names(shots)), sorted(strange))
        self.assertEqual(len({s["name"] for s in shots}), len(strange))
        self.assertTrue(all(Path(s["scene"]).is_file() for s in shots))
        self.assertIn("Our-trip", str(report["change"])+self.own._told({"film": "Our-trip", "do": ""}, report)["change"])
        self.assertTrue(all(n.isprintable() for n in map(self.own.spoken, strange)))

    def test_what_a_person_should_know_is_said(self):
        self.save("1.png", squares((1920, 1080)).convert("RGBA"))
        self.assertEqual(self.follow()[0]["notes"], [])               # it has room for transparency and uses none
        self.save("2.webp", squares((1920, 1080)), save_all=True, append_images=[plain(RED, (1920, 1080))], lossless=True)
        for k, side in enumerate(("front", "left", "back")):
            self.save(f"{k+3} {side}.png", squares((1920, 1080), (80+40*k, 90, 100)))
        notes = " ".join(self.follow()[0]["notes"])
        self.assertIn("2.webp is an animation", notes)
        self.assertIn("one figure seen from several sides", notes)

    def test_the_same_film_goes_on(self):
        for k, name in enumerate(("1.png", "2.png", "4.png", "5.png")):
            self.save(name, squares((320, 180), (80+30*k, 90, 100)))
        _, shots = self.follow()
        _, shots = self.follow({"shots": {"2": {"seconds": 3, "camera": {"move": "into", "look": [.2, .3]}}, "5": None}})
        self.assertEqual((self.names(shots), shots[1]["seconds"]), (["1.png", "2.png", "4.png"], 3))
        mine = shots[1]
        report, again = self.follow()
        self.assertEqual((again, report["news"]), (shots, {}))
        self.assertIn("taken out", report["left_out"]["5.png"])

        self.save("3.png", squares((320, 180), (90, 140, 60)))       # one more, one other, one renamed, one gone
        self.save("4.png", squares((320, 180), (60, 60, 160)))
        (self.photos/"2.png").rename(self.photos/"6.png")
        (self.photos/"1.png").rename(self.folder/"away.png")
        report, shots = self.follow()
        self.assertEqual(self.names(shots), ["3.png", "4.png", "6.png"])
        self.assertEqual(report["news"], dict(added=["3.png"], renamed=[["2.png", "6.png"]], changed=["4.png"], gone=["1.png"]))
        self.assertEqual({k: v for k, v in shots[2].items() if k not in ("scene", "fade")}, {k: v for k, v in mine.items() if k not in ("scene", "fade")})
        self.assertEqual([bool(s.get("fade")) for s in shots][0], True)
        told = self.own._told({"film": "Our-trip", "do": "Look."}, report)["do"]
        for words in ("New and put in by name: 3.png", "2.png is now 6.png", "drawn again: 4.png", "No longer in the folder, so out of the film: 1.png"):
            self.assertIn(words, told)

        (self.folder/"away.png").rename(self.photos/"1.png")          # it comes back, and the one taken out does too when asked
        _, shots = self.follow({"pictures": {"5.png": True}})
        self.assertEqual(self.names(shots), ["1.png", "3.png", "4.png", "5.png", "6.png"])

    def test_a_mistake_changes_nothing(self):
        for k in (1, 2):
            self.save(f"{k}.png", squares((320, 180), (80+30*k, 90, 100)))
        _, shots = self.follow()
        file = self.folder/"films/Our-trip/film.json"
        before = file.read_bytes()
        for change in ({"shots": {"7": {"seconds": 3}}}, {"shots": {"1": {"camera": {"move": "push", "way": "left"}}}}, {"shots": {"1": {"seconds": -1}}},
                       {"shots": {"1": None, "2": None}}, {"shots": {"1": {"name": "2"}}}, {"pictures": {"1.png": 3}}):
            self.problem(self.follow, change)
            self.assertEqual(file.read_bytes(), before, change)
        self.assertIn("no shot 7. This film has 1, 2", self.problem(self.follow, {"shots": {"7": {"seconds": 3}}}))
        file.write_text("{")
        self.assertIn("is not JSON", self.problem(self.follow))
        self.assertEqual(file.read_text(), "{")

    def test_who_may_read_which_folder(self):
        self.save("1.png", squares((320, 180)))
        self.problem(self.studio.advance, str(self.photos), way="mcp")
        self.follow()
        self.assertIn("command line", self.problem(self.studio.advance, "Our-trip", way="mcp"))
        (self.photos/"lamp.py").write_text(BOX)                      # a film of one's own in a folder of one's own, as before
        self.assertIsNone(self.own.asked(self.studio, str(self.photos), None))


class Shots(Pictures):
    """Lists that somebody writes."""

    def write(self, shots, **more):
        home = self.folder/"films/mine"
        home.mkdir(parents=True, exist_ok=True)
        (home/"film.json").write_text(json.dumps({**SMALL, "sound": False, "shots": shots, **more}))
        return home

    def test_one_shot_changes_by_its_name_in_every_film(self):
        home = self.write([{"scene": "halo", "seconds": 1}, {"scene": "halo", "seconds": 2}, {"name": "end", "scene": "start", "titles": [{"text": "End"}]}])
        fix = lambda change: self.own._corrected(self.studio, json.loads((home/"film.json").read_text())["shots"], change)
        self.assertEqual(self.own.called(fix({})), ["halo", "halo 2", "end"])
        shots = fix({"halo": None, "end": {"titles": None, "seconds": 3}})
        self.assertEqual(shots, [{"name": "halo 2", "scene": "halo", "seconds": 2}, {"name": "end", "scene": "start", "seconds": 3}])
        with patch.object(self.studio.subprocess, "Popen", side_effect=InterruptedError):      # up to where it would be drawn
            with self.assertRaises(InterruptedError):
                self.studio.advance("mine", {"shots": {"halo 2": {"seconds": 1.5}}, "fade_out": .5})
        doc = json.loads((home/"film.json").read_text())
        self.assertEqual(([s["seconds"] for s in doc["shots"][:2]], doc["fade_out"]), ([1, 1.5], .5))
        self.assertIn("There is no shot stars. This film has halo, halo 2, end", self.problem(self.studio.advance, "mine", {"shots": {"stars": None}}))

    def test_another_move_starts_from_its_own_settings(self):
        shot = {"name": "a", "scene": "a.png", "camera": {"move": "drift", "way": "left", "amount": .5, "look": [.1, .2]}}
        after, = self.own._corrected(self.studio, [shot], {"a": {"camera": {"move": "pull"}}})
        self.assertEqual(after["camera"], {"move": "pull", "look": [.1, .2]})

    def test_fields_that_do_not_fit(self):
        self.save("a.png", squares((320, 180)))
        a = str(self.photos/"a.png")
        for shot, said in (({"scene": a, "look": {"exposure": 1}}, "does not take this"), ({"scene": a, "from": 1}, "does not take this"),
                           ({"scene": "halo", "camera": {"move": "push"}}, "Only a shot over a picture"),
                           ({"scene": a, "camera": {"move": "rise", "way": "left"}}, "A drift goes left"),
                           ({"scene": a, "fit": "whole", "camera": {"look": "top"}}, "looked at as a whole"), ({"scene": "b.png"}, "There is no b.png")):
            self.assertIn(said, self.problem(self.studio.Film, self.write([shot])))
        (self.photos/"a.png").write_bytes(b"nothing")
        self.assertIn("a.png is damaged", self.problem(self.studio.Film, self.write([{"scene": a}])))

    def test_chords_change_where_shots_begin(self):
        from studio import sound
        self.save("a.png", squares((320, 180)))
        a = str(self.photos/"a.png")
        for lengths in ((1,), (3, 4, 2.5), (30, .1, .1, 9), (.5,)*12):
            film = self.studio.Film(self.write([{"scene": a, "seconds": s} for s in lengths], sound={"harmony": "cuts", "sound_seed": 3}))
            parts = self.own.harmony(film)
            begins = {round(e[0], 2) for e in sound.notes(parts, film.seconds)}
            cuts = [s["start"]/film.fps for s in film.shots]
            if min(lengths) >= 1:
                self.assertTrue(all(min(abs(b-c) for b in begins) < .02 for c in cuts), (lengths, begins, cuts))
            self.assertLessEqual(max(np.diff(sorted({*begins, film.seconds}))), 6.6)
        blocks = np.concatenate(list(self.studio.track(film, [])))
        self.assertEqual(len(blocks), round(film.seconds*48000))
        self.assertGreater(np.abs(blocks).max(), .1)


class Drawn(Pictures):
    """Whole films, drawn, joined and watched."""

    def test_a_folder_of_all_sorts(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        self.save("1 wide.png", plain(RED, (640, 360)))
        self.save("2 tall.jpg", plain(GREEN, (180, 400)), quality=95)
        self.save("3 turned.jpg", plain(BLUE, (320, 180)).transpose(Image.Transpose.ROTATE_90), exif=exif, quality=95)
        self.save("4 tiny.webp", plain(SAND, (112, 64)), lossless=True)
        self.save("10 clear.png", Image.new("RGBA", (320, 180), (*PINK, 0)))
        (self.photos/"5 bad.png").write_bytes(b"\x89PNG\r\n\x1a\n and no more")
        state = lambda: {p.name: (sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) for p in self.photos.iterdir()}
        before, own = state(), self.photos.stat().st_mtime_ns
        self.assertIn("5 bad.png is damaged", self.problem(self.film))

        answer = self.film(change={**SMALL, "pictures": {"5 bad.png": False}})
        self.assertTrue(answer["ready"], answer)
        self.assertEqual((state(), self.photos.stat().st_mtime_ns), (before, own))
        shots = answer["shots"]
        self.assertEqual([s["name"] for s in shots], ["1 wide", "2 tall", "3 turned", "4 tiny", "10 clear"])
        import media
        about = media.info(answer["movie"])
        self.assertAlmostEqual(about["seconds"], answer["seconds"], places=2)
        self.assertAlmostEqual(answer["seconds"], shots[-1]["start"]+shots[-1]["seconds"], places=2)
        self.assertLess(abs(len(media.sound(answer["movie"]))/48000-about["seconds"]), .05)
        made = self.frames(answer["movie"])
        ground = [int(self.own.BACKGROUND[k:k+2], 16) for k in (1, 3, 5)]
        for shot, colour in zip(shots, (RED, GREEN, BLUE, SAND, ground)):
            image = made[round((shot["start"]+shot["seconds"]/2)*24)]
            self.assertLess(np.abs(image[50:58, 90:102]-colour).max(), 5, shot["name"])
            if shot["name"] not in ("2 tall", "3 turned"):            # these two stand upright on the background
                self.assertLess(np.abs(image-colour).max(), 6, shot["name"])
        self.assertLess(made[0].max(), 60)
        self.assertLess(made[-1].max(), 20)
        notes = " ".join(answer["pictures"]["notes"])
        for words in ("2 tall.jpg is shown whole", "4 tiny.webp is small, 112 x 64", "10 clear.png is see-through"):
            self.assertIn(words, notes)
        self.assertEqual([one["file"] for one in answer["pictures"]["left_out"]], ["5 bad.png"])

        pieces = lambda: {p.stem: p.stat().st_mtime_ns for p in (Path(answer["folder"])/"pieces").glob("*.mp4") if len(p.stem) == 20}
        old = pieces()
        self.assertIn("nothing", self.film()["drew"])
        other = self.film("Our-trip", {"shots": {"4 tiny": {"camera": {"move": "still"}}}})
        self.assertTrue(other["ready"], other)                        # and holding still is no mistake when it was asked for
        new = pieces()
        self.assertEqual(len(new.keys()-old.keys()), 1, "only the changed shot is drawn again")
        self.assertTrue(all(new[k] == old[k] for k in new.keys() & old.keys()))
        old = new
        self.save("3 turned.jpg", plain(PINK, (180, 320)), quality=95)
        self.assertIn("drawn again: 3 turned.jpg", self.film()["do"])
        new = pieces()
        self.assertEqual({k for k in new if new[k] != old.get(k)}, new.keys()-{k for k in old if new.get(k) == old[k]})
        self.assertIn(len([k for k in new if new[k] != old.get(k)]), (2, 3), "the shot and its blend")

    def test_a_picture_among_other_shots(self):
        """It blends with a scene, takes titles, and is as bright as it was."""
        self.save("a.png", plain(SAND))
        home = self.folder/"films/mine"
        home.mkdir(parents=True)
        (home/"box.py").write_text(BOX)
        (home/"film.json").write_text(json.dumps({**SMALL, "sound": False, "shots": [
            {"name": "box", "scene": "box.py", "seconds": .5, "look": {"quality": "standard"}},
            {"name": "photo", "scene": str(self.photos/"a.png"), "seconds": 1, "fade": .25, "camera": {"move": "push"}, "titles": [{"text": "SEA", "at": .5, "place": "center", "size": .2, "shade": 0}]}]}))
        answer = self.film("mine")
        made = self.frames(answer["movie"])
        self.assertEqual(len(made), 30)
        first = made[5]
        for k in range(6, 12):                                        # the box is still, so the mix can be worked out
            share = (k-5)/7
            self.assertLess(np.abs(made[k]-((1-share)*first+share*np.array(SAND))).mean(), 3, k)
        self.assertLess(np.abs(made[14]-SAND).max(), 5)
        self.assertGreater(np.abs(made[24]-SAND).max(), 40)


if __name__ == "__main__":
    unittest.main()
