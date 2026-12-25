"""A folder of pictures as a film, what is left out of it, how it keeps up with its folder, and one shot changed by its name.

Every picture is made here. Films are 192 x 108 and last a few seconds.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
from zlib import crc32

import numpy as np
from PIL import Image

import encode

SMALL = {"size": "192x108", "fps": 24, "sound": False}
RED, GREEN, BLUE, SAND, PINK = (190, 60, 50), (50, 160, 70), (60, 80, 180), (180, 150, 90), (200, 110, 170)


# The processes that a film starts look for their folders by themselves. Each is told in its first line, and tells its own.
PRELUDE = """
import studio.film, studio.places
from pathlib import Path
usual = studio.film.python
def python(call):
    command = usual(call)
    command[-1] = command[-1].replace("; from studio.film import ", "; exec(open({prelude!r}).read(), dict(CHILD=1)); from studio.film import ", 1)
    return command
if "CHILD" in globals():
    studio.film.FILMS, studio.places.HOME, studio.film.python = Path({films!r}), Path({places!r}), python
"""


def checks(colour, size=(320, 180), step=20):
    """Large soft squares, so that there is something to see and a middle colour to find again."""
    y, x = np.mgrid[:size[1], :size[0]]
    return Image.fromarray(np.uint8(np.clip(np.array(colour)+12*np.where((x//step+y//step) % 2, 1, -1)[..., None], 0, 255)))


class Bench(unittest.TestCase):
    def setUp(self):
        from studio import film, picture_film, place, places
        self.film, self.own, self.places = film, picture_film, places
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(place._ready.cache_clear)
        self.folder = Path(folder.name).resolve()
        self.photos = self.folder/"Our trip"
        self.photos.mkdir()
        encode.ffmpeg()                                # puts it on PATH, as main.py does
        prelude = self.folder/"prelude.py"
        prelude.write_text(PRELUDE.format(prelude=str(prelude), films=str(self.folder/"films"), places=str(self.folder/"places")))
        told = {}
        exec(prelude.read_text(), told)
        for change in (patch.object(film, "FILMS", self.folder/"films"), patch.object(places, "HOME", self.folder/"places"), patch.object(film, "python", told["python"]),
                       patch.dict(os.environ, {"ASHEN_ENCODER": "libx264"}), patch.dict(film.alive.__defaults__[0], clear=True)):
            change.start()
            self.addCleanup(change.stop)
        (self.folder/"places").mkdir()

    def save(self, name, image, **more):
        image.save(self.photos/name, **more)
        return self.photos/name

    def problem(self, call, *some, **more):
        from studio.schema import Problem
        with self.assertRaises(Problem) as caught:
            call(*some, **more)
        return str(caught.exception)

    def listed(self, name="Our-trip"):
        return json.loads((self.folder/"films"/name/"film.json").read_text())

    def run_(self, name=None, change=None, **more):
        return self.film.advance(str(name or self.photos), change, wait=240, **more)


class Folder(Bench):
    """What becomes of the files of a folder. Nothing is drawn, and no picture becomes a place."""

    def setUp(self):
        super().setUp()
        def made(folder, pictures):
            return {"title": folder.name, "shots": [{"name": p.stem, "scene": str(p), "seconds": 4.5, "camera": {"move": "push"}, **({} if i else {"fade": .6})} for i, p in enumerate(pictures)]}
        for name, value in (("from_pictures", made), ("awake", lambda files: None)):
            change = patch.object(self.film, name, value)
            change.start()
            self.addCleanup(change.stop)

    def follow(self):
        home, folder = self.own._belongs(self.film, str(self.photos))
        news = self.own.follow(self.film, home, folder)
        if not (home/"film.json").is_file():
            self.film.write(home/"film.json", self.film.from_pictures(home, self.film.pictures_in(folder)[0]))
        return news

    def names(self):
        return [Path(s["scene"]).name for s in self.listed()["shots"]]

    def test_numbers_are_read_as_numbers(self):
        for some in (["1.png", "2.png", "10.png"], ["001 a.png", "02 b.png", "3 c.png", "0010 d.png"], ["img9.png", "IMG10.png", "img11.png"], ["1²2.png", "12.png"]):
            self.assertEqual(sorted(reversed(some), key=self.own.in_order), some)

    def test_what_is_left_out_is_named_with_the_reason(self):
        for n in (1, 2, 10):
            self.save(f"{n}.png", checks(RED))
        self.save("3 contact sheet.png", checks(BLUE))
        self.save("cover.png", checks(BLUE))
        self.save("4.png", checks(GREEN, (400, 32)))
        self.save("1²2.png", checks(GREEN))
        (self.photos/"8.heic").write_bytes(b"x")
        (self.photos/"9.png").symlink_to(self.photos/"1.png")
        self.save(".hidden.png", checks(RED))
        (self.photos/"below.png").mkdir()
        (self.photos/"notes.txt").write_text("no picture")
        found, out = self.film.pictures_in(self.photos)
        self.assertEqual([p.name for p in found], ["1.png", "1²2.png", "2.png", "10.png"])
        for line, words in zip(out, (("3 contact", "overview"), ("4.png", "only 400 by 32"), ("8.heic", "a HEIC file"), ("9.png", "a link"), ("cover.png", "without a number")), strict=True):
            for word in words:
                self.assertIn(word, line)

    def test_a_folder_has_a_limit(self):
        for n in range(4):
            self.save(f"{n}.png", checks(RED))
        with patch.object(self.own, "MOST", 3):
            found, out = self.film.pictures_in(self.photos)
        self.assertEqual((len(found), out), (3, ["3.png is one too many. A film takes 3 pictures"]))
        with patch.object(self.own, "ENTRIES", 3), patch.object(Image, "open", side_effect=AssertionError("opened")):
            self.assertIn("more than 3 files", self.problem(self.film.pictures_in, self.photos))

    def test_a_png_with_one_wrong_byte_is_named(self):
        """It decodes without an error, into a slightly wrong picture. Only its checksum tells."""
        file = self.save("2 it's.png", checks(RED))
        data = file.read_bytes()
        right = np.asarray(checks(RED))
        def wrong(at):
            file.write_bytes(data[:at]+bytes([data[at] ^ 0x55])+data[at+1:])
            try:
                with Image.open(file) as image:
                    return not np.array_equal(np.asarray(image.convert("RGB")), right)
            except (OSError, SyntaxError):
                return False                                                    # most wrong bytes stop the decoder
        self.assertTrue(any(wrong(at) for at in range(data.index(b"IDAT")+6, len(data)-16)))
        self.assertIn("2 it's.png is damaged", self.problem(self.own.whole, file))
        file.write_bytes(data)
        self.assertEqual(self.own.whole(file), 320*180)

    def test_as_many_become_places_at_once_as_memory_holds(self):
        for n in range(3):
            self.save(f"{n}.png", checks(RED, (1920, 1080)))
        self.save("3.png", checks(RED, (2000, 2000)))
        self.save("4.jpg", checks(RED, (4000, 4000)))                           # which is kept at half its size
        groups = lambda room: [[p.name for p in some] for some in self.own.rounds(sorted(self.photos.iterdir()), room)]
        self.assertEqual(groups(2_700_000_000), [["0.png", "1.png"], ["2.png"], ["3.png"], ["4.jpg"]])
        self.assertEqual(groups(1), [["0.png"], ["1.png"], ["2.png"], ["3.png"], ["4.jpg"]])
        self.assertEqual(self.own.rounds([], 1), [])

    def test_a_folder_without_a_picture_to_use_stays_as_it_was(self):
        (self.photos/"a.heic").write_bytes(b"x")
        said = self.problem(self.run_)
        self.assertIn("no picture to use", said)
        self.assertIn("a.heic is a HEIC file", said)
        self.assertEqual([p.name for p in self.photos.iterdir()], ["a.heic"])

    def test_a_film_keeps_up_with_its_folder(self):
        for n in (2, 3, 5, 6):
            self.save(f"{n}.png", checks(RED))
        self.assertEqual((self.follow(), self.names()), ({"new": [], "gone": []}, ["2.png", "3.png", "5.png", "6.png"]))
        file = self.folder/"films/Our-trip/film.json"
        doc = self.listed()
        doc["shots"][1].update(seconds=2, camera={"move": "into"})               # one is changed and one taken out
        del doc["shots"][3]
        self.film.write(file, doc)
        before = file.read_bytes()
        self.assertEqual(self.follow(), {"new": [], "gone": []})
        self.assertEqual(file.read_bytes(), before)
        self.save("1.png", checks(BLUE))
        self.save("4.png", checks(BLUE))
        (self.photos/"5.png").unlink()
        self.assertEqual(self.follow(), {"new": ["1.png", "4.png"], "gone": ["5.png"]})
        self.assertEqual(self.names(), ["1.png", "2.png", "3.png", "4.png"])
        shots = self.listed()["shots"]
        self.assertEqual((shots[2]["seconds"], shots[2]["camera"]), (2, {"move": "into"}))
        self.assertEqual([bool(s.get("fade")) for s in shots], [True, False, False, False])
        for n in (1, 2, 3, 4, 6):
            (self.photos/f"{n}.png").unlink()
        self.assertIn("Put them back", self.problem(self.follow))
        self.assertEqual(list(self.photos.iterdir()), [])                       # and no film was begun among the pictures
        file.write_text("{")                                                    # it is never written over
        self.assertIn("is not JSON", self.problem(self.follow))
        self.assertEqual(file.read_text(), "{")

    def test_a_link_or_a_strange_note_among_films_does_no_harm(self):
        self.save("1.png", checks(RED))
        home = self.folder/"films/Our-trip"
        home.mkdir(parents=True)
        mine = self.folder/"mine.json"
        mine.write_text("[]")
        for name in ("film.json", "pictures.json", "pieces"):
            (home/name).symlink_to(mine)
            with self.subTest(name):
                self.assertIn("A link stands", self.problem(self.film.place, str(self.photos)))
            (home/name).unlink()
        self.assertEqual(mine.read_text(), "[]")
        for text in ("[]", "5", "{", '{"folder": 7, "pictures": 7}'):
            (home/"pictures.json").write_text(text)
            with self.subTest(text):
                self.assertEqual(self.own._belongs(self.film, "Our-trip"), (home, None))

    def test_two_folders_of_one_name_have_a_film_each(self):
        self.save("1.png", checks(RED))
        self.follow()
        other = self.folder/"more/Our trip"
        other.mkdir(parents=True)
        self.photos = other
        self.save("2.png", checks(BLUE))
        self.assertEqual(self.film.place(str(other)).name, "Our-trip-2")
        self.follow()
        self.assertEqual([Path(s["scene"]).name for q in ("Our-trip", "Our-trip-2") for s in self.listed(q)["shots"]], ["1.png", "2.png"])


class Places(Bench):
    def test_a_film_keeps_the_places_of_its_own_pictures(self):
        """Whatever other picture of that name comes later: by bring, from a second folder, or in the file itself."""
        from studio import agent, figures
        from studio.opengl import OpenGLStudio
        change = patch.object(figures, "HOME", self.folder/"figures")
        change.start()
        self.addCleanup(change.stop)
        again = lambda file: (self.film.alive.__defaults__[0].clear(), self.film.alive(file))[1]     # as a new process asks
        seen = lambda name: Image.open(self.places.HOME/name/"picture.png").convert("RGB").getpixel((5, 5))
        mine = self.save("1.png", checks(RED))
        self.assertEqual(again(mine), "1")
        first, more = seen("1"), self.folder/"more"
        more.mkdir()
        checks(GREEN).save(more/"1.png")
        bring = lambda **q: agent.run("bring", dict(q, kind="place"), backend=OpenGLStudio(), local=True)["place"]
        self.assertEqual(bring(picture=str(more/"1.png"), set={"horizon": 77}), "1-2")
        self.assertEqual((again(mine), seen("1"), again(more/"1.png")), ("1", first, "1-2"))         # a film takes what was put right by hand
        self.assertEqual(json.loads((self.places.HOME/"1-2/reading.json").read_text())["horizon"], 77)
        mine.write_bytes(self.save("other.png", checks(BLUE)).read_bytes())                          # the picture in the folder changed
        self.assertEqual((again(mine), seen("1"), again(more/"1.png")), ("1-3", first, "1-2"))

    def test_two_pictures_called_alike_do_not_become_places_at_once(self):
        self.save("1.png", checks(RED))
        self.save("1.webp", checks(RED), lossless=True)
        self.save("2.png", checks(RED))
        self.assertEqual([[p.name for p in some] for some in self.own.rounds(sorted(self.photos.iterdir()), 1 << 40)], [["1.png"], ["1.webp", "2.png"]])


class ByName(Bench):
    """One shot of a film changed by the name that the answers show."""

    def test_two_shots_of_one_scene_are_told_apart(self):
        doc = {"shots": [{"scene": "halo", "seconds": 1}, {"scene": "halo", "seconds": 2}, {"name": "end", "scene": "start"}]}
        self.assertEqual(self.own.called(doc["shots"]), ["halo", "halo 2", "end"])
        self.assertEqual(self.film.by_name(doc, {"halo 2": {"seconds": 3}, "halo": None}), [{"name": "halo 2", "scene": "halo", "seconds": 3}, {"name": "end", "scene": "start"}])
        self.assertEqual([s["seconds"] for s in self.film.by_name(doc, {"halo": {"seconds": 5}})[:2]], [5, 2])
        odd = {"shots": [{"scene": "a(1).json"}, {"scene": "a(1).json"}, {"scene": "halo"}]}      # a name that a list may not hold
        self.assertEqual(self.film.by_name(odd, {"halo": {"seconds": 2}}), [*odd["shots"][:2], {"scene": "halo", "seconds": 2}])
        self.assertIn("halo, halo 2, end", self.problem(self.film.by_name, doc, {"stars": None}))

    def test_a_move_stays_when_something_is_added_to_it(self):
        doc = {"shots": [{"name": "a", "scene": "a.png", "camera": "orbit"}, {"name": "b", "scene": "b.png", "camera": "rise"}]}
        self.assertEqual([s["camera"] for s in self.film.by_name(doc, {"a": {"camera": {"close": .4}}})], [{"move": "orbit", "close": .4}, "rise"])

    def test_a_client_names_no_files_outside_its_film(self):
        """Over MCP. Neither a folder nor a picture elsewhere, nor a link to one, and nothing of it is opened."""
        from studio import agent
        from studio.opengl import OpenGLStudio
        self.save("1.png", checks(RED))
        call = lambda **q: agent.tool_result("ashen_film", dict(q, wait=0), backend=OpenGLStudio())
        home = self.folder/"films/mine"
        home.mkdir(parents=True)
        (home/"link.png").symlink_to(self.photos/"1.png")
        with patch.object(Image, "open", side_effect=AssertionError("opened")), patch.object(self.film.subprocess, "Popen", side_effect=AssertionError("started")):
            for q in ({"film": str(self.photos)}, {"film": "mine", "set": {"shots": [{"scene": str(self.photos/"1.png")}]}}, {"film": "mine", "set": {"shots": [{"scene": "link.png"}]}},
                      {"film": "mine", "set": {"shots": [{"scene": "../../Our trip/1.png"}]}}):
                reply = call(**q)
                with self.subTest(str(q)):
                    self.assertTrue(reply["isError"])
                    self.assertRegex(reply["content"][0]["text"], "command line|Name the film with letters")
        self.assertFalse((self.folder/"films/Our-trip").exists())


class Whole(Bench):
    """A film from a folder, drawn, joined and watched."""

    def test_a_folder_becomes_a_film_and_one_shot_is_corrected(self):
        exif = Image.Exif()
        exif[0x0112] = 6                               # the camera was held on its side
        self.save("1 wide.png", checks(RED))
        self.save("2 turned.jpg", checks(GREEN).transpose(Image.Transpose.ROTATE_90), exif=exif, quality=95)
        self.save("10 last.webp", checks(BLUE), lossless=True)
        (self.photos/"3 link.png").symlink_to(self.photos/"1 wide.png")
        state = lambda: {p.name: (sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) for p in self.photos.iterdir()}
        before = state()
        change = {**SMALL, "fade_out": 0, "shots": {"1 wide": {"seconds": 1, "fade": 0}, "2": {"seconds": 1, "titles": [{"text": "SEA", "at": .5, "place": "center", "size": .2, "shade": 0}]}, "10 last": {"seconds": 1, "fade": .25}}}
        answer = self.run_(change=change)
        self.assertTrue(answer["ready"], answer["do"])
        self.assertEqual(state(), before)
        self.assertEqual([s["name"] for s in answer["shots"]], ["1 wide", "2 turned", "10 last"])
        self.assertEqual(answer["left_out"], ["3 link.png is a link. Put the picture itself in the folder"])
        import media
        made = [f.astype(float) for f in media.frames(answer["movie"], 192, 108)]
        self.assertEqual(len(made), 66)                                         # three seconds less one blend
        middle = lambda k: made[k][30:78, 60:132].mean((0, 1))
        for k, colour in ((12, RED), (28, GREEN), (60, BLUE)):
            self.assertLess(np.abs(middle(k)-colour).max(), 14, (k, middle(k)))
        self.assertGreater(np.abs(made[44][30:78, 60:132]-GREEN).max(), 60)     # the caption
        self.assertGreater(middle(45)[2]-middle(28)[2], 20)                     # and the blend into the last one
        self.assertGreater(middle(45)[1]-middle(60)[1], 10)

        pieces = lambda: {p.stem: p.stat().st_mtime_ns for p in (Path(answer["folder"])/"pieces").glob("*.mp4") if len(p.stem) == 20}
        old = pieces()
        self.assertIn("nothing", self.run_()["drew"])
        again = self.run_("Our-trip", {"shots": {"1 wide": {"camera": {"move": "pull", "close": .3}}}})
        self.assertTrue(again["drew"].startswith("1 of"), again["drew"])
        new = pieces()
        self.assertEqual(len(new.keys()-old.keys()), 1)
        self.assertTrue(all(new[k] == old[k] for k in new.keys() & old.keys()))

    def test_a_damaged_or_huge_picture_stops_it_by_name(self):
        whole = self.save("2 it's.jpg", checks(RED)).read_bytes()
        self.save("1.png", checks(RED))
        head = b"\x89PNG\r\n\x1a\n"+struct.pack(">I4sIIBBBBB", 13, b"IHDR", 9000, 9000, 8, 2, 0, 0, 0)
        for name, data, words in (("2 it's.jpg", whole[:len(whole)//2], "is not a picture"), ("3.png", head+struct.pack(">I", crc32(head[12:]))+b"\0\0\1\0IDAT", "3.png has 9,000 by 9,000 pixels, too many to open. Save it smaller")):
            (self.photos/name).write_bytes(data)
            with self.subTest(words):
                self.assertIn(words, self.problem(self.run_))
                self.assertFalse((self.folder/"films/Our-trip/film.json").exists())
            (self.photos/name).unlink()


if __name__ == "__main__":
    unittest.main()
