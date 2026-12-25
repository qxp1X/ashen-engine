"""Places on Linux: a picture cut into layers a camera flies through. What the Mac's helpers paint, what lives in a place,
and what a reading may not ask for. Every picture here is made by the test itself.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Timer
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
POST = [[130, 40], [190, 40], [190, 170], [130, 170]]


def view(eyes=False):
    """A yellow field under a striped blue sky, and a red post that stands in front, with eyes if it is asked."""
    y, x = np.mgrid[:200, :320]
    a = np.where((y < 110)[..., None], np.stack((60+0*y, 110+20*(y//12 % 2), 200+0*y), 2), np.stack((190+20*(x//16 % 2), 170+0*y, 60+0*y), 2)).astype("u1")
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    d.rectangle([130, 40, 189, 169], (200, 30, 30))
    for x in (138, 164) if eyes else ():
        d.ellipse([x, 65, x+18, 75], (240, 240, 240))
        d.ellipse([x+5, 66, x+13, 74], (20, 20, 20))
    return im


def named(im, name):
    """The name a picture gets as a place."""
    from studio import places
    with places.trial(im, name) as here:
        return here.name


class Bench(unittest.TestCase):
    def setUp(self):
        from studio import agent, bring, figures, place, places, render
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(place._ready.cache_clear)
        self.folder = Path(folder.name)
        for module, name, value in ((render, "TAKES", self.folder), (agent, "TAKES", self.folder), (agent, "STORE", self.folder/"scenes"), (bring, "STORE", self.folder/"built"),
                                    (figures, "HOME", self.folder/"figures"), (places, "HOME", self.folder/"places")):
            change = patch.object(module, name, value)
            change.start()
            self.addCleanup(change.stop)

    def run_(self, action, way="cli", **params):
        from studio import agent
        from studio.opengl import OpenGLStudio
        return agent.run(action, params, backend=OpenGLStudio(), way=way, local=way == "cli")

    def bring(self, eyes=False, **change):
        """The view as a place, with the post drawn round and the end of the field shown."""
        from studio import places
        view(eyes).save(self.folder/"view.png")
        self.run_("bring", picture=str(self.folder/"view.png"), kind="place", set={"horizon": 100, "floor": [[0, 110], [320, 110]], "post": {"outline": POST}, **change})
        with patch.object(places, "views", lambda name, place: Image.new("RGB", (8, 8))):
            return self.run_("bring", picture="view")

    def look(self, scene, at=0, **objects):
        scene = deepcopy(scene)
        scene["objects"]["place"].update(objects)
        file = self.run_("preview", scene=scene, at=at, size="320x180", quality="film", subframes=16)["file"]
        with Image.open(file) as im:
            return np.asarray(im.convert("RGB")).astype(int)


class Helpers(unittest.TestCase):
    """What is cut out of mac/metal/Picture.mm, and NumPy in its place."""

    def setUp(self):
        from studio import painting
        painting.touch.cache_clear()
        self.addCleanup(painting.touch.cache_clear)

    def holed(self):
        a = np.asarray(view(), "f4")/255
        hole = np.zeros(a.shape[:2], bool)
        hole[30:180, 125:195] = True
        return np.ascontiguousarray(np.dstack((a*~hole[..., None], 0*hole)), "f4"), np.ascontiguousarray(hole, "u1"), np.ascontiguousarray(~hole, "u1")

    def test_both_paint_what_was_hidden_with_what_is_round_it(self):
        from studio import painting
        hands = [painting.touch(), painting.Plain("")]
        for hand in hands:
            with self.subTest(type(hand).__name__):
                rgb, hole, known = self.holed()
                before = rgb.copy()
                hand.fill(rgb, hole, known)
                np.testing.assert_array_equal(rgb[..., :3][known > 0], before[..., :3][known > 0])
                sky, field = rgb[45:80, 150:170, :3].mean((0, 1)), rgb[150:175, 150:170, :3].mean((0, 1))
                self.assertGreater(sky[2]-sky[0], .3)
                self.assertGreater(field[0]-field[2], .3)
                self.assertTrue(np.isfinite(rgb).all() and rgb.min() >= 0 and rgb.max() <= 1)

    def test_both_pull_an_edge_as_tight(self):
        from studio import painting
        from scipy.ndimage import gaussian_filter
        light = gaussian_filter(np.asarray(view().convert("L"), "f4")/255, 2)
        a, b = light.copy(), light.copy()
        painting.touch().sharpen(a, 40, .8, 900.)
        painting.Plain("").sharpen(b, 40, .8, 900.)
        self.assertLess(np.abs(a-b).max(), 1e-4)
        steep = lambda q: np.abs(np.diff(q[:, 100:160], axis=1)).max()
        self.assertGreater(steep(a), 1.3*steep(light))

    def test_a_changed_file_of_the_mac_stops_with_words(self):
        """It is cut at exact marks. One that is not there, or a block too many, builds nothing, and NumPy takes over and says why."""
        from studio import painting
        text = painting.SOURCE.read_text()
        self.assertNotIn("^(", painting.cut())
        self.assertNotIn("Vision", painting.cut())
        with tempfile.TemporaryDirectory() as folder:
            for old, new in (("struct Dice {", "struct Dices {"), ("// ---- a first look", "// ---- a look"), ("^(int y0, int y1)", "^(int y0, int y2)"), ("n/8, 48", "n/8, 64")):
                file = Path(folder)/"Picture.mm"
                file.write_text(text.replace(old, new, 1))
                painting.touch.cache_clear()
                with self.subTest(old), patch.object(painting, "SOURCE", file):
                    with self.assertRaisesRegex(RuntimeError, "has changed since"):
                        painting.cut()
                    self.assertIn("has changed since", painting.touch().why)

    def test_without_a_compiler_it_says_what_is_missing(self):
        from studio import native, painting, place
        reading = {"horizon": 1}
        sharp = place.stamp(reading)
        painting.touch.cache_clear()
        with patch.object(native, "build", side_effect=RuntimeError(native.MISSING)):
            self.assertIn("apt install g++", place.missing())
            self.assertNotEqual(place.stamp(reading), sharp)                # so it is painted again once there is one


class Places(Bench):
    def test_from_a_picture_to_a_place_and_through_it(self):
        view().save(self.folder/"view.png")
        first = self.run_("bring", picture=str(self.folder/"view.png"), kind="place")
        self.assertEqual((first["place"], first["ready"], first["things"]), ("view", False, {}))
        self.assertIn("draw round each one", first["do"])
        last = self.bring()
        self.assertTrue(last["ready"], last["do"])
        self.assertEqual(set(last["things"]), {"post"})
        self.assertGreater(last["things"]["post"]["away"], .5)
        # Where it was taken it is the picture again, in its own light and with sharp edges.
        from studio import places
        made = places.load("view")
        scene = places.film("view", made, {"move": "still"}, 2)
        seen = self.look(scene)
        self.assertLess(np.abs(seen[60:120, 145:175]-(200, 30, 30)).max(), 45)
        self.assertGreater((seen[20:80, 20:90, 2]-seen[20:80, 20:90, 0]).min(), 60)
        self.assertGreater((seen[130:170, 20:90, 0]-seen[130:170, 20:90, 2]).min(), 60)
        # Without the post what was hidden behind it is sky and field.
        bare = self.look(scene, without=["post"])
        self.assertGreater((bare[60:75, 145:175, 2]-bare[60:75, 145:175, 0]).mean(), 60)
        self.assertGreater((bare[135:150, 145:175, 0]-bare[135:150, 145:175, 2]).mean(), 60)
        # From the side the post moves over what is behind it.
        side = self.look(places.film("view", made, {"move": "orbit"}, 2), 2)
        red = lambda a: np.argwhere((a[..., 0]-a[..., 2] > 100) & (a[..., 1] < 80))
        self.assertGreater(len(red(side)), 300)
        self.assertGreater(np.abs(side-seen).mean(), 3)

    def test_it_lives_and_holds_still(self):
        from studio import places
        self.bring(eyes=True, post={"outline": POST, "does": ["sway", "glow", "blink"], "by": 4, "eyes": [[[138, 70], [156, 70]], [[164, 70], [182, 70]]]}, water=[[0, 150], [120, 150], [120, 199], [0, 199]])
        scene = places.film("view", places.load("view"), {"move": "still"}, 4)
        a, b = self.look(scene, .2), self.look(scene, 1.7)
        self.assertGreater(np.abs(a-b)[40:150, 120:200].max(), 30)              # the post sways
        self.assertGreater(np.abs(a-b)[140:178, 5:110].max(), 5)                # and the water moves
        made = places.load("view")
        glows = [bright for t in (.2, .5, .9) for name, _, bright, _ in made.at(t) if name == "post"]
        self.assertGreater(np.ptp(glows), .01)
        still = self.look(scene, .2, life=0)
        np.testing.assert_array_equal(still, self.look(scene, 1.7, life=0))
        shut = self.look(scene, .1, life=0, blinks=[.02])                       # lids are drawn over the eyes and nowhere else
        self.assertGreater(np.abs(shut-still)[50:80, 125:180].max(), 40)
        self.assertLess(np.abs(shut-still)[110:].max(), 8)

    def two(self):
        """Two folders with a different picture of one name."""
        files = []
        for k, turn in enumerate((None, Image.Transpose.FLIP_LEFT_RIGHT)):
            (self.folder/f"trip{k}").mkdir()
            im = view()
            (im.transpose(turn) if turn is not None else im).crop((0, 0, 310, 200)).save(self.folder/f"trip{k}/view.png")
            files.append(str(self.folder/f"trip{k}/view.png"))
        return files

    def test_another_picture_of_the_same_name_gets_its_own_place(self):
        """What was put right by hand in the first one stays, and each name leads to its own."""
        from studio import places
        one, two = self.two()
        horizon = lambda name: json.loads((places.HOME/name/"reading.json").read_text())["horizon"]
        a = self.run_("bring", picture=one, kind="place", set={"horizon": 101, "post": {"outline": POST}})
        shown = (places.HOME/"view/picture.png").read_bytes()
        b = self.run_("bring", picture=two, kind="place", set={"horizon": 95})
        self.assertEqual((a["place"], b["place"], b["things"]), ("view", "view-2", {}))
        self.assertTrue(b["next"].startswith("./run.sh agent bring view-2"), b["next"])
        self.assertTrue(b["change"].startswith("./run.sh agent bring view-2 --set"), b["change"])
        self.assertEqual((horizon("view"), horizon("view-2"), (places.HOME/"view/picture.png").read_bytes()), (101, 95, shown))
        with patch.object(places, "views", lambda name, place: Image.new("RGB", (8, 8))):
            for picture, place, change, wanted in ((one, "view", {}, 101), (two, "view-2", {}, 95), (two, "view-2", {"horizon": 97}, 97), ("view-2", "view-2", {"horizon": 98}, 98), ("view", "view", {"horizon": 102}, 102)):
                with self.subTest(picture=picture, change=change):                 # the same picture again, and corrections by path and by name
                    seen = self.run_("bring", picture=picture, set=change)
                    self.assertEqual((seen["place"], seen["view"]["horizon"], horizon(place)), (place, wanted, wanted))
        self.assertEqual(list(json.loads((places.HOME/"view/reading.json").read_text())["things"]), ["post"])
        self.assertEqual(sorted(p.name for p in places.HOME.iterdir()), ["view", "view-2"])

    def test_a_place_from_before_sixteen_bits_were_read_is_named(self):
        """It is told when the dots say so. Of any other picture of that name nothing is said but that the name was taken."""
        from studio import places
        deep = np.asarray(view().convert("L")).astype("u2")*257
        deep[:4] = np.arange(320)                                               # the darkest are all that was ever kept
        file = self.folder/"scan.png"
        Image.fromarray(deep).save(file)
        (places.HOME/"scan").mkdir(parents=True)
        with Image.open(file) as im:
            im.convert("RGBA").convert("RGB").save(places.HOME/"scan/picture.png")
        with Image.open(places.HOME/"scan/picture.png") as im:
            self.assertEqual(im.getpixel((5, 100)), (255, 255, 255))
        (places.HOME/"scan/reading.json").write_text(json.dumps({"horizon": 101, "fov": 60, "eye": 1.6, "floor": [[0, 110], [320, 110]], "far": 60, "things": {"post": {"outline": POST}}}))
        was = (places.HOME/"scan/reading.json").read_bytes()
        seen = self.run_("bring", picture=str(file), kind="place")
        self.assertEqual((seen["place"], seen["older"], seen["things"]), ("scan-2", "./run.sh agent bring scan", {}))
        self.assertIn("The place scan holds just what Ashen once made of this picture", seen["do"])
        self.assertEqual((places.HOME/"scan/reading.json").read_bytes(), was)
        with patch.object(places, "views", lambda name, place: Image.new("RGB", (8, 8))):
            again = self.run_("bring", picture=str(file))                       # said once, when the place is made
            old = self.run_("bring", picture="scan")
        self.assertEqual((again["place"], "older" in again), ("scan-2", False))
        self.assertEqual((old["place"], old["view"]["horizon"], list(old["things"])), ("scan", 101, ["post"]))
        for name, im in (("grey", Image.fromarray(deep[::-1].copy())), ("colour", view())):
            with self.subTest(name):
                im.save(file)
                seen = self.run_("bring", picture=str(file), kind="place")
                self.assertNotIn("older", seen)
                self.assertIn("The name scan was taken, so this place is called "+seen["place"], seen["do"])
        view().save(self.folder/"alone.png")
        self.assertNotIn("taken", self.run_("bring", picture=str(self.folder/"alone.png"), kind="place")["do"])

    def test_a_picture_is_found_again_past_a_gap_and_beside_what_is_no_place(self):
        from studio import places
        ims = [view().rotate(k) for k in range(4)]
        self.assertEqual([named(im, "view") for im in ims], ["view", "view-2", "view-3", "view-4"])
        (places.HOME/"view-2").rename(self.folder/"away")
        (places.HOME/"view/picture.png").write_bytes(b"broken")
        self.assertEqual([named(im, "view") for im in (ims[2], ims[3], ims[1])], ["view-3", "view-4", "view-2"])
        self.assertEqual((places.HOME/"view/picture.png").read_bytes(), b"broken")
        with Image.open(places.SHIPPED/"citadel/picture.png") as im:             # its own picture, and another one of its name
            self.assertEqual((named(im.convert("RGB"), "citadel"), named(ims[0], "citadel")), ("citadel", "citadel-2"))
        self.assertIn("cathedral", json.loads((places.HOME/"citadel/reading.json").read_text())["things"])

    def test_a_picture_that_is_refused_leaves_nothing_and_takes_nothing(self):
        from studio import places
        from studio.schema import Problem
        kept = lambda: {str(p.relative_to(places.HOME)): p.read_bytes() for p in places.HOME.rglob("*") if p.is_file()}
        file = self.folder/"view.png"
        bring = lambda **q: self.run_("bring", picture=str(file), kind="place", **q)
        none, small, far = Image.new("RGB", (320, 200), "red"), view().crop((100, 20, 220, 60)), {"horizon": 100, "post": [[9000, 9000]]*4}
        for round_ in ("nothing there", "beside another place", "where a folder lies"):
            was = kept() if places.HOME.is_dir() else {}
            folders = sorted(places.HOME.iterdir()) if was else []
            for im, change, words in ((none, {}, "nothing to see"), (small, {}, "nothing to see"), (view().rotate(180), far, "in pixels of the picture")):
                with self.subTest(round_, words=words):
                    im.save(file)
                    with self.assertRaisesRegex(Problem, words):
                        bring(set=change)
                    self.assertEqual((kept(), sorted(places.HOME.iterdir()) if places.HOME.is_dir() else []), (was, folders))
            with self.subTest(round_, words="a film"), patch.object(places, "Place", side_effect=Problem("place", "no")):
                with self.assertRaises(Problem):
                    places.take(file)
                self.assertEqual((kept(), sorted(places.HOME.iterdir())), (was, folders))
            if round_ == "nothing there":
                self.bring()
            elif round_ == "beside another place":
                (places.HOME/"view-2").mkdir()
                (places.HOME/"view-2/notes.txt").write_text("mine")
        view().save(file)                                       # the place itself, with a change that is refused
        with self.assertRaises(Problem):
            bring(set=far)
        self.assertEqual(kept(), {**was, "view-2/notes.txt": b"mine"})
        view().rotate(180).save(file)                           # and the name is free for the picture once it is right
        self.assertEqual(bring(set={"horizon": 100})["place"], "view-2")

    def test_pictures_of_one_name_that_come_at_once_do_not_share_a_place(self):
        from concurrent.futures import ThreadPoolExecutor
        from time import sleep
        from studio import places
        own = places.own
        def slow(*q): name = own(*q); sleep(.05); return name
        with patch.object(places, "own", slow), ThreadPoolExecutor(4) as pool:
            names = list(pool.map(lambda k: named(view().rotate(k), "view"), range(4)))
        self.assertEqual(sorted(names), ["view", "view-2", "view-3", "view-4"])

    def other(self, call, stops):
        """Another process on the places of this test. Each time it is about to call one of `stops` it says so and waits until it is told to go on."""
        code = f"""if 1:
            import sys
            sys.path[:0] = {[str(ROOT/"linux"), str(ROOT/"linux/lib"), str(ROOT/"mac")]!r}
            from pathlib import Path
            from PIL import Image
            from studio import agent, places, render
            from studio.opengl import OpenGLStudio
            from studio.schema import Problem
            folder = Path({str(self.folder)!r})
            render.TAKES = agent.TAKES = folder
            agent.STORE, places.HOME, places.views = folder/"scenes", folder/"places", lambda name, place: Image.new("RGB", (8, 8))
            def stopping(name, usual):
                def stop(*q, **k):
                    print(name, flush=True)
                    if sys.stdin.readline() == "refuse\\n": raise Problem("place", "refused")
                    return usual(*q, **k)
                return stop
            for name in {stops!r}: setattr(places, name, stopping(name, getattr(places, name)))
            bring = lambda picture, **q: agent.run("bring", dict(picture=str(picture), **q), backend=OpenGLStudio(), local=True)
            {call}
            print("done", flush=True)
            """
        one = subprocess.Popen([sys.executable, "-B", "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (one.poll() is None and one.kill(), one.communicate()))
        late = Timer(60, one.kill)                                              # so that a lock that hangs ends the test
        late.start()
        self.addCleanup(late.cancel)
        return one

    def until(self, one, word):
        said = one.stdout.readline().strip()
        self.assertEqual(said, word, "" if said else one.stderr.read()[-1500:])

    def go(self, one, word="go"):
        one.stdin.write(word+"\n")
        one.stdin.flush()

    def finish(self, one, stop):
        """Let it go on to its end, however often it stops at `stop`."""
        self.go(one)
        while (said := one.stdout.readline().strip()) == stop:
            self.go(one)
        self.assertEqual(said, "done", "" if said else one.stderr.read()[-1500:])

    def read(self, name="view"):
        return json.loads((self.folder/"places"/name/"reading.json").read_text())

    def free(self):
        """Whether nobody holds the lock."""
        import fcntl
        lock = os.open(self.folder/"places", os.O_RDONLY)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        finally:
            os.close(lock)

    def test_a_film_does_not_write_over_what_was_put_right_meanwhile(self):
        view().save(self.folder/"view.png")
        film = self.other('places.take(folder/"view.png")', ["Place"])
        self.until(film, "Place")                                               # it found no reading and has made its own
        hand = self.other(f'bring(folder/"view.png", kind="place", set={{"horizon": 101, "post": {POST}}})', [])
        self.until(hand, "done")
        right = self.read()
        self.assertEqual((right["horizon"], list(right["things"])), (101, ["post"]))
        self.finish(film, "Place")
        self.assertEqual(self.read(), right)

    def test_two_corrections_at_once_both_stay(self):
        view().save(self.folder/"view.png")
        for name, a, b in (("a new picture", {"horizon": 101}, {"eye": 1.8, "post": POST}), ("a place", {"horizon": 103}, {"eye": 1.9, "sign": [[200, 50], [230, 50], [230, 90], [200, 90]]})):
            with self.subTest(name):
                both = [self.other(f'bring(folder/"view.png", kind="place", set={q})', ["Place"]) for q in (a, b)]
                for one in both:
                    self.until(one, "Place")                                    # each has read the place and made its change
                for one in both:
                    self.finish(one, "Place")
                seen = self.read()
                self.assertEqual((seen["horizon"], seen["eye"]), (a["horizon"], b["eye"]))
                self.assertIn(list(b)[1], seen["things"])
                self.assertIn("post", seen["things"])

    def test_a_correction_that_no_longer_fits_is_refused_and_takes_nothing(self):
        self.bring()
        late = self.other("""
            try: bring("view", set={"sign": {"outline": [[200, 50], [230, 50], [230, 90], [200, 90]], "on": "post"}})
            except Problem as exc: print("refused", flush=True)
            """, ["Place"])
        self.until(late, "Place")
        self.run_("bring", picture="view", set={"post": None})
        right = self.read()
        self.go(late)
        self.until(late, "Place")                                               # it is worked out again with what is there now
        self.go(late)
        self.until(late, "refused")
        self.assertEqual((self.read(), self.free()), (right, True))

    def test_a_process_that_is_killed_leaves_no_lock(self):
        self.bring()
        one = self.other('bring("view", set={"horizon": 101})', ["keep"])
        self.until(one, "keep")                                                 # it is about to write, with the lock in its hand
        self.assertFalse(self.free())
        one.kill()
        one.wait()
        self.assertTrue(self.free())
        self.until(self.other('bring("view", set={"horizon": 102})', []), "done")
        self.assertEqual(self.read()["horizon"], 102)

    def test_what_is_refused_takes_nothing_from_another_process(self):
        view().save(self.folder/"view.png")
        call = """
            try: bring(folder/"view.png", kind="place", set={"horizon": 101})
            except Problem as exc: print(exc, flush=True)
            """
        bad = self.other(call, ["Place"])
        self.until(bad, "Place")                                                # this one made the folder
        good = self.other(call, ["Place"])
        self.until(good, "Place")                                               # and this one found the picture in it
        self.go(bad, "refuse")
        self.assertIn("refused", bad.stdout.readline())
        self.until(bad, "done")
        self.finish(good, "Place")
        self.assertEqual((self.read()["horizon"], sorted(p.name for p in (self.folder/"places").iterdir())), (101, ["view"]))

    def test_light_runs_along_the_streaks_of_a_picture(self):
        """And nowhere else, and not where nothing lives. Only the program for these layers knows how."""
        from ashen_core import renderer
        from studio import places
        im = Image.new("RGB", (640, 400), (8, 10, 24))
        d = ImageDraw.Draw(im)
        for x in (80, 260, 440):
            d.line([(x, 380), (x+60, 250), (x+30, 150), (x+120, 20)], (120, 220, 255), 9, "curve")
        im.save(self.folder/"view.png")
        first = self.run_("bring", picture=str(self.folder/"view.png"), kind="place")
        self.assertEqual(first["view"]["flow"], {"strength": 1})                 # the engine saw them by itself
        self.assertIn("backdrop", first["view"])                                # and no floor
        scene = places.film("view", places.load("view"), {"move": "still"}, 4)
        a, b = self.look(scene, .2), self.look(scene, 1.4)
        moved, glow = np.abs(a-b).max(2), np.maximum(a, b).max(2)
        self.assertGreater(np.percentile(moved[glow > 150], 80), 25)
        self.assertLess(np.percentile(moved[glow < 45], 60), 6)                 # all that reaches there is bloom
        np.testing.assert_array_equal(self.look(scene, .2, life=0), self.look(scene, 1.4, life=0))
        parts = renderer.sections(renderer.SOURCE.read_bytes(), ("film", "screen"))
        text = lambda *own: renderer.stage_source(parts, "surface.frag", dict(ASHEN_LINEAR=1, ASHEN_FILM=1, ASHEN_SCREEN=0, ASHEN_PAINT=1), *own)
        self.assertNotIn("alongStreaks", text())
        self.assertIn("alongStreaks", text(renderer.LAYERS[" layer"]))

    def test_every_number_of_a_reading_is_looked_at(self):
        """Sent or kept. Each of these stops before a picture is painted."""
        from studio import place, places
        from studio.schema import Problem
        good = {"horizon": 100, "fov": 60, "eye": 1.6, "floor": [[0, 110], [320, 110]], "far": 60, "things": {"post": {"outline": POST}}}
        places.sane(good, (320, 200))
        nan, inf = float("nan"), float("inf")
        bad = [({"horizon": v}, "Use a number") for v in (1e9, nan, "x", None, True)]+[({"fov": 0}, "Use a number"), ({"far": inf}, "Use a number"), ({"eye": -1}, "Use a number"),
               ({"floor": []}, "points"), ({"floor": [[0, 1]]*101}, "points"), ({"floor": [[0, 1e9]]}, "points"), ({"ceiling": [[nan, 1]]}, "points"), ({"water": [[[0, 0], [1, 1]]]}, "points"),
               ({"water": [[[0, 0], [1, 1], [2, 0]]]*41}, "outlines"), ({"camera": {"move": "push", "seconds": 1e6}}, "Use a number"), ({"camera": {"strength": inf}}, "Use a number"), ({"camera": {"close": 2}}, "Use a number"),
               ({"backdrop": 0}, "Use a number"), ({"backdrop": nan}, "Use a number"), ({"flow": 5}, "false for none"), ({"flow": {"long": 0}}, "Use a number"), ({"flow": {"speed": inf}}, "Use a number"),
               ({"flow": {"only": [[[0, 0], [1, 1]]]}}, "points"), ({"flow": {"without": [POST]*41}}, "outlines"), ({"flow": {"from": [nan, 0]}}, "Give [[]x, y[]]"),
               ({"things": {f"t{k}": {"outline": POST} for k in range(25)}}, "24 things"), ({"things": {"../x": {"outline": POST}}}, "Name things")]
        for q in ({"outline": [[0, 0]]*501}, {"outline": [[1e30, 0], [1, 1], [2, 2]]}, {"outline": POST, "halo": 1e6}, {"outline": POST, "round": inf}, {"outline": POST, "by": 1e6}, {"outline": POST, "away": 0},
                  {"outline": POST, "ahead": nan}, {"outline": POST, "head": [1, 1, 0]}, {"outline": POST, "head": [1, 1, 1e9]}, {"outline": POST, "relief": [[[1, 1, 1e9]]]}, {"outline": POST, "relief": [[[1, 1, 5]]]*41},
                  {"outline": POST, "face": [0, 0, 0, 0]}, {"outline": POST, "joints": {"neck_1_joint": [inf, 0]}}, {"outline": POST, "eyes": [[[0, 0], [200, 0]]]}, {"outline": POST, "eyes": [[[0, 0], [20, 0], [10, 190]]]}, {"outline": POST, "loose": [[[0, 0]]]},
                  {"outline": POST, "foot": [[0, 0]]*101}, {"outline": POST, "does": ["explode"]}, {"outline": POST, "on": 5}, {"outline": POST, "wing": 1}, 7):
            bad.append(({"things": {"post": q}}, ""))
        for change, words in bad:
            with self.subTest(str(change)[:70]), self.assertRaisesRegex(Problem, words):
                places.sane({**deepcopy(good), **change}, (320, 200))
        # A reading that was kept is looked at too, before anything is built.
        here = places.HOME/"view"
        here.mkdir(parents=True)
        view().save(here/"picture.png")
        (here/"reading.json").write_text(json.dumps({**good, "far": 1e12}))
        with patch.object(place.Place, "__init__", side_effect=AssertionError("built")):
            for load in (lambda: places.load("view"), lambda: self.run_("bring", picture="view")):
                with self.assertRaisesRegex(Problem, "Use a number"):
                    load()

    def test_the_dots_of_a_lid_have_a_limit(self):
        """The skin round an eye is worked out as one table, so a large eye is refined less."""
        from studio import place
        self.assertEqual(place.refined(100, 210*90, 2.1), 2.2)
        for wide, tall in ((400, 200), (2, 200), (400, 2)):                     # the largest that sane() lets through in 2,000 dots
            area = int(wide*2.1+2)*int(tall+wide*1.21+2)
            with self.subTest(wide=wide, tall=tall):
                k = place.refined(wide, area, 2.1)
                self.assertGreaterEqual(k, 1)
                self.assertLessEqual(area*k*k, place.LID*1.001)

    def test_a_large_picture_is_brought_down_to_what_memory_holds(self):
        from studio import places
        self.assertLessEqual(places.MOST, 2000)
        with patch.object(places, "MOST", 160):
            view().save(self.folder/"view.png")
            self.run_("bring", picture=str(self.folder/"view.png"), kind="place")
        with Image.open(places.HOME/"view/picture.png") as im:
            self.assertEqual(im.size, (160, 100))


if __name__ == "__main__":
    unittest.main()
