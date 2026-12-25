"""Focus that follows who speaks: whom the lens rests on, how wide it opens, and what the picture shows of it.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from test_encode import Fresh

ROOT = Path(__file__).resolve().parents[2]
SIZE = 192, 108


def words(*spans):
    """Mouth keys for speech from a to b."""
    keys = [{"at": 0, "sound": "rest"}]
    for a, b in spans:
        keys += [{"at": round(float(t), 3), "sound": "AEOM"[k % 4]} for k, t in enumerate(np.arange(a+.08, b-.05, .2))]
        keys.append({"at": b, "sound": "rest"})
    return [k for k, after in zip(keys, [*keys[1:], None]) if after is None or after["at"] > k["at"]]


def person(at, speech=(), **more):
    return {"shape": "person", "material": "cloth", "seed": 5, "position": at,
            "person": {"skin": "#c08a6a", "hair": "#181412", **({"speech": words(*speech)} if speech else {}), **more}}


def scene(duration=5, **changes):
    """Ann stands near on the left and speaks from .6 to 1.8. Bob is far on the right and speaks from 2.4 to 4."""
    data = {"version": "1", "duration": duration,
            "camera": {"eye": [0, -2.6, 1.6], "target": [0, 0, 1.56], "fov": 26, "subject": "auto"},
            "light": {"direction": [-.4, -.8, .6], "power": 2.4, "ambient": .6},
            "materials": {"cloth": {"color": "#8a4a38"}, "wall": {"color": "#d5d9de"}},
            "objects": {"ann": person([-.34, -1, 0], [(.6, 1.8)]), "bob": person([.6, 1.4, 0], [(2.4, 4)]),
                        "wall": {"shape": "box", "material": "wall", "position": [0, 5, 0], "scale": [12, .1, 5]}}}
    data.update(changes)
    return data


def without(data, *view):
    data = deepcopy(data)
    for name in view or ("camera",):
        (data["camera"] if name == "camera" else data["views"][name]).pop("subject")
    return data


def planned(data, size=SIZE, action="preview", **args):
    """The shot, plan and settings that the Studio draws a scene with. Nothing is drawn."""
    from studio import focus
    from studio.opengl import OpenGLStudio
    from studio.scene import Shot
    studio, args = OpenGLStudio(), {"shutter": 0, **args}
    studio.shot = Shot(focus.asked(data, args["subject"])) if "subject" in args else Shot(data)
    studio.given, options = args, dict(args)
    if studio.shot.has_focus:
        options.setdefault("aperture", 6)
    return studio.shot, *studio.resolve(options, action, "draft", *size, 1, 24)


def draw(data, *times, **args):
    from studio.render import Drawing
    shot, plan, settings = planned(data, **args)
    with Drawing(shot, plan, settings, SIZE, "draft", action="preview") as drawing:
        return [drawing(t)() for t in times]


def lens(shot, time):
    seen, camera = shot.frame(time)
    return seen.focus_m, seen.aperture_mm, camera.fov


class Pictures(unittest.TestCase):
    """The only stills of this file, drawn once: while ann speaks, while the lens moves and while bob speaks."""
    TIMES = {"ann": 1.3, "move": 2.2, "bob": 3.2}

    @classmethod
    def setUpClass(cls):
        cls.data, few = scene(), dict(subframes=8)
        cls.auto = dict(zip(cls.TIMES, draw(cls.data, *cls.TIMES.values(), **few)))
        cls.clear = dict(zip(("ann", "bob"), draw(without(cls.data), cls.TIMES["ann"], cls.TIMES["bob"], **few)))
        cls.shot = planned(cls.data, **few)[0]
        cls.metres, cls.opening, _ = lens(cls.shot, cls.TIMES["move"])
        cls.hand, = draw(without(cls.data), cls.TIMES["move"], aperture=cls.opening, focus=cls.metres, **few)

    def sharpness(self, image, name, time):
        """How much neighbouring pixels differ around a face."""
        seen, camera = self.shot.plain(time)
        eyes, matrix = seen.objects[list(self.shot.meshes).index(name)].joints["eyes"], camera.matrix(SIZE[0]/SIZE[1])
        (x, y, _, w), (_, top, _, far) = (matrix @ [*p, 1] for p in (eyes, eyes+[0, 0, .12]))
        x, y, r = round((x/w*.5+.5)*SIZE[0]), round((.5-y/w*.5)*SIZE[1]), max(5, round((top/far-y/w)*.5*SIZE[1]))
        grey = image[max(0, y-r):y+r, max(0, x-r):x+r].astype(float) @ [.2126, .7152, .0722]
        return float((np.diff(grey, axis=0)**2).mean()+(np.diff(grey, axis=1)**2).mean())

    def test_the_face_that_speaks_is_the_sharp_one(self):
        share = {(who, when): self.sharpness(self.auto[when], who, self.TIMES[when])/self.sharpness(self.clear[when], who, self.TIMES[when])
                 for who in ("ann", "bob") for when in ("ann", "bob")}
        for who, other in (("ann", "bob"), ("bob", "ann")):
            self.assertGreater(share[who, who], .75, share)
            self.assertLess(share[who, other], .8*share[who, who], share)

    def test_automatic_is_the_same_picture_as_by_hand(self):
        """In the middle of a move, with the opening and the distance that the plan came to."""
        self.assertTrue(1.7 < self.metres < 3.9, self.metres)
        np.testing.assert_array_equal(self.auto["move"], self.hand)


class Asking(unittest.TestCase):
    def test_nothing_changes_for_who_does_not_ask(self):
        """The renderer gets the same settings and the same scene."""
        shot, plan, settings = planned(without(scene()))
        self.assertIsNone(shot.follow)
        self.assertFalse(hasattr(shot.frame(1)[0], "aperture_mm"))
        self.assertEqual((settings["subframes"], settings["aperture"], settings["focus"], "lens" in plan), (4, 0, None, False))
        still = scene()  # auto with nobody there
        still["objects"] = {"wall": still["objects"]["wall"]}
        for quality in ("film", "standard"):
            shot, plan, settings = planned(still, quality=quality)
            self.assertEqual(settings, planned(without(still), quality=quality)[2])
            self.assertFalse(hasattr(shot.frame(1)[0], "aperture_mm"))
            self.assertIn("changes nothing", plan["lens"]["note"])

    def test_everything_sharp(self):
        """Said on the command line, also over a distance of the scene."""
        data = without(scene())
        plain = planned(data)[2]
        self.assertEqual(planned(data, subject="everything")[2], plain)
        data["camera"]["focus"] = 1.6
        self.assertEqual(planned(data)[2]["aperture"], 6)
        shot, _, settings = planned(data, subject="everything")
        self.assertEqual((settings, lens(shot, 1)[1]), (plain, 0))

    def test_who_has_left_the_picture_is_not_followed(self):
        """Bob still speaks, but beside the picture."""
        data = scene()
        data["objects"]["bob"]["position"] = [6, 1.4, 0]
        shot, plan, _ = planned(data)
        self.assertEqual([r["on"] for r in plan["lens"]["rests"]], ["ann"])
        self.assertAlmostEqual(lens(shot, 3.2)[0], 1.6, delta=.15)

    def test_both_sides_of_a_cut_are_as_alone(self):
        """Every sample of an open shutter, in whatever order the frames are asked for."""
        data = scene(views={"other": {"eye": [1.2, -1.4, 1.62], "target": [.55, 1.4, 1.56], "fov": 24, "subject": "auto"}},
                     cuts=[{"at": 2.2, "view": "other"}])
        shot, plan, _ = planned(data, action="render", shutter=180)
        times = [2.2-1/24, float(np.nextafter(2.2, 0)), 2.2, 2.2+1/96, 2.2+1/24]
        row, back = [lens(shot, t) for t in times], [lens(planned(data)[0], t) for t in times[::-1]][::-1]
        self.assertEqual(row, back)
        self.assertEqual([(r["at"], r["on"]) for r in plan["lens"]["rests"]][-1], (2.2, "bob"))
        after = [metres for metres, _, _ in row[2:]]
        self.assertLess(max(after)-min(after), .01)  # at rest from the first frame on


class Lens(unittest.TestCase):
    def shot(self, data):
        from studio.scene import Shot
        return Shot(data)

    def test_no_jump_and_there_with_the_words(self):
        shot = self.shot(scene())
        times = np.arange(1.8, 2.7, 1/30)
        seen = [shot.frame(t)[0] for t in times]
        far = np.array([1/s.focus_m for s in seen])
        whole = abs(far[-1]-far[0])
        self.assertGreater(whole, .3)
        self.assertLess(np.abs(np.diff(far)).max(), .2*whole)
        self.assertLess(np.diff(far).max(), .01*whole)  # one way, without hunting
        opened = np.array([s.aperture_mm for s in seen])
        self.assertLess(np.abs(np.diff(opened)).max(), .25*opened.max())
        there = times[np.abs(far-far[-1]) < .02*whole][0]
        self.assertLess(abs(there-2.4), .15)

    def test_a_fixed_name_stays(self):
        data = scene()
        data["camera"]["subject"] = "ann.left_hand"
        data["tracks"] = {"objects.ann.position": [[0, [-.34, -1, 0]], [5, [-.34, -.2, 0]]]}
        shot = self.shot(data)
        for time in (.2, 3.2, 4.9):  # while bob speaks and while ann moves away
            seen, camera = shot.frame(time)
            hand = seen.objects[list(shot.meshes).index("ann")].joints["left_palm"]
            way = np.subtract(camera.target, camera.eye)
            self.assertAlmostEqual(seen.focus_m, float((hand-camera.eye) @ way/np.linalg.norm(way)), 4)
        self.assertEqual(seen.in_focus["ann"]["part"], "left_hand")

    def test_someone_who_acts_and_otherwise_whom_the_camera_likes(self):
        data = scene()
        for name in ("ann", "bob"):
            del data["objects"][name]["person"]["speech"]
        first = self.shot(data).follow.plan(0)
        self.assertEqual(len(first), 1)
        other = {"ann": "bob", "bob": "ann"}[first[0].who]
        data["tracks"] = {f"objects.{other}.person.right_wrist": [[0, [.1, -.2, -.5]], [2, [.1, -.2, -.5]], [2.4, [.3, -.4, .4]], [2.8, [-.1, -.4, .4]],
                                                                 [3.2, [.3, -.4, .4]], [3.6, [-.1, -.4, .4]], [4, [.3, -.4, .4]]]}
        moved = self.shot(data).follow.plan(0)
        self.assertEqual([r.who for r in moved][:2], [first[0].who, other])
        self.assertTrue(1.9 < moved[1].there < 2.9, moved)

    def test_nobody_in_the_picture(self):
        data = scene()
        data["camera"].update(target=[0, -8, 1.6])
        seen, _ = self.shot(data).frame(1)
        self.assertEqual(seen.aperture_mm, 0)

    def test_the_background_is_as_soft_close_up_as_from_afar(self):
        """Also in a model a tenth as large. A distant object is blurred by the same share of the picture height."""
        def softness(away, fov, scale=1):
            data = scene()
            data["objects"] = {"doll": {"shape": "sphere", "material": "cloth", "position": [0, 0, 0], "scale": [.02*scale]*3}}
            data["camera"] = {"eye": [0, -away*scale, 0], "target": [0, 0, 0], "fov": fov, "subject": "doll"}
            seen, camera = self.shot(data).frame(0)
            return seen.aperture_mm/1000/seen.focus_m/(2*np.tan(np.radians(camera.fov)/2))
        found = [softness(*a) for a in ((1, 30), (12, 30), (4, 60), (1, 30, .1), (12, 30, 20))]
        self.assertLess(max(found)/min(found), 1.1)
        self.assertTrue(.01 < found[0] < .03, found)

    def test_names_that_are_not_there(self):
        from studio.schema import Problem
        for subject, words in (("carl", "ann, bob"), ("ann.tail", "ann.left_hand"), ("wall.door", "whole object")):
            data = scene()
            data["camera"]["subject"] = subject
            with self.assertRaises(Problem) as caught:
                self.shot(data)
            self.assertEqual(caught.exception.path, "$.camera.subject")
            self.assertIn(words, str(caught.exception))

    def test_other_renderers_say_that_they_cannot(self):
        """The Mac and Warp use the class below the one of Linux."""
        from studio.schema import Problem
        from studio.scene import Shot
        with self.assertRaisesRegex(Problem, "cannot focus on a subject"):
            Shot.__mro__[1](scene())
        Shot.__mro__[1](without(scene()))

    def test_keys_win(self):
        data = scene(tracks={"camera.focus": [[0, 1.5], [5, 4]]})
        shot = self.shot(data)
        self.assertAlmostEqual(shot.frame(2.5)[0].focus_m, 2.75)
        self.assertIn("keys, which wins", shot.follow.report()["note"])
        from studio.focus import asked
        kept = asked(data, "auto")
        self.assertEqual((kept["camera"]["subject"], "camera.focus" in kept["tracks"]), ("auto", True))
        self.assertNotIn("camera.focus", asked(data, "bob")["tracks"])  # a name on the command line is meant


class Choice(unittest.TestCase):
    """Whom the lens rests on, for people who stand still in the picture. Ann is a little better placed."""

    def rests(self, *said, until=10., gone=()):
        from studio import focus
        people = ["ann", "bob"]
        data = {"objects": {p: person([0, 0, 0], [(a, b) for a, b, who in said if who == p]) for p in people}}
        seen = object.__new__(focus.Seen)
        seen.lo, seen.step = 0, until
        seen.inside = {p: [p not in gone]*2 for p in people}
        seen.busy, seen.favour = {p: [False]*2 for p in people}, {"ann": [.1]*2, "bob": [0]*2}
        return focus.rests(focus.lines(data), seen, people, 0., until)

    def who(self, *said, **more):
        return [r.who for r in self.rests(*said, **more)]

    def test_a_breath_is_no_pause_and_a_word_no_reason(self):
        # Two halves of a line with a breath between them are one, which is long enough to look at bob.
        self.assertEqual(self.who((1, 4.3, "ann"), (4.5, 5, "bob"), (5.2, 5.7, "bob")), ["ann", "bob"])
        self.assertEqual(self.who((1, 3, "ann"), (3.1, 3.5, "bob"), (3.6, 6, "ann")), ["ann"])
        self.assertEqual(self.who((4, 4.5, "bob")), ["ann", "bob"])  # alone, one word is worth it

    def test_back_and_forth_leaves_time_to_look(self):
        found = self.rests(*((k*.9, k*.9+.8, ("ann", "bob")[k % 2]) for k in range(11)))
        self.assertGreater(len(found), 2)
        for one, after in zip(found, found[1:]):
            self.assertGreater(after.start-one.there, .85)

    def test_no_move_into_a_cut(self):
        self.assertEqual(self.who((.5, 4, "ann"), (9.5, 14, "bob")), ["ann"])
        self.assertEqual(self.who((.5, 4, "ann"), (8.5, 14, "bob")), ["ann", "bob"])

    def test_two_at_once(self):
        self.assertEqual(self.who((1, 5, "ann"), (1, 5, "bob")), ["ann"])
        self.assertEqual(self.who((.5, 5, "bob"), (3, 8, "ann")), ["bob", "ann"])
        self.assertGreater(self.rests((.5, 5, "bob"), (3, 8, "ann"))[1].there, 4.9)

    def test_only_who_is_there(self):
        self.assertEqual(self.who((1, 5, "bob"), gone=("bob",)), ["ann"])
        self.assertEqual(self.who((1, 5, "bob"), gone=("ann", "bob")), [None])


class Commands(Fresh):
    def test_inspect_plan_and_receipt(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        told = agent.run("inspect", {"scene": scene(), "at": 3.2}, backend=OpenGLStudio())
        self.assertAlmostEqual(told["focus_m"], 4, delta=.15)
        self.assertEqual(told["framing"]["bob"]["focus"]["subject"], "auto")
        self.assertNotIn("focus", told["framing"]["ann"])
        render = lambda **more: agent.run("render", {"scene": scene(), "dry_run": True, **more}, backend=OpenGLStudio())["plan"]
        plan = render()
        self.assertGreater(plan["subframes"], 8)
        self.assertIn("instead of 4", plan["lens"]["subframes"])
        self.assertEqual(plan["scene_samples"], plan["frames"]*plan["subframes"])
        kept = render(subframes=6)
        self.assertEqual(kept["subframes"], 6)
        self.assertIn("6 as asked", kept["lens"]["subframes"])
        self.assertEqual(render(aperture=12)["aperture"], 12)
        self.assertEqual(render(aperture=0)["aperture"], 0)
        self.assertEqual(render(focus=2)["focus"], 2)
        self.assertEqual(render(subject="bob")["lens"]["rests"], [{"at": 0, "on": "bob"}])

    def test_the_command_line(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        out = StringIO()
        with patch("sys.stdout", out), redirect_stderr(StringIO()):
            status = agent.main(["preview", str(ROOT/"examples/two-voices.json"), "--subject", "miller", "--dry-run"], backend=OpenGLStudio())
            wrong = agent.main(["preview", str(ROOT/"examples/two-voices.json"), "--subject", "smith", "--dry-run"], backend=OpenGLStudio())
        first, second = map(json.loads, out.getvalue().splitlines())
        self.assertEqual((status, wrong), (0, 1))
        self.assertEqual(first["plan"]["lens"]["subject"], "miller")
        self.assertIn("baker", second["message"])

    def film(self, shots, **more):
        from studio import film
        folder = self.folder/"film"
        folder.mkdir(exist_ok=True)
        (folder/"film.json").write_text(json.dumps({"shots": shots, "size": "256x144", "fps": 24, "sound": False, **more}))
        with patch.dict("os.environ", ASHEN_ENCODER="libx264"):
            return film, film.Film(folder, True)

    def test_a_setting_for_a_whole_film(self):
        """The shot wins over the film, and a scene with a focus of its own over the film but not over its shot."""
        plain, own = without(scene()), without(scene())
        own["camera"]["focus"] = 2
        _, film = self.film([{"scene": plain}, {"scene": plain, "look": {"subject": "bob"}}, {"scene": own},
                             {"scene": own, "look": {"subject": "bob"}}], look={"subject": "auto"})
        cameras = [s["data"]["camera"] for s in film.shots]
        self.assertEqual([(c.get("subject"), c.get("focus")) for c in cameras], [("auto", None), ("bob", None), (None, 2), ("bob", None)])
        _, film = self.film([{"scene": plain}])
        self.assertEqual({k: v for k, v in film.draw(film.shots[0]).items() if k not in ("data", "look")},
                         {"kind": "scene", "from": 0, "seconds": 5})  # so its pieces keep their names
        from studio.schema import Problem
        with self.assertRaises(Problem) as caught:
            self.film([{"scene": plain, "look": {"subject": "carl"}}])
        self.assertIn("film.shots[0]", caught.exception.path)

    def test_a_shot_of_a_film_starts_on_the_right_face(self):
        """It begins at second 2.2 of its scene, when the lens is on its way from ann to bob. The film never shows ann."""
        item = {"scene": without(scene()), "from": 2.2, "seconds": .5}
        film, listed = self.film([item], look={"subject": "auto", "shutter": 0})
        draw, opened = listed.draw(listed.shots[0]), []
        with redirect_stderr(StringIO()):
            made = film._Drawn(draw, dict(size=[*SIZE], name="draft", fps=24, codec="h264", draws=[draw]), opened)
        try:
            seen, _ = made.draw.pose_at(2.2)
        finally:
            for one in opened:
                one.__exit__(None, None, None)
        self.assertEqual([r.who for r in made.draw.shot.follow.plan(2.2)], ["bob"])
        self.assertEqual(made.draw.plan["subframes"], 24)
        self.assertAlmostEqual(seen.focus_m, lens(planned(scene(), subject="bob")[0], 2.2)[0], 4)
        kept = self.film([item], look={"subject": "auto", "subframes": 6})[1]
        self.assertTrue(kept.draw(kept.shots[0])["counted"])


class Example(unittest.TestCase):
    def test_two_voices(self):
        from studio.scene import Shot
        shot = Shot(json.loads((ROOT/"examples/two-voices.json").read_text()))
        self.assertEqual([r.who for r in shot.follow.plan(0)], ["baker", "miller", "baker"])


if __name__ == "__main__":
    unittest.main()
