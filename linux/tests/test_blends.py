"""Whole films, as they are drawn, encoded and joined: the frames where two shots meet.

While one shot blends into the next, one process has a renderer for each. A frame of a blend has to be the mix of the
two shots as they look when drawn alone, and a frame beside a cut has to show nothing of the other side.

Added 2026-12-24 by qxp1X, unofficial Linux work.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, call, patch

import numpy as np

import encode
from test_encode import Fresh
from test_media import limit

WIDTH, HEIGHT, FPS = 192, 108, 24
LIMIT = 240  # seconds for one film of 24 small frames. Two cores without a card need about ten
LEAST = .05  # share of the other shot that counts. Compression alone comes to .013
# Different in what their renderers hold: shader hook, lighting passes, subframes, glass, a lamp and a mirror.
FIRST = '''
DURATION = 1
GLSL_SURFACE = "rgb *= vec3(1, .5, .5);"

def build(s, t):
    s.camera((.5*t, -4, 1.2), (0, 0, .6), 40)
    s.add("box", "#806040", (0, 0, -.1), (6, 6, .1))
    s.add("box", "#2060ff", (-.6, 0, .5), (.4, .4, .5))
    s.add("sphere", "#ffffff", (.6, -.5, .4), .4, transmission=1)
'''
SECOND = '''
DURATION = 1

def build(s, t):
    s.camera((0, -4, 1+t), (0, 0, .5), 45)
    s.add("box", "#5b6068", (0, 0, -.1), (6, 6, .1), roughness=.3, reflection=.5)
    s.add("sphere", "#30ff10", (.3, 0, .6), .6, metallic=1, roughness=.2)
    s.lamp((-1.6, -1.2, 2.8), "#ffd2a0", 14, .06)
'''
LOOKS = {"quality": "high", "subframes": 2}, {"quality": "standard"}
# One colour, and the number of the frame in it: four bars as high as the picture, each lit or not, are its binary digits.
# So two frames differ in a quarter of the picture at least, far more than encoding and decoding change on any computer.
PLAIN = '''
DURATION = 1

def build(s, t):
    colour = "{colour}"
    dim = tuple(.25*int(colour[k:k+2], 16)/255 for k in (1, 3, 5))
    s.camera((0, -4, 0), (0, 0, 0), 40)
    s.light((0, -1, .3), 0, ambient=0, fog=0, horizon=dim, zenith=dim)
    for bar in range(4):
        if round({fps}*t) >> bar & 1:
            s.add("box", colour, (1.29*(bar-1.5), 0, -2), (1.25, .1, 4), emission=1, shadow=False)
'''


class Films(Fresh):
    def setUp(self):
        super().setUp()
        from studio import film
        self.studio = film
        film.python.__globals__["_settle"].cache_clear()
        encode.ffmpeg()  # puts it on PATH, as main.py does
        (self.folder / "film").mkdir()

    def film(self, shots, looks=({}, {}), fade=0, encoder="libx264"):
        """A film of the given Python shots, half a second each."""
        os.environ["ASHEN_ENCODER"] = encoder
        listed = []
        for k, (text, look) in enumerate(zip(shots, looks)):
            (self.folder / f"film/{k}.py").write_text(text)
            listed.append({"name": f"shot {k}", "scene": f"{k}.py", "seconds": .5, "look": look, **({"fade": fade/FPS} if k else {})})
        (self.folder / "film/film.json").write_text(json.dumps(
            {"shots": listed, "size": f"{WIDTH}x{HEIGHT}", "fps": FPS, "sound": False}))
        return self.studio.Film(self.folder / "film", True)

    def layers(self, job, draws):
        """The shots of a job, opened as the process that draws a piece opens them."""
        opened = []
        layers = [self.studio._Drawn(one, dict(job, draws=draws), opened) for one in draws]
        return layers, opened

    def alone(self, film):
        """Every frame of every shot, one shot after the other."""
        jobs, out = {}, []
        for piece in film.pieces():
            for layer, draw in zip(piece.layers, piece.job["draws"]):
                jobs[layer["shot"]] = piece.job, draw
        for shot in film.shots:
            job, draw = jobs[shot["name"]]
            (layer,), opened = self.layers(job, [draw])
            out.append([layer(k)() for k in range(shot["frames"])])
            opened[0].__exit__(None, None, None)
        return out

    def movie(self, film):
        """The finished film as FFmpeg gives it back, and the seconds of its frames."""
        pieces = film.pieces()
        pieces[0].file.parent.mkdir(exist_ok=True)
        python = self.studio.python
        # crew() waits for its helpers without a limit. One that hangs is ended too, so that it does not stay behind.
        with (self.folder / "log.txt").open("w+") as log, patch.object(
                self.studio, "python", lambda call: ["timeout", "-k", "5", str(LIMIT), *python(call)]):
            try:
                with limit(LIMIT, "crew()"):
                    self.studio.crew(film, pieces, log, lambda *_: None)
            except Exception as exc:
                log.seek(0)
                raise AssertionError(f"{exc}\n{log.read()[-2000:]}") from exc
        return self.joined([piece.file for piece in pieces], film.frames)

    def joined(self, files, frames):
        """Movies put end to end as a film is, and decoded."""
        import media
        whole = self.folder / f"whole-{len(list(self.folder.iterdir()))}.mp4"
        media.join(files, whole)
        about, times, *_ = media.look(whole)
        self.assertEqual((about["frames"], about["fps"], about["width"], about["height"]), (frames, FPS, WIDTH, HEIGHT))
        np.testing.assert_allclose(times, np.arange(frames)/FPS, atol=1e-3)
        return [image.astype(float) for image in media.frames(whole, WIDTH, HEIGHT)]


class Contexts(unittest.TestCase):
    """Nothing is drawn here. A stand-in for the renderer notes what is called."""

    def test_every_method_works_in_the_context_of_its_renderer(self):
        """The shared code calls sweep() for long exposures as soon as a renderer has it."""
        from studio import film
        calls = MagicMock()
        renderer = SimpleNamespace(ctx=calls.ctx, device={"name": "stand-in"}, still=calls.still, submit=calls.submit,
                                   sweep=calls.sweep, close=calls.close, __exit__=calls.leave)
        apart = film.python.__globals__["_InItsContext"](renderer)
        for name in ("still", "submit", "sweep", "close"):
            with self.subTest(name):
                calls.reset_mock()
                getattr(apart, name)(1, two=2)
                self.assertEqual(calls.mock_calls, [call.ctx.__enter__(), getattr(call, name)(1, two=2)])
        calls.reset_mock()
        apart.__exit__(None, None, None)
        self.assertEqual(calls.mock_calls, [call.ctx.__enter__(), call.leave(None, None, None)])
        calls.reset_mock()
        self.assertEqual(apart.device, {"name": "stand-in"})
        self.assertFalse(hasattr(apart, "burn"))
        renderer.ctx = None  # closed
        apart.close()
        self.assertEqual(calls.mock_calls, [call.close()])


class Blends(Films):
    def setUp(self):
        super().setUp()
        self.two = self.film((FIRST, SECOND), LOOKS, fade=4)
        self.shots = self.alone(self.two)

    def same(self, image, shot, k, words):
        wanted = self.shots[shot][k]
        self.assertTrue(np.array_equal(image, wanted),
                        f"shot {shot}, frame {k}, {words}: off by {np.abs(image.astype(int)-wanted).mean():.1f} on average")

    def test_two_open_shots_look_as_they_do_alone(self):
        blend, = (piece for piece in self.two.pieces() if len(piece.layers) == 2)
        for shot in (0, 1):
            self.assertGreater(self.shots[shot][0].std(), 10)
        for first_closed in (0, 1):
            layers, opened = self.layers(blend.job, blend.job["draws"])
            for k in (0, 5):
                for shot in (0, 1, 1, 0):
                    self.same(layers[shot](k)(), shot, k, "in turn with the other")
            opened[first_closed].__exit__(None, None, None)
            left = 1-first_closed
            self.same(layers[left](7)(), left, 7, "after the other was closed")
            opened[left].__exit__(None, None, None)

    def test_only_blends_kept_from_before_are_drawn_again(self):
        """They were wrong when the shots had different settings. Everything else keeps its name."""
        self.two.plain = True
        before = [sha256(f"{piece.key} libx264".encode()).hexdigest()[:20] for piece in self.two.pieces()]
        self.two.plain = False
        now = self.two.pieces()
        self.assertEqual([piece.key == old for piece, old in zip(now, before)], [True, False, True])
        self.assertEqual([len(piece.layers) for piece in now], [1, 2, 1])

    def test_a_finished_film_blends_the_two_shots(self):
        """Compression moves a pixel a little. A shot drawn in the wrong place moves the whole picture."""
        made = self.movie(self.two)
        start, fade = self.two.shots[1]["start"], self.two.shots[1]["fade"]
        self.assertEqual((start, fade, len(made)), (8, 4, 20))
        for k, image in enumerate(made):
            if k < start:
                wanted, where = self.shots[0][k], "before the blend"
            elif k < start+fade:
                share = (k-start+1)/(fade+1)
                wanted, where = (1-share)*self.shots[0][k]+share*self.shots[1][k-start], "in the blend"
            else:
                wanted, where = self.shots[1][k-start], "after the blend"
            self.assertLess(np.abs(image-wanted).mean(), 3, f"frame {k}, {where}")


class Cuts(Films):
    def drawn(self, encoder="libx264", fade=0):
        """A film of two plain colours, and the frames of its shots drawn alone."""
        colours = "#ff4020", "#2050ff"
        film = self.film([PLAIN.format(colour=c, fps=FPS) for c in colours], [{"subframes": 2}]*2, fade, encoder)
        return film, *([image.astype(float) for image in shot] for shot in self.alone(film))

    def measure(self, made, first, second):
        """The numbers of the frames that are not what belongs there, and how much of the other shot is in each: 0 is none, 1 all."""
        cut = len(made)-len(second)
        wanted, wrong, shares = [*first[:cut], *second], [], []
        for k, image in enumerate(made):
            way = (second[0] if k < cut else first[-1])-wanted[k]
            shares.append(((image-wanted[k])*way).sum()/(way*way).sum())
            gaps = [np.abs(image-one).mean() for one in wanted]
            own = gaps.pop(k)
            if 2*own > min(gaps) or abs(shares[-1]) >= LEAST:  # as near to another frame, or mixed
                wrong.append(k)
        return wrong, np.array(shares)

    def test_a_cut_shows_one_shot_at_a_time(self):
        film, first, second = self.drawn()
        self.assertEqual((film.shots[1]["start"], film.frames), (12, 24))
        wrong, shares = self.measure(self.movie(film), first, second)
        self.assertEqual(wrong, [], shares.round(3))

    def test_the_measure_sees_a_blend_of_one_frame(self):
        film, first, second = self.drawn(fade=1)
        self.assertEqual((film.shots[1]["start"], film.frames), (11, 23))
        wrong, shares = self.measure(self.movie(film), first, second)
        self.assertEqual(wrong, [11], shares.round(3))
        self.assertAlmostEqual(shares[11], .5, delta=LEAST)

    def test_the_measure_sees_frames_in_the_wrong_place(self):
        """The same frames, encoded and joined with one mistake at a time."""
        _, first, second = self.drawn()
        right = [*first, *second]
        for name, frames, wanted in (
                ("no mistake", right, []),
                ("one twice in place of the next", [*right[:5], right[4], *right[6:]], [5]),
                ("one lost, and the last one held", [*right[:5], *right[6:12], right[11], *right[12:]], [5, 6, 7, 8, 9, 10]),
                ("the first shot goes on past the cut", [*right[:12], right[11], *right[13:]], [12]),
                ("the second shot starts too early", [*right[:11], right[12], *right[12:]], [11]),
                ("a tenth of the other shot", [*right[:12], .9*right[12]+.1*right[11], *right[13:]], [12])):
            with self.subTest(name):
                folder = self.folder / name.replace(" ", "-")
                folder.mkdir()
                files = [encode.write(folder / f"{k}.mp4", (np.rint(one).astype(np.uint8) for one in part), FPS, WIDTH, HEIGHT,
                                      encoder="libx264") for k, part in enumerate((frames[:12], frames[12:]))]
                wrong, shares = self.measure(self.joined(files, 24), first, second)
                self.assertEqual(wrong, wanted, shares.round(3))

    def test_a_cut_encoded_on_the_card(self):
        import gl
        if gl.mode() == "software":
            self.skipTest("ASHEN_RENDERER=software leaves the card alone")
        try:
            encode.select("h264", "h264_nvenc", WIDTH, HEIGHT, FPS)
        except RuntimeError as exc:
            self.skipTest(str(exc))
        film, first, second = self.drawn("h264_nvenc")
        wrong, shares = self.measure(self.movie(film), first, second)
        self.assertEqual(wrong, [], shares.round(3))


if __name__ == "__main__":
    unittest.main()
