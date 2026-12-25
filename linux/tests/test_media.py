"""Clips that were trimmed without encoding them again, and joining movies with sound when FFmpeg has a lot to say,
stops early or gets bad sound.

A stand-in complains and then hands over to the real FFmpeg, so a movie that comes out is a real one.

Added 2026-12-24 by qxp1X, unofficial Linux work.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import shlex
import signal
import sys
from threading import Thread, get_ident
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in ("mac", "linux/lib", "linux"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

import encode
import media
from studio import film, pictures, watch
from test_encode import FPS, FRAMES, HEIGHT, WIDTH, Fresh, builds, moving

LIMIT = 30  # seconds until a join counts as stuck
NOISE = '/usr/bin/yes "a warning about this packet" | /usr/bin/head -n 11000 >&2'  # 300 kB, a pipe holds 64


@contextmanager
def limit(seconds, what):
    """Stop what takes longer, so that a hang fails the test and not the whole run."""
    def stop(*_):
        raise TimeoutError(f"{what} still hangs after {seconds} seconds")
    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def number(frame):
    """Which of the frames of Trimmed.setUp this is."""
    return round(float(np.mean(frame))/5)


class Trimmed(Fresh):
    """`ffmpeg -ss T -i in -c copy`, the same as trimming on a phone. The file keeps the frames back to the last
    keyframe and hides them. Expect the frames that a player shows, whichever FFmpeg cut or reads the clip."""

    def setUp(self):
        super().setUp()
        os.environ["ASHEN_ENCODER"] = "libx264"
        self.whole = encode.write(self.folder / "whole.mp4", (np.full((64, 64, 3), i*5, np.uint8) for i in range(48)), 24, 64, 64)

    def cut(self, exe, name, *before, after=()):
        os.environ["ASHEN_FFMPEG"] = exe
        self.forget()
        encode.ffmpeg()
        path = self.folder / name
        media.run([*before, "-i", self.whole, *after, "-c", "copy", path])
        return path

    def clips(self):
        for k, exe in enumerate(sorted(builds())):
            for name, before, after in (("start", ("-ss", .5), ()), ("both", ("-ss", .5), ("-t", 1)), ("end", (), ("-t", 1))):
                path = self.cut(exe, f"{name}-{k}.mp4", *before, after=after)
                raw = media.run(["-i", path, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).stdout
                shown = [number(f) for f in np.frombuffer(raw, np.uint8).reshape(-1, 64, 64, 3)]
                self.assertEqual(shown[0], 12 if before else 0)
                self.assertLess(len(shown), 48)
                yield path, shown

    def test_only_what_a_player_shows_is_counted_and_read(self):
        for path, shown in self.clips():
            about, times = media.frame_index(path)
            self.assertEqual((about["frames"], len(times)), (len(shown), len(shown)))
            self.assertAlmostEqual(times[0], 0, delta=.001)
            self.assertEqual([number(f) for f in media.frames(path, 64, 64)], shown)
            for k in (0, 7, len(shown)-1):  # each from a new start, as a film piece does
                self.assertEqual([number(f) for f in media.frames(path, 64, 64, at=[times[k]])], [shown[k]])

    def test_watch_film_and_panel(self):
        for path, shown in self.clips():
            self.assertEqual(watch.Reel(path).count, len(shown))
            steady = 20  # after a cut end the last frames may be further apart
            shot = film._Drawn(dict(kind="movie", file=str(path), **{"from": 0}), dict(size=[64, 64], fps=24), [])
            self.assertEqual([number(shot(k)()) for k in range(steady)], shown[:steady])
            panel = pictures.Reel(path)
            self.assertEqual([number(panel.at((k+.5)/24)) for k in range(steady)], shown[:steady])

    def test_sound_under_a_trimmed_clip_and_joining_it(self):
        quiet = np.zeros((48000*2, 2), "f4")
        for path, shown in self.clips():
            scored = self.folder / f"scored-{path.name}"
            media.join([path], scored, quiet)
            self.assertEqual([number(f) for f in media.frames(scored, 64, 64)], shown)
            if shown[0]:
                for paths in ([path, self.whole], [self.whole, path]):
                    with self.assertRaisesRegex(RuntimeError, f"^{path.name} was trimmed .* Encode it again"):
                        media.join(paths, self.folder / "joined.mp4")
                with self.assertRaisesRegex(RuntimeError, "FFmpeg joined 48 of 36|FFmpeg joined 3[0-9] of 2[0-9]"):
                    media.join([path], self.folder / "joined.mkv")  # Matroska cannot hide them
            self.assertEqual(list(self.folder.glob("joined*")), [])

    def test_a_first_clip_that_starts_before_zero_lasts_as_long_as_it_is_seen(self):
        """join() refuses a trimmed clip where FFmpeg marks its hidden frames. Without the marks they only start before zero,
        and what is hidden must not become a pause before the next clip."""
        usual = Path.write_text
        for path, _ in self.clips():
            if not path.name.startswith("start"):
                continue
            lists = []
            def write(file, text, *more, **options):
                lists.append(text)
                return usual(file, text, *more, **options)
            with self.subTest(path.name), patch.object(media, "HIDDEN", media.re.compile(b"(?!)")):
                self.assertAlmostEqual(media._probe(path)[0][1][0], -.5, delta=.001)
                with patch.object(Path, "write_text", write):
                    media.join([path, self.whole], self.folder / f"joined-{path.name}")
                self.assertEqual(lists, [f"ffconcat version 1.0\nfile '{path}'\nduration 1.500000\nfile '{self.whole}'\nduration 2.000000\n"])

    def test_hidden_sound_does_not_make_a_clip_trimmed(self):
        """An AAC track starts with a packet that nobody hears. It carries the same mark."""
        loud = self.folder / "loud.mp4"
        media.join([self.whole], loud, np.zeros((48000*2, 2), "f4"))
        packets = media.run(["-i", loud, "-map", "0:v", "-map", "0:a", "-c", "copy", "-f", "framecrc", "-"]).stdout
        self.assertRegex(packets.decode(), r"(?m)^1,.*F=0x[45]")
        media.join([loud, loud], self.folder / "twice.mp4")
        self.assertEqual(media.info(self.folder / "twice.mp4")["frames"], 96)

    def test_a_file_with_nothing_to_show(self):
        """Every frame hidden, or none in it."""
        with patch.object(media, "HIDDEN", media.re.compile(b"^0,")), self.assertRaisesRegex(media.Problem, "nothing in it to show"):
            media.info(self.whole)


class Joins(Fresh):
    def setUp(self):
        super().setUp()
        os.environ["ASHEN_ENCODER"] = "libx264"  # for a tree that would ask the graphics card
        self.real = encode.ffmpeg()
        self.movie = encode.write(self.folder / "silent.mp4", moving(), FPS, WIDTH, HEIGHT)
        self.whole = self.folder / "whole.mp4"
        seconds = np.arange(48000*FRAMES//FPS)/48000
        self.sound = np.repeat(.3*np.sin(2*np.pi*440*seconds)[:, None], 2, axis=1).astype("f4")
        self.assertGreater(self.sound.nbytes, 4 << 16)  # far more than a pipe holds

    def join(self, body=None, sound=None):
        """Join through a stand-in that runs body when it is to read sound. Gives up after LIMIT seconds."""
        if body:
            folder = self.folder / "stand-in"
            folder.mkdir(exist_ok=True)
            exe = folder / "ffmpeg"
            exe.write_text(f'#!/bin/sh\ncase " $* " in *" pipe:0 "*)\n{body}\n;; esac\nexec {shlex.quote(self.real)} "$@"\n')
            exe.chmod(0o755)
            os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"
        with limit(LIMIT, "join()"):
            media.join([self.movie], self.whole, self.sound if sound is None else sound)

    def nothing_left(self):
        self.assertEqual([p.name for p in self.folder.iterdir() if p.name.startswith((".media-", "whole"))], [])

    def test_many_warnings_do_not_block_the_sound(self):
        self.join(NOISE)
        self.assertEqual(media.info(self.whole), {**media.info(self.movie), "sound": True})
        heard = media.sound(self.whole)
        self.assertAlmostEqual(len(heard), len(self.sound), delta=2048)
        self.assertAlmostEqual(float(heard[4800:-4800].std()), float(self.sound.std()), delta=.01)

    def test_the_last_words_after_many_warnings_are_the_reason(self):
        with self.assertRaisesRegex(RuntimeError, "^FFmpeg could not join these movies. ") as caught:
            self.join(NOISE + '\n/bin/cat >/dev/null\necho "the real cause" >&2\nexit 1')
        self.assertTrue(str(caught.exception).endswith("this packet\nthe real cause"), caught.exception)
        self.assertLess(len(str(caught.exception)), 400)
        self.nothing_left()

    def test_an_ffmpeg_that_stops_reading_says_why(self):
        """Also when there is more sound left than a pipe holds. That is a broken pipe, which tells nobody anything."""
        for sound in (self.sound, [self.sound[:9600], self.sound[9600:]], self.sound[:500]):
            with self.assertRaisesRegex(RuntimeError, "^FFmpeg could not join these movies. no room$"):
                self.join('echo "no room" >&2\nexit 1', sound)
            self.nothing_left()

    def test_a_full_disk_is_named_when_nothing_can_be_written_at_all(self):
        """Temporary files are often on the disk that is full. The reason must not need one."""
        full = """trap "" XFSZ; ulimit -f 0\necho "No space left on device" >&2\nexit 1"""
        for sound in (self.sound, self.sound[:500]):
            with self.assertRaisesRegex(RuntimeError, "could not join these movies. No space left on device$"):
                self.join(full, sound)
            self.nothing_left()

    def test_errors_and_ctrl_c_in_the_sound_come_through(self):
        """Before the first block or after it. FFmpeg is ended and not left waiting."""
        def sound(first, problem):
            if first:
                yield self.sound[:first]
            raise problem
        for problem in (OSError("no such sound"), BrokenPipeError("the program that makes the sound is gone"), KeyboardInterrupt()):
            for first in (0, 500, 9600):
                with self.subTest(problem=problem, first=first):
                    with self.assertRaises(type(problem)) as caught:
                        self.join('/bin/cat >/dev/null', sound(first, problem))
                    self.assertIs(caught.exception, problem)
                    self.nothing_left()

    def test_ctrl_c_ends_an_ffmpeg_that_finishes_its_file(self):
        """It goes on for ten seconds: with all of the sound, without wanting more, or without reading while more is sent."""
        note, main, sent = self.folder / "pid", get_ident(), []

        def interrupt():
            while not (note.is_file() and note.read_text().endswith("\n")):
                sleep(.02)
            sleep(.5)  # join() waits for FFmpeg by now
            sent.append(monotonic())
            signal.pthread_kill(main, signal.SIGINT)

        # A process started in the background of a script may ignore Ctrl-C.
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        for name, reads in (("has all of the sound", "/bin/cat >/dev/null"), ("stopped reading", "exec <&-"), ("never reads", ":")):
            with self.subTest(name):
                note.unlink(missing_ok=True)
                hand = Thread(target=interrupt, daemon=True)
                hand.start()
                with self.assertRaises(KeyboardInterrupt):
                    self.join(f'{reads}\nfor last; do :; done\necho half >"$last"\necho $$ >{shlex.quote(str(note))}\nexec /bin/sleep 10')
                self.assertLess(monotonic()-sent.pop(), 3)
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(note.read_text()), 0)
                self.nothing_left()

    def test_a_movie_without_all_of_its_sound_is_not_published(self):
        with self.assertRaisesRegex(RuntimeError, "could not join these movies. The encoder stopped accepting sound early.$"):
            self.join('for last; do :; done\necho movie >"$last"\nexit 0')
        self.nothing_left()

    def test_bad_sound_ends_ffmpeg(self):
        for sound in ([np.zeros(9600)], [self.sound[:9600], np.zeros(9600)]):
            with self.assertRaisesRegex(ValueError, "two channels"):
                self.join(sound=sound)
            self.nothing_left()


if __name__ == "__main__":
    unittest.main()
