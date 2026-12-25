"""Studio movies: encode.stream draws the next frame while FFmpeg takes the last one. Stand-ins take the place of both.

Every test has a time limit: a movie that hangs is a failure, not a suite that never ends.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import gc
import os
import signal
import subprocess
import sys
from time import monotonic, sleep
import unittest
from unittest import mock
import weakref

import numpy as np

import encode
import movie_writer
import test_movie_writer as direct

SIZE = WIDTH, HEIGHT = 320, 180
FRAME = WIDTH*HEIGHT*3  # more than the 64 kB that a pipe holds
WHOLE = direct.WHOLE
SLOW = (f'while /usr/bin/head -c {FRAME} >>"$last"; [ $(/usr/bin/wc -c <"$last") -lt {{}} ]; do /bin/sleep .05; done; '
        '/bin/cat >/dev/null')


def picture(k):
    return direct.picture(k, HEIGHT, WIDTH)


class Stream(direct.Case):
    def stream(self, frames, body=WHOLE, make=None, name="take"):
        """What encode.stream makes of `frames` frames. make(k) starts one and returns a function for its pixels."""
        self.install(body)
        self.out = self.root / name
        self.out.mkdir()
        make = make or (lambda k: lambda: picture(k))
        encode.stream(self.out / "film.mp4", lambda t: make(round(t*30)), frames, 30, *SIZE)

    def left(self):
        return sorted(p.name for p in self.out.iterdir())

    def taken(self):
        """Frames that the slow FFmpeg has read so far."""
        return sum(p.stat().st_size for p in self.out.glob(".movie-*/*")) // FRAME

    def test_the_movie_gets_the_frames_as_drawn_one_by_one(self):
        for frames in (1, 2, 3, 25):
            with self.subTest(frames):
                self.stream(frames, name=str(frames))
                self.assertEqual(self.left(), ["film.mp4"])
                self.assertEqual((self.out / "film.mp4").read_bytes(), b"".join(picture(k).tobytes() for k in range(frames)))

    def test_a_frame_starts_before_the_last_one_is_waited_for(self):
        """So the graphics card has work while this thread waits. Never more than two frames are on it."""
        steps = []
        def make(k):
            steps.append(("start", k))
            return lambda: (steps.append(("wait", k)), picture(k))[1]
        self.stream(4, make=make)
        self.assertEqual(steps, [("start", 0), ("start", 1), ("wait", 0), ("start", 2), ("wait", 1), ("start", 3), ("wait", 2), ("wait", 3)])

    def test_drawing_goes_on_beside_a_slow_ffmpeg_and_memory_is_bounded(self):
        ahead, alive, most = [], weakref.WeakSet(), []

        class Frame(np.ndarray):
            __hash__ = object.__hash__

        def make(k):
            ahead.append(k - self.taken())
            def pixels():
                image = picture(k).view(Frame)
                alive.add(image)
                gc.collect(0)
                most.append(len(alive))
                return image
            return pixels
        self.stream(24, SLOW.format(24*FRAME), make)
        self.assertGreater(max(ahead), 2)  # one after the other it is one at most
        self.assertLessEqual(max(most), 5)  # two wait, one goes to FFmpeg, one is handed over
        self.assertEqual((self.out / "film.mp4").stat().st_size, 24*FRAME)

    def test_an_error_of_the_drawing_passes_through_at_once(self):
        for name, body in (("reads", WHOLE), ("never reads", "exec /bin/sleep 600")):
            for where in ("start", "wait"):
                problem = MemoryError(where)
                def make(k):
                    if k == 3 and where == "start":
                        raise problem
                    def pixels():
                        if k == 2 and where == "wait":
                            raise problem
                        return picture(k)
                    return pixels
                with self.subTest(name, where=where):
                    start = monotonic()
                    with self.assertRaises(MemoryError) as caught:
                        self.stream(40, body, make, f"{name} {where}")
                    self.assertIs(caught.exception, problem)
                    self.assertLess(monotonic() - start, 15)
                    self.assertEqual(self.left(), [])

    def test_ffmpeg_that_dies(self):
        """The message is that of encode.write, and the drawing stops soon."""
        full = 'echo "No space left on device" >&2; exit 1'
        for name, body, words, most in (
                ("at once", "exit 3", r"^FFmpeg could not write the movie with libx264 and stopped near frame 1\.$", 10),
                ("full disk", f'/usr/bin/head -c {FRAME*5} >"$last"; {full}', r"stopped near frame \d+\. No space left on device$", 18),
                ("after the last frame", f"{WHOLE}; {full}", r"with libx264\. No space left on device$", 60)):
            started = []
            def make(k):
                started.append(k)
                sleep(.02)  # slower than FFmpeg, so that the news of its end has time to arrive
                return lambda: picture(k)
            with self.subTest(name):
                with self.assertRaisesRegex(RuntimeError, words) as caught:
                    self.stream(60, body, make, name)
                self.assertIs(type(caught.exception), RuntimeError)
                self.assertLessEqual(len(started), most)
                self.assertEqual(self.left(), [])

    def test_megabytes_of_errors_do_not_block(self):
        noise = '/usr/bin/yes "a warning about this frame" | /usr/bin/head -c 5000000 >&2; '
        self.stream(12, noise + WHOLE + "; " + noise)
        self.assertEqual((self.out / "film.mp4").stat().st_size, 12*FRAME)

    def test_an_ffmpeg_that_stops_reading_or_never_ends_is_ended(self):
        for name, body in (("never reads", "exec /bin/sleep 600"),
                           ("stops in the middle", f'/usr/bin/head -c {FRAME*5} >"$last"; exec /bin/sleep 600'),
                           ("never ends", f"{WHOLE}; exec /bin/sleep 600")):
            with self.subTest(name), mock.patch.object(movie_writer, "PATIENCE", 2), \
                    self.assertRaisesRegex(RuntimeError, "^FFmpeg made no progress with .* for 2 seconds and was ended.$"):
                self.stream(20, body, name=name)
            self.assertEqual(self.left(), [])

    def test_an_ffmpeg_that_works_long_on_the_last_frames_is_not_ended(self):
        busy = "end=$(($(/bin/date +%s)+6)); while [ $(/bin/date +%s) -lt $end ]; do i=0; while [ $i -lt 20000 ]; do i=$((i+1)); done; done"
        with mock.patch.object(movie_writer, "PATIENCE", 3):
            self.stream(5, f"{WHOLE}; {busy}")
        self.assertEqual((self.out / "film.mp4").stat().st_size, 5*FRAME)

    def test_what_cannot_work_stops_before_the_first_frame(self):
        def never(_):
            raise AssertionError("a frame was drawn")
        self.install(WHOLE)
        (self.root / "old.mp4").write_text("older")
        for path, size, more, kind, words in (
                ("old.mp4", SIZE, {}, FileExistsError, "Keeping existing movie"),
                ("odd.mp4", (321, 180), {}, ValueError, "even width and height"),
                ("hdr.mp4", SIZE, dict(hdr=True), ValueError, "SDR only"),
                ("name.mp4", SIZE, dict(encoder="mpeg9"), ValueError, "Unknown encoder mpeg9")):
            with self.subTest(path), self.assertRaisesRegex(kind, words):
                encode.stream(self.root / path, never, 3, 30, *size, **more)
        self.assertEqual((self.root / "old.mp4").read_text(), "older")
        self.assertEqual([p.name for p in self.root.glob("*.mp4")], ["old.mp4"])

    def test_a_frame_of_another_size(self):
        with self.assertRaisesRegex(ValueError, "Expected RGB8 frames at the requested dimensions"):
            self.stream(9, make=lambda k: lambda: picture(k)[:, 1:] if k == 4 else picture(k))
        self.assertEqual(self.left(), [])


CHILD = """
import signal, sys
from pathlib import Path
from time import sleep
root, wait, *paths = sys.argv[1:]
sys.path[:0] = paths
signal.signal(signal.SIGINT, signal.default_int_handler)
import encode, test_stream
encode.BIN = Path(root) / "bin"
def draw(t):
    k = round(t*30)
    if k == 3:
        print("DRAWING", flush=True)
    sleep(float(wait))
    return lambda: test_stream.picture(k)
encode.stream(Path(root) / "take/film.mp4", draw, 6000, 30, *test_stream.SIZE)
"""


class Interrupted(direct.Case):
    def test_ctrl_c(self):
        """From a terminal it reaches FFmpeg too, from elsewhere only the launcher. Drawing or waiting, it ends as ever."""
        for name, body, wait, group in (("drawing", WHOLE, ".05", True), ("drawing alone", WHOLE, ".05", False),
                                        ("waiting", 'trap "" INT; exec /bin/sleep 600', "0", True)):
            with self.subTest(name):
                self.install(body)
                root = self.root / name
                (root / "take").mkdir(parents=True)
                paths = [str(direct.ROOT / p) for p in ("linux", "linux/lib", "linux/tests", "mac")]
                child = subprocess.Popen([sys.executable, "-I", "-B", "-c", CHILD, str(root), wait, *paths],
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
                try:
                    self.assertEqual(child.stdout.readline(), "DRAWING\n")
                    sleep(.5)
                    start = monotonic()
                    (os.killpg if group else os.kill)(child.pid, signal.SIGINT)
                    _, errors = child.communicate(timeout=30)
                    self.assertLess(monotonic() - start, 10)
                finally:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                        self.fail("something of the launcher still ran")
                    except ProcessLookupError:
                        pass
                    finally:
                        child.communicate()
                self.assertEqual(child.returncode, -signal.SIGINT)
                self.assertEqual(errors.splitlines()[-1], "KeyboardInterrupt")
                self.assertEqual(list((root / "take").iterdir()), [])
                self.assertEqual(self.running(), [])


if __name__ == "__main__":
    unittest.main()
