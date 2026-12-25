"""Studio movies: encode.stream draws the next frame while FFmpeg takes the last one. Stand-ins take the place of both.

Every test has a time limit: a movie that hangs is a failure, not a suite that never ends.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import gc
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from threading import enumerate as threads
from time import monotonic, sleep
import unittest
from unittest import mock
import weakref

import numpy as np

import encode
from ffmpeg_stand_in import NOISE, WHOLE, script

ROOT = Path(__file__).resolve().parents[2]
LIMIT = 90  # seconds for one test
SIZE = WIDTH, HEIGHT = 320, 180
FRAME = WIDTH*HEIGHT*3  # more than the 64 kB that a pipe holds
SLOW = (f'while /usr/bin/head -c {FRAME} >>"$last"; [ $(/usr/bin/wc -c <"$last") -lt {{}} ]; do /bin/sleep .05; done; '
        '/bin/cat >/dev/null')


def picture(k, height=HEIGHT, width=WIDTH):
    """Smooth, with noise in it, and different for every frame."""
    ramp = np.add.outer(np.arange(height)*2, np.arange(width))[..., None]*(1, 2, 3)
    noise = np.random.default_rng(k).integers(0, 12, (height, width, 3))
    return (ramp + noise + 5*k).astype(np.uint8)


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for change in (mock.patch.dict(os.environ), mock.patch.object(encode, "BIN", self.root / "bin")):
            change.start()
            self.addCleanup(change.stop)
        for name in ("ASHEN_FFMPEG", "ASHEN_ENCODER"):
            os.environ.pop(name, None)
        self.forget()
        self.addCleanup(self.forget)

        def late(*_):
            raise TimeoutError(f"this test still hangs after {LIMIT} seconds")
        self.addCleanup(signal.signal, signal.SIGALRM, signal.signal(signal.SIGALRM, late))
        self.addCleanup(signal.setitimer, signal.ITIMER_REAL, 0)
        signal.setitimer(signal.ITIMER_REAL, LIMIT, 15)  # again and again, for the next part of a test may hang too

    def tearDown(self):
        self.assertEqual([t.name for t in threads() if "movie" in t.name], [])
        self.assertEqual(self.running(), [])

    def forget(self):
        for cached in (encode.ffmpeg, encode._build, encode._problem):
            cached.cache_clear()

    def running(self):
        """Processes that name this test's folder in their arguments, such as an FFmpeg writing there."""
        found = []
        for path in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                words = path.read_bytes()
            except OSError:
                continue  # it has just ended
            if os.fsencode(self.root) in words and path.parent.name != str(os.getpid()):
                found.append(words)
        return found

    def install(self, body):
        os.environ["ASHEN_FFMPEG"] = script(self.root / "stand-in", body)
        self.forget()


class Stream(Case):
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
        self.assertGreater(max(ahead), 1)  # one after the other it is one at most
        self.assertLessEqual(max(most), 3)  # one goes to FFmpeg, one waits, one is handed over. None is kept longer
        self.assertEqual((self.out / "film.mp4").stat().st_size, 24*FRAME)

    def test_an_error_of_the_drawing_passes_through_at_once(self):
        for name, body in (("reads", WHOLE), ("never reads", "exec /bin/sleep 600")):
            for where in ("start", "wait"):
                problem = MemoryError(where)
                def make(k):
                    if k == 2 and where == "start":
                        raise problem
                    def pixels():
                        if k == 1 and where == "wait":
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
                ("at once", "exit 3", r"^FFmpeg could not write the movie with libx264 and stopped near frame 1\. The encoder stopped accepting frames early\.$", 10),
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
        noise = NOISE.format(185000)
        self.stream(12, noise + WHOLE + "; " + noise)
        self.assertEqual((self.out / "film.mp4").stat().st_size, 12*FRAME)

    def test_an_ffmpeg_that_stops_reading_or_never_ends_is_ended(self):
        for name, body in (("never reads", "exec /bin/sleep 600"),
                           ("stops in the middle", f'/usr/bin/head -c {FRAME*5} >"$last"; exec /bin/sleep 600'),
                           ("never ends", f"{WHOLE}; exec /bin/sleep 600")):
            with self.subTest(name), mock.patch.object(encode, "STILL", 2), \
                    self.assertRaisesRegex(RuntimeError, "^FFmpeg made no progress with .* for 2 seconds and was ended.$"):
                self.stream(20, body, name=name)
            self.assertEqual(self.left(), [])

    def test_an_ffmpeg_that_no_kill_ends_does_not_hold_the_launcher(self):
        """As on a network drive that has gone away. Its thread stays behind until the process ends."""
        kill = subprocess.Popen.kill
        with mock.patch.object(encode, "STILL", 2), mock.patch.object(encode, "PATIENCE", 1), \
                mock.patch.object(subprocess.Popen, "kill", autospec=True) as asked:
            with self.assertRaisesRegex(RuntimeError, "no progress with libx264 for 2 seconds"):
                self.stream(20, "exec /bin/sleep 600")
            kill(asked.call_args.args[0])
            for thread in threads():
                if "movie" in thread.name:
                    thread.join(10)

    def test_an_ffmpeg_that_works_long_on_the_last_frames_is_not_ended(self):
        busy = "end=$(($(/bin/date +%s)+6)); while [ $(/bin/date +%s) -lt $end ]; do i=0; while [ $i -lt 20000 ]; do i=$((i+1)); done; done"
        with mock.patch.object(encode, "STILL", 3):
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
    if k == 2:
        print("DRAWING", flush=True)
    sleep(float(wait))
    return lambda: test_stream.picture(k)
encode.stream(Path(root) / "take/film.mp4", draw, 6000, 30, *test_stream.SIZE)
"""


class Interrupted(Case):
    def test_ctrl_c(self):
        """From a terminal it reaches FFmpeg too, from elsewhere only the launcher. Drawing or waiting, it ends as ever."""
        for name, body, wait, group in (("drawing", WHOLE, ".05", True), ("drawing alone", WHOLE, ".05", False),
                                        ("waiting", 'trap "" INT; exec /bin/sleep 600', "0", True)):
            with self.subTest(name):
                self.install(body)
                root = self.root / name
                (root / "take").mkdir(parents=True)
                paths = [str(ROOT / p) for p in ("linux", "linux/lib", "linux/tests", "mac")]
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
