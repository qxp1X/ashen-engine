"""Bridge flights that go straight into the movie. Stand-ins take the place of the drawing, and mostly of FFmpeg.

Every test has a time limit: a flight that hangs is a failure, not a suite that never ends.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from threading import enumerate as threads, main_thread
from time import monotonic, sleep
import unittest
from unittest import mock

import numpy as np

import encode
import movie_writer
from ashen_core import ordered_v1

ROOT = Path(__file__).resolve().parents[2]
TESTS = Path(__file__).resolve().parent
BRIDGE = ROOT / "Ashen Bridge" / "Bridge"
SAVE = ordered_v1.save_png
LIMIT = 90  # seconds for one test
SIZE = (160, 90)
FRAME = 160*90*3
LAST = "for last; do :; done; "
WHOLE = '/bin/cat >"$last"'


def picture(k, height=90, width=160):
    """Smooth, with noise in it, and different for every frame."""
    ramp = np.add.outer(np.arange(height)*2, np.arange(width))[..., None]*(1, 2, 3)
    noise = np.random.default_rng(k).integers(0, 12, (height, width, 3))
    return (ramp + noise + 5*k).astype(np.uint8)


class Display:
    """The part of a framebuffer that ordered_v1.render uses."""
    def use(self): pass
    def clear(self, depth): pass
    def read(self, components, alignment): return self.rgb[::-1].tobytes()


class Frames:
    """A renderer and a pack in one, with the resources that the audit of a flight expects."""
    version = 1

    def __init__(self, size=SIZE, make=picture, resources=()):
        (self.width, self.height), self.make = size, make
        self.device, self.ctx = {"name": "stand-in"}, mock.Mock(error="GL_NO_ERROR")
        self.resolved, self.drawn = Display(), []
        self.paths, self.report = {p.name: p for p in resources}, {"settings": {}}
        self.prepare, self.stages = (self.read_all,), (self.draw,)

    def read_all(self):
        for path in self.paths.values():
            path.read_bytes()

    def bind(self, host): pass
    def samples(self, k): return (ordered_v1.Sample(k),)

    def draw(self, sample):
        self.drawn.append(int(sample.seconds))
        self.resolved.rgb = self.make(int(sample.seconds), self.height, self.width)

    def __enter__(self): return self
    def __exit__(self, *_): pass


def script(folder, body):
    """An FFmpeg that knows libx264 and does what body says with a movie."""
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / "ffmpeg"
    exe.write_text(f"""#!/bin/sh
case "$*" in
-version) echo "ffmpeg version 7.0 Copyright";;
*-encoders) echo " V....D libx264 words";;
*) {LAST}{body};;
esac
""")
    exe.chmod(0o755)
    return str(exe)


def launch(root, *args, make=picture, before=None):
    """bridge.main with its audit, receipt and exit code, in the folder root. Only the drawing is a stand-in."""
    import bridge
    resources = [root / f"resource-{i}" for i in range(17)]
    for path in resources:
        path.write_bytes(b"x")
    scene = None

    def flight(settings, fps, draft):
        nonlocal scene
        scene = Frames((640, 360) if draft else (1920, 1080), make, resources)
        scene.report["settings"] = settings
        if before:
            scene.prepare += (before,)
        return scene

    with mock.patch.object(bridge, "BASE", root), \
            mock.patch.object(bridge, "verify", return_value={"kit": "kit", "manifest": "manifest"}), \
            mock.patch.object(bridge, "flight", flight), \
            mock.patch("ashen_core.Renderer", lambda *a, **k: scene), \
            mock.patch("gl.describe", return_value=("stand-in", False)), \
            mock.patch("gl.nvidia_egl_hint", return_value=None), \
            mock.patch("sys.pycache_prefix", None):
        bridge.main(list(args))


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
        self.assertIs(ordered_v1.save_png, SAVE)
        self.assertEqual([t.name for t in threads() if t.name == "movie"], [])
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


class Queue(Case):
    """MovieWriter around Core's own loop."""

    def write(self, frames, body=WHOLE, scene=None, name="take"):
        self.install(body)
        self.scene, self.out = scene or Frames(), self.root / name
        self.out.mkdir()
        encoder = encode.select("h264", None, *SIZE, 30)
        with movie_writer.MovieWriter(ordered_v1, self.out / "film.mp4", 30, SIZE, encoder) as self.movie:
            jobs = [(k, self.out / f"F{k:03}.png") for k in frames]
            return ordered_v1.render(self.scene, self.scene, jobs) if jobs else None

    def left(self):
        return sorted(p.name for p in self.out.iterdir())

    def test_every_frame_arrives_whole_and_in_order(self):
        frames = range(3, 40)
        self.write(frames)
        self.assertEqual(self.left(), ["film.mp4"])
        raw = [picture(k).tobytes() for k in frames]
        self.assertEqual((self.out / "film.mp4").read_bytes(), b"".join(raw))
        self.assertEqual(self.movie.hashes, [sha256(data).hexdigest() for data in raw])

    def test_drawing_goes_on_beside_a_slow_ffmpeg_and_memory_is_bounded(self):
        ahead = []
        def make(k, *size):
            if self.movie.hashes:
                ahead.append(k - len(self.movie.hashes))  # finished and not even begun by FFmpeg's thread
            return picture(k, *size)
        self.write(range(24), f'while /usr/bin/head -c {FRAME} >>"$last"; [ $(/usr/bin/wc -c <"$last") -lt {24*FRAME} ]; '
                              'do /bin/sleep .02; done; /bin/cat >/dev/null', Frames(make=make))
        self.assertGreater(max(ahead), 1)
        self.assertLessEqual(max(ahead), movie_writer.WAITING)
        self.assertEqual((self.out / "film.mp4").stat().st_size, 24*FRAME)

    def test_megabytes_of_errors_do_not_block(self):
        noise = '/usr/bin/yes "a warning about this frame" | /usr/bin/head -c 5000000 >&2; '
        self.write(range(12), noise + WHOLE + "; " + noise)
        self.assertEqual(self.left(), ["film.mp4"])
        with self.assertRaises(movie_writer.NotEncoded) as caught:
            self.write(range(12), noise + WHOLE + '; echo "the real cause" >&2; exit 1', name="failed")
        self.assertIn("the real cause\nThis take is incomplete.", str(caught.exception))
        self.assertLess(len(str(caught.exception)), 2400)
        self.assertEqual(self.left(), [])

    def test_ffmpeg_dies(self):
        """In the middle the drawing stops soon. After the last frame there is no movie either."""
        full = 'echo "Error writing trailer: No space left on device" >&2; exit 1'
        for name, body, words, most in (
                ("at once", "exit 3", "near frame 1", movie_writer.WAITING + 3),
                ("full disk", f'/usr/bin/head -c {FRAME*5} >"$last"; {full}', "No space left on device", 14),
                ("killed", f'/usr/bin/head -c {FRAME*5} >"$last"; kill -9 $$', "stopped near frame", 14),
                ("last frame", f'/usr/bin/head -c {FRAME*59} >"$last"; exit 0', "near frame 60", 60),
                ("after it", f"{WHOLE}; {full}", "No space left on device", 60)):
            with self.subTest(name):
                # Slower than FFmpeg, so that the news of its end has time to arrive.
                scene = Frames(make=lambda k, *size: (sleep(.02), picture(k, *size))[1])
                with self.assertRaisesRegex(movie_writer.NotEncoded, words):
                    self.write(range(60), body, scene, name)
                self.assertLessEqual(len(scene.drawn), most)
                self.assertEqual(self.left(), [])

    def test_an_ffmpeg_that_never_reads_or_never_ends_is_ended(self):
        for name, body in (("never reads", "exec /bin/sleep 600"),
                           ("stops in the middle", f'/usr/bin/head -c {FRAME*5} >"$last"; exec /bin/sleep 600'),
                           ("never ends", f"{WHOLE}; exec /bin/sleep 600")):
            with self.subTest(name), mock.patch.object(movie_writer, "PATIENCE", 2), \
                    self.assertRaisesRegex(movie_writer.NotEncoded, "no progress with libx264 for 2 seconds"):
                self.write(range(20), body, name=name)
            self.assertEqual(self.left(), [])

    def test_an_error_of_the_drawing_passes_through_at_once(self):
        def make(k, *size):
            if k == 9:
                sleep(.5)  # by now FFmpeg's thread is stuck if FFmpeg does not read
                raise MemoryError
            return picture(k, *size)
        for name, body in (("reads", WHOLE), ("never reads", "exec /bin/sleep 600")):
            with self.subTest(name), mock.patch.object(movie_writer, "WAITING", 12):
                start = monotonic()
                with self.assertRaises(MemoryError):
                    self.write(range(40), body, Frames(make=make), name)
                self.assertLess(monotonic() - start, 15)
                self.assertEqual(self.left(), [])

    def test_a_movie_that_appears_just_as_the_stop_arrives_is_removed(self):
        """FFmpeg is done and the movie in its place, but nobody waits for it any more."""
        write, there = encode.write, []
        def late(destination, *args, **more):
            write(destination, *args, **more)
            there.append(destination.is_file())
            signal.pthread_kill(main_thread().ident, signal.SIGTERM)
            sleep(.3)  # the launcher is on its way out before this thread has ended
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):  # Stops leaves them ignored
            self.addCleanup(signal.signal, number, signal.getsignal(number))
        said = io.StringIO()
        with mock.patch.object(encode, "write", late), redirect_stderr(said), self.assertRaises(SystemExit) as caught, \
                movie_writer.Stops() as stops:
            stops.listen()
            self.write(range(5))
        self.assertEqual((caught.exception.code, there), (128 + signal.SIGTERM, [True]))
        self.assertEqual(said.getvalue(), "\nStopped. This take is incomplete.\n")
        self.assertEqual(self.left(), [])

    def test_nohup_keeps_its_meaning(self):
        self.addCleanup(signal.signal, signal.SIGHUP, signal.signal(signal.SIGHUP, signal.SIG_IGN))
        with movie_writer.Stops() as stops:
            stops.listen()
            self.assertEqual(signal.getsignal(signal.SIGTERM), stops.stop)
            os.kill(os.getpid(), signal.SIGHUP)
        self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)

    def test_no_frames_and_one_frame(self):
        with self.assertRaisesRegex(movie_writer.NotEncoded, "could not write the movie"):
            self.write([], name="none")
        self.assertEqual(self.left(), [])
        self.write([7], name="one")
        self.assertEqual((self.out / "film.mp4").read_bytes(), picture(7).tobytes())

    def test_ffmpeg_that_cannot_start(self):
        encoder = encode.Encoder("libx264", "libx264", str(self.root / "missing"), "7.0")
        with self.assertRaisesRegex(movie_writer.NotEncoded, "No such file"), \
                movie_writer.MovieWriter(ordered_v1, self.root / "film.mp4", 30, SIZE, encoder):
            self.fail("the block must not begin")

    def test_odd_sizes_are_refused_before_ffmpeg_starts(self):
        """FFmpeg stops at an odd size in an MP4, and in ProRes an odd width gets a wrong last column."""
        nothing = mock.patch.object(subprocess, "Popen", side_effect=AssertionError("FFmpeg was started"))
        for name, codec, encoder in (("film.mp4", "h264", "libx264"), ("film.mov", "prores", "prores_ks")):
            choice = encode.Encoder(encoder, encoder, str(self.root / "missing"), "7.0")
            for size in ((161, 90), (160, 91), (161, 91)):
                words = f"even width and height, in MP4 and in ProRes. {size[0]}x{size[1]} does not fit"
                with self.subTest(name, size=size), nothing:
                    with self.assertRaisesRegex(ValueError, words):
                        movie_writer.MovieWriter(ordered_v1, self.root / name, 30, size, choice)
                    with self.assertRaisesRegex(ValueError, words):
                        encode.write(self.root / name, iter(()), 30, *size, codec)

    def test_an_older_movie_stays(self):
        (self.root / "film.mp4").write_text("older")
        self.install(WHOLE)
        encoder = encode.select("h264", None, *SIZE, 30)
        with self.assertRaisesRegex(movie_writer.NotEncoded, "Keeping existing movie"), \
                movie_writer.MovieWriter(ordered_v1, self.root / "film.mp4", 30, SIZE, encoder):
            self.fail("the block must not begin")
        self.assertEqual((self.root / "film.mp4").read_text(), "older")


@unittest.skipUnless(BRIDGE.is_dir(), "the Linux engine package has no Bridge")
class Launcher(Case):
    def launch(self, *args, **more):
        said, errors, code = io.StringIO(), io.StringIO(), 0
        earlier = set((self.root / "takes").glob("*"))
        with redirect_stdout(said), redirect_stderr(errors):
            try:
                launch(self.root, *args, **more)
            except SystemExit as exc:
                code = exc.code
        new = sorted(set((self.root / "takes").glob("*")) - earlier)
        return code, said.getvalue(), errors.getvalue(), new[0] if new else None

    def pictures(self, movie):
        """The MD5 of every decoded frame."""
        done = subprocess.run([encode.ffmpeg(), "-nostdin", "-v", "error", "-i", str(movie), "-f", "framemd5", "-"],
                              capture_output=True, text=True, check=True, timeout=60)
        return [line.split()[-1] for line in done.stdout.splitlines() if not line.startswith("#")]

    def test_same_movie_as_from_pngs(self):
        """With one thread. With more, libx264 makes another movie each time, from the same PNGs too."""
        command = encode.command
        single = mock.patch.object(encode, "command", lambda *a: [*(c := command(*a))[:-1], "-threads", "1", c[-1]])
        single.start()
        self.addCleanup(single.stop)
        code, _, errors, usual = self.launch("preview")
        self.assertEqual((code, errors), (0, ""))
        code, said, errors, direct = self.launch("preview", "--no-pngs")
        self.assertEqual((code, errors), (0, ""))
        name = "Bridge-6fps.mp4"
        self.assertEqual(sorted(p.name for p in direct.iterdir()), [name, "receipt.json", "settings.json"])
        self.assertIn(str(direct / name), said.splitlines())
        self.assertEqual((usual / name).read_bytes(), (direct / name).read_bytes())
        one, two = self.pictures(usual / name), self.pictures(direct / name)
        self.assertEqual(len(one), 48)
        self.assertEqual(one, two)
        self.assertGreater(len(set(one)), 40)

        old, new = (json.loads((take / "receipt.json").read_text()) for take in (usual, direct))
        self.assertNotIn("pngs", old)
        self.assertEqual(len(list(usual.glob("F*.png"))), 48)
        self.assertEqual((new["pngs"], new["movie"], new["png_writers"], new["png_level"]), (False, name, None, None))
        self.assertEqual((new["encoder"], new["denied"], len(new["resources"])), ("libx264", [], 17))
        self.assertEqual([e["frame"] for e in new["frames"]], [e["frame"] for e in old["frames"]])
        self.assertNotIn(".png", json.dumps(new["frames"]))
        for entry in new["frames"]:
            self.assertEqual(entry["rgb_sha256"], sha256(picture(entry["frame"], 360, 640).tobytes()).hexdigest())
        spent = new["draw_frames_s"] + new["wait_encoder_s"] + new["finish_movie_s"]
        self.assertAlmostEqual(new["wait_encoder_s"], sum(e["wait_s"] for e in new["frames"]))
        self.assertLessEqual(spent, new["elapsed_s"])

    def test_who_needs_pngs_says_so(self):
        import compare
        code, _, _, take = self.launch("preview", "--no-pngs")
        self.assertEqual(code, 0)
        with self.assertRaisesRegex(ValueError, "--no-pngs.* no pictures to encode again"):
            encode.from_take(take)
        done = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "linux/encode.py"), str(take)],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 1)
        self.assertRegex(done.stderr, r"^MP4 export failed: This take was made with --no-pngs\.[^\n]*\n$")
        receipt = json.loads((take / "receipt.json").read_text())
        with mock.patch("reach.resources.inputs", return_value=receipt["resources"]), \
                self.assertRaisesRegex(ValueError, "was made with --no-pngs. The comparison shows PNGs"):
            compare.read(take, {"kit": "kit"})

    def test_options_that_need_pngs(self):
        for args, words in ((("photo",), "--format mp4"), (("still",), "--format mp4"), (("gate",), "--format mp4"),
                            (("preview", "--format", "png"), "--format mp4"),
                            (("preview", "--format", "webm"), "--format mp4"),
                            (("preview", "--format", "both"), "--format mp4"),
                            (("preview", "--png-writers", "2"), "--png-writers"),
                            (("preview", "--png-level", "1"), "--png-level")):
            with self.subTest(args):
                code, _, errors, take = self.launch(*args, "--no-pngs")
                self.assertEqual((code, take), (2, None))
                self.assertIn("error: --no-pngs", errors)
                self.assertIn(words, errors)

    def test_a_size_that_does_not_fit_stops_before_anything_starts(self):
        with mock.patch.object(encode, "check_size", side_effect=ValueError("does not fit")), \
                mock.patch.object(encode, "select", side_effect=AssertionError):
            self.assertEqual(self.launch("preview", "--no-pngs"), (1, "", "does not fit\n", None))

    def test_ffmpeg_that_dies_leaves_one_message_and_no_receipt(self):
        """FFmpeg's thread removes its folder while the audit watches. That is no stray file."""
        self.install(f'/usr/bin/head -c {640*360*3*5} >"$last"; echo "No space left on device" >&2; exit 1')
        code, _, errors, take = self.launch("preview", "--no-pngs")
        self.assertEqual(code, 1)
        self.assertRegex(errors, r"^FFmpeg could not write the movie with libx264 and stopped near frame \d+\. "
                                 r"No space left on device\nThis take is incomplete\. It has neither a movie nor PNGs\.\n$")
        self.assertEqual(list(take.iterdir()), [])

    def test_the_audit_is_as_strict_as_before(self):
        """No process, no other file and no listing of other folders while the flight is drawn."""
        import bridge
        for name, stray in (("process", lambda: subprocess.run(["/bin/true"])),
                            ("file", lambda: (self.root / "stray").read_bytes()),
                            ("folder", lambda: os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)),
                            ("movie", lambda: next((self.root / "takes").glob("*/.movie-*/*.mp4")).read_bytes())):
            (self.root / "stray").write_text("x")
            made = []
            def before():
                if name == "movie":  # the FFmpeg here opens its file at once
                    while not list((self.root / "takes").glob("*/.movie-*/*.mp4")):
                        sleep(.01)
                try:
                    stray()
                except PermissionError as exc:
                    made.append(exc)
            self.install(WHOLE)
            with self.subTest(name), self.assertRaisesRegex(RuntimeError, "Resource audit failed"):
                try:
                    self.launch("preview", "--no-pngs", before=before)
                finally:
                    take = max((self.root / "takes").glob("*"), key=lambda p: p.stat().st_mtime_ns)
                    self.assertEqual([p.name for p in take.iterdir()], ["Incomplete.html"])
            self.assertEqual(len(made), 1)
        self.assertTrue(bridge.check)

    def test_default_path_is_untouched(self):
        """Without --no-pngs the receipt, the PNGs and an interrupt are what they were."""
        def make(k, *size):
            if k == 30:
                raise KeyboardInterrupt
            return picture(k, *size)
        before = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
        with mock.patch.object(movie_writer, "MovieWriter", side_effect=AssertionError), \
                mock.patch.object(movie_writer.Stops, "listen", side_effect=AssertionError):
            with self.assertRaises(KeyboardInterrupt):
                self.launch("preview", make=make)
            code, said, errors, take = self.launch("preview", "--format", "png")
        self.assertEqual((code, errors), (0, ""))
        self.assertRegex(said, r"Rendered in [\d.]+s including setup and PNGs · [\d.]+s drawing frames\n$")
        receipt = json.loads((take / "receipt.json").read_text())
        self.assertEqual(list(receipt), [
            "device", "setup", "frames", "mode", "fps", "scene", "kit", "backend", "platform", "software_rasteriser",
            "manifest", "pins_sha256", "resources", "denied", "elapsed_s", "png_writers", "png_level", "draw_frames_s",
            "peak_rss_bytes"])
        self.assertEqual(list(receipt["frames"][0]), ["frame", "png", "samples", "draw_s", "save_s"])
        SAVE(self.root / "core.png", picture(5, 360, 640))
        self.assertEqual((take / "F005.png").read_bytes(), (self.root / "core.png").read_bytes())
        self.assertEqual((signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)), before)


CHILD = """
import signal, sys
from pathlib import Path
from time import sleep
root, mode, *paths = sys.argv[1:]
sys.path[:0] = paths
signal.signal(signal.SIGINT, signal.default_int_handler)
import encode, test_movie_writer
root = Path(root)
encode.BIN = root / "bin"
def make(k, *size):
    if k == 60:
        print("DRAWING", flush=True)
    if mode == "drawing":
        sleep(.05)
    return test_movie_writer.picture(k, *size)
test_movie_writer.launch(root, "preview", "--no-pngs", make=make)
"""


@unittest.skipUnless(BRIDGE.is_dir(), "the Linux engine package has no Bridge")
class Interrupted(Case):
    """A launcher of its own, stopped from outside as by a terminal, kill or timeout."""

    def stop(self, number, group, mode, body=None, again=False):
        if body:
            self.install(body)
        root = self.root / f"{mode}-{number}-{group}-{again}"
        root.mkdir()
        paths = [str(ROOT / p) for p in ("linux", "linux/lib", "linux/tests")] + [str(BRIDGE), str(ROOT / "mac")]
        child = subprocess.Popen([sys.executable, "-I", "-B", "-c", CHILD, str(root), mode, *paths],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            while (line := child.stdout.readline()) != "DRAWING\n":
                self.assertTrue(line, "the flight ended early")
            sleep(.3 if mode == "drawing" else 1.5)
            self.assertEqual(len(list(root.glob("takes/*/.movie-*"))), 1)
            start = monotonic()
            for _ in range(1 + again):
                (os.killpg if group else os.kill)(child.pid, number)
                sleep(.02)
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
        self.assertEqual(child.returncode, 128 + number)
        self.assertEqual(errors, "\nStopped. This take is incomplete.\n")
        self.assertEqual([list(take.iterdir()) for take in root.glob("takes/*")], [[]])
        self.assertEqual(self.running(), [])

    def test_while_drawing(self):
        """Ctrl-C reaches FFmpeg too, kill and timeout only the launcher."""
        for number, group in ((signal.SIGINT, True), (signal.SIGINT, False), (signal.SIGTERM, False), (signal.SIGTERM, True),
                              (signal.SIGHUP, False), (signal.SIGHUP, True)):
            with self.subTest(number.name, group=group):
                self.stop(number, group, "drawing")

    def test_closed_terminal(self):
        """The real thing: the launcher runs in a terminal that goes away, so its last words reach nobody."""
        import fcntl
        import pty
        import termios
        root = self.root / "terminal"
        root.mkdir()
        paths = [str(ROOT / p) for p in ("linux", "linux/lib", "linux/tests")] + [str(BRIDGE), str(ROOT / "mac")]
        master, slave = pty.openpty()
        child = subprocess.Popen([sys.executable, "-I", "-B", "-c", CHILD, str(root), "drawing", *paths], stdin=slave,
                                 stdout=slave, stderr=slave, start_new_session=True,
                                 preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0))
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        os.close(slave)
        said = b""
        try:
            while b"DRAWING" not in said:
                said += os.read(master, 4096)
        finally:
            os.close(master)
        self.assertEqual(child.wait(30), 128 + signal.SIGHUP)
        self.assertEqual([list(take.iterdir()) for take in root.glob("takes/*")], [[]])

    def test_pressed_twice(self):
        self.stop(signal.SIGINT, True, "drawing", again=True)

    def test_while_waiting_for_an_ffmpeg_that_does_not_read(self):
        frame = 640*360*3
        self.stop(signal.SIGINT, False, "waiting", f'trap "" INT; /usr/bin/head -c {frame*10} >"$last"; exec /bin/sleep 600')

    def test_while_ffmpeg_finishes(self):
        self.stop(signal.SIGTERM, False, "finishing", f"{WHOLE}; exec /bin/sleep 600")


if __name__ == "__main__":
    unittest.main()
