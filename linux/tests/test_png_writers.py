"""PNG writers of the Bridge flight. Nothing here draws: a stand-in hands ready frames to Core's own loop.

Added 2026-12-24 by qxp1X, unofficial Linux work.
"""
from contextlib import redirect_stderr, redirect_stdout
import errno
import io
import json
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from threading import Lock, enumerate as threads, get_ident, main_thread
from time import sleep
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image

import png_writers
from ashen_core import ordered_v1

ROOT = Path(__file__).resolve().parents[2]
BRIDGE = ROOT / "Ashen Bridge" / "Bridge"
SAVE = ordered_v1.save_png


def picture(k, height=90, width=160):
    """Smooth, with noise in it, and different for every frame."""
    ramp = np.add.outer(np.arange(height)*2, np.arange(width))[..., None]*(1, 2, 3)
    noise = np.random.default_rng(k).integers(0, 12, (height, width, 3))
    return (ramp + noise + 5*k).astype(np.uint8)


class Display:
    """The part of a framebuffer that ordered_v1.render uses."""
    def __init__(self, height, width):
        self.shape, self.rgb = (height, width), None

    def use(self): pass
    def clear(self, depth): pass
    def read(self, components, alignment): return self.rgb[::-1].tobytes()


class Frames:
    """A renderer and a pack in one. Frame k is picture(k), or what `make` returns."""
    version, prepare = 1, ()

    def __init__(self, height=90, width=160, make=picture):
        self.height, self.width, self.make = height, width, make
        self.device, self.ctx = {"name": "stand-in"}, mock.Mock(error="GL_NO_ERROR")
        self.resolved = Display(height, width)
        self.drawn = []
        self.stages = (self.draw,)

    def bind(self, host): pass
    def samples(self, k): return (ordered_v1.Sample(k),)

    def draw(self, sample):
        self.drawn.append(int(sample.seconds))
        self.resolved.rgb = self.make(int(sample.seconds), self.height, self.width)

    def __enter__(self): return self
    def __exit__(self, *_): pass


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def tearDown(self):
        self.assertIs(ordered_v1.save_png, SAVE)
        self.assertEqual([t.name for t in threads() if t.name.startswith("png")], [])

    def render(self, count, frames, scene=None, name="take", level=None):
        out = self.root / name
        out.mkdir()
        scene = scene or Frames()
        with png_writers.Writers(ordered_v1, count, level) as pngs:
            trace = ordered_v1.render(scene, scene, [(k, out / f"F{k:03}.png") for k in frames])
        return out, trace, pngs

    def assert_only_whole_files(self, out, missing=()):
        """Whatever is in the folder is a finished PNG with the right pixels."""
        for path in out.iterdir():
            self.assertRegex(path.name, r"^F\d{3}\.png$")
            self.assertNotIn(path.name, missing)
            with Image.open(path) as image:
                np.testing.assert_array_equal(np.asarray(image), picture(int(path.stem[1:])))


class Order(Case):
    def test_same_files_as_one_after_the_other(self):
        frames = range(3, 27)
        alone, scene = self.root / "alone", Frames()
        alone.mkdir()
        ordered_v1.render(scene, scene, [(k, alone / f"F{k:03}.png") for k in frames])
        names = [f"F{k:03}.png" for k in frames]
        for count in (1, 2, 4, 7):
            with self.subTest(writers=count):
                out, trace, pngs = self.render(count, frames, name=f"with-{count}")
                self.assertEqual([entry["png"] for entry in trace["frames"]], names)
                self.assertEqual(sorted(p.name for p in out.iterdir()), names)
                self.assertEqual(len(pngs.seconds), len(names))
                self.assert_only_whole_files(out)
                for name in names:
                    self.assertEqual((out / name).read_bytes(), (alone / name).read_bytes())

    def test_same_bytes_at_1080p(self):
        out, _, _ = self.render(2, [7], Frames(1080, 1920))
        SAVE(self.root / "core.png", picture(7, 1080, 1920))
        self.assertEqual((out / "F007.png").read_bytes(), (self.root / "core.png").read_bytes())

    def test_level_changes_the_file_and_not_the_pixels(self):
        frames, size = range(6), {}
        for level in (None, 1, 9):
            out, _, _ = self.render(2, frames, name=f"level-{level}", level=level)
            self.assertEqual(len(list(out.iterdir())), len(frames))
            self.assert_only_whole_files(out)
            size[level] = sum(p.stat().st_size for p in out.iterdir())
        self.assertGreater(size[1], size[None])
        self.assertLessEqual(size[9], size[None])
        SAVE(self.root / "core.png", picture(3))
        self.assertEqual((self.root / "level-None/F003.png").read_bytes(), (self.root / "core.png").read_bytes())
        self.assertNotEqual((self.root / "level-1/F003.png").read_bytes(), (self.root / "core.png").read_bytes())

    def test_times_stay_with_their_frames_when_files_finish_out_of_order(self):
        done, slow = [], (0, 4, 5)
        def save(path, rgb):
            k = int(path.stem[1:])
            sleep(.15 if k in slow else 0)
            SAVE(path, rgb)
            done.append(k)
        with mock.patch.object(ordered_v1, "save_png", save):
            out, _, pngs = self.render(4, range(10))
        self.assertNotEqual(done, sorted(done))
        self.assertGreaterEqual(min(pngs.seconds[k] for k in slow), .15)
        self.assertLess(min(pngs.seconds), .15)
        self.assertEqual(len(list(out.iterdir())), 10)

    def test_frames_in_memory_are_bounded(self):
        lock, saved, most = Lock(), [], 0
        scene = Frames()
        def save(path, rgb):
            sleep(.01)
            with lock:
                saved.append(path)
        def make(k, *size):
            nonlocal most
            with lock:
                most = max(most, len(scene.drawn)-1-len(saved))  # handed over and not yet written
            return picture(k, *size)
        scene.make = make
        for count in (1, 3):
            with self.subTest(writers=count), mock.patch.object(ordered_v1, "save_png", save):
                saved.clear(), scene.drawn.clear()
                most = 0
                self.render(count, range(40), scene, f"bound-{count}")
                self.assertEqual(len(saved), 40)
                self.assertGreater(most, count)
                self.assertLessEqual(most, count + png_writers.SPARE)


def full_disk_at(name):
    """Core's save_png, but Pillow writes one file to a device that is always full."""
    def save(path, rgb):
        if path.name != name:
            return SAVE(path, rgb)
        here = get_ident()  # the other threads keep their own files
        full = SimpleNamespace(open=lambda file, mode: open("/dev/full" if get_ident() == here else file, mode))
        with mock.patch.object(Image, "builtins", full):
            SAVE(path, rgb)
    return save


class Trouble(Case):
    def test_full_disk_in_the_middle(self):
        for count in (1, 4):
            with self.subTest(writers=count):
                scene, name = Frames(), f"full-{count}"
                with mock.patch.object(ordered_v1, "save_png", full_disk_at("F006.png")), \
                        self.assertRaisesRegex(png_writers.NotSaved, r"F006\.png: No space left on device") as caught:
                    self.render(count, range(60), scene, name)
                self.assertEqual(caught.exception.__cause__.errno, errno.ENOSPC)
                self.assertLessEqual(len(scene.drawn), 6 + count + png_writers.SPARE + 2)
                self.assert_only_whole_files(self.root / name, missing=("F006.png",))

    def test_full_disk_at_the_last_frame(self):
        with mock.patch.object(ordered_v1, "save_png", full_disk_at("F007.png")), \
                self.assertRaisesRegex(png_writers.NotSaved, r"F007\.png"):
            self.render(4, range(8))
        self.assertEqual(len(list((self.root / "take").iterdir())), 7)

    def test_full_disk_with_a_level(self):
        level = png_writers.compressed
        def full(number):
            def save(path, rgb):
                with mock.patch.object(Image, "builtins", SimpleNamespace(open=lambda file, mode: open("/dev/full", mode))):
                    level(number)(path, rgb)
            return save
        with mock.patch.object(png_writers, "compressed", full), \
                self.assertRaisesRegex(png_writers.NotSaved, r"F000\.png: No space left on device"):
            self.render(1, range(9), level=1)
        self.assertEqual(list((self.root / "take").iterdir()), [])

    def test_interrupt_leaves_no_partial_file(self):
        def make(k, *size):
            if k == 12:
                raise KeyboardInterrupt
            return picture(k, *size)
        def slow(path, rgb):
            sleep(.05)
            SAVE(path, rgb)
        with mock.patch.object(ordered_v1, "save_png", slow), self.assertRaises(KeyboardInterrupt):
            self.render(3, range(40), Frames(make=make))
        self.assert_only_whole_files(self.root / "take")

    def interrupted(self, frames, ready, scene):
        """Press Ctrl-C while one thread writes the first frame and the drawing thread waits for it."""
        def save(path, rgb):
            if path.name == "F000.png":
                while not ready():
                    sleep(.001)
                sleep(.05)  # time to reach the wait
                signal.pthread_kill(main_thread().ident, signal.SIGINT)
                sleep(.05)
            SAVE(path, rgb)
        before = signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with mock.patch.object(ordered_v1, "save_png", save), self.assertRaises(KeyboardInterrupt):
                self.render(1, frames, scene)
        finally:
            signal.signal(signal.SIGINT, before)
        self.assertTrue((self.root / "take/F000.png").is_file())
        self.assert_only_whole_files(self.root / "take")

    def test_interrupt_while_the_queue_is_full(self):
        scene, held = Frames(), 1 + png_writers.SPARE + 1
        self.interrupted(range(40), lambda: len(scene.drawn) == held, scene)
        self.assertEqual(len(scene.drawn), held)

    def test_interrupt_at_the_end_of_the_block(self):
        scene, ending, leave = Frames(), [], png_writers.Writers.__exit__
        def noted(self, *error):
            ending.append(True)
            return leave(self, *error)
        with mock.patch.object(png_writers.Writers, "__exit__", noted):
            self.interrupted(range(3), lambda: ending, scene)
        self.assertEqual(len(scene.drawn), 3)

    def test_other_errors_in_a_thread_pass_through(self):
        """Only a failed write becomes NotSaved. Running out of memory, for one, stays what it is."""
        def save(path, rgb):
            if path.name == "F004.png":
                raise MemoryError
            SAVE(path, rgb)
        for frames in (range(40), range(5)):  # in the middle, and as the last frame
            with self.subTest(frames=len(frames)), mock.patch.object(ordered_v1, "save_png", save):
                scene, name = Frames(), f"memory-{len(frames)}"
                with self.assertRaises(MemoryError):
                    self.render(2, frames, scene, name)
                self.assertLessEqual(len(scene.drawn), 4 + 2 + png_writers.SPARE + 2)
                self.assert_only_whole_files(self.root / name, missing=("F004.png",))


class Default(unittest.TestCase):
    def test_number_of_writers(self):
        for processors, expected in ((None, 1), (1, 1), (2, 1), (3, 2), (5, 4), (64, 4)):
            with mock.patch("os.process_cpu_count", return_value=processors):
                self.assertEqual(png_writers.default(), expected)


@unittest.skipUnless(BRIDGE.is_dir(), "the Linux engine package has no Bridge")
class Package(Case):
    def test_these_tests_pass_without_bridge(self):
        """tools/package-linux.sh ships them without Ashen Bridge. In the copy this class is skipped too."""
        for part in ("linux", "mac", "Ashen Core/src"):
            shutil.copytree(ROOT / part, self.root / part, ignore=lambda folder, names: [
                n for n in names if not (Path(folder) / n).is_dir() and not n.endswith((".py", ".glsl"))])
        code = ("import sys, unittest; sys.path[:0] = sys.argv[1:4]; sys.path.append(sys.argv[4]); "
                "done = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName('test_png_writers')); "
                "sys.exit(not done.wasSuccessful())")
        paths = [str(self.root / p) for p in ("linux", "linux/lib", "linux/tests", "mac")]
        done = subprocess.run([sys.executable, "-I", "-B", "-c", code, *paths], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertRegex(done.stderr, r"OK \(skipped=\d+\)")


@unittest.skipUnless(BRIDGE.is_dir(), "the Linux engine package has no Bridge")
class Launcher(Case):
    """bridge.main with its audit, its receipt and its exit code. Only the drawing is a stand-in."""
    def setUp(self):
        super().setUp()
        import bridge
        self.bridge = bridge
        self.resources = [self.root / f"resource-{i}" for i in range(17)]
        for path in self.resources:
            path.write_bytes(b"x")

    def launch(self, *args, make=picture):
        def read_all():
            for path in self.resources:
                path.read_bytes()
        scene = Frames(1080, 1920, make)
        scene.prepare = (read_all,)
        scene.paths, scene.report = {p.name: p for p in self.resources}, {}
        said, errors = io.StringIO(), io.StringIO()
        with mock.patch.object(self.bridge, "BASE", self.root), \
                mock.patch.object(self.bridge, "verify", return_value={"kit": "kit", "manifest": "manifest"}), \
                mock.patch.object(self.bridge, "flight", return_value=scene), \
                mock.patch("ashen_core.Renderer", return_value=scene), \
                mock.patch("gl.describe", return_value=("stand-in", False)), \
                mock.patch("gl.nvidia_egl_hint", return_value=None), \
                mock.patch("sys.pycache_prefix", None), redirect_stdout(said), redirect_stderr(errors):
            code = 0
            try:
                self.bridge.main(["gate", *args])
            except SystemExit as exc:
                code = exc.code
        return code, errors.getvalue(), sorted((self.root / "takes").glob("*/*"))

    def test_receipt(self):
        code, errors, files = self.launch("--png-writers", "2")
        self.assertEqual((code, errors), (0, ""))
        receipt = json.loads(files[-2].read_text())
        self.assertEqual([p.name for p in files], [e["png"] for e in receipt["frames"]] + ["receipt.json", "settings.json"])
        self.assertEqual((len(receipt["frames"]), receipt["png_writers"], receipt["denied"]), (3, 2, []))
        self.assertIsNone(receipt["png_level"])
        # Compressing 1080p takes far longer than handing it over.
        self.assertGreater(min(e["save_s"] for e in receipt["frames"]), .02)

    def test_level_in_the_receipt(self):
        code, errors, files = self.launch("--png-level", "1")
        self.assertEqual((code, errors), (0, ""))
        self.assertEqual(json.loads(files[-2].read_text())["png_level"], 1)
        with Image.open(files[0]) as image:
            np.testing.assert_array_equal(np.asarray(image), picture(int(files[0].stem[1:]), 1080, 1920))

    def test_failed_file_ends_with_an_error_and_no_receipt(self):
        """The kernel refuses the write in the middle of the second file, as on a full disk."""
        noisy = []
        def make(k, height, width):
            noisy.append(k)
            if len(noisy) == 2:
                return np.random.default_rng(1).integers(0, 256, (height, width, 3), np.uint8)
            return np.full((height, width, 3), k % 256, np.uint8)
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, hard))
        try:
            code, errors, files = self.launch("--png-writers", "2", make=make)
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        name = f"F{noisy[1]:03}.png"
        self.assertEqual(code, 1)
        self.assertRegex(errors, rf"^Could not save {name}: File too large\. This take is incomplete\.\n$")
        self.assertTrue({p.name for p in files} <= {f"F{k:03}.png" for k in noisy} - {name}, files)

    def test_other_errors_leave_no_receipt(self):
        with mock.patch.object(ordered_v1, "save_png", side_effect=MemoryError), self.assertRaises(MemoryError):
            self.launch()
        self.assertEqual(list((self.root / "takes").glob("*/*")), [])

    def test_wrong_options(self):
        for option, wrong in (("--png-writers", "0"), ("--png-writers", "17"), ("--png-writers", "many"),
                              ("--png-level", "0"), ("--png-level", "10")):
            code, errors, files = self.launch(option, wrong)
            self.assertEqual((code, files), (2, []))
            self.assertIn(option, errors)


if __name__ == "__main__":
    unittest.main()
