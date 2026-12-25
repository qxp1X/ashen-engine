"""How the Bridge launcher saves its pictures. A stand-in hands ready frames to Core's own loop, so nothing here draws."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import signal
import sys
import tempfile
from threading import Event, Lock, get_ident, main_thread
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "linux") not in sys.path:
    sys.path.insert(0, str(ROOT / "linux"))

import bridge
from ashen_core import ordered_v1

SAVE = ordered_v1.save_png


def picture(k, height=90, width=160):
    """Different for every frame, with noise in it."""
    ramp = np.add.outer(np.arange(height)*2, np.arange(width))[..., None]*(1, 2, 3)
    return (ramp + np.random.default_rng(k).integers(0, 12, (height, width, 3)) + 5*k).astype(np.uint8)


class Flight:
    """The renderer, its framebuffer and the pack in one. Frame k shows picture(k)."""
    version, prepare = 1, ()

    def __init__(self, height=90, width=160):
        self.height, self.width, self.device, self.ctx = height, width, {"name": "stand-in"}, Mock(error="GL_NO_ERROR")
        self.resolved, self.stages, self.drawn = self, (self.draw,), []

    def bind(self, host): pass
    def use(self): pass
    def clear(self, depth): pass
    def read(self, components, alignment): return self.rgb[::-1].tobytes()
    def samples(self, k): return (ordered_v1.Sample(k),)
    def __enter__(self): return self
    def __exit__(self, *_): pass

    def draw(self, sample):
        self.drawn.append(int(sample.seconds))
        self.rgb = picture(self.drawn[-1], self.height, self.width)


class Case(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name).resolve()

    def tearDown(self):
        self.assertIs(ordered_v1.save_png, SAVE)

    def render(self, count, save=SAVE, name="take", flight=None):
        """The files of `count` frames, and how long each took."""
        self.flight, self.out = flight or Flight(), self.root / name
        self.out.mkdir()
        with patch.object(ordered_v1, "save_png", save):
            with bridge.Saving(ordered_v1) as saved:
                ordered_v1.render(self.flight, self.flight, [(k, self.out / f"F{k:03}.png") for k in range(count)])
        return sorted(self.out.iterdir()), saved.seconds

    def assert_whole(self, missing=()):
        """What lies there is finished: no temporary file and no half picture."""
        for path in self.out.iterdir():
            self.assertRegex(path.name, r"^F\d{3}\.png$")
            self.assertNotIn(path.name, missing)
            with Image.open(path) as image:
                np.testing.assert_array_equal(np.asarray(image), picture(int(path.stem[1:])))


class Pictures(Case):
    def test_same_files_as_one_after_the_other(self):
        for count in (1, 25):
            with self.subTest(count=count):
                files, seconds = self.render(count, name=f"take-{count}")
                self.assertEqual([p.name for p in files], [f"F{k:03}.png" for k in range(count)])
                self.assertEqual(len(seconds), count)
                for k, path in enumerate(files):
                    SAVE(self.root / "alone.png", picture(k))
                    self.assertEqual(path.read_bytes(), (self.root / "alone.png").read_bytes())

    def test_the_next_frame_is_drawn_while_one_is_saved(self):
        drawn = Event()
        def save(path, rgb):
            if path.name == "F000.png" and not drawn.wait(10):
                raise TimeoutError("the second frame was not drawn")
            SAVE(path, rgb)
        flight = Flight()
        draw = flight.draw
        def noted(sample):
            draw(sample)
            if sample.seconds == 1:
                drawn.set()
        flight.stages = (noted,)
        self.assertEqual(len(self.render(3, save, flight=flight)[0]), 3)

    def test_frames_in_memory_are_bounded_and_times_stay_in_order(self):
        lock, saved, most = Lock(), [], []
        flight = Flight()
        def save(path, rgb):
            time.sleep(.1 if path.name == "F002.png" else .01)
            with lock:
                saved.append(path.name)
                most.append(len(flight.drawn)-len(saved)+1)
        _, seconds = self.render(40, save, flight=flight)
        self.assertNotEqual(saved, sorted(saved))
        self.assertGreaterEqual(seconds[2], .1)
        self.assertGreater(max(most), 1)
        self.assertLessEqual(max(most), 7)                      # six that are saved, and the one that is drawn


class Trouble(Case):
    def test_a_file_that_cannot_be_written_stops_the_flight(self):
        for bad, count, kind in ((6, 60, OSError(28, "No space left on device")), (7, 8, OSError(28, "No space left on device")), (3, 60, MemoryError())):
            def save(path, rgb):
                if path.name == f"F{bad:03}.png":
                    raise kind
                SAVE(path, rgb)
            with self.subTest(bad=bad, count=count), self.assertRaises(type(kind)) as caught:
                self.render(count, save, f"take-{bad}")
            self.assertIs(caught.exception, kind)
            self.assertLessEqual(len(self.flight.drawn), bad+8)
            self.assert_whole(missing=(f"F{bad:03}.png",))

    def test_an_interrupt_leaves_only_whole_files(self):
        """While the drawing thread waits for a free place, and while it waits for the last files."""
        for count in (40, 3):
            flight, full = Flight(), min(count, 7)
            def save(path, rgb):
                if path.name == "F000.png":
                    while len(flight.drawn) < full:
                        time.sleep(.001)
                    time.sleep(.1)
                    signal.pthread_kill(main_thread().ident, signal.SIGINT)
                    time.sleep(.1)
                SAVE(path, rgb)
            before = signal.signal(signal.SIGINT, signal.default_int_handler)
            try:
                with self.subTest(count=count), self.assertRaises(KeyboardInterrupt):
                    self.render(count, save, f"take-{count}", flight)
            finally:
                signal.signal(signal.SIGINT, before)
            self.assertEqual(len(flight.drawn), full)
            self.assertTrue((self.out / "F000.png").is_file())
            self.assert_whole()


class Launcher(Case):
    """bridge.main with its audit and its receipt."""

    def launch(self, save=SAVE):
        resources = [self.root / f"resource-{i}" for i in range(17)]
        for path in resources:
            path.write_bytes(b"x")
        def read_all():
            for path in resources:
                path.read_bytes()
        flight = Flight(1080, 1920)
        flight.prepare, flight.paths, flight.report = (read_all,), {p.name: p for p in resources}, {}
        settings = self.root / "settings.json"
        settings.write_text(json.dumps(dict(lower_metres=0, sun_xyz=[0, 0, 1], stone_rgb=[1, 1, 1], slate_blocks=False)))
        with patch.object(bridge, "BASE", self.root), patch.object(bridge, "verify", return_value={"kit": "kit", "manifest": "manifest"}), \
                patch.object(bridge, "flight", return_value=flight), patch("ashen_core.Renderer", return_value=flight), \
                patch("gl.describe", return_value=("stand-in", False)), patch("gl.nvidia_egl_hint", return_value=None), \
                patch.object(bridge, "PACK", self.root), patch.object(sys, "pycache_prefix", None), \
                patch.object(ordered_v1, "save_png", save), redirect_stdout(io.StringIO()):
            (self.root / "Original.json").write_bytes(settings.read_bytes())
            (self.root / "pins.json").write_text("{}")
            bridge.main(["gate"])

    def test_the_audit_allows_it_and_the_receipt_has_the_times_of_the_files(self):
        threads = set()
        def save(path, rgb):
            threads.add(get_ident())
            time.sleep(.2)
            SAVE(path, rgb)
        self.launch(save)
        take, = (self.root / "takes").iterdir()
        receipt = json.loads((take / "receipt.json").read_text())
        self.assertEqual(receipt["denied"], [])
        self.assertEqual(sorted(p.name for p in take.glob("F*")), [entry["png"] for entry in receipt["frames"]])
        self.assertGreaterEqual(min(entry["save_s"] for entry in receipt["frames"]), .2)
        self.assertNotIn(main_thread().ident, threads)

    def test_no_receipt_without_every_file(self):
        with self.assertRaises(OSError):
            self.launch(Mock(side_effect=OSError(28, "No space left on device")))
        self.assertEqual(list((self.root / "takes").glob("*/*")), [])


if __name__ == "__main__":
    unittest.main()
