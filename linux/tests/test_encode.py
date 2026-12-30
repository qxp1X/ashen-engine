"""Checks for movie export. Run with ./run.sh test. Real encodes use the CPU only.

Modified 2026-12-28 by qxp1X, unofficial Linux work: tests of movies that stop, wait or are refused.
"""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import weakref
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in ("mac", "linux/lib", "linux"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

import encode
import media

WIDTH, HEIGHT, FPS, FRAMES = 320, 180, 12, 30


def moving():
    """Frames in which every pixel changes."""
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    for i in range(FRAMES):
        yield np.dstack(((x + i*5) % 256, (y + i*3) % 256, (x + y + i*7) % 256)).astype(np.uint8)


def builds():
    """The bundled FFmpeg and the system's, if it is another one."""
    import imageio_ffmpeg
    return {str(Path(p).resolve()) for p in (imageio_ffmpeg.get_ffmpeg_exe(), shutil.which("ffmpeg", path=os.defpath))
            if p}


class Fresh(unittest.TestCase):
    """Every test gets its own folder and its own link folder, and leaves .build alone."""

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        for change in (patch.dict(os.environ), patch.object(encode, "BIN", self.folder / "linux-bin")):
            change.start()
            self.addCleanup(change.stop)
        for name in ("ASHEN_FFMPEG", "ASHEN_ENCODER"):
            os.environ.pop(name, None)
        self.forget()
        self.addCleanup(self.forget)

    def forget(self):
        encode.ffmpeg.cache_clear()


class InterruptedMovies(Fresh):
    def test_join_propagates_interrupted_input(self):
        source = self.folder / "shot.mp4"
        encode.write(source, [np.zeros((36, 64, 3), np.uint8)], 24, 64, 36)
        movie = self.folder / "whole.mp4"

        def broken():
            raise BrokenPipeError("input interrupted")
            yield

        # Bound the old deadlock where FFmpeg waited for stdin while
        # the parent waited for the end of its diagnostics.
        def timeout(*_):
            raise TimeoutError("join stalled")
        previous = signal.signal(signal.SIGALRM, timeout)
        signal.alarm(5)
        try:
            with self.assertRaisesRegex(BrokenPipeError, "input interrupted"):
                media.join([source], movie, sound=broken())
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        self.assertFalse(movie.exists())
        self.assertFalse(list(self.folder.glob(".media-*")))

    def test_draw_error_cannot_publish_a_partial_movie(self):
        def frames():
            yield next(moving())
            raise BrokenPipeError("draw interrupted")

        with self.assertRaisesRegex(BrokenPipeError, "draw interrupted"):
            encode.write(self.folder / "film.mp4", frames(), FPS, WIDTH, HEIGHT)
        self.assertFalse((self.folder / "film.mp4").exists())
        self.assertFalse(list(self.folder.glob(".movie-*")))

    def test_encoder_closing_early_cannot_publish_even_on_clean_exit(self):
        # Leave a nonempty output but close the input before accepting the frames.
        script = "import sys; open(sys.argv[1], 'wb').write(b'partial')"
        def command(temp, *_):
            return [sys.executable, "-I", "-c", script, str(temp)]

        with patch.object(encode, "command", command), self.assertRaisesRegex(RuntimeError, "stopped accepting frames"):
            encode.write(self.folder / "film.mp4", moving(), FPS, WIDTH, HEIGHT)
        self.assertFalse((self.folder / "film.mp4").exists())

    def test_a_system_without_files_in_memory(self):
        """What FFmpeg says goes to the disk there, and movies are made as ever."""
        with patch.object(os, "memfd_create", side_effect=OSError(38, "Function not implemented")):
            film = encode.write(self.folder / "film.mp4", moving(), FPS, WIDTH, HEIGHT)
            media.join([film], self.folder / "scored.mp4", np.zeros((120000, 2), np.float32))
            self.assertEqual(len(media.frame_index(self.folder / "scored.mp4")[1]), FRAMES)
            with patch.object(encode, "command", return_value=[sys.executable, "-I", "-c", "import sys; sys.exit('the reason')"]), \
                    self.assertRaisesRegex(RuntimeError, "the reason$"):
                encode.write(self.folder / "bad.mp4", moving(), FPS, WIDTH, HEIGHT)

    def test_large_diagnostic_before_input(self):
        # The alarm bounds this regression test if the two pipes ever deadlock again.
        script = """
import signal, sys
signal.alarm(5)
sys.stderr.write("x" * (2**21) + "encoder detail")
sys.stderr.flush()
signal.alarm(0)
sys.stdin.buffer.read()
sys.exit(1)
"""
        with patch.object(encode, "command", return_value=[sys.executable, "-I", "-c", script]):
            with self.assertRaisesRegex(RuntimeError, "encoder detail") as caught:
                encode.write(self.folder / "film.mp4", moving(), FPS, WIDTH, HEIGHT)
        self.assertLess(len(str(caught.exception)), 9000)
        self.assertFalse((self.folder / "film.mp4").exists())


    def test_a_full_disk_is_named(self):
        """What FFmpeg says would be lost in a file beside the movie."""
        script = "import sys; sys.stdin.buffer.read(1); sys.exit('No space left on device')"
        source = encode.write(self.folder / "shot.mp4", moving(), FPS, WIDTH, HEIGHT)
        temporary, popen = tempfile.TemporaryFile, subprocess.Popen

        def full(*args, dir=None, **options):
            return open(os.devnull, "r+b", buffering=0) if dir else temporary(*args, **options)

        def stopped(args, **options):
            return popen([sys.executable, "-I", "-c", script] if "stdin" in options else args, **options)

        for name, make in (("film.mp4", lambda path: encode.write(path, moving(), FPS, WIDTH, HEIGHT)),
                           ("scored.mp4", lambda path: media.join([source], path, np.zeros((120000, 2), np.float32)))):
            with self.subTest(name), patch.object(tempfile, "TemporaryFile", full), \
                    patch.object(subprocess, "Popen", stopped), self.assertRaisesRegex(RuntimeError, "No space left on device$"):
                make(self.folder / name)
            self.assertFalse((self.folder / name).exists())

    def test_ctrl_c_ends_an_encoder_that_finishes_its_file(self):
        script = "import sys, time; sys.stdin.buffer.read(); time.sleep(20)"
        source = encode.write(self.folder / "shot.mp4", moving(), FPS, WIDTH, HEIGHT)
        popen, started = subprocess.Popen, []

        def slow(args, **options):
            if "stdin" not in options:
                return popen(args, **options)
            started.append(popen([sys.executable, "-I", "-c", script], **options))
            signal.setitimer(signal.ITIMER_REAL, 1)
            return started[-1]

        def interrupt(*_):
            raise KeyboardInterrupt

        self.addCleanup(signal.signal, signal.SIGALRM, signal.signal(signal.SIGALRM, interrupt))
        for name, make in (("film.mp4", lambda path: encode.write(path, moving(), FPS, WIDTH, HEIGHT)),
                           ("scored.mp4", lambda path: media.join([source], path, np.zeros((120000, 2), np.float32)))):
            with self.subTest(name):
                with patch.object(subprocess, "Popen", slow), self.assertRaises(KeyboardInterrupt):
                    make(self.folder / name)
                self.addCleanup(started[-1].kill)
                self.assertEqual(started[-1].wait(5), -signal.SIGKILL)


class DrawingAhead(Fresh):
    """Studio draws the next frame while FFmpeg takes the last one."""

    def ffmpeg(self, first):
        """The real FFmpeg, which does something `first`. It takes frames that no pipe can hold."""
        real = encode.command
        return patch.object(encode, "command", lambda *args: [sys.executable, "-I", "-c", first + "; os.execv(sys.argv[1], sys.argv[1:])", *real(*args)])

    def test_the_next_frame_is_drawn_while_ffmpeg_waits(self):
        drawn = self.folder / "drawn"
        wait = f"import os, sys, time; end = time.time()+20\nwhile not os.path.exists({str(drawn)!r}):\n    time.sleep(.01)\n    if time.time() > end: sys.exit('the second frame was not drawn')\n1"
        frames = list(moving())
        def draw(t):
            if t:
                drawn.touch()
            return lambda: frames[round(t*FPS)]
        with self.ffmpeg(wait):
            encode.stream(self.folder / "film.mp4", draw, 3, FPS, WIDTH, HEIGHT)

    def test_the_movie_is_the_same_and_drawn_on_the_calling_thread(self):
        frames, threads = list(moving()), set()
        def draw(t):
            threads.add(threading.get_ident())
            def pixels():
                threads.add(threading.get_ident())
                return frames[round(t*FPS)]
            return pixels
        real = encode.command
        def one_thread(*args):                                  # with more, libx264 makes another file each time
            return [*(told := real(*args))[:-1], "-threads", "1", told[-1]]
        for count, name, codec in ((1, "one.mp4", {}), (2, "two.mp4", {}), (FRAMES, "h264.mp4", {}), (FRAMES, "hevc.mp4", {"hevc": True}), (9, "prores.mov", {})):
            with self.subTest(name), patch.object(encode, "command", one_thread):
                encode.stream(self.folder / name, draw, count, FPS, WIDTH, HEIGHT, **codec)
                plain = encode.write(self.folder / f"plain-{name}", frames[:count], FPS, WIDTH, HEIGHT, "hevc" if codec else "prores" if name.endswith("mov") else "h264")
                self.assertEqual((self.folder / name).read_bytes(), plain.read_bytes())
        self.assertEqual(threads, {threading.get_ident()})

    def test_two_frames_in_memory(self):
        alive = []
        def draw(t):
            def pixels():
                self.assertLessEqual(sum(one() is not None for one in alive), 2)
                image = np.full((HEIGHT, WIDTH, 3), round(t*FPS), np.uint8)
                alive.append(weakref.ref(image))
                return image
            return pixels
        encode.stream(self.folder / "film.mp4", draw, FRAMES, FPS, WIDTH, HEIGHT)

    def test_errors_of_both_sides(self):
        frames = list(moving())
        def broken(t):
            if t:
                raise BrokenPipeError("draw interrupted")
            return lambda: frames[0]
        stuck = "import time; time.sleep(15)"
        for first in ("import os, sys", stuck):                 # FFmpeg reads, or never does
            began = time.monotonic()
            with self.subTest(first):
                with self.ffmpeg(first), self.assertRaisesRegex(BrokenPipeError, "draw interrupted"):
                    encode.stream(self.folder / "film.mp4", broken, 9, FPS, WIDTH, HEIGHT)
                self.assertLess(time.monotonic()-began, 12)     # it was ended and not waited for
        for count in (1, 2, FRAMES):
            for first, words in (("sys.exit(3)", "stopped accepting frames early"), ("sys.exit('No space left on device')", "No space left on device")):
                with self.subTest(first, count=count), self.ffmpeg("import os, sys; " + first), self.assertRaisesRegex(RuntimeError, words):
                    encode.stream(self.folder / "film.mp4", lambda t: lambda: frames[round(t*FPS)], count, FPS, WIDTH, HEIGHT)
        self.assertEqual([p.name for p in self.folder.iterdir() if "film" in p.name or "movie" in p.name], [])

    def test_an_interrupt_ends_ffmpeg_too(self):
        """Sent to the program alone, while it draws and while it waits for an FFmpeg that takes nothing."""
        code = """
import signal, sys, time
import numpy as np
signal.signal(signal.SIGINT, signal.default_int_handler)
sys.path[:0] = sys.argv[3:]
import encode
from pathlib import Path
folder, slow = Path(sys.argv[1]), sys.argv[2] == "drawing"
encode.BIN = folder / "linux-bin"
if not slow:
    encode.command = lambda *_: [sys.executable, "-I", "-c", "import time; time.sleep(15)", str(folder)]
def draw(t):
    if t:
        print("second", flush=True)
        time.sleep(30*slow)
    return lambda: np.zeros((180, 320, 3), np.uint8)
encode.stream(folder / "film.mp4", draw, 99, 12, 320, 180)
"""
        for name in ("drawing", "waiting"):
            with self.subTest(name):
                folder = self.folder / name
                folder.mkdir()
                with subprocess.Popen([sys.executable, "-I", "-B", "-c", code, str(folder), name, str(ROOT / "linux"), str(ROOT / "mac")],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
                    try:
                        self.assertEqual(child.stdout.readline(), "second\n")
                        time.sleep(.3)
                        child.send_signal(signal.SIGINT)
                        errors = child.communicate(timeout=12)[1]   # sooner than an FFmpeg that nobody ends goes by itself
                    finally:
                        child.kill()
                self.assertIn("KeyboardInterrupt", errors.splitlines()[-1])
                self.assertEqual([p.name for p in folder.iterdir() if p.name != "linux-bin"], [])
                left = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True, check=True).stdout
                self.assertNotIn(str(folder), left)


class RefusedFrames(Fresh):
    def test_a_frame_that_opengl_refuses_ends_the_movie(self):
        """The driver says no in the middle, as a lost graphics card does. What lies in memory then is no picture."""
        from ashen_core import Renderer
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.camera((0, -6, 1), (0, 0, 1), 24)
        with Renderer(64, 36, 128, 1) as r:
            class Output:
                """Asks for whole numbers of a picture that has none, which is an error in OpenGL and writes nothing."""
                reads = 0

                def __getattr__(self, name, real=r.output):
                    return getattr(real, name)

                def read_into(self, pixels, real=r.output, **options):
                    self.reads += 1
                    real.read_into(pixels, **options, **{"dtype": "u1"} if self.reads == bad else {})

            for bad in (3, 5, None):
                r.output = Output()
                path = self.folder / f"film-{bad}.mp4"
                make = lambda: encode.stream(path, lambda t: r.still(stage.scene, stage.view, shadows=False), 5, 12, 64, 36)
                with self.subTest(bad=bad):
                    if bad is None:                             # an error before does not stay
                        make()
                        self.assertEqual(len(media.frame_index(path)[1]), 5)
                        continue
                    with self.assertRaisesRegex(RuntimeError, "OpenGL could not draw this frame .GL_INVALID_OPERATION"):
                        make()
                    self.assertEqual(r.output.reads, bad)
                    self.assertFalse(path.exists())
                    self.assertFalse(list(self.folder.glob(".movie-*")))


class FilmFades(unittest.TestCase):
    def test_fades_keep_rounding_and_title_order(self):
        from studio import reel
        # A partial last strip, a non-contiguous input and every RGB8 code.
        a = np.arange(211*331*3, dtype=np.uint8).reshape(211, 331, 3)
        b = a[::-1, ::-1]
        a.flags.writeable = b.flags.writeable = False
        word = dict(text="Light", size=.12, place="center", opacity=.75)
        for count in (1, 2):
            draws = [lambda i: lambda: a, lambda i: lambda: b][:count]
            layers = [dict(at=0, fade=None) for _ in draws]
            layers[-1]["fade"] = [0, 7]
            for i in (0, 3, 6):
                share = (i+1)/8
                for words in (False, True):
                    for dim in (None, [7, 9]):
                        task = dict(layers=layers, dim=dim, words=[dict(word, show=[0, 7, 0])] if words else [])
                        expected = a*np.float32(share)
                        if count == 2:
                            expected = a*np.float32(1-share)+b*np.float32(share)
                        if words:
                            expected = reel.over(np.rint(expected).astype(np.uint8), [reel.title(**word)])
                        expected = np.rint(expected*np.float32((6-i)/9 if dim else 1)).astype(np.uint8)
                        with self.subTest(count=count, frame=i, words=words, dim=dim):
                            actual = reel.blend(draws, task, i, False)()
                            self.assertEqual(actual.dtype, np.uint8)
                            self.assertTrue(actual.flags.c_contiguous)
                            np.testing.assert_array_equal(actual, expected)

    def test_crossfade_limits_float_workspace(self):
        import tracemalloc
        from studio import reel
        a = np.zeros((1080, 1920, 3), np.uint8)
        task = dict(layers=[dict(at=0, fade=None), dict(at=0, fade=[0, 23])], dim=None)
        draw = reel.blend([lambda i: lambda: a]*2, task, 7, False)
        if tracemalloc.is_tracing():
            self.skipTest("A tracing session is already active")
        tracemalloc.start()
        try:
            result = draw()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 2*result.nbytes)


class FilmPictures(Fresh):
    def test_a_raised_digit_in_a_name_is_no_number(self):
        from studio import film
        names = ["1²2.png", "2.png", "10.png"]
        for name in names:
            (self.folder / name).touch()
        found, left = film.pictures_in(self.folder)
        self.assertEqual([p.name for p in found], names)
        self.assertEqual(left, [])


class PacketIndex(unittest.TestCase):
    def test_metadata_keeps_final_presentation_duration_with_reordered_packets(self):
        # Two packets share the last presentation time. Neither is last in decode order.
        lines = [b"#media_type 0: video\n", b"#media_type 1: audio\n",
                 b"#tb 0: 1/1000\n", b"#dimensions 0: 64x36\n", b"#codec_id 0: h264\n",
                 b"0, 0, 120, 40, 1\n", b"0, 1, 0, 40, 1\n", b"1, 0, 500, 10, 1\n",
                 b"0, 2, 120, 10, 1\n", b"0, 3, 40, 80, 1\n"]
        for indexed in (False, True):
            with self.subTest(indexed=indexed):
                data = media._timestamps(iter(lines), indexed)
                found, times, clock, _ = media._index(*data, b"")
                self.assertEqual((found["frames"], found["fps"], clock), (4, 25, 1000))
                self.assertAlmostEqual(found["seconds"], .13)
                self.assertTrue(found["sound"])
                expected = [0, .04, .12, .12] if indexed else [0, .12]
                np.testing.assert_array_equal(times, expected)


class RealMovies(Fresh):
    def test_release_frame_before_drawing_the_next(self):
        def frames():
            for i in range(3):
                pixels = np.full((HEIGHT, WIDTH, 3), i * 80, np.uint8)
                previous = weakref.ref(pixels)
                yield pixels
                del pixels
                self.assertIsNone(previous(), "writer retained the previous frame")

        encode.write(self.folder / "film.mp4", frames(), FPS, WIDTH, HEIGHT)

    def test_film_reads_only_the_center_crop(self):
        from studio.reel import Layer
        movie = encode.write(self.folder / "clip.mp4", moving(), FPS, WIDTH, HEIGHT)
        # Both a horizontal and a vertical crop, with odd starting offsets.
        full = list(media.frames(movie, 128, 72))
        for size, x, y in (((70, 72), 29, 0), ((128, 38), 0, 17)):
            w, h = size
            shot = Layer({"kind": "movie", "file": movie, "from": 0},
                          {"size": size, "fps": FPS*2, "codec": "h264"})
            with self.subTest(size=size), patch.object(media, "look", wraps=media.look) as look:
                try:
                    for i in range(6):
                        image = shot(i)()
                        np.testing.assert_array_equal(image, full[i//2][y:y+h, x:x+w])
                        self.assertTrue(image.flags.c_contiguous)
                        image[:] = 0  # The next request can repeat this frame.
                    self.assertEqual(look.call_count, 1)
                finally:
                    shot.frames.close()

    def test_film_hands_off_the_decode_buffer_after_the_last_repeat(self):
        from studio.reel import Layer
        movie = encode.write(self.folder / "clip.mp4", moving(), FPS, WIDTH, HEIGHT)
        shot = Layer({"kind": "movie", "file": movie, "from": 0},
                      {"size": (WIDTH, HEIGHT), "fps": FPS*2, "codec": "h264"})
        buffers = []
        empty = np.empty

        def allocate(*args, **kwargs):
            array = empty(*args, **kwargs)
            if array.shape == (HEIGHT, WIDTH, 3):
                buffers.append(array)
            return array

        with patch.object(media.np, "empty", allocate):
            first = shot(0)()
            self.addCleanup(shot.frames.close)
            original = first.copy()
            first[:] = 0
            second = shot(1)()
            self.assertIs(second, buffers[-1])
            np.testing.assert_array_equal(second, original)
            shot(2)()[:] = 0
            np.testing.assert_array_equal(second, original)

    def test_decode_keeps_frames_independent_and_rejects_short_reads(self):
        movie = encode.write(self.folder / "clip.mp4", moving(), FPS, WIDTH, HEIGHT)
        info, times = media.frame_index(movie)
        for gray in (False, True):
            with self.subTest(gray=gray):
                # A stale index asks for one frame beyond the end of the pipe.
                index = info, np.append(times, info["seconds"])
                frames = media.frames(movie, 64, 36, gray=gray, index=index)
                self.addCleanup(frames.close)
                first = next(frames)
                original = first.copy()
                for _ in range(len(times)-1):
                    next(frames)[:] = 0
                np.testing.assert_array_equal(first, original)
                with self.assertRaisesRegex(RuntimeError, "could not decode"):
                    next(frames)

    def test_variable_rate_seeks_follow_presentation_times(self):
        from studio.pictures import Reel
        encode.ffmpeg()
        frames = np.repeat(np.arange(1, 49, dtype=np.uint8)*5, 64*36*3)
        movie = self.folder / "variable.mp4"
        # First and last timestamps imply 24 fps, but the last 24 frames
        # are 1/120 s apart, including the final frame's duration.
        media.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x36", "-framerate", 120,
                   "-i", "pipe:0", "-vf", "setpts='if(lt(N,23),N*9,188+N)'",
                   "-fps_mode", "passthrough", "-c:v", "libx264", "-bf", 0, "-video_track_timescale", 120, movie],
                  input=frames.tobytes())
        info, times, *_ = media.look(movie)
        self.assertEqual(media.info(movie), info)
        self.assertEqual(info["frames"], 48)
        with self.subTest(check="duration"):
            self.assertAlmostEqual(info["seconds"], 236/120)
        indices = [0, 44, 45, 45, 39, 40, 9, 47, 24, 25, 46, 43, 42]
        full_rgb = np.array(list(media.frames(movie, 64, 36)))
        for gray in (False, True):
            with self.subTest(gray=gray):
                full = np.array(list(media.frames(movie, 64, 36, gray=True))) if gray else full_rgb
                # Include times inside frames, backwards seeks and repeated reads.
                selected = list(media.frames(movie, 64, 36, at=times[indices]+.002, gray=gray))
                np.testing.assert_array_equal(selected, full[indices])
                planned = media.frames(movie, 64, 36, at=iter(times[indices]+.002), gray=gray, lookahead=True)
                np.testing.assert_array_equal(list(planned), full[indices])

        with patch.object(media, "look", wraps=media.look) as look:
            reel = Reel(movie)
            self.addCleanup(reel.frames.close)
            for k in indices:
                np.testing.assert_array_equal(reel.at(times[k]+.002), full_rgb[k])
            self.assertIs(reel.at(times[42]+.002), reel.at(times[42]+.003))
            np.testing.assert_array_equal(reel.at(info["seconds"]+.002), full_rgb[0])
            self.assertEqual(look.call_count, 1)

    def test_matroska_index_keeps_b_frames_after_a_cut(self):
        encode.ffmpeg()
        data = np.repeat(np.arange(1, 25, dtype=np.uint8)*9, 64*64*3)
        for b in (0, 3):
            media.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-framerate", 24,
                       "-i", "pipe:0", "-c:v", "libx265", "-pix_fmt", "yuv420p", "-x265-params",
                       f"pools=1:bframes={b}:b-adapt=0:scenecut=0:repeat-headers=1",
                       "-tag:v", "hev1", self.folder / f"{b}.mov"], input=data.tobytes())
        # The first clip plays in decode order, the second does not.
        reel = self.folder / "clips.txt"
        reel.write_text("file 0.mov\nfile 3.mov\n")
        movie = self.folder / "cut.mkv"
        media.run(["-f", "concat", "-i", reel, "-c", "copy", movie])
        times = np.arange(48)/24
        np.testing.assert_allclose(media.look(movie)[1], times, atol=.0005, rtol=0)
        full = list(media.frames(movie, 64, 64))
        selected = list(media.frames(movie, 64, 64, at=times[25:29]+.001))
        np.testing.assert_array_equal(selected, full[25:29])

        # One tick per frame leaves no room to use packet numbers as DTS.
        coarse = self.folder / "coarse.mp4"
        media.run(["-i", self.folder / "3.mov", "-c", "copy", "-video_track_timescale", 24, coarse])
        np.testing.assert_array_equal(media.look(coarse)[1], times[:24])

    def test_watch_uses_source_neighbours_and_elapsed_black_time(self):
        from PIL import Image
        from studio import watch
        encode.ffmpeg()
        movie = self.folder / "watch.mp4"
        frames = np.full((48, 36, 64, 3), 120, np.uint8)
        frames[5:10] = 0       # 5 slow frames, 375 ms
        frames[25:35] = 0      # 10 fast frames, 83 ms
        frames[35:] = np.arange(1, 14)[:, None, None, None]*16
        media.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x36", "-framerate", 120,
                   "-i", "pipe:0", "-vf", "setpts='if(lt(N,23),N*9,188+N)'",
                   "-fps_mode", "passthrough", "-c:v", "libx264", "-bf", 0, movie],
                  input=frames.tobytes())
        reel = watch.Reel(movie)
        shots = [dict(name="slow", start=0, end=211/120, fade=0),
                 dict(name="fast", start=211/120, end=reel.seconds, fade=0)]
        found = watch.pictures(reel, shots, [], 0)
        black = [(f["shot"], f["at"]) for f in found if f["id"].endswith(" black")]
        self.assertEqual(black, [("slow", .375)])

        look = self.folder / "near.png"
        watch.close(movie, look, at=228/120+.001)
        with Image.open(look) as image:
            centers = [image.getpixel((320+640*(i%3), 180+360*(i//3))) for i in range(9)]
        expected = [f[18, 32] for f in media.frames(movie, 64, 36)]
        np.testing.assert_allclose(centers, expected[36:45], atol=2)

    def test_join_keeps_video_when_subtitles_come_first(self):
        source = self.folder / "plain.mp4"
        frames = [np.full((36, 64, 3), i*16, np.uint8) for i in range(12)]
        encode.write(source, frames, 24, 64, 36)
        subtitle = self.folder / "words.srt"
        subtitle.write_text("1\n00:00:00,000 --> 00:00:00,400\nTest\n")
        other = self.folder / "other.mp4"
        encode.write(other, frames[::-1], 24, 64, 36)
        captioned = self.folder / "captioned.mp4"
        media.run(["-i", other, "-i", subtitle, "-map", "1:s", "-map", "0:v",
                   "-c:v", "copy", "-c:s", "mov_text", captioned])
        for i, order in enumerate(([source, captioned], [captioned, source])):
            with self.subTest(first=order[0].name):
                movie = self.folder / f"joined-{i}.mp4"
                media.join(order, movie)
                self.assertEqual(media.info(movie)["frames"], 24)
                expected = [f for clip in order for f in media.frames(clip, 64, 36)]
                np.testing.assert_array_equal(list(media.frames(movie, 64, 36)), expected)

    def test_clean_exit_with_dropped_retimed_or_resized_frames(self):
        command = encode.command
        # These filters consume every input frame and leave a playable movie.
        # Passthrough keeps FFmpeg from filling the gaps with duplicates.
        for effect, message in ((r"select=not(mod(n\,2))", "15 of 30"), ("setpts=2*PTS", "timing"),
                                ("scale=160:90", "160x90")):
            def changed(*args):
                options = command(*args)
                pos = options.index("-vf")+1
                options[pos] = effect + "," + options[pos]
                return [*options[:-1], "-fps_mode", "passthrough", options[-1]]

            path = self.folder / "film.mp4"
            with self.subTest(effect=effect), patch.object(encode, "command", changed):
                with self.assertRaisesRegex(RuntimeError, message):
                    encode.write(path, moving(), FPS, WIDTH, HEIGHT)
                self.assertFalse(path.exists())
                self.assertFalse(list(self.folder.glob(".movie-*")))

    def test_clean_exit_with_unreadable_movie(self):
        script = "import sys; sys.stdin.buffer.read(); open(sys.argv[1], 'wb').write(b'partial')"

        def broken(temp, *_):
            return [sys.executable, "-I", "-c", script, str(temp)]

        path = self.folder / "film.mp4"
        with patch.object(encode, "command", broken), self.assertRaisesRegex(RuntimeError, "verify"):
            encode.write(path, moving(), FPS, WIDTH, HEIGHT)
        self.assertFalse(path.exists())
        self.assertFalse(list(self.folder.glob(".movie-*")))

    def test_join_rejects_short_output_even_on_success(self):
        source = self.folder / "plain.mp4"
        encode.write(source, [np.zeros((36, 64, 3), np.uint8)]*4, 24, 64, 36)
        movie = self.folder / "joined.mp4"
        popen = subprocess.Popen

        def short(args, **kwargs):
            if str(args[-1]).endswith("joined.mp4"):
                args = [*args[:-1], "-frames:v", "5", args[-1]]
            return popen(args, **kwargs)

        with patch.object(subprocess, "Popen", short), self.assertRaisesRegex(RuntimeError, "5 of 8"):
            media.join([source, source], movie)
        self.assertFalse(movie.exists())
        self.assertFalse(list(self.folder.glob(".media-*")))

    def test_join_keeps_short_frames_and_variable_rate_cuts(self):
        encode.ffmpeg()
        # Both tracks average 24 fps from first to last presentation time.
        # Neither clock can represent all the other track's timestamps.
        clips = []
        frames = np.repeat(np.arange(1, 49, dtype=np.uint8)*5, 64*36*3)
        for clock, expression in ((48, "if(lt(N,47),2*N+mod(N,2),2*N)"),
                                  (120, "if(lt(N,23),N*9,188+N)")):
            path = self.folder / f"variable-{clock}.mp4"
            media.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x36", "-framerate", clock,
                       "-i", "pipe:0", "-vf", f"setpts='{expression}'", "-fps_mode", "passthrough",
                       "-c:v", "libx264", "-bf", 0, "-video_track_timescale", clock, path],
                      input=frames.tobytes())
            info, times, *_ = media.look(path)
            self.assertEqual(info["fps"], 24)
            # The final frame lasts one tick, even when that's only one
            # tick away from the duration implied by the average rate.
            end = 47/24 + 1/clock
            self.assertAlmostEqual(info["seconds"], end)
            clips.append((path, times, end, list(media.frames(path, 64, 36))))
        for i, (a, b) in enumerate((clips, clips[::-1])):
            joined = self.folder / f"cuts-{i}.mp4"
            media.join([a[0], b[0], a[0]], joined)
            info, times, *_ = media.look(joined)
            expected = np.concatenate((a[1], b[1]+a[2], a[1]+a[2]+b[2]))
            np.testing.assert_allclose(times, expected, rtol=0, atol=1e-6)
            self.assertAlmostEqual(info["seconds"], 2*a[2]+b[2])
            np.testing.assert_array_equal(list(media.frames(joined, 64, 36)), a[3]+b[3]+a[3])

    def test_join_starts_each_clip_at_its_first_picture(self):
        source = self.folder / "plain.mp4"
        encode.write(source, list(moving())[:12], FPS, WIDTH, HEIGHT)
        expected = list(media.frames(source, 64, 36))
        for i, streams in enumerate((("0:v", "1:a"), ("1:a", "0:v"))):
            with self.subTest(first=streams[0]):
                delayed = self.folder / f"delayed-{i}.mp4"
                media.run(["-itsoffset", "0.5", "-i", source, "-f", "s16le", "-ar", 48000,
                           "-ac", 1, "-i", "pipe:0", "-map", streams[0], "-map", streams[1],
                           "-c:v", "copy", "-c:a", "aac", delayed], input=bytes(2*48000*2))
                # Standalone playback retains the half-second audio lead.
                self.assertAlmostEqual(media.look(delayed)[1][0], .5)
                joined = self.folder / f"joined-{i}.mp4"
                media.join([delayed, source, delayed], joined)
                info, times, *_ = media.look(joined)
                np.testing.assert_allclose(times, np.arange(36)/FPS, atol=1e-6, rtol=0)
                self.assertAlmostEqual(info["seconds"], 3)
                np.testing.assert_array_equal(list(media.frames(joined, 64, 36)), expected*3)

    def test_a_clip_trimmed_without_encoding_has_only_the_frames_it_shows(self):
        """The file still holds the frames back to its keyframe, and players hide them."""
        os.environ["ASHEN_ENCODER"] = "libx264"
        source = encode.write(self.folder / "plain.mp4", moving(), FPS, WIDTH, HEIGHT)
        for i, exe in enumerate(sorted(builds())):
            with self.subTest(ffmpeg=exe):
                os.environ["ASHEN_FFMPEG"] = exe
                self.forget()
                encode.ffmpeg()
                whole = list(media.frames(source, 64, 36))
                clip = self.folder / f"trimmed-{i}.mp4"
                media.run(["-ss", 1, "-i", source, "-c", "copy", clip])
                info, times = media.frame_index(clip)
                self.assertEqual((info["frames"], info["seconds"], media.info(clip)), (18, 1.5, info))
                np.testing.assert_allclose(times, np.arange(18)/FPS, atol=1e-6, rtol=0)
                np.testing.assert_array_equal(list(media.frames(clip, 64, 36)), whole[12:])
                np.testing.assert_array_equal(list(media.frames(clip, 64, 36, at=[1, 0])), [whole[24], whole[12]])
                # A join copies the hidden frames too, and they stay hidden before the first picture.
                joined = self.folder / f"trimmed-joined-{i}.mp4"
                media.join([clip, source], joined)
                np.testing.assert_array_equal(list(media.frames(joined, 64, 36)), whole[12:]+whole)

    def test_join_keeps_hevc_parameter_sets_across_cuts(self):
        encode.ffmpeg()
        # Both tracks have the same dimensions and rate, but the decoder
        # needs each sequence header to know its coding tree unit size.
        clips = []
        data = np.stack(list(moving())[:6]).tobytes()
        for size in (64, 32):
            clip = self.folder / f"blocks-{size}.mp4"
            media.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
                       "-framerate", FPS, "-i", "pipe:0", "-c:v", "libx265", "-pix_fmt", "yuv420p",
                       "-x265-params", f"pools=1:bframes=0:ctu={size}", "-tag:v", "hvc1", clip], input=data)
            clips.append(clip)
        for i, order in enumerate((clips, clips[::-1])):
            with self.subTest(first=order[0].name):
                joined = self.folder / f"mixed-{i}.mp4"
                media.join(order, joined)
                expected = [frame for clip in order for frame in media.frames(clip, WIDTH, HEIGHT)]
                np.testing.assert_array_equal(list(media.frames(joined, WIDTH, HEIGHT)), expected)
                np.testing.assert_allclose(media.look(joined)[1], np.arange(12)/FPS, atol=1e-6, rtol=0)

    def test_join_preserves_frames_with_different_track_clocks(self):
        def decoded(path):
            return media.run(["-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
                              "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]).stdout

        for codec, ext in (("h264", "mp4"), ("hevc", "mp4"), ("prores", "mov")):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory(dir=self.folder) as out:
                shots = []
                for i, scale in enumerate((1200, 24000)):
                    source = Path(out) / f"source-{i}.{ext}"
                    frames = (np.full((36, 64, 3), i*120+j*10, np.uint8) for j in range(12))
                    encode.write(source, frames, 24, 64, 36, codec)
                    clip = Path(out) / f"clip-{i}.{ext}"
                    media.run(["-i", source, "-c", "copy", "-video_track_timescale", scale, clip])
                    shots.append(clip)
                self.assertEqual([media.look(p)[2] for p in shots], [1200, 24000])
                for j, order in enumerate((shots, shots[::-1])):
                    movie = Path(out) / f"joined-{j}.{ext}"
                    media.join(order, movie)
                    info, times, *_ = media.look(movie)
                    self.assertEqual((info["frames"], info["fps"], info["seconds"]), (24, 24, 1))
                    np.testing.assert_allclose(times, np.arange(24)/24, atol=1e-6)
                    self.assertEqual(decoded(movie), b"".join(decoded(path) for path in order))

    def test_every_ffmpeg_keeps_the_colour_tags(self):
        """FFmpeg 8 drops primaries and transfer that are only given as output options."""
        for exe in builds():
            os.environ["ASHEN_FFMPEG"] = exe
            self.forget()
            for codec, name, pixels in (("h264", "film.mp4", "yuv420p(tv, bt709, progressive)"),
                                        ("hevc", "film.mp4", "yuv420p(tv, bt709, progressive)"),
                                        ("prores", "film.mov", "yuv422p10le(bt709, progressive)")):
                with self.subTest(ffmpeg=exe, codec=codec), tempfile.TemporaryDirectory(dir=self.folder) as out:
                    path = encode.write(Path(out) / name, moving(), FPS, WIDTH, HEIGHT, codec)
                    # Naming bt709 once means matrix, primaries and transfer all carry it.
                    shown = subprocess.run([exe, "-nostdin", "-hide_banner", "-i", str(path)],
                                           capture_output=True, text=True).stderr
                    self.assertIn(pixels, shown)


if __name__ == "__main__":
    unittest.main()
