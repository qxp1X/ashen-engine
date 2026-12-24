"""Checks for the flicker measurement. Nothing here draws or encodes: a script answers like FFmpeg.

Added 2026-12-24 by qxp1X, unofficial Linux work.
"""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np

import flicker

SCALE = 255/219/6**.5  # what a jump of one stored code counts


def flat(*levels, shape=(64, 96)):
    return [np.full(shape, level, np.uint8) for level in levels]


def ball(*places, flash=(), by=40):
    """A light ball with a soft edge at each place on a calm ground. A square of 20 pixels lights up in some frames."""
    y, x = np.mgrid[:180, :320]
    for n, place in enumerate(places):
        picture = 100+80*np.clip(30.5-np.hypot(x-60-place, y-120), 0, 1)
        if n in flash:
            picture[20:40, 200:220] += by
        yield np.round(picture).astype(np.uint8)


def burst(frames, start=120, side=None, total=1440):
    """A calm minute at 24 frames a second in which the picture, or a square in it, flickers for some frames."""
    for n in range(total):
        picture = np.full((64, 96), 100, np.uint8)
        if start <= n < start+frames and n % 2:
            picture[:side, :side] += 40
        yield picture


NOTHING = dict(flicker=0, at=None, square=dict(flicker=0, at=None, box=None))


class Numbers(unittest.TestCase):
    def test_still_and_steady_pictures_do_not_flicker(self):
        for pictures in (flat(*[90]*30), flat(*range(20, 80, 2))):
            found = flicker.measure(pictures, 24)
            self.assertEqual((found["flicker"], found["high"], found["band"]["flicker"], found["worst"], found["jumps"]),
                             (0, 0, 0, [], []))

    def test_pumping_light_counts_in_full_everywhere(self):
        found = flicker.measure(flat(*[100, 104]*15), 24)
        for value in (found["flicker"], found["high"], found["band"]["flicker"], found["worst"][0]["flicker"]):
            self.assertAlmostEqual(value, 8*SCALE, places=2)
        self.assertEqual((found["frames"], found["size"]), (30, [96, 64]))

    def test_the_place_is_found(self):
        """One square and one band flicker. Both are named, the last ones cut off by the edge of the picture."""
        pictures = flat(*[100]*24, shape=(70, 100))
        for picture in pictures[::2]:
            picture[66:, 97:] = 130
        found = flicker.measure(pictures, 24)
        self.assertEqual(found["worst"][0]["box"], [96, 64, 100, 70])
        self.assertEqual(len(found["worst"]), 1)
        self.assertEqual(found["band"]["rows"], [65, 70])
        self.assertAlmostEqual(found["flicker"], 60*SCALE*12/7000, places=2)

    def test_noise_shows_in_the_picture_and_not_in_the_bands(self):
        rng = np.random.default_rng(4)
        noise = [np.clip(np.round(rng.normal(120, 4, (180, 320))), 0, 255).astype(np.uint8) for _ in range(24)]
        found = flicker.measure(noise, 24)
        self.assertAlmostEqual(found["flicker"], .8*4*255/219, delta=.15)
        self.assertLess(found["band"]["flicker"], .2)

    def test_cuts_do_not_count_but_are_named(self):
        found = flicker.measure(flat(*[40]*48, *[200]*48, *[90]*48), 24)
        self.assertEqual((found["flicker"], found["band"]["flicker"], found["worst"]), (0, 0, []))
        self.assertEqual(found["jumps"], [round(n/24, 3) for n in (47, 48, 95, 96)])

    def test_a_small_flash_is_named(self):
        """One white square of 20 pixels for one frame, and one of 30 for two, in ten calm seconds."""
        for side, long in ((20, 1), (30, 2)):
            for corner in (32, 50):  # inside one square of the search, and across four
                pictures = flat(*[16]*240, shape=(180, 320))
                for picture in pictures[120:120+long]:
                    picture[corner:corner+side, corner:corner+side] = 235
                found = flicker.measure(pictures, 24)
                self.assertEqual((found["flicker"], found["worst"]), (0, []))
                self.assertEqual(found["jumps"], [round(n/24, 3) for n in range(119, 121+long)], (side, corner))

    def test_motion_after_a_calm_start_is_not_a_jump(self):
        """The ball stands for most of the movie. A faint flash in the calm part is still the only thing named."""
        for fps in (24, 60):
            length = 10*fps
            late, second = np.arange(length)-.6*length, np.arange(length)-.5*length
            for places in (late.clip(0)*24/fps, late.clip(0)*60/fps, second.clip(0, fps)*48/fps, np.arange(length)*24/fps):
                with self.subTest(fps=fps, last=places[-1]):
                    self.assertEqual(flicker.measure(ball(*places), fps)["jumps"], [])
                    if places[fps] == 0:
                        found = flicker.measure(ball(*places, flash=[fps], by=10), fps)
                        self.assertEqual(found["jumps"], [round((fps+n)/fps, 3) for n in (-1, 0, 1)])

    def test_flashes_at_the_ends_and_in_short_movies(self):
        for levels, want in (([100, 140]+[100]*70, [1]), ([100]*70+[140, 100], [69, 70]), ([100]*5+[140]+[100]*5, [4, 5, 6])):
            found = flicker.measure(flat(*levels), 24)["jumps"]
            self.assertTrue({round(n/24, 3) for n in want} <= set(found), (len(levels), found))

    def test_a_second_of_flicker_in_a_calm_minute(self):
        found = flicker.measure(burst(24), 24)
        self.assertEqual((found["flicker"], found["jumps"]), (0, []))  # what the averages cannot show
        second = found["worst_second"]
        for part in (second, second["square"]):
            self.assertAlmostEqual(part["flicker"], 80*SCALE, places=2)
            self.assertTrue(5 <= part["at"] <= 6, part)
        second = flicker.measure(burst(24, side=20), 24)["worst_second"]
        self.assertAlmostEqual(second["square"]["flicker"], 80*SCALE*400/1024, places=2)
        self.assertEqual(second["square"]["box"], [0, 0, 32, 32])

    def test_flicker_of_any_length_shows_somewhere(self):
        for side in (None, 20):
            for length in (3, 7, 11, 12, 13, 14, 16, 20, 30):
                for start in (0, 61, 63, 200-length-2, 200-length):
                    found = flicker.measure(burst(length, start, side, total=200), 24)
                    self.assertTrue(found["jumps"] or found["worst_second"]["square"]["flicker"] > 5, (side, length, start))

    def test_cuts_flashes_and_motion_make_no_bad_second(self):
        self.assertEqual(flicker.measure(flat(*[40]*48, *[200]*48, *[90]*48), 24)["worst_second"], NOTHING)
        self.assertEqual(flicker.measure(burst(2, total=200), 24)["worst_second"], NOTHING)
        for speed in (1, 2.5):
            second = flicker.measure(ball(*(np.arange(240)-144).clip(0)*speed), 24)["worst_second"]
            self.assertLess(second["flicker"], .5)
            self.assertLess(second["square"]["flicker"], 80*SCALE*400/1024/2)  # half of that small square

    def test_steady_noise_does_not_stand_out(self):
        rng = np.random.default_rng(6)
        noise = [np.clip(rng.normal(120, 9, (96, 160)), 0, 255).astype(np.uint8) for _ in range(60)]
        self.assertEqual(flicker.measure(noise, 24)["jumps"], [])

    def test_a_long_list_of_jumps_is_cut(self):
        levels = [100]*600
        levels[10::25] = [120]*24
        found = flicker.measure(flat(*levels, shape=(8, 8)), 24)
        self.assertEqual((len(found["jumps"]), found["more_jumps"]), (20, 3*24-20))
        self.assertEqual(found["jumps"], sorted(found["jumps"]))

    def test_slow_pumping_counts_little_as_the_help_says(self):
        wave = lambda pulses: flat(*(round(120+10*np.cos(2*np.pi*pulses*n/60)) for n in range(240)))
        slow, fast = (flicker.measure(wave(pulses), 60)["band"]["flicker"] for pulses in (3, 30))
        self.assertTrue(.005 < slow/fast < .02, slow/fast)

    def test_sorting_in_parts_gives_the_same_and_saves_memory(self):
        rows = list(np.random.default_rng(7).random((400, 9000), np.float32))
        want = np.sort(np.array(rows), axis=0)[:380].mean(axis=0, dtype=np.float64)
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        np.testing.assert_array_equal(flicker.steady(rows), want)
        self.assertLess(tracemalloc.get_traced_memory()[1], 400*9000*4/2)

    def test_slow_blinking_is_not_taken_for_cuts(self):
        found = flicker.measure(flat(*[100, 100, 140, 140]*8), 24)
        self.assertGreater(found["flicker"], 15)

    def test_movies_it_cannot_measure(self):
        with self.assertRaisesRegex(ValueError, "three frames"):
            flicker.measure(flat(1, 2), 24)
        with self.assertRaisesRegex(ValueError, "size"):
            flicker.measure(flat(1, 2)+flat(3, shape=(8, 8)), 24)


class Movies(unittest.TestCase):
    """What FFmpeg sends is read the same way, whatever the picture size, and its errors reach the user."""

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        self.film = self.folder/"film.mp4"
        self.film.write_bytes(b"")

    def tool(self, pictures, *args, rate="24:1", cut=0, code=0, said=""):
        """Run the command on pictures that a stand-in for FFmpeg sends as YUV4MPEG2."""
        height, width = pictures[0].shape if pictures else (0, 0)
        colour = bytes([128])*(2*((width+1)//2)*((height+1)//2))
        data = f"YUV4MPEG2 W{width} H{height} F{rate} Ip A1:1 C420mpeg2 XCOLORRANGE=LIMITED\n".encode() if pictures else b""
        data += b"".join(b"FRAME\n"+picture.tobytes()+colour for picture in pictures)
        (self.folder/"stream").write_bytes(data[:len(data)-cut])
        exe = self.folder/"ffmpeg"
        exe.write_text(f"#!/bin/sh\nprintf '%s' '{said}' >&2\ncat '{self.folder}/stream'\nexit {code}\n")
        exe.chmod(0o755)
        out, error = StringIO(), StringIO()
        with patch("encode.ffmpeg", return_value=str(exe)), redirect_stdout(out), redirect_stderr(error):
            status = flicker.main([str(self.film), *map(str, args)])
        return status, out.getvalue(), error.getvalue()

    def test_limits_decide_the_exit_code(self):
        calm, wild = flat(*[100]*24), flat(*[100, 104]*12)
        self.assertEqual(self.tool(calm, "--limit", 0, "--band-limit", 0)[0], 0)
        for args, status, passed in (((), 0, None), (("--limit", 1), 1, False), (("--band-limit", 1), 1, False),
                                     (("--limit", 9), 0, True), (("--limit", 9, "--band-limit", 1), 1, False)):
            code, out, _ = self.tool(wild, *args)
            found = json.loads(out)
            self.assertEqual((code, found["passed"]), (status, passed), args)
            self.assertNotIn("warning", found)
            self.assertAlmostEqual(found["flicker"], 8*SCALE, places=2)

    def test_each_limit_watches_its_own_number(self):
        whole, small = list(burst(24, total=600)), list(burst(24, side=20, total=600))
        for pictures, args, passed in (
                (whole, ("--limit", 0, "--band-limit", 0), True), (whole, ("--second-limit", 1), False),
                (whole, ("--second-limit", 39, "--square-limit", 39), True), (small, ("--second-limit", 3), True),
                (small, ("--second-limit", 3, "--square-limit", 3), False)):
            code, out, _ = self.tool(pictures, *args)
            self.assertEqual((code, json.loads(out)["passed"]), (int(not passed), passed), args)

    def test_odd_sizes_and_broken_rates(self):
        code, out, _ = self.tool(flat(*[7, 9]*5, shape=(37, 51)), rate="30000:1001")
        found = json.loads(out)
        self.assertEqual((code, found["size"], found["frames"], found["fps"]), (0, [51, 37], 10, 29.97))
        self.assertAlmostEqual(found["flicker"], 4*SCALE, places=2)

    def test_a_frame_cut_short_does_not_count(self):
        self.assertEqual(json.loads(self.tool(flat(*[7]*5), cut=9)[1])["frames"], 4)

    def test_errors_of_ffmpeg_are_passed_on(self):
        for pictures in ([], flat(*[7]*5)):
            code, out, error = self.tool(pictures, code=1, said="moov atom not found")
            self.assertEqual((code, out), (2, ""))
            self.assertIn("moov atom not found", json.loads(error)["error"])

    def test_complaints_of_ffmpeg_are_kept(self):
        code, out, error = self.tool(flat(*[7]*5), said=f"{self.film.resolve()}: corrupt frame, " + "x"*600)
        warning = json.loads(out)["warning"]
        self.assertEqual((code, error, len(warning)), (0, "", 500))
        self.assertTrue(warning.startswith("film.mp4: corrupt frame"), warning)

    def test_a_rate_or_size_of_nothing_is_an_error_and_not_flicker(self):
        for rate in ("0:0", "0:1", "24:0", "x", "-24:1"):
            code, out, error = self.tool(flat(*[7, 90]*5), "--limit", 1, rate=rate)
            self.assertEqual((code, out), (2, ""), rate)
            self.assertIn("frame rate", json.loads(error)["error"])

    def test_no_output_at_all(self):
        code, out, error = self.tool([], said="nothing was decoded")
        self.assertEqual((code, out), (2, ""))
        self.assertIn("three frames nothing was decoded", json.loads(error)["error"])

    def test_a_missing_movie(self):
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as stop:
            flicker.main([str(self.folder/"none.mp4")])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("No movie at", error.getvalue())


class Launcher(unittest.TestCase):
    def test_the_command_reaches_the_tool(self):
        import main
        with patch.object(sys, "path", list(sys.path)), patch("flicker.main", return_value=1) as tool:
            self.assertEqual(main.main(["flicker", "film.mp4", "--limit", "1"]), 1)
        tool.assert_called_once_with(["film.mp4", "--limit", "1"])


if __name__ == "__main__":
    unittest.main()
