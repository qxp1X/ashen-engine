"""Checks for the choice of the movie encoder. Run with ./run.sh test.

Everything here runs against small shell scripts that answer like FFmpeg, so no test needs or touches a graphics card.

Added 2026-12-28 by qxp1X, unofficial Linux work.
"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_encode import FPS, FRAMES, HEIGHT, ROOT, WIDTH, moving
import encode
import test_encode


class Fresh(test_encode.Fresh):
    def setUp(self):
        super().setUp()
        # A test that means NVENC says so. Nothing here may reach a real card.
        os.environ["ASHEN_ENCODER"] = "libx264"

    def forget(self):
        for cached in (encode.ffmpeg, encode._build, encode._problem):
            cached.cache_clear()


class Fakes(Fresh):
    """FFmpeg stand-ins on a PATH of their own."""

    MOVIE = '/bin/cat >/dev/null; for last; do :; done; echo movie >"$last"'

    def setUp(self):
        super().setUp()
        os.environ["PATH"] = str(self.folder / "nothing")
        os.environ["ASHEN_ENCODER"] = ""

    def fake(self, name, version, encoders, body=MOVIE):
        exe = self.folder / name / "ffmpeg"
        exe.parent.mkdir()
        listing = "".join(f" V....D {e:20} words\n" for e in encoders.split())
        exe.write_text(f"""#!/bin/sh
echo "$*" >>"{exe.parent}/log"
case "$*" in
-version) echo "ffmpeg version {version} Copyright (c) the FFmpeg developers";;
*-encoders) echo "{listing}";;
*) {body};;
esac
""")
        exe.chmod(0o755)
        return str(exe)

    def install(self, bundled, system=None):
        """Offer one script as the pinned build and maybe another on PATH."""
        change = patch("imageio_ffmpeg.get_ffmpeg_exe", return_value=bundled)
        change.start()
        self.addCleanup(change.stop)
        if system:
            os.environ["PATH"] = str(Path(system).parent)

    def calls(self, exe):
        log = Path(exe).parent / "log"
        return log.read_text().splitlines() if log.exists() else []

    def encodes(self, exe):
        return [line for line in self.calls(exe) if "pipe:0" in line]

    def select(self, encoder=None, codec="h264", size=(64, 36), fps=30):
        return encode.select(codec, encoder, *size, fps)


class Selection(Fakes):
    def test_default(self):
        self.assertIsNone(encode.asked())
        self.assertEqual(encode.requested(), encode.DEFAULT)
        self.assertIn(encode.DEFAULT, encode.ENCODERS)

    def test_a_movie_without_a_choice_asks_nothing(self):
        exe = self.fake("a", "8.0", "libx264 h264_nvenc")
        self.install(exe)
        with patch.object(encode, "_verify"):
            encode.write(self.folder / "film.mp4", moving(), FPS, WIDTH, HEIGHT)
        self.assertEqual(len(self.calls(exe)), 1)

    def test_auto_finds_the_ffmpeg_that_has_nvenc(self):
        bundled, system = self.fake("a", "7.0", "libx264"), self.fake("b", "8.0", "libx264 h264_nvenc")
        self.install(bundled, system)
        choice = self.select("auto")
        self.assertEqual((choice.name, choice.ffmpeg), ("h264_nvenc", system))
        self.assertEqual(str(choice), "Encoder h264_nvenc · FFmpeg 8.0", "nothing to explain when the card works")
        self.assertEqual(choice.report(),
                         dict(encoder="h264_nvenc", encoder_requested="auto", ffmpeg_version="8.0"))
        self.select("auto")
        self.assertEqual(len(self.encodes(system)), 1, "one test encode per process and format")
        self.select("auto", size=(128, 72))
        self.assertIn("-s 128x72", self.encodes(system)[1], "the test uses the size of the movie")

    def test_auto_never_turns_h264_into_hevc(self):
        self.install(self.fake("a", "8.0", "libx264 hevc_nvenc"))
        self.assertEqual(self.select("auto").name, "libx264")

    def test_a_hevc_movie_gets_a_hevc_encoder(self):
        """Whatever is set, H.264 never comes out. The card takes part only when it was asked for."""
        everything = "libx264 libx265 h264_nvenc hevc_nvenc"
        self.install(self.fake("a", "8.0", everything))
        for asked, name in ((None, "libx265"), ("libx264", "libx265"), ("h264_nvenc", "hevc_nvenc"),
                            ("hevc_nvenc", "hevc_nvenc"), ("auto", "hevc_nvenc")):
            os.environ["ASHEN_ENCODER"] = asked or ""
            self.assertEqual(self.select(codec="hevc").name, name, asked)
        self.forget()
        self.install(self.fake("b", "7.0", "libx264 libx265"))
        choice = self.select("auto", codec="hevc")
        self.assertEqual((choice.name, choice.note), ("libx265", "FFmpeg 7.0 has no hevc_nvenc"))
        self.forget()
        self.install(self.fake("c", "7.0", "libx264"))
        with self.assertRaisesRegex(RuntimeError, "FFmpeg 7.0 has no libx265"):
            self.select(codec="hevc")

    def test_auto_falls_back_and_says_why(self):
        for name, encoders, body, words in (
                ("none", "libx264", self.MOVIE, "FFmpeg 8.0 has no h264_nvenc"),
                ("driver", "libx264 h264_nvenc",
                 "echo '[h264_nvenc @ 0x1] Cannot load libnvidia-encode.so.1' >&2; exit 1",
                 "the driver library libnvidia-encode.so.1 is missing"),
                ("session", "libx264 h264_nvenc",
                 "echo '[h264_nvenc @ 0x1] OpenEncodeSessionEx failed: out of memory (10): (no details)' >&2; exit 1",
                 "the card opened no encoder session (out of memory)"),
                ("old", "libx264 h264_nvenc",
                 "echo '[h264_nvenc @ 0x1] Driver does not support the required nvenc API version. Required: 13.0' >&2; exit 1",
                 "the NVIDIA driver is too old for it"),
                # These two were copied from FFmpeg 8.0.1 on an RTX 5060 under WSL 2.
                ("hidden", "libx264 h264_nvenc",
                 "echo '[h264_nvenc @ 0x1] dl_fn->cuda_dl->cuInit(0) failed -> CUDA_ERROR_NO_DEVICE: no CUDA-capable device"
                 " is detected' >&2; echo '[out#0/mp4 @ 0x1] Nothing was written into output file' >&2; exit 171",
                 "no NVIDIA card is visible"),
                ("small", "libx264 h264_nvenc",
                 "echo '[h264_nvenc @ 0x1] InitializeEncoder failed: invalid param (8): Frame Dimension less than the"
                 " minimum supported value.' >&2; echo '[out#0/mp4 @ 0x1] Nothing was written' >&2; exit 234",
                 "it does not take pictures this small"),
                ("other", "libx264 h264_nvenc",
                 "echo '[h264_nvenc @ 0x1] The real cause.' >&2; echo '[out#0/mp4 @ 0x1] Nothing was written' >&2; exit 1",
                 "failed a test encode, The real cause"),
                ("empty", "libx264 h264_nvenc", "/bin/cat >/dev/null", "exit code 0 and no movie")):
            with self.subTest(name):
                self.forget()
                self.install(self.fake(name, "8.0", encoders, body))
                choice = self.select("auto")
                self.assertEqual((choice.name, choice.requested), ("libx264", "auto"))
                self.assertIn(words, str(choice))
                self.assertNotIn("\n", str(choice))

    def test_named_encoder_stops_when_it_does_not_work(self):
        bundled = self.fake("a", "7.0", "libx264")
        self.install(bundled)
        with self.assertRaisesRegex(RuntimeError, "FFmpeg 7.0 has no h264_nvenc.*bundled FFmpeg comes without NVENC"):
            self.select("h264_nvenc")
        self.forget()
        self.install(bundled, self.fake("b", "8.0", "hevc_nvenc", "echo 'No capable devices found' >&2; exit 1"))
        with self.assertRaisesRegex(RuntimeError, "Cannot use hevc_nvenc.*no card here"):
            self.select("hevc_nvenc")

    def test_link_folder_is_not_the_system_ffmpeg(self):
        bundled, system = self.fake("a", "7.0", "libx264"), self.fake("b", "8.0", "libx264")
        self.install(bundled, system)
        encode.ffmpeg()
        self.assertEqual(shutil.which("ffmpeg"), str(encode.BIN / "ffmpeg"))
        self.assertEqual(encode.candidates(), [bundled, system])
        # Started from another checkout: its link to the bundled build comes first on PATH.
        other = self.folder / "other-bin"
        other.mkdir()
        (other / "ffmpeg").symlink_to(bundled)
        os.environ["PATH"] = f"{other}{os.pathsep}{Path(system).parent}"
        self.forget()
        self.assertEqual(encode.candidates(), [bundled, system])

    def test_own_ffmpeg_is_the_only_one_asked(self):
        mine, other = self.fake("a", "7.0", "libx264"), self.fake("b", "8.0", "libx264 h264_nvenc")
        self.install(other, other)
        os.environ["ASHEN_FFMPEG"] = mine
        self.assertEqual(self.select("auto").ffmpeg, mine)
        self.assertEqual(self.calls(other), [])

    def test_argument_beats_environment(self):
        self.install(self.fake("a", "8.0", "libx264 h264_nvenc"))
        os.environ["ASHEN_ENCODER"] = "h264_nvenc"
        self.assertEqual(self.select().name, "h264_nvenc")
        self.assertEqual(self.select("libx264").name, "libx264")
        os.environ["ASHEN_ENCODER"] = "nvenc"
        with self.assertRaisesRegex(ValueError, "Choose auto, libx264"):
            self.select()

    def test_prores_has_its_own_encoder(self):
        self.install(self.fake("a", "7.0", "libx264 prores_ks"))
        os.environ["ASHEN_ENCODER"] = "h264_nvenc"
        self.assertEqual(self.select(codec="prores").name, "prores_ks")
        with self.assertRaisesRegex(ValueError, "ProRes"):
            self.select("libx264", codec="prores")

    def test_hanging_test_encode_is_stopped_with_its_children(self):
        self.install(self.fake("a", "8.0", "libx264 h264_nvenc",
                               f'/bin/sleep 60 & echo $! >"{self.folder}/child"; wait'))
        start = monotonic()
        with patch.object(encode, "PATIENCE", 1):
            choice = self.select("auto")
        self.assertLess(monotonic()-start, 10)
        self.assertEqual(choice.name, "libx264")
        self.assertIn("no answer within 1 seconds", choice.note)
        child = Path("/proc", (self.folder / "child").read_text().strip(), "stat")
        for _ in range(50):
            # Killed children stay listed as zombies until init collects them.
            if not child.exists() or child.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return
            sleep(.1)
        self.fail("The hanging process is still running")


class Commands(unittest.TestCase):
    """The complete argument lists, so a change to one is a decision."""
    maxDiff = None
    START = ("/x/ffmpeg -nostdin -hide_banner -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 1920x1080 "
             "-framerate 30 -i pipe:0 -an -map_metadata -1 -vf scale=out_color_matrix=bt709:out_range=tv:"
             "flags=accurate_rnd+full_chroma_int,setparams=range=tv:colorspace=bt709:color_primaries=bt709:"
             "color_trc=bt709,format=")
    RATE = ("-b:v 26391272 -maxrate 39586908 -bufsize 52782544 -g 60 -bf 0 -movflags +faststart -f mp4 out")
    NVENC = "-preset p6 -tune hq -rc vbr -multipass fullres -spatial-aq 1"

    def check(self, encoder, words, codec=None):
        found = encode.Encoder(encoder, encoder, "/x/ffmpeg", "8.0")
        self.assertEqual(" ".join(encode.command("out", 30, 1920, 1080, encoder=found)), self.START+words)
        if codec:                               # what 1.12 writes when nobody chose
            with patch.object(encode, "ffmpeg", return_value="/x/ffmpeg"):
                self.assertEqual(encode.command("out", 30, 1920, 1080, codec), encode.command("out", 30, 1920, 1080, codec, found))

    def test_libx264(self):
        self.check("libx264", f"yuv420p -c:v libx264 -profile:v high -preset medium {self.RATE}", "h264")

    def test_h264_nvenc(self):
        self.check("h264_nvenc", f"yuv420p -c:v h264_nvenc -profile:v high {self.NVENC} {self.RATE}")

    def test_hevc_nvenc(self):
        rate = "-b:v 15834763 -maxrate 23752144 -bufsize 31669526 -g 60 -bf 0 -movflags +faststart -f mp4 out"
        self.check("hevc_nvenc", f"yuv420p -c:v hevc_nvenc -profile:v main -tag:v hvc1 {self.NVENC} {rate}")

    def test_libx265(self):
        self.check("libx265", "yuv420p -c:v libx265 -preset medium -b:v 15834763 -x265-params log-level=error:keyint=60:"
                              "bframes=0:vbv-maxrate=23752:vbv-bufsize=31669 -tag:v hvc1 -movflags +faststart -f mp4 out", "hevc")


class Movies(Fakes):
    SCENE = {"version": "1", "duration": .25, "camera": {"eye": [0, -4, 1], "target": [0, 0, 0]},
             "materials": {"red": {"color": "#cc2211"}}, "objects": {"ball": {"shape": "sphere", "material": "red"}}}

    def setUp(self):
        super().setUp()
        change = patch.object(encode, "_verify")          # what the scripts write is no movie
        change.start()
        self.addCleanup(change.stop)

    def render(self, **args):
        """A six-frame Studio movie. Returns the tool result and the receipt, if there is one."""
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        takes = self.folder / "takes"
        takes.mkdir(exist_ok=True)
        with patch.object(render, "TAKES", takes), patch.object(agent, "STORE", takes / "scenes"), \
                patch.dict(render.SIZES, draft=(64, 36)), redirect_stderr(io.StringIO()) as self.said:
            result = agent.tool_result("ashen_render", {"scene": self.SCENE, "size": "draft", "fps": 24, **args},
                                       backend=OpenGLStudio())
        receipts = list(takes.glob("shot-*/receipt.json"))
        return result, json.loads(receipts[0].read_text()) if receipts else None

    def clear(self):
        shutil.rmtree(self.folder / "takes", ignore_errors=True)

    def test_receipt_names_the_encoder(self):
        nvenc = self.fake("a", "8.0", "libx264 h264_nvenc hevc_nvenc")
        self.install(nvenc)
        os.environ["ASHEN_ENCODER"] = "auto"
        result, receipt = self.render()
        self.assertFalse(result["isError"], result)
        facts = {k: receipt["plan"][k] for k in ("codec", "encoder", "encoder_requested", "ffmpeg_version")}
        self.assertEqual(facts, dict(codec="h264", encoder="h264_nvenc", encoder_requested="auto", ffmpeg_version="8.0"))
        said = [row for row in self.said.getvalue().splitlines() if "nother film" not in row and "begins now" not in row]      # others may draw on this computer
        self.assertEqual(said, ["Encoder h264_nvenc · FFmpeg 8.0"])
        self.assertEqual(len(self.encodes(nvenc)), 2, "one test and one movie")

    def test_hevc_receipt(self):
        self.install(self.fake("a", "8.0", "libx264 hevc_nvenc"))
        os.environ["ASHEN_ENCODER"] = "hevc_nvenc"
        _, receipt = self.render()
        self.assertEqual((receipt["codec"], receipt["plan"]["format"][:13]), ("hevc", "HEVC SDR MP4,"))

    def test_the_codec_of_a_request_reaches_the_encoder_and_the_receipt(self):
        for name, asked, wanted in (("a", "", "libx265"), ("b", "h264_nvenc", "hevc_nvenc")):
            with self.subTest(asked):
                exe = self.fake(name, "8.0", "libx264 libx265 h264_nvenc hevc_nvenc")
                self.forget()
                self.install(exe)
                os.environ["ASHEN_ENCODER"] = asked
                self.clear()
                _, receipt = self.render(codec="hevc", quality="standard")
                self.assertEqual((receipt["codec"], receipt["plan"]["codec"], receipt["plan"].get("encoder")), ("hevc", "hevc", wanted if asked else None))
                self.assertEqual({re.search(r"-c:v (\S+)", line)[1] for line in self.encodes(exe)}, {wanted})

    def test_studio_stops_before_the_first_frame(self):
        self.install(self.fake("a", "7.0", "libx264"))
        os.environ["ASHEN_ENCODER"] = "h264_nvenc"
        result, receipt = self.render()
        self.assertTrue(result["isError"])
        self.assertEqual(json.loads(result["content"][0]["text"])["path"], "encoder")
        self.assertEqual(list((self.folder / "takes").glob("shot-*")), [])

    def test_dry_run_starts_nothing(self):
        exe = self.fake("a", "8.0", "libx264 h264_nvenc")
        self.install(exe)
        os.environ["ASHEN_ENCODER"] = "auto"
        for quality in ("standard", "film", "high"):
            result, _ = self.render(dry_run=True, quality=quality)
            self.assertEqual(json.loads(result["content"][0]["text"])["plan"].get("encoder"), "auto", quality)
        self.assertEqual(self.calls(exe), [])

    @unittest.skipUnless((ROOT / "Ashen Bridge" / "Bridge").is_dir(), "the Linux engine package has no Bridge")
    def test_bridge_stops_before_the_first_frame(self):
        import bridge
        self.install(self.fake("a", "7.0", "libx264"))
        with patch.object(bridge, "verify"), patch.object(bridge, "flight", side_effect=AssertionError), \
                redirect_stderr(io.StringIO()) as said, self.assertRaises(SystemExit) as stop:
            bridge.main(["preview", "--encoder", "h264_nvenc"])
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("Cannot use h264_nvenc: FFmpeg 7.0 has no h264_nvenc.", said.getvalue())


class Films(Fakes):
    """A film is joined from pieces that are kept, and all of them come from what was asked for."""

    def setUp(self):
        super().setUp()
        from studio import film
        self.studio = film
        (self.folder / "film/pieces").mkdir(parents=True)

    def film(self, encoder="", final=False, **more):
        """The film as a new process would lay it out."""
        os.environ["ASHEN_ENCODER"] = encoder
        self.forget()
        shot = {"name": "ball", "scene": Movies.SCENE, "seconds": .25}
        return self.studio.Film(self.folder / "film", final, True, {"shots": [shot], "size": "128x72", **more})

    def keep(self, film, encoder=None):
        """Leave the first piece of the film as if it had been drawn, with a note of its encoder."""
        from studio.reel import mark
        piece = film.timeline[0]
        piece.file.write_text("movie")
        look, source = self.studio.stamp(piece.file), self.folder/"a file"
        source.touch()
        piece.file.with_suffix(".json").write_text(json.dumps({
            "frames": piece.frames, "stamp": look, "digest": self.studio.digest(piece.file, look, whole=True),
            "from": film.sources.include({str(source): (self.studio.stamp(source), mark(source))}), **({"encoder": encoder} if encoder else {})}))

    def test_a_piece_is_not_taken_from_another_encoder(self):
        """Laying a film out asks no FFmpeg. So a card that is busy when somebody asks about a film does not start it again."""
        def good(film):
            return film.timeline[0].good(film.sources)
        exe = self.fake("a", "8.0", "libx264 libx265 h264_nvenc hevc_nvenc")
        self.install(exe)
        self.keep(self.film())
        self.assertTrue(good(self.film()))
        self.assertTrue(good(self.film("libx264")), "the default by its name")
        keys = {self.studio.plan_key(self.film())}
        for encoder in ("h264_nvenc", "auto", "hevc_nvenc"):
            film = self.film(encoder)
            self.assertFalse(good(film), encoder)
            keys.add(self.studio.plan_key(film))
        self.assertEqual(len(keys), 4)
        self.assertEqual(self.film("h264_nvenc", True, codec="prores").timeline[0].key, self.film("", True, codec="prores").timeline[0].key)
        self.assertEqual(self.calls(exe), [])

    def test_auto_stays_with_one_encoder_for_the_whole_film(self):
        """The card may have no room for one piece, or be free again when a stopped film goes on."""
        both = self.fake("both", "8.0", "libx264 h264_nvenc libx265 hevc_nvenc")
        cpu = self.fake("cpu", "7.0", "libx264 libx265")

        def asked(pieces, ffmpeg, word="auto", **more):
            film = self.film(word, **more)
            with patch.object(encode, "candidates", lambda: [ffmpeg]), redirect_stdout(io.StringIO()):
                return self.studio.ready(film, [SimpleNamespace(good=lambda _: True, file=file) for file in pieces])

        def piece(encoder):
            file = self.folder/f"film/pieces/{encoder}.mp4"
            file.with_suffix(".json").write_text(json.dumps({"encoder": encoder} if encoder else {}))
            return file
        self.assertEqual(asked([], both), "h264_nvenc")
        self.assertEqual(asked([], cpu), "libx264")
        self.assertEqual(asked([piece("libx264")], both), "libx264")            # goes on as it began, though the card is free now
        self.assertEqual(asked([piece("h264_nvenc")], both), "h264_nvenc")
        self.assertEqual(asked([piece("h264_nvenc")], cpu), "libx264")          # the card is gone, so all is drawn again
        self.assertEqual(asked([piece("libx264")], both, codec="hevc"), "libx264")
        self.assertEqual(asked([piece("libx264")], both, "h264_nvenc"), "h264_nvenc")
        self.assertIsNone(asked([], both, ""))

    def test_the_lead_gives_every_piece_the_same_encoder(self):
        """Pieces of another encoder are drawn again, and those of the default have no note."""
        film = self.film("auto")
        given = []
        for told, encoder, again in (({"encoder": "libx264"}, "h264_nvenc", 1), ({"encoder": "h264_nvenc"}, "h264_nvenc", 0), ({}, "libx264", 0)):
            self.keep(film, told.get("encoder"))
            given.clear()
            with patch.object(self.studio, "ready", return_value=encoder), \
                    patch.object(self.studio, "drawn", lambda film, todo, *more: given.append((len(todo), more[-1]))), \
                    patch.object(self.studio, "finish", side_effect=KeyError("the rest is not asked for")), patch("sys.stdin", io.StringIO(json.dumps([film.doc, None]))), \
                    patch.object(self.studio.signal, "signal"), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.studio.lead(str(self.folder/"film"), "draft", True, "run")
            self.assertEqual(given, [(1, encoder)] if again else [])

    def test_an_encoder_that_cannot_work_stops_the_film(self):
        from studio.schema import Problem
        self.install(self.fake("b", "7.0", "libx264"))
        for word, wrong in (("h264_nvenc", "FFmpeg 7.0 has no h264_nvenc"), ("nvenc", "Choose auto, libx264")):
            with self.assertRaisesRegex(Problem, wrong) as caught:
                self.studio.ready(self.film(word))
            self.assertEqual(caught.exception.path, "encoder")
        for word in ("", "auto", "libx264"):
            with redirect_stdout(io.StringIO()) as said:
                self.studio.ready(self.film(word))
            self.assertEqual("Encoder libx264" in said.getvalue(), bool(word))


class Endings(Fakes):
    """What becomes of a movie when FFmpeg does not end as it should."""
    LAST = "for last; do :; done; "

    def write(self, body, limit=20):
        """Export through a stand-in and give up after limit seconds. Returns the folder of the movie."""
        name = f"build-{len(list(self.folder.iterdir()))}"
        self.forget()
        self.install(self.fake(name, "7.0", "libx264", self.LAST + body))
        out = self.folder / f"{name}-out"
        out.mkdir()

        def stop(*_):
            raise TimeoutError(f"the export still hangs after {limit} seconds")
        previous = signal.signal(signal.SIGALRM, stop)
        signal.alarm(limit)
        try:
            with patch.object(encode, "_verify"):
                encode.write(out / "film.mp4", moving(), FPS, WIDTH, HEIGHT, encoder="libx264")
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
            self.left = sorted(path.name for path in out.iterdir())
        return out

    def test_only_a_whole_movie_is_published(self):
        """Every stand-in but the last leaves a file behind that looks like a movie."""
        size = WIDTH*HEIGHT*3
        for name, body, words in (
                ("stops early and says all is well", f'/usr/bin/head -c {size*3} >"$last"', "stopped accepting frames early"),
                ("leaves out the last frame", f'/usr/bin/head -c {size*(FRAMES-1)} >"$last"', "stopped accepting frames early"),
                ("dies midway", f'/usr/bin/head -c {size*3} >"$last"; echo boom >&2; exit 3', "boom$"),
                ("is killed", f'/usr/bin/head -c {size*3} >"$last"; kill -9 $$', "stopped accepting frames early"),
                ("dies after the last frame", '/bin/cat >"$last"; echo boom >&2; exit 3', "boom$"),
                ("writes nothing", "/bin/cat >/dev/null", "could not write the movie")):
            with self.subTest(name):
                with self.assertRaisesRegex(RuntimeError, words):
                    self.write(body)
                self.assertEqual(self.left, [])
        self.assertEqual((self.write('/bin/cat >"$last"') / "film.mp4").stat().st_size, size*FRAMES)

    def test_an_ffmpeg_that_stops_reading_and_stays_is_ended(self):
        with patch.object(encode, "PATIENCE", 3), self.assertRaisesRegex(RuntimeError, "stopped accepting frames early"):
            self.write("exec /bin/sleep 60 <&-")
        self.assertEqual(self.left, [])

    def test_a_card_that_fails_midway_is_named_with_the_way_around_it(self):
        """The test encode passes and the movie fails. auto does not start again on the CPU."""
        exe = self.fake("card", "8.0", "libx264 h264_nvenc", self.LAST + """/usr/bin/head -c 700000 >"$last"
if [ $(/usr/bin/wc -c <"$last") = 700000 ]; then echo "the card went away" >&2; exit 1; fi""")
        self.install(exe)
        choice = self.select("auto", size=(WIDTH, HEIGHT), fps=FPS)
        self.assertEqual(choice.name, "h264_nvenc")
        with self.assertRaisesRegex(RuntimeError, "with h264_nvenc. Set ASHEN_ENCODER=libx264 .*the card went away"):
            encode.write(self.folder / "film.mp4", moving(), FPS, WIDTH, HEIGHT, encoder=choice)
        self.assertEqual(list(self.folder.glob("*.mp4")), [])


if __name__ == "__main__":
    unittest.main()
