"""Checks for the choice of the encoder and for whole movies. Run with ./run.sh test.

Real encodes use libx264 and libx265 on the CPU. Everything about NVENC runs against stand-ins.

Added 2026-12-23 by qxp1X, unofficial Linux work.
"""
from contextlib import redirect_stderr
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
from threading import enumerate as threads
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from test_encode import FPS, FRAMES, HEIGHT, ROOT, WIDTH, builds, moving
import encode
from ffmpeg_stand_in import NOISE, WHOLE, script
import test_encode


class Fresh(test_encode.Fresh):
    def setUp(self):
        super().setUp()
        # A test that means NVENC says so. Nothing here may reach a real card.
        os.environ["ASHEN_ENCODER"] = "libx264"

    def forget(self):
        for cached in (encode.ffmpeg, encode._build, encode._problem):
            cached.cache_clear()


class RealMovies(Fresh):
    def test_the_movie_has_the_codec_that_was_asked_for(self):
        """HEVC in particular: a movie that says H.264 instead looks just as good."""
        for exe in builds():
            os.environ["ASHEN_FFMPEG"] = exe
            self.forget()
            for codec, name in (("h264", "film.mp4"), ("hevc", "film.mp4"), ("prores", "film.mov")):
                with self.subTest(ffmpeg=exe, codec=codec), tempfile.TemporaryDirectory(dir=self.folder) as out:
                    path = encode.write(Path(out) / name, moving(), FPS, WIDTH, HEIGHT, codec)
                    shown = subprocess.run([exe, "-nostdin", "-hide_banner", "-i", str(path)],
                                           capture_output=True, text=True).stderr
                    self.assertIn(f"Video: {codec}", shown)

    @unittest.skipUnless(shutil.which("ffprobe"), "needs ffprobe")
    def test_libx264_movie(self):
        for exe in builds():
            os.environ["ASHEN_FFMPEG"] = exe
            self.forget()
            with self.subTest(ffmpeg=exe), tempfile.TemporaryDirectory(dir=self.folder) as out:
                path = encode.write(Path(out) / "film.mp4", moving(), FPS, WIDTH, HEIGHT)
                data = json.loads(subprocess.run(
                    ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-show_entries",
                     "frame=pict_type,key_frame", "-of", "json", str(path)],
                    check=True, capture_output=True).stdout)
                video = data["streams"][0]
                self.assertEqual({k: video[k] for k in (
                    "codec_name", "profile", "pix_fmt", "color_range", "color_space", "color_transfer",
                    "color_primaries", "width", "height", "has_b_frames", "r_frame_rate")},
                    dict(codec_name="h264", profile="High", pix_fmt="yuv420p", color_range="tv", color_space="bt709",
                         color_transfer="bt709", color_primaries="bt709", width=WIDTH, height=HEIGHT,
                         has_b_frames=0, r_frame_rate=f"{FPS}/1"))
                kinds = [frame["pict_type"] for frame in data["frames"]]
                self.assertEqual(len(kinds), FRAMES)
                self.assertNotIn("B", kinds)
                self.assertEqual([i for i, f in enumerate(data["frames"]) if f["key_frame"]], [0, 2*FPS])
                tags = {**video["tags"], **data["format"]["tags"]}
                self.assertNotIn("creation_time", tags)
                self.assertNotIn("/", "".join(tags.values()))

    def test_a_full_disk_is_named(self):
        """What FFmpeg says must not need room on the disk it could not write to."""
        disk = self.folder / "disk"
        disk.mkdir()
        code = ("import sys; sys.path[:0] = sys.argv[3:]\n"
                "import encode, numpy as np; from pathlib import Path\n"
                "encode.BIN = Path(sys.argv[2])\n"
                "noise = np.random.default_rng(1)\n"
                "frames = (noise.integers(0, 255, (360, 640, 3), np.uint8) for k in range(200))\n"
                "try: encode.write(Path(sys.argv[1]) / 'film.mp4', frames, 30, 640, 360)\n"
                "except RuntimeError as exc: print(exc, [p.name for p in Path(sys.argv[1]).iterdir()])\n")
        inside = 'mount -t tmpfs -o size=1M tmpfs "$1" || exit 77; shift; exec "$@"'
        done = subprocess.run(["unshare", "-rm", "sh", "-c", inside, "sh", str(disk), sys.executable, "-I", "-B", "-c", code, str(disk),
                               str(self.folder / "bin"), str(ROOT / "linux"), str(ROOT / "linux/lib"), str(ROOT / "mac")],
                              capture_output=True, text=True, timeout=120)
        if done.returncode == 77 or "unshare" in done.stderr:
            self.skipTest("no small disk of its own here")
        self.assertIn("No space left on device", done.stdout, done.stderr)
        self.assertTrue(done.stdout.endswith("[]\n"), done.stdout)


class Fakes(Fresh):
    """FFmpeg stand-ins on a PATH of their own."""

    def setUp(self):
        super().setUp()
        os.environ["PATH"] = str(self.folder / "nothing")
        os.environ["ASHEN_ENCODER"] = ""

    def fake(self, name, version, encoders, body=WHOLE):
        return script(self.folder / name, body, version, encoders)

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
        self.assertEqual(encode.requested(), encode.DEFAULT)
        self.assertIn(encode.DEFAULT, encode.ENCODERS)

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
                ("none", "libx264", WHOLE, "FFmpeg 8.0 has no h264_nvenc"),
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

    def check(self, encoder, words):
        self.assertEqual(" ".join(encode.command("out", 30, 1920, 1080, encoder=encode.Encoder(encoder, encoder, "/x/ffmpeg", "8.0"))),
                         self.START+words)

    def test_libx264(self):
        self.check("libx264", f"yuv420p -c:v libx264 -profile:v high -preset medium {self.RATE}")

    def test_h264_nvenc(self):
        self.check("h264_nvenc", f"yuv420p -c:v h264_nvenc -profile:v high {self.NVENC} {self.RATE}")

    def test_hevc_nvenc(self):
        rate = "-b:v 15834763 -maxrate 23752144 -bufsize 31669526 -g 60 -bf 0 -movflags +faststart -f mp4 out"
        self.check("hevc_nvenc", f"yuv420p -c:v hevc_nvenc -profile:v main -tag:v hvc1 {self.NVENC} {rate}")

    def test_libx265(self):
        self.check("libx265", "yuv420p -c:v libx265 -preset medium -b:v 15834763 -x265-params log-level=error:keyint=60:"
                              "bframes=0:vbv-maxrate=23752:vbv-bufsize=31669 -tag:v hvc1 -movflags +faststart -f mp4 out")

    def test_prores(self):
        self.check("prores_ks", "yuv422p10le -c:v prores_ks -profile:v 2 -vendor apl0 -f mov out")


class Movies(Fakes):
    SCENE = {"version": "1", "duration": .25, "camera": {"eye": [0, -4, 1], "target": [0, 0, 0]},
             "materials": {"red": {"color": "#cc2211"}}, "objects": {"ball": {"shape": "sphere", "material": "red"}}}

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
        self.assertEqual(self.said.getvalue().strip(), "Encoder h264_nvenc · FFmpeg 8.0")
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
                self.assertEqual((receipt["codec"], receipt["plan"]["codec"], receipt["plan"]["encoder"]), ("hevc", "hevc", wanted))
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
    """A film is joined from pieces that are kept. The shared code does not know that there is a choice of encoder."""

    def setUp(self):
        super().setUp()
        from studio import film
        self.studio = film
        film.python.__globals__["_settle"].cache_clear()
        (self.folder / "film").mkdir()
        self.install(self.fake("a", "8.0", "libx264 libx265 h264_nvenc hevc_nvenc"))

    def film(self, encoder="", final=False, **more):
        """The film as a new process would lay it out."""
        os.environ["ASHEN_ENCODER"] = encoder
        self.forget()
        shot = {"name": "ball", "scene": Movies.SCENE, "seconds": .25}
        (self.folder / "film/film.json").write_text(json.dumps({"shots": [shot], "size": "128x72", **more}))
        return self.studio.Film(self.folder / "film", final)

    def test_the_shared_module_is_the_macs(self):
        self.assertEqual(Path(self.studio.__file__), ROOT / "mac/studio/film.py")

    def test_a_piece_is_not_taken_from_another_encoder(self):
        kept = self.film().pieces()[0]
        kept.file.parent.mkdir()
        kept.file.write_text("movie")
        kept.file.with_suffix(".json").write_text('{"from": {}}')
        self.assertTrue(self.film().pieces()[0].good())
        self.assertTrue(self.film("libx264").pieces()[0].good(), "the default by its name")
        for encoder in ("h264_nvenc", "auto", "hevc_nvenc"):
            film = self.film(encoder)
            self.assertFalse(film.pieces()[0].good(), encoder)
            self.assertNotEqual(self.studio.plan_key(film), self.studio.plan_key(self.film()), encoder)
        self.assertRegex(kept.file.name, r"^[0-9a-f]{20}\.mp4$")  # by this name old pieces are found and removed

    def started(self, call="helper; helper()"):
        """What a process that the film starts finds in its environment, and which encoder it takes."""
        code = self.studio.python(call)[-1]
        self.assertIn("from studio.film import "+call, code)  # by this the shared code knows its own processes
        words = "import encode; print(os.environ['ASHEN_ENCODER'], encode.requested('h264'), encode.requested('hevc'))"
        code = f"import sys; sys.path.insert(0, {str(ROOT / 'linux')!r}); {code.partition('import sys;')[0]}{words}"
        return subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, check=True).stdout.split()

    def test_all_helpers_get_the_encoder_that_auto_came_to(self):
        for codec, encoder, wanted in (("h264", "auto", ["h264_nvenc", "h264_nvenc", "hevc_nvenc"]),
                                       ("hevc", "auto", ["hevc_nvenc", "hevc_nvenc", "hevc_nvenc"]),
                                       ("hevc", "", ["libx264", "libx264", "libx265"]),
                                       ("h264", "libx264", ["libx264", "libx264", "libx265"])):
            with self.subTest(codec=codec, encoder=encoder):
                self.film(encoder, True, codec=codec).pieces()
                self.assertEqual(self.started(), wanted)

    def test_a_process_of_the_film_does_not_ask_ffmpeg_again(self):
        """The shared code waits about a second for the first one to say that it runs. A test encode takes longer."""
        exe = self.fake("b", "8.0", "libx264 h264_nvenc")
        self.install(exe)
        key = self.film("auto").pieces()[0].key
        before = len(self.calls(exe))
        self.assertGreater(before, 0)
        self.film("auto").pieces()
        self.assertEqual(len(self.calls(exe)), before, "once for a film, not for every piece or question")
        with patch.dict(os.environ, {"ASHEN_FILM_ENCODER": "h264_nvenc"}):
            self.assertEqual(self.film("h264_nvenc").pieces()[0].key, key)
        self.assertEqual(len(self.calls(exe)), before)

    def test_a_busy_card_does_not_stop_a_running_film(self):
        """Every question about a film is a new process and would try the card again."""
        def ask(card, **more):
            self.install(card)
            self.studio.python.__globals__["_settle"].cache_clear()
            return self.film("auto", **more)

        free = self.fake("b", "8.0", "libx264 h264_nvenc")
        busy = self.fake("c", "8.0", "libx264 h264_nvenc", 'echo "No capable devices found" >&2; exit 1')
        film = ask(free)
        film.pieces()
        first = self.studio.python(
            f"Film, Path, os, plan_key, time, write; film = Film(Path({str(film.folder)!r}), False); key = plan_key(film); "
            "write(film.folder/'pieces/now.json', dict(pid=os.getpid(), final=False, film=key, new=1)); print(key, flush=True); time.sleep(60)")
        film.folder.joinpath("pieces").mkdir()
        lead = subprocess.Popen(first, stdout=subprocess.PIPE, text=True, start_new_session=True)
        self.addCleanup(lead.stdout.close)
        self.addCleanup(lead.wait)
        self.addCleanup(lead.kill)
        key = lead.stdout.readline().strip()
        self.assertEqual(key, self.studio.plan_key(ask(free)))
        self.assertEqual(self.studio.plan_key(ask(busy)), key)
        with patch.object(self.studio, "halt", side_effect=AssertionError("the film was stopped")):
            self.assertIn("drawing", self.studio.advance(str(film.folder), wait=0))
        self.assertIsNone(lead.poll())
        self.assertNotEqual(self.studio.plan_key(self.film("libx264")), key, "a choice of the user counts at once")

        lead.kill()
        lead.wait()
        self.assertEqual(ask(busy).pieces()[0].key, self.film("libx264").pieces()[0].key, "nothing runs and nothing is drawn")
        for piece in ask(free).pieces():
            piece.file.write_text("movie")
            piece.file.with_suffix(".json").write_text('{"from": {}}')
        self.assertEqual(self.studio.plan_key(ask(busy)), key, "a finished film stays finished")
        self.assertEqual(ask(busy, look=dict(bloom=.2)).pieces()[0].key, self.film("libx264", look=dict(bloom=.2)).pieces()[0].key, "another film")

    def test_a_damaged_note_of_the_encoder_is_ignored(self):
        """Anyone can open the pieces folder. A note that makes no sense counts as none."""
        self.install(self.fake("b", "8.0", "libx264 h264_nvenc"))
        wanted = self.film("h264_nvenc").pieces()[0].key
        note = self.folder / "film/pieces/encoder-draft.json"
        note.parent.mkdir()
        for words in ('{"encoder": ', "[]", '"libx264"', "null", "5", "{}", '{"encoder": ["libx264"]}',
                      '{"encoder": {"name": 1}}', '{"encoder": "libx264", "pieces": 7}'):
            note.write_text(words)
            with self.subTest(words):
                self.assertEqual(self.film("auto").pieces()[0].key, wanted)

    def test_the_record_names_the_encoder(self):
        film = self.film("h264_nvenc")
        with patch.dict(self.studio.finish.__globals__, _finish=lambda *a: dict(movie="film.mp4")):
            self.assertEqual(self.studio.finish(film, [], {}), dict(movie="film.mp4", encoder="h264_nvenc"))

    def test_an_encoder_that_cannot_work_stops_the_film(self):
        from studio.schema import Problem
        self.install(self.fake("b", "7.0", "libx264"))
        self.studio.python.__globals__["_settle"].cache_clear()
        with self.assertRaisesRegex(Problem, "FFmpeg 7.0 has no h264_nvenc") as caught:
            self.film("h264_nvenc").pieces()
        self.assertEqual(caught.exception.path, "encoder")


class Endings(Fakes):
    """What becomes of a movie when FFmpeg does not end as it should."""

    def write(self, body, limit=20):
        """Export through a stand-in and give up after limit seconds. Returns the folder of the movie."""
        name = f"build-{len(list(self.folder.iterdir()))}"
        self.forget()
        self.install(self.fake(name, "7.0", "libx264", body))
        out = self.folder / f"{name}-out"
        out.mkdir()

        def stop(*_):
            raise TimeoutError(f"the export still hangs after {limit} seconds")
        previous = signal.signal(signal.SIGALRM, stop)
        signal.alarm(limit)
        try:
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
                ("stops early and says all is well", f'/usr/bin/head -c {size*3} >"$last"', "stopped near frame"),
                ("leaves out the last frame", f'/usr/bin/head -c {size*(FRAMES-1)} >"$last"', f"near frame {FRAMES}"),
                ("dies midway", f'/usr/bin/head -c {size*3} >"$last"; echo boom >&2; exit 3', "stopped near.* boom"),
                ("is killed", f'/usr/bin/head -c {size*3} >"$last"; kill -9 $$', "stopped near frame"),
                ("dies after the last frame", '/bin/cat >"$last"; echo boom >&2; exit 3', "with libx264. boom"),
                ("writes nothing", "/bin/cat >/dev/null", "could not write the movie")):
            with self.subTest(name):
                with self.assertRaisesRegex(RuntimeError, words):
                    self.write(body)
                self.assertEqual(self.left, [])
        self.assertEqual((self.write('/bin/cat >"$last"') / "film.mp4").stat().st_size, size*FRAMES)

    def test_many_errors_do_not_block_the_export(self):
        """A pipe holds 64 kB, and these are 300. FFmpeg can say that much in a long movie."""
        noise = NOISE.format(11000)
        self.write(noise + WHOLE + "; " + noise)
        self.assertEqual(self.left, ["film.mp4"])
        with self.assertRaises(RuntimeError) as caught:
            self.write(noise + WHOLE + '; echo "the real cause" >&2; exit 1')
        self.assertTrue(str(caught.exception).endswith("this frame\nthe real cause"), caught.exception)
        self.assertLess(len(str(caught.exception)), 2200)

    def test_an_ffmpeg_that_stops_reading_and_stays_is_ended(self):
        with patch.object(encode, "PATIENCE", 3), self.assertRaisesRegex(RuntimeError, "stopped near frame 1"):
            self.write("exec /bin/sleep 60 <&-")
        self.assertEqual(self.left, [])

    def test_an_ffmpeg_that_stands_still_is_ended(self):
        """encode.write alone, as ./run.sh encode uses it. The same limit as for movies that are drawn meanwhile."""
        for name, body in (("never reads", "exec /bin/sleep 60"),
                           ("stops in the middle", f'/usr/bin/head -c {WIDTH*HEIGHT*3*5} >"$last"; exec /bin/sleep 60'),
                           ("never ends", f"{WHOLE}; exec /bin/sleep 60")):
            with self.subTest(name), patch.object(encode, "STILL", 2), \
                    self.assertRaisesRegex(RuntimeError, "^FFmpeg made no progress with libx264 for 2 seconds and was ended.$"):
                self.write(body)
            self.assertEqual(self.left, [])
        self.assertEqual([t.name for t in threads() if "movie" in t.name], [])

    def test_a_check_that_never_ends_is_ended(self):
        exe = Path(self.fake("deaf", "7.0", "libx264"))
        exe.write_text(exe.read_text().replace("*framecrc*)", "*framecrc*) exec /bin/sleep 60;;\nnever)"))
        self.install(str(exe))
        with patch.object(encode, "STILL", 2), self.assertRaisesRegex(RuntimeError, "no progress with libx264 for 2 seconds"):
            encode.write(self.folder / "film.mp4", moving(), FPS, WIDTH, HEIGHT)
        self.assertEqual(list(self.folder.glob("*.mp4")) + list(self.folder.glob(".movie-*")), [])

    def test_a_slow_drawing_is_not_a_still_ffmpeg(self):
        def slow():
            for k, frame in enumerate(moving()):
                if k == 2:
                    sleep(4)
                yield frame
        self.install(self.fake("a", "7.0", "libx264"))
        with patch.object(encode, "STILL", 2):
            encode.write(self.folder / "film.mp4", slow(), FPS, WIDTH, HEIGHT)
        self.assertEqual((self.folder / "film.mp4").stat().st_size, WIDTH*HEIGHT*3*FRAMES)

    def test_a_card_that_fails_midway_is_named_with_the_way_around_it(self):
        """The test encode passes and the movie fails. auto does not start again on the CPU."""
        exe = self.fake("card", "8.0", "libx264 h264_nvenc", """/usr/bin/head -c 700000 >"$last"
if [ $(/usr/bin/wc -c <"$last") = 700000 ]; then echo "the card went away" >&2; exit 1; fi""")
        self.install(exe)
        choice = self.select("auto", size=(WIDTH, HEIGHT), fps=FPS)
        self.assertEqual(choice.name, "h264_nvenc")
        with self.assertRaisesRegex(RuntimeError, "with h264_nvenc .*ASHEN_ENCODER=libx264 .*the card went away"):
            encode.write(self.folder / "film.mp4", moving(), FPS, WIDTH, HEIGHT, encoder=choice)
        self.assertEqual(list(self.folder.glob("*.mp4")), [])


if __name__ == "__main__":
    unittest.main()
