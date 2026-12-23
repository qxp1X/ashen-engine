"""Checks for movie export. Run with ./run.sh test.

Real encodes use libx264 on the CPU. Everything about NVENC runs against small shell
scripts that answer like FFmpeg, so no test needs or touches a graphics card.
"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in ("mac", "linux/lib", "linux"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

import encode

WIDTH, HEIGHT, FPS, FRAMES = 320, 180, 12, 30


def moving():
    """Frames in which every pixel changes."""
    y, x = np.mgrid[:HEIGHT, :WIDTH]
    for i in range(FRAMES):
        yield np.dstack(((x + i*5) % 256, (y + i*3) % 256, (x + y + i*7) % 256)).astype(np.uint8)


def ramp(kind, low=.04, high=.14):
    """Grey frames with a smooth, dark, slowly drifting ramp across the width. Banding shows here first."""
    for i in range(6):
        level = low + (high-low)*(np.arange(WIDTH)+.5)/WIDTH + .0005*i
        row = np.round(level*np.iinfo(kind).max).astype(kind)
        yield np.broadcast_to(row[None, :, None], (HEIGHT, WIDTH, 3))


def luma(exe, path, pixels):
    """Brightness codes of a movie as they are stored, (frames, height, width)."""
    raw = subprocess.run([exe, "-nostdin", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", pixels, "-"],
                         check=True, capture_output=True).stdout
    values = np.frombuffer(raw, "<u2" if "10" in pixels else np.uint8)
    return values.reshape(6, -1)[:, :WIDTH*HEIGHT].reshape(6, HEIGHT, WIDTH).astype(int)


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
        # A test that means NVENC says so. Nothing here may reach a real card.
        os.environ["ASHEN_ENCODER"] = "libx264"
        self.forget()
        self.addCleanup(self.forget)

    def forget(self):
        for cached in (encode.ffmpeg, encode._build, encode._problem):
            cached.cache_clear()


class RealMovies(Fresh):
    def test_every_ffmpeg_keeps_the_colour_tags(self):
        """FFmpeg 8 drops primaries and transfer that are only given as output options."""
        for exe in builds():
            os.environ["ASHEN_FFMPEG"] = exe
            self.forget()
            for codec, name, pixels in (("h264", "film.mp4", "yuv420p(tv, bt709, progressive)"),
                                        ("prores", "film.mov", "yuv422p10le(bt709, progressive)")):
                with self.subTest(ffmpeg=exe, codec=codec), tempfile.TemporaryDirectory(dir=self.folder) as out:
                    path = encode.write(Path(out) / name, moving(), FPS, WIDTH, HEIGHT, codec)
                    # Naming bt709 once means matrix, primaries and transfer all carry it.
                    shown = subprocess.run([exe, "-nostdin", "-hide_banner", "-i", str(path)],
                                           capture_output=True, text=True).stderr
                    self.assertIn(pixels, shown)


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


class TenBits(Fresh):
    """The ramp goes through real encoders. Steps are counted in the decoded movie."""

    def movie(self, exe, codec, name, kind, film=False):
        os.environ["ASHEN_FFMPEG"] = exe
        self.forget()
        try:
            encoder = encode.select(codec, None, WIDTH, HEIGHT, FPS, film)
        except RuntimeError as reason:
            self.skipTest(str(reason))
        out = Path(tempfile.mkdtemp(dir=self.folder))
        return encode.write(out / name, ramp(kind), FPS, WIDTH, HEIGHT, codec, encoder)

    def test_a_dark_ramp_keeps_its_steps(self):
        for exe in builds():
            with self.subTest(ffmpeg=exe):
                plain = luma(exe, self.movie(exe, "h264", "film.mp4", np.uint8), "yuv420p")
                coarse = len(np.unique(plain[3, 90]))
                for codec, name, pixels, step in (("hevc10", "film.mp4", "yuv420p10le", 2),
                                                  ("prores", "film.mov", "yuv422p10le", 1)):
                    fine = luma(exe, self.movie(exe, codec, name, np.uint16, film=True), pixels)
                    self.assertGreater(len(np.unique(fine[3, 90])), 3.5*coarse, codec)
                    # HEVC may move a pixel by a code or two when it compresses. ProRes has bits to spare.
                    jumps = np.abs(np.diff(fine, axis=2))
                    self.assertLessEqual(jumps.max(), step, codec)
                    self.assertLess((jumps > 1).mean(), .001, codec)
                    wanted = np.stack([64 + f[..., 0]/65535*876 for f in ramp(np.uint16)])
                    self.assertLess(np.abs(fine-wanted).mean(), .6, codec)

    def test_white_and_grey_keep_their_level(self):
        """White is code 940. FFmpeg alone makes 943 of 16-bit white."""
        for exe in builds():
            for codec, name, pixels in (("hevc10", "film.mp4", "yuv420p10le"), ("prores", "film.mov", "yuv422p10le")):
                for level in (1, .5, .1, 0):
                    with self.subTest(ffmpeg=exe, codec=codec, level=level):
                        flat = lambda kind: [np.full((HEIGHT, WIDTH, 3), round(level*65535), kind)]*6
                        with patch(f"{__name__}.ramp", flat):
                            path = self.movie(exe, codec, name, np.uint16, film=True)
                        codes = luma(exe, path, pixels)
                        self.assertLessEqual(np.abs(codes-(64+876*level)).max(), 1)

    @unittest.skipUnless(shutil.which("ffprobe"), "needs ffprobe")
    def test_files_say_what_they_are(self):
        keys = ("codec_name", "profile", "codec_tag_string", "pix_fmt", "color_space", "color_transfer",
                "color_primaries", "has_b_frames")
        for exe in builds():
            for codec, name, facts in (("hevc10", "film.mp4", ("hevc", "Main 10", "hvc1", "yuv420p10le")),
                                       ("prores", "film.mov", ("prores", "Standard", "apcn", "yuv422p10le"))):
                with self.subTest(ffmpeg=exe, codec=codec):
                    path = self.movie(exe, codec, name, np.uint16, film=True)
                    video = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                                                      check=True, capture_output=True).stdout)["streams"][0]
                    self.assertEqual(tuple(video[k] for k in keys), (*facts, "bt709", "bt709", "bt709", 0))
                    if codec == "hevc10":
                        self.assertEqual(video["color_range"], "tv")

    def test_frames_are_never_padded_or_cut_down(self):
        os.environ["ASHEN_FFMPEG"] = next(iter(builds()))
        for codec, depth, kind in (("prores", 10, np.uint8), ("prores", 8, np.uint16), ("h264", 8, np.uint16)):
            encoder = encode.Encoder("prores_ks" if codec == "prores" else "libx264", "", encode.ffmpeg(), "", "", depth)
            with self.assertRaisesRegex(ValueError, "Expected uint"):
                encode.write(self.folder / "film.mov", ramp(kind), FPS, WIDTH, HEIGHT, codec, encoder)


class Hdr(Fresh):
    """Known light goes through the shader, FFmpeg and libx265, and comes back as known PQ codes.

    This proves the numbers and the tags. Nothing here can say how it looks on an HDR display.
    """
    # Linear Rec.709, 1 is white. Dark and mid greys, white, highlights and strong colours.
    PATCHES = ((0, 0, 0), (.0005,)*3, (.01,)*3, (.18,)*3, (1,)*3, (1.8,)*3, (3,)*3, (20,)*3,
               (1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .2, .05), (4, 1, .2), (.02, .05, .3), (0, 6, 6), (.6, .6, 0))

    def signal(self):
        """PQ R'G'B' of the patches from the definitions, without the shader's rounded matrix."""
        def to_xyz(primaries):
            columns = np.array([(x/y, 1, (1-x-y)/y) for x, y in primaries]).T
            white = np.array([.3127/.3290, 1, (1-.3127-.3290)/.3290])
            return columns * np.linalg.solve(columns, white)
        wide = np.linalg.solve(to_xyz(((.708, .292), (.170, .797), (.131, .046))),
                               to_xyz(((.640, .330), (.300, .600), (.150, .060))))
        nits = 203*np.array(self.PATCHES, float) @ wide.T
        peak = nits.max(axis=1, keepdims=True)
        nits *= np.where(peak > 400, (1000-600*np.exp((400-peak)/600))/np.maximum(peak, 1), 1)
        m1, m2, c1, c2, c3 = 2610/16384, 2523/4096*128, 3424/4096, 2413/4096*32, 2392/4096*32
        y = np.clip(nits/10000, 0, 1)**m1
        return ((c1+c2*y)/(1+c3*y))**m2

    def frame(self, subframes=1, samples=1):
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        colours = ", ".join(f"vec3({r}, {g}, {b})" for r, g, b in np.array(self.PATCHES, float)**(1/2.2))
        count = len(self.PATCHES)
        hooks = {"GLSL_COMMON": f"const vec3 patches[{count}] = vec3[{count}]({colours});",
                 "GLSL_SKY": f"sky = patches[min(int((fragIn.ndc.x*.5+.5)*{count}.), {count-1})];"}
        stage = Stage(0, 1)
        with Renderer(WIDTH*2, HEIGHT, 8, samples, source=shader(hooks), features={"quality": 1, "hdr": 1},
                      values={"subframes": subframes}, depth=16) as r:
            return r.render(stage.scene, stage.view)

    def test_reference_points(self):
        """The published anchors: 203 nits is 58 percent PQ, and the roll-off stays under 1000 nits, 75.2 percent."""
        signal = self.signal()
        self.assertAlmostEqual(signal[4, 0], .5807, 4)
        self.assertLess(signal.max(), .7519)
        self.assertGreater(signal[7, 0], .75)

    def test_light_becomes_the_right_codes(self):
        signal = self.signal()
        middle = (np.arange(len(signal))*2+1)*WIDTH//len(signal)
        for subframes, samples in ((1, 1), (4, 4)):
            picture = self.frame(subframes, samples)
            self.assertEqual(picture.dtype, np.uint16)
            self.assertLess(np.abs(picture[HEIGHT//2, middle]/65535-signal).max()*1023, .5)

    @unittest.skipUnless(shutil.which("ffprobe"), "needs ffprobe")
    def test_the_movie_holds_those_codes_and_says_so(self):
        signal, picture = self.signal(), self.frame()
        light = signal @ (.2627, .6780, .0593)
        wanted = np.column_stack((64+876*light, 512+896*(signal[:, 2]-light)/1.8814, 512+896*(signal[:, 0]-light)/1.4746))
        middle = (np.arange(len(signal))*2+1)*WIDTH//len(signal)
        for exe in builds():
            with self.subTest(ffmpeg=exe):
                os.environ["ASHEN_FFMPEG"] = exe
                self.forget()
                try:
                    encoder = encode.select("hdr", None, WIDTH*2, HEIGHT, FPS, True)
                except RuntimeError as reason:
                    self.skipTest(str(reason))
                path = encode.write(Path(tempfile.mkdtemp(dir=self.folder)) / "film.mp4", [picture]*6, FPS, WIDTH*2,
                                    HEIGHT, "hdr", encoder)
                video = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
                                                  check=True, capture_output=True).stdout)["streams"][0]
                self.assertEqual([video[k] for k in ("codec_name", "profile", "codec_tag_string", "pix_fmt", "color_range",
                                                     "color_space", "color_transfer", "color_primaries")],
                                 ["hevc", "Main 10", "hvc1", "yuv420p10le", "tv", "bt2020nc", "smpte2084", "bt2020"])
                raw = subprocess.run([exe, "-nostdin", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt",
                                      "yuv420p10le", "-"], check=True, capture_output=True).stdout
                last = np.frombuffer(raw, "<u2").reshape(6, -1)[-1].astype(int)
                size = WIDTH*2*HEIGHT
                y, u, v = last[:size].reshape(HEIGHT, -1), *last[size:].reshape(2, HEIGHT//2, -1)
                found = np.column_stack((y[HEIGHT//2, middle], u[HEIGHT//4, middle//2], v[HEIGHT//4, middle//2]))
                self.assertLessEqual(np.abs(found-wanted).max(), 1, f"\n{np.round(wanted, 1)}\n{found}")


class Fakes(Fresh):
    """FFmpeg stand-ins on a PATH of their own."""

    MOVIE = '/bin/cat >/dev/null; for last; do :; done; echo movie >"$last"'

    def setUp(self):
        super().setUp()
        os.environ["PATH"] = str(self.folder / "nothing")
        os.environ["ASHEN_ENCODER"] = ""

    def fake(self, name, version, encoders, body=MOVIE, pixels="yuv420p yuv420p10le p010le yuv422p10le"):
        exe = self.folder / name / "ffmpeg"
        exe.parent.mkdir()
        listing = "".join(f" V....D {e:20} words\n" for e in encoders.split())
        exe.write_text(f"""#!/bin/sh
echo "$*" >>"{exe.parent}/log"
case "$*" in
-version) echo "ffmpeg version {version} Copyright (c) the FFmpeg developers";;
*-encoders) echo "{listing}";;
*encoder=*) echo "    Supported pixel formats: {pixels}";;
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

    def test_auto_never_picks_hevc(self):
        self.install(self.fake("a", "8.0", "libx264 hevc_nvenc"))
        self.assertEqual(self.select("auto").name, "libx264")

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


class TenBitSelection(Fakes):
    def deep(self, encoder=None, codec="hevc10", film=True):
        return encode.select(codec, encoder, 64, 36, 30, film)

    def test_auto_tries_the_card_and_then_the_cpu(self):
        self.install(self.fake("a", "7.0", "libx265"), self.fake("b", "8.0", "libx265 h264_nvenc hevc_nvenc"))
        choice = self.deep("auto")
        self.assertEqual((choice.name, choice.version, choice.depth), ("hevc_nvenc", "8.0", 10))
        self.forget()
        self.install(self.fake("c", "8.0", "libx264 libx265 hevc_nvenc", "echo 'No capable devices found' >&2; exit 1"))
        os.environ["PATH"] = ""
        choice = self.deep()
        self.assertEqual((choice.name, choice.requested, choice.depth), ("libx265", "auto", 10))
        self.assertIn("no card here", choice.note)

    def test_the_variable_picks_the_cpu_or_the_card(self):
        for name, twin in (("libx264", "libx265"), ("h264_nvenc", "hevc_nvenc"), ("hevc_nvenc", "hevc_nvenc"),
                           ("libx265", "libx265"), ("", "auto")):
            os.environ["ASHEN_ENCODER"] = name
            self.assertEqual(encode.requested("hevc10"), twin)
        for codec, name in (("hevc10", "libx264"), ("hevc10", "h264_nvenc"), ("h264", "libx265")):
            with self.assertRaisesRegex(ValueError, "10-bit HEVC"):
                encode.requested(codec, name)

    def test_a_build_for_8_bits_is_refused(self):
        """FFmpeg would convert the frames to 8 bits and say nothing."""
        self.install(self.fake("a", "7.0", "libx265 prores_ks", pixels="yuv420p yuv444p"))
        for encoder, codec in (("libx265", "hevc10"), (None, "prores")):
            with self.assertRaisesRegex(RuntimeError, "takes no 10-bit pictures"):
                self.deep(encoder, codec)
        self.assertEqual(self.deep(None, "prores", film=False).depth, 8)


class Commands(unittest.TestCase):
    """The complete argument lists, so a change to one is a decision."""
    maxDiff = None
    START = ("/x/ffmpeg -nostdin -hide_banner -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 1920x1080 "
             "-framerate 30 -i pipe:0 -an -map_metadata -1 -vf scale=out_color_matrix=bt709:out_range=tv:"
             "flags=accurate_rnd+full_chroma_int,setparams=range=tv:colorspace=bt709:color_primaries=bt709:"
             "color_trc=bt709,format=")
    RATE = ("-b:v 26391272 -maxrate 39586908 -bufsize 52782544 -g 60 -bf 0 -movflags +faststart -f mp4 out")
    NVENC = "-preset p6 -tune hq -rc vbr -multipass fullres -spatial-aq 1"

    def check(self, encoder, words, depth=8):
        start = self.START if depth == 8 else self.START.replace("rgb24", "rgb48le").replace(
            "-vf ", "-vf lutrgb=r=val*256/257:g=val*256/257:b=val*256/257,")
        self.assertEqual(" ".join(encode.command("/x/ffmpeg", encoder, "out", 30, 1920, 1080, depth)), start+words)

    def test_libx264(self):
        self.check("libx264", f"yuv420p -c:v libx264 -profile:v high -preset medium {self.RATE}")

    def test_h264_nvenc(self):
        self.check("h264_nvenc", f"yuv420p -c:v h264_nvenc -profile:v high {self.NVENC} {self.RATE}")

    def test_hevc_nvenc(self):
        self.check("hevc_nvenc", f"yuv420p -c:v hevc_nvenc -profile:v main -tag:v hvc1 {self.NVENC} {self.RATE}")

    def test_prores(self):
        for depth in (8, 10):
            self.check("prores_ks", "yuv422p10le -c:v prores_ks -profile:v 2 -vendor apl0 -f mov out", depth)

    def test_ten_bit_hevc(self):
        self.check("libx265", "yuv420p10le -c:v libx265 -profile:v main10 -tag:v hvc1 -preset medium "
                   f"-x265-params log-level=error:open-gop=0 {self.RATE}", 10)
        self.check("hevc_nvenc", f"p010le -c:v hevc_nvenc -profile:v main10 -tag:v hvc1 {self.NVENC} {self.RATE}", 10)
        words = " ".join(encode.command("/x/ffmpeg", "libx265", "out", 30, 1920, 1080, 10, True))
        self.assertIn("scale=out_color_matrix=bt2020:out_range=tv:flags=accurate_rnd+full_chroma_int,setparams=range=tv:"
                      "colorspace=bt2020nc:color_primaries=bt2020:color_trc=smpte2084,format=yuv420p10le", words)
        for encoder in ("libx264", "h264_nvenc"):
            with self.assertRaises(KeyError):
                encode.command("/x/ffmpeg", encoder, "out", 30, 1920, 1080, 10)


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
        self.assertEqual((receipt["codec"], receipt["plan"]["format"]), ("hevc", "HEVC SDR MP4"))

    def test_ten_bits_need_film(self):
        nvenc = self.fake("a", "8.0", "libx264 h264_nvenc hevc_nvenc prores_ks")
        self.install(nvenc)
        result, receipt = self.render(codec="hevc10")
        self.assertEqual(json.loads(result["content"][0]["text"])["path"], "codec")
        self.assertIsNone(receipt)
        self.assertEqual(self.encodes(nvenc), [], "no test encode for a request that cannot work")
        _, receipt = self.render(codec="hevc10", quality="film", subframes=1)
        self.assertEqual({k: receipt["plan"][k] for k in ("codec", "format", "bit_depth", "encoder")},
                         dict(codec="hevc10", format="HEVC Main 10 SDR MP4", bit_depth=10, encoder="hevc_nvenc"))
        self.assertEqual(receipt["codec"], "hevc10")
        self.assertIn("-pix_fmt rgb48le", self.encodes(nvenc)[-1])

    def test_hdr_is_asked_for_by_name(self):
        from studio import opengl
        exe = self.fake("a", "7.0", "libx264 libx265")
        self.install(exe)
        result, _ = self.render(codec="hdr")
        self.assertIn("quality=film", result["content"][0]["text"])
        os.environ["ASHEN_ENCODER"] = "libx264"
        _, receipt = self.render(codec="hdr", quality="film", subframes=1)
        self.assertEqual({k: receipt["plan"][k] for k in ("codec", "format", "bit_depth", "encoder")},
                         dict(codec="hdr", format="HEVC Main 10 PQ BT.2020 MP4", bit_depth=10, encoder="libx265"))
        self.assertEqual(receipt["device"]["features"]["hdr"], 1)
        self.assertIn("color_trc=smpte2084", self.encodes(exe)[-1])
        shot = type("Shot", (), {"source": b"// POST from the shot"})()
        with self.assertRaisesRegex(Exception, "POST hook"):
            opengl.OpenGLStudio().render(shot, "render", {"codec": "hdr", "quality": "film"}, "")

    def test_the_receipt_tells_what_prores_carries(self):
        exe = self.fake("a", "7.0", "libx264 prores_ks")
        self.install(exe)
        for options, depth, pixels in (({}, 8, "rgb24"), ({"quality": "film", "subframes": 1}, 10, "rgb48le")):
            result, _ = self.render(codec="prores", **options)
            reply = json.loads(result["content"][0]["text"])
            self.assertEqual(json.loads(Path(reply["receipt"]).read_text())["plan"]["bit_depth"], depth)
            self.assertIn(f"-pix_fmt {pixels} ", self.encodes(exe)[-1])

    def test_studio_stops_before_the_first_frame(self):
        self.install(self.fake("a", "7.0", "libx264"))
        os.environ["ASHEN_ENCODER"] = "h264_nvenc"
        result, receipt = self.render()
        self.assertTrue(result["isError"])
        self.assertEqual(json.loads(result["content"][0]["text"])["path"], "encoder")
        self.assertEqual(list((self.folder / "takes").glob("shot-*")), [])

    def test_the_studio_option_overrides_the_environment(self):
        nvenc = self.fake("a", "8.0", "libx264 h264_nvenc")
        self.install(nvenc)
        os.environ["ASHEN_ENCODER"] = "h264_nvenc"
        _, receipt = self.render(encoder="libx264")
        self.assertEqual((receipt["plan"]["encoder"], receipt["plan"]["encoder_requested"]), ("libx264", "libx264"))
        self.assertEqual(len(self.encodes(nvenc)), 1, "the movie, and no test of a card")

    def test_the_studio_command_line_knows_encoders(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        self.install(self.fake("a", "8.0", "libx264 h264_nvenc"))
        for argv, status, text in (
                (["render", "start", "--encoder", "hevc_nvenc", "--dry-run"], 0, '"encoder":"hevc_nvenc"'),
                (["preview", "start", "--encoder", "libx264", "--dry-run"], 1, "PNG"),
                # A wrong option stops before the test encode.
                (["render", "start", "--encoder", "hevc_nvenc", "--quality", "standard", "--subframes", "4"], 1, "film")):
            with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()), \
                    patch.object(agent, "STORE", self.folder / "scenes"):
                self.assertEqual(agent.main(argv, backend=backend), status, out.getvalue())
            self.assertIn(text, out.getvalue())

    def test_dry_run_starts_nothing(self):
        exe = self.fake("a", "8.0", "libx264 h264_nvenc")
        self.install(exe)
        os.environ["ASHEN_ENCODER"] = "auto"
        result, _ = self.render(dry_run=True)
        self.assertEqual(json.loads(result["content"][0]["text"])["plan"]["encoder"], "auto")
        self.assertEqual(self.calls(exe), [])

    def test_bridge_stops_before_the_first_frame(self):
        import bridge
        self.install(self.fake("a", "7.0", "libx264"))
        with patch.object(bridge, "verify"), patch.object(bridge, "flight", side_effect=AssertionError), \
                redirect_stderr(io.StringIO()) as said, self.assertRaises(SystemExit) as stop:
            bridge.main(["preview", "--encoder", "h264_nvenc"])
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("Cannot use h264_nvenc: FFmpeg 7.0 has no h264_nvenc.", said.getvalue())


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
        noise = '/usr/bin/yes "a warning about this frame" | /usr/bin/head -n 11000 >&2; '
        self.write(noise + '/bin/cat >"$last"; ' + noise)
        self.assertEqual(self.left, ["film.mp4"])
        with self.assertRaises(RuntimeError) as caught:
            self.write(noise + '/bin/cat >"$last"; echo "the real cause" >&2; exit 1')
        self.assertTrue(str(caught.exception).endswith("this frame\nthe real cause"), caught.exception)
        self.assertLess(len(str(caught.exception)), 2200)

    def test_an_ffmpeg_that_stops_reading_and_stays_is_ended(self):
        with patch.object(encode, "PATIENCE", 3), self.assertRaisesRegex(RuntimeError, "stopped near frame 1"):
            self.write("exec /bin/sleep 60 <&-")
        self.assertEqual(self.left, [])

    def test_a_card_that_fails_midway_is_named_with_the_way_around_it(self):
        """The test encode passes and the movie fails. auto does not start again on the CPU."""
        exe = self.fake("card", "8.0", "libx264 h264_nvenc", self.LAST + """/usr/bin/head -c 700000 >"$last"
if [ $(/usr/bin/wc -c <"$last") = 700000 ]; then echo "the card went away" >&2; exit 1; fi""")
        self.install(exe)
        choice = self.select("auto", size=(WIDTH, HEIGHT), fps=FPS)
        self.assertEqual(choice.name, "h264_nvenc")
        with self.assertRaisesRegex(RuntimeError, "with h264_nvenc .*--encoder libx264 .*the card went away"):
            encode.write(self.folder / "film.mp4", moving(), FPS, WIDTH, HEIGHT, encoder=choice)
        deep = encode.Encoder("hevc_nvenc", "auto", exe, "8.0", depth=10)
        with self.assertRaisesRegex(RuntimeError, "with hevc_nvenc .*--encoder libx265 .*the card went away"):
            encode.write(self.folder / "film.mp4", list(ramp(np.uint16))*2, FPS, WIDTH, HEIGHT, "hevc10", deep)
        self.assertEqual(list(self.folder.glob("*.mp4")), [])


if __name__ == "__main__":
    unittest.main()
