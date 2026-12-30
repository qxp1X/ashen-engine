"""H.264, HEVC and ProRes export for Linux takes through FFmpeg.

Replaces the Mac VideoToolbox writer (mac/metal/Encode.mm) with the same
settings: High profile H.264, BT.709 colour tags, no B-frames, a keyframe every
two seconds and about 26 Mbps at 1080p30. FFmpeg comes from ASHEN_FFMPEG, the
pinned imageio-ffmpeg build installed by ./run.sh, or the system PATH.

The CPU encodes unless ASHEN_ENCODER or --encoder asks for something else. auto uses
an NVIDIA card (NVENC) if a short test encode works, and the CPU otherwise. A HEVC
movie gets the HEVC encoder of the same kind: libx265 for libx264 and hevc_nvenc for
h264_nvenc. hevc_nvenc makes every MP4 a HEVC movie.

Modified 2026-12-28 by qxp1X, unofficial Linux work: movies on an NVIDIA card, and errors when FFmpeg stops early or a
disk is full.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# A folder with a colon in its name cannot be on PATH.
BIN = (Path.home() / ".cache/ashen" if os.pathsep in str(ROOT) else ROOT / ".build") / "linux-bin"


ENCODERS = ("auto", "libx264", "h264_nvenc", "hevc_nvenc")
DEFAULT = "libx264"
HEVC = {"libx264": "libx265", "h264_nvenc": "hevc_nvenc"}  # what these mean when the movie is to be HEVC
PATIENCE = 20  # seconds for FFmpeg to answer or to finish a test encode


@dataclass(frozen=True)
class Encoder:
    """An encoder that works here, and the FFmpeg that has it."""
    name: str
    requested: str
    ffmpeg: str
    version: str
    note: str = ""

    def report(self):
        """For plans and receipts. Holds no paths."""
        return dict(encoder=self.name, encoder_requested=self.requested, ffmpeg_version=self.version)

    def __str__(self):
        return f"Encoder {self.name} · FFmpeg {self.version}" + (f" · {self.note}" if self.note else "")


@cache
def ffmpeg():
    """Return the FFmpeg executable and expose it as `ffmpeg` on PATH for helpers."""
    exe = os.environ.get("ASHEN_FFMPEG")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            exe = shutil.which("ffmpeg")
    if not exe or not Path(exe).is_file():
        raise RuntimeError("FFmpeg is unavailable. Rerun ./run.sh setup or install ffmpeg. The PNGs are safe.")
    exe = str(Path(exe).resolve())
    # lib/media.py looks for `ffmpeg` on PATH.
    BIN.mkdir(parents=True, exist_ok=True)
    link = BIN / "ffmpeg"
    if not link.is_symlink() or os.readlink(link) != exe:
        temporary = BIN / f".ffmpeg-{os.getpid()}"
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(exe)
        os.replace(temporary, link)
    os.environ["PATH"] = f"{BIN}{os.pathsep}{os.environ.get('PATH', '')}"
    return exe


def bitrate(width, height, fps):
    # About 26 Mbps at 1080p30 and 52 Mbps at 1080p60, as on the Mac.
    return min(max(14 * width * height * fps // 33, 2_000_000), 80_000_000)


def _run(args, data=None):
    """Run FFmpeg with a time limit. Gives its exit code, or None if it never finished, its output and its errors."""
    try:
        process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   start_new_session=True)
    except OSError as exc:
        return None, "", exc.strerror
    try:
        out, error = process.communicate(data, timeout=PATIENCE)
    except BaseException as exc:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)  # with anything it started
        process.communicate()
        if not isinstance(exc, subprocess.TimeoutExpired):
            raise
        return None, "", f"no answer within {PATIENCE} seconds"
    return process.returncode, out.decode(errors="replace"), error.decode(errors="replace")


@cache
def _build(exe):
    """The version of an FFmpeg and the names of its encoders."""
    match = re.match(r"ffmpeg version (\S+)", _run([exe, "-version"])[1])
    listing = _run([exe, "-nostdin", "-hide_banner", "-encoders"])[1]
    return match[1] if match else "unknown", frozenset(re.findall(r"^ V\S* (\S+)", listing, re.M))


def _reason(code, error):
    """The cause of a failed test encode in a few words."""
    lines = [re.sub(r"^(\[[^\]]*\] )+", "", line).strip(" .") for line in error.splitlines() if line.strip()]
    for pattern, meaning in ((r"Cannot load (\S+)", "the driver library {} is missing"),
                             (r"(nvenc API version|required Nvidia driver)", "the NVIDIA driver is too old for it"),
                             (r"(no CUDA-capable device)", "no NVIDIA card is visible"),
                             (r"(Frame dimensions? .*less than the minimum)", "it does not take pictures this small"),
                             (r"OpenEncodeSessionEx failed: ([^(]+)", "the card opened no encoder session ({})"),
                             (r"(No capable devices)", "no card here can encode this size")):
        for line in lines:
            if match := re.search(pattern, line, re.I):
                return meaning.format(match[1].strip())
    # FFmpeg names the cause first. Everything after it is the same cause passed along.
    return lines[0] if lines else f"exit code {code} and no movie"


@cache
def _problem(exe, name, width, height, fps):
    """Why this FFmpeg cannot use an encoder, or "" if it can. NVENC has to encode four real frames."""
    version, names = _build(exe)
    if name not in names:
        return f"FFmpeg {version} has no {name}"
    if not name.endswith("_nvenc"):
        return ""
    ramp = np.add.outer(np.arange(height), np.arange(width))
    frames = b"".join(np.repeat((ramp + 40*i).astype(np.uint8), 3).tobytes() for i in range(4))
    with tempfile.TemporaryDirectory(prefix="ashen-") as folder:
        path = Path(folder) / "test.mp4"
        code, _, error = _run(command(path, fps, width, height, encoder=Encoder(name, name, exe, version)), frames)
        if code == 0 and path.is_file() and path.stat().st_size:
            return ""
    return f"{name} in FFmpeg {version} failed a test encode, {_reason(code, error)}"


def candidates():
    """Every FFmpeg worth asking, best first. ASHEN_FFMPEG is the only one if set."""
    found = [ffmpeg()]
    if not os.environ.get("ASHEN_FFMPEG"):
        # Ask all of PATH. The first entry is often a link to the bundled build, ours or another checkout's.
        for folder in os.environ.get("PATH", "").split(os.pathsep):
            exe = shutil.which("ffmpeg", path=folder) if folder else None
            if exe and str(Path(exe).resolve()) not in found:
                found.append(str(Path(exe).resolve()))
    return found


def asked(encoder=None):
    """The encoder that somebody asked for: the argument, then ASHEN_ENCODER. None if nobody did."""
    name = encoder or os.environ.get("ASHEN_ENCODER") or None
    if name and name not in ENCODERS:
        raise ValueError(f"Unknown encoder {name}. Choose {', '.join(ENCODERS)}.")
    return name


def requested(codec="h264", encoder=None):
    """What that means for a movie of this codec."""
    if codec == "prores":
        if encoder:
            raise ValueError("ProRes has its own encoder. Choose one only for MP4 movies.")
        return "prores_ks"
    name = asked(encoder) or DEFAULT
    return HEVC.get(name, name) if codec == "hevc" else name


def select(codec, encoder, width, height, fps):
    """Find a working encoder before any frame is drawn. auto falls back to the CPU, a named one stops."""
    wanted = requested(codec, encoder)
    problems = []
    both = tuple(requested(codec, name) for name in ("h264_nvenc", DEFAULT)) if wanted == "auto" else (wanted,)
    for name in both:
        for exe in candidates():
            problem = _problem(exe, name, width, height, fps)
            if not problem:
                fallback = wanted == "auto" and name == both[-1]
                return Encoder(name, wanted, exe, _build(exe)[0], "; ".join(problems) if fallback else "")
            problems.append(problem)
    hint = ""
    if wanted.endswith("_nvenc") and all(" has no " in p for p in problems):
        hint = " The bundled FFmpeg comes without NVENC. Install your distribution's or set ASHEN_FFMPEG."
    raise RuntimeError(f"Cannot use {wanted}: {'; '.join(problems)}.{hint}")


def command(destination, fps, width, height, codec="h264", encoder=None):
    """The FFmpeg that reads frames and writes a movie. `encoder` is what select() found, or None for the CPU."""
    name = encoder.name if encoder else ""
    base = [encoder.ffmpeg if encoder else ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-framerate", str(fps),
            "-i", "pipe:0", "-an", "-map_metadata", "-1"]
    # Tag the frames themselves. FFmpeg 8 ignores -color_primaries and -color_trc on the output.
    scale = ("scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
             "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709")
    if codec == "prores":
        return base + ["-vf", scale + ",format=yuv422p10le", "-c:v", "prores_ks", "-profile:v", "2",
                       "-vendor", "apl0", "-f", "mov", str(destination)]
    rate = bitrate(width, height, fps)
    if codec == "hevc" or name in ("libx265", "hevc_nvenc"):
        rate = rate * 3 // 5
    if name.endswith("_nvenc"):
        style = ["-profile:v", "high"] if name == "h264_nvenc" else ["-profile:v", "main", "-tag:v", "hvc1"]
        return base + ["-vf", scale + ",format=yuv420p", "-c:v", name, *style, "-preset", "p6", "-tune", "hq",
                       "-rc", "vbr", "-multipass", "fullres", "-spatial-aq", "1", "-b:v", str(rate),
                       "-maxrate", str(rate * 3 // 2), "-bufsize", str(rate * 2), "-g", str(fps * 2), "-bf", "0",
                       "-movflags", "+faststart", "-f", "mp4", str(destination)]
    if codec == "hevc" or name == "libx265":
        return base + ["-vf", scale + ",format=yuv420p", "-c:v", "libx265", "-preset", "medium", "-b:v", str(rate),
                       "-x265-params", f"log-level=error:keyint={fps * 2}:bframes=0:vbv-maxrate={rate * 3 // 2000}:vbv-bufsize={rate // 500}",
                       "-tag:v", "hvc1", "-movflags", "+faststart", "-f", "mp4", str(destination)]
    return base + ["-vf", scale + ",format=yuv420p", "-c:v", "libx264", "-profile:v", "high",
                   "-preset", "medium", "-b:v", str(rate), "-maxrate", str(rate * 3 // 2),
                   "-bufsize", str(rate * 2), "-g", str(fps * 2), "-bf", "0",
                   "-movflags", "+faststart", "-f", "mp4", str(destination)]


def _messages():
    """A file for what FFmpeg says. On a full disk only memory still has room for it."""
    try:
        return open(os.memfd_create("errors"), "w+b")
    except OSError:  # an older system, or one that forbids it
        return tempfile.TemporaryFile()


def _diagnostic(errors):
    """Read the final diagnostic without loading a long log into memory."""
    errors.seek(max(0, errors.tell() - 8192))
    return errors.read(8192).decode(errors="replace").strip()


def _verify(path, count, fps, width, height, codec):
    """Check the staged video packets without decoding or retaining a frame index."""
    args = [ffmpeg(), "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file,pipe",
            "-copyts", "-i", str(path.absolute()), "-map", "0:V:0", "-c:v", "copy", "-f", "framecrc", "-"]
    actual = 0
    step = dimensions = encoded = None
    mistimed = None
    # These encoders write one packet per frame in presentation order (no B-frames).
    with tempfile.TemporaryFile(dir=path.parent) as errors, subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=errors) as probe:
        for line in probe.stdout:
            if line.startswith(b"#tb 0:"):
                up, down = map(int, line.split()[-1].split(b"/"))
                step = down / (up * float(Fraction(str(fps))))
            elif line.startswith(b"#dimensions 0:"):
                dimensions = line.split()[-1].decode()
            elif line.startswith(b"#codec_id 0:"):
                encoded = line.split()[-1].decode()
            elif line.startswith(b"0,"):
                pts, duration = map(int, line.split(b",", 4)[2:4])
                # Allow one tick of rounding, never an entire frame.
                if mistimed is None:
                    tolerance = min(1, step/2) if step else 0
                    if (not step or duration <= 0 or abs(pts - actual*step) > tolerance
                            or abs(pts+duration - (actual+1)*step) > tolerance):
                        mistimed = actual
                actual += 1
        if probe.wait():
            raise RuntimeError(f"FFmpeg could not verify the movie. {_diagnostic(errors)}".strip())
    if actual != count:
        raise RuntimeError(f"FFmpeg wrote {actual} of {count} video frames.")
    if mistimed is not None:
        raise RuntimeError(f"Unexpected timing at video frame {mistimed}. Expected {fps} fps.")
    if dimensions != f"{width}x{height}" or encoded != codec:
        raise RuntimeError(f"Expected {width}x{height} {codec} video, got {dimensions} {encoded}.")


def write(destination, frames, fps, width, height, codec="h264", *, ahead=False, encoder=None):
    """Encode an iterable of top-down RGB8 frames and atomically publish the file.

    With `ahead` the next frame is asked for while FFmpeg takes the last one, which
    keeps two frames in memory. Nobody may change a frame that was handed over.
    `encoder` is a name or what select() found. Without one the user's choice counts.
    """
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f"Keeping existing movie at {destination}.")
    if any(type(x) is not int or x <= 0 or x % 2 for x in (width, height)):
        raise ValueError("H.264 requires positive even frame dimensions.")
    if codec != "prores" and not isinstance(encoder, Encoder) and asked(encoder):
        encoder = select(codec, encoder, width, height, fps)
    if encoder:
        codec = "hevc" if encoder.name in ("libx265", "hevc_nvenc") else codec
    with tempfile.TemporaryDirectory(prefix=".movie-", dir=destination.parent) as staging:
        temp = Path(staging) / destination.name
        args = command(temp, fps, width, height, codec, encoder)
        # FFmpeg can fill a stderr pipe while we are blocked writing video.
        with _messages() as errors, subprocess.Popen(
                args, stdin=subprocess.PIPE, stderr=errors) as process, ThreadPoolExecutor(1) as beside:
            count = 0
            broken = False
            taken = None

            def take(rgb):
                nonlocal broken
                try:
                    # BufferedWriter accepts the contiguous RGB buffer directly.
                    process.stdin.write(rgb)
                except BrokenPipeError:
                    broken = True

            try:
                for rgb in frames:
                    rgb = np.ascontiguousarray(rgb)
                    if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
                        raise ValueError("Expected RGB8 frames at the requested dimensions")
                    # A BrokenPipeError from the frame source is a draw failure.
                    if ahead:
                        if taken:
                            taken.result()
                        taken = beside.submit(take, rgb)
                    else:
                        take(rgb)
                    if broken:
                        break
                    del rgb  # Release before requesting the next draw.
                    count += 1
                if taken:
                    taken.result()
            except BaseException:
                process.kill()
                raise
            finally:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    broken = True
            try:
                # With all frames it may take its time to finish the file. Without, it only has to say why.
                process.wait(PATIENCE if broken else None)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            except BaseException:
                process.kill()  # A wait that Ctrl-C ends leaves FFmpeg running.
                raise
            if process.returncode or broken or not count or not temp.is_file() or not temp.stat().st_size:
                detail = _diagnostic(errors)
                if broken and not detail:
                    detail = "The encoder stopped accepting frames early."
                lead = "FFmpeg could not write the movie."
                if encoder and encoder.name.endswith("_nvenc"):
                    lead = f"FFmpeg could not write the movie with {encoder.name}. Set ASHEN_ENCODER=libx264 to encode on the CPU instead."
                raise RuntimeError(f"{lead} {detail}".strip())
        _verify(temp, count, fps, width, height, codec)
        # Same filesystem. Never replace a movie that appeared during encoding.
        os.link(temp, destination)
    return destination


def stream(path, draw, frames, fps, width, height, *, hdr=False, hevc=False, encoder=None):
    """Draw and encode the frames of a Studio render. The same call as in mac/encode.py.

    All drawing stays on the calling thread, where OpenGL has its context.
    """
    if hdr:
        raise ValueError("The OpenGL backend exports SDR only")
    codec = "prores" if path.suffix == ".mov" else "hevc" if hevc else "h264"
    write(path, (draw(index / fps)() for index in range(frames)), fps, width, height, codec, ahead=True, encoder=encoder)


def _plain(path: Path) -> bool:
    return path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1


def movie(directory, ordered_paths, fps, size, encoder=None):
    """Encode the ordered PNGs of one take as Bridge-<fps>fps.mp4."""
    directory = Path(directory).resolve(strict=True)
    if type(fps) is not int or fps not in (6, 30, 60) or not ordered_paths:
        raise ValueError("Expected a nonempty 6, 30, or 60 fps take.")
    paths = [Path(p).absolute() for p in ordered_paths]
    for path in paths:
        if path.parent.resolve() != directory or path.suffix != ".png" or not _plain(path):
            raise ValueError(f"Expected an unlinked PNG inside the take: {path}")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate frame paths in this take.")

    def frames():
        for path in paths:
            with Image.open(path) as image:
                yield np.asarray(image.convert("RGB"))

    return write(directory / f"Bridge-{fps}fps.mp4", frames(), fps, *size, encoder=encoder)


def from_take(directory: Path, encoder=None) -> Path:
    """Retry an interrupted encode without repeating the render."""
    directory = directory.resolve(strict=True)
    receipt = directory / "receipt.json"
    if not _plain(receipt) or os.path.lexists(directory / "Incomplete.html"):
        raise ValueError("Choose a complete take with an unlinked receipt.json.")
    data = json.loads(receipt.read_bytes())
    if "mode" not in data:
        raise ValueError("This is not a Bridge take. A Studio render writes its movie itself.")
    if data.get("denied") != [] or not data.get("resources"):
        raise ValueError("Missing or failed resource audit.")
    mode, fps = data["mode"], data["fps"]
    if mode == "full" and fps in (30, 60):
        indices = range(8 * fps)
    elif mode == "crossing" and fps in (30, 60):
        indices = range(122 * fps // 30, 182 * fps // 30)
    elif mode == "preview" and fps == 6:
        indices = range(0, 240, 5)
    else:
        raise ValueError("Use a full, crossing, or preview take.")
    frames = data["frames"]
    paths = [directory / f"F{k:03}.png" for k in indices]
    if len(frames) != len(paths) or set(directory.glob("F*.png")) != set(paths):
        raise ValueError("Unexpected, missing, or extra frames.")
    for entry, index, path in zip(frames, indices, paths):
        if (entry["frame"] != index or entry["png"] != path.name
                or len(entry["samples"]) != (1 if mode == "preview" else 8)):
            raise ValueError(f"Receipt does not match the frame plan at {path.name}.")
    size = (640, 360) if mode == "preview" else (1920, 1080)
    if asked(encoder):
        encoder = select("h264", encoder, *size, fps)
        print(encoder, file=sys.stderr, flush=True)
    return movie(directory, paths, fps, size, encoder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="./run.sh encode", description="Make the MP4 of a completed Ashen Bridge take from its pictures. A Studio render writes its movie itself.")
    parser.add_argument("directory", type=Path, help="A completed Bridge take containing receipt.json")
    parser.add_argument("--encoder", choices=ENCODERS, help="Movie encoder. auto tries an NVIDIA card. Overrides ASHEN_ENCODER")
    args = parser.parse_args()
    try:
        print(from_take(args.directory, args.encoder))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"MP4 export failed: {exc}\n")
