"""H.264, HEVC and ProRes export for Linux takes through FFmpeg.

Replaces the Mac VideoToolbox writer (mac/metal/Encode.mm) with the same
settings: High profile H.264, BT.709 colour tags, no B-frames, a keyframe every
two seconds and about 26 Mbps at 1080p30. FFmpeg comes from ASHEN_FFMPEG, the
pinned imageio-ffmpeg build installed by ./run.sh, or the system PATH.

ASHEN_ENCODER or --encoder picks the encoder. auto uses an NVIDIA card (NVENC) if a
short test encode works and the CPU otherwise. A HEVC movie gets the HEVC encoder of
the same kind: libx265 for libx264 and hevc_nvenc for h264_nvenc.

Modified 2026-12-24 by qxp1X, unofficial Linux work: the encoder choice and an error
when FFmpeg does not finish a movie.
Modified 2026-12-25 by qxp1X, unofficial Linux work: write() can tell who draws the frames that
FFmpeg runs, and an odd size is refused in words that also fit ProRes. stream() draws while FFmpeg works.
"""
import argparse
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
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
from threading import Thread

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".build" / "linux-bin"
ENCODERS = ("auto", "libx264", "h264_nvenc", "hevc_nvenc")
DEFAULT = "libx264"
HEVC = {"libx264": "libx265", "h264_nvenc": "hevc_nvenc"}  # what these mean when the movie is to be HEVC
PATIENCE = 20  # seconds for FFmpeg to answer or finish a test encode
SAID = 2000  # last bytes of its errors that a message quotes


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
        raise RuntimeError("FFmpeg is unavailable. Rerun ./run.sh setup or install ffmpeg.")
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


def command(exe, encoder, destination, fps, width, height):
    codec = "prores" if encoder == "prores_ks" else "mp4"
    base = [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-framerate", str(fps),
            "-i", "pipe:0", "-an", "-map_metadata", "-1"]
    # Tag the frames themselves. FFmpeg 8 ignores -color_primaries and -color_trc on the output.
    scale = ("scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,"
             "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709")
    if codec == "prores":
        return base + ["-vf", scale + ",format=yuv422p10le", "-c:v", "prores_ks", "-profile:v", "2",
                       "-vendor", "apl0", "-f", "mov", str(destination)]
    rate = bitrate(width, height, fps)
    if encoder in ("libx265", "hevc_nvenc"):
        rate = rate * 3 // 5
    if encoder == "libx265":
        return base + ["-vf", scale + ",format=yuv420p", "-c:v", "libx265", "-preset", "medium", "-b:v", str(rate),
                       "-x265-params", f"log-level=error:keyint={fps * 2}:bframes=0:vbv-maxrate={rate * 3 // 2000}:vbv-bufsize={rate // 500}",
                       "-tag:v", "hvc1", "-movflags", "+faststart", "-f", "mp4", str(destination)]
    nvenc = ["-preset", "p6", "-tune", "hq", "-rc", "vbr", "-multipass", "fullres", "-spatial-aq", "1"]
    style = {"libx264": ["-profile:v", "high", "-preset", "medium"],
             "h264_nvenc": ["-profile:v", "high", *nvenc],
             "hevc_nvenc": ["-profile:v", "main", "-tag:v", "hvc1", *nvenc]}[encoder]
    return base + ["-vf", scale + ",format=yuv420p", "-c:v", encoder, *style, "-b:v", str(rate),
                   "-maxrate", str(rate * 3 // 2), "-bufsize", str(rate * 2), "-g", str(fps * 2), "-bf", "0",
                   "-movflags", "+faststart", "-f", "mp4", str(destination)]


def _run(args, data=None):
    """Run FFmpeg with a time limit. Returns its exit code (None if it never finished), output and errors."""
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
def _problem(exe, encoder, width, height, fps):
    """Why this FFmpeg cannot use an encoder, or "" if it can. NVENC has to encode four real frames."""
    version, names = _build(exe)
    if encoder not in names:
        return f"FFmpeg {version} has no {encoder}"
    if not encoder.endswith("_nvenc"):
        return ""
    ramp = np.add.outer(np.arange(height), np.arange(width))
    frames = b"".join(np.repeat((ramp + 40*i).astype(np.uint8), 3).tobytes() for i in range(4))
    with tempfile.TemporaryDirectory(prefix="ashen-") as folder:
        path = Path(folder) / "test.mp4"
        code, _, error = _run(command(exe, encoder, path, fps, width, height), frames)
        if code == 0 and path.is_file() and path.stat().st_size:
            return ""
    return f"{encoder} in FFmpeg {version} failed a test encode, {_reason(code, error)}"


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


def requested(codec="h264", encoder=None):
    """The encoder someone asked for: the argument, then ASHEN_ENCODER, then the default."""
    if codec == "prores":
        if encoder:
            raise ValueError("ProRes has its own encoder. Choose one only for MP4 movies.")
        return "prores_ks"
    name = encoder or os.environ.get("ASHEN_ENCODER") or DEFAULT
    if name not in ENCODERS:
        raise ValueError(f"Unknown encoder {name}. Choose {', '.join(ENCODERS)}.")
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


def _failure(encoder, frame, said):
    """Why there is no movie. frame is where FFmpeg stopped reading, None if it took them all."""
    text = bytes(said).decode(errors="replace").strip()
    if len(said) == SAID:
        text = "… " + (text.partition("\n")[2] or text)
    where = f" and stopped near frame {frame}" if frame else ""
    lead = f"FFmpeg could not write the movie with {encoder.name}{where}."
    if encoder.name.endswith("_nvenc"):
        lead += " Set ASHEN_ENCODER=libx264 to encode on the CPU instead."
    return f"{lead} {text}".strip()


def _listen(pipe, said):
    """Read FFmpeg's errors while it works. A full pipe would stop it, and then the export for good."""
    with pipe:
        while data := pipe.read1(65536):
            said += data
            del said[:-SAID]


def check_size(width, height):
    """Refuse a size that FFmpeg cannot encode right. An odd one stops an MP4 and spoils the last column of ProRes."""
    if any(type(x) is not int or x <= 0 or x % 2 for x in (width, height)):
        raise ValueError(f"A movie needs an even width and height, in MP4 and in ProRes. {width}x{height} does not fit.")


def write(destination, frames, fps, width, height, codec="h264", encoder=None, started=None):
    """Encode an iterable of top-down RGB8 frames and atomically publish the file.

    encoder is a name, a result of select() or None for the user's choice. started is called with the
    FFmpeg process and the folder of the unfinished movie before the first frame is asked for.
    """
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f"Keeping existing movie at {destination}.")
    check_size(width, height)
    if not isinstance(encoder, Encoder):
        encoder = select(codec, encoder, width, height, fps)
    with tempfile.TemporaryDirectory(prefix=".movie-", dir=destination.parent) as staging:
        temp = Path(staging) / destination.name
        process = subprocess.Popen(command(encoder.ffmpeg, encoder.name, temp, fps, width, height),
                                   stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        said = bytearray()
        listener = Thread(target=_listen, args=(process.stderr, said), daemon=True)
        listener.start()
        count, whole = 0, False
        try:
            if started:
                started(process, Path(staging))
            for rgb in frames:
                rgb = np.ascontiguousarray(rgb)
                if rgb.shape != (height, width, 3) or rgb.dtype != np.uint8:
                    raise ValueError("Expected RGB8 frames at the requested dimensions")
                process.stdin.write(rgb)
                process.stdin.flush()
                count += 1
            process.stdin.close()
            whole = True
        except BrokenPipeError:
            # Movie frames are larger than the 64 kB pipe, so FFmpeg cannot leave one out unnoticed.
            pass
        except BaseException:
            process.kill()
            process.wait()
            raise
        finally:
            with suppress(BrokenPipeError):
                process.stdin.close()
        try:
            # With all frames it may take its time to finish the file. Without, it only has to say why.
            code = process.wait(None if whole else PATIENCE)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
        listener.join(PATIENCE)
        if not whole or code or not count or not temp.is_file() or not temp.stat().st_size:
            raise RuntimeError(_failure(encoder, None if whole else count + 1, said))
        # Same filesystem. Never replace a movie that appeared during encoding.
        os.link(temp, destination)
    return destination


def stream(path, draw, frames, fps, width, height, *, hdr=False, hevc=False, encoder=None):
    """Draw and encode the frames of a Studio render. The same call as in mac/encode.py.

    The device draws one frame while this thread prepares the next, and a thread of its own hands
    the finished ones to FFmpeg. draw(time) starts a frame and returns a function that waits for its pixels.
    """
    if hdr:
        raise ValueError("The OpenGL backend exports SDR only")
    from movie_writer import Feed  # it needs this module
    codec = "prores" if path.suffix == ".mov" else "hevc" if hevc else "h264"
    ahead = deque()
    with Feed(path, fps, (width, height), encoder, codec, waiting=2) as movie:
        for index in range(frames):
            ahead.append(draw(index / fps))
            if index:
                movie.put(ahead.popleft()())
        while ahead:
            movie.put(ahead.popleft()())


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
    if data.get("denied") != [] or not data.get("resources"):
        raise ValueError("Missing or failed resource audit.")
    if data.get("pngs") is False:
        raise ValueError("This take was made with --no-pngs. It has its movie and no pictures to encode again.")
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
    encoder = select("h264", encoder, *size, fps)
    print(encoder, file=sys.stderr, flush=True)
    return movie(directory, paths, fps, size, encoder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="A completed Bridge take containing receipt.json")
    parser.add_argument("--encoder", choices=ENCODERS, help="Overrides ASHEN_ENCODER")
    args = parser.parse_args()
    try:
        print(from_take(args.directory, args.encoder))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"MP4 export failed: {exc}\n")
