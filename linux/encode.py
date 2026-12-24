"""H.264 and ProRes export for Linux takes through FFmpeg.

Replaces the Mac VideoToolbox writer (mac/metal/Encode.mm) with the same
settings: High profile H.264, BT.709 colour tags, no B-frames, a keyframe every
two seconds and about 26 Mbps at 1080p30. FFmpeg comes from ASHEN_FFMPEG, the
pinned imageio-ffmpeg build installed by ./run.sh, or the system PATH.

ASHEN_ENCODER or --encoder picks the encoder. auto uses an NVIDIA card (NVENC) if a
short test encode works and libx264 otherwise.

Modified 2026-12-23 by qxp1X, unofficial Linux work: the encoder choice, colour tags for FFmpeg 8,
and movies with 10 bits per channel from RGB16 frames, HEVC Main 10 (SDR and PQ) and ProRes.
"""
import argparse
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
MAIN10 = ("hevc10", "hdr")  # codecs that are 10-bit HEVC, hdr with Rec.2020 PQ instead of BT.709
TEN_BIT = ("auto", "libx265", "hevc_nvenc")  # their encoders
# ASHEN_ENCODER may name an H.264 encoder. HEVC then comes from the same place, the CPU or the card.
HEVC_TWIN = {"libx264": "libx265", "h264_nvenc": "hevc_nvenc"}
# What each encoder takes when a movie has 10 bits.
DEEP_PIXELS = {"libx265": "yuv420p10le", "hevc_nvenc": "p010le", "prores_ks": "yuv422p10le"}
DEFAULT = "auto"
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
    depth: int = 8  # bits per channel, from the frames to the file
    hdr: bool = False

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
    # The shared soundtrack helper looks for `ffmpeg` on PATH.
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


def bit_depth(codec, film):
    """Bits per channel that a movie really carries. Only film draws more than 8."""
    return 10 if codec in MAIN10 or (codec == "prores" and film) else 8


def command(exe, encoder, destination, fps, width, height, depth=8, hdr=False):
    base = [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24" if depth == 8 else "rgb48le", "-s", f"{width}x{height}", "-framerate", str(fps),
            "-i", "pipe:0", "-an", "-map_metadata", "-1"]
    # Tag the frames themselves. FFmpeg 8 ignores -color_primaries and -color_trc on the output.
    matrix, space, primaries, transfer = (("bt2020", "bt2020nc", "bt2020", "smpte2084") if hdr
                                          else ("bt709",) * 4)
    scale = (f"scale=out_color_matrix={matrix}:out_range=tv:flags=accurate_rnd+full_chroma_int,"
             f"setparams=range=tv:colorspace={space}:color_primaries={primaries}:color_trc={transfer}")
    if depth == 10:
        # FFmpeg reads 16-bit RGB as if white were 255*256 and not 65535, up to 3 codes too bright.
        scale = ",".join(("lutrgb=" + ":".join(f"{c}=val*256/257" for c in "rgb"), scale))
    if encoder == "prores_ks":
        return base + ["-vf", scale + ",format=yuv422p10le", "-c:v", "prores_ks", "-profile:v", "2",
                       "-vendor", "apl0", "-f", "mov", str(destination)]
    rate = bitrate(width, height, fps)
    nvenc = ["-preset", "p6", "-tune", "hq", "-rc", "vbr", "-multipass", "fullres", "-spatial-aq", "1"]
    style = {("libx264", 8): ["-profile:v", "high", "-preset", "medium"],
             ("h264_nvenc", 8): ["-profile:v", "high", *nvenc],
             ("hevc_nvenc", 8): ["-profile:v", "main", "-tag:v", "hvc1", *nvenc],
             ("hevc_nvenc", 10): ["-profile:v", "main10", "-tag:v", "hvc1", *nvenc],
             ("libx265", 10): ["-profile:v", "main10", "-tag:v", "hvc1", "-preset", "medium",
                               "-x265-params", "log-level=error:open-gop=0"]}[encoder, depth]
    pixels = "yuv420p" if depth == 8 else DEEP_PIXELS[encoder]
    return base + ["-vf", f"{scale},format={pixels}", "-c:v", encoder, *style, "-b:v", str(rate),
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


@cache
def _pixels(exe, encoder):
    """Pixel formats that an encoder of this FFmpeg takes. FFmpeg converts to one of them without a word."""
    match = re.search(r"Supported pixel formats: (.*)",
                      _run([exe, "-nostdin", "-hide_banner", "-h", f"encoder={encoder}"])[1])
    return frozenset(match[1].split()) if match else frozenset()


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
def _problem(exe, encoder, width, height, fps, depth=8):
    """Why this FFmpeg cannot use an encoder, or "" if it can. NVENC has to encode four real frames."""
    version, names = _build(exe)
    if encoder not in names:
        return f"FFmpeg {version} has no {encoder}"
    if depth == 10 and DEEP_PIXELS[encoder] not in _pixels(exe, encoder):
        return f"{encoder} in FFmpeg {version} takes no 10-bit pictures"
    if not encoder.endswith("_nvenc"):
        return ""
    ramp = np.add.outer(np.arange(height), np.arange(width))
    kind = np.uint8 if depth == 8 else np.uint16
    frames = b"".join(np.repeat((ramp + 40*i).astype(kind), 3).tobytes() for i in range(4))
    with tempfile.TemporaryDirectory(prefix="ashen-") as folder:
        path = Path(folder) / "test.mp4"
        code, _, error = _run(command(exe, encoder, path, fps, width, height, depth), frames)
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
    name = os.environ.get("ASHEN_ENCODER")
    if codec in MAIN10:
        name = encoder or HEVC_TWIN.get(name, name) or DEFAULT
        if name not in TEN_BIT:
            raise ValueError(f"{name} makes no 10-bit HEVC. Choose {', '.join(TEN_BIT)}.")
        return name
    name = encoder or name or DEFAULT
    if name == "libx265":
        raise ValueError("libx265 makes 10-bit HEVC here. Choose codec=hevc10 or hdr to use it.")
    if name not in ENCODERS:
        raise ValueError(f"Unknown encoder {name}. Choose {', '.join(ENCODERS)}.")
    return name


def select(codec, encoder, width, height, fps, film=False):
    """Find a working encoder before any frame is drawn. auto falls back to the CPU, a named one stops."""
    wanted, depth = requested(codec, encoder), bit_depth(codec, film)
    card, cpu = ("hevc_nvenc", "libx265") if codec in MAIN10 else ("h264_nvenc", "libx264")
    problems = []
    for name in (card, cpu) if wanted == "auto" else (wanted,):
        for exe in candidates():
            problem = _problem(exe, name, width, height, fps, depth)
            if not problem:
                fallback = wanted == "auto" and name == cpu
                return Encoder(name, wanted, exe, _build(exe)[0], "; ".join(problems) if fallback else "", depth,
                               codec == "hdr")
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
        cpu = "libx264" if encoder.depth == 8 else "libx265"
        lead += f" Use --encoder {cpu} to encode on the CPU instead."
    return f"{lead} {text}".strip()


def _listen(pipe, said):
    """Read FFmpeg's errors while it works. A full pipe would stop it, and then the export for good."""
    with pipe:
        while data := pipe.read1(65536):
            said += data
            del said[:-SAID]


def write(destination, frames, fps, width, height, codec="h264", encoder=None):
    """Encode an iterable of top-down frames and atomically publish the file.

    encoder is a name, a result of select() or None for the user's choice. Movies with 10 bits
    take RGB16 frames and all others RGB8. Nothing is padded or cut down to fit.
    """
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f"Keeping existing movie at {destination}.")
    if any(type(x) is not int or x <= 0 or x % 2 for x in (width, height)):
        raise ValueError("H.264 requires positive even frame dimensions.")
    if not isinstance(encoder, Encoder):
        encoder = select(codec, encoder, width, height, fps)
    kind = np.uint8 if encoder.depth == 8 else np.uint16
    with tempfile.TemporaryDirectory(prefix=".movie-", dir=destination.parent) as staging:
        temp = Path(staging) / destination.name
        process = subprocess.Popen(command(encoder.ffmpeg, encoder.name, temp, fps, width, height,
                                           encoder.depth, encoder.hdr),
                                   stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        said = bytearray()
        listener = Thread(target=_listen, args=(process.stderr, said), daemon=True)
        listener.start()
        count, whole = 0, False
        try:
            for rgb in frames:
                rgb = np.ascontiguousarray(rgb)
                if rgb.shape != (height, width, 3) or rgb.dtype != kind:
                    raise ValueError(f"Expected {kind.__name__} RGB frames at the requested dimensions")
                process.stdin.write(rgb.tobytes())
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
