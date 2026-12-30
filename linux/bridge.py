"""Render the Ashen Bridge flight headless on Linux.

Linux adaptation of Bridge 0.1.0rc6 bridge.py by Nick (Copyright 2026 Nick, Apache-2.0).
Runs the original, unmodified Reach passes and GLSL shaders through the original
Ashen Core renderer on an EGL context. Adds the Mac fork's 60 fps frame plan,
take folders, receipts and MP4 export.
"""
# Modified 2026-12-28 by qxp1X, unofficial Linux work: PNGs saved beside the drawing, --png-writers, --png-level and --encoder.
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
from time import perf_counter

BASE = Path(__file__).resolve().parents[1]
CORE = BASE / "Ashen Core"
BRIDGE = BASE / "Ashen Bridge"
PACK = BRIDGE / "Bridge"
MANIFESTS = {
    CORE / "SOURCE.sha256": "509d57e097a1592ab73e073506407dfb40e8549590f1e5026e9066497c15fca3",
    BRIDGE / "KIT.sha256": "df760ef1e8ad9205cdfa35c04c81431127f096693dcaf3fa61e781a5f856d9c4",
}
PINS = "64688521e57bd5c8f12ecb09271fd4b161fce00da54bcb3c04c8d8032dff3097"
WRITERS = 4  # threads that save PNGs, as on the Mac
PATTERN = ((-.375,-.125),(.125,-.375),(-.125,.375),(.375,.125),
           (-.438,.188),(.312,-.312),(.062,.438),(-.188,-.062))


def verify():
    def check(path, digest):
        if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f"Missing or linked file: {path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed release file: {path}")

    for manifest, digest in MANIFESTS.items():
        check(manifest, digest)
        for line in manifest.read_text().splitlines():
            expected, name = line.split("  ", 1)
            check(manifest.parent / name, expected)
    check(PACK / "pins.json", PINS)
    pins = json.loads((PACK / "pins.json").read_text())
    for package, version in pins["runtime"].items():
        if package == "ashen-core":
            continue  # Loaded in place from the verified Ashen Core release tree.
        if metadata.version(package) != version:
            raise RuntimeError(f"Expected {package} {version}. Rerun ./run.sh setup.")
    return pins


class RenderAudit:
    """Record resource reads and refuse network, processes and stray files during the draw."""
    def __init__(self, scene, out):
        self.out = out
        self.inputs = set(scene.paths.values())
        self.opened = set()
        self.denied = []
        self.active = True
        self.runtime = tuple({Path(p).resolve() / "lib" for p in (sys.prefix, sys.base_prefix)})
        self.sources = (CORE / "src" / "ashen_core", PACK / "reach", Path(__file__).resolve().parent)
        sys.addaudithook(self.watch)

    def watch(self, event, args):
        if not self.active:
            return
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path == Path(os.devnull):
                return
            if path.parts[1:2] in (("proc",), ("sys",)) and not (args[2] or 0) & (os.O_WRONLY | os.O_RDWR):
                return      # what the system says of itself, such as the free memory
            if (args[2] or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                if path == self.out or (path.parent == self.out and path.suffix == ".tmp"):
                    return
            elif path in self.inputs:
                self.opened.add(path)
                return
            elif path.suffix == ".pyc" and not path.exists():
                return
            elif any(path.is_relative_to(base) for base in self.runtime) and path.suffix.lower() not in (
                    ".png", ".tif", ".jpg", ".npy", ".npz", ".mov", ".mp4", ".bin", ".pickle"):
                return
            elif path.suffix == ".py" and any(path.is_relative_to(base) for base in self.sources):
                return
            event = f"Unexpected file: {path}"
        elif not (event.startswith("socket.") or event in (
                "subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn")):
            return
        self.denied.append(event)
        raise PermissionError(event)


class NotSaved(RuntimeError):
    """A PNG could not be written, so the take is not complete."""


def compressed(level):
    """Core's save_png with another zlib level."""
    def save(path, rgb):
        from PIL import Image
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as temporary:
            name = temporary.name
        try:
            Image.fromarray(rgb).save(name, format="PNG", compress_level=level)
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
    return save


class Saving:
    """Save the PNGs on other threads while the next frame is drawn, as the Mac does.

    Core's render draws and saves in turn. Inside this block its save_png hands the frame
    to a thread instead, and Core's own function writes the file there. With a `level` the
    file is compressed that much instead. Its pixels stay the same and its bytes do not.
    """
    def __init__(self, core, writers=WRITERS, level=None):
        self.core, self.own, self.writers = core, core.save_png, writers
        self.save = self.own if level is None else compressed(level)
        self.seconds, self.writes = [], deque()  # how long each file took, in the order of the frames

    def __enter__(self):
        self.pool = ThreadPoolExecutor(max_workers=self.writers)
        self.core.save_png = self.hand_over
        return self

    def __exit__(self, problem, *_):
        self.core.save_png = self.own
        try:
            while self.writes and not problem:
                self.finish_one()
        finally:
            # Files already being written are completed, the others are dropped.
            self.pool.shutdown(cancel_futures=True)

    def hand_over(self, path, rgb):
        while len(self.writes) >= self.writers+2 or self.writes and self.writes[0][1].done():
            self.finish_one()
        self.writes.append((path, self.pool.submit(self.write, path, rgb)))

    def write(self, path, rgb):
        start = perf_counter()
        self.save(path, rgb)
        return perf_counter() - start

    def finish_one(self):
        path, write = self.writes.popleft()
        try:
            self.seconds.append(write.result())
        except OSError as exc:
            raise NotSaved(f"Could not save {path.name}: {exc.strerror or exc}. This take is incomplete.") from exc


def settings_for(path):
    settings = json.loads(path.read_bytes())
    def vector(a, low, high):
        return (isinstance(a, list) and len(a) == 3
                and all(type(x) in (int,float) and low <= x <= high for x in a))
    if not (isinstance(settings, dict)
            and set(settings) == {"lower_metres","sun_xyz","stone_rgb","slate_blocks"}
            and type(settings["lower_metres"]) in (int,float) and 0 <= settings["lower_metres"] <= 3
            and vector(settings["sun_xyz"], -1, 1) and settings["sun_xyz"][2] > .05
            and vector(settings["stone_rgb"], 0, 2) and type(settings["slate_blocks"]) is bool):
        raise ValueError("Check the four Bridge scene controls in your settings JSON.")
    return settings


def flight(settings, fps, draft):
    """The original Reach world with the four settings and a 30 or 60 fps sample plan."""
    import numpy as np
    from ashen_core.ordered_v1 import Sample
    from reach.passes import Reach, norm

    class Flight(Reach):
        # Direction from Bridge rc6 bridge.py, Copyright 2026 Nick, Apache-2.0.
        def textures(self):
            super().textures()
            self.sun = norm(settings["sun_xyz"])
            if settings["slate_blocks"]:
                # Slate replaces the masonry sampler. Roofs and paving keep their own bindings.
                self.maps[0] = self.tiles[0]

        def camera(self, sample):
            super().camera(sample)
            if not settings["lower_metres"]:
                return
            # Ease down over the approach and rise again after the gate. Keep roll, aim and lens.
            u = max(0., min(1., (sample.seconds-3.1)/1.45, (7.15-sample.seconds)/1.35))
            down = settings["lower_metres"]*u*u*(3-2*u)
            self.p[2] -= down
            self.vp[:,3] += self.vp[:,2]*down
            self.inv = np.linalg.inv(self.vp)

        def samples(self, k):
            if draft:
                return (Sample(k/30),)
            if not 0 <= k < 8*fps:
                raise ValueError("Outside the eight-second route")
            return tuple(Sample(max(0., min(8., (k+((i+.5)/8-.5)*.39)/fps)), x, y)
                         for i, (x, y) in enumerate(PATTERN))

    scene = Flight(stone=settings["stone_rgb"])
    scene.report.update(sun=settings["sun_xyz"], settings=settings)
    return scene


def main(argv):
    from compare import frame_plan
    import encode
    import gl
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("still","preview","photo","gate","crossing","full"))
    parser.add_argument("--fps", type=int, choices=(30,60), default=30,
                        help="Full-resolution output rate (draft preview is always 6 fps)")
    parser.add_argument("--format", choices=("mp4","webm","both","png"), default="mp4",
                        help="Movie format. Original PNGs are always kept.")
    parser.add_argument("--encoder", choices=encode.ENCODERS,
                        help="Movie encoder for MP4. auto tries an NVIDIA card. Overrides ASHEN_ENCODER")
    parser.add_argument("--png-writers", type=int, choices=range(1, 17), metavar="N", default=WRITERS,
                        help="Threads that save PNGs beside the drawing, 1 to 16 (default %(default)s)")
    parser.add_argument("--png-level", type=int, choices=range(1, 10), metavar="N",
                        help="PNG compression, 1 fast and larger to 9 slow and smaller. The pixels stay the same "
                             "(default: the original renderer's setting and files)")
    parser.add_argument("--edit", type=Path, help="Bridge settings JSON, e.g. Lower.json or a prior settings.json")
    parser.add_argument("--require-gpu", action="store_true",
                        help="Stop instead of rendering on a software rasteriser such as llvmpipe")
    args = parser.parse_args(argv)
    if args.edit and args.mode == "gate":
        parser.error("The three reference frames use original settings only.")
    exports = args.mode in ("preview","full","crossing") and args.format in ("mp4","both")
    if args.encoder and not exports:
        parser.error("--encoder is for the MP4 of preview, crossing and full.")
    pins = verify()
    path = args.edit or PACK / "Original.json"
    if path == Path("Lower.json"):
        path = PACK / path
    settings = settings_for(path)
    draft = args.mode in ("still","preview")
    fps = 6 if draft else args.fps
    frames = frame_plan(args.mode, fps)
    size = (640,360) if draft else (1920,1080)
    encoder = None
    try:
        if exports and encode.asked(args.encoder):
            # Find out before hours of drawing. The audit below also bars new processes.
            encoder = encode.select("h264", args.encoder, *size, fps)
            print(encoder, flush=True)
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    sys.pycache_prefix = str(BASE / ".build/unused")
    from ashen_core import Renderer, ordered_v1
    scene = flight(settings, fps, draft)
    (BASE / "takes").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{args.mode}-{fps}fps-", dir=BASE / "takes"))
    paths = [out / f"F{k:03}.png" for k in frames]
    print(f"Take {out}", flush=True)
    start = perf_counter()
    # Same targets as the original: one sample per pass, eight jittered passes per frame.
    with Renderer(*size, samples=1, shadow_size=64) as r:
        name, software = gl.describe(r.device)
        if software and args.require_gpu:
            raise SystemExit(f"{name} is a software rasteriser. Drop --require-gpu or check ASHEN_EGL_DEVICE.")
        note = " (software, expect long renders)" if software else ""
        hint = gl.nvidia_egl_hint(name)
        if hint:
            print(hint, flush=True)
        print(f"OpenGL · {name}{note} · {len(frames)} frames at {fps} fps", flush=True)
        audit = RenderAudit(scene, out)
        try:
            with Saving(ordered_v1, args.png_writers, args.png_level) as saved:
                trace = ordered_v1.render(r, scene, zip(frames, paths))
        except NotSaved as exc:
            parser.exit(1, f"{exc}\n")
        finally:
            audit.active = False
        if r.ctx.error != "GL_NO_ERROR":
            raise RuntimeError(f"OpenGL error {r.ctx.error}")
    if audit.denied or len(audit.inputs) != 17 or audit.inputs != audit.opened:
        message = "Incomplete take. Resource audit failed. Keep this folder out of comparisons."
        (out / "Incomplete.html").write_text(f"<!doctype html><title>Incomplete take</title><p>{message}</p>")
        raise RuntimeError(f"{message} Denied {audit.denied}, missing {sorted(map(str, audit.inputs-audit.opened))}")
    elapsed = perf_counter() - start
    for entry, seconds in zip(trace["frames"], saved.seconds, strict=True):
        entry["save_s"] = seconds  # In its thread, with the wait while the next frame is drawn. Core only saw the handing over.
    trace.update(mode=args.mode, fps=fps, scene=scene.report, kit=pins["kit"], backend="OpenGL",
                 platform=f"{os.uname().sysname} {os.uname().machine}", software_rasteriser=software,
                 manifest=pins["manifest"], pins_sha256=hashlib.sha256((PACK/"pins.json").read_bytes()).hexdigest(),
                 resources=sorted(scene.paths), denied=audit.denied, elapsed_s=elapsed,
                 png_writers=args.png_writers, png_level=args.png_level, **(encoder.report() if encoder else {}),
                 draw_frames_s=sum(entry["draw_s"] for entry in trace["frames"]),
                 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    (out / "receipt.json").write_text(json.dumps(trace, indent=2))
    print(f"Rendered in {elapsed:.2f}s including setup and PNGs · {trace['draw_frames_s']:.2f}s drawing frames",
          flush=True)
    if args.mode in ("preview","full","crossing"):
        if exports:
            start = perf_counter()
            print(encode.movie(out, paths, fps, size, encoder), flush=True)
            print(f"MP4 export took {perf_counter()-start:.2f}s", flush=True)
        if args.format in ("webm","both"):
            from watch import movie
            name = movie(out, [[p] for p in paths], fps, size)
            if not name:
                raise RuntimeError("WebM export failed. The PNGs are safe.")
            print(out / name)
    else:
        print(*paths, sep="\n")
