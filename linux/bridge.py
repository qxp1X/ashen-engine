"""Render the Ashen Bridge flight headless on Linux.

Linux adaptation of Bridge 0.1.0rc6 bridge.py by Nick (Copyright 2026 Nick, Apache-2.0).
Runs the original, unmodified Reach passes and GLSL shaders through the original
Ashen Core renderer on an EGL context. Adds the Mac fork's 60 fps frame plan,
take folders, receipts and MP4 export.
Modified 2026-12-25 by qxp1X, unofficial Linux work: a choice of movie encoder, a device line with the
rendering mode, PNGs saved by threads beside the drawing, with a choice of compression level, and flights
that go straight into the movie, without PNGs.
"""
import argparse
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
    def __init__(self, scene, out, staging=None):
        self.out = out
        self.staging = staging  # the folder of an unfinished movie, listed only to remove it if FFmpeg fails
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
            if (args[2] or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                if path == self.out or (path.parent == self.out and path.suffix == ".tmp"):
                    return
            elif path in self.inputs:
                self.opened.add(path)
                return
            elif path == self.staging:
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


def check(ctx, audit, out):
    """Stop after the last frame if OpenGL or the resource audit found something wrong."""
    if ctx.error != "GL_NO_ERROR":
        raise RuntimeError(f"OpenGL error {ctx.error}")
    if audit.denied or len(audit.inputs) != 17 or audit.inputs != audit.opened:
        message = "Incomplete take. Resource audit failed. Keep this folder out of comparisons."
        (out / "Incomplete.html").write_text(f"<!doctype html><title>Incomplete take</title><p>{message}</p>")
        raise RuntimeError(f"{message} Denied {audit.denied}, missing {sorted(map(str, audit.inputs-audit.opened))}")


def main(argv):
    from movie_writer import Stops
    with Stops() as stops:
        fly(argv, stops)


def fly(argv, stops):
    from compare import frame_plan
    import encode
    import gl
    import movie_writer
    import png_writers
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("still","preview","photo","gate","crossing","full"))
    parser.add_argument("--fps", type=int, choices=(30,60), default=30,
                        help="Full-resolution output rate (draft preview is always 6 fps)")
    parser.add_argument("--format", choices=("mp4","webm","both","png"), default="mp4",
                        help="Movie format. Original PNGs are kept, except with --no-pngs")
    parser.add_argument("--encoder", choices=encode.ENCODERS,
                        help="Movie encoder for MP4. auto tries an NVIDIA card. Overrides ASHEN_ENCODER")
    parser.add_argument("--edit", type=Path, help="Bridge settings JSON, e.g. Lower.json or a prior settings.json")
    parser.add_argument("--require-gpu", action="store_true",
                        help="Stop instead of rendering on a software rasteriser such as llvmpipe")
    parser.add_argument("--png-writers", type=int, choices=range(1, png_writers.LIMIT+1), metavar="N",
                        help=f"Threads that save PNGs beside the drawing, 1 to {png_writers.LIMIT} "
                             f"(default here: {png_writers.default()})")
    parser.add_argument("--png-level", type=int, choices=range(1, 10), metavar="N",
                        help="PNG compression, 1 fast and larger to 9 slow and smaller. The pixels stay the same "
                             "(default: the original renderer's setting and files)")
    parser.add_argument("--no-pngs", action="store_true",
                        help="Encode the MP4 of preview, crossing or full while it is drawn and save no PNGs. "
                             "Such a take cannot be compared or encoded again")
    args = parser.parse_args(argv)
    if args.edit and args.mode == "gate":
        parser.error("The three reference frames use original settings only.")
    exports = args.mode in ("preview","full","crossing") and args.format in ("mp4","both")
    if args.encoder and not exports:
        parser.error("--encoder is for the MP4 of preview, crossing and full.")
    if args.no_pngs:
        if not exports or args.format != "mp4":
            parser.error("--no-pngs is for preview, crossing and full with --format mp4. Everything else needs the PNGs.")
        if args.png_writers or args.png_level:
            parser.error("--no-pngs saves no PNGs, so --png-writers and --png-level have nothing to do.")
        stops.listen()
    elif args.png_writers is None:
        args.png_writers = png_writers.default()
    pins = verify()
    path = args.edit or PACK / "Original.json"
    if path == Path("Lower.json"):
        path = PACK / path
    settings = settings_for(path)
    draft = args.mode in ("still","preview")
    fps = 6 if draft else args.fps
    frames = frame_plan(args.mode, fps)
    size = (640,360) if draft else (1920,1080)
    if exports:
        # Find out before hours of drawing. The audit below also bars new processes.
        try:
            if args.no_pngs:
                encode.check_size(*size)
            encoder = encode.select("h264", args.encoder, *size, fps)
        except (ValueError, RuntimeError) as exc:
            parser.exit(1, f"{exc}\n")
        print(encoder, flush=True)
    sys.pycache_prefix = str(BASE / ".build/unused")
    from ashen_core import Renderer, ordered_v1
    scene = flight(settings, fps, draft)
    (BASE / "takes").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{args.mode}-{fps}fps-", dir=BASE / "takes"))
    paths = [out / f"F{k:03}.png" for k in frames]
    print(f"Take {out}", flush=True)
    start = perf_counter()
    gl.quiet = True  # the line below names the device, with the length of the job
    # Same targets as the original: one sample per pass, eight jittered passes per frame.
    with Renderer(*size, samples=1, shadow_size=64) as r:
        name, software = gl.describe(r.device)
        if software and args.require_gpu:
            raise SystemExit(f"{name} is a software rasteriser. Drop --require-gpu or check ASHEN_EGL_DEVICE.")
        note = " · expect long renders" if software else ""
        hint = gl.nvidia_egl_hint(name)
        if hint:
            print(hint, flush=True)
        print(f"{gl.summary(name)}{note} · {len(frames)} frames at {fps} fps", flush=True)
        if args.no_pngs:
            film = out / f"Bridge-{fps}fps.mp4"
            try:
                # FFmpeg starts here, before the audit bars new processes. The one that checks the movie starts
                # at the end of this block, after the audit.
                with movie_writer.MovieWriter(ordered_v1, film, fps, size, encoder) as movie:
                    audit = RenderAudit(scene, out, movie.staging)
                    try:
                        trace = ordered_v1.render(r, scene, zip(frames, paths))
                    finally:
                        audit.active = False
                    check(r.ctx, audit, out)
            except movie_writer.NotEncoded as exc:
                parser.exit(1, f"{exc}\n")
        else:
            audit = RenderAudit(scene, out)
            try:
                with png_writers.Writers(ordered_v1, args.png_writers, args.png_level) as pngs:
                    trace = ordered_v1.render(r, scene, zip(frames, paths))
            except png_writers.NotSaved as exc:
                parser.exit(1, f"{exc}\n")
            finally:
                audit.active = False
            check(r.ctx, audit, out)
    elapsed = perf_counter() - start
    if args.no_pngs:
        for entry, digest in zip(trace["frames"], movie.hashes, strict=True):
            del entry["png"]
            entry["wait_s"] = entry.pop("save_s")  # until FFmpeg had room for the frame
            entry["rgb_sha256"] = digest
        trace.update(pngs=False, movie=film.name, finish_movie_s=movie.finish_s,
                     wait_encoder_s=sum(entry["wait_s"] for entry in trace["frames"]))
    else:
        for entry, seconds in zip(trace["frames"], pngs.seconds, strict=True):
            entry["save_s"] = seconds  # in its thread. Core only saw the handover.
    trace.update(mode=args.mode, fps=fps, scene=scene.report, kit=pins["kit"], backend="OpenGL",
                 platform=f"{os.uname().sysname} {os.uname().machine}", software_rasteriser=software,
                 manifest=pins["manifest"], pins_sha256=hashlib.sha256((PACK/"pins.json").read_bytes()).hexdigest(),
                 resources=sorted(scene.paths), denied=audit.denied, elapsed_s=elapsed,
                 png_writers=args.png_writers, png_level=args.png_level,
                 draw_frames_s=sum(entry["draw_s"] for entry in trace["frames"]),
                 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    if exports:
        trace.update(encoder.report())
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    (out / "receipt.json").write_text(json.dumps(trace, indent=2))
    if args.no_pngs:
        print(f"Rendered and encoded in {elapsed:.2f}s including setup · {trace['draw_frames_s']:.2f}s drawing frames · "
              f"{trace['wait_encoder_s']+movie.finish_s:.2f}s waiting for FFmpeg", film, sep="\n", flush=True)
        return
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
