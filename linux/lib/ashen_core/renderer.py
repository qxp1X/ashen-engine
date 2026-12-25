"""Headless OpenGL port of the Ashen Core Metal renderer (mac/ashen_core/renderer.py).

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Draws the same passes as the Mac: four sun shadow maps with caster slopes, an
optional half-size mirror view, the multisampled camera view, light in dusty air
and a final per-pixel pass that runs the shot's POST hook.

The Mac traces rays for what OpenGL has to draw first. Lamps and the area light
look at the scene from one of their own points and keep a shadow map of it, from
another point in each part of an exposure. Metal, glass and mirrors are drawn a
second time and look for what they show in the picture without them.

Film settings (subframes, shutter, lens, bloom, detail, exposure) work in linear
light like the Metal renderer. lighting="reflections" and "gi" use screen-space
passes in place of rays: ambient occlusion, reflections of what is on screen and,
for "gi", one diffuse bounce.

Modified 2026-12-25 by qxp1X, unofficial Linux work: pictures without a graphics card, and the hair and the skin of
sculptures and the layers of a place have programs of their own. A focus distance without an open lens says that it
does nothing.
"""
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
import importlib.util
from math import gcd
from pathlib import Path
import re
import sys
from threading import RLock
from types import SimpleNamespace

import moderngl as gl
import numpy as np

from gl import create_standalone_context, describe
from studio.flatten import BATCH, LAYER, STRAND, flatten
from .scene import Camera, Scene, unit, vector, view_matrix

# How the sun's maps follow the camera is worked out in one place, for the Mac and here.
_spec = importlib.util.spec_from_file_location("ashen_core.metal_renderer", Path(__file__).resolve().parents[3] / "mac/ashen_core/renderer.py")
_metal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metal)
_Sun, _SHADOW_WORK = _metal._Sun, _metal._SHADOW_WORK

SOURCE = Path(__file__).resolve().parents[2] / "core.glsl"
PROGRAMS = {"caster": ("caster.vert", "caster.frag"), "sky": ("screen.vert", "sky.frag"),
            "surface": ("surface.vert", "surface.frag"), "post": ("screen.vert", "post.frag")}
EXTRA = {"air": ("screen.vert", "air.frag"), "thick": ("surface.vert", "thick.frag")}  # built when a scene has some
FILM = {"integrate": ("screen.vert", "integrate.frag"), "highlights": ("screen.vert", "highlights.frag")}
SCREEN = {"light": ("screen.vert", "light.frag"), "ao": ("screen.vert", "ao.frag"), "ssr": ("screen.vert", "ssr.frag"),
          "gi": ("screen.vert", "gi.frag"), "compose": ("screen.vert", "compose.frag")}
SHARED = {"ssr.frag": ("trace",), "gi.frag": ("trace",), "air.frag": ("shadows",), "surface.frag": ("shadows", "thickness", "trace", "looking")}
LAMPS, ROW, ROWS = 64, 8, 6  # lamps in a scene, and the lamp maps in one picture
VIEW_VECTORS = 360 + 3 * LAMPS + 2
VERTEX = "3f 3f 3f 3f 1f 1f 1f 1f"
ATTRIBUTES = ("point", "normal", "albedo", "finish", "reflection", "emission", "tag", "optics")
LOCAL = " 3f", ("local",)  # only for a hook that reads in.local
UNITS = dict(shadowMap=0, slopeMap=1, mirrorMap=2, lampMap=16, paintMap=17, litMap=18, depthMap=19, thickMap=20,
             finishMap=21, normalMap=22, glowMap=23, paletteMap=24)
# Sections of core.glsl that only the program for the hair or for the skin of a sculpture holds.
LIVING = {" hair": ("along", "ribbon", "lifted", "turned", "fibre"), " skin": ("home", "stays", "rest", "flesh", "alike", "lives")}
# And those that only the program for the layers of a place holds, which are pictures in their own light.
LAYERS = {" layer": ("streaks", "running", "kept")}
GL_CLAMP_TO_EDGE, GL_MIRRORED_REPEAT = 33071, 33648
FACET = "flat in uint vTriangle;"  # only in programs with pictures
PAINT_MAPS = ("paintMap", "finishMap", "normalMap", "glowMap")


GLASS_UNITS = dict(nearTiles=25, wideTiles=26)


def sections(source, kind=()):
    """Split core.glsl into named sections. Returns {name: text}."""
    if isinstance(source, bytes):
        source = source.decode()
    parts, name, lines = {}, None, []
    for line in source.splitlines():
        match = re.match(r"^//// (\S+)\s*$", line)  # "//// + name" is not one: it stands in a section for another
        if match:
            if name:
                parts[name] = "\n".join(lines) + "\n"
            name, lines = match.group(1), []
        elif name:
            lines.append(line)
    if name:
        parts[name] = "\n".join(lines) + "\n"
    missing = {"prelude", "fragment", "shadows", "thickness", "trace", "looking"} | {s for pair in (*PROGRAMS.values(), *EXTRA.values()) for s in pair}
    if "screen" in kind:
        missing |= {s for pair in SCREEN.values() for s in pair}
    if "film" in kind:
        missing |= {s for pair in FILM.values() for s in pair}
    missing -= set(parts)
    if missing:
        raise ValueError(f"Core shader source is missing sections: {sorted(missing)}")
    return parts


def stage_source(parts, stage, defines=None, living=()):
    text = parts["prelude"]
    if defines:
        # Defines must follow the version line, which opens the prelude.
        head, _, rest = text.partition("#version 410 core\n")
        text = head + "#version 410 core\n" + "".join(f"#define {k} {int(v)}\n" for k, v in defines.items()) + rest
    if stage.endswith(".frag"):
        text += parts["fragment"]
    for name in SHARED.get(stage, ()):
        if not (name in ("trace", "looking") and stage == "surface.frag" and defines and defines["ASHEN_SCREEN"]):
            text += parts[name]
    # In every program but its own, the line that stands for a section of hair or skin is not there.
    text = re.sub(r"(?m)^//// \+ (\S+)\n", lambda m: parts[m[1]] if m[1] in living else "", text + parts[stage])
    if stage == "surface.frag" and defines and defines.get("ASHEN_PAINT") and FACET in text:
        # Asked for the number OpenGL counts, llvmpipe of Mesa 26.0 reads the picture's places and colors as nothing.
        # The vertex shader counts too, from the start of the buffer instead of the draw.
        text = text.replace(FACET, FACET+" uniform uint firstTriangle;", 1)
        text = re.sub(r"\bgl_PrimitiveID\b", "int(vTriangle - firstTriangle)", text)
    return text


def _tube_stride(subframes):
    """Visit every tube stratum once, in a different order from the ray samples."""
    looks = 1 if subframes > 8 else 4 if subframes > 2 else 16
    samples = subframes * looks
    # Preserve the established sequence unless it repeats tube positions.
    if samples % 7:
        return 7
    # Pick a step near the golden angle that is coprime to the sample count.
    return min((k for k in range(1, samples) if gcd(k, samples) == 1),
               key=lambda k: abs(k - .381966*samples))


def _lamp_sample(at, looks):
    """Position along a tube and offset inside a spherical emitter."""
    u, v, w = ((at+1)*np.array([.7548777, .5698403, .6180340])+.5) % 1 if looks > 1 else (.5, 0, 0)
    z = 2*w-1
    ball = np.array([np.sqrt(1-z*z)*np.cos(6.2831853*v), np.sqrt(1-z*z)*np.sin(6.2831853*v), z])*(u*looks % 1)**(1/3)*.9*(looks > 1)
    return u, ball


def _steady_lamps(sets, maps, room, power):
    """Use spare maps to keep the brightest lamps lit throughout the exposure."""
    order = [k for group in sets for k in group]
    turns = len(sets)
    spare = room*turns - sum(maps[order])
    bulbs = sum(maps[order] == 6)
    steady = []
    # Equal lights benefit equally from taking turns. Only spend extra
    # shadow draws on lights brighter than the mean of the shadowed set.
    mean = power[order].mean(dtype=float)
    for k in order:
        if power[k] <= mean:
            break
        # Each extra copy must fit without splitting a bulb's six faces.
        spare -= maps[k]*(turns-1)
        room -= maps[k]
        bulbs -= int(maps[k] == 6)
        if spare < 0 or bulbs > turns*(room//6):
            break
        steady.append(k)
    if steady:
        # Deal out whole bulbs first, then fill the gaps with spotlights.
        sets = [[] for _ in sets]
        load = [0]*turns
        for k in sorted(order[len(steady):], key=maps.__getitem__, reverse=True):
            j = load.index(min(load))
            sets[j].append(k)
            load[j] += maps[k]
    return steady, sets


def _explain(error, text, stage):
    """Point at the failing lines of a stage, so a shot author can fix their hook."""
    message = str(error).strip()
    lines = text.splitlines()
    numbers = sorted({int(n) for n in re.findall(r"\b\d+:(\d+)\(", message)})[:3]
    context = []
    for n in numbers:
        for k in range(max(1, n - 1), min(len(lines), n + 1) + 1):
            context.append(f"{stage}:{k}: {lines[k-1]}")
    return message + ("\n" + "\n".join(context) if context else "")


def _exact_translations(offset, shifts):
    # If both operands are on the coarsest float32 grid in range, all
    # translated corners are exact. Check each copy and corner just once.
    bound = float(np.abs(offset).max()) + float(np.abs(shifts).max())
    if not 1 <= bound < 2.0**127:
        return False
    step = np.spacing(np.float32(bound))
    return ((offset == np.rint(offset / step) * step).all() and
            (shifts == np.rint(shifts / step) * step).all())


def _position_errors(items, each, vertices):
    """Recover the bits lost when distant placements were packed to float32.

    Keep the ordinary world positions for shadows. The extra attribute is
    independent of the eye, so a frozen scene still needs only one upload.
    """
    errors = None
    start = 0
    for (item, count), size in zip(items, each):
        end = start + count*size
        if not count or not size:
            continue
        # At 128 m the spacing of float32 coordinates exceeds 15 microns.
        if hasattr(item, "records"):
            rows = item.records[:, :12].reshape(count, 3, 4)
            shifts = rows[:, :, 3]
            distant = shifts.max() >= 128 or shifts.min() <= -128
            matrices = rows[:, :, :3]
        else:
            distant = any(abs(x) >= 128 for x in item.position)
            if distant:
                shifts = np.asarray(item.position)[None, :]
                matrices = np.asarray(item.transform)[None, :, :]
        if distant:
            mesh = item.mesh
            order = getattr(mesh, "corners", None)
            packed = vertices[start:end, :3].reshape(count, size, 3)
            # Work in batches for swarms and large indexed meshes alike.
            step = max(1, BATCH // size)
            for first in range(0, count, step):
                copies = slice(first, first+step)
                transforms, places = matrices[copies], shifts[copies]
                if len(transforms) > 1 and (transforms == transforms[:1]).all():
                    transforms = transforms[:1]
                for corner in range(0, size, BATCH):
                    span = slice(corner, corner+BATCH)
                    points = mesh.positions[span if order is None else order[span]]
                    offset = points @ transforms.transpose(0, 2, 1)
                    if len(transforms) == 1 and len(places) >= 16 and _exact_translations(offset, places):
                        continue
                    delta = np.add(offset, places[:, None, :], dtype=float)
                    delta -= packed[copies, span]
                    if errors is None:
                        if not delta.any():
                            continue
                        errors = np.zeros((len(vertices), 3), "f4")
                    target = errors[start:end].reshape(count, size, 3)
                    target[copies, span] = delta
        start = end
    return errors


def _set(program, name, value):
    # The GLSL compiler drops uniforms that a shot's hooks leave unused.
    member = program.get(name, None)
    if member is not None:
        member.value = value


def _short_bounds(points, starts, low, high):
    """Reduce matching corners across copies of triangles and quads."""
    # Keep whole parts together even after an unrelated mesh.
    batch = 1536  # 9216 corners for quads
    for first in range(0, len(starts), batch):
        last = min(first + batch, len(starts))
        start = starts[first]
        stop = starts[last] if last < len(starts) else len(points)
        rows = points[start:stop]
        offsets = starts[first:last] - start
        step, tail = divmod(len(rows), len(offsets))
        uniform = step in (3, 6) and not tail and np.all(np.diff(offsets) == step)
        for op, out in ((np.minimum, low), (np.maximum, high)):
            result = out[first:last]
            if not uniform:
                op.reduceat(rows, offsets, out=result)
                continue
            for axis in range(3):
                column = result[:, axis]
                op(rows[::step, axis], rows[1::step, axis], out=column)
                for corner in range(2, step):
                    op(column, rows[corner::step, axis], out=column)
    return low, high


def _bounds(vertices, starts):
    """Exact per-part bounds from the packed positions used by the GPU."""
    points = vertices[:, :3]
    # Keep the six strided reductions on the same small block of vertex rows.
    block = 9216  # 256 boxes, about 576 KiB at the standard vertex stride
    if len(points) <= block:
        return np.minimum.reduceat(points, starts), np.maximum.reduceat(points, starts)
    low = np.empty((len(starts), 3), points.dtype)
    high = np.empty_like(low)
    # Allow a few larger meshes alongside a swarm of two-triangle parts.
    if len(points) <= 9*len(starts):
        return _short_bounds(points, starts, low, high)
    for start in range(0, len(points), block):
        stop = start + block
        first = starts.searchsorted(start, side="right") - 1
        last = starts.searchsorted(stop)
        # A mesh can span any number of blocks. Merge its leading fragment
        # into the preceding result, leaving all other parts independent.
        split = starts[first] < start
        offsets = starts[first:last] - start
        offsets[0] = 0
        for op, out in ((np.minimum, low), (np.maximum, high)):
            if split:
                previous = out[first].copy()
            op.reduceat(points[start:stop], offsets, out=out[first:last])
            if split:
                op(previous, out[first], out=out[first])
    return low, high


def _runs(chosen, starts, sizes, most=0, eligible=None):
    """Vertex ranges of chosen parts. Only bridge gaps containing eligible parts."""
    at = np.flatnonzero(np.diff(np.r_[False, chosen, False].astype(np.int8)))
    if not len(at):
        return []
    begin, end = at[::2], at[1::2] - 1
    first, last = starts[begin], starts[end] + sizes[end]
    if most and len(first) > most:
        # Off-camera casters may be cheaper to draw than to skip. An object
        # excluded from this light must stay out even if that costs more draws.
        gaps = first[1:] - last[:-1]
        required = np.zeros(len(gaps), bool)
        if eligible is not None and not eligible.all():
            # Interior transitions alternate gap starts and run starts.
            # Reduce each gap without a full integer prefix sum per light.
            required = ~np.logical_and.reduceat(eligible, at[1:-1])[::2]
        room = most - 1 - required.sum()
        if room > 0:
            gaps[required] = -1
            required[np.argpartition(gaps, -room)[-room:]] = True
        keep = np.flatnonzero(required)
        first, last = np.r_[first[0], first[1:][keep]], np.r_[last[:-1][keep], last[-1]]
    return list(zip(first.tolist(), (last - first).tolist()))


# The positive cube faces always use the same (way, right, up) as _axes.
_X, _Y, _Z = np.eye(3)
_BULB_AXES = ((_X, _Y, _Z), (_Y, -_X, _Z), (_Z, _X, _Y))


def _lamp_faces(to, aim):
    """Project caster centers onto one spotlight or the six faces of a bulb."""
    if aim is not None:
        way = aim[:3].astype(float)
        right, up = _axes(way)
        wide = 1.04*np.sqrt(1-aim[3]**2)/aim[3]
        yield way, right, up, wide, to @ way, np.maximum(abs(to @ right), abs(to @ up))
        return
    # The cube faces use signed coordinate axes. Opposite faces share
    # the same transverse extent and have opposite depths.
    for axis, (way, right, up) in enumerate(_BULB_AXES):
        across = np.maximum(abs(to[:, (axis+1)%3]), abs(to[:, (axis+2)%3]))
        depth = to[:, axis]
        yield way, right, up, 1.06, depth, across
        yield -way, -right, up, 1.06, -depth, across


def _axes(way):
    """The same right and up that lampSeen() finds for a way to look."""
    # Expand the two cross products for a single vector. The first
    # uses the Z axis except for near-vertical cones, where it uses Y.
    x, y, z = way
    right = np.array((-y, x, 0.)) if abs(z) < .98 else np.array((z, 0., -x))
    right /= np.linalg.norm(right)
    a, b, c = right
    return right, np.array((y*c-z*b, z*a-x*c, x*b-y*a))


@lru_cache(maxsize=2)
def _texture_parameter(sampler):
    # ModernGL exposes repeat and clamp only. Set MIRRORED_REPEAT on the
    # texture or sampler so anisotropic filtering spans tile edges correctly.
    import ctypes
    try:
        library = ctypes.CDLL("libOpenGL.so.0")
    except OSError:
        library = ctypes.CDLL("libGL.so.1")
    parameter = library.glSamplerParameteri if sampler else library.glTexParameteri
    parameter.restype = None
    parameter.argtypes = (ctypes.c_uint, ctypes.c_uint, ctypes.c_int)
    return parameter


def _mirror(texture, wraps):
    sampler = isinstance(texture, gl.Sampler)
    parameter = _texture_parameter(sampler)
    if sampler:
        target = texture._glo  # ModernGL exposes the sampler name only here.
    else:
        texture.use()
        target = 0x0DE1  # GL_TEXTURE_2D
    for axis, mode in zip((0x2802, 0x2803), wraps):  # GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T
        if mode == GL_MIRRORED_REPEAT:
            parameter(target, axis, GL_MIRRORED_REPEAT)


def _palette(paints, limit):
    """Give opaque paints with the same read-only maps a shared draw key."""
    groups, seen = {}, set()
    for k, paint in enumerate(paints):
        if paint is None or paint.veil or id(paint) in seen:
            continue
        seen.add(id(paint))
        if any(a is not None and a.flags.writeable for a in paint.pictures):
            continue
        groups.setdefault((tuple(map(id, paint.pictures)), paint.samplers, paint.unlit), []).append(k)
    rows = {}
    for group in groups.values():
        if len(group) > 1 and len(rows)+len(group) <= limit:
            for k in group:
                rows[id(paints[k])] = (len(rows), group[0])
    return rows


def _paint_runs(keys, chosen, starts, sizes):
    """Selected ranges in scene order. A hidden part always breaks a range."""
    if not len(keys):
        return ()
    draw = np.where(chosen, keys, -1)
    edges = np.flatnonzero(draw[1:] != draw[:-1]) + 1
    first, last = np.r_[0, edges], np.r_[edges, len(draw)] - 1
    keep = draw[first] >= 0
    first, last = first[keep], last[keep]
    counts = starts[last] + sizes[last] - starts[first]
    return zip(draw[first].tolist(), starts[first].tolist(), counts.tolist())


def capabilities():
    """Query the same OpenGL context used for rendering without allocating targets."""
    context = create_standalone_context(require=410)
    try:
        return dict(device=context.info["GL_RENDERER"], backend="OpenGL",
                    samples=[n for n in (1, 2, 4) if n == 1 or n <= context.max_samples])
    finally:
        context.release()


def _flip_rows(pixels):
    """Reverse a contiguous RGB frame in place with at most 256 KiB or one row of scratch."""
    half = len(pixels) // 2
    rows = max(1, (256 * 1024) // pixels.strides[0])
    scratch = np.empty_like(pixels[:min(rows, half)])
    reverse = pixels[::-1]
    for start in range(0, half, rows):
        stop = min(start + rows, half)
        top, bottom = pixels[start:stop], reverse[start:stop]
        saved = scratch[:len(top)]
        saved[:] = top
        top[:] = bottom
        bottom[:] = saved


def _framebuffer_samples(ctx, target):
    """Read the driver's sample count. ModernGL reports the allocation request."""
    import ctypes
    # Use the active glcontext loader for both EGL and X11, including
    # headless installations without a separate libGL.
    address = ctx.mglo._context.load_opengl_function("glGetIntegerv")
    if not address:
        raise RuntimeError("OpenGL cannot query the framebuffer sample count")
    get = ctypes.CFUNCTYPE(None, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))(address)
    count = ctypes.c_int()
    target.use()
    get(0x80A9, ctypes.byref(count))  # GL_SAMPLES
    return max(1, count.value)


class Renderer:
    """Offscreen OpenGL renderer. A render returns a top-down RGB8 NumPy array."""

    supports_models = True

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None,
                 lighting="raster", gi_samples=8, scale="native", hdr=False, exposure=0,
                 subframes=1, aperture=None, focus=None, bloom=None, detail=0):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        if lighting not in ("raster", "reflections", "gi"):
            raise ValueError("Use lighting raster, reflections or gi")
        if scale != "native":
            raise ValueError("MetalFX scaling needs Metal. Use scale=native on Linux")
        if hdr:
            raise ValueError("The OpenGL backend exports SDR only. Use codec h264, hevc or prores")
        if type(gi_samples) != int or not 1 <= gi_samples <= 64 or not -6 <= exposure <= 6:
            raise ValueError("Use 1 to 64 diffuse samples and exposure from -6 to 6")
        if type(subframes) != int or not 1 <= subframes <= 128 or (aperture is not None and not 0 <= aperture <= 150):
            raise ValueError("Use 1–128 subframes and a lens opening from 0 to 150 mm")
        if (aperture and subframes < 2) or (focus is not None and (not aperture or not .001 <= focus <= 10000)):
            raise ValueError("Lens focus requires a positive aperture and multiple subframes")
        if not 0 <= detail <= 1 or (bloom is not None and not 0 <= bloom <= 1):
            raise ValueError("Bloom and detail must be in [0,1]")
        self._shadow = shadow_size
        self._reuse_sun = source is None  # A custom caster may read other uniforms.
        self._size = (width, height)
        self._screen = {"raster": 0, "reflections": 1, "gi": 2}[lighting]
        # Screen-space passes read one depth and normal per pixel. The subframe
        # jitter does the antialiasing there, as on Metal with ray tracing.
        self._samples = 1 if self._screen else samples
        self._rays = gi_samples if lighting == "gi" else 0
        self._exposure = 2.0 ** exposure
        self._subframes, self._aperture, self._focus = subframes, aperture, focus
        rank = np.arange(subframes)
        order = lambda step: np.argsort(np.argsort((rank * step) % 1))
        self._offsets = (np.column_stack((order(.754877666), order(.569840291))) + .5) / subframes - .5
        # Spread consecutive poses along the viewing ray. Gray code before
        # bit reversal keeps even and odd poses from occupying separate halves.
        # Rank the keys to cover non-power-of-two exposures too (128 poses max).
        reverse = [int(f"{i ^ (i >> 1):07b}"[::-1], 2) for i in range(subframes)]
        self._air_order = np.argsort(np.argsort(reverse))
        self._bloom, self._detail = bloom or 0, detail
        self._film = subframes > 1 or bloom is not None or detail > 0
        self._linear = self._film or exposure != 0 or bool(self._screen)
        self._custom = source is not None
        self._told = False                               # that a focus distance needs an open lens
        self._lock = RLock()
        self._resources = ExitStack()
        self._mirror = self._scratch = self._air = None
        self._uploads = ExitStack()
        self._geometry_key = self._packed = self._loaded = self._sunlit = self._lamplit = self._seen = None
        self._turns = (None,)                            # map requirements and sharing schedule
        self._paints = {}
        self._pictures = {}
        self._samplers = {}
        self._bound_samplers = []
        self._white = None
        # Custom GLSL can read gl_PrimitiveID, which restarts on each draw.
        self._batch_paint = source is None
        if source is None:
            source = SOURCE.read_bytes()
        self.shader_sha256 = sha256(source.encode() if isinstance(source, str) else source).hexdigest()
        defines = dict(ASHEN_LINEAR=self._linear, ASHEN_FILM=self._film, ASHEN_SCREEN=bool(self._screen))
        programs = dict(PROGRAMS)
        if self._screen:
            programs.update(SCREEN)
            if not self._custom:
                defines["ASHEN_COMPACT_HOOKS"] = True
        kind = (("film",) if self._linear else ()) + (("screen",) if self._screen else ())
        scene_dtype = "f2" if self._linear else "f1"
        try:
            self.ctx = self._keep(create_standalone_context(require=410))
            self._resources.callback(self._release_paints)
            ctx = self.ctx
            self._lamp_resources = ExitStack()
            self._resources.callback(self._lamp_resources.close)
            self.lamp_maps = None
            self._resources.callback(self._uploads.close)
            limit = ctx.info["GL_MAX_TEXTURE_SIZE"]
            if max(width, height, 2 * shadow_size) > limit:
                raise ValueError(f"This OpenGL device allows targets up to {limit} pixels")
            if self._samples > 1 and self._samples > ctx.max_samples:
                raise ValueError(f"This OpenGL device allows at most {ctx.max_samples} samples")
            self._work = _SHADOW_WORK / (16 if describe(ctx.info)[1] else 1)  # a processor draws far fewer triangles
            self._parts, self._defines, self.programs = sections(source, kind), defines, {}
            default = sections(SOURCE.read_bytes())
            # Python shots without hooks also supply the stock shader as bytes.
            self._builtin_lighting = self._parts == default
            self._builtin_sky = all(stage_source(self._parts, stage) == stage_source(default, stage)
                                    for stage in PROGRAMS["sky"])
            # A Python shot supplies the complete source even for a sky-only
            # hook. Compare the actual finish stages, including shared code.
            finish = (*PROGRAMS["post"], "integrate.frag", "highlights.frag") if self._linear else PROGRAMS["post"]
            self._builtin_finish = all(stage_source(self._parts, stage) == stage_source(default, stage)
                                       for stage in finish)
            # Redirecting the air output also changes the texture seen by
            # the finish. Keep the original targets if either is custom.
            self._builtin_air = (self._builtin_finish and
                                 stage_source(self._parts, "air.frag") == stage_source(default, "air.frag"))
            if self._linear:
                if subframes > 1 or not self._builtin_finish:
                    programs["integrate"] = FILM["integrate"]
                if self._bloom or not self._builtin_finish:
                    programs["highlights"] = FILM["highlights"]
            # Depth-tested multisample sky draws can be slower on llvmpipe.
            self._sky_last = self._builtin_sky and not describe(ctx.info)[1]
            if self._sky_last:
                self._parts["sky.vert"] = "#define ASHEN_FAR_SKY 1\n" + self._parts["screen.vert"]
                programs["sky"] = ("sky.vert", "sky.frag")
            self._sky_key = None
            # A shot's hook can turn anything into metal.
            self._anywhere = self._parts["surface.frag"].count("metalness") > default["surface.frag"].count("metalness")
            for name, stages in programs.items():
                self._program(name, *stages)
            self._local = self.programs["surface"].get("local", None) is not None
            self.view_buffer = self._keep(ctx.buffer(reserve=VIEW_VECTORS * 16))
            # Only the stock screen-space passes are independent of world
            # coordinates. Replacement passes and hooks retain the main view.
            self._screen_view = None
            if self._screen:
                for name, stages in SCREEN.items():
                    block = self.programs[name].get("CoreView", None)
                    if block is not None and all(stage_source(self._parts, stage) == stage_source(default, stage)
                                                 for stage in stages):
                        block.binding = 1
            self.empty = self._keep(ctx.vertex_array(self.programs["sky"], []))
            self.vaos = {name: self._keep(ctx.vertex_array(self.programs[name], []))
                         for name in self.programs if name not in ("caster", "surface", "sky")}
            self.post_vao = self.vaos["post"]
            for name in ("post", "integrate", "highlights"):
                if name in self.programs:
                    _set(self.programs[name], "coreImage", 3)
            _set(self.programs["post"], "glowMap", 4)
            # Shadow depth plus the caster slope of the winning triangle, for four maps of the sun.
            self._lamp_side = max(256, shadow_size // 3)
            self._sun_resources = ExitStack()
            self._resources.callback(self._sun_resources.close)
            self.shadow_target = None
            if self._reuse_sun:
                # Keep valid sampler bindings until the first sunlit pose.
                self._sun_dummy = self._keep(ctx.texture((2, 2), 1, bytes(4)))
                self.shadow = self.slopes = self._sun_dummy
            else:
                self._sun_atlas(4)  # Custom shaders can inspect the full maps.
            # Camera colour, resolved to a texture that the final pass reads.
            self._scene_dtype = scene_dtype
            self.color = self._keep(ctx.texture((width, height), 4, dtype=scene_dtype))
            self.color.filter = gl.NEAREST, gl.NEAREST
            if self._screen:
                self._make_sky_targets()
            else:
                n = self._samples
                self.depth = depth = self._depth((width, height), 0 if n == 1 else n)
                if n == 1:
                    self.camera_target = self._keep(ctx.framebuffer([self.color], depth))
                    self.resolved = None
                else:
                    msaa = self._keep(ctx.renderbuffer((width, height), 4, samples=n, dtype=scene_dtype))
                    self.camera_target = self._keep(ctx.framebuffer([msaa], depth))
                    # Mesa can round 2x up to 4x. Paint coverage and air
                    # depth lookups must include all allocated samples.
                    self._samples = _framebuffer_samples(ctx, self.camera_target)
                    self.resolved = self._keep(ctx.framebuffer([self.color]))
            if "integrate" in programs:
                self.mean = self._keep(ctx.texture((width, height), 4, dtype="f4"))
                self.mean.filter = gl.NEAREST, gl.NEAREST
                self.mean_target = self._keep(ctx.framebuffer([self.mean]))
            if "highlights" in programs:
                half = (max(1, width // 2), max(1, height // 2))
                self.glow = self._keep(ctx.texture(half, 4, dtype="f2"))
                self.glow.repeat_x = self.glow.repeat_y = False
                self.glow_target = self._keep(ctx.framebuffer([self.glow]))
            self._area_filter = self._parts.get("highlights.frag") == default["highlights.frag"]
            self._mip_target = None
            self._mip_resources = ExitStack()
            self._resources.callback(self._mip_resources.close)
            self.output = self._keep(ctx.framebuffer([self._keep(ctx.renderbuffer((width, height), 4))]))
            self.dummy = self._keep(ctx.texture((1, 1), 4, bytes(4)))
            self.dummy.filter = gl.NEAREST, gl.NEAREST
        except BaseException:
            self._resources.close()
            raise
        info = ctx.info
        self._device = dict(backend="OpenGL", name=info["GL_RENDERER"], samples=self._samples,
                            shadow_size=shadow_size,
                            **{k: info[k] for k in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION",
                                                    "GL_MAX_TEXTURE_SIZE", "GL_MAX_SAMPLES")})
        if self._linear:
            self._device.update(lighting=lighting, lighting_method="screen space" if self._screen else "raster",
                                diffuse_rays=self._rays, exposure=exposure, scene_format="RGBA16Float",
                                subframes=subframes, aperture_mm=aperture or 0, focus_m=focus or "target",
                                bloom=self._bloom, detail=detail, ray_pass_frames=0)

    def _make_sky_targets(self):
        ctx = self.ctx
        self.depth = self._depth(self._size)
        self.sky_only_target = self._keep(ctx.framebuffer([self.color], self.depth))
        self.resolved = self.camera_target = None
        # The built-in composition pass does not read litMap, even on
        # glass frames. It can overwrite level zero after the last ray pass.
        self.lit = self._keep(ctx.texture(self._size, 4, dtype="f2")) if self._custom else self.color
        self.reflections = None
        self.lit.repeat_x = self.lit.repeat_y = False
        # A sky-only frame never builds mipmaps. Keep level zero readable.
        self.lit.filter = gl.NEAREST, gl.NEAREST
        self.screen_targets = {"light": self._keep(ctx.framebuffer([self.lit]))}
        self.sky_panorama = self._keep(ctx.texture((512, 256), 4, dtype="f2"))
        self.sky_panorama.repeat_x, self.sky_panorama.repeat_y = True, False
        self.sky_panorama.build_mipmaps()
        self.sky_panorama.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        self.sky_target = self._keep(ctx.framebuffer([self.sky_panorama]))

    def _reflection_target(self):
        # Air can be the first pass that needs this texture on an empty sky.
        if self.reflections is None:
            self.reflections = self._keep(self.ctx.texture(self._size, 4, dtype="f2"))
            self.reflections.filter = gl.NEAREST, gl.NEAREST
            self.reflections.repeat_x = self.reflections.repeat_y = False
            self.screen_targets["ssr"] = self._keep(self.ctx.framebuffer([self.reflections]))
        return self.reflections, self.screen_targets["ssr"]

    def _make_screen_targets(self):
        ctx, size = self.ctx, self._size

        hook_channels = 4 if self._custom else 1

        def texture(components=4, dtype="f2"):
            t = self._keep(ctx.texture(size, components, dtype=dtype))
            t.filter = gl.NEAREST, gl.NEAREST
            t.repeat_x = t.repeat_y = False
            return t

        self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook, self.lean = (
            texture(c) for c in (4, 4, 4, 4, 4, hook_channels, hook_channels))
        if not self._custom:
            # Without a SURFACE hook the additive and multiplicative colors
            # are zero and one. Only signed transmission and crease vary.
            self.hook.swizzle, self.lean.swizzle = "000R", "111R"
        self.camera_target = self._keep(ctx.framebuffer(
            [self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook, self.lean], self.depth))
        # Composition reads only the red channel of ambient occlusion.
        self.occlusion = texture(1, "f1")
        self._reflection_target()
        self.bounce = texture() if self._screen >= 2 else None
        self.behind = None
        self.lit.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        for name, target in (("ao", self.occlusion), ("gi", self.bounce), ("compose", self.color)):
            if target is not None:
                self.screen_targets[name] = self._keep(ctx.framebuffer([target]))
        units = dict(depthMap=5, directMap=6, ambientMap=7, normalMap=8, materialMap=9, mirrorMap=10,
                     occlusionMap=11, reflectionMap=12, bounceMap=13, litMap=14, skyMap=15, hookMap=4, leanMap=3, behindMap=2)
        for name in SCREEN:
            for uniform, unit_ in units.items():
                _set(self.programs[name], uniform, unit_)

    def _glass_depth(self, depth):
        """Capture the nearest opaque surface before glass replaces screen depth."""
        if "nearest.frag" not in self._parts:
            return
        if "nearest" not in self.programs:
            program = self._program("nearest", "screen.vert", "nearest.frag")
            program["opaqueDepth"].value = UNITS["depthMap"]
            self.vaos["nearest"] = self._keep(self.ctx.vertex_array(program, []))
            self._glass_tiles = []
            size = self._size
            for unit in GLASS_UNITS.values():
                size = tuple((n + 7) // 8 for n in size)
                tile = self._keep(self.ctx.texture(size, 1, dtype="f4"))
                tile.repeat_x = tile.repeat_y = False
                tile.filter = gl.NEAREST, gl.NEAREST
                self._glass_tiles.append((tile, self._keep(self.ctx.framebuffer([tile])), unit))
        self.ctx.enable_only(0)
        source = depth
        for tile, target, unit in self._glass_tiles:
            source.use(UNITS["depthMap"])
            target.use()
            self.vaos["nearest"].render(vertices=3)
            tile.use(unit)
            source = tile

    def _mipmaps(self, texture, limit=None):
        last = max(texture.size).bit_length() - 1
        if limit is not None:
            last = min(last, limit)
            if not last:
                return
        texture.build_mipmaps(max_level=last)
        if not self._area_filter or texture.dtype != "f2":
            return
        # Some drivers lose an edge when just one dimension is odd (e.g.
        # 80x45 to 40x22). Replace that level and every level derived from it.
        w, h = texture.size
        levels = []
        for level in range(1, last + 1):
            uneven = (w > 1 and w % 2) or (h > 1 and h % 2)
            w, h = max(1, w//2), max(1, h//2)
            if uneven or levels:
                levels.append((level, (0, 0, w, h)))
        if not levels:
            return

        if "highlights" not in self.programs:
            program = self._program("highlights", *FILM["highlights"])
            program["coreImage"].value = 3
            self.vaos["highlights"] = self._keep(self.ctx.vertex_array(program, []))
        # A later pose can introduce a full-size glass pass after bloom
        # has already used a smaller target. Grow once and reuse it.
        _, _, w, h = levels[0][1]
        if self._mip_target is None or w > self._mip_target.width or h > self._mip_target.height:
            self._mip_resources.close()
            scratch = self.ctx.renderbuffer((w, h), 4, dtype="f2")
            self._mip_resources.callback(scratch.release)
            self._mip_target = self.ctx.framebuffer([scratch])
            self._mip_resources.callback(self._mip_target.release)
            self._mip_pixels = self.ctx.buffer(reserve=w*h*8)
            self._mip_resources.callback(self._mip_pixels.release)

        # Never draw into the sampled texture. Transfer through a GPU
        # pixel buffer without a CPU readback.
        self._mip_target.use()
        texture.use(3)
        destination = self.programs["highlights"]["glowLevel"]
        try:
            for level, rect in levels:
                self.ctx.viewport = rect
                destination.value = level
                self.vaos["highlights"].render(vertices=3)
                self._mip_target.read_into(self._mip_pixels, viewport=rect, components=4, dtype="f2")
                texture.write(self._mip_pixels, level=level)
        finally:
            destination.value = 0

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

    def _depth(self, size, samples=0, *, resources=None):
        depth = self.ctx.depth_texture(size, samples=samples)
        (self._resources if resources is None else resources).callback(depth.release)
        if not samples:
            depth.compare_func = ""
            depth.filter = gl.NEAREST, gl.NEAREST
            depth.repeat_x = depth.repeat_y = False
        return depth

    def _program(self, name, vertex=None, fragment=None):
        """One pass's program. "surface paint" is the surface with a picture on it, "surface layer" a layer of a place,
        "surface hair" and "surface skin" are those of a sculpture. They are built when a scene has one."""
        if name not in self.programs:
            if vertex is None:
                vertex, fragment = (PROGRAMS | EXTRA)[name.split()[0]]
            defines = self._defines | dict(ASHEN_PAINT="paint" in name or "layer" in name, ASHEN_MANY=name == "air" and self._samples > 1)
            if name == "post" and self._builtin_finish:
                defines["ASHEN_TOP_DOWN"] = True
                if self._linear and self._subframes == 1:
                    defines["ASHEN_SINGLE_LINEAR"] = True
            living = (LIVING | LAYERS).get(name.removeprefix("surface"), ())
            texts = [stage_source(self._parts, stage, defines, living) for stage in (vertex, fragment)]
            try:
                program = self.ctx.program(vertex_shader=texts[0], fragment_shader=texts[1])
            except gl.Error as exc:
                stage = fragment if "FRAGMENT" in str(exc).upper() else vertex
                raise RuntimeError(_explain(exc, texts[1] if stage == fragment else texts[0], stage)) from None
            self.programs[name] = self._keep(program)
            if program.get("CoreView", None) is not None:
                program["CoreView"].binding = 0
            for uniform, unit_ in GLASS_UNITS.items():
                _set(program, uniform, unit_)
            if vertex != "screen.vert" or name == "air":
                for uniform, unit_ in UNITS.items():
                    _set(program, uniform, unit_)
                if name == "air":
                    _set(program, "tubeStride", float(_tube_stride(self._subframes)))
                _set(program, "coverage_", self._samples)
                _set(program, "sunTileSize", self._shadow)
        return self.programs[name]

    @property
    def width(self):
        return self._size[0]

    @property
    def height(self):
        return self._size[1]

    @property
    def device(self):
        return self._device.copy()

    def _clear_samplers(self):
        # A sampler overrides the next texture bound at the same unit too.
        for unit, sampler in self._bound_samplers:
            sampler.clear(unit)
        self._bound_samplers.clear()

    def _release_paints(self, keep=(), settings=()):
        self._clear_samplers()
        for key in self._samplers.keys() - settings:
            self._samplers.pop(key).release()
        self._paints.clear()
        for key in self._pictures.keys() - keep:
            self._pictures.pop(key).texture.release()

    def _load_paints(self, paints):
        # Imported images are read-only. Different material settings can use
        # the same pixels, but color and data maps need different GL formats.
        # Writable images stay scoped to their paint, as for video frames.
        needed, slots, primary = {}, {}, {}
        for paint in paints:
            if paint is None or id(paint) in slots:
                continue
            keys = slots[id(paint)] = []
            for i, image in enumerate(paint.pictures):
                key = None
                if image is not None:
                    owner = paint if image.flags.writeable else None
                    base = id(image), i in (0, 3), id(owner)
                    settings = paint.samplers[i]
                    # A single upload needs mipmaps if any slot uses them.
                    if base not in primary or primary[base][2] in (gl.NEAREST, gl.LINEAR):
                        primary[base] = settings
                    key = base, settings
                    needed[key] = image, owner
                keys.append(key)
        self._release_paints(primary, needed)
        if slots and self._white is None:
            self._white = self._keep(self.ctx.texture((1, 1), 4, bytes([255])*4))
        # Keep references to the identity keys and publish bindings only
        # after every upload succeeds. A retry can reuse completed uploads.
        for base, settings in primary.items():
            mipmaps = settings[2] not in (gl.NEAREST, gl.LINEAR)
            picture = self._pictures.get(base)
            if picture is None:
                image, owner = needed[base, settings]
                texture = self._picture(image, base[1], settings)
                self._pictures[base] = SimpleNamespace(image=image, owner=owner, texture=texture,
                                                       settings=settings, mipmaps=mipmaps)
            elif mipmaps and not picture.mipmaps:
                # A later pose can request lower levels. ModernGL changes
                # the filter when generating them, so restore the first slot.
                original = picture.texture.filter
                picture.texture.build_mipmaps()
                picture.texture.filter = original
                picture.mipmaps = True
        bindings = {None: None}
        for key in needed:
            base, settings = key
            picture = self._pictures[base]
            if settings == picture.settings:
                bindings[key] = picture.texture
                continue
            if key not in self._samplers:
                sampler = self.ctx.sampler(texture=picture.texture)
                try:
                    self._sampling(sampler, settings)
                except BaseException:
                    sampler.release()
                    raise
                self._samplers[key] = sampler
            bindings[key] = self._samplers[key]
        for paint_id, keys in slots.items():
            self._paints[paint_id] = [bindings[k] for k in keys]

    def close(self):
        with self._lock:
            if self.ctx is None:
                return
            self._make_current()
            self._resources.close()
            self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _make_current(self):
        # A film dissolve keeps two standalone contexts on one thread. ModernGL
        # enters by binding this context and exits by clearing the binding.
        # Leave it current for callers using ctx between frames, as at creation.
        if self.ctx is None:
            raise RuntimeError("Renderer has been closed")
        self.ctx.__enter__()

    def _mirror_target(self):
        if self._mirror is None:
            size = (max(1, self.width // 2), max(1, self.height // 2))
            texture = self._keep(self.ctx.texture(size, 4, dtype=self._scene_dtype))
            texture.repeat_x = texture.repeat_y = False
            depth = self._keep(self.ctx.depth_renderbuffer(size))
            self._mirror = texture, self._keep(self.ctx.framebuffer([texture], depth))
        return self._mirror

    def _scratch_color(self):
        # Raster reflections need the opaque picture only until the second
        # surface draw. Air can overwrite it once that draw has finished.
        if self._scratch is None:
            self._scratch = self._keep(self.ctx.texture(self._size, 4, dtype=self._scene_dtype))
            self._scratch.repeat_x = self._scratch.repeat_y = False
        return self._scratch

    def _needs_air(self, main):
        count, air = main[22, :2]
        if not air > 0:
            return False
        # Only the stock linear shader is an exact pass-through without
        # scattering. Check the actual light selection for this subframe.
        if not self._builtin_air or not self._linear:
            return True
        # The sun scatters only with a shadow map and no area emitter.
        shadows, radius = main[17, 2], main[21, 3]
        if shadows and radius <= 0 and main[13, 3] > 0 and (main[14, :3] > 0).any():
            return True
        # Each lamp's third vector holds RGB energy and its air multiplier.
        energy = main[29:29+4*int(count):4]
        return ((energy[:, 3] > 0) & (energy[:, :3] > 0).any(axis=1)).any()

    def _air_target(self):
        if self._screen:
            # The camera color is still needed, but reflections have already
            # been composed. The next reflection pass covers every pixel.
            return self._reflection_target()
        if self._air is None:
            texture = self._scratch_color()
            self._air = texture, self._keep(self.ctx.framebuffer([texture]))
        return self._air

    def _seen_target(self):
        """The picture and its depth, for what looks at it while more is drawn."""
        if self._seen is None:
            texture = self._scratch_color()
            depth = self._depth(self._size)
            self._seen = texture, depth, self._keep(self.ctx.framebuffer([texture], depth)), self._keep(self.ctx.framebuffer([self.color]))
        return self._seen

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        return self.still(scene, camera, shadows=shadows)()

    def still(self, scene, camera, *, shadows=True):
        """Start a frame of one frozen pose. With subframes only the camera sample changes."""
        with self._lock:
            self._make_current()
            geometry = self._geometry(scene, shadows)
            for i in range(self._subframes):
                result = self._sample(scene, camera, shadows, i, scene.surface_time, geometry)
            return lambda: result

    def expose(self, poses, frame_time, *, shadows=True):
        return self.submit(poses, frame_time, shadows=shadows)()

    def submit(self, poses, frame_time, *, shadows=True):
        """Draw one pose per subframe and return a function that gives the pixels."""
        with self._lock:
            it = iter(poses)
            for i in range(self._subframes):
                scene, camera = next(it)
                self._make_current()
                result = self._sample(scene, camera, shadows, i, frame_time, self._geometry(scene, shadows))
            return lambda: result

    def _geometry(self, scene, shadows):
        # Only immutable Studio geometry gets a token, as on the Mac. Every other
        # pose is packed again, and a frozen one stays on the GPU between subframes.
        stamp = getattr(scene, "_static_token", None)
        key = stamp, shadows
        if stamp is not None and self._geometry_key == key:
            return self._packed
        whole = [item.mesh for item in scene.objects]
        if any(hasattr(mesh, "rest") for mesh in whole):
            from .deform import pose_scene
            scene = pose_scene(scene)
        vertices = flatten(scene, False, self._local, optics=True)[0]
        items = [(item, getattr(item, "count", 1)) for item in scene.objects]
        each = [len(getattr(item.mesh, "corners", None) if getattr(item.mesh, "corners", None) is not None else item.mesh.positions) for item, _ in items]
        # A part is one object, or one copy in a swarm.
        sizes = np.repeat(each, [n for _, n in items]).astype(int)
        sizes = sizes[sizes > 0]
        starts = np.cumsum(sizes) - sizes
        first = vertices[starts]
        clear = (np.where(first[:, 15] < 0, -1 - first[:, 15], first[:, 15]).astype(np.uint32) % 256) / 255
        paints, extra = [getattr(item.mesh, "paint", None) for item, _ in items], None
        palette = {}
        paint_keys = caster_paint = None
        layers = frozenset()  # keys of the paints that are pictures in their own light
        glass = clear > 0
        shiny = (first[:, 11] >= 0) & ((first[:, 10] > 0) | (first[:, 12] > 0) | self._anywhere) & ~glass
        if any(paints):
            owner = np.repeat(np.arange(len(items)), [n if size else 0 for (_, n), size in zip(items, each)])
            if self._batch_paint and len(paints) > 1:
                palette = _palette(paints, self.ctx.info["GL_MAX_TEXTURE_SIZE"])
            extra = np.zeros((len(vertices), 3), "f4")
            # A swarm repeats the same UV and vertex color rows. Expand
            # indexed corners once per item and broadcast to all its copies.
            start = 0
            for (item, count), size, paint in zip(items, each, paints):
                end = start + count*size
                if paint is not None and end > start:
                    mesh = item.mesh
                    rows = mesh.wrap[mesh.corners] if mesh.corners is not None else mesh.wrap
                    extra[start:end].reshape(count, size, 3)[:] = rows
                    if id(paint) in palette:
                        # Only custom hooks use tag. In built-in draws it can
                        # carry the flat row index without disturbing UVs.
                        vertices[start:end, 14] = palette[id(paint)][0]
                start = end
            # MASK compares a cutoff and translucent coverage uses the global
            # triangle index. Only legacy cutouts seed coverage with gl_PrimitiveID,
            # which starts over on every draw. Keep custom draws separate too.
            keys = np.full(len(paints), -1, dtype=int)
            for k, paint in enumerate(paints):
                if paint is not None:
                    merge = (self._batch_paint and k > 0 and paint is paints[k-1]
                             and (paint.veil != 1 or paint.cutoff >= 0))
                    keys[k] = keys[k-1] if merge else k
                    if id(paint) in palette:
                        keys[k] = palette[id(paint)][1]
            paint_keys = keys[owner]
            layers = {int(k) for k, (item, _) in zip(keys, items) if k >= 0 and getattr(item.mesh, "alive", 0) == LAYER}
            painted = paint_keys >= 0
            # Only cutouts need texture lookups for shadows. Classify once per
            # item before expanding swarms, then reuse across all lamp faces.
            if any(paint and paint.veil for paint in paints):
                veil = np.array([p is not None and bool(p.veil) for p in paints])
                caster_paint = np.where(veil, keys, -1)[owner]
            glass &= ~painted
            shiny &= ~painted
            metallic = np.array([p is not None and p.numbers[5] > 0 for p in paints], bool)
            shiny |= metallic[owner]
        # 1 for the hair and 2 for the skin of a sculpture. Skin remembers where it is on the body at rest.
        living = rest = None
        if any(hasattr(item.mesh, "surface") for item, _ in items):
            kind = first[:, 11]
            living = np.where(kind == STRAND, 1, 0)+np.where((kind > -9.6) & (kind < -8.5), 2, 0)
            if (living == 2).any():
                rest = np.zeros((int((starts+sizes)[living == 2].max()), 3), "f4")
                start = 0
                for (item, count), size, own in zip(items, each, whole):
                    end = start+count*size
                    if size and end <= len(rest) and hasattr(item.mesh, "surface") and -9.6 < vertices[start, 11] < -8.5:
                        home = getattr(own, "rest", own)
                        rest[start:end].reshape(count, size, 3)[:] = home.positions if home.corners is None else home.positions[home.corners]
                    start = end
            living = living if living.any() else None
        # The later passes of the screen-space modes light what is behind glass, so it casts no shadow there.
        casts = (first[:, 15] >= 0) & shadows & ~(glass & bool(self._screen))
        # Plain objects and swarm copies have one finish per part. Hooks
        # and per-corner finishes can vary across a draw, so keep all levels.
        glass_levels = None
        if glass.any() and not self._custom and not any(hasattr(item.mesh, "surface") for item, _ in items):
            rough = float(first[glass, 9].max())
            # Match compose.frag, allowing for interpolation and RGBA16F rounding.
            glass_levels = int(np.ceil(.7 * np.log2(self.height) * rough * (1 + np.finfo(np.float16).eps)))
        sun = spheres = None
        if casts.any():
            low, high = _bounds(vertices, starts)
            spheres = np.column_stack(((low + high) / 2, np.linalg.norm(high - low, axis=1) / 2)).astype(float)
            # A zero sphere still counts toward the camera's near and far
            # distances. Fit the sun maps to real casters only.
            pick = slice(None) if casts.all() else casts
            sun = _Sun(low[pick].min(axis=0), high[pick].max(axis=0), spheres[pick], sizes[pick] / 3)
        geometry = SimpleNamespace(vertices=vertices, extra=extra, starts=starts, sizes=sizes, casts=casts, glass=glass, shiny=shiny,
                                   paint=paint_keys, paints=paints, palette=palette, palette_keys={k for _, k in palette.values()},
                                   caster_paint=caster_paint, layers=layers, spheres=spheres, sun=sun,
                                   shades=casts & (clear < .5), living=living, rest=rest)
        geometry.errors = None if self._custom else _position_errors(items, each, vertices)
        geometry.corrected = geometry.errors is not None
        self._geometry_key, self._packed = key, geometry if stamp is not None else None
        geometry.glass_levels = glass_levels
        return geometry

    def _sample(self, scene, camera, shadows, i, frame_time, geometry):
        if not np.isfinite([scene.ambient, scene.fog]).all() or min(scene.ambient, scene.fog) < 0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        horizon = vector(scene.horizon, "horizon")
        zenith = vector(scene.zenith, "zenith")
        direction = unit(scene.sun.direction, "sun direction")
        color = vector(scene.sun.color, "sun color")
        vp = camera.matrix(self.width / self.height)
        eye = vector(camera.eye, "eye")
        total = self._subframes
        distance = getattr(scene, "focus_m", None)
        if distance and self._aperture is None and not getattr(scene, "aperture_mm", 0) and not self._told:
            self._told = True
            print(f"The focus distance of {distance:g} m changes nothing, because the lens is a pinhole. Open it with --aperture 4 (in mm), in a film "
                  "with aperture in its look, or focus on a point or an object.", file=sys.stderr)
        jitter = np.zeros(2)
        if total > 1:
            # The same centred patterns and thin-lens model as the Metal renderer.
            if total == 4:
                offset = ((-.375, -.125), (.125, -.375), (-.125, .375), (.375, .125))[i]
            else:
                offset = self._offsets[i]
            jitter = 2 * np.asarray(offset) / self._size
            # Named subjects and Python focus points can move during the
            # shutter. An explicit diameter (including zero) overrides them.
            aperture = self._aperture if self._aperture is not None else getattr(scene, "aperture_mm", 0)
            focus = self._focus or getattr(scene, "focus_m", None)
            self._device.update(aperture_mm=aperture, focus_m=focus if aperture and focus else "target")
            if aperture:
                radius = .0005 * aperture * np.sqrt((i // 2 + .5) / ((total + 1) // 2))
                angle = (i // 2) * 2.3999632297 + (i % 2) * np.pi
                pupil = radius * np.array([np.cos(angle), np.sin(angle)])
                distance = focus or np.linalg.norm(np.asarray(camera.target) - eye)
                focal = np.linalg.norm(vp[:2, :3], axis=1)
                delta = (pupil / focal) @ vp[:2, :3]
                eye = eye + delta
                vp[:, 3] -= vp[:, :3] @ delta
                vp[:2] += np.outer(pupil * focal / distance, vp[3])
            vp[:2] -= np.outer(jitter, vp[3])
        reflection = scene.reflection_z is not None
        plane = float(scene.reflection_z) if reflection else 0.0
        if not np.isfinite([plane, scene.surface_time]).all():
            raise ValueError("reflection_z and surface_time must be finite")
        lamps = np.asarray(getattr(scene, "lamps", ()), "f4").reshape(-1, 4, 4)
        if len(lamps) > LAMPS or not np.isfinite(lamps).all():
            raise ValueError(f"Use up to {LAMPS} lamps with finite settings")
        # Keep the original endpoints through shadow selection and reordering
        # when the camera grid origin can differ from zero.
        if len(lamps) and (np.abs(eye) >= 8).any():
            lamps = lamps.astype(float)
            lamps[:, :2, :3] = np.asarray(scene.lamps, float).reshape(lamps.shape)[:, :2, :3]
        self._load(geometry)
        area = *getattr(scene, "area_position", (0, 0, 0)), getattr(scene, "area_radius", 0)
        dark = scene.sun.power == 0 or not color.any()
        if self._builtin_lighting:
            # Even an unlit bulb can take a shadow turn or shift the sample
            # positions of a tube in dusty air. Custom hooks can read every slot.
            if len(lamps):
                active = lamps[:, 2, :3].any(axis=1)
                if not active.all():
                    lamps = lamps[active]
            if area[3] > 0 and dark:
                area = (0, 0, 0, 0)
        # An area emitter uses the lamp atlas instead. Keep geometry.sun
        # intact: it also tells the lamps whether there are shadow casters.
        sun = geometry.sun
        if self._builtin_lighting and (area[3] > 0 or dark):
            sun = None
        light, levels = self._draw_sun(scene, camera, eye, geometry, i, sun)
        lamps, shade, shades = self._draw_lamps(lamps, area, geometry, i)

        # Keep the established daylight disk above unit peak energy.
        # Fade its halo and core together as the sun switches off.
        sun_visibility = min(1., max(0., scene.sun.power * float(color.max())))

        def view(matrix, position, mirror_mode):
            # CoreView uses column-major matrices. Linux appends local camera data.
            values = np.zeros((VIEW_VECTORS, 4), "f4")
            values[22] = len(lamps), getattr(scene, "air", 0), sun_visibility, self._air_order[i]
            values[23:27] = levels
            values[27:27+4*len(lamps)] = lamps.reshape(-1, 4)
            values[283:348], values[348] = shade, shades
            values[:4] = matrix.T
            inverse = np.linalg.inv(matrix)
            values[4:8] = inverse.T
            # Keep world matrices for hooks. Shift the projection origin to
            # within 8 m of the eye before rounding to single precision.
            origin = np.rint(position / 16) * 16
            values[349] = (*origin, geometry.corrected)
            values[350:354] = matrix.T
            values[353] = matrix[:, 3] + matrix[:, :3] @ origin
            inverse[:3] -= origin[:, None] * inverse[3]
            values[354:358] = inverse.T
            # Subtract before the float32 upload, including for the reflected eye.
            values[358] = (*(position - origin), plane - origin[2])
            # Keep the world-space lamp slots for custom hooks.
            values[359, :3] = area[:3] - origin
            if shades[1]:
                values[360+2*LAMPS:-1, :3] = shade[:, :3] - origin
            if len(lamps):
                ends = lamps[:, :2, :3].reshape(-1, 3)
                values[360:360+len(ends), :3] = ends - origin
            values[8:12] = light.T
            # Keep the world matrix for custom shaders.
            values[-1] = light[:, 3] + light[:, :3] @ origin
            values[12:22] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (self.width, self.height, sun is not None, mirror_mode),
                (getattr(scene, "clouds", 0), getattr(scene, "stars", 0), self._rays, self._exposure),
                (*jitter, i, total),
                (self._bloom, self._detail, frame_time, self._screen),
                area,
            ]
            return values

        main = view(vp, eye, int(reflection))
        reflected = None
        if reflection:
            flip = np.diag([1., 1., -1., 1.])
            flip[2, 3] = 2 * plane
            mirrored_eye = eye.copy()
            mirrored_eye[2] = 2 * plane - eye[2]
            reflected = view(vp @ flip, mirrored_eye, -1)
        # The built-in panorama is world-aligned. Only clouds and custom
        # shaders can make it depend on position, time or subframe jitter.
        sky_key = None
        if self._screen and self._builtin_sky and not getattr(scene, "clouds", 0):
            sky_key = (tuple(direction), tuple(horizon), tuple(zenith), getattr(scene, "stars", 0), total, sun_visibility)
        return self._draw(geometry, main, reflected, i, total, sky_key)

    def _load(self, geometry):
        """Put a pose on the GPU, once for all subframes that share it."""
        if self._loaded is geometry:
            return
        self._loaded = self._sunlit = self._lamplit = None
        self._uploads.close()
        ctx = self.ctx

        def own(obj):
            self._uploads.callback(obj.release)
            return obj

        self._load_paints(geometry.paints)
        if geometry.palette:
            table = np.empty((len(geometry.palette), 12), "f4")
            for paint in geometry.paints:
                if id(paint) in geometry.palette:
                    table[geometry.palette[id(paint)][0]] = paint.numbers[:12]
            self._palette = own(ctx.texture((3, len(table)), 4, table, dtype="f4"))
        self._vaos = {}
        # ModernGL takes contiguous arrays through the buffer protocol.
        # Keep them until all VAOs succeed so a failed upload can be retried.
        vertices, extra = geometry.vertices, geometry.extra
        if len(vertices):
            buffer = own(ctx.buffer(vertices))
            # GLSL can optimise out any input unused by the shot (e.g. tag
            # without a SURFACE hook). Keep its slot in the packed stride.
            layout, names = (VERTEX+LOCAL[0], ATTRIBUTES+LOCAL[1]) if self._local else (VERTEX, ATTRIBUTES)
            correction = []
            if geometry.errors is not None:
                correction.append((own(ctx.buffer(geometry.errors)), "3f", "pointError"))
            if geometry.glass.any():
                content = [(buffer, layout, *names)] + correction
                self._vaos["thick"] = own(ctx.vertex_array(self._program("thick"), content, skip_errors=True))
            inputs = {"caster": [(buffer, "3f 64x" if self._local else "3f 52x", "point")], "surface": [(buffer, layout, *names)]}
            wrap = [(own(ctx.buffer(extra)), "2f 4f1", "wrap", "ink")] if extra is not None else None
            for name, content in inputs.items():
                content += correction
                self._vaos[name] = own(ctx.vertex_array(self._program(name), content, skip_errors=True))
                if name == "surface" and geometry.living is not None:
                    if (geometry.living == 1).any():
                        self._vaos["surface hair"] = own(ctx.vertex_array(self._program("surface hair"), content, skip_errors=True))
                    if geometry.rest is not None:
                        home = [(own(ctx.buffer(geometry.rest)), "3f", "rest")]
                        self._vaos["surface skin"] = own(ctx.vertex_array(self._program("surface skin"), content+home, skip_errors=True))
                if wrap and (name == "surface" or geometry.caster_paint is not None):
                    for kind in ((" paint", " layer") if geometry.layers else (" paint",)) if name == "surface" else (" paint",):
                        self._vaos[name+kind] = own(ctx.vertex_array(self._program(name+kind), content+wrap, skip_errors=True))
        # A cached pose reuses these GPU buffers. Only the draw ranges,
        # materials and lighting bounds are needed on the CPU from here.
        geometry.vertices = geometry.extra = geometry.palette = geometry.rest = None
        self._loaded = geometry
        geometry.errors = None

    def _bind_paint(self, name, paint):
        """Set what the program of this name takes from a paint."""
        program = self._program(name)
        if "paintFlow" in program:
            program["paintFlow"].value = tuple(paint.numbers[12:15].tolist())
        for uniform, at in (("paintColor", 0), ("paintMatter", 4), ("paintLight", 8)):
            _set(program, uniform, tuple(paint.numbers[at:at+4]))
        maps = self._paints[id(paint)]
        _set(program, "hasNormalMap", maps[2] is not None)
        _set(program, "paintUnlit", paint.unlit)
        # Perspective interpolation can round even constant vertex alpha
        # slightly down. Keep equal values on the opaque side in both passes.
        cutoff = paint.cutoff
        if cutoff >= 0.:
            cutoff = cutoff * (1. - 4 * 2**-23) if cutoff <= 1. else 2.
        _set(program, "paintCutoff", cutoff)
        if self._bound_samplers:
            self._clear_samplers()
        for uniform, texture in zip(PAINT_MAPS, maps):
            if uniform in program:
                unit = UNITS[uniform]
                (texture or self._white).use(unit)
                if isinstance(texture, gl.Sampler):
                    self._bound_samplers.append((unit, texture))

    def _picture(self, rgba, srgb, sampler):
        # Base and glow store display colors. Finish and normal maps store linear data.
        texture = self.ctx.texture(rgba.shape[1::-1], 4, np.ascontiguousarray(rgba),
                                   internal_format=0x8C43 if srgb else 0x8058)
        try:
            self._sampling(texture, sampler)
            return texture
        except BaseException:
            texture.release()
            raise

    def _sampling(self, texture, sampler):
        wraps, (minimum, maximum) = sampler[:2], sampler[2:]
        # glTF uses the OpenGL enum values. Never pass unknown values to GL.
        if minimum not in (gl.NEAREST, gl.LINEAR, gl.NEAREST_MIPMAP_NEAREST, gl.LINEAR_MIPMAP_NEAREST,
                           gl.NEAREST_MIPMAP_LINEAR, gl.LINEAR_MIPMAP_LINEAR):
            minimum = 0
        if maximum not in (gl.NEAREST, gl.LINEAR):
            maximum = 0
        if isinstance(texture, gl.Texture) and minimum not in (gl.NEAREST, gl.LINEAR):
            texture.build_mipmaps()
        if GL_CLAMP_TO_EDGE in wraps:
            texture.repeat_x, texture.repeat_y = (mode != GL_CLAMP_TO_EDGE for mode in wraps)
        if GL_MIRRORED_REPEAT in wraps:
            _mirror(texture, wraps)
        texture.filter = minimum or gl.LINEAR_MIPMAP_LINEAR, maximum or gl.LINEAR
        # Anisotropy can blend neighboring texels even for nearest sampling.
        if not minimum and not maximum:
            texture.anisotropy = min(8., self.ctx.max_anisotropy)

    def _render(self, name, geometry, chosen, bridgeable=None):
        """Draw painted ranges exactly, then batch the remaining opaque casters when allowed."""
        if not chosen.any():
            return
        keys = geometry.paint if name == "surface" else geometry.caster_paint
        if keys is not None:
            bound = None
            for k, first, count in _paint_runs(keys, chosen, geometry.starts, geometry.sizes):
                paint, own = geometry.paints[k], name+(" layer" if name == "surface" and k in geometry.layers else " paint")
                if (own, paint) != bound:
                    self._bind_paint(own, paint)
                    if name == "surface" and self._batch_paint:
                        _set(self.programs[own], "usePalette", k in geometry.palette_keys)
                    bound = own, paint
                _set(self.programs[own], "firstTriangle", first//3)
                self._vaos[own].render(vertices=count, first=first)
            plain = keys < 0
            chosen = chosen & plain
            if bridgeable is not None:
                # Even a culled cutout must never fill a gap as solid geometry.
                bridgeable = bridgeable & plain
        if name == "surface" and geometry.living is not None:
            for k, kind in enumerate(LIVING, 1):
                for first, count in _runs(chosen & (geometry.living == k), geometry.starts, geometry.sizes):
                    self._vaos[name+kind].render(vertices=count, first=first)
            chosen = chosen & (geometry.living == 0)
        limit = 48 if bridgeable is not None else 0
        for first, count in _runs(chosen, geometry.starts, geometry.sizes, limit, bridgeable):
            self._vaos[name].render(vertices=count, first=first)

    def _cast(self, geometry, eligible, visible, light, fit=(1, 1, 0, 0), origin=(0., 0., 0.)):
        for name in ("caster", "caster paint"):
            if name in self.programs:
                _set(self.programs[name], "casterOrigin", origin)
                _set(self.programs[name], "correctCaster", geometry.corrected and any(origin))
                self.programs[name]["light"].write(np.asarray(light, "f4").T.tobytes())
                self.programs[name]["fit"].value = tuple(map(float, fit))
        bridgeable = eligible
        if geometry.paint is not None:
            # Large meshes are expensive gap fillers. Custom model shaders
            # may depend on draw boundaries, so keep their ranges exact.
            bridgeable = eligible & (geometry.sizes <= 3*64) if self._batch_paint else None
        self._render("caster", geometry, eligible & visible, bridgeable)

    def _sun_atlas(self, count):
        """Keep one row for up to three maps, or the original two by two."""
        side = self._shadow
        if self.shadow_target is not None:
            width, height = self.shadow_target.size
            if count <= (width//side)*(height//side):
                return
            self._sunlit = self.shadow_target = None
            self.shadow = self.slopes = self._sun_dummy
            self._sun_resources.close()
            self.ctx.finish()
        row = count < 4 and count*side <= self.ctx.info["GL_MAX_TEXTURE_SIZE"]
        size = (count*side, side) if row else (2*side, 2*side)
        with ExitStack() as pending:
            depth = self._depth(size, resources=pending)
            slopes = self.ctx.texture(size, 2, dtype="f2")
            pending.callback(slopes.release)
            slopes.filter = gl.NEAREST, gl.NEAREST
            target = self.ctx.framebuffer([slopes], depth)
            pending.callback(target.release)
            self._sun_resources.enter_context(pending.pop_all())
        self.shadow, self.slopes, self.shadow_target = depth, slopes, target
        if self._reuse_sun:
            # Retire temporary driver storage after each allocation.
            self.ctx.finish()

    def _draw_sun(self, scene, camera, eye, geometry, i, sun):
        """The four maps of the sun, again and again through the exposure, each time from another
        point of its disc and another moment, as often as the size of the scene allows."""
        total = self._subframes
        if not i:
            self._sun_parts = 0
        if sun is None:
            self._sunlit = None
            return np.eye(4), [(1, 1, 0, 0)]+[(0, 0, 2, 2)]*3
        fit = lambda *part: sun.fit(scene, eye, camera.target, camera.fov, self.width/self.height, self._shadow, *part)
        initial = None
        # When even four full maps per subframe fit the budget, there is
        # no need to fit an extra set just to count the nearby triangles.
        if not self._sun_parts and 4*total*sun.triangles.sum() <= self._work:
            self._sun_parts = total
        if not self._sun_parts:
            initial = fit()
            near = initial[2]
            work = float((sun.triangles*(1+(near >> 1 & 1)+(near >> 2 & 1)+(near >> 3 & 1))).sum())
            self._sun_parts = int(np.clip(self._work/max(1., work), 1, total))
        part = i*self._sun_parts//total
        # An exposure can move the camera within one sun sample. Refit the
        # close maps for the actual lens position, even on frozen geometry.
        key = (part, tuple(scene.sun.direction), getattr(scene, "softness", .27),
               tuple(eye), tuple(camera.target), camera.fov)
        if not i or self._sunlit != key:
            light, levels, within = initial if initial is not None and self._sun_parts == 1 else fit(part, self._sun_parts)
            if len(within) != len(geometry.casts):
                # Restore draw order for tile reuse and the shared caster pass.
                membership = np.zeros(len(geometry.casts), within.dtype)
                membership[geometry.casts] = within
                within = membership
            active = tuple(k for k, level in enumerate(levels) if level[0])
            self._sun_atlas(len(active))
            row = self.shadow_target.height == self._shadow
            # Pack only the view's level rows. Caster masks keep the original
            # bit positions, and custom shaders keep their original layout.
            slots = active if row else (0, 1, 2, 3)
            # _load invalidates all four maps when the geometry changes.
            # With the same light matrix, camera motion can move just the
            # closer maps. Check caster membership too at rounded tile edges.
            reuse = (self._reuse_sun and self._sunlit is not None and slots == self._sun_slots
                     and np.array_equal(light, self._light[0]))
            self._sunlit = None
            ctx, size = self.ctx, self._shadow
            ctx.enable_only(gl.DEPTH_TEST)
            ctx.depth_func = "<"
            self.shadow_target.use()
            if not reuse:
                self.shadow_target.clear(0, 0, 0, 0, depth=1)
            # Anchor the caster map to the scene so the same map can serve
            # moving cameras, reflected views and consecutive lens samples.
            origin = np.zeros(3)
            if "casterOrigin" in self.programs["caster"]:
                centre = (sun.low.astype(float) + sun.high) * .5
                origin = np.rint(centre / 16) * 16
            projection = light.copy()
            projection[:, 3] += light[:, :3] @ origin
            for tile, k in enumerate(slots):
                level = levels[k]
                if not level[0]:
                    continue
                if reuse and np.array_equal(level, self._light[1][k]) and (
                        not k or not np.any((within ^ self._light[2]) & (1 << k))):
                    continue
                ctx.viewport = (tile*size, 0, size, size) if row else (size*(k & 1), size*(k >> 1), size, size)
                if reuse:
                    self.shadow_target.clear(depth=1, viewport=ctx.viewport)
                self._cast(geometry, geometry.casts, (within >> k & 1) > 0, projection, level, origin=origin)
            self._light = light, levels, within
            self._sun_slots = slots
            if row:
                packed = levels.copy()
                packed[:len(slots)] = levels[list(slots)]
                packed[len(slots):] = (0, 0, 2, 2)
            else:
                packed = levels
            self._sun_view = light, packed
            self._sunlit = key
        return self._sun_view

    def _lamp_atlas(self, count):
        """Grow to fit this pose, keeping the largest layout for later frames."""
        side = self._lamp_side
        if self.lamp_maps is not None:
            width, height = self.lamp_maps.size
            if count <= (width//side)*(height//side):
                return width//side
            self._lamplit = self.lamp_maps = None
            self._lamp_resources.close()
            # On growth only, let the driver retire the old depth storage
            # before allocating the larger atlas.
            self.ctx.finish()
        columns = min(count, ROW)
        size = columns*side, ((count+columns-1)//columns)*side
        with ExitStack() as pending:
            depth = self._depth(size, resources=pending)
            self.lamp_target = self.ctx.framebuffer([], depth)
            pending.callback(self.lamp_target.release)
            self._lamp_resources.enter_context(pending.pop_all())
        self.lamp_maps = depth
        return columns

    def _draw_lamps(self, lamps, area, geometry, i):
        """What the lamps and the area light see. Returns the lamps to light this sample with, where
        each looked from and how to read its maps.

        A spotlight takes one map and any other lamp six. When a scene has more than fit, they take
        turns through the exposure, each time brighter by as much. Lamps past that cast no shadow."""
        shade, total = np.zeros((LAMPS+1, 4), float), self._subframes
        shade[:, 3] = -1
        none = ROW, 0, 1, 2
        if not i:
            self._turns = (None,)
        if geometry.sun is None or not (len(lamps) or area[3] > 0):
            return lamps, shade, none
        maps = np.where(lamps[:, 3, 3] >= .5, 1, 6)
        # A cone can widen past the one-map cutoff between subframes.
        layout = maps.tobytes(), area[3] > 0
        room = ROW*ROWS-6*(area[3] > 0)
        turns = max(1, total//4)
        # When every lamp contributes on every sample, let the brightest
        # ones keep the limited shadow slots as they fade up and down.
        # Multi-turn groups must stay stable for their exposure weights.
        if self._builtin_lighting and turns == 1 and 6*len(maps) > room and maps.sum() > room:
            layout += (lamps[:, 2, :3].max(axis=1).tobytes(),)
        if self._turns[0] != layout:
            sets, left = [[]], []
            power = lamps[:, 2, :3].max(axis=1)
            for k in np.argsort(-power, kind="stable"):
                if sum(maps[sets[-1]])+maps[k] > room:
                    if len(sets) == turns:
                        left.append(k)
                        continue
                    sets.append([])
                sets[-1].append(k)
            steady = []
            if self._builtin_lighting and len(sets) > 1:
                steady, sets = _steady_lamps(sets, maps, room, power)
            count = len(steady) + (len(lamps)-len(steady))/len(sets)
            work = 1.5*geometry.sizes[geometry.shades].sum()/3*max(1, count+(area[3] > 0))
            self._turns = layout, sets, left, int(np.clip(self._work/max(1., work), len(sets), total)), steady
        _, sets, left, parts, steady = self._turns
        part = i*parts//total
        turn = part % len(sets)
        mine = steady + sorted(sets[turn])
        share = total/sum(j*parts//total % len(sets) == turn for j in range(total))
        lamps, maps = lamps[mine+left].copy(), maps[mine]
        lamps[len(steady):len(mine), 2, :3] *= share
        # Each look comes from another point of the lamp. What lies between them is softened.
        looks = len(range(turn, parts, len(sets)))
        at = part//len(sets)
        rotating = _lamp_sample(at, looks)
        # A steady lamp and the area emitter have a map on every part,
        # even when the other lamps take turns. Do not repeat their samples.
        full = self._builtin_lighting and len(sets) > 1 and (bool(steady) or area[3] > 0)
        shared = _lamp_sample(part, parts) if full else rotating
        if full:
            # to.w is unused by the built-in lamp model. Keep the wider
            # filter for lamps sampled on only a subset of the parts.
            lamps[len(steady):len(mine), 1, 3] = 1/np.sqrt(looks)
        # Brightness and color affect lighting, not the depth maps. Keep
        # the full key for custom casters and return the current lamp colors.
        sources = lamps if self._custom else lamps[:len(mine), (0, 1, 3)]
        schedule = (part, parts, len(steady)) if full else None
        key = at, looks, schedule, len(mine), id(geometry), sources.tobytes(), area
        if self._lamplit is not None and self._lamplit[0] == key:
            return lamps, self._lamplit[1], self._lamplit[2]
        lights, first = [], 0
        for k in (*range(len(mine)), *([LAMPS] if area[3] > 0 else [])):
            u, ball = shared if k < len(steady) or k == LAMPS else rotating
            if k == LAMPS:
                point, aim, size = np.array(area[:3])+ball*area[3], None, 6
                radius = area[3]
            else:
                radius = float(lamps[k, 0, 3])
                point = lamps[k, 0, :3]+(lamps[k, 1, :3]-lamps[k, 0, :3])*u+ball*radius
                # Keep the cone width in shader precision even for double-precision endpoints.
                aim, size = (lamps[k, 3].astype("f4", copy=False) if maps[k] == 1 else None), maps[k]
            shade[k] = *point, first
            lights.append((first, point.astype(float), aim, radius))
            first += size
        # Every face of a bulb has the same origin and far plane. Gather
        # eligible spheres once per pose and measure them once per light.
        spheres = geometry.spheres
        casters = spheres if geometry.shades.all() else spheres[geometry.shades]
        # Reuse contiguous coordinate vectors across lights instead of
        # building and reducing an N by 3 displacement matrix for each.
        x, y, z, radii = np.ascontiguousarray(casters.T)
        far, smallest = 1., .02
        for _, (px, py, pz), _, radius in lights:
            smallest = min(smallest, radius)
            distances = np.sqrt((x-px)**2 + (y-py)**2 + (z-pz)**2) + radii
            far = max(far, float(distances.max(initial=1)))
        far *= 1.01
        columns = self._lamp_atlas(first)
        # At the far plane a depth step costs roughly far² / (near * 2^24)
        # metres. Keep several steps within one texel, up to the old 2 cm clip.
        min_near = min(.02, max(.001, smallest, far * self._lamp_side * 2**-21))
        shades = columns, 1/np.sqrt(parts if full else looks), min_near, far
        self._lamplit = None
        ctx, side = self.ctx, self._lamp_side
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        self.lamp_target.use()
        self.lamp_target.clear(depth=1)
        reach = spheres[:, 3]
        for start, point, aim, radius in lights:
            # A fixed 2 cm clip loses nearby blockers around tiny emitters.
            # Match lampSeen and keep ordinary lights at their original precision.
            near = min(.02, max(min_near, radius))
            # Keep the perspective depth offset separate from large world
            # translations. Older custom caster programs expect world points.
            origin = np.rint(point / 16) * 16 if "casterOrigin" in self.programs["caster"] else np.zeros(3)
            local = point - origin
            faces = _lamp_faces(spheres[:, :3]-point, aim)
            for j, (way, right, up, wide, deep, across) in enumerate(faces, start):
                inside = (deep > near-reach) & (across-wide*deep < reach*np.sqrt(1+wide*wide))
                # The atlas was cleared once above. Empty faces need no
                # viewport, projection or caster uniforms.
                if not (inside & geometry.shades).any():
                    continue
                light = np.zeros((4, 4))
                light[:3, :3] = right/wide, up/wide, way*(far+near)/(far-near)
                light[3, :3] = way
                light[:, 3] = -light[:, :3] @ local
                light[2, 3] -= 2*far*near/(far-near)
                ctx.viewport = side*(j % columns), side*(j//columns), side, side
                self._cast(geometry, geometry.shades, inside, light, origin=origin)
        self._lamplit = key, shade, shades
        return lamps, shade, shades

    def _draw(self, geometry, main, reflected, i, total, sky_key):
        ctx, programs = self.ctx, self.programs
        # With no surfaces, composition returns the sky unchanged. Draw it
        # straight into color, clearing depth for any subsequent air pass.
        sky_only = self._screen and not self._custom and not len(geometry.starts)
        if self._screen and not sky_only and self.camera_target is None:
            self._make_screen_targets()
        self.view_buffer.bind_to_uniform_block(0)
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        self.shadow.use(0)
        self.slopes.use(1)
        if self.lamp_maps is not None:
            self.lamp_maps.use(UNITS["lampMap"])
        if geometry.palette_keys:
            self._palette.use(UNITS["paletteMap"])
        behind = ~geometry.glass

        def draw_view(target, size, values, mirror, chosen, *, seen=0, fresh=True):
            target.use()
            self.view_buffer.write(values.tobytes())
            for name in ("sky", "surface", "surface paint", *map("surface".__add__, LIVING | LAYERS)):
                if name in programs:
                    _set(programs[name], "targetSize", size)
                    _set(programs[name], "seen", seen)
            if fresh:
                target.clear(0, 0, 0, 0, depth=1)
                if not self._sky_last:
                    ctx.disable(gl.DEPTH_TEST)
                    self.empty.render(vertices=3)
            ctx.enable(gl.DEPTH_TEST)
            mirror.use(2)
            for name in ("surface paint", "surface layer"):
                if name in programs:
                    # The planar mirror always has one sample per pixel.
                    _set(programs[name], "coverage_", self._samples if target is self.camera_target else 1)
            self._render("surface", geometry, chosen)
            if fresh and self._sky_last:
                # Shade the sky only where no surface wrote depth. Keep custom
                # skies in their original pass so hooks still see the same z.
                ctx.depth_func = "=="
                self.empty.render(vertices=3)
                ctx.depth_func = "<"

        mirrored = self.dummy
        if reflected is not None and not sky_only:
            texture, target = self._mirror_target()
            draw_view(target, texture.size, reflected, self.dummy, np.ones(len(behind), bool))
            mirrored = texture
        if self._screen and not sky_only and (sky_key is None or self._sky_key != sky_key):
            self._sky_key = None
            self.sky_target.use()
            _set(programs["sky"], "targetSize", self.sky_panorama.size)
            _set(programs["sky"], "panorama", 1)
            self.view_buffer.write(main.tobytes())
            ctx.disable(gl.DEPTH_TEST)
            self.empty.render(vertices=3)
            _set(programs["sky"], "panorama", 0)
            self.sky_panorama.build_mipmaps()
            self._sky_key = sky_key
        target = self.sky_only_target if sky_only else self.camera_target
        draw_view(target, self._size, main, mirrored, behind)
        looking = geometry.glass | geometry.shiny
        raster_looking = not self._screen and looking.any()
        if raster_looking:
            # Resolve the opaque color and depth before measuring glass.
            # Both glass thickness and the later refraction use this depth.
            picture, depth, target, _ = self._seen_target()
            ctx.copy_framebuffer(target, self.camera_target)
            depth.use(UNITS["depthMap"])
        if geometry.glass.any():
            if not hasattr(self, "thick_target"):
                self.thick = self._keep(ctx.texture(self._size, 2, dtype="f4"))
                self.thick_target = self._keep(ctx.framebuffer([self.thick]))
            opaque = self.depth if self._screen else depth
            if geometry.glass_levels != 0:
                self._glass_depth(opaque)
            self.thick_target.use()
            self.thick_target.clear()
            opaque.use(UNITS["depthMap"])
            self.view_buffer.write(main.tobytes())
            ctx.enable_only(gl.BLEND)
            ctx.blend_func = gl.ONE, gl.ONE
            self._render("thick", geometry, geometry.glass)
            ctx.enable_only(gl.DEPTH_TEST)
            self.thick.use(UNITS["thickMap"])
        if raster_looking:
            self._mipmaps(picture)
            picture.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            picture.use(UNITS["litMap"])
            ctx.depth_func = "<="
            draw_view(self.camera_target, self._size, main, mirrored, looking, seen=1, fresh=False)
            ctx.depth_func = "<"
        if self.resolved is not None:
            ctx.copy_framebuffer(self.resolved, self.camera_target)
        ctx.disable(gl.DEPTH_TEST)
        if self._screen and not sky_only:
            # Compose directly into the background on glass frames. Allocate
            # it on first use, since a later pose can introduce glass.
            glass = geometry.glass.any()
            if glass and self.behind is None:
                self.behind = self._keep(ctx.texture(self._size, 4, dtype="f2"))
                self.behind.repeat_x = self.behind.repeat_y = False
                self.behind_target = self._keep(ctx.framebuffer([self.behind]))
            steps = ["light", "ao", "ssr"] + (["gi"] if self._screen >= 2 else []) + ["compose"]
            # Reconstruct and trace in the same local frame. Adding the
            # world origin and then subtracting it loses short ray offsets.
            screen_view = self.view_buffer
            if main[349, :3].any():
                if self._screen_view is None:
                    self._screen_view = self._keep(ctx.buffer(reserve=VIEW_VECTORS * 16))
                local = main.copy()
                local[:8] = main[350:358]
                local[12] = main[358]
                local[349, :3] = 0
                screen_view = self._screen_view
                screen_view.write(local.tobytes())
            screen_view.bind_to_uniform_block(1)
            self._screen_passes(steps, background=glass)
            if glass:
                self._mipmaps(self.behind, geometry.glass_levels)
                draw_view(self.camera_target, self._size, main, mirrored, geometry.glass, fresh=False)
                ctx.disable(gl.DEPTH_TEST)
                self.behind.use(2)
                self._screen_passes(["ssr", "compose"], glass=1)
            if len(geometry.sizes) and i + 1 == total:
                # Studio reads this to warn when lighting passes had no geometry.
                self._device["ray_pass_frames"] += 1
        image = self.color
        if self._needs_air(main):
            if not self._builtin_air:
                # A supplied air pass may discard fragments. Preserve the
                # original picture underneath it in that case.
                picture, _, target, finished = self._seen_target()
                ctx.copy_framebuffer(target, finished)
            else:
                picture = self.color
                image, finished = self._air_target()
            if "air" not in programs:
                self.vaos["air"] = self._keep(ctx.vertex_array(self._program("air"), []))
            picture.use(UNITS["litMap"])
            self.depth.use(UNITS["depthMap"])
            finished.use()
            self.vaos["air"].render(vertices=3)
        if "integrate" in programs:
            self.mean_target.use()
            # The first built-in sample covers the whole target. Later
            # samples add to it. A custom shader may discard fragments.
            if i == 0 and not self._builtin_finish:
                self.mean_target.clear(0, 0, 0, 0)
            if i or not self._builtin_finish:
                ctx.enable(gl.BLEND)
                ctx.blend_func = gl.ONE, gl.ONE
            image.use(3)
            self.vaos["integrate"].render(vertices=3)
            ctx.disable(gl.BLEND)
            image = self.mean
        if i + 1 < total:
            return None
        if hasattr(self, "glow"):
            self.glow_target.use()
            image.use(3)
            self.vaos["highlights"].render(vertices=3)
            self._mipmaps(self.glow)
            self.glow.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            self.glow.use(4)
        elif self._film:
            self.dummy.use(4)
        self.output.use()
        image.use(3)
        self.post_vao.render(vertices=3)
        pixels = np.empty((self.height, self.width, 3), np.uint8)
        self.output.read_into(pixels, components=3, alignment=1)
        # A custom post pass can depend on native gl_FragCoord or ndc.
        if not self._builtin_finish:
            _flip_rows(pixels)
        return pixels

    def _screen_passes(self, steps, glass=0, background=False):
        ctx = self.ctx
        for unit_, t in ((5, self.depth), (6, self.direct), (7, self.ambient), (8, self.normals),
                         (9, self.material), (10, self.mirror_term), (4, self.hook), (3, self.lean)):
            t.use(unit_)
        for name in steps:
            _set(self.programs[name], "glass", glass)
            if name == "ao":
                self._mipmaps(self.lit)
                self.lean.use(3)  # the area filter uses this unit
                self.lit.use(14)
            if name == "compose":
                for unit_, t in ((11, self.occlusion), (12, self.reflections), (13, self.bounce or self.dummy),
                                 (15, self.sky_panorama)):
                    t.use(unit_)
            target = self.behind_target if background and name == "compose" else self.screen_targets[name]
            target.use()
            self.vaos[name].render(vertices=3)
