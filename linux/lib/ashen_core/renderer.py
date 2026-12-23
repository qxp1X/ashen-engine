"""Headless OpenGL port of the Ashen Core Metal renderer (mac/ashen_core/renderer.py).

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Modified 2026-12-23 by qxp1X, unofficial Linux work: every subframe can cast shadows from its own point of a lamp.
Modified 2026-12-23 by qxp1X, unofficial Linux work: glass that refracts is drawn after the view behind it.
Modified 2026-12-23 by qxp1X, unofficial Linux work: characters can keep their own surface kinds,
and the lamp of a scene and its glass and brushed metal reach the shaders.
Modified 2026-12-23 by qxp1X, unofficial Linux work: the view block has all the fields of the Mac's,
and features switch parts of the shaders on when they compile. Film averages several subframes
of a frame in linear light, with a pose for each, and finishes them with the Mac's film curve.
An aperture moves the eye of each subframe across a lens, which blurs everything off the focal plane.
Smoke is blended from back to front over the solids of each view.
Film can be read back with 16 bits per channel for 10-bit movies, also as Rec.2020 PQ for HDR.

Draws the same passes as the Mac: a sun shadow map with caster slopes, an
optional half-size mirror view, the multisampled camera view and a final
per-pixel pass that runs the shot's POST hook. Geometry is rebuilt per frame.
"""
from contextlib import ExitStack
from hashlib import sha256
from itertools import product, repeat
from pathlib import Path
import re
from threading import Lock

import moderngl as gl
import numpy as np

from studio.flatten import flatten
from .scene import Camera, Scene, unit, vector, view_matrix

SOURCE = Path(__file__).resolve().parents[2] / "core.glsl"
PROGRAMS = {"caster": ("caster.vert", "caster.frag"), "sky": ("screen.vert", "sky.frag"),
            "surface": ("surface.vert", "surface.frag"), "integrate": ("screen.vert", "integrate.frag"),
            "post": ("screen.vert", "post.frag"), "layer": ("surface.vert", "layer.frag")}
SAMPLERS = {"shadowMap": 0, "slopeMap": 1, "mirrorMap": 2, "coreImage": 3, "solidImage": 4, "solidDepth": 5,
            "layerFront": 6, "lastLayer": 7, "layerDepth": (8, 9, 10), "layerImage": (11, 12, 13)}
VERTEX = "3f 3f 3f 3f 1f 1f 1f"
ATTRIBUTES = ("point", "normal", "albedo", "finish", "reflection", "emission", "tag")
LOCAL = " 3f", ("local",)  # only for a hook that reads in.local
PUFF = 24  # corners of one puff of smoke, an octahedron from studio.environment
OPTICS = " 1f", ("optics",)  # only with the glass switch, always last
VIEW_ROWS = 22  # CoreView in vec4 rows: three matrices, then ten values


def sections(source):
    """Split core.glsl into named sections. Returns {name: text}."""
    if isinstance(source, bytes):
        source = source.decode()
    parts, name, lines = {}, None, []
    for line in source.splitlines():
        match = re.match(r"^//// (\S+)\s*$", line)
        if match:
            if name:
                parts[name] = "\n".join(lines) + "\n"
            name, lines = match.group(1), []
        elif name:
            lines.append(line)
    if name:
        parts[name] = "\n".join(lines) + "\n"
    missing = {"prelude", "fragment"} | {s for pair in PROGRAMS.values() for s in pair}
    missing -= set(parts)
    if missing:
        raise ValueError(f"Core shader source is missing sections: {sorted(missing)}")
    return parts


def switches(source):
    """Names that `#if ASHEN_NAME` lines in a shader test, in lower case."""
    tests = re.findall(r"^[ \t]*#[ \t]*(?:el)?if\b.*", source, re.M)
    return sorted({name.lower() for line in tests for name in re.findall(r"\bASHEN_(\w+)", line)})


def stage_source(parts, stage, features=None):
    """Join the text of a stage and define its feature switches right below #version."""
    text = parts["prelude"]
    if stage.endswith(".frag"):
        text += parts["fragment"]
    text += parts[stage]
    if features:
        defines = "".join(f"\n#define ASHEN_{name.upper()} {value}" for name, value in sorted(features.items()))
        text = re.sub(r"^#version.*", lambda line: line[0] + defines, text, count=1, flags=re.M)
    return text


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


def _set(program, name, value):
    # The GLSL compiler drops uniforms that a shot's hooks leave unused.
    member = program.get(name, None)
    if member is not None:
        member.value = value


def _sun_matrix(positions, direction):
    if positions is None:
        return np.eye(4)
    low, high = positions.min(axis=0), positions.max(axis=0)
    centre = (low + high) / 2
    span = max(float(np.linalg.norm(high - low)), 1.0)
    view = view_matrix(centre + direction * (span + 1), centre)
    corners = np.array(list(product(*zip(low, high))))
    light_space = corners @ view[:3, :3].T + view[:3, 3]
    lower, upper = light_space.min(0), light_space.max(0)
    pad = max(.12, span * .025)
    lower -= pad
    upper += pad
    proj = np.eye(4)
    proj[0, 0], proj[1, 1], proj[2, 2] = np.array([2., 2., -2.]) / (upper - lower)
    proj[:3, 3] = -(upper + lower) / (upper - lower) * np.array([1, 1, -1])
    return proj @ view


def _pixel_offsets(total):
    """Where each subframe looks inside its pixel, the Mac's fixed pattern in [-.5, .5]."""
    if total == 1:
        return np.zeros((1, 2))
    if total == 4:
        return np.array([(-.375, -.125), (.125, -.375), (-.125, .375), (.375, .125)])
    # Stratify each axis. Scramble both relative to time so motion along
    # a horizontal or vertical edge cannot cancel the pixel jitter.
    rank = np.arange(total)
    order = lambda step: np.argsort(np.argsort((rank * step) % 1))
    return (np.column_stack((order(.754877666), order(.569840291))) + .5) / total - .5


def _pupil(total, diameter):
    """Where each subframe looks through a lens, in metres. Opposite pairs, evenly spread over the disk."""
    at = np.arange(total)
    radius = diameter / 2 * np.sqrt((at // 2 + .5) / ((total + 1) // 2))
    angle = at // 2 * 2.3999632297 + at % 2 * np.pi
    return radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))


def _lamp_points(total):
    """Where each subframe looks from a lamp of radius 1, and the radius of the part that it stands for.

    The points fill a ball so that it looks like an evenly lit disk from every side.
    """
    part = min(1, 1.4 / np.sqrt(total))
    half = (total + 1) // 2
    at = np.arange(half)
    reach = np.linspace(0, 1, 1025)
    share = 2 / np.pi * (np.arcsin(reach) - reach * np.sqrt(1 - reach**2))
    radius = np.interp((at * .45 + .5 / half) % 1, share, reach)
    up, angle = 1 - (at + .5) / half, 2 * np.pi * (at * .64 + .5)
    out = np.sqrt(1 - up**2)
    points = radius[:, None] * np.column_stack((np.cos(angle) * out, np.sin(angle) * out, up))
    # Blurred by the parts around them, the points spread the light as widely as the whole lamp.
    points = np.stack((points, -points), axis=1).reshape(-1, 3)[:total] * np.sqrt(1 - part**2)
    # Mix the order, or the shadow would lean with the shutter and the lens.
    return points[(_scattered(total, .86) + round(total * .72)) % total], part


def _scattered(total, share=.382):
    """An order for the lens positions that keeps the lens from opening in step with the shutter."""
    stride = next((n for n in range(max(1, round(total * share)), total) if np.gcd(n, total) == 1), 1)
    return np.arange(total) * stride % total


def capabilities():
    """Query the same OpenGL context used for rendering without allocating targets."""
    context = gl.create_standalone_context(require=410)
    try:
        return dict(device=context.info["GL_RENDERER"], backend="OpenGL",
                    samples=[n for n in (1, 2, 4) if n == 1 or n <= context.max_samples])
    finally:
        context.release()


class Renderer:
    """Offscreen OpenGL renderer. A render returns a top-down RGB8 NumPy array, or RGB16 with depth=16.

    features maps switch names to whole numbers. {"name": 1} compiles the shaders
    with ASHEN_NAME as 1. Switches left out are 0, the picture without the feature.
    values maps option names to numbers. A shader reads {"name": .5} from a uniform
    called ashen_name, and Python from self.values.

    {"quality": 1} is film. It reads the values subframes (1 to 32), exposure (-6 to 6 stops),
    aperture (0 to 150 mm) and focus (metres). Without focus it uses scene.focus_m, then the camera target.
    Only film can use depth=16, because without it the scene itself is drawn in 8 bits.
    {"hdr": 1} needs both and returns Rec.2020 PQ instead of display colour.
    """

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None, features=None,
                 values=None, depth=8):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        self._size = (width, height)
        self._samples = samples
        self._lock = Lock()
        self._resources = ExitStack()
        self._cameras, self._mirrors, self._behind, self._layers = {}, {}, {}, []
        if source is None:
            source = SOURCE.read_bytes()
        self.shader_sha256 = sha256(source.encode() if isinstance(source, str) else source).hexdigest()
        self._parts = sections(source)
        known = switches("".join(self._parts.values()))
        self.features = {**dict.fromkeys(known, 0), **(features or {})}
        for name, value in self.features.items():
            if type(value) is not int or value < 0:
                raise ValueError(f"Set feature {name} to a whole number from 0")
            if value and name not in known:
                raise ValueError(f"No #if in this shader tests ASHEN_{name.upper()}")
        self.values = dict(values or {})
        if not all(np.isfinite(value) for value in self.values.values()):
            raise ValueError("Option values must be finite numbers")
        film = bool(self.features.get("quality"))
        self._subframes, stops = self.values.get("subframes", 1), self.values.get("exposure", 0)
        if type(self._subframes) is not int or not 1 <= self._subframes <= 32 or not -6 <= stops <= 6:
            raise ValueError("Use 1 to 32 subframes and exposure from -6 to 6")
        if not film and (self._subframes > 1 or stops):
            raise ValueError("Subframes and exposure need the film feature, {'quality': 1}")
        if depth not in (8, 16) or (depth == 16 and not film):
            raise ValueError("Use a depth of 8 bits, or 16 with the film feature, {'quality': 1}")
        if self.features.get("hdr") and depth != 16:
            raise ValueError("HDR needs a depth of 16 bits")
        aperture, self._focus = self.values.get("aperture", 0), self.values.get("focus")
        if not 0 <= aperture <= 150 or (aperture and self._subframes < 2):
            raise ValueError("Use a lens opening from 0 to 150 mm, and at least 2 subframes to open it")
        if self._focus is not None and not (aperture and .001 <= self._focus <= 10000):
            raise ValueError("Lens focus needs a positive aperture and a distance from 0.001 to 10000 metres")
        self._lens = _pupil(self._subframes, aperture * .001) if aperture else None
        self._soft = _lamp_points(self._subframes) if self.features.get("area_light") == 2 else None
        if self._soft and not film:
            raise ValueError("Soft lamp shadows need the film feature, {'quality': 1}")
        self._exposure = 2.0 ** stops
        self._offsets = _pixel_offsets(self._subframes)
        try:
            self.ctx = self._keep(gl.create_standalone_context(require=410))
            ctx = self.ctx
            limit = ctx.info["GL_MAX_TEXTURE_SIZE"]
            if max(width, height, shadow_size) > limit:
                raise ValueError(f"This OpenGL device allows targets up to {limit} pixels")
            if samples > 1 and samples > ctx.max_samples:
                raise ValueError(f"This OpenGL device allows at most {ctx.max_samples} samples")
            self._compiled = {}
            self.programs = {name: self._program(name) for name in PROGRAMS}
            self._local = self.programs["surface"].get("local", None) is not None
            self.view_buffer = self._keep(ctx.buffer(reserve=VIEW_ROWS * 16))
            self.empty = self._keep(ctx.vertex_array(self.programs["sky"], []))
            self.post_vao = self._keep(ctx.vertex_array(self.programs["post"], []))
            # Shadow depth plus the caster slope of the winning triangle.
            self.shadow = self._keep(ctx.depth_texture((shadow_size, shadow_size)))
            self.shadow.compare_func = ""
            self.shadow.filter = gl.NEAREST, gl.NEAREST
            self.slopes = self._keep(ctx.texture((shadow_size, shadow_size), 2, dtype="f2"))
            self.slopes.filter = gl.NEAREST, gl.NEAREST
            self.shadow_target = self._keep(ctx.framebuffer([self.slopes], self.shadow))
            if self._soft:
                # Six views from the lamp, three beside each other and two above each other.
                side = min(shadow_size // 2, limit // 3)
                self.lamp_map = self._keep(ctx.depth_texture((3 * side, 2 * side)))
                self.lamp_map.compare_func = ""
                self.lamp_map.filter = gl.NEAREST, gl.NEAREST
                self.lamp_target = self._keep(ctx.framebuffer([], self.lamp_map))
            self._kind = "f2" if film else "f1"
            self.color, self.camera_target, self.resolved = self._camera(self._kind)
            self.mean = None
            if self._subframes > 1:
                self.mean = self._keep(ctx.texture((width, height), 4, dtype="f4"))
                self.mean.filter = gl.NEAREST, gl.NEAREST
                self.mean_target = self._keep(ctx.framebuffer([self.mean]))
                self.mean_vao = self._keep(ctx.vertex_array(self.programs["integrate"], []))
            self._packed = ("f1", np.uint8) if depth == 8 else ("nu2", np.uint16)
            packed = self._keep(ctx.renderbuffer((width, height), 4, dtype=self._packed[0]))
            self.output = self._keep(ctx.framebuffer([packed]))
            self.dummy = self._keep(ctx.texture((1, 1), 4, bytes(4)))
        except BaseException:
            self._resources.close()
            raise
        info = ctx.info
        self._device = dict(backend="OpenGL", name=info["GL_RENDERER"], samples=samples, shadow_size=shadow_size,
                            features=dict(self.features), values=dict(self.values),
                            **{k: info[k] for k in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION",
                                                    "GL_MAX_TEXTURE_SIZE", "GL_MAX_SAMPLES")})

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

    def _program(self, name, **changes):
        """Compile a program once per set of switches. changes replace this renderer's own."""
        features = {**self.features, **changes}
        key = name, *sorted(features.items())
        if key not in self._compiled:
            stages = PROGRAMS[name]
            texts = [stage_source(self._parts, stage, features) for stage in stages]
            try:
                program = self._keep(self.ctx.program(vertex_shader=texts[0], fragment_shader=texts[1]))
            except gl.Error as exc:
                failed = int("FRAGMENT" in str(exc).upper())
                raise RuntimeError(_explain(exc, texts[failed], stages[failed])) from None
            if program.get("CoreView", None) is not None:
                program["CoreView"].binding = 0
            for sampler, slot in SAMPLERS.items():
                _set(program, sampler, slot)
            for option, value in self.values.items():
                _set(program, "ashen_" + option, value)
            self._compiled[key] = program
        return self._compiled[key]

    @property
    def width(self):
        return self._size[0]

    @property
    def height(self):
        return self._size[1]

    @property
    def device(self):
        return self._device.copy()

    def close(self):
        with self._lock:
            self._resources.close()
            self.ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _camera(self, kind):
        """Camera colour, resolved to a texture that the final pass reads. Made once for each kind of number."""
        if kind not in self._cameras:
            ctx, samples = self.ctx, self._samples
            color = self._keep(ctx.texture(self._size, 4, dtype=kind))
            color.filter = gl.NEAREST, gl.NEAREST
            depth = self._keep(ctx.depth_renderbuffer(self._size, samples=0 if samples == 1 else samples))
            if samples == 1:
                target, resolved = self._keep(ctx.framebuffer([color], depth)), None
            else:
                msaa = self._keep(ctx.renderbuffer(self._size, 4, samples=samples, dtype=kind))
                target = self._keep(ctx.framebuffer([msaa], depth))
                resolved = self._keep(ctx.framebuffer([color]))
            self._cameras[kind] = color, target, resolved
        return self._cameras[kind]

    def _mirror_target(self, kind):
        if kind not in self._mirrors:
            # Several subframes settle the jagged edges of a reflection, so it can have every pixel.
            shrink = 1 if self._subframes > 1 else 2
            size = (max(1, self.width // shrink), max(1, self.height // shrink))
            texture = self._keep(self.ctx.texture(size, 4, dtype=kind))
            texture.repeat_x = texture.repeat_y = False
            depth = self._keep(self.ctx.depth_renderbuffer(size))
            self._mirrors[kind] = texture, self._keep(self.ctx.framebuffer([texture], depth))
        return self._mirrors[kind]

    def _solid_target(self, kind):
        """The camera view without glass, which refraction bends."""
        if kind not in self._behind:
            color = self._keep(self.ctx.texture(self._size, 4, dtype=kind))
            color.repeat_x = color.repeat_y = False
            depth = self._depth_picture()
            self._behind[kind] = color, depth, self._keep(self.ctx.framebuffer([color], depth))
        return self._behind[kind]

    def _depth_picture(self):
        depth = self._keep(self.ctx.depth_texture(self._size))
        depth.compare_func = ""
        depth.filter = gl.NEAREST, gl.NEAREST
        depth.repeat_x = depth.repeat_y = False
        return depth

    def _peel(self, layers):
        """Draw the surfaces of glass one behind the other: the nearest, then three more."""
        ctx = self.ctx
        if not self._layers:
            for index in range(4):
                depth = self._depth_picture()
                # Normal, colour and thickness. The camera view shades the nearest surface itself.
                image = self._keep(ctx.texture(self._size, 4, dtype="nu2")) if index else None
                self._layers.append((depth, image, self._keep(ctx.framebuffer([image] if index else [], depth))))
        ctx.enable_only(gl.DEPTH_TEST)
        for index, (depth, _, target) in enumerate(self._layers):
            target.use()
            target.clear(depth=1)
            _set(layers.program, "layerIndex", index)
            if index:
                self._layers[index-1][0].use(SAMPLERS["lastLayer"])
            layers.render()

    def _idle(self, scene):
        """Switches that nothing in this scene uses. With them off it draws exactly as without the feature."""
        used = {"figures": any(hasattr(item.mesh, "surface") for item in scene.objects),
                "area_light": getattr(scene, "area_radius", 0) > 0,
                "glass": any(getattr(item.material, "transmission", 0) or getattr(item.material, "brush", 0)
                             for item in scene.objects)}
        return {name: 0 for name in self.features if not used.get(name, True)}

    def _lamp(self, scene):
        """Centre and radius of the area light in metres. A zero radius keeps the sun."""
        lamp = *getattr(scene, "area_position", (0, 0, 0)), getattr(scene, "area_radius", 0)
        if not self.features.get("area_light") or lamp[3] <= 0:
            return 0, 0, 0, 0
        if not np.isfinite(lamp).all():
            raise ValueError("area_position and area_radius must be finite")
        return lamp

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        """Draw one frozen pose. Film repeats it for every subframe."""
        return self._expose(repeat((scene, camera)), scene.surface_time, shadows, frozen=True)

    def still(self, scene, camera, *, shadows=True):
        """The shared Studio loop collects each frame with a call, as on Metal."""
        rgb = self.render(scene, camera, shadows=shadows)
        return lambda: rgb

    def submit(self, poses, frame_time, *, shadows=True):
        """Draw a frame from one (scene, camera) per subframe, posed at its own time in the shutter."""
        rgb = self._expose(iter(poses), frame_time, shadows)
        return lambda: rgb

    def _expose(self, poses, frame_time, shadows, frozen=False):
        with self._lock, ExitStack() as pose:
            if self.ctx is None:
                raise RuntimeError("Renderer has been closed")
            held = surface = smoke = glass = caster = None
            columns = dict(figures=bool(self.features.get("figures")), optics=bool(self.features.get("glass")))
            # A frozen pose visits the lens in the Mac's order. A moving one must not start at its centre
            # and end at its rim, or the blur leans toward the end of the motion.
            order = range(self._subframes) if frozen else _scattered(self._subframes)
            for index in range(self._subframes):
                scene, camera = next(poses)
                # Studio marks geometry that stays put for the whole shot with a token.
                token = frozen or getattr(scene, "_static_token", None)
                # The lamp may still move or go out, and that can change the program.
                idle = self._idle(scene)
                stamp = token, *scene.sun.direction, *idle
                fresh = not token or stamp != held
                if fresh:
                    pose.close()  # Free the last pose first. Large scenes fill the memory otherwise.
                    vertices, casters = flatten(scene, shadows, self._local, **columns)
                    light = _sun_matrix(casters, unit(scene.sun.direction, "sun direction"))
                    vertices, panes = self._part(vertices, idle)
                main, mirrored = self._views(scene, camera, light, casters is not None, index, frame_time,
                                             None if self._lens is None else self._lens[order[index]])
                if fresh:
                    # Solids do not refract. Level 2 is for the glass itself and smoke around it.
                    level = {"glass": 1} if self.features.get("glass") == 2 else {}
                    self.programs["surface"] = self._program("surface", **{**level, **idle})
                    soft = self._soft and "area_light" not in idle
                    surface, caster = self._place(vertices, casters, main, pose, not soft)
                    smoke = self._puffs(scene, pose, columns, idle)
                    glass = self._panes(panes, pose, idle)
                    held = stamp
                if soft:
                    self._look_from_lamp(caster, self._lamp(scene), index)
                self._draw(surface, smoke, glass, main, mirrored)
                if self.mean is not None:
                    self._integrate(index)
            return self._finish(main, frame_time)

    def _views(self, scene, camera, light, shaded, index, frame_time, pupil=None):
        """Pack one subframe's view block for the camera, and for its mirror image if there is water."""
        if not np.isfinite([scene.ambient, scene.fog]).all() or min(scene.ambient, scene.fog) < 0:
            raise ValueError("ambient and fog must be finite and nonnegative")
        horizon = vector(scene.horizon, "horizon")
        zenith = vector(scene.zenith, "zenith")
        direction = unit(scene.sun.direction, "sun direction")
        color = vector(scene.sun.color, "sun color")
        vp = camera.matrix(self.width / self.height)
        eye = vector(camera.eye, "eye")
        reflection = scene.reflection_z is not None
        plane = float(scene.reflection_z) if reflection else 0.0
        if not np.isfinite([plane, scene.surface_time]).all():
            raise ValueError("reflection_z and surface_time must be finite")
        if pupil is not None:
            # Off-axis thin lens. Translate the pupil and counter-shift the projection
            # so all rays agree on the chosen focal plane.
            distance = (self._focus or getattr(scene, "focus_m", None)
                        or np.linalg.norm(vector(camera.target, "target") - eye))
            focal = np.linalg.norm(vp[:2, :3], axis=1)
            delta = (pupil / focal) @ vp[:2, :3]
            eye = eye + delta
            vp[:, 3] -= vp[:, :3] @ delta
            vp[:2] += np.outer(pupil * focal / distance, vp[3])
        jitter = 2 * self._offsets[index] / self._size
        if self._subframes > 1:
            vp[:2] -= np.outer(jitter, vp[3])

        def view(matrix, position, mirror_mode):
            # Same layout as CoreView in Core.metal and core.glsl, column-major matrices.
            values = np.empty((VIEW_ROWS, 4), "f4")
            values[:4] = matrix.T
            values[4:8] = np.linalg.inv(matrix).T
            values[8:12] = light.T
            values[12:] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (self.width, self.height, shaded, mirror_mode),
                (getattr(scene, "clouds", 0), getattr(scene, "stars", 0), 0, self._exposure),
                (*jitter, index, self._subframes),
                (0, 0, frame_time, 0),
                self._lamp(scene),
            ]
            return values

        main = view(vp, eye, int(reflection))
        if not reflection:
            return main, None
        flip = np.diag([1., 1., -1., 1.])
        flip[2, 3] = 2 * plane
        mirrored_eye = eye.copy()
        mirrored_eye[2] = 2 * plane - eye[2]
        return main, view(vp @ flip, mirrored_eye, -1)

    def _layout(self):
        """Format and names of the columns that flatten() returns for this renderer."""
        layout, names = (VERTEX+LOCAL[0], ATTRIBUTES+LOCAL[1]) if self._local else (VERTEX, ATTRIBUTES)
        if self.features.get("glass"):
            layout, names = layout+OPTICS[0], names+OPTICS[1]
        return layout, names

    def _place(self, vertices, casters, main, pose, sun):
        """Upload a pose and draw its shadow map. pose releases the buffers. Returns the surface and casters or None."""
        ctx, programs = self.ctx, self.programs

        def own(obj):
            pose.callback(obj.release)
            return obj

        self.view_buffer.bind_to_uniform_block(0)
        self.view_buffer.write(main.tobytes())
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        self.shadow_target.use()
        self.shadow_target.clear(0, 0, 0, 0, depth=1)
        surface = caster = None
        if casters is not None:
            buffer = own(ctx.buffer(casters.tobytes()))
            caster = own(ctx.vertex_array(programs["caster"], [(buffer, "3f", "point")]))
            if sun:
                _set(programs["caster"], "lampBody", (0, 0, 0, 0))
                caster.render()
        if len(vertices):
            buffer = own(ctx.buffer(vertices.tobytes()))
            # GLSL can optimise out any input unused by the shot (e.g. tag
            # without a SURFACE hook). Keep its slot in the packed stride.
            layout, names = self._layout()
            surface = own(ctx.vertex_array(programs["surface"], [(buffer, layout, *names)],
                                           skip_errors=True))
        self.shade = self.shadow
        return surface, caster

    def _look_from_lamp(self, caster, lamp, index):
        """Draw what a point of the lamp sees in six directions. Its shadows belong to one subframe."""
        points, part = self._soft
        point, near = np.array(lamp[:3]) + points[index] * lamp[3], max(.002, .05 * lamp[3])
        target = self.lamp_target
        target.viewport = 0, 0, *target.size
        target.use()
        target.clear(depth=1)
        if caster is not None:
            side = target.size[1] // 2
            self.ctx.enable_only(gl.DEPTH_TEST)
            _set(caster.program, "lampBody", (*lamp[:3], 1.01 * lamp[3]))
            for face in range(6):
                axis, sign = face % 3, 1 - face // 3 * 2
                matrix = np.zeros((4, 4))
                matrix[0, (axis + 1) % 3] = matrix[1, (axis + 2) % 3] = 1
                matrix[2, axis] = matrix[3, axis] = sign
                matrix[:, 3] = -matrix[:, :3] @ point
                matrix[2, 3] -= 2 * near  # nothing is too far away
                self.view_buffer.write(matrix.T.astype("f4").tobytes(), offset=128)
                target.viewport = axis * side, face // 3 * side, side, side
                caster.render()
        for program in self._compiled.values():
            _set(program, "lampPoint", (*point, part * lamp[3]))
            _set(program, "lampNear", near)
        self.shade = self.lamp_map

    def _part(self, vertices, idle):
        """Split rows into solids and glass that refracts. The glass is None without any."""
        if self.features.get("glass") != 2 or "glass" in idle or not len(vertices):
            return vertices, None
        packed = vertices[:, -1]
        clear = np.where(packed < 0, -1-packed, packed).astype(np.int64) & 255 > 0
        return (vertices[~clear], vertices[clear]) if clear.any() else (vertices, None)

    def _panes(self, vertices, pose, idle):
        """Upload glass that refracts. Returns it as drawn in the camera view, in a mirror and as layers, or None."""
        if vertices is None:
            return None
        buffer = self.ctx.buffer(vertices.tobytes())
        pose.callback(buffer.release)
        layout, names = self._layout()
        views = []
        # Level 3 also smooths what is seen in the glass, sample by sample. Subframes do that for less.
        # A mirror image has no layers of its own. Its glass has the colour of the sky.
        for name, level in (("surface", 3 if self._subframes == 1 else 2), ("surface", 1), ("layer", 2)):
            program = self._program(name, **{**idle, "glass": level})
            views.append(self.ctx.vertex_array(program, [(buffer, layout, *names)], skip_errors=True))
            pose.callback(views[-1].release)
        return views

    def _puffs(self, scene, pose, columns, idle):
        """Upload the puffs of all smoke in a pose. Returns their triangles, draw order and centres, or None."""
        if not self.features.get("smoke"):
            return None
        vertices, _ = flatten(scene, False, self._local, **columns, smoke=True)
        if not len(vertices):
            return None
        buffer, index = self.ctx.buffer(vertices.tobytes()), self.ctx.buffer(reserve=4 * len(vertices))
        layout, names = self._layout()
        # Level 2 is the surface program with the look of a puff, so MOVE and SURFACE hooks reach smoke too.
        program = self._program("surface", **{**idle, "smoke": 2})
        puffs = self.ctx.vertex_array(program, [(buffer, layout, *names)], index, skip_errors=True)
        for resource in (buffer, index, puffs):
            pose.callback(resource.release)
        return puffs, index, vertices[:, :3].reshape(-1, PUFF, 3).mean(axis=1)

    def _blend(self, smoke, target, size, values, side=0):
        """Blend puffs over the solids of a view, the farthest first. The order of objects does not matter.

        With glass that refracts, side 1 draws the smoke that is not in front of it, and side 2 the rest.
        """
        ctx = self.ctx
        puffs, index, centres = smoke
        depth = centres @ values[:3, 3] + values[3, 3]
        _set(puffs.program, "targetSize", size)
        _set(puffs.program, "smokeSide", side)
        index.write((np.argsort(-depth, kind="stable")[:, None] * PUFF + np.arange(PUFF)).astype("u4").tobytes())
        ctx.enable(gl.DEPTH_TEST | gl.BLEND | gl.CULL_FACE)
        # A puff counts once per pixel, by its near side. A mirror image turns the corners around.
        ctx.front_face = "cw" if values[17, 3] < 0 else "ccw"
        ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA
        target.depth_mask = False
        puffs.render()
        target.depth_mask = True
        ctx.disable(gl.BLEND | gl.CULL_FACE)

    def _draw(self, surface, smoke, glass, main, mirrored):
        """Draw one subframe into self.color, after the mirror view it may reflect."""
        ctx, programs = self.ctx, self.programs
        # Hundreds of puffs that each add a hundredth of their colour need more than 8 bits. Frames
        # without smoke keep the target they always had.
        kind = "f2" if smoke else self._kind
        self.color, self.camera_target, self.resolved = self._camera(kind)
        self.shade.use(0)
        self.slopes.use(1)

        def draw_view(target, size, values, mirror):
            target.use()
            target.clear(0, 0, 0, 1, depth=1)
            self.view_buffer.write(values.tobytes())
            for name in ("sky", "surface"):
                _set(programs[name], "targetSize", size)
            ctx.disable(gl.DEPTH_TEST)
            self.empty.render(vertices=3)
            mirror.use(2)
            if surface is not None:
                ctx.enable(gl.DEPTH_TEST)
                surface.render()
            if glass and target is self.camera_target:
                refract(target, size, values)
                return
            if glass:
                ctx.enable(gl.DEPTH_TEST)
                _set(glass[1].program, "targetSize", size)
                glass[1].render()
            if smoke:
                self._blend(smoke, target, size, values)

        def refract(target, size, values):
            """Copy the view so far with the smoke behind the glass, then draw the glass that bends it."""
            if smoke:
                self._layers[0][0].use(SAMPLERS["layerFront"])
                self._blend(smoke, target, size, values, 1)
            color, depth, copy = self._solid_target(kind)
            ctx.copy_framebuffer(copy, target)
            target.use()
            color.use(SAMPLERS["solidImage"])
            depth.use(SAMPLERS["solidDepth"])
            for (layer, image, _), *slots in zip(self._layers[1:], SAMPLERS["layerDepth"], SAMPLERS["layerImage"]):
                layer.use(slots[0])
                image.use(slots[1])
            ctx.enable(gl.DEPTH_TEST)
            _set(glass[0].program, "targetSize", size)
            glass[0].render()
            if smoke:
                self._blend(smoke, target, size, values, 2)

        reflection = self.dummy
        if mirrored is not None:
            reflection, target = self._mirror_target(kind)
            draw_view(target, reflection.size, mirrored, self.dummy)
        if glass:
            self.view_buffer.write(main.tobytes())
            self._peel(glass[2])
        draw_view(self.camera_target, self._size, main, reflection)
        if self.resolved is not None:
            ctx.copy_framebuffer(self.resolved, self.camera_target)

    def _integrate(self, index):
        """Add self.color to the mean of the frame. No history is shared across frames."""
        ctx = self.ctx
        self.mean_target.use()
        if index == 0:
            self.mean_target.clear(0, 0, 0, 0)
        ctx.disable(gl.DEPTH_TEST)
        ctx.enable(gl.BLEND)
        ctx.blend_func = gl.ONE, gl.ONE
        self.color.use(3)
        self.mean_vao.render(vertices=3)
        ctx.disable(gl.BLEND)

    def _finish(self, main, frame_time):
        """Run the final pass once, at the nominal time of the frame, and read the picture back."""
        main[16, 3] = frame_time
        self.view_buffer.write(main.tobytes())
        self.ctx.disable(gl.DEPTH_TEST)
        self.output.use()
        (self.color if self.mean is None else self.mean).use(3)
        self.post_vao.render(vertices=3)
        kind, number = self._packed
        raw = self.output.read(components=3, alignment=1, dtype=kind)
        return np.frombuffer(raw, number).reshape(self.height, self.width, 3)[::-1].copy()
