"""Headless OpenGL port of the Ashen Core Metal renderer (mac/ashen_core/renderer.py).

Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
Draws the same passes as the Mac: a sun shadow map with caster slopes, an
optional half-size mirror view, the multisampled camera view and a final
per-pixel pass that runs the shot's POST hook. Geometry is rebuilt per frame.

Film settings (subframes, shutter, lens, bloom, detail, exposure) work in linear
light like the Metal renderer. Metal traces rays for lighting="reflections" and
"gi". OpenGL has no ray tracing here, so those modes use screen-space passes
instead: ambient occlusion, reflections of what is on screen and, for "gi", one
diffuse bounce. Standard settings draw exactly what they always drew.
"""
from contextlib import ExitStack
from hashlib import sha256
from itertools import product
from pathlib import Path
import re
from threading import RLock

import moderngl as gl
import numpy as np

from studio.flatten import flatten
from .scene import Camera, Scene, unit, vector, view_matrix

SOURCE = Path(__file__).resolve().parents[2] / "core.glsl"
PROGRAMS = {"caster": ("caster.vert", "caster.frag"), "sky": ("screen.vert", "sky.frag"),
            "surface": ("surface.vert", "surface.frag"), "post": ("screen.vert", "post.frag")}
FILM = {"integrate": ("screen.vert", "integrate.frag"), "highlights": ("screen.vert", "highlights.frag")}
SCREEN = {"light": ("screen.vert", "light.frag"), "ao": ("screen.vert", "ao.frag"), "ssr": ("screen.vert", "ssr.frag"),
          "gi": ("screen.vert", "gi.frag"), "compose": ("screen.vert", "compose.frag")}
TRACED = {"ssr.frag", "gi.frag"}  # these also take the shared "trace" section
VIEW_VECTORS = 71
VERTEX = "3f 3f 3f 3f 1f 1f 1f 1f"
ATTRIBUTES = ("point", "normal", "albedo", "finish", "reflection", "emission", "tag", "optics")
LOCAL = " 3f", ("local",)  # only for a hook that reads in.local


def sections(source, kind=()):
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
    if "screen" in kind:
        missing |= {"trace"} | {s for pair in SCREEN.values() for s in pair}
    if "film" in kind:
        missing |= {s for pair in FILM.values() for s in pair}
    missing -= set(parts)
    if missing:
        raise ValueError(f"Core shader source is missing sections: {sorted(missing)}")
    return parts


def stage_source(parts, stage, defines=None):
    text = parts["prelude"]
    if defines:
        # Defines must follow the version line, which opens the prelude.
        head, _, rest = text.partition("#version 410 core\n")
        text = head + "#version 410 core\n" + "".join(f"#define {k} {int(v)}\n" for k, v in defines.items()) + rest
    if stage.endswith(".frag"):
        text += parts["fragment"]
    if stage in TRACED:
        text += parts["trace"]
    return text + parts[stage]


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


def capabilities():
    """Query the same OpenGL context used for rendering without allocating targets."""
    context = gl.create_standalone_context(require=410)
    try:
        return dict(device=context.info["GL_RENDERER"], backend="OpenGL",
                    samples=[n for n in (1, 2, 4) if n == 1 or n <= context.max_samples])
    finally:
        context.release()


class Renderer:
    """Offscreen OpenGL renderer. A render returns a top-down RGB8 NumPy array."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *, source=None,
                 lighting="raster", gi_samples=8, scale="native", hdr=False, exposure=0,
                 subframes=1, aperture=0, focus=None, bloom=None, detail=0):
        if not all(isinstance(n, int) and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        if not isinstance(samples, int) or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        if lighting not in ("raster", "reflections", "gi"):
            raise ValueError("Use lighting raster, reflections or gi")
        if scale != "native":
            raise ValueError("MetalFX scaling needs Metal. Use scale=native on Linux")
        if hdr:
            raise ValueError("The OpenGL backend exports SDR only. Use codec h264 or prores")
        if type(gi_samples) != int or not 1 <= gi_samples <= 64 or not -6 <= exposure <= 6:
            raise ValueError("Use 1 to 64 diffuse samples and exposure from -6 to 6")
        if type(subframes) != int or not 1 <= subframes <= 32 or not 0 <= aperture <= 150:
            raise ValueError("Use 1–32 subframes and a lens opening from 0 to 150 mm")
        if (aperture and subframes < 2) or (focus is not None and (not aperture or not .001 <= focus <= 10000)):
            raise ValueError("Lens focus requires a positive aperture and multiple subframes")
        if not 0 <= detail <= 1 or (bloom is not None and not 0 <= bloom <= 1):
            raise ValueError("Bloom and detail must be in [0,1]")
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
        self._bloom, self._detail = bloom or 0, detail
        self._film = subframes > 1 or bloom is not None or detail > 0
        self._linear = self._film or exposure != 0 or bool(self._screen)
        self._lock = RLock()
        self._resources = ExitStack()
        self._mirror = None
        self._uploads = ExitStack()
        self._resources.callback(self._uploads.close)
        self._geometry_key = self._packed = self._loaded = self._surface = None
        if source is None:
            source = SOURCE.read_bytes()
        self.shader_sha256 = sha256(source.encode() if isinstance(source, str) else source).hexdigest()
        defines = dict(ASHEN_LINEAR=self._linear, ASHEN_FILM=self._film, ASHEN_SCREEN=bool(self._screen))
        programs = dict(PROGRAMS)
        if self._linear:
            programs.update(FILM)
        if self._screen:
            programs.update(SCREEN)
        kind = (("film",) if self._linear else ()) + (("screen",) if self._screen else ())
        scene_dtype = "f2" if self._linear else "f1"
        try:
            self.ctx = self._keep(gl.create_standalone_context(require=410))
            ctx = self.ctx
            limit = ctx.info["GL_MAX_TEXTURE_SIZE"]
            if max(width, height, shadow_size) > limit:
                raise ValueError(f"This OpenGL device allows targets up to {limit} pixels")
            if self._samples > 1 and self._samples > ctx.max_samples:
                raise ValueError(f"This OpenGL device allows at most {ctx.max_samples} samples")
            parts = sections(source, kind)
            self.programs = {}
            for name, (vertex, fragment) in programs.items():
                texts = stage_source(parts, vertex, defines), stage_source(parts, fragment, defines)
                try:
                    program = ctx.program(vertex_shader=texts[0], fragment_shader=texts[1])
                except gl.Error as exc:
                    stage = fragment if "FRAGMENT" in str(exc).upper() else vertex
                    raise RuntimeError(_explain(exc, texts[1] if stage == fragment else texts[0], stage)) from None
                self.programs[name] = self._keep(program)
                if program.get("CoreView", None) is not None:
                    program["CoreView"].binding = 0
            self._local = self.programs["surface"].get("local", None) is not None
            self.view_buffer = self._keep(ctx.buffer(reserve=VIEW_VECTORS * 16))
            self.empty = self._keep(ctx.vertex_array(self.programs["sky"], []))
            self.vaos = {name: self._keep(ctx.vertex_array(self.programs[name], []))
                         for name in self.programs if name not in ("caster", "surface", "sky")}
            self.post_vao = self.vaos["post"]
            surface = self.programs["surface"]
            for name, unit_ in (("shadowMap", 0), ("slopeMap", 1), ("mirrorMap", 2)):
                _set(surface, name, unit_)
            for name in ("post", "integrate", "highlights"):
                if name in self.programs:
                    _set(self.programs[name], "coreImage", 3)
            _set(self.programs["post"], "glowMap", 4)
            # Shadow depth plus the caster slope of the winning triangle.
            self.shadow = self._keep(ctx.depth_texture((shadow_size, shadow_size)))
            self.shadow.compare_func = ""
            self.shadow.filter = gl.NEAREST, gl.NEAREST
            self.slopes = self._keep(ctx.texture((shadow_size, shadow_size), 2, dtype="f2"))
            self.slopes.filter = gl.NEAREST, gl.NEAREST
            self.shadow_target = self._keep(ctx.framebuffer([self.slopes], self.shadow))
            # Camera colour, resolved to a texture that the final pass reads.
            self._scene_dtype = scene_dtype
            self.color = self._keep(ctx.texture((width, height), 4, dtype=scene_dtype))
            self.color.filter = gl.NEAREST, gl.NEAREST
            if self._screen:
                self._make_screen_targets()
            else:
                n = self._samples
                depth = self._keep(ctx.depth_renderbuffer((width, height), samples=0 if n == 1 else n))
                if n == 1:
                    self.camera_target = self._keep(ctx.framebuffer([self.color], depth))
                    self.resolved = None
                else:
                    msaa = self._keep(ctx.renderbuffer((width, height), 4, samples=n, dtype=scene_dtype))
                    self.camera_target = self._keep(ctx.framebuffer([msaa], depth))
                    self.resolved = self._keep(ctx.framebuffer([self.color]))
            if self._linear:
                # Running mean of the subframes and a mip chain of its highlights.
                self.mean = self._keep(ctx.texture((width, height), 4, dtype="f4"))
                self.mean.filter = gl.NEAREST, gl.NEAREST
                self.mean_target = self._keep(ctx.framebuffer([self.mean]))
                half = (max(1, width // 2), max(1, height // 2))
                self.glow = self._keep(ctx.texture(half, 4, dtype="f2"))
                self.glow.repeat_x = self.glow.repeat_y = False
                self.glow_target = self._keep(ctx.framebuffer([self.glow]))
            self.output = self._keep(ctx.framebuffer([self._keep(ctx.renderbuffer((width, height), 4))]))
            self.dummy = self._keep(ctx.texture((1, 1), 4, bytes(4)))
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
                                subframes=subframes, aperture_mm=aperture, focus_m=focus or "target",
                                bloom=self._bloom, detail=detail, ray_pass_frames=0)

    def _make_screen_targets(self):
        ctx, size = self.ctx, self._size

        def texture(components=4, dtype="f2"):
            t = self._keep(ctx.texture(size, components, dtype=dtype))
            t.filter = gl.NEAREST, gl.NEAREST
            t.repeat_x = t.repeat_y = False
            return t

        self.depth = self._keep(ctx.depth_texture(size))
        self.depth.compare_func = ""
        self.depth.filter = gl.NEAREST, gl.NEAREST
        self.depth.repeat_x = self.depth.repeat_y = False
        self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook, self.lean = (
            texture() for _ in range(7))
        self.camera_target = self._keep(ctx.framebuffer(
            [self.direct, self.ambient, self.normals, self.material, self.mirror_term, self.hook, self.lean], self.depth))
        self.resolved = None
        self.occlusion, self.reflections, self.bounce = texture(4, "f1"), texture(), texture()
        self.lit, self.behind = texture(), texture()
        self.sky_panorama = self._keep(ctx.texture((512, 256), 4, dtype="f2"))
        self.sky_panorama.repeat_x, self.sky_panorama.repeat_y = True, False
        self.sky_panorama.build_mipmaps()
        self.sky_panorama.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        self.sky_target = self._keep(ctx.framebuffer([self.sky_panorama]))
        for t in (self.lit, self.behind):
            t.build_mipmaps()
            t.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
        self.behind_target = self._keep(ctx.framebuffer([self.behind]))
        self.screen_targets = {name: self._keep(ctx.framebuffer([t])) for name, t in
                               (("light", self.lit), ("ao", self.occlusion), ("ssr", self.reflections), ("gi", self.bounce),
                                ("compose", self.color))}
        units = dict(depthMap=5, directMap=6, ambientMap=7, normalMap=8, materialMap=9, mirrorMap=10,
                     occlusionMap=11, reflectionMap=12, bounceMap=13, litMap=14, skyMap=15, hookMap=4, leanMap=3, behindMap=2)
        for name in SCREEN:
            for uniform, unit_ in units.items():
                _set(self.programs[name], uniform, unit_)

    def _keep(self, resource):
        self._resources.callback(resource.release)
        return resource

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

    def _mirror_target(self):
        if self._mirror is None:
            size = (max(1, self.width // 2), max(1, self.height // 2))
            texture = self._keep(self.ctx.texture(size, 4, dtype=self._scene_dtype))
            texture.repeat_x = texture.repeat_y = False
            depth = self._keep(self.ctx.depth_renderbuffer(size))
            self._mirror = texture, self._keep(self.ctx.framebuffer([texture], depth))
        return self._mirror

    def render(self, scene: Scene, camera: Camera, *, shadows=True):
        return self.still(scene, camera, shadows=shadows)()

    def still(self, scene, camera, *, shadows=True):
        """Start a frame of one frozen pose. With subframes only the camera sample changes."""
        with self._lock:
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
                result = self._sample(scene, camera, shadows, i, frame_time, self._geometry(scene, shadows))
            return lambda: result

    def _geometry(self, scene, shadows):
        # Only immutable Studio geometry gets a token, as on the Mac. Every other
        # pose is packed again, and a frozen one stays on the GPU between subframes.
        stamp = getattr(scene, "_static_token", None)
        key = stamp, shadows, tuple(scene.sun.direction)
        if stamp is not None and self._geometry_key == key:
            return self._packed
        vertices, casters = flatten(scene, shadows, self._local, optics=True)
        clear = np.zeros(len(vertices), bool)
        if self._screen and len(vertices):
            # Glass goes over the finished picture of everything behind it. Traced
            # light on the Mac passes through it, so it does not shade the rest.
            packed = vertices[:, 15]
            clear = np.where(packed < 0, -1-packed, packed).astype(np.uint32) % 256 > 0
            if clear.any():
                if casters is not None:
                    casters = np.ascontiguousarray(vertices[(packed >= 0) & ~clear, :3])
                    casters = casters if len(casters) else None
                vertices = np.concatenate((vertices[~clear], vertices[clear]))
        geometry = vertices, casters, _sun_matrix(casters, unit(scene.sun.direction, "sun direction")), int((~clear).sum())
        self._geometry_key, self._packed = key, geometry if stamp is not None else None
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
        jitter = np.zeros(2)
        if total > 1:
            # The same centred patterns and thin-lens model as the Metal renderer.
            if total == 4:
                offset = ((-.375, -.125), (.125, -.375), (-.125, .375), (.375, .125))[i]
            else:
                offset = self._offsets[i]
            jitter = 2 * np.asarray(offset) / self._size
            if self._aperture:
                radius = .0005 * self._aperture * np.sqrt((i // 2 + .5) / ((total + 1) // 2))
                angle = (i // 2) * 2.3999632297 + (i % 2) * np.pi
                pupil = radius * np.array([np.cos(angle), np.sin(angle)])
                distance = self._focus or getattr(scene, "focus_m", None) or np.linalg.norm(np.asarray(camera.target) - eye)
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
        casters, light = geometry[1:3]
        lamps = np.asarray(getattr(scene, "lamps", ()), "f4").reshape(-1, 3, 4)
        if len(lamps) > 16 or not np.isfinite(lamps).all():
            raise ValueError("Use up to 16 lamps with finite settings")

        def view(matrix, position, mirror_mode):
            # Same layout as CoreView in Core.metal and core.glsl, column-major matrices.
            values = np.zeros((VIEW_VECTORS, 4), "f4")
            values[22, 0] = len(lamps)
            values[23:23+3*len(lamps)] = lamps.reshape(-1, 4)
            values[:4] = matrix.T
            values[4:8] = np.linalg.inv(matrix).T
            values[8:12] = light.T
            values[12:22] = [
                (*position, plane), (*direction, scene.sun.power), (*color, scene.ambient),
                (*horizon, scene.fog), (*zenith, scene.surface_time),
                (self.width, self.height, casters is not None, mirror_mode),
                (getattr(scene, "clouds", 0), getattr(scene, "stars", 0), self._rays, self._exposure),
                (*jitter, i, total),
                (self._bloom, self._detail, frame_time, self._screen),
                (*getattr(scene, "area_position", (0, 0, 0)), getattr(scene, "area_radius", 0)),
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
        if self.ctx is None:
            raise RuntimeError("Renderer has been closed")
        return self._draw(geometry, main, reflected, i, total)

    def _load(self, geometry):
        """Put a pose on the GPU and draw its shadow map, once for all subframes that share it."""
        if self._loaded is geometry:
            return self._surface
        self._loaded = self._surface = None
        self._uploads.close()
        ctx, (vertices, casters, *_) = self.ctx, geometry

        def own(obj):
            self._uploads.callback(obj.release)
            return obj

        ctx.enable_only(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        self.shadow_target.use()
        self.shadow_target.clear(0, 0, 0, 0, depth=1)
        if casters is not None:
            buffer = own(ctx.buffer(casters.tobytes()))
            own(ctx.vertex_array(self.programs["caster"], [(buffer, "3f", "point")])).render()
        if len(vertices):
            buffer = own(ctx.buffer(vertices.tobytes()))
            # GLSL can optimise out any input unused by the shot (e.g. tag
            # without a SURFACE hook). Keep its slot in the packed stride.
            layout, names = (VERTEX+LOCAL[0], ATTRIBUTES+LOCAL[1]) if self._local else (VERTEX, ATTRIBUTES)
            self._surface = own(ctx.vertex_array(self.programs["surface"], [(buffer, layout, *names)],
                                                 skip_errors=True))
        self._loaded = geometry
        return self._surface

    def _draw(self, geometry, main, reflected, i, total):
        ctx, programs = self.ctx, self.programs
        count, solid = len(geometry[0]), geometry[3]
        self.view_buffer.bind_to_uniform_block(0)
        self.view_buffer.write(main.tobytes())
        surface = self._load(geometry)
        ctx.enable_only(gl.DEPTH_TEST)
        ctx.depth_func = "<"
        self.shadow.use(0)
        self.slopes.use(1)

        def draw_view(target, size, values, mirror, first=0, vertices=count):
            target.use()
            self.view_buffer.write(values.tobytes())
            for name in ("sky", "surface"):
                _set(programs[name], "targetSize", size)
            if not first:
                target.clear(0, 0, 0, 0, depth=1)
                ctx.disable(gl.DEPTH_TEST)
                self.empty.render(vertices=3)
            if vertices:
                ctx.enable(gl.DEPTH_TEST)
                mirror.use(2)
                surface.render(vertices=vertices, first=first)

        mirrored = self.dummy
        if reflected is not None:
            texture, target = self._mirror_target()
            draw_view(target, texture.size, reflected, self.dummy)
            mirrored = texture
        if self._screen:
            # The sky all around the eye, for reflections that miss the screen.
            self.sky_target.use()
            _set(programs["sky"], "targetSize", self.sky_panorama.size)
            _set(programs["sky"], "panorama", 1)
            self.view_buffer.write(main.tobytes())
            ctx.disable(gl.DEPTH_TEST)
            self.empty.render(vertices=3)
            _set(programs["sky"], "panorama", 0)
            self.sky_panorama.build_mipmaps()
        draw_view(self.camera_target, self._size, main, mirrored, vertices=solid)
        if self.resolved is not None:
            ctx.copy_framebuffer(self.resolved, self.camera_target)
        ctx.disable(gl.DEPTH_TEST)
        if self._screen:
            self._screen_passes(["light", "ao", "ssr"] + (["gi"] if self._screen >= 2 else []) + ["compose"])
            if solid < count:
                ctx.copy_framebuffer(self.behind_target, self.screen_targets["compose"])
                self.behind.build_mipmaps()
                draw_view(self.camera_target, self._size, main, mirrored, solid, count-solid)
                ctx.disable(gl.DEPTH_TEST)
                self.behind.use(2)
                self._screen_passes(["ssr", "compose"], glass=1)
            if surface is not None and i + 1 == total:
                # Studio reads this to warn when lighting passes had no geometry.
                self._device["ray_pass_frames"] += 1
        image = self.color
        if self._linear:
            self.mean_target.use()
            if i == 0:
                self.mean_target.clear(0, 0, 0, 0)
            ctx.enable(gl.BLEND)
            ctx.blend_func = gl.ONE, gl.ONE
            self.color.use(3)
            self.vaos["integrate"].render(vertices=3)
            ctx.disable(gl.BLEND)
            image = self.mean
        if i + 1 < total:
            return None
        if self._linear:
            self.glow_target.use()
            self.mean.use(3)
            self.vaos["highlights"].render(vertices=3)
            self.glow.build_mipmaps()
            self.glow.filter = gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR
            self.glow.use(4)
        self.output.use()
        image.use(3)
        self.post_vao.render(vertices=3)
        raw = self.output.read(components=3, alignment=1)
        return np.frombuffer(raw, np.uint8).reshape(self.height, self.width, 3)[::-1].copy()

    def _screen_passes(self, steps, glass=0):
        ctx = self.ctx
        for unit_, t in ((5, self.depth), (6, self.direct), (7, self.ambient), (8, self.normals),
                         (9, self.material), (10, self.mirror_term), (4, self.hook), (3, self.lean)):
            t.use(unit_)
        for name in steps:
            _set(self.programs[name], "glass", glass)
            if name == "ao":
                self.lit.build_mipmaps()
                self.lit.use(14)
            if name == "compose":
                for unit_, t in ((11, self.occlusion), (12, self.reflections), (13, self.bounce),
                                 (15, self.sky_panorama)):
                    t.use(unit_)
            target = self.screen_targets[name]
            target.use()
            self.vaos[name].render(vertices=3)
