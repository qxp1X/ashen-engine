"""Connect headless OpenGL and FFmpeg to the shared Studio shot loop.

Linux has three quality presets. Standard is one pass with the Mac's shading.
Film adds the Metal film finish: subframes for shutter motion and antialiasing,
lens blur, bloom, local detail and exposure, all in linear light. High is film
plus screen-space lighting: ambient occlusion, reflections of what is on
screen, see-through glass and one diffuse bounce. On a Mac, lighting="reflections" and "gi" trace rays; here
the same names choose the screen-space passes.
"""
from ashen_core.renderer import Renderer, capabilities
from encode import write
from .export import Export
from .headless import HeadlessStudio
from .quality import OPTIONS
from .schema import Problem, choice, number

PRESETS = {
    "standard": dict(lighting="raster"),
    "film": dict(lighting="raster", subframes=4, shutter=180, bloom=.085, detail=.16),
    "high": dict(lighting="gi", gi_samples=4, subframes=4, shutter=180, bloom=.085, detail=.16),
}
FILM_KEYS = ("subframes", "shutter", "aperture", "focus", "bloom", "detail")


def stream(path, draw, frames, fps, width, height, *, hdr, encoder=None):
    if hdr:
        raise ValueError("The OpenGL backend exports SDR only")
    codec = "prores" if path.suffix == ".mov" else "h264"
    write(path, (draw(index / fps)() for index in range(frames)), fps, width, height, codec, encoder)


class OpenGLStudio(Export, HeadlessStudio):
    name = "ashen-opengl"
    lighting = "raster"
    custom = "Use ./run.sh shot FILE.py for trusted Python geometry and GLSL hooks. See LINUX.md."

    def __init__(self):
        super().__init__(Renderer, stream)
        self.options = dict(self.options)
        self.options["quality"] = {**choice(*PRESETS), "description":
                                   "Standard is one raster pass. Film adds shutter motion, antialiasing, "
                                   "bloom and detail in linear light. High adds screen-space ambient occlusion, "
                                   "reflections, see-through glass and one diffuse bounce."}
        for key in FILM_KEYS + ("exposure",):
            self.options[key] = OPTIONS[key]
        self.options["lighting"] = {**choice("raster", "reflections", "gi"), "description":
                                    "On Linux, reflections and gi are screen-space passes: occlusion and on-screen "
                                    "reflections, and for gi one diffuse bounce. Overrides quality."}
        self.options["gi_samples"] = {**number(1, 64, "integer"), "description": "Bounce rays per pixel and subframe"}

    def capabilities(self):
        return {**super().capabilities(), **capabilities(), "presets": list(PRESETS),
                "suggested_render": {"quality": "high", "codec": "h264"},
                "lighting": ["raster", "reflections", "gi"], "lighting_method": "screen space"}

    def guide(self, base):
        guide = super().guide(base)
        guide["quality"] = ("standard, film or high. High is film plus screen-space occlusion, reflections and "
                            "one diffuse bounce, about the Mac's cinema look without ray tracing. SDR H.264 or ProRes.")
        return guide

    def resolve(self, args, action, size, w, h, frames, fps):
        quality = args.get("quality", "standard")
        preset = PRESETS[quality]
        film = "subframes" in preset or any(k in args for k in FILM_KEYS)
        aperture = args.get("aperture", 0)
        if "focus" in args and not aperture:
            raise Problem("focus", "Choose a positive aperture in mm to use a focus distance")
        subframes = args.get("subframes", 8 if aperture else preset.get("subframes", 4 if args.get("shutter") else 1))
        shutter = args.get("shutter", preset.get("shutter", 0)) if subframes > 1 else 0
        if subframes == 1 and (aperture or args.get("shutter")):
            raise Problem("subframes", "Choose at least 2 subframes for shutter motion or lens blur")
        lighting = args.get("lighting", preset["lighting"])
        if "gi_samples" in args and lighting != "gi":
            raise Problem("gi_samples", "Choose lighting=gi or omit gi_samples")
        samples = args.get("samples", 1 if size == "draft" else 4)
        settings = dict(lighting=lighting, exposure=args.get("exposure", 0), samples=samples)
        if lighting == "gi":
            settings["gi_samples"] = args.get("gi_samples", preset.get("gi_samples", 4))
        if film:
            settings.update(subframes=subframes, aperture=aperture, focus=args.get("focus"),
                            bloom=args.get("bloom", preset.get("bloom", .06)),
                            detail=args.get("detail", preset.get("detail", .1)))
        plan = dict(quality=quality, geometry=args.get("geometry", "auto"), **settings,
                    scale="native", output=[w, h], internal=[w, h], frames=frames, format="SDR preview")
        if lighting != "raster":
            plan["lighting_method"] = "screen space"
        if action == "render":
            codec = args.get("codec", "h264")
            plan.update(fps=fps, codec=codec, format=self.codecs[codec])
        if film:
            plan.update(shutter=shutter, shutter_seconds=shutter / (360 * fps), scene_samples=frames * subframes,
                        sampling_fps=fps, focus=settings["focus"] or "target")
        return self.settle(plan, args, action, w, h, fps), settings
