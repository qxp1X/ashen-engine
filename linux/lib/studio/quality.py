"""Image options on Linux: the Mac's words (mac/studio/quality.py) with the presets OpenGL can draw.

Standard is one pass in the shot's own light. Film adds the Metal film finish: subframes for shutter
motion and antialiasing, lens blur, bloom, local detail and exposure, all in linear light. High is film
plus screen-space lighting: ambient occlusion, reflections of what is on screen and one diffuse bounce.
On a Mac, lighting="reflections" and "gi" trace rays. Here the same names choose the screen-space passes.

Modified 2026-12-28 by qxp1X, unofficial Linux work: the plan names the encoder.
"""
import importlib.util
from pathlib import Path

from ashen_core.renderer import capabilities
from frame_rates import STUDIO_FPS
from .schema import Problem, check_paths, choice, number

_spec = importlib.util.spec_from_file_location("studio.metal_quality", Path(__file__).resolve().parents[3] / "mac/studio/quality.py")
_metal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_metal)
estimate = _metal.estimate


class Options(dict):
    def __missing__(self, key):
        # Shared help reads the Mac flags too. Only list the settings OpenGL accepts.
        return _metal.OPTIONS[key]


FILM = dict(subframes=4, shutter=180, bloom=.085, detail=.16)
PRESETS = {"standard": dict(lighting="raster"), "film": dict(lighting="raster", **FILM), "high": dict(lighting="gi", gi_samples=4, **FILM)}
CODECS = {key: _metal.CODECS[key] for key in ("h264", "hevc", "prores")}
OPTIONS = Options((key, value) for key, value in _metal.OPTIONS.items() if key not in ("scale", "paths"))
OPTIONS["quality"] = {**choice(*PRESETS), "description":
                      "Film, the default, has shutter motion, antialiasing, bloom and detail in linear light. Standard is one "
                      "raster pass. High adds screen-space ambient occlusion, reflections and one diffuse bounce to film. Photo needs a Mac with ray tracing, so on Linux use high and omit lighting and paths."}
OPTIONS["subframes"] = {**number(1, 128, "integer"), "description":
                        "Scene samples per frame, combined in linear light. From 12 up each needs one sample a pixel and they smooth the edges together."}
OPTIONS["lighting"] = {**choice("raster", "reflections", "gi"), "description":
                       "On Linux, reflections and gi are screen-space passes: occlusion and on-screen reflections, and for gi one "
                       "diffuse bounce. Overrides quality."}
OPTIONS["samples"] = {**OPTIONS["samples"], "description":
                      "Raster samples per pixel. The GPU can round up. Screen-space lighting uses one sample "
                      "per pixel and smooths edges across subframes."}
OPTIONS["lifelike"] = {"type": "boolean", "description":
                       "Sculpted people in a closer light: sunlight wanders through skin and glows through thin places, hair darkens "
                       "inside, and the light from all around takes the colors of the sky. Off unless asked for."}
OPTIONS["gi_samples"] = {**number(1, 64, "integer"), "description": "Bounce rays per pixel and subframe"}


def feature_report():
    from .cloth import linux_status
    return {**capabilities(), "codecs": CODECS, "presets": list(PRESETS), "frame_rates": list(STUDIO_FPS),
            "cloth": linux_status(), "sculpting": linux_status("sculpting"), "suggested_render": {"quality": "high", "codec": "h264"},
            "lighting": ["raster", "reflections", "gi"], "lighting_method": "screen space"}


def resolve(args, action, size, w, h, frames, fps):
    check_paths(args, OPTIONS)
    quality = args.get("quality", "film")
    preset = PRESETS[quality]
    film = "subframes" in preset or any(k in args for k in ("subframes", "shutter", "aperture", "focus", "bloom", "detail"))
    aperture = args.get("aperture")  # None lets the scene open its lens. Zero forces a pinhole.
    if "focus" in args and not aperture:
        raise Problem("focus", "Choose a positive aperture in mm to use a focus distance")
    subframes = args.get("subframes", 8 if aperture else preset.get("subframes", 4 if args.get("shutter") else 1))
    shutter = _metal.angle(args.get("shutter", preset.get("shutter", 0)), fps) if subframes > 1 else 0
    if subframes == 1 and (aperture or args.get("shutter")):
        raise Problem("subframes", "Choose at least 2 subframes for shutter motion or lens blur")
    lighting = args.get("lighting", preset["lighting"])
    if "gi_samples" in args and lighting != "gi":
        raise Problem("gi_samples", "Choose lighting=gi or omit gi_samples")
    settings = dict(lighting=lighting, exposure=args.get("exposure", 0),
                    samples=args.get("samples", 1 if size == "draft" or subframes >= 12 else 4))   # a long exposure smooths its own edges
    if lighting != "raster":
        settings["samples"] = 1  # The screen passes read one depth and normal per pixel.
    if lighting == "gi":
        settings["gi_samples"] = args.get("gi_samples", preset.get("gi_samples", 4))
    if args.get("lifelike"):
        settings["lifelike"] = True
    if film:
        settings.update(subframes=subframes, aperture=aperture, focus=args.get("focus"),
                        bloom=args.get("bloom", preset.get("bloom", .06)), detail=args.get("detail", preset.get("detail", .1)))
    plan = dict(quality=quality, geometry=args.get("geometry", "auto"), **settings,
                scale="native", output=[w, h], internal=[w, h], frames=frames, format="SDR preview")
    if "exposure" in args:
        plan["manual_exposure"] = True                 # an eye that was set does not adapt
    if lighting != "raster":
        plan["lighting_method"] = "screen space"
    if action == "render":
        codec = args.get("codec", "h264")
        plan.update(fps=fps, codec=codec, format=CODECS[codec], **args.get("encoder", {}))      # opengl.py says which, when one was asked for
    if film:
        plan.update(shutter=shutter, shutter_seconds=shutter / (360 * fps), scene_samples=frames * subframes,
                    sampling_fps=fps, aperture=aperture or 0, focus=settings["focus"] or "target")
    return plan, settings
