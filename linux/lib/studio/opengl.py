"""Connect headless OpenGL and FFmpeg to the shared Studio shot loop.

Modified 2026-12-23 by qxp1X, unofficial Linux work: image options of the backend, and film with
the Mac's subframes, shutter, exposure, aperture and focus. Film can be exported with 10 bits,
SDR or Rec.2020 PQ.
"""
from ashen_core.renderer import Renderer, capabilities
from encode import write
from .export import CODEC, OPTION, Export
from .headless import HeadlessStudio
from .quality import PRESETS
from .schema import Problem, choice, number


def switch(*values, help):
    """Named choices compiled into the shaders. The first is the default and draws nothing new."""
    return {**choice(*values), "default": values[0], "description": help}


def level(low, high, *, default=None, help, kind="number"):
    """A number for the renderer. Without a default it only arrives when someone sets it."""
    spec = {**number(low, high, kind), "description": help}
    return spec if default is None else {**spec, "default": default}


# Image options of this backend, one line each. An entry becomes --name on the command
# line, a field in JSON requests and MCP, and a line in the plan and the receipt.
#   "name": switch("off", "on", help="...")          #if ASHEN_NAME in core.glsl, 0 for the first choice
#   "name": level(0, 1, default=0, help="...")       Renderer.values["name"] and uniform float ashen_name
FEATURES = {
    # Camera and image
    "quality": switch("standard", "film", help="Film averages several scene samples per frame in linear light, "
                      "for motion blur and smooth edges, and has the Mac's film curve. Setting subframes, shutter, "
                      "exposure or aperture selects it."),
    "subframes": level(1, 32, kind="integer", help="Scene samples per frame, combined in linear light. Each one "
                       "costs a full draw. Film starts at 4, lens blur at 16. Use 8 for a quick "
                       "look and 32 for wide blur."),
    "shutter": level(0, 360, help="Shutter angle in degrees. Zero freezes motion. Film starts at 180."),
    "exposure": level(-6, 6, default=0, help="Exposure in stops."),
    "aperture": level(0, 150, default=0, help="Lens opening diameter in mm, for blur in front of and behind the "
                      "focus. Try 4 to 10. Zero keeps all depths sharp."),
    "focus": level(.001, 10000, help="Focus distance in metres. Needs an aperture. Defaults to the focus of the "
                   "scene, then the camera target."),
    "smoke": switch("off", "blend", help="Draw smoke as soft, translucent puffs. Off leaves it out."),

    # Materials and light
    "figures": switch("matte", "shaded", help="Shade the skin, hair, eyes and clothes of generated characters."),
    "area_light": switch("sun", "disk", "soft", help="Light surfaces from the lamp of a scene (area_position, "
                         "area_radius). Soft also casts its soft shadows, in film quality only."),
    "glass": switch("solid", "tint", "refract", help="Tint draws glass by its thickness in the colour of the sky, and "
                    "brushes metal. Refract also shows what is behind the glass, bent, if it is in the picture."),

}

FILM = "subframes", "shutter", "exposure", "aperture"  # any of these above or below zero needs the film path

LENS = 16  # subframes for lens blur. The Mac's 8 leaves steps in edges blurred over more than about 6 pixels.
           # Soft shadows of the lamp start with as many.


def film(args):
    """Fill in the film settings somebody left out. The rules are the Mac's, and all numbers but LENS."""
    aperture = args.get("aperture", 0)
    if "focus" in args and not aperture:
        raise Problem("focus", "Choose a positive aperture in mm to use a focus distance")
    used, soft = [name for name in FILM if args.get(name)], args.get("area_light") == "soft"
    quality = args.get("quality", "film" if used else "standard")
    if quality == "standard":
        if used:
            raise Problem("quality", f"Choose film, or leave quality out, to use {' and '.join(used)}")
        if soft:
            raise Problem("area_light", "Soft shadows need film quality. Add quality=film, or choose disk")
        return args
    preset = PRESETS["film"] if "quality" in args else {}
    subframes = args.get("subframes", LENS if aperture or soft else
                         preset.get("subframes", 4 if args.get("shutter") else 1))
    if subframes == 1 and (aperture or args.get("shutter")):
        raise Problem("subframes", "Choose at least 2 subframes for shutter motion or lens blur")
    shutter = args.get("shutter", preset.get("shutter", 0)) if subframes > 1 else 0
    return {**args, "quality": quality, "subframes": subframes, "shutter": shutter}


def stream(path, draw, frames, fps, width, height, *, hdr, encoder=None):
    if hdr:
        raise ValueError("The OpenGL backend exports SDR only")
    codec = "prores" if path.suffix == ".mov" else "h264"
    write(path, (draw(index / fps)() for index in range(frames)), fps, width, height, codec, encoder)


class OpenGLStudio(Export, HeadlessStudio):
    name = "ashen-opengl"
    lighting = "raster"
    codecs = {**HeadlessStudio.codecs, **CODEC}
    codec_help = ("h264 has 8 bits per channel. With quality=film, prores and hevc10 carry 10 bits and hdr writes "
                  "Rec.2020 PQ with the Mac's numbers. hdr was checked by its numbers only, never by eye on an HDR "
                  "display, and previews show the SDR picture.")
    custom = "Use ./run.sh shot FILE.py for trusted Python geometry and GLSL hooks. See LINUX.md."

    def __init__(self):
        super().__init__(Renderer, stream)
        shared = self.render

        def render(shot, action, args, revision):
            # The shared loop puts a 6 mm aperture on any scene with a focus distance unless the
            # arguments name one. Name zero, so every depth stays sharp until someone sets an
            # aperture.
            if getattr(shot, "has_focus", False):
                args = {"aperture": 0, **args}
            if (action == "render" and args.get("codec") == "hdr"
                    and b"// POST from the shot" in getattr(shot, "source", b"")):
                raise Problem("codec", "This shot has a POST hook, which grades the SDR picture. Choose hevc10")
            if getattr(shot, "only_mac", None):
                raise Problem(*shot.only_mac)
            return shared(shot, action, args, revision)
        self.render = render

    @property
    def options(self):
        return {**HeadlessStudio.options, **FEATURES, **OPTION}

    def resolve(self, args, action, size, w, h, frames, fps):
        args = film(args)  # first, so a mistake here does not wait for a test encode
        plan, settings = super().resolve(args, action, size, w, h, frames, fps)
        chosen = {name: args.get(name, spec.get("default")) for name, spec in FEATURES.items()}
        chosen = {name: value for name, value in chosen.items() if value is not None}
        plan.update(chosen)
        if chosen["quality"] == "film":
            # The shared loop spreads the poses of a frame over shutter_seconds.
            plan.update(shutter_seconds=args["shutter"]/(360*fps), scene_samples=frames*args["subframes"],
                        sampling_fps=fps)
            if args.get("aperture"):
                plan["focus"] = args.get("focus", "target")  # the shared loop writes "scene" for a focus track
        switches = {name: FEATURES[name]["enum"].index(value) for name, value in chosen.items()
                    if "enum" in FEATURES[name]}
        switches["hdr"] = int(plan.get("codec") == "hdr")
        settings.update(features=switches,
                        values={name: value for name, value in chosen.items() if name not in switches})
        return plan, settings

    def capabilities(self):
        return {**super().capabilities(), "presets": FEATURES["quality"]["enum"], **capabilities()}

    def guide(self, base):
        return {**super().guide(base),
                "quality": "SDR at native resolution. Use 1, 2 or 4 samples. Standard draws each frame once. "
                           "Film draws it several times for motion blur. Export H.264 or ProRes. With film, "
                           "codec=hevc10 and ProRes carry 10 bits per channel, and codec=hdr "
                           "writes Rec.2020 PQ that nobody has judged on an HDR display yet.",
                "film": "Four jittered subframes and a 180 degree shutter at the chosen fps. "
                        "Use shutter=0 for frozen motion. For lens blur try aperture=6 mm. Focus follows "
                        "camera.focus and its tracks, else the camera target."}
