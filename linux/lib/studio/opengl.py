"""Connect headless OpenGL and FFmpeg to the shared Studio shot loop."""
from ashen_core.renderer import Renderer, capabilities
from encode import write
from .headless import HeadlessStudio
from .schema import choice, number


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

    # Materials and light
    "figures": switch("matte", "shaded", help="Shade the skin, hair, eyes and clothes of generated characters."),
    "area_light": switch("sun", "disk", help="Light surfaces from the lamp of a scene (area_position, area_radius)."),
    "glass": switch("solid", "tint", help="Tint glass by thickness and brush metal. Nothing shows through glass yet."),

}


def stream(path, draw, frames, fps, width, height, *, hdr):
    if hdr:
        raise ValueError("The OpenGL backend exports SDR only")
    codec = "prores" if path.suffix == ".mov" else "h264"
    write(path, (draw(index / fps)() for index in range(frames)), fps, width, height, codec)


class OpenGLStudio(HeadlessStudio):
    name = "ashen-opengl"
    lighting = "raster"
    custom = "Use ./run.sh shot FILE.py for trusted Python geometry and GLSL hooks. See LINUX.md."

    def __init__(self):
        super().__init__(Renderer, stream)
        shared = self.render

        def render(shot, action, args, revision):
            # Lens blur starts here. The shared loop puts a 6 mm aperture on any scene with a
            # focus distance before it asks for settings. Resolve what was typed instead, so
            # every depth stays sharp until someone sets an aperture.
            return shared(shot, action, args, revision,
                          resolve_settings=lambda filled, *rest: self.resolve(args, *rest))
        self.render = render

    @property
    def options(self):
        return {**HeadlessStudio.options, **FEATURES}

    def resolve(self, args, action, size, w, h, frames, fps):
        plan, settings = super().resolve(args, action, size, w, h, frames, fps)
        chosen = {name: args.get(name, spec.get("default")) for name, spec in FEATURES.items()}
        chosen = {name: value for name, value in chosen.items() if value is not None}
        plan.update(chosen)
        switches = {name: FEATURES[name]["enum"].index(value) for name, value in chosen.items()
                    if "enum" in FEATURES[name]}
        settings.update(features=switches,
                        values={name: value for name, value in chosen.items() if name not in switches})
        return plan, settings

    def capabilities(self):
        return {**super().capabilities(), **capabilities()}
