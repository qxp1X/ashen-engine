"""Connect headless OpenGL and FFmpeg to the shared Studio shot loop."""
from ashen_core.renderer import Renderer, capabilities
from encode import write
from .export import Export
from .headless import HeadlessStudio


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

    def capabilities(self):
        return {**super().capabilities(), **capabilities()}
