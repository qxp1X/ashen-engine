"""Connect headless OpenGL and FFmpeg to the shared Studio shot loop. quality.py holds the settings.

Modified 2026-12-24 by qxp1X, unofficial Linux work: export.py settles the movie encoder.
Modified 2026-12-25 by qxp1X, unofficial Linux work: the guide names films from pictures.
"""
from ashen_core.renderer import Renderer
from encode import stream
from .export import Export
from .headless import HeadlessStudio
from .quality import CODECS, OPTIONS, feature_report


class OpenGLStudio(Export, HeadlessStudio):
    name = "ashen-opengl"
    codecs, options, films = CODECS, OPTIONS, True
    custom = "Use ./run.sh shot FILE.py for trusted Python geometry and GLSL hooks. See LINUX.md."

    def __init__(self):
        super().__init__(Renderer, stream)

    def capabilities(self):
        return feature_report()

    def guide(self, base):
        guide = super().guide(base)
        guide["quality"] = ("standard, film or high. Film is the default. High is film plus screen-space occlusion, reflections "
                            "and one diffuse bounce, about the Mac's cinema look without ray tracing. SDR H.264, HEVC or ProRes.")
        guide["photos"] = ("For a film from a folder of pictures run ./run.sh agent film FOLDER and follow next. A picture is also a shot of any film: "
                           "scene photo.jpg, with camera move and look. describe filmed lists the fields.")
        guide["titles"] = "Words on the picture: titles in a film or s.title in a Python shot, in any font on this computer. Letters that stand in the scene need a Mac. See LINUX.md."
        return guide
