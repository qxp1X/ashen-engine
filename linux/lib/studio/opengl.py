"""Connect headless OpenGL and FFmpeg to the shared Studio shot loop. quality.py holds the settings.

Modified 2026-12-24 by qxp1X, unofficial Linux work: export.py settles the movie encoder.
Modified 2026-12-25 by qxp1X, unofficial Linux work: help.py answers questions and advice.py adds the next step to errors.
"""
from ashen_core.renderer import Renderer
from encode import stream
from .export import Export
from .headless import HeadlessStudio
from . import advice, help
from .quality import CODECS, OPTIONS, feature_report


class OpenGLStudio(Export, HeadlessStudio):
    name = "ashen-opengl"
    codecs, options, films = CODECS, OPTIONS, True
    custom = "Use ./run.sh shot FILE.py for trusted Python geometry and GLSL hooks. See LINUX.md."

    def __init__(self):
        super().__init__(Renderer, stream)

    tools = help.TOOL                                # what MCP offers beside the actions of agent.py
    spoken = staticmethod(help.spoken)

    def explain(self, argv):
        return help.explain(argv, self)

    def answer(self, args):
        return help.tool(args, self)

    def advise(self, exc, result):
        return advice.beside(exc, result, self)

    def capabilities(self):
        return feature_report()

    def guide(self, base):
        guide = super().guide(base)
        guide["quality"] = ("standard, film or high. Film is the default. High is film plus screen-space occlusion, reflections "
                            "and one diffuse bounce, about the Mac's cinema look without ray tracing. SDR H.264, HEVC or ProRes.")
        guide["titles"] = "Words on the picture: titles in a film or s.title in a Python shot, in any font on this computer. Letters that stand in the scene need a Mac. See LINUX.md."
        return guide
