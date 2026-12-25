"""Connect headless OpenGL and FFmpeg to the shared Studio shot loop. quality.py holds the settings.

Modified 2026-12-25 by qxp1X, unofficial Linux work: it draws sculptures, and figures and places
made of a picture. export.py settles the movie encoder.
"""
from ashen_core.renderer import Renderer
from encode import stream
from .export import Export
from .headless import HeadlessStudio
from .quality import CODECS, OPTIONS, feature_report


class OpenGLStudio(Export, HeadlessStudio):
    name = "ashen-opengl"
    models = Renderer.supports_models
    codecs, options, films, sculpts, pictures = CODECS, OPTIONS, True, True, True
    custom = "Use ./run.sh shot FILE.py for trusted Python geometry and GLSL hooks. See LINUX.md."

    def __init__(self):
        super().__init__(Renderer, stream)

    def capabilities(self):
        return dict(feature_report(), models=self.models)

    def guide(self, base):
        guide = super().guide(base)
        guide["model"] = "Import a 3D file locally with ./run.sh agent bring FILE.glb, then use the saved name in a model object or s.model. See MODELS.md."
        guide["picture"] += " Nothing here finds people, things or eyes in a whole scene by itself, as a Mac does: draw round each one that stands in front."
        guide["quality"] = ("standard, film or high. Film is the default. High is film plus screen-space occlusion, reflections "
                            "and one diffuse bounce, about the Mac's cinema look without ray tracing. SDR H.264, HEVC or ProRes.")
        guide["titles"] = "Words on the picture: titles in a film or s.title in a Python shot, in any font on this computer. Use shape text or s.text for solid letters in the scene. See LINUX.md."
        return guide
