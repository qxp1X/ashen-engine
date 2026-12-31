"""Connect headless OpenGL and FFmpeg to the shared Studio shot loop. quality.py holds the settings.

Modified 2026-12-28 by qxp1X, unofficial Linux work: the movie encoder is settled before the first frame.
"""
import sys

from ashen_core.renderer import Renderer
import encode
from .headless import HeadlessStudio
from .quality import CODECS, OPTIONS, feature_report, resolve
from .render import dimensions
from .schema import Problem


class OpenGLStudio(HeadlessStudio):
    name = "ashen-opengl"
    models = Renderer.supports_models
    places = Renderer.supports_models          # places, and figures from one picture or from several sides
    codecs, options, films, sculptures = CODECS, OPTIONS, True, True
    custom = "Use ./run.sh shot FILE.py for trusted Python geometry and GLSL hooks. See LINUX.md."
    resolve = staticmethod(resolve)

    def __init__(self):
        self.encoder = None
        super().__init__(Renderer, lambda *args, **settings: encode.stream(*args, encoder=self.encoder, **settings))
        self.draw, self.render = self.render, self.settled

    def settled(self, shot, action, args, revision):
        """Draw a take, once it is known that the encoder somebody asked for works here."""
        self.encoder, codec, size = None, args.get("codec", "h264"), args.get("size", "full")
        try:
            if action == "render" and codec != "prores" and encode.asked():
                if (name := encode.requested(codec)) == "hevc_nvenc":
                    codec = "hevc"
                if args.get("dry_run"):               # a plan starts nothing, so auto stays undecided
                    told = {"encoder": name}
                else:
                    self.encoder = encode.select(codec, None, *dimensions(shot.data, size), args.get("fps", 60))
                    print(self.encoder, file=sys.stderr, flush=True)
                    told = self.encoder.report()
                args = {**args, "codec": codec, "encoder": told}
        except (ValueError, RuntimeError) as exc:
            if isinstance(exc, Problem): raise
            raise Problem("encoder", str(exc)) from None
        return self.draw(shot, action, args, revision)

    def capabilities(self):
        return dict(feature_report(), models=self.models, places=self.places, figures=self.places)

    def guide(self, base):
        guide = super().guide(base)
        guide.pop("listen", None)                                          # the app a person watches in is for the Mac
        guide["model"] = "Import a 3D file locally with ./run.sh agent bring FILE.glb, then use the saved name in a model object or s.model. See MODELS.md."
        guide["picture"] = base["picture"]+" On Linux pictures of one figure from several sides need a plain or a transparent backdrop, with one straight from the front and one from the side among them."
        guide["sculpture"] = base["sculpture"]
        guide["quality"] = ("standard, film or high. Film is the default. High is film plus screen-space occlusion, reflections "
                            "and one diffuse bounce, about the Mac's cinema look without ray tracing. SDR H.264, HEVC or ProRes.")
        guide["titles"] = "Words on the picture: titles in a film or s.title in a Python shot, in any font on this computer. Use shape text or s.text for solid letters in the scene. See LINUX.md."
        return guide
