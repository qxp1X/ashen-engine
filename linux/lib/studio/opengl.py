"""Connect headless OpenGL and FFmpeg to the shared Studio shot loop. quality.py holds the settings.

Modified 2026-12-24 by qxp1X, unofficial Linux work: export.py settles the movie encoder.
Modified 2026-12-25 by qxp1X, unofficial Linux work: it draws models from files, sculptures and figures from pictures, and
the lens can follow a subject, see focus.py. The guide names films from pictures and offers only what works here. help.py
answers questions and advice.py adds the next step to errors.
"""
from ashen_core.renderer import Renderer
from encode import stream
from . import advice, focus, help
from .export import Export
from .headless import HeadlessStudio
from .quality import CODECS, OPTIONS, PRESETS, feature_report
from .scene import Shot
from .schema import CAMERA


class OpenGLStudio(Export, HeadlessStudio):
    name = "ashen-opengl"
    codecs, options, films, models, sculpts, pictures = CODECS, {**OPTIONS, "subject": CAMERA["subject"]}, True, True, True, True
    says = {"bring": ("Bring in a 3D model (.glb, .gltf, .fbx, .obj, .stl or .ply) with its pictures, bones and clips, or turn a picture of one figure on a plain "
                      "backdrop into a figure that walks and waves. Pass the file, then run the `next` it answers with until ready is true. Every answer has "
                      "the same fields. A whole scene as a place, kind place, needs a Mac.")}
    custom = "Use ./run.sh shot FILE.py for trusted Python geometry and GLSL hooks. See LINUX.md."

    def __init__(self):
        super().__init__(Renderer, stream)
        self.draw, self.render, self.shot = self.render, self.focused, None

    def focused(self, shot, action, args, revision):
        if "subject" in args and isinstance(shot, Shot):
            shot = Shot(focus.asked(shot.data, args["subject"]))
        self.shot, self.given = shot, args
        return self.draw(shot, action, args, revision)

    def resolve(self, args, action, size, w, h, frames, fps):
        follow = getattr(self.shot, "follow", None)
        if not follow:
            return super().resolve(args, action, size, w, h, frames, fps)
        follow.prepare(args, (w, h), aperture=self.given.get("aperture"), focus=self.given.get("focus"),
                       counted="subframes" in self.given)
        plan, settings = super().resolve(args, action, size, w, h, frames, fps)
        usual = PRESETS[args.get("quality", "film")].get("subframes", 1)
        plan["lens"] = follow.report(usual, settings.get("subframes"))
        return plan, settings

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
        guide["photos"] = ("For a film from a folder of pictures run ./run.sh agent film FOLDER and follow next. A picture is also a shot of any film: "
                           "scene photo.jpg, with camera move and look. describe filmed lists the fields.")
        guide["shapes"] = (guide["shapes"].replace(" Shape place draws a picture turned into a place.", "").replace("Shape text stands solid letters in any font, shape picture shows", "Shape picture shows")
                           .replace("Use agent describe object text and object picture.", "Use agent describe object picture.")+" Shapes place and text need a Mac.")
        guide["picture"] = ("To bring a drawing or photo of one figure to life use bring with its path, look at the sheet, then follow next until ready is true. Try bring fox. "
                            "A backdrop that is not plain needs kind person, animal or thing. In a scene use shape figure with do. A whole scene as a place needs a Mac. See PICTURES.md.")
        guide["titles"] = "Words on the picture: titles in a film or s.title in a Python shot, in any font on this computer. Letters that stand in the scene need a Mac. See LINUX.md."
        return guide
