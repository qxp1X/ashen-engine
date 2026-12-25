"""Shared SDR settings for the standalone OpenGL and Warp launchers.

Modified 2026-12-25 by qxp1X, unofficial Linux work: a backend says what it draws besides plain scenes."""
from functools import partial

from frame_rates import STUDIO_FPS
from .quality import CODECS, OPTIONS
from .render import render
from .schema import choice


WANTS = {"model": "models", "sculpture": "sculpts", "picture": "pictures", "movie": "films"}      # entries of the guide and what they take


class HeadlessStudio:
    codecs = {key: CODECS[key] for key in ("h264", "prores")}
    options = {key: OPTIONS[key] for key in ("geometry", "samples", "dry_run")}
    options["quality"] = choice("standard")
    films = False                                    # whether its helpers can draw a whole film
    models = False                                   # whether it draws models from files with their pictures
    sculpts = False                                  # whether it draws sculptures
    pictures = False                                 # whether it draws figures and places made of a picture
    says = {}                                        # what an action does here, where that differs from the Mac

    def __init__(self, renderer, writer):
        self.render = partial(render, renderer_type=renderer, writer=writer, resolve_settings=self.resolve)

    def capabilities(self):
        return dict(codecs=self.codecs, presets=["standard"], frame_rates=list(STUDIO_FPS),
                    suggested_render={"quality": "standard", "codec": "h264"})

    def guide(self, base):
        guide = {k: v for k, v in base.items() if k not in ("film", "direct") and getattr(self, WANTS.get(k, "options"))}
        guide.update(example={"tool": "ashen_preview", "arguments": {"scene": "start", "at": 1.5}},
                     quality="Standard SDR at native resolution. Use 1, 2 or 4 samples. Export H.264 or ProRes.",
                     custom=self.custom)
        return guide

    def resolve(self, args, action, size, w, h, frames, fps):
        samples = args.get("samples", 1 if size == "draft" else 4)
        plan = dict(quality="standard", geometry=args.get("geometry", "auto"), lighting=self.lighting,
                    scale="native", samples=samples, output=[w, h], internal=[w, h],
                    frames=frames, format="SDR preview")
        if action == "render":
            codec = args.get("codec", "h264")
            plan.update(fps=fps, codec=codec, format=self.codecs[codec])
        return plan, {"samples": samples}
