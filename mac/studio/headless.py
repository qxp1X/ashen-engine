"""Shared SDR settings for the standalone OpenGL and Warp launchers."""
from functools import partial

from frame_rates import STUDIO_FPS
from .flatten import LAMPS
from .quality import CODECS, OPTIONS
from .render import render
from .schema import Problem, choice


class HeadlessStudio:
    codecs = {key: CODECS[key] for key in ("h264", "prores")}
    options = {key: OPTIONS[key] for key in ("geometry", "samples", "dry_run")}
    options["quality"] = choice("standard")

    def __init__(self, renderer, writer):
        self.draw = partial(render, renderer_type=renderer, writer=writer, resolve_settings=self.resolve)

    def render(self, shot, action, args, revision):
        """Draw, or name the field that this renderer does not know. A Python shot shows its lamps in flatten()."""
        if shot.data.get("lamps"):
            raise Problem("lamps", LAMPS)
        return self.draw(shot, action, args, revision)

    def capabilities(self):
        return dict(codecs=self.codecs, presets=["standard"], frame_rates=list(STUDIO_FPS),
                    suggested_render={"quality": "standard", "codec": "h264"})

    def guide(self, base):
        guide = {k: v for k, v in base.items() if k not in ("film", "direct")}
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
