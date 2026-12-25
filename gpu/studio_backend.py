"""Connect Warp to Studio without probing Metal on a headless worker.

Modified 2026-12-25 by qxp1X, unofficial Linux work: a scene with lamps, pictures, places or models from files stops
before the first frame.
"""
from functools import partial

from studio.headless import HeadlessStudio
from studio.schema import Problem
from backend import LAMPS, PICTURES, Renderer, device_for
from video import stream


class WarpStudio(HeadlessStudio):
    name = "ashen-warp"
    lighting = "direct"
    custom = "Use python -I -B gpu shot FILE.py for trusted Python geometry without Metal hooks."

    def __init__(self, device):
        self.device = device
        super().__init__(partial(Renderer, device=device), stream)
        self.draw, self.render = self.render, self.checked

    def checked(self, shot, action, args, revision):
        """Name the field in a plan too. A Python shot shows what it holds only once it draws."""
        if shot.data.get("lamps"):
            raise Problem("$.lamps", LAMPS)
        for name, item in (shot.data.get("objects") or {}).items():
            if item["shape"] in ("model", "picture", "place"):
                raise Problem(f"$.objects.{name}", PICTURES)
        return self.draw(shot, action, args, revision)

    def resolve(self, args, action, size, w, h, frames, fps):
        plan, settings = super().resolve(args, action, size, w, h, frames, fps)
        settings["reuse_meshes"] = args.get("reuse", True)
        return plan, settings

    def capabilities(self):
        device = device_for(self.device)
        return dict(super().capabilities(), device=device.name, backend="CUDA" if device.is_cuda else "CPU",
                    samples=[1, 2, 4])
