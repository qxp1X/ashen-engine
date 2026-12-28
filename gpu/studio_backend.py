"""Connect Warp to Studio without probing Metal on a headless worker.

Modified 2026-12-28 by qxp1X, unofficial Linux work: lamps and shader hooks stop with a message before the first
frame.
"""
from functools import partial

from studio.flatten import plain_finish
from studio.headless import HeadlessStudio
from studio.render import render
from studio.schema import Problem
from backend import LAMPS, Renderer, check_atmosphere, device_for
from video import stream


def check_scene(scene):
    check_atmosphere(scene)
    for item in scene.objects:
        if getattr(item.material, "matter", 0):
            plain_finish(item.material)


class WarpStudio(HeadlessStudio):
    name = "ashen-warp"
    lighting = "direct"
    custom = "Use python -I -B gpu shot FILE.py for trusted Python geometry without Metal hooks."

    def __init__(self, device):
        self.device = device

    def render(self, shot, action, args, revision):
        if getattr(shot, "cities", None):
            raise ValueError("Use the OpenGL or Metal renderer for a city with streets and rooms")
        if shot.data.get("lamps"):                    # said in a plan too. A Python shot shows its lamps only once it draws
            raise Problem("lamps", LAMPS)
        # Reuse the camera survey for movies. A script can introduce effects later,
        # so the renderer also checks each actual view before drawing it.
        data = shot.data
        recipes = bool(getattr(shot, "fields", set()) & {"made", "top", "wear"} or
                       any(m.keys() & {"made", "top", "wear"} for m in data.get("materials", {}).values()))
        nature = (getattr(shot, "calls", set()) & {"volume", "water", "weather", "world", "season", "land"}
                  or data.keys() & {"volumes", "water", "weather", "world", "season"})
        if hasattr(shot, "find_cuts") and action == "render" and "cuts" not in data:
            shot.find_cuts(check_scene if recipes else check_atmosphere)
        elif nature or recipes:
            at = args.get("at", 0)
            times = at if isinstance(at, list) else [at]
            if action == "render":
                times = [0, *(cut["at"] for cut in data.get("cuts", ()))]
            for t in times:
                check_scene(shot.frame(t, raw=True, still=True)[0])
        return render(shot, action, args, revision, renderer_type=partial(Renderer, device=self.device),
                      writer=stream, resolve_settings=partial(self.resolve, recipes=recipes))

    def resolve(self, args, action, size, w, h, frames, fps, *, recipes=False):
        plan, settings = super().resolve(args, action, size, w, h, frames, fps)
        if recipes:
            plan["materials"] = "Recipes use average color and finish. Use OpenGL or Metal for texture and relief"
        settings["reuse_meshes"] = args.get("reuse", True)
        return plan, settings

    def capabilities(self):
        device = device_for(self.device)
        return dict(super().capabilities(), device=device.name, backend="CUDA" if device.is_cuda else "CPU",
                    samples=[1, 2, 4])
