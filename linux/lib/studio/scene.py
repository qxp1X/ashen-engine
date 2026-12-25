"""Scenes on Linux: mac/studio/scene.py with a lens that can follow a subject. focus.py finds it.

Added 2026-12-25 by qxp1X, unofficial Linux work. The module below takes the place of this one in studio.scene.
"""
import importlib.util
from pathlib import Path
import sys

_spec = importlib.util.spec_from_file_location(__name__, Path(__file__).resolve().parents[3] / "mac/studio/scene.py")
_scene = importlib.util.module_from_spec(_spec)
sys.modules[__name__] = _scene
_spec.loader.exec_module(_scene)
_Shot, _framing = _scene.Shot, _scene.framing


class Shot(_Shot):
    follows = True
    follow = None  # set for a scene that names a subject

    def __init__(self, data, ready=None):
        super().__init__(data, ready)
        if any("subject" in view for view in (data["camera"], *data.get("views", {}).values())):
            from .focus import Follow
            self.follow = Follow(self)

    def plain(self, time):
        """A frame as it is before the lens looks for its subject."""
        return super().frame(time)

    def frame(self, time, frozen=None):
        scene, camera = super().frame(time, frozen)
        return scene, self.follow.aim(scene, camera, time) if self.follow else camera


def framing(shot, scene, camera, aspect):
    report = _framing(shot, scene, camera, aspect)
    for name, words in getattr(scene, "in_focus", {}).items():
        report[name]["focus"] = words
    return report


_scene.Shot, _scene.framing = Shot, framing
