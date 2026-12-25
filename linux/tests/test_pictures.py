"""Pictures on Linux: what a panel shows without a graphics card, and the way from a picture to a figure that walks.
Every picture here is made by the test itself.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from copy import copy
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RED, GREEN, BLUE, WHITE = (200, 20, 20), (20, 200, 20), (20, 20, 200), (200, 200, 200)


def quarters(side=64):
    """Red and green above, blue and white below."""
    a = np.zeros((side, side, 3), "u1")
    k = side//2
    a[:k, :k], a[:k, k:], a[k:, :k], a[k:, k:] = RED, GREEN, BLUE, WHITE
    return a


def draw(stage, size=(96, 96), samples=1, **options):
    from ashen_core import Renderer
    from studio.direct import shader
    with Renderer(*size, 256, samples, source=shader({"GLSL_SURFACE": "rgb = coreGamma(base);"}), **options) as r:
        picture = r.render(stage.scene, stage.view).astype(int)
        assert r.ctx.error == "GL_NO_ERROR"
    return picture


class Panels(unittest.TestCase):
    """llvmpipe read where a picture lies as nothing, and drew a grey panel without a word."""

    CORNERS = (30, 32), (30, 64), (66, 32), (66, 64)

    def stage(self, *panels):
        from studio.direct import Stage
        s = Stage(0, 4)
        s.camera((0, -6, 1), (0, 0, 1), 24)
        s.light((0, -1, .3), 1.6, ambient=.4, fog=0, horizon=(.5, .5, .5), zenith=(.5, .5, .5))
        for source, options in panels:
            s.picture(source, **{"width": 2, **options})
        return s

    def assertColor(self, seen, color, off=10):
        self.assertLessEqual(np.abs(np.asarray(seen)-color).max(), off, f"{seen} is not {color}")

    def test_a_panel_shows_its_picture_upright(self):
        look = draw(self.stage((quarters(), {})))
        for at, color in zip(self.CORNERS, (RED, GREEN, BLUE, WHITE)):
            self.assertColor(look[at], color)

    def test_what_lies_behind_a_cut_out_shows_through_its_hole(self):
        front = np.dstack((quarters(), np.full((64, 64), 255, "u1")))
        front[:32, :32, 3] = 0
        look = draw(self.stage((np.full((8, 8, 3), WHITE, "u1"), dict(pos=(0, .5, 0))), (front, {})), samples=4)
        for at, color in zip(self.CORNERS, (WHITE, GREEN, BLUE, WHITE)):
            self.assertColor(look[at], color)

    def test_two_soft_panels_do_not_cover_the_same_samples(self):
        """Each layer picks its samples by its triangle's number, which counts from the start of its own mesh."""
        veil = np.dstack((np.full((64, 64, 3), RED, "u1"), np.full((64, 64), 128, "u1")))
        look = draw(self.stage((np.full((8, 8, 3), BLUE, "u1"), dict(pos=(0, .5, 0))), (veil, {})), samples=4)[24:72, 28:68].reshape(-1, 3).mean(0)
        self.assertGreater(look[0], 70)
        self.assertGreater(look[2], 70)

    def test_a_picture_that_keeps_its_own_light_shows_its_colours(self):
        """The finish of figures and places. Its colour comes from the picture, not only from the material."""
        from studio.scene import pictured
        s = self.stage()
        from studio.pictures import panel
        layer = copy(panel(quarters(), 2))
        layer.alive = 8
        s.scene.add(layer, pictured(), casts_shadow=False)
        from ashen_core import Renderer
        from studio.direct import shader
        with Renderer(96, 96, 256, 1, source=shader({})) as r:
            look = r.render(s.scene, s.view).astype(int)
        for at, color in zip(self.CORNERS, (RED, GREEN, BLUE, WHITE)):
            self.assertColor(look[at], color, 14)


if __name__ == "__main__":
    unittest.main()
