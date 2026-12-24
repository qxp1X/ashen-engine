"""Checks for tinted glass and brushed metal (glass=tint) on Linux."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


def draw(stage, source=None, size=(96, 96), **features):
    from ashen_core import Renderer
    with Renderer(*size, 512, 1, source=source, features=features) as r:
        return r.render(stage.scene, stage.view).astype(int)


def ball(color="#66cc99", distance=4, **material):
    """A unit ball in the middle of the picture under a high, even sky."""
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.camera((0, -distance, 0), (0, 0, 0), 2*np.degrees(np.arctan(1.2/distance)))
    stage.light((.3, -1, .5), 2, fog=0, ambient=.3, horizon=(.7, .7, .7), zenith=(.7, .7, .7))
    stage.add("sphere", color, (0, 0, 0), 1, **material)
    return stage


class Glass(unittest.TestCase):
    def test_off_is_the_default_picture(self):
        # Glass changes the whole ball, brushing at this distance only its highlight.
        for stage, share in ((ball(transmission=.9, thickness=.05), .4), (ball(metallic=.9, brush=.8), .05)):
            np.testing.assert_array_equal(draw(stage), draw(stage, glass=0))
            self.assertGreater((draw(stage, glass=1) != draw(stage)).any(axis=2).mean(), share)

    def test_plain_materials_do_not_change(self):
        """Thickness alone does nothing. Only transmission and brush switch the new shading on."""
        for material in ({}, {"thickness": .1}, {"metallic": .8, "roughness": .2, "emission": .3}):
            stage = ball(transmission=0, brush=0, **material)
            np.testing.assert_array_equal(draw(stage, glass=1), draw(stage))

    def test_more_thickness_is_darker_and_deeper_in_colour(self):
        middle = [draw(ball(transmission=1, thickness=t), glass=1)[40:56, 40:56].mean(axis=(0, 1))
                  for t in (.004, .05, .2)]
        for thin, thick in zip(middle, middle[1:]):
            self.assertLess(thick.sum(), thin.sum()-20)
            self.assertGreater(thick[1]-thick[0], thin[1]-thin[0])  # greener

    def test_rim_reflects_more_than_the_middle(self):
        px = draw(ball("#101010", transmission=1, thickness=.1), glass=1).sum(axis=2)
        self.assertGreater(px[48, 9:12].max(), px[44:52, 44:52].mean()+100)

    def test_packed_values_arrive_exactly(self):
        from studio.direct import shader
        source = shader({"GLSL_SURFACE": "rgb = vec3(optics.xy, optics.z*4.0);"})
        for shadow in (True, False):
            stage = ball(transmission=.4, brush=.8, thickness=.123, shadow=shadow)
            np.testing.assert_allclose(draw(stage, source, glass=1)[48, 48], (102, 204, .492*255), atol=1)

    def test_flatten_adds_the_column_only_on_request(self):
        """Warp reads the 15 default columns by position."""
        from studio.flatten import flatten
        stage = ball(transmission=.4, brush=.8, thickness=.123)
        stage.swarm("box", [(0, 0, 2), (0, 0, 3)], shadow=False)
        stage.person((3, 0, 0))
        plain, casters = flatten(stage.scene)
        for local, width in ((False, 16), (True, 19)):
            rows, same = flatten(stage.scene, True, local, optics=True)
            self.assertEqual((plain.shape[1], rows.shape[1]), (15, width))
            np.testing.assert_array_equal(rows[:, :15], plain)
            np.testing.assert_array_equal(same, casters)
            self.assertEqual(set(rows[:, -1]), {102+256*204+65536*123, -1, 0})
            if local:
                np.testing.assert_array_equal(rows[:, 15:18], flatten(stage.scene, True, True)[0][:, 15:])

    def test_brush_stretches_the_highlight(self):
        """Upright brushing runs around the ball, so the highlight grows along its height."""
        from studio.direct import shader
        source = shader({"GLSL_SKY": "sky = vec3(0.0);", "GLSL_SURFACE": "rgb = vec3(shine);"})
        def shape(brush):
            px = draw(ball(metallic=1, roughness=.3, brush=brush), source, (192, 192), glass=1)[..., 0]
            y, x = np.nonzero(px > px.max()/2)
            return np.ptp(y)/np.ptp(x)
        self.assertGreater(shape(.9), 1.8)
        self.assertLess(shape(1/255), 1.3)

    def test_grooves_fade_before_they_shimmer(self):
        def contrast(size):
            from studio.direct import Stage
            stage = Stage(0, 1)
            stage.camera((0, -10*size, size/2), (0, 0, size/2), 2*np.degrees(np.arctan(.04)))
            stage.light((0, -1, .2), 1, fog=0)
            stage.add("cylinder", "#dfaa61", (0, 0, 0), size, metallic=.9, brush=1, roughness=.9)
            px = draw(stage, glass=1).sum(axis=2)
            return np.abs(np.diff(px, 2, axis=0))[20:76, 40:56].mean()
        self.assertGreater(contrast(.02), 1)  # .2 mm per pixel, a groove every 2.3 mm
        self.assertLess(contrast(1), .5)      # 8 mm per pixel

    def test_works_with_every_other_switch_and_local_hooks(self):
        from studio.direct import shader
        source = shader({"SURFACE": "rgb *= .5+.5*abs(in.local);"})
        stage = ball(transmission=.9, brush=.5)
        stage.scene.area_position, stage.scene.area_radius = (1, -2, 2), .4
        stage.person((1.6, 0, -1))
        for hook in (None, source):
            px = draw(stage, hook, figures=1, area_light=1, glass=1)
            self.assertGreater(px.std(), 10)

    def test_names_of_the_hooks_stay_free(self):
        """A SURFACE hook may write clear and mark, and a POST hook may read mark, with any glass."""
        from studio.direct import shader
        source = shader({"SURFACE": "clear = .5f; mark = 1.f;", "POST": "color += mark*0.f;"})
        stage = ball(transmission=.9, thickness=.05)
        for glass in (0, 1, 2):
            np.testing.assert_array_equal(draw(stage, source, glass=glass), draw(stage, glass=glass))

    def test_receipt_names_the_choice(self):
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        with tempfile.TemporaryDirectory() as folder:
            with (patch.object(render, "TAKES", Path(folder)), patch.object(agent, "STORE", Path(folder) / "scenes"),
                  patch.object(agent, "TAKES", Path(folder)), patch.dict(render.SIZES, draft=(64, 36))):
                reply = agent.run("preview", {"scene": "glass", "glass": "tint"}, backend=OpenGLStudio())
                receipt = json.loads(Path(reply["receipt"]).read_text())
                self.assertTrue(agent.tool_result("ashen_preview", {"scene": "glass", "glass": "bend"},
                                                  backend=OpenGLStudio())["isError"])
        self.assertEqual((receipt["plan"]["glass"], receipt["device"]["features"]["glass"]), ("tint", 1))


if __name__ == "__main__":
    unittest.main()
