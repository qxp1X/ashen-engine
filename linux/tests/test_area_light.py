"""Checks for the area light (area_light=disk) on Linux."""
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


def room(position=(.6, -.8, 1.6), radius=.3, *, direction=(.5, -.6, .8), power=3):
    """A ball and a grainy box on a floor under a lamp."""
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.camera((0, -4, 1.6), (0, 0, .5), 40)
    stage.light(direction, power, ambient=.2, area_position=position, area_radius=radius)
    stage.add("box", "#998877", (0, 0, -.1), (6, 6, .1), roughness=.9)
    stage.add("sphere", "#cc7722", (-.5, 0, .5), .5, roughness=.3)
    stage.add("box", "#4488aa", (.8, .2, 0), .5, grain=.5, metallic=.5)
    return stage


class AreaLight(unittest.TestCase):
    def test_off_is_the_default_picture(self):
        np.testing.assert_array_equal(draw(room()), draw(room(), area_light=0))

    def test_no_lamp_is_the_sun(self):
        for stage in (room(radius=0), room((0, 0, 0), 0)):
            np.testing.assert_array_equal(draw(stage, area_light=1), draw(stage))
        self.assertGreater((draw(room(), area_light=1) != draw(room())).any(axis=2).mean(), .5)

    def test_brightness_follows_distance_and_radius(self):
        """A flat matte patch under the lamp gets power/(d*d+r*r)."""
        from studio.direct import Stage
        def light_at(distance, radius):
            stage = Stage(0, 1)
            stage.camera((0, -3, 1.5), (0, 0, 0), 5)
            stage.light((0, 0, 1), 2, (1, 1, 1), ambient=0, fog=0,
                        area_position=(0, 0, distance), area_radius=radius)
            stage.add("box", "#bbbbbb", (0, 0, -.1), (4, 4, .1), roughness=1, shadow=False)
            shown = draw(stage, area_light=1)[44:52, 44:52].mean()/255
            return -np.log(1-shown**2.2)  # undo the tone curve
        near = light_at(1, .1)
        for distance, radius in ((1.5, .1), (2.5, .1), (1, 1), (2, 1.5)):
            expected = near*(1+.1**2)/(distance**2+radius**2)
            self.assertAlmostEqual(light_at(distance, radius)/expected, 1, delta=.04)

    def test_light_comes_from_the_lamp(self):
        """The bright side of the ball follows the lamp, not the direction of the sun."""
        left, right = (draw(room((x, -1.2, 1), .2, direction=(0, -1, .5)), area_light=1).sum(axis=2) for x in (-2, 1.2))
        ball = np.s_[40:62, 26:46]
        half = lambda px: px[ball][:, :8].mean()-px[ball][:, -8:].mean()
        self.assertGreater(half(left), 40)
        self.assertLess(half(right), -40)

    def test_a_wider_lamp_widens_the_highlight(self):
        from studio.direct import shader
        source = shader({"GLSL_SKY": "sky = vec3(0.0);", "GLSL_SURFACE": "rgb = vec3(step(.5*(power+2.0)/(sharp+2.0), shine));"})
        small, large = ((draw(room(radius=r), source, area_light=1)[..., 0] == 255).sum() for r in (.05, .8))
        self.assertGreater(large, 1.5*small)

    def test_no_stepped_edge_where_the_sun_would_set(self):
        """Surfaces turned away from the sun are lit by the lamp alone."""
        from studio.direct import shader
        source = shader({"GLSL_SKY": "sky = vec3(0.0);",
                         "GLSL_SURFACE": "rgb = vec3(lit, dot(n, view.directionAndPower.xyz) < 0.0 ? 1.0 : 0.0, 1.0);"})
        px = draw(room(direction=(1, -.2, .3)), source, area_light=1)
        turned = (px[..., 1] == 255) & (px[..., 2] == 255)
        self.assertGreater(turned.sum(), 50)
        self.assertEqual(px[turned][:, 0].min(), 255)
        self.assertLess(px[px[..., 2] == 255][:, 0].min(), 60)  # cast shadows are still there

    def test_characters_take_the_lamp_too(self):
        from studio.direct import Stage
        stage = Stage(0, 1)
        stage.camera((.1, -.8, 1.64), (0, 0, 1.62), 25)
        stage.light((.6, -.6, .5), 1, area_position=(.7, -.8, 1.9), area_radius=.3)
        stage.person(seed=12)
        sun, lamp = (draw(stage, figures=1, area_light=on) for on in (0, 1))
        self.assertGreater((sun != lamp).any(axis=2).mean(), .2)
        self.assertGreater(lamp.std(), 10)

    def test_receipt_names_the_choice(self):
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        with tempfile.TemporaryDirectory() as folder:
            with (patch.object(render, "TAKES", Path(folder)), patch.object(agent, "STORE", Path(folder) / "scenes"),
                  patch.object(agent, "TAKES", Path(folder)), patch.dict(render.SIZES, draft=(64, 36))):
                reply = agent.run("preview", {"scene": "glass", "area_light": "disk"}, backend=OpenGLStudio())
                receipt = json.loads(Path(reply["receipt"]).read_text())
        self.assertEqual((receipt["plan"]["area_light"], receipt["device"]["features"]["area_light"]), ("disk", 1))


if __name__ == "__main__":
    unittest.main()
