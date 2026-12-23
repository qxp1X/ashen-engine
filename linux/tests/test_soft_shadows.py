"""Checks for soft shadows from the lamp of a scene (area_light=soft) on Linux."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

LIT = {"GLSL_SKY": "sky = vec3(0.0);", "GLSL_SURFACE": "rgb = pow(vec3(lit), vec3(1.0/2.2));"}
SUN, DISK, SOFT = range(3)


def renderer(size, light=SOFT, subframes=16, samples=1, hooks=None, aperture=0, **features):
    from ashen_core import Renderer
    from studio.direct import shader
    return Renderer(*size, 1024, samples, source=shader(hooks or {}),
                    values={"subframes": subframes, "aperture": aperture},
                    features={"quality": 1, "area_light": light, **features})


def draw(stage, light=SOFT, size=(96, 96), **options):
    with renderer(size, light, **options) as r:
        picture = r.render(stage.scene, stage.view).astype(int)
        if r.ctx.error != "GL_NO_ERROR":
            raise AssertionError("OpenGL error")
    return picture


def seen(stage, size=(96, 96), **options):
    """How much of the lamp every pixel sees, from 0 to 1. The sky sees nothing."""
    with renderer(size, hooks=LIT, **options) as r:
        r.render(stage.scene, stage.view)
        light = np.frombuffer(r.mean_target.read(components=1, dtype="f4"), "f4")  # before the film curve
    return light.reshape(size[1], size[0])[::-1]


def above(lamp=(-1, 0, 2), radius=.2, high=2):
    """A floor from straight above. The picture is high metres high."""
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.camera((0, -1e-4, 20), (0, 0, 0), np.degrees(2*np.arctan(high/40)))
    stage.light((.3, -.4, .9), 4, (1, 1, 1), ambient=.3, fog=0, area_position=lamp, area_radius=radius)
    stage.add("box", "#bbbbbb", (0, 0, -.1), (30, 30, .1), roughness=1)
    return stage


def penumbra(radius, gap, subframes=16):
    """Metres on the floor from 10 to 90 percent light behind a slab that ends above x = 0, and where half is."""
    stage = above(radius=radius, high=.5)
    stage.add("box", "#bbbbbb", (-3, 0, gap), (6, 6, .004))
    row = seen(stage, (400, 100), subframes=subframes)[50][200:].astype(float)  # the free side of the floor
    x = (np.arange(200)+.5)/200
    assert row[0] < .01 and row[-1] > .99, row[[0, -1]]
    low, half, high = np.interp((.1, .5, .9), np.maximum.accumulate(row), x)
    return high-low, half, row


def expected(radius, gap):
    """The same two numbers from rays past the edge of the slab, for an evenly lit disk that faces the floor there."""
    lamp, end = np.array((-1., 2.)), np.array((0., gap))
    ray = end-lamp
    across = np.array((-ray[1], ray[0]))/np.linalg.norm(ray)
    # 10 percent of a disk lies beyond .687 of its radius.
    ends = [p[0]+(end-p)[0]*p[1]/(p[1]-gap) for p in (lamp+across*radius*s for s in (-.687, 0, .687))]
    return abs(ends[2]-ends[0]), ends[1]


def everything(lamp=(.9, -1.3, 2.1), radius=.3):
    """A head, a glass ball and a box over water with smoke, next to a lamp."""
    from studio.direct import Stage
    from studio.environment import Weather
    s = Stage(0, 1)
    s.camera((0, -1.7, 1.62), (0, 0, 1.52), 38, near=.05)
    s.light((-.5, -.6, .7), 2, ambient=.4, fog=0, area_position=lamp, area_radius=radius)
    s.person((-.32, 0, 0), seed=12)
    s.add("sphere", "#66cc99", (.14, 0, 1.55), .13, transmission=.9, thickness=.03)
    s.add("box", "#998877", (.3, .5, 1.3), (.5, .1, .1), grain=.3)
    smoke = Weather({"shape": "smoke", "count": 120, "seed": 3}).at(1.5, (.2, 0), 1)
    s.add(smoke, "#c9cdd2", (.02, -.25, 1.3), 1, shadow=False)
    s.water(1.24, 20)
    return s


class SoftShadows(unittest.TestCase):
    def test_penumbra_grows_with_the_lamp_and_with_the_distance(self):
        widths = {}
        for radius, gap in ((.1, .5), (.2, .5), (.4, .5), (.2, .1), (.2, .25)):
            with self.subTest(radius=radius, gap=gap):
                width, middle, row = penumbra(radius, gap)
                wide, half = expected(radius, gap)
                widths[radius, gap] = width
                self.assertAlmostEqual(width, wide, delta=.1*wide+.005)  # half a texel of the shadow map
                self.assertAlmostEqual(middle, half, delta=.01+.1*wide)
                self.assertGreater(np.diff(row).min(), -.01)  # lighter all the way
                self.assertLess(np.diff(row).max(), .02+2.5*.8/(wide*200))  # without steps
        self.assertLess(widths[.1, .5]*1.6, widths[.2, .5])
        self.assertLess(widths[.2, .5]*1.6, widths[.4, .5])
        self.assertLess(widths[.2, .1]*1.6, widths[.2, .25])
        self.assertLess(widths[.2, .25]*1.6, widths[.2, .5])

    def test_a_tiny_lamp_has_a_hard_shadow(self):
        for gap in (.1, .5):
            width, middle, _ = penumbra(.001, gap)
            self.assertLess(width, .02)  # four of these pixels
            self.assertAlmostEqual(middle, expected(.001, gap)[1], delta=.006)

    def test_no_lamp_is_the_hard_shadow_of_the_sun(self):
        for radius in (0, .2):
            stage = above(radius=radius)
            stage.add("sphere", "#cc7722", (-.4, 0, .5), .2)
            self.assertEqual((draw(stage) == draw(stage, SUN)).all(), radius == 0)

    def test_light_without_shadows_is_the_same_as_with_disk(self):
        stage = above((-1, .5, 2), .3)
        stage.add("sphere", "#cc7722", (.4, -.2, .4), .2, shadow=False)
        self.assertLess(np.abs(draw(stage)-draw(stage, DISK)).max(), 6)

    def test_lit_surfaces_have_no_speckles(self):
        from studio.direct import Stage
        for name, lamp, radius in (("low", (-6, 0, .5), .05), ("high", (0, 0, 6), .4), ("far", (-60, 20, 50), 5)):
            with self.subTest(name):
                self.assertGreater(seen(above(lamp, radius, high=8)).min(), .995)
        ball = Stage(0, 1)  # no floor: nothing may darken the side that faces the lamp
        ball.camera((-1, -2, 1), (0, 0, 0), 30)
        ball.light((.3, -.4, .9), 4, area_position=(-1, -2, 1.5), area_radius=.2, fog=0)
        ball.add("sphere", "#cc7722", (0, 0, 0), .4)
        shown = seen(ball)[30:66, 30:66]
        self.assertGreater(shown.min(), .99)

    def test_no_light_leaks(self):
        stage = above((-1, 0, 2), .2)
        stage.add("box", "#bbbbbb", (.1, 0, 0), (.4, .4, .4))
        behind = seen(stage, (200, 200))[90:110, 131:139]  # the floor right behind a box that stands on it
        self.assertLess(behind.max(), .02)
        room = above((0, 0, 1), .2)  # the lamp stands outside of a closed box, the camera inside
        room.camera((0, .5, 1), (0, 3, 1), 70)
        for at, scale in (((0, 1.5, -.1), (4, 3, .1)), ((0, 1.5, 2), (4, 3, .1)), ((-2, 1.5, 0), (.1, 3, 2)),
                          ((2, 1.5, 0), (.1, 3, 2)), ((0, .4, 0), (4, .05, 2)), ((0, 3, 0), (4, .1, 2))):
            room.add("box", "#bbbbbb", at, scale)
        self.assertLess(seen(room).max(), .01)

    def test_a_bulb_does_not_hide_its_own_light(self):
        stage, floor = above(radius=.2), np.s_[:, 40:]  # right of the lamp
        stage.add("sphere", "#ffffff", (-1, 0, 2), .2, emission=3)
        self.assertEqual(seen(stage)[floor].min(), 1)
        stage.add("sphere", "#ffffff", (-1, 0, 2), .5)  # a closed shade does
        self.assertEqual(seen(stage)[floor].max(), 0)

    def test_a_lamp_amid_the_scene_throws_shadows_all_around(self):
        from studio.direct import Stage
        for way in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (.7, .7, 0), (.5, -.6, .6)):
            with self.subTest(way):
                way = np.array(way)/np.linalg.norm(way)
                stage = Stage(0, 1)
                up = 5 if abs(way[2]) < .9 else 5.001
                stage.camera(tuple(way*1.8+(0, .001*(up > 5), 0)), tuple(way*3), 50, near=.01)
                stage.light((.3, -.4, .9), 4, area_position=(0, 0, 0), area_radius=.1, fog=0)
                for axis in range(3):  # walls on all six sides
                    for side in (-1, 1):
                        at, scale = np.zeros(3), np.full(3, 6.2)
                        at[axis], scale[axis] = 3*side, .1
                        stage.add("box", "#bbbbbb", tuple(at-(0, 0, scale[2]/2)), tuple(scale))
                stage.add("sphere", "#cc7722", tuple(way*1.4), .15)  # behind the camera
                light = seen(stage)
                self.assertLess(light[44:52, 44:52].max(), .02)
                self.assertGreater(light[:4].min(), .97)

    def test_works_with_all_other_options(self):
        stage = everything()
        switches = dict(figures=1, smoke=1)
        for glass in (1, 2):
            for samples, options in ((1, {}), (4, {"subframes": 4}), (1, {"aperture": 40})):
                with self.subTest(glass=glass, samples=samples, **options):
                    settings = dict(samples=samples, glass=glass, **switches, **options)
                    picture = draw(stage, **settings)
                    np.testing.assert_array_equal(picture, draw(stage, **settings))
                    gap = np.abs(picture-draw(stage, DISK, **settings)).max(axis=2)
                    self.assertGreater((gap > 8).mean(), .005)  # other shadows
                    self.assertLess(gap.mean(), 20)  # and the same light

    def test_steady_under_a_moving_camera(self):
        """The edge of a shadow stays where it is on the floor."""
        middles = []
        for x in (0, .0013, .0029, .0041):
            stage = above(radius=.05)
            stage.camera((x, -1e-4, 20), (x, 0, 0), np.degrees(2*np.arctan(.5/40)))
            stage.add("box", "#bbbbbb", (-3, 0, .4), (6, 6, .004))
            row = seen(stage, (400, 100))[50][200:].astype(float)
            middles.append(np.interp(.5, np.maximum.accumulate(row), (np.arange(200)+.5)/200+x))
        self.assertLess(np.ptp(middles), .001)

    def test_needs_film(self):
        from ashen_core import Renderer
        from studio.opengl import OpenGLStudio
        from studio.schema import Problem
        with self.assertRaisesRegex(ValueError, "film"):
            Renderer(8, 8, 8, 1, features={"area_light": SOFT})
        resolve = lambda **args: OpenGLStudio().resolve(args, "still", "draft", 64, 36, 1, 24)[0]
        for args in ({}, {"quality": "standard"}):
            with self.assertRaises(Problem) as caught:
                resolve(area_light="soft", **args)
            self.assertEqual(caught.exception.path, "area_light")
            self.assertNotIn("\n", str(caught.exception))
        self.assertEqual(resolve(area_light="soft", quality="film")["subframes"], 16)
        self.assertEqual(resolve(area_light="soft", subframes=8)["subframes"], 8)

    def test_receipt_names_the_choice(self):
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        with tempfile.TemporaryDirectory() as folder:
            with (patch.object(render, "TAKES", Path(folder)), patch.object(agent, "STORE", Path(folder) / "scenes"),
                  patch.object(agent, "TAKES", Path(folder)), patch.dict(render.SIZES, draft=(64, 36))):
                choice = {"scene": "glass", "area_light": "soft", "quality": "film", "subframes": 4}
                reply = agent.run("preview", choice, backend=OpenGLStudio())
                receipt = json.loads(Path(reply["receipt"]).read_text())
        self.assertEqual((receipt["plan"]["area_light"], receipt["device"]["features"]["area_light"]), ("soft", SOFT))


if __name__ == "__main__":
    unittest.main()
