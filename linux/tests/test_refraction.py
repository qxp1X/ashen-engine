"""Checks for refraction (glass=refract) on Linux."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SOLID, TINT, REFRACT = range(3)
SIZE = 160


def draw(stage, size=(SIZE, SIZE), samples=1, values=None, source=None, **features):
    from ashen_core import Renderer
    with Renderer(*size, 256, samples, source=source, features=features, values=values) as r:
        return r.render(stage.scene, stage.view).astype(int)


def room(sky=(.7, .7, .7), distance=6, half=.75):
    """An even sky and light without shadows or fog. The picture is 2*half metres wide at the origin."""
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.camera((0, -distance, 0), (0, 0, 0), 2*np.degrees(np.arctan(half/distance)))
    stage.light((0, -1, .3), 1, fog=0, ambient=.6, horizon=sky, zenith=sky)
    return stage


def bar(stage, x=0, y=1, width=.12, color="#c03020"):
    stage.add("box", color, (x, y, -3), (width, .02, 6), roughness=1, shadow=False)


def middle(px, reference):
    """Horizontal centre of what differs from the sky in the middle rows, in pixels."""
    rows = np.abs(px-reference).sum(axis=2)[SIZE//2-4:SIZE//2+4].sum(axis=0).astype(float)
    rows[rows < rows.max()/2] = 0
    return (rows*np.arange(SIZE)).sum()/rows.sum()


def bend(ray, normal, ratio):
    """Snell's law, written down apart from the shader."""
    along = ray-normal*(ray @ normal)
    side = along*ratio
    return side-normal*np.sqrt(1-side @ side)


class Refraction(unittest.TestCase):
    def test_nothing_changes_without_glass(self):
        stage = room()
        bar(stage)
        stage.water(-.5, 20)
        np.testing.assert_array_equal(draw(stage, glass=REFRACT), draw(stage))
        # Brushed metal is not glass. It looks as with tint.
        stage.add("sphere", "#dfaa61", (.3, 0, 0), .3, metallic=.9, brush=.8)
        np.testing.assert_array_equal(draw(stage, glass=REFRACT), draw(stage, glass=TINT))
        stage.add("sphere", "#dfaa61", (-.3, 0, 0), .3, transmission=.9)
        np.testing.assert_array_equal(draw(stage), draw(stage, glass=SOLID))
        self.assertGreater((draw(stage, glass=REFRACT) != draw(stage, glass=TINT)).any(axis=2).mean(), .03)

    def test_a_pane_facing_the_camera_shows_the_view_in_place(self):
        for samples in (1, 4):
            plain, glazed = room(), room()
            for stage in (plain, glazed):
                bar(stage, .13)
            glazed.add("box", "#80c0a0", (0, 0, -1), (2, .02, 2), transmission=1, shadow=False)
            a, b = draw(plain, samples=samples), draw(glazed, samples=samples, glass=REFRACT)
            sky = a[5, 5]
            self.assertAlmostEqual(middle(a, sky), middle(b, b[5, 5]), delta=.5)
            # 2 cm of a medium that keeps its colour after 10 cm, and .96 at the far side.
            from ashen_core import Material
            keep = Material("#80c0a0").linear_rgb()**.2*.96
            passed = sky/255
            passed = -np.log(1-passed**2.2)*keep*.96+.04*np.array([.5, .43, .39])/2+.04*np.array([.81, .94, 1.13])/2
            expected = 255*(1-np.exp(-passed))**(1/2.2)
            np.testing.assert_allclose(b[SIZE//2, 20], expected, atol=4)

    def test_a_tilted_pane_shifts_the_view_by_snells_law(self):
        for turn in (-35, 35):
            thick = .3
            plain, glazed = room(), room()
            for stage in (plain, glazed):
                bar(stage)
            glazed.add("box", "#ffffff", (0, 0, -1), (1.6, thick, 2), rot=(0, 0, turn), transmission=1, shadow=False)
            a, b = draw(plain), draw(glazed, glass=REFRACT)
            normal = np.array([np.sin(np.radians(turn)), -np.cos(np.radians(turn)), 0])
            inside = bend(np.array([0, 1., 0]), normal, 1/1.5)
            travelled = inside*thick/-(inside @ normal)
            # A ray down the middle of the picture leaves this far to the side, so the bar moves the other way.
            offset = travelled[0]*SIZE/(1.5*7/6)
            self.assertGreater(abs(offset), 5)
            moved = middle(b, b[SIZE//2, SIZE//4])-middle(a, a[5, 5])  # the sky, seen through the pane
            self.assertAlmostEqual(moved, -offset, delta=1.5)

    def test_clear_glass_vanishes_in_even_light(self):
        """Any path through colourless glass ends in the same sky, so no pixel may be dark or bright."""
        from studio.direct import Stage
        for shape, scale in (("sphere", .5), ("bottle", 4), ("box", .6), ("cylinder", .5)):
            stage = room()
            stage.add(shape, "#ffffff", (0, 0, 0 if shape == "sphere" else -.4), scale, rot=(10, 0, 25), transmission=1,
                      roughness=1, shadow=False)
            for samples in (1, 4):
                px = draw(stage, samples=samples, glass=REFRACT)
                self.assertGreater(px.min(), 150, shape)  # the sky is 178
                self.assertLess(px.max(), 215, shape)
        self.assertIsInstance(stage, Stage)

    def test_glass_does_not_copy_what_stands_before_it(self):
        plain, glazed = room(), room()
        for stage in (plain, glazed):
            stage.add("sphere", "#ff0000", (.1, -1, 0), .2, roughness=1, shadow=False)
        glazed.add("box", "#ffffff", (0, 0, -.6), (1.2, .3, 1.2), rot=(0, 0, 30), transmission=1, shadow=False)
        red = lambda px: px[..., 0]-px[..., 1] > 60
        a, b = red(draw(plain)), red(draw(glazed, glass=REFRACT))
        self.assertGreater(a.sum(), 500)
        np.testing.assert_array_equal(a, b)

    def test_a_ball_turns_the_view_around(self):
        """A solid ball is a strong lens. What is on the right appears on its left."""
        stage = room()
        bar(stage, .6, 3, .5)
        stage.add("sphere", "#ffffff", (0, 0, 0), .5, transmission=1, shadow=False)
        px = draw(stage, glass=REFRACT)
        red = px[SIZE//2, :, 0]-px[SIZE//2, :, 1] > 40
        left, right = red[SIZE//2-50:SIZE//2].sum(), red[SIZE//2:SIZE//2+50].sum()
        self.assertGreater(left, 5)
        self.assertEqual(right, 0)

    def test_smoke_shows_behind_and_before_glass(self):
        def look(y, glass, smoke=1):
            stage = room(sky=(.15, .15, .15))
            stage.add("box", "#ffffff", (0, 0, -.7), (1.4, .05, 1.4), transmission=1, shadow=False, name="pane")
            stage.add("smoke", "#ffffff", (0, y, -.3), .8, seed=3, name="smoke")
            return draw(stage, glass=glass, smoke=smoke).sum(axis=2)[30:130, 30:130]
        clean = look(1, REFRACT, 0)
        self.assertGreater((look(1, REFRACT)-clean).max(), 60)
        self.assertGreater((look(-1, REFRACT)-clean).max(), 60)
        self.assertLess((look(1, TINT)-look(1, TINT, 0)).max(), 5)

    def test_film_lens_water_and_samples(self):
        stage = room(sky=(.5, .6, .7))
        bar(stage)
        stage.add("bottle", "#a0e0c0", (0, 0, -.45), 3.4, transmission=.97, roughness=.1)
        stage.water(-.46, 20)
        standard = draw(stage, glass=REFRACT)
        np.testing.assert_array_equal(standard, draw(stage, glass=REFRACT))
        for samples, values in ((1, {"subframes": 4}), (4, {"subframes": 8, "aperture": 20, "focus": 6})):
            film = draw(stage, samples=samples, values=values, quality=1, glass=REFRACT)
            self.assertGreater(film[40:120, 40:120].min(), 20)
            tint = draw(stage, samples=samples, values=values, quality=1, glass=TINT)
            self.assertGreater((film != tint).any(axis=2).mean(), .02)

    def test_receipt_names_the_choice(self):
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        with tempfile.TemporaryDirectory() as folder:
            with (patch.object(render, "TAKES", Path(folder)), patch.object(agent, "STORE", Path(folder) / "scenes"),
                  patch.object(agent, "TAKES", Path(folder)), patch.dict(render.SIZES, draft=(64, 36))):
                reply = agent.run("preview", {"scene": "glass", "glass": "refract"}, backend=OpenGLStudio())
                receipt = json.loads(Path(reply["receipt"]).read_text())
        self.assertEqual((receipt["plan"]["glass"], receipt["device"]["features"]["glass"]), ("refract", REFRACT))


if __name__ == "__main__":
    unittest.main()
