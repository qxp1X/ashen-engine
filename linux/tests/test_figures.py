"""Checks for character shading (figures=shaded) on Linux."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SKIN, LIP, HAIR, EYE, FABRIC, LEATHER, INK = range(-1, -8, -1)


def draw(stage, source=None, size=(96, 96), **features):
    from ashen_core import Renderer
    with Renderer(*size, 512, 1, source=source, features=features) as r:
        return r.render(stage.scene, stage.view).astype(int)


def quad(kind, reach, color=(.2, .4, .1)):
    """A square facing the camera, without a shadow. Its surface coordinates run from -reach to reach."""
    from studio.direct import Stage
    from studio.sculpt import Figure
    corners = np.array([(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)], "f4")
    surface = np.array([(*color, x*reach, z*reach, kind) for x, _, z in corners], "f4")
    mesh = Figure(corners, np.tile(np.array([0, -1, 0], "f4"), (4, 1)), surface, np.array([0, 1, 2, 0, 2, 3], np.uint32))
    stage = Stage(0, 1)
    stage.camera((0, -10, 0), (0, 0, 0), 2*np.degrees(np.arctan(.1)))
    stage.light((.3, -1, .4), fog=0)
    stage.add(mesh, shadow=False)
    return stage


def props():
    """Everything but a person: metal, grain, glow, a swarm and water."""
    from studio.direct import Stage
    stage = Stage(1, 2)
    stage.camera((0, -5, 2), (0, 0, .5), 45)
    stage.light(clouds=.4)
    stage.add("sphere", "#cc7722", (-1, 0, .7), .6, metallic=.8, roughness=.2)
    stage.add("box", "#55aa77", (1, 0, .2), .8, grain=.6, emission=.2)
    stage.swarm("box", [(0, -1, .3), (0, 1, .4)], scale=.3, color="#8855cc", metallic=.4)
    stage.water(0, 20)
    return stage


def person():
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.camera((.1, -.8, 1.64), (0, 0, 1.62), 25)
    stage.light((.78, -.59, .44), 2.3, ambient=.6)
    stage.person(seed=12, skin="#bd8164", hair="#2f201d", eyes="#496f64")
    return stage


class Figures(unittest.TestCase):
    def test_off_is_the_default_picture(self):
        for stage in (person(), props()):
            np.testing.assert_array_equal(draw(stage), draw(stage, figures=0))

    def test_only_characters_change(self):
        from ashen_core import Renderer
        np.testing.assert_array_equal(draw(props(), figures=1), draw(props()))
        with Renderer(8, 8, 8, 1, features={"figures": 1}) as r:
            for stage, needed in ((props(), 0), (person(), 1), (props(), 0)):
                r.render(stage.scene, stage.view)
                self.assertIs(r.programs["surface"], r._program("surface", figures=needed))
        self.assertGreater((draw(person(), figures=1) != draw(person())).any(axis=2).mean(), .1)

    def test_flatten_keeps_its_columns(self):
        """Warp reads the 15 default columns by position."""
        from studio.flatten import flatten
        scene = person().scene
        plain, casters = flatten(scene)
        raw, same = flatten(scene, figures=True)
        self.assertEqual((plain.shape[1], raw.shape), (15, plain.shape))
        self.assertGreaterEqual(plain[:, 11].min(), 0)
        self.assertEqual(set(np.round(raw[:, 11])) & {SKIN, LIP, HAIR, EYE, FABRIC}, {SKIN, LIP, HAIR, EYE, FABRIC})
        np.testing.assert_array_equal(casters, same)
        keep = [*range(6), 12, 13, 14]
        np.testing.assert_array_equal(plain[:, keep], raw[:, keep])

    def test_eye_has_a_pupil_an_iris_and_a_white(self):
        """Iris units: the pupil ends at .38, the iris at 1."""
        eye = draw(quad(EYE, 1.5), figures=1, size=(192, 192))
        y, x = np.mgrid[:192, :192]
        r = np.hypot(x-95.5, y-95.5)/96*1.5
        ring = lambda low, high: np.median(eye[(r > low) & (r < high)], axis=0)
        pupil, iris, white = ring(0, .25), ring(.5, .8), ring(1.15, 1.4)
        self.assertLess(pupil.max(), white.min()/3)  # black but for the broad shine of the cornea
        self.assertGreater(iris[1], iris[0]+15)  # the green of the surface colour
        self.assertGreater(iris[1], 2*pupil.max())
        self.assertGreater(white.min(), iris.max())
        self.assertLess(np.ptp(white), 30)

    def test_hair_has_strands_along_one_direction(self):
        hair = draw(quad(HAIR, 4), figures=1).sum(axis=2)
        across, along = np.abs(np.diff(hair, axis=1)).mean(), np.abs(np.diff(hair, axis=0)).mean()
        self.assertGreater(across, 5)
        self.assertGreater(across, 1.5*along)

    def test_fabric_weave_fades_before_it_shimmers(self):
        contrast = lambda reach: np.abs(np.diff(draw(quad(FABRIC, reach), figures=1).sum(axis=2), axis=1)).mean()
        self.assertGreater(contrast(4), 1)   # .08 mm per pixel
        self.assertLess(contrast(60), .3)    # 1.25 mm per pixel, coarser than a thread

    def test_soft_shadow_clears_speckle_from_skin(self):
        """False shadow dots stand out from their neighbours. Count them where the face looks at the light."""
        from scipy.ndimage import median_filter
        from studio.direct import shader
        stage, size = person(), (256, 256)
        hook = lambda mask: shader({"GLSL_SKY": "sky = vec3(0.0);",
                                    "GLSL_SURFACE": f"rgb = vec3(lit, {mask}, dot(n, light) > .3 ? 1.0 : 0.0);"})
        shaded = draw(stage, hook("round(fragIn.finish.z) == -1.0 ? 1.0 : 0.0"), size, figures=1)
        matte = draw(stage, hook("0.0"), size)
        skin = (shaded[..., 1] == 255) & (shaded[..., 2] == 255)
        self.assertGreater(skin.sum(), 5000)
        dots = [(np.abs(px[..., 0]-median_filter(px[..., 0], 3))[skin] > 60).mean() for px in (matte, shaded)]
        self.assertGreater(dots[0], .01)
        self.assertLess(dots[1], dots[0]/2)

    def test_receipt_names_the_choice(self):
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        with tempfile.TemporaryDirectory() as folder:
            with (patch.object(render, "TAKES", Path(folder)), patch.object(agent, "STORE", Path(folder) / "scenes"),
                  patch.object(agent, "TAKES", Path(folder)), patch.dict(render.SIZES, draft=(64, 36))):
                reply = agent.run("preview", {"scene": "person", "figures": "shaded"}, backend=OpenGLStudio())
                receipt = json.loads(Path(reply["receipt"]).read_text())
        self.assertEqual((receipt["plan"]["figures"], receipt["device"]["features"]["figures"]), ("shaded", 1))


if __name__ == "__main__":
    unittest.main()
