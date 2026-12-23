"""Checks for smoke on Linux: blended puffs against the share and the dither of Core.metal."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SIZE = WIDTH, HEIGHT = 161, 91  # odd, so one pixel looks straight ahead
SHARE = .065  # what the middle of a puff covers, from Core.metal
WHITE = {"GLSL_SKY": "sky = vec3(0);", "GLSL_SURFACE": "rgb = vec3(1);"}
LIGHT = {"GLSL_POST": "color = imageRead(xy).rgb;"}  # leave out the film curve and read light
FILM = {"features": {"quality": 1}, "values": {"subframes": 4}}

# Core.metal lines 632 to 640 and 720 to 721, for puffs that are drawn as solids.
DITHER = """
if (fragIn.finish.z > 1.5) {
    float phase = fract(52.982 * fract(dot(floor(gl_FragCoord.xy), vec2(.06711056, .00583715)))
                        + fragIn.finish.z + view.shutter.z * .381966);
    float profile = saturate(dot(n, v));
    if (phase > .065 * profile * profile) discard;
    vec3 lit = fragIn.albedo * (.82 * view.sunlightAndAmbient.w
                                + .23 * view.directionAndPower.w * view.sunlightAndAmbient.xyz);
    rgb = mix(view.horizonAndFog.xyz, pow(lit, vec3(1.0 / 2.2)), exp(-view.horizonAndFog.w * length(eyeVector)));
}
"""


def cloud(*puffs):
    """A smoke mesh from (centre, radius) pairs."""
    from ashen_core import Mesh
    from studio.environment import Weather
    corners = Weather({"shape": "smoke", "count": 1}).poly
    mesh = Mesh(np.concatenate([corners*size+place for place, size in puffs]).astype("f4"),
                np.tile(corners, (len(puffs), 1)).astype("f4"))
    mesh.smoke = np.zeros(len(mesh.positions))
    return mesh


def plume(seed, count=250, at=1.5):
    from studio.environment import Weather
    return Weather({"shape": "smoke", "count": count, "seed": seed}).at(at, (.2, 0), 1)


def stage(*objects, eye=(0, -2, .35), target=(0, 0, .35), water=False, **light):
    """objects are (shape or mesh, position, options)."""
    from studio.direct import Stage
    s = Stage(0, 1)
    s.camera(eye, target, 32, near=.05)
    s.light(**{"fog": 0, **light})
    for shape, place, options in objects:
        s.add(shape, options.pop("color", "#c9cdd2"), place, options.pop("scale", 1), shadow=False, **options)
    if water:
        s.water(0, 20)
    return s.scene, s.view


def draw(pose, hooks=None, smoke=1, samples=1, features=None, values=None):
    from ashen_core import Renderer
    from studio.direct import shader
    with Renderer(*SIZE, 128, samples, source=shader(hooks or {}), features={**(features or {}), "smoke": smoke},
                  values=values) as r:
        return r.render(*pose)


def gap(a, b):
    return np.abs(a.astype(int)-b).max(axis=2)


SOLIDS = ("box", (.25, .1, 0), {"scale": (.2, .2, .5), "color": "#a8322a"}), ("sphere", (-.3, .3, .2), {"scale": .15})
SMOKE = lambda: ((plume(3), (0, 0, 0), {}), (plume(8), (.1, -.15, 0), {"color": "#806040"}))


def copy(objects):
    return [(shape, place, dict(options)) for shape, place, options in objects]


class Switch(unittest.TestCase):
    def test_off_leaves_smoke_out(self):
        for film in ({}, FILM):
            with_smoke = draw(stage(*copy(SOLIDS), *SMOKE(), water=True), smoke=0, **film)
            without = draw(stage(*copy(SOLIDS), water=True), smoke=0, **film)
            np.testing.assert_array_equal(with_smoke, without)

    def test_a_scene_without_smoke_does_not_change(self):
        for film in ({}, FILM):
            for samples in (1, 4):
                off, on = (draw(stage(*copy(SOLIDS), water=True), smoke=k, samples=samples, **film) for k in (0, 1))
                np.testing.assert_array_equal(off, on)

    def test_other_renderers_get_the_same_rows(self):
        from studio.flatten import flatten
        full, solids = stage(*copy(SOLIDS), *SMOKE())[0], stage(*copy(SOLIDS))[0]
        np.testing.assert_array_equal(flatten(full)[0], flatten(solids)[0])
        puffs, casters = flatten(full, False, smoke=True)
        self.assertEqual((puffs.shape, casters), ((500*24, 15), None))
        self.assertEqual(len(flatten(solids, False, smoke=True)[0]), 0)

    def test_the_option_reaches_the_picture_and_the_receipt(self):
        from PIL import Image
        from studio import agent, opengl, render
        pictures = []
        with tempfile.TemporaryDirectory() as folder, patch.object(render, "TAKES", Path(folder)), \
                patch.dict(render.SIZES, draft=(160, 90)), patch.object(agent, "save", agent.digest):
            for argv in ([], ["--smoke", "off"], ["--smoke", "blend"]):
                out = StringIO()
                with redirect_stdout(out):
                    status = agent.main(["preview", "shallows", "--at", "0.8", *argv], backend=opengl.OpenGLStudio())
                reply = json.loads(out.getvalue())
                self.assertEqual(status, 0, reply)
                with Image.open(reply["file"]) as image:
                    pictures.append(np.array(image))
                receipt = json.loads(Path(reply["receipt"]).read_text())
        np.testing.assert_array_equal(pictures[0], pictures[1])
        self.assertGreater((gap(pictures[1], pictures[2]) > 4).mean(), .01)
        self.assertEqual((receipt["plan"]["smoke"], receipt["device"]["features"]["smoke"]), ("blend", 1))


class Blend(unittest.TestCase):
    def expected(self, size, count):
        """Light through count puffs of one size in one place, from the share of the Mac at every pixel."""
        far = np.tan(np.radians(16))/(HEIGHT/2)
        x, z = np.meshgrid((np.arange(WIDTH)-WIDTH//2)*far, (HEIGHT//2-np.arange(HEIGHT))*far)
        ray = np.stack((x, np.ones_like(x), z), axis=-1)
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        eye = np.array([0, -2., 0])
        faces = np.array([(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)], float)
        toward = ray @ faces.T
        with np.errstate(divide="ignore"):
            reach = (size-faces @ eye)/toward
        near = np.where(toward < 0, reach, -np.inf).max(axis=-1)
        away = np.where(toward > 0, reach, np.inf).min(axis=-1)
        point = eye+near[..., None]*ray  # an octahedron's smooth normal points along its position
        facing = -(point*ray).sum(axis=-1)/np.linalg.norm(point, axis=-1)
        share = np.where(near < away, SHARE*np.clip(facing, 0, 1)**2, 0)
        return 1-(1-share)**count

    def test_puffs_cover_the_share_of_the_mac(self):
        """Also at the rim, where one puff adds less than an 8-bit target could store."""
        eye = {"eye": (0, -2, 0), "target": (0, 0, 0)}
        for count in (1, 60):
            light = self.expected(.4, count)
            pose = lambda: stage((cloud(*[((0, 0, 0), .4)]*count), (0, 0, 0), {}), **eye)
            film = draw(pose(), {**WHITE, **LIGHT}, features={"quality": 1})[:, :, 0]/255
            plain = draw(pose(), WHITE)[:, :, 0]/255
            self.assertGreater(light.max(), .06 if count == 1 else .97)
            for picture in (film, plain):  # the share is one of light in film, and of display colour without it
                # A ray through an edge may fall on either side of it.
                self.assertLess(np.percentile(np.abs(picture-light), 99), .012)

    def test_the_blend_is_the_mean_of_the_macs_dither(self):
        import ashen_core.renderer as module
        from studio.flatten import flatten

        def solid(scene, shadows=True, local=False, *, smoke=False, **columns):
            """Puffs as solids, with the Mac's seed in the place of grain."""
            if smoke:
                return np.empty((0, 15), "f4"), None
            solids, casters = flatten(scene, shadows, local, **columns)
            puffs, _ = flatten(scene, False, local, smoke=True, **columns)
            puffs[:, 11] = 2+np.concatenate([o.mesh.smoke for o in scene.objects if hasattr(o.mesh, "smoke")])
            return np.concatenate((solids, puffs)), casters

        film = {"features": {"quality": 1}, "values": {"subframes": 32}}
        blocks = lambda a: a[:90, :160].reshape(9, 10, 16, 10, 3).mean(axis=(1, 3))/255
        sums = []
        for seed in (3, 4):
            pose = lambda: stage((plume(seed), (0, 0, 0), {}), *copy(SOLIDS), fog=.05)
            plain = blocks(draw(pose(), LIGHT, smoke=0, **film))
            blend = blocks(draw(pose(), LIGHT, **film))-plain
            with patch.object(module, "flatten", solid):
                dither = blocks(draw(pose(), {**LIGHT, "GLSL_SURFACE": DITHER}, **film))-plain
            smoky = np.abs(blend).max(axis=2) > .01
            self.assertGreater(smoky.sum(), 10)
            self.assertLess(np.abs(blend-dither)[smoky].mean(), .015)
            sums.append((np.abs(blend).sum(), np.abs(dither).sum()))
        blend, dither = np.sum(sums, axis=0)
        self.assertAlmostEqual(blend/dither, 1, delta=.05)

    def test_the_order_of_objects_does_not_matter(self):
        for film in ({}, FILM):
            first = draw(stage(*copy(SOLIDS), *SMOKE(), water=True), **film)
            other = draw(stage(*SMOKE()[::-1], *copy(SOLIDS)[::-1], water=True), **film)
            np.testing.assert_array_equal(first, other)
        self.assertGreater((gap(first, draw(stage(*copy(SOLIDS), water=True), **film)) > 8).mean(), .05)

    def test_solids_hide_smoke(self):
        """A wall in front hides it, a half wall hides half, and a wall behind hides none."""
        wall = lambda x, y: ("box", (x, y, -3), {"scale": (6, .1, 6), "color": "#334455"})
        puffs = lambda: (plume(3), (0, 0, 0), {})
        for film in ({}, FILM):
            changed = lambda *solids: gap(draw(stage(puffs(), *copy(solids)), **film), draw(stage(*copy(solids)), **film))
            # Smoke draws the frame in finer numbers, so rounding may differ by one level.
            self.assertLessEqual(changed(wall(0, -1)).max(), 1)
            half = changed(wall(3, -1), wall(0, 1.5)) > 1
            self.assertGreater(half[:, :WIDTH//2-1].sum(), 100)
            self.assertEqual(half[:, WIDTH//2+1:].sum(), 0)
            self.assertGreater((changed(wall(0, 1.5)) > 1).sum(), 1.4*half.sum())

    def test_water_mirrors_smoke(self):
        poses = (stage(*smoke, eye=(0, -2, .5), target=(0, 0, .05), water=True)
                 for smoke in ((), ((plume(3), (0, 0, .2), {}),)))
        without, mirrored = (draw(pose, **FILM) for pose in poses)
        self.assertGreater((gap(without, mirrored)[HEIGHT*2//3:] > 6).sum(), 50)

    def test_the_lens_spreads_smoke_and_keeps_its_light(self):
        pose = lambda: stage((plume(3, at=.5), (0, 0, .2), {}), horizon=(0, 0, 0), zenith=(0, 0, 0))
        dark = {"GLSL_SKY": "sky = vec3(0);", **LIGHT}
        film = {"features": {"quality": 1}}
        sharp = draw(pose(), dark, values={"subframes": 16}, **film)[:, :, 0]/255
        soft = draw(pose(), dark, values={"subframes": 16, "aperture": 80, "focus": 1}, **film)[:, :, 0]/255
        self.assertGreater(np.abs(sharp-soft).max(), .05)
        self.assertGreater((soft > .01).sum(), 1.1*(sharp > .01).sum())
        self.assertAlmostEqual(soft.sum()/sharp.sum(), 1, delta=.03)

    def test_hooks_reach_smoke(self):
        """A shot's SURFACE hook colours smoke by its tag, as on the Mac."""
        hooks = {"SURFACE": "if (tag == 3.f) rgb = float3(1, 0, 0);"}
        grey, red = (draw(stage((plume(3), (0, 0, 0), {"tag": tag}), horizon=(0, 0, 0), zenith=(0, 0, 0)), hooks)
                     for tag in (0, 3))
        core = red[:, :, 0] > 100
        self.assertGreater(core.sum(), 100)
        self.assertGreater((red[core][:, 0].astype(int)-red[core][:, 1]).min(), 60)
        self.assertLess(np.abs(grey[core][:, 0].astype(int)-grey[core][:, 1]).max(), 40)


if __name__ == "__main__":
    unittest.main()
