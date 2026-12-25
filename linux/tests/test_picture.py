"""Checks of this fork that hold embwl0x's Linux picture to the Mac's plans, data and materials.

Plans, Columns and Source draw nothing.

Added 2026-12-24 by qxp1X, unofficial Linux work.
"""
from collections import Counter
from contextlib import redirect_stdout
import ctypes
from io import StringIO
from itertools import repeat
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SKIN, LIP, HAIR, EYE, FABRIC = range(-1, -6, -1)
FLAT = {"GLSL_SKY": "sky = vec3(0);", "GLSL_SURFACE": "rgb = vec3(1);"}
HIGH = dict(lighting="gi", gi_samples=1, subframes=2)


def draw(stage, hooks=None, size=(96, 96), samples=1, **options):
    from ashen_core import Renderer
    from studio.direct import shader
    with Renderer(*size, 512, samples, source=shader(hooks or {}), **options) as r:
        picture = r.render(stage.scene, stage.view).astype(int)
        error = r.ctx.error
    if error != "GL_NO_ERROR":
        raise AssertionError(error)
    return picture


def gap(a, b):
    return np.abs(a-b).max(axis=2)


class Plans(unittest.TestCase):
    """What a request turns into. An option that is lost on the way would change the picture without a word."""

    def setUp(self):
        from studio.opengl import OpenGLStudio
        self.backend = OpenGLStudio()

    def plan(self, scene="start", action="preview", **options):
        from studio import agent
        return agent.run(action, {"scene": scene, "dry_run": True, **options}, backend=self.backend)["plan"]

    def shot(self, text, **options):
        from studio import agent
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shot.py"
            path.write_text(text)
            return agent.run("preview", {"dry_run": True, **options}, path, backend=self.backend)["plan"]

    def test_film_plans_are_the_macs(self):
        """Standard and film fill in what was left out as the Mac does, from subframes to local detail."""
        from studio import quality
        quality = quality._metal  # the Mac's own file, which the Linux one starts from
        device = dict(device="test", ray_tracing=True, metalfx_spatial=True, hevc_hardware_1080p=True)
        shape = "render", "draft", 640, 360, 48, 24
        with patch.object(quality, "capabilities", lambda: device):
            cases = ({}, {"subframes": 16}, {"shutter": 0}, {"subframes": 1}, {"shutter": 270}, {"subframes": 6},
                     {"exposure": 1}, {"aperture": 0}, {"aperture": 6}, {"aperture": 6, "focus": 2}, {"bloom": .2})
            for args in [{**case, **named} for named in ({}, {"quality": "film"}, {"quality": "standard"}) for case in cases]:
                mac = quality.resolve(args, *shape)[0]
                linux = self.backend.resolve({**args, "dry_run": True}, *shape)[0]
                for key in ("encoder", "gi_samples"):  # the encoder is this fork's, and the Mac lists 0 rays
                    mac.pop(key, None), linux.pop(key, None)
                self.assertEqual(linux, mac, args)

    def test_every_option_works_as_a_flag_and_in_json(self):
        """agent.py names the flags of a backend one by one, so a new option could miss there."""
        from studio import agent
        options = dict(quality="film", geometry="original", samples=2, subframes=3, shutter=90, aperture=4, focus=2,
                       bloom=.2, detail=.3, exposure=1, lighting="gi", gi_samples=2)
        self.assertEqual({*options, "dry_run"}, set(self.backend.options))
        flags = [text for key, value in options.items() for text in ("--"+key.replace("_", "-"), str(value))]
        out = StringIO()
        with redirect_stdout(out), patch.object(agent, "save", agent.digest):
            status = agent.main(["preview", "start", "--dry-run", *flags], backend=self.backend)
        self.assertEqual(status, 0, out.getvalue())
        reply = agent.tool_result("ashen_preview", {"scene": "start", "dry_run": True, **options}, backend=self.backend)
        for plan in (json.loads(out.getvalue())["plan"], json.loads(reply["content"][0]["text"])["plan"]):
            self.assertEqual({key: plan[key] for key in options}, {**options, "samples": 1})      # the screen passes read one
        self.assertEqual(self.plan("start", samples=2)["samples"], 2)

    def test_a_focus_in_the_scene_opens_the_lens(self):
        """As on the Mac. A standard picture of such a scene is eight draws, and the plan says so."""
        plan = self.plan("reverse", quality="standard")
        self.assertEqual((plan["quality"], plan["aperture"], plan["subframes"], plan["focus"]),
                         ("standard", 6, 8, "scene"))
        self.assertEqual(self.plan("reverse", quality="standard", aperture=0)["subframes"], 1)
        self.assertNotIn("subframes", self.plan("start", quality="standard"))

    def test_film_is_what_you_get_without_a_word(self):
        plan = self.plan("start")
        self.assertEqual((plan["quality"], plan["subframes"], plan["output"]), ("film", 4, [1280, 720]))
        self.assertEqual(plan, self.plan("start", quality="film"))

    def test_lamps_and_material_are_not_refused(self):
        """This fork stopped at both until the shader could draw them."""
        scene = json.loads((ROOT / "examples/start.json").read_text())
        for action in ("preview", "board", "render"):
            self.plan({**scene, "lamps": {"bulb": {"position": [0, -1, 2]}}}, action)
        build = 'def build(s, t):\n    s.lamp((0, -1, 2))\n    s.add("sphere", tag=1)\n'
        for hook in ('MATERIAL = "base *= .5f;"', 'GLSL_MATERIAL = "base *= .5;"', 'SURFACE = "mark = 1.f;"',
                     'SURFACE = "clear = .5f;"'):
            self.assertEqual(self.shot(f"{hook}\n{build}", quality="standard")["quality"], "standard")

    def test_every_example_has_a_plan_in_every_quality(self):
        from studio import agent
        for name in agent.BUILTINS:
            for quality in ("standard", "film", "high"):
                self.assertEqual(self.plan(name, quality=quality)["quality"], quality, name)


class Columns(unittest.TestCase):
    """flatten() and its two readers find values by position. A column in another place would still draw something."""

    def scene(self):
        from studio.direct import Stage
        s = Stage(0, 1)
        s.camera((0, -4, 1), (0, 0, 1), 40)
        s.add("sphere", "#66cc99", (1, 2, 3), 2, transmission=.4, brush=.8, thickness=.123, tag=7)
        s.swarm("box", [(0, 0, 2), (0, 0, 3)], shadow=False)
        s.person((3, 0, 0))
        return s.scene

    def test_glass_comes_before_the_place_in_the_mesh(self):
        from studio.flatten import flatten
        scene = self.scene()
        plain, casters = flatten(scene)
        for local, width in ((False, 16), (True, 19)):
            rows, same = flatten(scene, True, local, optics=True)
            self.assertEqual((plain.shape[1], rows.shape[1]), (15, width))
            self.assertEqual(set(rows[:, 15]), {102+256*204+65536*123, -1, 0})
            np.testing.assert_array_equal(casters, same)
            np.testing.assert_array_equal(rows[:, :6], plain[:, :6])
            np.testing.assert_array_equal(rows[:, 12:15], plain[:, 12:15])
        ball = rows[:, 14] == 7
        np.testing.assert_allclose(rows[ball, 16:]*2+(1, 2, 3), rows[ball, :3], atol=1e-5)
        np.testing.assert_array_equal(flatten(scene, True, True)[0][:, 15:], rows[:, 16:])  # Warp has no glass

    def test_the_renderer_reads_the_same_columns(self):
        from ashen_core.renderer import ATTRIBUTES, LOCAL, VERTEX
        widths = [int(part[0]) for part in (VERTEX+LOCAL[0]).split()]
        self.assertEqual(dict(zip(ATTRIBUTES+LOCAL[1], np.cumsum([0, *widths]))),
                         dict(point=0, normal=3, albedo=6, finish=9, reflection=12, emission=13, tag=14, optics=15,
                              local=16))

    def test_warp_gets_plain_characters_and_no_smoke(self):
        from studio.environment import Weather
        from studio.flatten import flatten
        scene = self.scene()
        rows = flatten(scene)[0]
        self.assertGreaterEqual(rows[:, 11].min(), 0)
        kinds = set(np.round(flatten(scene, optics=True)[0][:, 11]))
        self.assertLessEqual({SKIN, LIP, HAIR, EYE, FABRIC}, kinds)
        from ashen_core import Material
        scene.add(Weather({"shape": "smoke", "count": 40, "seed": 3}).at(1.5, (.2, 0), 1), Material("#c9cdd2"))
        np.testing.assert_array_equal(flatten(scene)[0], rows)
        self.assertGreaterEqual(flatten(scene, optics=True)[0][-40*24:, 11].min(), 2)


class Source(unittest.TestCase):
    """The text of core.glsl. Joining two versions of it can leave doubles that no driver reports."""

    def setUp(self):
        from ashen_core.renderer import SOURCE
        self.text = SOURCE.read_text()

    def test_every_section_and_function_is_there_once(self):
        """sections() keeps the last of two sections with one name."""
        from ashen_core.renderer import FILM, PROGRAMS, SCREEN, sections, stage_source
        names = Counter(re.findall(r"^//// (\S+)\s*$", self.text, re.M))
        self.assertEqual({name for name, count in names.items() if count > 1}, set())
        parts = sections(self.text, ("film", "screen"))
        for stage in {name for table in (PROGRAMS, FILM, SCREEN) for pair in table.values() for name in pair}:
            text = stage_source(parts, stage)
            functions = [(name, tuple(p.split()[-2] for p in takes.split(",") if p.strip()))      # one name may take other things
                         for name, takes in re.findall(r"^\w+ (\w+)\(([^;{]*)\)\s*\{", text, re.M)]
            uniforms = re.findall(r"^\s*uniform \w+ (\w+);", text, re.M)
            doubles = {name for name, count in Counter(functions+uniforms).items() if count > 1}
            self.assertEqual(doubles, set(), stage)

    def test_the_view_block_has_the_fields_of_the_mac(self):
        """In the same order. After them stands what only OpenGL needs, such as where the lamps drew their shadows."""
        from ashen_core.renderer import VIEW_VECTORS
        metal = (ROOT / "mac/metal/Core.metal").read_text()
        fields = []
        for text, start in ((metal, r"struct CoreView"), (self.text, r"uniform CoreView")):
            block = re.search(start+r" \{(.*?)\n\}", text, re.S)[1]
            found = re.findall(r"^\s*(\w+) (\w+)(?:\[(\d+)\])?;", block, re.M)
            size = {"float4x4": 4, "mat4": 4, "float4": 1, "vec4": 1, "CoreLamp": 4}
            fields.append([(name, size[kind]*int(count or 1)) for kind, name, count in found])
        self.assertEqual(fields[1][:len(fields[0])], fields[0])
        self.assertEqual(sum(size for _, size in fields[1]), VIEW_VECTORS)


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


def ball(color="#66cc99", distance=4, **material):
    """A unit ball in the middle of the picture under a high, even sky."""
    from studio.direct import Stage
    stage = Stage(0, 1)
    stage.camera((0, -distance, 0), (0, 0, 0), 2*np.degrees(np.arctan(1.2/distance)))
    stage.light((.3, -1, .5), 2, fog=0, ambient=.3, horizon=(.7, .7, .7), zenith=(.7, .7, .7))
    stage.add("sphere", color, (0, 0, 0), 1, **material)
    return stage


class Surfaces(unittest.TestCase):
    def test_eye_has_a_pupil_an_iris_and_a_white(self):
        """Iris units: the pupil ends at .38, the iris at 1."""
        eye = draw(quad(EYE, 1.5), size=(192, 192))
        y, x = np.mgrid[:192, :192]
        r = np.hypot(x-95.5, y-95.5)/96*1.5
        ring = lambda low, high: np.median(eye[(r > low) & (r < high)], axis=0)
        pupil, iris, white = ring(0, .25), ring(.5, .8), ring(1.15, 1.4)
        self.assertLess(pupil.max(), white.min()/3)  # black but for the broad shine of the cornea
        self.assertGreater(iris[1], iris[0]+15)  # the green of the surface colour
        self.assertGreater(white.min(), iris.max())

    def test_hair_has_strands_and_fabric_does_not_shimmer(self):
        hair = draw(quad(HAIR, 4)).sum(axis=2)
        across, along = np.abs(np.diff(hair, axis=1)).mean(), np.abs(np.diff(hair, axis=0)).mean()
        self.assertGreater(across, 5)
        self.assertGreater(across, 1.5*along)
        weave = lambda reach: np.abs(np.diff(draw(quad(FABRIC, reach)).sum(axis=2), axis=1)).mean()
        self.assertGreater(weave(4), 1)   # .08 mm per pixel
        self.assertLess(weave(60), .3)    # 1.25 mm per pixel, coarser than a thread

    def test_a_picture_keeps_its_own_light(self):
        """Kind -8 is a figure from a picture. It shows its colours as they are, whatever the light."""
        from ashen_core import Material
        colour = Material("#c08040").linear_rgb()
        for options in ({}, dict(subframes=2, bloom=0)):
            shown = draw(quad(-8, 0, colour), **options)[40:56, 40:56]
            np.testing.assert_allclose(shown, np.broadcast_to((0xc0, 0x80, 0x40), shown.shape), atol=3)

    def test_area_light_follows_distance_and_radius(self):
        """A flat matte patch under it gets power/(d*d+r*r)."""
        from studio.direct import Stage
        def light_at(distance, radius):
            stage = Stage(0, 1)
            stage.camera((0, -3, 1.5), (0, 0, 0), 5)
            stage.light((0, 0, 1), 2, (1, 1, 1), ambient=0, fog=0, area_position=(0, 0, distance), area_radius=radius)
            stage.add("box", "#bbbbbb", (0, 0, -.1), (4, 4, .1), roughness=1, shadow=False)
            shown = draw(stage)[44:52, 44:52].mean()/255
            return -np.log(1-shown**2.2)  # undo the tone curve
        near = light_at(1, .1)
        for distance, radius in ((1.5, .1), (2.5, .1), (1, 1), (2, 1.5)):
            expected = near*(1+.1**2)/(distance**2+radius**2)
            self.assertAlmostEqual(light_at(distance, radius)/expected, 1, delta=.04)

    def test_thicker_glass_is_darker_and_deeper_in_colour(self):
        """The light passes two walls."""
        middle = [draw(ball(transmission=1, thickness=t/2))[40:56, 40:56].mean(axis=(0, 1)) for t in (.004, .05, .2)]
        for thin, thick in zip(middle, middle[1:]):
            self.assertLess(thick.sum(), thin.sum()-20)
            self.assertGreater(thick[1]-thick[0], thin[1]-thin[0])  # greener

    def test_a_pane_facing_the_camera_shows_the_view_in_place(self):
        """In high quality."""
        from studio.direct import Stage
        def bar(pane):
            stage = Stage(0, 1)
            stage.camera((0, -6, 0), (0, 0, 0), 2*np.degrees(np.arctan(.75/6)))
            stage.light((0, -1, .3), 1, fog=0, ambient=.6, horizon=(.7, .7, .7), zenith=(.7, .7, .7))
            stage.add("box", "#c03020", (.13, 1, -3), (.12, .02, 6), roughness=1, shadow=False)
            if pane:
                stage.add("box", "#ffffff", (0, 0, -1), (2, .02, 2), transmission=1, shadow=False)
            picture = draw(stage, size=(160, 160), **HIGH)
            red = (picture[76:84, :, 0]-picture[76:84, :, 2]).clip(0).sum(axis=0).astype(float)
            red[red < red.max()/2] = 0
            self.assertGreater(red.max(), 8*40)
            return (red*np.arange(160)).sum()/red.sum()
        self.assertAlmostEqual(bar(True), bar(False), delta=1)


def plume(seed=3, count=250):
    from studio.environment import Weather
    return Weather({"shape": "smoke", "count": count, "seed": seed}).at(1.5, (.2, 0), 1)


class Smoke(unittest.TestCase):
    SIZE = 160, 90

    def stage(self, *solids, smoke=True, eye=(0, -2, .35), target=(0, 0, .35), water=False):
        from studio.direct import Stage
        s = Stage(0, 1)
        s.camera(eye, target, 32, near=.05)
        s.light(fog=0)
        for place, scale in solids:
            s.add("box", "#334455", place, scale, shadow=False)
        if smoke:
            s.add(plume(), "#c9cdd2", (0, 0, 0), 1, shadow=False)
        if water:
            s.water(0, 20)
        return s

    def change(self, *solids, **options):
        view = {key: options.pop(key) for key in ("eye", "target", "water") if key in options}
        return gap(*(draw(self.stage(*solids, smoke=on, **view), size=self.SIZE, **options) for on in (True, False)))

    def test_solids_hide_smoke(self):
        """A wall in front hides it, one behind does not. Over one half it hides that half and leaves the other."""
        wall = lambda x, y=-1: ((x, y, -3), (6, .1, 6))  # six wide, so at 3 or -3 it ends in the middle of the picture
        left, right = np.s_[:, :79], np.s_[:, 81:]
        for options in ({}, dict(subframes=4, bloom=0)):
            with self.subTest(**options):
                bare = self.change(**options)
                self.assertGreater((bare[left] > 1).sum(), 15)
                self.assertGreater((bare[right] > 1).sum(), 200)  # the wind blows this way
                self.assertEqual(self.change(wall(0), **options).max(), 0)
                np.testing.assert_array_equal(self.change(wall(0, 1.5), **options) > 1, bare > 1)
                for x, hidden, seen in ((3, right, left), (-3, left, right)):
                    half = self.change(wall(x), **options)
                    self.assertEqual(half[hidden].max(), 0)
                    np.testing.assert_array_equal(half[seen] > 1, bare[seen] > 1)

    def test_subframes_smooth_the_grain(self):
        """One draw either shows a puff in a pixel or not. The mean over many settles on its share."""
        grain = lambda n: np.abs(np.diff(self.change(subframes=n, bloom=0), axis=1)).mean()
        self.assertLess(grain(32), .6*grain(1))

    def test_water_mirrors_smoke(self):
        mirrored = self.change(eye=(0, -2, .5), target=(0, 0, .05), water=True, subframes=16, bloom=0)
        self.assertGreater((mirrored[60:] > 6).sum(), 50)

    def test_smoke_shows_through_glass_in_high_quality(self):
        from studio.direct import Stage
        def look(on):
            s = Stage(0, 1)
            s.camera((0, -2, .35), (0, 0, .35), 32, near=.05)
            s.light(fog=0, horizon=(.15, .15, .15), zenith=(.15, .15, .15))
            s.add("box", "#ffffff", (0, -.8, -1), (3, .02, 3), transmission=1, shadow=False)
            if on:
                s.add(plume(), "#ffffff", (0, .3, 0), 1, shadow=False)
            return draw(s, size=self.SIZE, **HIGH)
        self.assertGreater(gap(look(True), look(False)).max(), 20)


def everything(sun=(-.5, -.6, .7)):
    """A head, a glass ball, a brushed ball, a plain box and smoke over water, by an area light and a lamp."""
    from studio.direct import Stage
    s = Stage(0, 1)
    s.camera((0, -1.7, 1.62), (0, 0, 1.52), 38, near=.05)
    s.light(sun, 2, ambient=.4, fog=0, area_position=(.9, -1.3, 2.1), area_radius=.3)
    s.lamp((-.8, -.8, 2), "#ffd2a0", .5)
    s.person((-.32, 0, 0), seed=12)
    s.add("sphere", "#66cc99", (.14, 0, 1.55), .13, transmission=.9, thickness=.03)
    s.add("sphere", "#dfaa61", (.46, .1, 1.62), .12, metallic=.9, roughness=.3, brush=.8)
    s.add("box", "#998877", (.3, .5, 1.3), (.5, .1, .1), grain=.3)
    s.add(plume(count=120), "#c9cdd2", (.02, -.25, 1.3), 1, shadow=False)
    s.water(1.24, 20)
    return s


def alive():
    """OpenGL objects of the current context, counted by asking for every name. Names start at 1 and are reused."""
    import gl
    egl = ctypes.CDLL(gl.LIBRARIES["libegl"])
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    count = Counter()
    for kind in ("Buffer", "VertexArray", "Texture", "Renderbuffer", "Framebuffer", "Program", "Shader"):
        ask = ctypes.CFUNCTYPE(ctypes.c_ubyte, ctypes.c_uint)(egl.eglGetProcAddress(f"glIs{kind}".encode()))
        count[kind] = sum(ask(name) for name in range(1, 4096))
    return count


class Together(unittest.TestCase):
    QUALITIES = dict(standard={}, film=dict(subframes=4, bloom=.085, detail=.16),
                     lens=dict(subframes=8, aperture=40, bloom=.06, detail=.1),
                     high=dict(lighting="gi", gi_samples=4, subframes=4, bloom=.085, detail=.16))

    def test_everything_draws_and_repeats_in_every_quality(self):
        stage = everything()
        for name, options in self.QUALITIES.items():
            with self.subTest(name):
                picture = draw(stage, size=(128, 72), **options)
                np.testing.assert_array_equal(picture, draw(stage, size=(128, 72), **options))
                self.assertGreater(picture.std(), 15)
                self.assertLess((picture.max(axis=2) == 0).mean(), .01)  # no black holes

    def test_frames_leave_nothing_behind_on_the_card(self):
        """Every pose brings its own buffers. Dozens of frames later there are as many as after the first."""
        from ashen_core import Renderer
        stage = everything()
        for name in ("standard", "lens", "high"):
            with self.subTest(name), Renderer(32, 18, 64, 1, **self.QUALITIES[name]) as r:
                frame = lambda: r.submit(repeat((stage.scene, stage.view)), 0)()
                frame()  # makes the targets that later frames use again
                first = alive()
                self.assertGreater(min(first[kind] for kind in ("Buffer", "VertexArray", "Texture", "Program")), 0)
                for _ in range(10):
                    frame()
                self.assertEqual(alive(), first)

    def test_the_sun_may_move_while_geometry_stays(self):
        """Studio keeps static geometry between subframes. The shadow map is drawn again all the same."""
        from ashen_core import Renderer
        from studio.direct import Stage
        def poses(token, *suns):
            for sun in suns:
                s = Stage(0, 1)
                s.camera((0, -4, 3), (0, 0, .3), 45)
                s.light(sun, 3, ambient=.2, fog=0)
                s.add("box", "#bbbbbb", (0, 0, -.1), (6, 6, .1), roughness=1)
                s.add("box", "#cc7722", (0, 0, 0), (.4, .4, 1))
                s.scene._static_token = token()
                yield s.scene, s.view
        still, east, west = object(), (.8, -.2, .6), (-.8, -.2, .6)
        with Renderer(128, 72, 256, 1, subframes=2) as r:
            kept, fresh, before = (r.submit(poses(token, east, sun), 0)().astype(int)
                                   for token, sun in ((lambda: still, west), (object, west), (lambda: still, east)))
        np.testing.assert_array_equal(kept, fresh)
        self.assertGreater((gap(kept, before) > 20).mean(), .01)  # the second shadow

    def test_poses_share_the_exposure(self):
        """A box that spends one subframe of four on the right leaves a little of its light there."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        def pose(x):
            s = Stage(0, 1)
            s.camera((0, -5, 2), (0, 0, .5), 45)
            s.add("box", "#ffffff", (x, 0, .2), .8)
            return s.scene, s.view
        with Renderer(96, 54, 256, 1, source=shader(FLAT), subframes=4) as r:
            blurred = r.submit((pose(x) for x in (-1.2, -1.2, -1.2, 1.2)), 0)()[..., 0].astype(int)
            left, right = (r.render(*pose(x))[..., 0].astype(int) for x in (-1.2, 1.2))
        most, little = (np.median(blurred[still == still.max()]) for still in (left, right))
        self.assertGreater(left.max(), most+5)
        self.assertGreater(most, little+20)
        self.assertGreater(little, 20)

    def test_the_veil_of_the_guide_draws(self):
        """The example for MATERIAL, clear, mark and lamps in STUDIO.md, translated from Metal."""
        from ashen_core import Renderer
        from studio.direct import Script
        blocks = re.findall(r"```python\n(.*?)```", (ROOT / "STUDIO.md").read_text(), re.S)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "veil.py"
            path.write_text(next(block for block in blocks if "MATERIAL =" in block))
            shot = Script(str(path))
            with Renderer(160, 90, 256, 1, source=shot.source, subframes=8) as r:
                picture = r.render(*shot.frame(1)).astype(int)
        self.assertGreater((picture[..., 2]-picture[..., 0] > 40).mean(), .01)  # its blue rim
        self.assertGreater((picture[..., 0]-picture[..., 2] > 20).mean(), .01)  # and the light of the warm lamp


if __name__ == "__main__":
    unittest.main()
