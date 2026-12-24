"""Checks for all image options of the Linux backend together: film, lens, smoke, characters, lamp, glass and 10 bits."""
from collections import Counter
from contextlib import redirect_stdout
import ctypes
from functools import cache
from io import StringIO
from itertools import product, repeat
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SIZE = WIDTH, HEIGHT = 128, 72
SWITCHES = dict(figures=1, area_light=1, glass=1, smoke=1)
REFRACT = {**SWITCHES, "glass": 2}  # what is behind the glass shows through it
SOFT = {**REFRACT, "area_light": 2}  # and the lamp casts soft shadows, in film only
FILM = {"subframes": 4}
LENS = {"subframes": 8, "aperture": 40}
PERSON, GLASS, METAL, PLAIN, PUFF, WATER = range(1, 7)
TAGS = {"GLSL_SKY": "sky = vec3(0);", "GLSL_SURFACE": "rgb = vec3(tag*.125);"}


@cache
def plume(seed=3, count=120):
    from studio.environment import Weather
    return Weather({"shape": "smoke", "count": count, "seed": seed}).at(1.5, (.2, 0), 1)


@cache  # drawing leaves a scene as it was
def stage(*, person=True, glass=True, metal=True, smoke=True, water=True, lamp=(.9, -1.3, 2.1), radius=.3, **light):
    """A head, a glass ball, a brushed ball, a plain box and smoke over water, next to a lamp."""
    from studio.direct import Stage
    s = Stage(0, 1)
    s.camera((0, -1.7, 1.62), (0, 0, 1.52), 38, near=.05)
    s.light((-.5, -.6, .7), 2, **{"ambient": .4, "fog": 0, "area_position": lamp, "area_radius": radius, **light})
    if person:
        s.person((-.32, 0, 0), seed=12, tag=PERSON)
    if glass:
        s.add("sphere", "#66cc99", (.14, 0, 1.55), .13, transmission=.9, thickness=.03, tag=GLASS)
    if metal:
        s.add("sphere", "#dfaa61", (.46, .1, 1.62), .12, metallic=.9, roughness=.3, brush=.8, tag=METAL)
    s.add("box", "#998877", (.3, .5, 1.3), (.5, .1, .1), grain=.3, tag=PLAIN)
    if smoke:
        s.add(plume(), "#c9cdd2", (.02, -.25, 1.3), 1, shadow=False, tag=PUFF)
    if water:
        s.water(1.24, 20, tag=WATER)
    return s


def draw(s, hooks=None, samples=1, values=None, film=None, **switches):
    """values or film=True select film."""
    from ashen_core import Renderer
    from studio.direct import shader
    features = {**switches, "quality": int(bool(values) if film is None else film)}
    with Renderer(*SIZE, 256, samples, source=shader(hooks or {}), features=features, values=values) as r:
        picture = r.render(s.scene, s.view).astype(int)
        error = r.ctx.error
    if error != "GL_NO_ERROR":
        raise AssertionError(error)
    return picture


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


def gap(a, b):
    return np.abs(a-b).max(axis=2)


class Together(unittest.TestCase):
    def test_everything_draws_in_every_quality(self):
        for name, values in (("standard", None), ("film", FILM), ("lens", LENS)):
            for samples, switches in product((1, 4), (SWITCHES, REFRACT)):
                with self.subTest(name, samples=samples, glass=switches["glass"]):
                    picture = draw(stage(), samples=samples, values=values, **switches)
                    if samples == 1:
                        self.assertGreater(gap(picture, draw(stage(), values=values)).mean(), 3)
                        np.testing.assert_array_equal(picture, draw(stage(), values=values, **switches))
                    self.assertGreater(picture.std(), 15)
                    self.assertLess((picture.max(axis=2) == 0).mean(), .01)  # no black holes

    def test_soft_shadows_join_everything_else(self):
        picture = draw(stage(), values=LENS, **SOFT)
        self.assertGreater(gap(picture, draw(stage(), values=LENS, **REFRACT)).mean(), .5)
        self.assertLess((picture.max(axis=2) == 0).mean(), .01)
        self.assertGreater(picture.std(), 15)

    def test_each_switch_changes_only_its_own_things(self):
        """Without water, where a change would also show in the mirror image."""
        make = lambda: stage(water=False)
        tags = np.round(draw(make(), TAGS)[..., 0]/255/.125)
        parts = {"figures": (PERSON,), "glass": (GLASS, METAL), "area_light": (PERSON, GLASS, METAL, PLAIN)}
        everything = {name: 1 for name in SWITCHES if name != "smoke"}
        for film in (False, True):
            for others in ({}, everything):
                for name, own in parts.items():
                    with self.subTest(name, film=film, others=bool(others)):
                        change = gap(*(draw(make(), film=film, **{**others, name: on}) for on in (0, 1)))
                        mine = np.isin(tags, own)
                        self.assertEqual(change[~mine].max(), 0)
                        for tag in own:
                            if name == "area_light" and tag == GLASS and others:
                                continue  # clear glass shows the sky, and only its highlight is from the lamp
                            # From here brushing shows in the highlight alone.
                            least = .05 if (name, tag) == ("glass", METAL) else .2
                            self.assertGreater((change[tags == tag] > 0).mean(), least, tag)

    def test_refraction_changes_only_glass(self):
        """And what is seen through it follows the other switches."""
        make = lambda **parts: stage(water=False, smoke=False, **parts)
        glass = np.round(draw(make(), TAGS)[..., 0]/255/.125) == GLASS
        for values in (None, {"subframes": 1}):
            tint, bent = (draw(make(), film=bool(values), values=values, **s) for s in (SWITCHES, REFRACT))
            change = gap(tint, bent)
            self.assertEqual(change[~glass].max(), 0)
            self.assertGreater((change[glass] > 4).mean(), .5)
        behind = lambda on: gap(*(draw(make(lamp=lamp), **{**REFRACT, "area_light": on})
                                   for lamp in ((.9, -1.3, 2.1), (-.9, -1.3, 2.1))))[glass]
        self.assertGreater((behind(1) > 4).mean(), .1)  # the box behind the ball takes the lamp's light
        self.assertEqual(behind(0).max(), 0)

    def test_smoke_shows_through_glass_in_every_quality(self):
        """Smoke behind the ball, with everything else on."""
        def through(values, glass, on):
            from studio.direct import Stage
            s = Stage(0, 1)
            s.camera((0, -1.7, 1.6), (0, 0, 1.55), 20, near=.05)
            s.light((-.5, -.6, .7), 2, ambient=.4, fog=0, horizon=(.1, .1, .1), zenith=(.1, .1, .1),
                    area_position=(.9, -1.3, 2.1), area_radius=.3)
            s.person((-.5, 0, 0), seed=12)
            s.add("sphere", "#ffffff", (0, 0, 1.55), .13, transmission=.95, shadow=False)
            s.add(plume(), "#c9cdd2", (0, .5, 1.2), 1.5, shadow=False)
            picture = draw(s, values=values, **{**SWITCHES, "glass": glass, "smoke": on})
            return picture[HEIGHT//2-8:HEIGHT//2+8, WIDTH//2-8:WIDTH//2+8]
        for values in (None, FILM, LENS):
            seen, hidden = (gap(through(values, glass, 1), through(values, glass, 0)).max() for glass in (2, 1))
            self.assertGreater(seen, 10)
            self.assertLessEqual(hidden, 1)  # tinted glass hides it

    def test_smoke_changes_only_where_it_is(self):
        white = {"GLSL_SKY": "sky = vec3(0);", "GLSL_SURFACE": f"rgb = vec3(tag == {PUFF}.0 ? 1.0 : 0.0);"}
        others = {name: 1 for name in SWITCHES if name != "smoke"}
        smoky = draw(stage(water=False), white, film=True, smoke=1).max(axis=2) > 0
        self.assertGreater(smoky.mean(), .02)
        for film in (False, True):
            change = gap(*(draw(stage(water=False), film=film, **others, smoke=on) for on in (0, 1)))
            self.assertGreater((change[smoky] > 4).mean(), .3)
            self.assertLessEqual(change[~smoky].max(), 1)  # 16-bit targets may round the other way

    def test_unused_switches_cost_nothing_in_film(self):
        """Scenes that use no feature get the program without it, in every quality."""
        make = lambda: stage(person=False, glass=False, metal=False, smoke=False, radius=0)
        for values in (None, FILM, LENS):
            for switches in (SWITCHES, REFRACT):
                np.testing.assert_array_equal(draw(make(), values=values, **switches), draw(make(), values=values))

    def test_frames_leave_nothing_behind_on_the_card(self):
        """Every pose brings its own buffers. Dozens of frames later there are as many as after the first."""
        from ashen_core import Renderer
        s = stage(person=False)
        for name, switches, values, samples in (("glass", {"glass": 2}, None, 1), ("samples", REFRACT, None, 4),
                                                ("film", {**SOFT, "quality": 1}, {"subframes": 2, "aperture": 40}, 1)):
            with self.subTest(name), Renderer(32, 18, 64, samples, features=switches, values=values) as r:
                draw = lambda: r.submit(repeat((s.scene, s.view)), 0)  # without a token every subframe is a new pose
                draw()  # makes the programs and targets that later frames use again
                first = alive()
                self.assertGreater(min(first[kind] for kind in ("Buffer", "VertexArray", "Texture", "Program")), 0)
                for _ in range(30):
                    draw()
                self.assertEqual(alive(), first)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")


class Light(unittest.TestCase):
    def test_every_term_passes_the_tone_curve_once(self):
        """The light that film collects, sent through the standard curve, is the standard picture."""
        dark = {"GLSL_SKY": "sky = vec3(0);"}
        curve = {**dark, "GLSL_POST": "color = pow(1.0-exp(-imageRead(xy).rgb), vec3(1.0/2.2));"}
        make = lambda: stage(smoke=False, water=False)
        standard = draw(make(), dark, **SWITCHES)
        self.assertLessEqual(gap(draw(make(), curve, film=True, **SWITCHES), standard).max(), 1)
        # Glass that refracts turns the finished picture back into light. A bright wall fills the view, because
        # at an edge standard mixes display colours and film light.
        from studio.direct import Stage
        pane = Stage(0, 1)
        pane.camera((0, -2, 0), (0, 0, 0), 30)
        pane.light((0, -1, .3), 3, ambient=.6, fog=0, area_position=(1, -2, 1), area_radius=.3)
        pane.add("box", "#d8b090", (0, 1, -5), (10, .1, 10), roughness=1, emission=1, shadow=False)
        bare = draw(pane, dark, **REFRACT)
        pane.add("box", "#80c0a0", (0, 0, -.3), (.4, .02, .6), rot=(0, 0, 20), transmission=1, shadow=False)
        glazed = draw(pane, dark, **REFRACT)
        self.assertGreater(glazed[HEIGHT//2, WIDTH//2].max(), 180)
        self.assertGreater(gap(glazed, bare)[HEIGHT//2, WIDTH//2], 5)
        self.assertLessEqual(np.percentile(gap(draw(pane, curve, film=True, **REFRACT), glazed), 99), 2)
        self.assertGreater(gap(draw(make(), dark, film=True, **SWITCHES), standard).max(), 10)  # the Mac's film curve

    def test_the_lamp_lights_smoke(self):
        """Smoke takes .23 of the lamp's power/(d*d+r*r). The puffs are far smaller than the distance."""
        from ashen_core import Mesh
        from studio.direct import Stage
        from studio.environment import Weather
        corners = Weather({"shape": "smoke", "count": 1}).poly
        puffs = Mesh(np.tile(corners*.02, (60, 1)).astype("f4"), np.tile(corners, (60, 1)).astype("f4"))
        puffs.smoke = np.zeros(len(puffs.positions))
        light = {"GLSL_SKY": "sky = vec3(0);", "GLSL_POST": "color = imageRead(xy).rgb;"}
        def brightness(distance, radius, on=1, **others):
            s = Stage(0, 1)
            s.camera((0, -2, 0), (0, 0, 0), 2)
            s.light((0, -1, 0), 8, (1, 1, 1), ambient=0, fog=0, area_position=(0, -distance, 0), area_radius=radius)
            s.add(puffs, "#ffffff", shadow=False)
            return draw(s, light, film=True, smoke=1, area_light=on, **others)[HEIGHT//2, WIDTH//2].mean()/255
        cover = 1-(1-.065)**60
        for distance, radius in ((2, .2), (3, .5), (2, 1.5)):
            expected = cover*.23*8/(distance**2+radius**2)
            self.assertAlmostEqual(brightness(distance, radius)/expected, 1, delta=.04)
            self.assertAlmostEqual(brightness(distance, radius, glass=1, figures=1), brightness(distance, radius))
        self.assertGreater(brightness(3, .5, on=0), .9)  # the sun does not fall off

    def test_a_lamp_may_go_out_while_geometry_stays(self):
        """Studio keeps static geometry between subframes. The program still follows the lamp."""
        from ashen_core import Renderer
        def poses(token):
            for radius in (0, 0, .3, .3):
                s = stage(radius=radius)
                s.scene._static_token = token()
                yield s.scene, s.view
        still = object()
        for switches in (SWITCHES, REFRACT, SOFT):
            with Renderer(*SIZE, 256, 1, features={**switches, "quality": 1}, values=FILM) as r:
                kept, fresh = (r.submit(poses(token), 0)() for token in (lambda: still, object))
            np.testing.assert_array_equal(kept, fresh)

    def test_the_sun_may_move_while_geometry_stays(self):
        """Its shadow map is drawn again although the triangles are the same."""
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
        with Renderer(*SIZE, 256, 1, features={"quality": 1}, values={"subframes": 2}) as r:
            kept, fresh, before = (r.submit(poses(token, east, sun), 0)().astype(int)
                                   for token, sun in ((lambda: still, west), (object, west), (lambda: still, east)))
        np.testing.assert_array_equal(kept, fresh)
        self.assertGreater((gap(kept, before) > 20).mean(), .01)  # the second shadow

    def test_glass_and_metal_settle_with_subframes(self):
        """More subframes smooth edges. They do not shift the brightness of glass or its rim."""
        make = lambda: stage(person=False, smoke=False, water=False)
        tags = np.round(draw(make(), TAGS)[..., 0]/255/.125)
        for switches in (SWITCHES, REFRACT):
            few, many = (draw(make(), values={"subframes": n}, **switches) for n in (4, 16))
            for tag in (GLASS, METAL):
                mine = tags == tag
                self.assertLess(np.abs(few-many)[mine].mean(), 3)
                self.assertLess(abs((few-many)[mine].mean()), 1)


class TenBits(unittest.TestCase):
    def test_everything_reaches_a_10_bit_movie(self):
        """Film with refraction, smoke, lamp and a person, read with 16 bits and written as HEVC Main 10."""
        import subprocess
        import encode
        from ashen_core import Renderer
        s, features = stage(), {**REFRACT, "quality": 1}
        frames = []
        for depth in (8, 16):
            with Renderer(*SIZE, 256, 1, features=features, values=FILM, depth=depth) as r:
                frames.append(r.render(s.scene, s.view))
        shallow, deep = frames
        self.assertEqual((shallow.dtype, deep.dtype), (np.uint8, np.uint16))
        # The same picture, rounded less. Direct3D may miss the nearest 8-bit level by .1, see test_film.
        self.assertLessEqual(np.abs(deep/257-shallow).max(), .6*(1+1/257))
        glass = np.round(draw(stage(), TAGS)[..., 0]/255/.125) == GLASS
        self.assertGreater(len(np.unique(deep[glass])), 1.5*len(np.unique(shallow[glass])))
        try:
            encoder = encode.select("hevc10", "libx265", *SIZE, 24)
        except RuntimeError as reason:
            self.skipTest(str(reason))
        with tempfile.TemporaryDirectory() as folder:
            film = encode.write(Path(folder)/"film.mp4", [deep]*3, 24, *SIZE, "hevc10", encoder)
            result = subprocess.run([encoder.ffmpeg, "-nostdin", "-hide_banner", "-i", str(film), "-pix_fmt",
                                     "yuv420p10le", "-f", "rawvideo", "pipe:1"], capture_output=True, check=True)
        self.assertRegex(result.stderr.decode(), r"hevc \(Main 10\).*yuv420p10le\(tv, bt709")
        luma = np.frombuffer(result.stdout, "<u2")[:WIDTH*HEIGHT].reshape(HEIGHT, WIDTH)
        self.assertEqual(len(result.stdout), 3*WIDTH*HEIGHT*3)  # three frames, 2 bytes, 1.5 values per pixel
        expected = 64+876*(deep/65535) @ (.2126, .7152, .0722)
        self.assertLess(np.abs(luma-expected).mean(), 4)
        self.assertGreater((luma % 4 > 0).mean(), .5)  # codes that 8 bits do not have


class Studio(unittest.TestCase):
    CHOICES = {"quality": "film", "figures": "shaded", "area_light": "disk", "glass": "tint", "smoke": "blend"}
    SCENE = {"version": "1", "duration": 1, "camera": {"eye": [0, -3, 1.4], "target": [0, 0, 1.1], "focus": 3},
             "light": {"area_position": [1, -1.5, 2.2], "area_radius": .3},
             "materials": {"coat": {"color": "#286776"}, "green": {"color": "#66cc99", "transmission": .9},
                           "ash": {"color": "#c9cdd2"}},
             "objects": {"actor": {"shape": "person", "material": "coat", "position": [-.4, 0, 0]},
                         "ball": {"shape": "sphere", "material": "green", "position": [.4, 0, 1.2], "scale": [.2, .2, .2]},
                         "mist": {"shape": "smoke", "material": "ash", "position": [0, -.3, .8], "count": 60,
                                  "casts_shadow": False}}}

    def test_receipt_lists_every_active_value(self):
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        numbers = {"subframes": 4, "shutter": 90, "exposure": .5, "aperture": 20}
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            takes = Path(folder)
            with (patch.object(render, "TAKES", takes), patch.object(agent, "TAKES", takes),
                  patch.object(agent, "STORE", takes/"scenes"), patch.dict(render.SIZES, draft=(64, 36))):
                reply = agent.run("preview", {"scene": self.SCENE, "at": .5, **self.CHOICES, **numbers},
                                  backend=OpenGLStudio())
                receipt = json.loads(Path(reply["receipt"]).read_text())
        plan, device = receipt["plan"], receipt["device"]
        self.assertEqual({k: plan[k] for k in (*self.CHOICES, *numbers)}, {**self.CHOICES, **numbers})
        # A preview is never HDR, whatever else is on.
        self.assertEqual(device["features"], {**dict.fromkeys(self.CHOICES, 1), "hdr": 0})
        self.assertEqual(device["values"], numbers)


if __name__ == "__main__":
    unittest.main()
