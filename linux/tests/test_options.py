"""Checks for the view block, feature switches and Studio options on Linux."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# A switch that only these tests know. It paints every surface red.
PROBE = "\n#if ASHEN_PROBE\nrgb = vec3(1, 0, 0);\n#endif\n"


def small(source=None, **options):
    """One 64x36 frame of a lit box over water."""
    from ashen_core import Renderer
    from studio.direct import Stage
    stage = Stage(1, 2)
    stage.camera((0, -5, 2), (0, 0, .5), 45)
    stage.light(clouds=.4, stars=.5, area_position=(1, 2, 3), area_radius=.5)
    stage.add("box", "#cc7722", (0, 0, .2), .8, roughness=.3)
    stage.water(0, 20)
    with Renderer(64, 36, 256, 1, source=source, **options) as r:
        return r.render(stage.scene, stage.view)


class ViewBlock(unittest.TestCase):
    def test_fields_match_the_mac(self):
        metal = (ROOT / "mac/metal/Core.metal").read_text()
        glsl = (ROOT / "linux/core.glsl").read_text()
        mac = re.search(r"struct CoreView \{(.*?)\n\};", metal, re.S)[1]
        linux = re.search(r"uniform CoreView \{(.*?)\n\}", glsl, re.S)[1]
        names = lambda body: re.findall(r"^\s*(?:float4x4|float4|mat4|vec4) (\w+);", body, re.M)
        self.assertEqual(len(names(linux)), 13)
        self.assertEqual(names(linux), names(mac)[:13])
        # Only the lamps come after these on the Mac. A new field there must not go unnoticed.
        self.assertEqual(names(mac)[13:], ["room"])
        self.assertEqual(re.findall(r"^\s*\w+ (\w+)\[\d+\];", mac, re.M), ["lamps"])

    def test_buffer_holds_the_whole_block(self):
        from ashen_core import Renderer
        with Renderer(8, 8, 8, 1) as r:
            self.assertEqual(r.programs["surface"]["CoreView"].size, r.view_buffer.size)

    def test_new_fields_are_neutral(self):
        """Read the block back in a hook. The checks run in the shader, where the layout matters."""
        from studio.direct import shader
        source = shader({"GLSL_POST": "color = vec3(view.weather.zw == vec2(0, 1) && view.shutter == vec4(0, 0, 0, 1),"
                                      " view.finish == vec4(0, 0, t, 0), view.lamp == vec4(0));"})
        self.assertTrue((small(source) == 255).all())


class FeatureSwitches(unittest.TestCase):
    def test_defines_are_the_only_change_to_a_stage(self):
        from ashen_core.renderer import PROGRAMS, SOURCE, sections, stage_source
        parts = sections(SOURCE.read_text())
        for stage in {s for pair in PROGRAMS.values() for s in pair}:
            plain = stage_source(parts, stage)
            text = stage_source(parts, stage, {"probe": 0, "level": 2})
            self.assertIn("#version 410 core\n#define ASHEN_LEVEL 2\n#define ASHEN_PROBE 0\n", text)
            self.assertEqual(text.replace("#define ASHEN_LEVEL 2\n#define ASHEN_PROBE 0\n", ""), plain)

    def test_a_switch_is_off_until_it_is_set(self):
        from studio.direct import shader
        source = shader({"GLSL_SURFACE": PROBE})
        plain = small()
        np.testing.assert_array_equal(small(source), plain)
        np.testing.assert_array_equal(small(source, features={"probe": 0}), plain)
        red = small(source, features={"probe": 1})
        self.assertGreater((red != plain).any(axis=2).mean(), .2)

    def test_values_a_shader_cannot_use_are_refused(self):
        from ashen_core import Renderer
        from studio.direct import shader
        source = shader({"GLSL_SURFACE": PROBE})
        for features in ({"prob": 1}, {"probe": -1}, {"probe": True}, {"probe": "on"}):
            with self.assertRaises(ValueError):
                Renderer(8, 8, 8, 1, source=source, features=features)

    def test_programs_are_kept_by_their_switches(self):
        from ashen_core import Renderer
        from studio.direct import shader
        with Renderer(8, 8, 8, 1, source=shader({"GLSL_SURFACE": PROBE})) as r:
            self.assertEqual(r.device["features"]["probe"], 0)
            self.assertIs(r._program("surface"), r.programs["surface"])
            other = r._program("surface", probe=1)
            self.assertIsNot(other, r.programs["surface"])
            self.assertIs(r._program("surface", probe=1), other)

    def test_error_lines_count_the_defines(self):
        from ashen_core import Renderer
        from studio.direct import shader
        source = shader({"GLSL_SKY": "sky = undefinedThing;", "GLSL_SURFACE": PROBE})
        with self.assertRaisesRegex(RuntimeError, r"sky\.frag:\d+: .*sky = undefinedThing;"):
            Renderer(8, 8, 8, 1, source=source)


SHOT = f"""
DURATION = 2
GLSL_COMMON = "uniform float ashen_gain;"
GLSL_SURFACE = '''{PROBE}rgb *= ashen_gain;'''

def build(s, t):
    s.camera((0, -5, 2), (0, 0, .5), 45)
    s.add("box", "#cc7722", (0, 0, .2), .8, roughness=.3)
    s.water(0, 20)
"""


class Options(unittest.TestCase):
    """Follow two options that only these tests register from the request to the pixels."""

    def setUp(self):
        from studio import opengl, render
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.takes = Path(folder.name)
        self.shot = self.takes / "probe.py"
        self.shot.write_text(SHOT)
        tests_only = {"probe": opengl.switch("off", "on", help="Paint 100% of the surfaces red."),
                      "gain": opengl.level(0, 4, default=1, help="Multiply surface colour.")}
        for change in (patch.dict(opengl.FEATURES, tests_only), patch.dict(render.SIZES, draft=(64, 36)),
                       patch.object(render, "TAKES", self.takes)):
            change.start()
            self.addCleanup(change.stop)
        self.backend = opengl.OpenGLStudio()

    def command(self, *argv, script=True):
        """Run the command line. Returns (exit code, reply)."""
        from studio import agent
        out = StringIO()
        with redirect_stdout(out):
            status = agent.main([str(self.shot), *argv] if script else list(argv), script=script, backend=self.backend)
        self.assertEqual(out.getvalue().count("\n"), 1)
        return status, json.loads(out.getvalue())

    def still(self, *argv):
        """Returns (pixels, receipt)."""
        from PIL import Image
        status, reply = self.command("preview", *argv)
        self.assertEqual(status, 0, reply)
        with Image.open(reply["file"]) as image:
            return np.array(image), json.loads(Path(reply["receipt"]).read_text())

    def test_options_reach_the_shader_and_the_receipt(self):
        plain, before = self.still()
        same, explicit = self.still("--probe", "off", "--gain", "1")
        np.testing.assert_array_equal(plain, same)
        self.assertEqual(before["plan"], explicit["plan"])
        self.assertEqual(before["device"], explicit["device"])
        self.assertEqual((before["plan"]["probe"], before["plan"]["gain"]), ("off", 1))
        red, after = self.still("--probe", "on", "--gain", ".5")
        self.assertGreater((red != plain).any(axis=2).mean(), .2)
        self.assertEqual((after["plan"]["probe"], after["plan"]["gain"]), ("on", .5))
        self.assertEqual((after["device"]["features"]["probe"], after["device"]["values"]["gain"]), (1, .5))
        self.assertEqual(after["options"], {"probe": "on", "gain": .5})

    def test_boards_and_movies_list_their_options(self):
        for argv in (["board"], ["render", "--size", "draft", "--fps", "24"]):
            status, reply = self.command(*argv, "--probe", "on")
            self.assertEqual(status, 0, reply)
            receipt = json.loads(Path(reply["receipt"]).read_text())
            self.assertEqual((receipt["width"], receipt["plan"]["probe"], receipt["plan"]["gain"]), (64, "on", 1))
            device = receipt["device"]
            self.assertEqual((device["features"]["probe"], device["values"]["gain"]), (1, 1))

    def test_unknown_values_stop_with_one_line(self):
        for bad in (["--probe", "maybe"], ["--gain", "9"], ["--gain", "nan"], ["--gain", "much"], ["--prob3", "on"]):
            for script, scene in ((True, []), (False, ["start"])):
                status, reply = self.command("preview", *scene, *bad, script=script)
                self.assertEqual(status, 1)
                self.assertIn("error", reply)
        self.assertEqual([p.name for p in self.takes.iterdir()], ["probe.py"])

    def test_json_and_mcp_requests_take_the_same_options(self):
        from studio import agent
        for action in ("preview", "board", "render"):
            fields = agent.inputs(action, backend=self.backend)["properties"]
            self.assertEqual((fields["probe"]["enum"], fields["probe"]["default"]), (["off", "on"], "off"))
            self.assertEqual((fields["gain"]["maximum"], fields["gain"]["default"]), (4, 1))
        self.assertNotIn("probe", agent.inputs("inspect", backend=self.backend)["properties"])
        ask = lambda **options: agent.tool_result("ashen_preview", {"scene": "start", "dry_run": True, **options},
                                                  backend=self.backend)
        plan = json.loads(ask(probe="on")["content"][0]["text"])["plan"]
        self.assertEqual((plan["probe"], plan["gain"], plan["quality"]), ("on", 1, "standard"))
        for bad in ({"probe": "maybe"}, {"probe": 1}, {"gain": 9}, {"gain": "1"}):
            self.assertTrue(ask(**bad)["isError"])

    def test_a_focus_distance_does_not_open_the_lens(self):
        """The shared loop adds 6 mm to scenes with a focus distance. Linux sees what was typed."""
        from studio import agent, opengl
        with patch.dict(opengl.FEATURES, aperture=opengl.level(0, 150, default=0, help="Lens opening in mm.")):
            for scene in ("reverse", "start"):
                ask = {"scene": scene, "dry_run": True}
                self.assertEqual(agent.run("preview", ask, backend=self.backend)["plan"]["aperture"], 0)
                ask["aperture"] = 6
                self.assertEqual(agent.run("preview", ask, backend=self.backend)["plan"]["aperture"], 6)


class Registry(unittest.TestCase):
    """These follow the real registry, so they cover a new option without an edit here."""

    def test_entries_are_complete(self):
        from ashen_core.renderer import SOURCE, switches
        from studio import agent, sound
        from studio.opengl import FEATURES, OpenGLStudio
        taken = {"action", "file", "film", "scene", "patch", "subject", "fill", "at", "size", "fps", "codec",
                 "geometry", "samples", "dry_run", "reuse", "footsteps", "impacts", "cue", "clip", "mix",
                 *sound.OPTIONS, *sound.LOCAL}
        for name, spec in FEATURES.items():
            with self.subTest(name):
                self.assertRegex(name, r"^[a-z][a-z0-9_]*$")
                self.assertNotIn(name, taken)
                self.assertTrue(spec["description"])
                agent.validate(spec.get("default", spec.get("minimum")), spec, name)
        # Every named choice is tested by the shader, and Studio sets every switch in it.
        in_shader = set(switches(SOURCE.read_text()))
        settings = OpenGLStudio().resolve({}, "preview", "draft", 64, 36, 1, 60)[1]
        self.assertLessEqual({name for name, spec in FEATURES.items() if "enum" in spec}, in_shader)
        self.assertLessEqual(in_shader, set(settings["features"]))

    def test_defaults_are_the_picture_without_arguments(self):
        from studio.opengl import OpenGLStudio, FEATURES
        backend = OpenGLStudio()
        explicit = {name: spec["default"] for name, spec in FEATURES.items() if "default" in spec}
        shape = "preview", "draft", 64, 36, 1, 60
        plan, settings = backend.resolve({}, *shape)
        self.assertEqual(backend.resolve(explicit, *shape), (plan, settings))
        self.assertFalse(any(settings["features"].values()))
        settings.pop("samples")
        np.testing.assert_array_equal(small(**settings), small())


if __name__ == "__main__":
    unittest.main()
