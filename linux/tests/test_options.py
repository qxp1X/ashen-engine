"""Checks for the view block, feature switches and Studio options on Linux."""
from pathlib import Path
import re
import unittest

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
        self.assertEqual(len(names(mac)), 13)
        self.assertEqual(names(linux), names(mac))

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
            self.assertEqual(r.device["features"], {"probe": 0})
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


if __name__ == "__main__":
    unittest.main()
