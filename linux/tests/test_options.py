"""Checks for the view block, feature switches and Studio options on Linux."""
from pathlib import Path
import re
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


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


if __name__ == "__main__":
    unittest.main()
