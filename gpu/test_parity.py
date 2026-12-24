"""Hold the Warp renderer to the OpenGL renderer's picture.

  python -I -B gpu/test_parity.py --device cpu

The pictures in gpu/references came from the OpenGL renderer on Mesa's software
device. gpu/README.md has the commands. A change to linux/core.glsl that moves
them needs new ones, and the same change in gpu/kernels.py.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "gpu"), str(ROOT / "mac")]

from PIL import Image

import parity

# Largest mean difference in 8-bit steps, and largest share of pixels more than two steps off.
# One sample puts both renderers on the pixel centre, so interiors have to agree to rounding.
# Those pictures leave out OpenGL's filters for fine detail, see gpu/reference.py. meridian-4 has them.
# The other limits sit a quarter to a third above what the shadow map (edge, shadow) and the
# half-size reflection (mirror) cost when the references were drawn. Set them again with new ones.
FORMULA = (.02, .001)


class Parity(unittest.TestCase):
    def check(self, name, samples, **limits):
        reference = ROOT / f"gpu/references/{name}-{samples}.png"
        report = parity.compare(name, reference, self.device, samples)
        for kind, (mean, over2) in limits.items():
            with self.subTest(kind=kind, **report[kind]):
                self.assertGreater(report[kind]["share"], .01)
                self.assertLess(report[kind]["mean"], mean)
                self.assertLess(report[kind]["over2"], over2)

    def test_the_references_show_the_shader_of_this_checkout(self):
        """Without this the pictures of an older shader would keep every test below green."""
        shader = sha256((ROOT / "linux/core.glsl").read_bytes()).hexdigest()
        for path in sorted((ROOT / "gpu/references").glob("*.png")):
            with self.subTest(path.name), Image.open(path) as image:
                self.assertEqual(image.info.get("core.glsl"), shader, "Draw it again, see gpu/README.md")

    def test_painted_colour_matches_everywhere(self):
        self.check("portrait", 1, interior=FORMULA, edge=FORMULA)

    def test_stone_shadow_and_sky(self):
        self.check("meridian", 1, interior=FORMULA, edge=(.6, .039), shadow=(1.2, .088), mirror=(2.1, .3))

    def test_metal_and_emission(self):
        self.check("halo", 1, interior=FORMULA, edge=(1.2, .11), shadow=(2, .145))

    def test_mirror_image_and_ripples(self):
        self.check("water", 1, interior=FORMULA, edge=(.17, .0057), mirror=(.48, .03))

    def test_sample_pattern(self):
        """Warp shades every sample, OpenGL each surface once per pixel. Outlines still line up."""
        self.check("meridian", 4, interior=(.47, .04), edge=(2.3, .24))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args, rest = parser.parse_known_args()
    Parity.device = args.device
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
