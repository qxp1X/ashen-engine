"""Pictures on panels: what they show without a graphics card. Every picture here is made by the test itself.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import re
import unittest

import numpy as np

RED, GREEN, BLUE, WHITE = (200, 20, 20), (20, 200, 20), (20, 20, 200), (200, 200, 200)


def quarters(side=64):
    """Red and green above, blue and white below."""
    a = np.zeros((side, side, 3), "u1")
    k = side//2
    a[:k, :k], a[:k, k:], a[k:, :k], a[k:, k:] = RED, GREEN, BLUE, WHITE
    return a


def draw(stage, hook="rgb = coreGamma(base);", samples=1, **options):
    from ashen_core import Renderer
    from studio.direct import shader
    with Renderer(96, 96, 256, samples, source=shader({"GLSL_SURFACE": hook} if hook else {}), **options) as r:
        picture = r.render(stage.scene, stage.view).astype(int)
        assert r.ctx.error == "GL_NO_ERROR"
    return picture


class Panels(unittest.TestCase):
    """llvmpipe of Mesa 26.0 read where a picture lies as nothing, and drew a grey panel without a word."""

    CORNERS = (30, 32), (30, 64), (66, 32), (66, 64)

    def stage(self, *panels):
        from studio.direct import Stage
        s = Stage(0, 4)
        s.camera((0, -6, 1), (0, 0, 1), 24)
        s.light((0, -1, .3), 1.6, ambient=.4, fog=0, horizon=(.5, .5, .5), zenith=(.5, .5, .5))
        for source, options in panels:
            s.picture(source, **{"width": 2, **options})
        return s

    def assertColor(self, seen, color, off=10):
        self.assertLessEqual(np.abs(np.asarray(seen)-color).max(), off, f"{seen} is not {color}")

    def test_a_panel_shows_its_picture_upright(self):
        look = draw(self.stage((quarters(), {})))
        for at, color in zip(self.CORNERS, (RED, GREEN, BLUE, WHITE)):
            self.assertColor(look[at], color)

    def test_a_dark_image_of_16_bits_from_a_program_stays_dark(self):
        """A file may hold 8-bit numbers in 16 bits. In the frames of a fade the same numbers are nearly black."""
        import tempfile
        from pathlib import Path
        from PIL import Image
        from studio import pictures
        for top, frame, file in ((65535, 255, 255), (514, 2, 2), (255, 1, 255), (0, 0, 0)):
            im = Image.fromarray(np.full((4, 4), top, "u2"))
            with self.subTest(top), tempfile.TemporaryDirectory() as folder:
                im.save(Path(folder)/"grey.png")
                self.assertEqual(pictures.dots(im)[0, 0].tolist(), [frame]*3+[255])
                shown = pictures.held(Path(folder)/"grey.png", .5, 0).paint.pictures[0]
                self.assertEqual(shown[0, 0].tolist(), [file]*3+[255])

    def test_what_lies_behind_a_cut_out_shows_through_its_hole(self):
        front = np.dstack((quarters(), np.full((64, 64), 255, "u1")))
        front[:32, :32, 3] = 0
        look = draw(self.stage((np.full((8, 8, 3), WHITE, "u1"), dict(pos=(0, .5, 0))), (front, {})), samples=4)
        for at, color in zip(self.CORNERS, (WHITE, GREEN, BLUE, WHITE)):
            self.assertColor(look[at], color)

    def test_two_soft_panels_do_not_cover_the_same_samples(self):
        veil = np.dstack((np.full((64, 64, 3), RED, "u1"), np.full((64, 64), 128, "u1")))
        look = draw(self.stage((np.full((8, 8, 3), BLUE, "u1"), dict(pos=(0, .5, 0))), (veil, {})), samples=4)[24:72, 28:68].reshape(-1, 3).mean(0)
        self.assertGreater(look[0], 70)
        self.assertGreater(look[2], 70)

    def test_triangles_are_counted_from_the_start_of_their_own_draw(self):
        """As OpenGL counts them: every panel begins at nought again, wherever it lies in the buffer, and no two triangles
        that touch have the same number."""
        s = self.stage((quarters(), dict(pos=(-.6, 0, .5), width=1)), (quarters(), dict(pos=(.6, 0, .5), width=1)))
        look = draw(s, "\n#if ASHEN_PAINT\nrgb = vec3(gl_PrimitiveID == 0, gl_PrimitiveID == 1, gl_PrimitiveID > 1 || gl_PrimitiveID < 0);\n#endif\n")
        halves = [look[:, :48].reshape(-1, 3), look[:, 48:].reshape(-1, 3)]
        for seen in halves:
            first, second = ((seen == color).all(1).sum() for color in ((255, 0, 0), (0, 255, 0)))
            self.assertGreater(min(first, second), 200)
            self.assertLess(abs(int(first)-int(second)), 60)
            self.assertEqual((seen == (0, 0, 255)).all(1).sum(), 0)

    def test_only_programs_with_pictures_count_for_themselves(self):
        from ashen_core import renderer
        parts = renderer.sections(renderer.SOURCE.read_bytes(), ("film", "screen"))
        for stage in {s for part in (renderer.PROGRAMS, renderer.EXTRA, renderer.FILM, renderer.SCREEN) for pair in part.values() for s in pair}:
            for paint in (0, 1):
                defines = dict(ASHEN_LINEAR=1, ASHEN_FILM=1, ASHEN_SCREEN=0, ASHEN_PAINT=paint)
                text = renderer.stage_source(parts, stage, defines)
                with self.subTest(stage=stage, paint=paint):
                    # Lines that stand for the hair and the skin of a sculpture are not in these programs.
                    plain = re.sub(r"(?m)^//// \+ \S+\n", "", parts[stage])
                    self.assertTrue(text.endswith(plain) or paint and stage == "surface.frag")
                    self.assertEqual("firstTriangle" in text, bool(paint) and stage == "surface.frag")
                    if paint and stage == "surface.frag":
                        self.assertNotRegex(text, r"\bgl_PrimitiveID\b")


if __name__ == "__main__":
    unittest.main()
