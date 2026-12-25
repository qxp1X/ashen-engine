"""A frame that is fetched while the next one is drawn has the pixels it always had.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import unittest
from unittest import mock

import moderngl
import numpy as np

from ashen_core import Camera, Material, Renderer, Scene, box
from studio import fetch

SIZE = 160, 90


def stage(k, color="#cc4422"):
    """A box that moves and grows with k."""
    scene = Scene()
    scene.add(box(1), Material(color), position=(k*.4-.6, 0, .5+k*.1))
    return scene, Camera((3, -4, 2.5), (0, 0, .5), 40)


class Fetched(unittest.TestCase):
    def test_frames_started_together_are_those_drawn_one_by_one(self):
        for options in (dict(samples=4), dict(samples=1, subframes=2, bloom=.1), dict(lighting="gi", gi_samples=2)):
            with self.subTest(options), Renderer(*SIZE, 256, **options) as r:
                poses = lambda k: iter([stage(k)]*r._subframes)
                alone = [r.submit(poses(k), 0)() for k in range(4)]
                self.assertEqual(len({a.tobytes() for a in alone}), 4)
                started = [r.submit(poses(k), 0) for k in range(4)]
                for k in (2, 0, 3, 1):  # asked for in any order, and twice
                    np.testing.assert_array_equal(started[k](), alone[k])
                    self.assertIs(started[k](), started[k]())
                self.assertEqual((alone[0].shape, alone[0].dtype, alone[0].flags.writeable, alone[0].flags.c_contiguous),
                                 ((90, 160, 3), np.uint8, True, True))
                self.assertEqual(len(r._fetch.spare), 4)
                r.submit(poses(0), 0)()
                self.assertEqual(len(r._fetch.spare), 4)  # used again, not one more each time

    def test_starting_a_frame_does_not_wait_for_it(self):
        with Renderer(*SIZE, 256, samples=1) as r:
            usual = r.render(*stage(1))
            with mock.patch.object(moderngl.Framebuffer, "read", side_effect=AssertionError("waits")), \
                    mock.patch.object(fetch.Fetch, "receive", side_effect=AssertionError("waits")):
                pixels = r.still(*stage(1))
            np.testing.assert_array_equal(pixels(), usual)

    def test_a_heavy_frame_is_waited_for(self):
        """The card would hold the geometry of two at once."""
        with mock.patch.object(fetch, "HEAVY", 100), Renderer(*SIZE, 256, samples=1) as r:
            pixels = r.still(*stage(1))
            self.assertEqual(len(r._fetch.spare), 1)
            np.testing.assert_array_equal(pixels(), r.render(*stage(1)))

    def test_two_renderers(self):
        """As in a blend: each has its context back before it draws, and the pixels are asked for at the end."""
        with Renderer(*SIZE, 256, samples=1) as a, Renderer(*SIZE, 256, samples=1) as b:
            for k in range(2):
                started = []
                for r, color in ((a, "#cc4422"), (b, "#2244cc")):
                    r.ctx.__enter__()
                    started.append(r.still(*stage(1, color)))
                red, blue = (pixels().astype(int) for pixels in started)
                self.assertGreater((red[..., 0]-blue[..., 0]).max(), 60)
                self.assertGreater((blue[..., 2]-red[..., 2]).max(), 60)
            b.ctx.__enter__()


if __name__ == "__main__":
    unittest.main()
