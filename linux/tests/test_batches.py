"""What is shared or drawn together looks as it does alone, byte for byte: one picture read in several ways, painted
copies in one draw, and copies that are placed as a group.

Added 2026-12-25 by qxp1X, unofficial Linux work. Every picture here is made by the test itself.
"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

REPEAT, CLAMP, MIRROR = 10497, 33071, 33648
NEAREST, LINEAR, SHARP_LEVEL, SMOOTH_LEVELS = 9728, 9729, 9984, 9987
PLAIN = [1, 1, 1, 1, .6, 0, 0, 1, 0, 0, 0]  # color, finish and light of a paint, without how it is seen through


def frozen(a):
    a = np.array(a)
    a.flags.writeable = False
    return a


def sheet(wrap, paint, relief=0):
    """An upright square of a metre with a picture. Its four corners are shared by two triangles."""
    from studio.model import Solid
    points = np.array([[-.5, 0, 0], [.5, relief, 0], [.5, 0, 1], [-.5, relief, 1]], "f4")
    ink = np.full((4, 1), 0xffffffff, "u4").view("f4")
    return Solid(points, np.tile(np.array([0, -1, 0], "f4"), (4, 1)), np.column_stack((np.array(wrap, "f4"), ink)),
                 np.array([0, 1, 2, 0, 2, 3], "u4"), paint)


def scene(subject=(0, 0, .5), away=7):
    from studio.direct import Stage
    s = Stage(0, 1)
    s.camera((0, -away, 1.4), subject, 24)
    s.light((-.4, -1, 1.4), 2, ambient=.3, fog=0)
    s.add("box", "#b0b0b0", (0, 0, -.1), (8, 8, .1))
    return s


class OnePicture(unittest.TestCase):
    """Materials that read one picture in different ways use one texture on the card."""

    WAYS = ((REPEAT, REPEAT, 0, 0), (CLAMP, CLAMP, LINEAR, LINEAR), (MIRROR, CLAMP, NEAREST, NEAREST),
            (CLAMP, MIRROR, SMOOTH_LEVELS, NEAREST), (MIRROR, MIRROR, SHARP_LEVEL, LINEAR), (REPEAT, MIRROR, LINEAR, LINEAR))

    def picture(self):
        """No two parts of it are alike, and its fine lines are lost when it is drawn small without mipmaps."""
        y, x = np.mgrid[:128, :128]
        a = np.stack((x*2, y*2, 255*((x//2+y//3) % 2), np.full_like(x, 255)), 2).astype("u1")
        a[:40, :56] = (250, 20, 10, 255)
        return a

    def stage(self, pictures, ways, order, glow=False):
        from studio.paint import Paint, DEFAULT_SAMPLER
        s = scene()
        wrap = [[-.9, 1.7], [2.1, 1.7], [2.1, -1.3], [-.9, -1.3]]
        for k in order:
            slots = [pictures[k], None, None, pictures[k-1] if glow else None]
            readings = [ways[k], DEFAULT_SAMPLER, DEFAULT_SAMPLER, ways[k-1]]
            numbers = [*PLAIN[:8], *([.4]*3 if glow else [0]*3), 0, 0, 0, 0, 0]
            s.add(sheet(wrap, Paint(slots, numbers, readings)), pos=((k % 3-1)*1.05, 0, k//3*.55-.05), scale=(1, 1, .5))
        return s

    def test_every_way_to_read_it_is_that_of_a_texture_of_its_own(self):
        from ashen_core import Renderer
        a, ways, forth = self.picture(), self.WAYS, range(len(self.WAYS))
        one = frozen(a)
        shared, apart = [one]*len(ways), [frozen(a) for _ in ways]
        for glow in (False, True):
            with Renderer(192, 108, 128, 1, subframes=2) as r:
                shot = self.stage(apart, ways, forth, glow)
                reference = r.render(shot.scene, shot.view)
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")
                self.assertEqual(len(r._pictures), len(ways))
                shot = self.stage([one]*len(ways), [ways[0]]*len(ways), forth, glow)
                alike = r.render(shot.scene, shot.view)
            # Whichever comes first gives the texture its own settings. In one renderer they also follow each other.
            for orders in ([forth], [forth[::-1]], [(3, 0, 5, 2, 4, 1)], [forth, (2, 5, 1, 0, 3, 4), forth[::-1]]):
                with Renderer(192, 108, 128, 1, subframes=2) as r:
                    for order in orders:
                        with self.subTest(glow=glow, orders=[*map(list, orders)], order=[*order]):
                            shot = self.stage(shared, ways, order, glow)
                            np.testing.assert_array_equal(r.render(shot.scene, shot.view), reference)
                            self.assertEqual(len(r._pictures), 1)
                            self.assertEqual(r.ctx.error, "GL_NO_ERROR")
        # Each of the five others looks unlike the first way, or this would show nothing.
        apart = np.abs(alike.astype(int)-reference).max(2) > 12
        columns, rows = np.array_split(apart, 3, 1), 2
        seen = [np.count_nonzero(part) for column in columns for part in np.array_split(column, rows)]
        self.assertGreater(sorted(seen)[1], 40, seen)


class OneDraw(unittest.TestCase):
    """Copies beside each other in the scene are one draw. The third of five throws no shadow."""

    WHOLE, GAP = [(0, 30)], [(0, 12), (18, 12)]
    EACH = [(6*k, 6) for k in range(5)]

    def soft(self):
        """Clear at the left and solid at the right, over stripes."""
        y, x = np.mgrid[:64, :64]
        return np.stack((230-2*y, 60+90*(x//8 % 2), 40+3*y, x*4), 2).astype("u1")

    def holed(self):
        """Round holes with edges a dot wide."""
        y, x = np.mgrid[:64, :64]
        a = self.soft()
        a[..., 3] = np.where((x % 32-16)**2+(y % 32-16)**2 < 90, 0, 255)
        return a

    def panels(self, a):
        s = scene()
        for k in range(5):
            s.picture(a, ((k-2)*.42, k*.11, .04*k), .8, height=.9, depth=0, heading=9*k-15, shadow=k != 2)
        return s

    def sheets(self, paint, alive=None):
        s = scene()
        mesh = sheet([[0, 1], [1, 1], [1, 0], [0, 0]], paint, .08)
        if alive:
            mesh.alive = alive
        for k in range(5):
            s.add(mesh, pos=((k-2)*.42, k*.11, .04*k), rot=(0, 0, 9*k-15), scale=(.8, 1, .9), shadow=k != 2, emission=.1*k)
        return s

    def ranges(self, r, s):
        """What each pass draws with pictures, as (first corner, corners). Opaque panels have no draw of their own in a shadow."""
        from ashen_core.renderer import _paint_runs
        g = r._geometry(s.scene, True)
        self.last = len(g.starts)
        floor = 36  # corners of the box in front of them
        return [[(first-floor, count) for _, first, count in _paint_runs(keys, chosen, g.starts, g.sizes)] if keys is not None else None
                for keys, chosen in ((g.paint, ~g.glass), (g.caster_paint, g.casts))]

    def check(self, s, drawn, cast, **options):
        """One renderer draws them together, then the same one draws one by one."""
        from ashen_core import Renderer
        with Renderer(192, 108, 128, **options) as r:
            self.assertEqual(self.ranges(r, s), [drawn, cast])
            together = r.render(s.scene, s.view)
            r._batch_paint = False
            self.assertEqual([len(q) for q in self.ranges(r, s) if q is not None], [5]+[4]*(cast is not None))
            alone = r.render(s.scene, s.view)
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")
        np.testing.assert_array_equal(together, alone)
        return together

    LENSES = (dict(samples=1), dict(samples=4), dict(samples=2, subframes=4), dict(samples=1, subframes=3, lighting="gi", gi_samples=2))

    def test_soft_panels(self):
        s = self.panels(self.soft())
        self.assertEqual(s.scene.objects[-1].mesh.paint.veil, 2)
        for options in self.LENSES:
            with self.subTest(**options):
                self.check(s, self.WHOLE, self.GAP, **options)

    def test_panels_with_holes_keep_their_own_draws(self):
        """The dots at a hole's edge come from the number of a triangle in its draw, which starts again with each."""
        s = self.panels(self.holed())
        self.assertEqual(s.scene.objects[-1].mesh.paint.veil, 1)
        for options in self.LENSES:
            with self.subTest(**options):
                self.check(s, self.EACH, [q for k, q in enumerate(self.EACH) if k != 2], **options)

    def test_masked_and_blended_sheets(self):
        from studio.paint import Paint
        for veil, cutoff in ((1, .45), (3, -1.)):
            s = self.sheets(Paint([frozen(self.soft()), None, None, None], [*PLAIN, veil, 0, 0, 0, 0], cutoff=cutoff))
            for options in self.LENSES:
                with self.subTest(veil=veil, **options):
                    self.check(s, self.WHOLE, self.GAP, **options)

    def test_layers_of_a_place(self):
        """In their own light, with and without streaks that run, by the program for them."""
        from ashen_core.renderer import LAYER
        from studio.paint import Paint
        flow = np.zeros((64, 64, 4), "u1")
        flow[...] = (255, 128, 255, 255)
        for veil, runs in ((2, None), (2, frozen(flow)), (0, None)):
            paint = Paint([frozen(self.soft()), runs, None, None], [*PLAIN, veil, *((1, 9, 1, 0) if runs is not None else (0,)*4)])
            s, plain = self.sheets(paint, LAYER), self.sheets(paint)
            for options in self.LENSES:
                with self.subTest(veil=veil, runs=runs is not None, **options):
                    look = self.check(s, self.WHOLE, self.GAP if veil else None, **options)
                    self.assertFalse(np.array_equal(look, self.check(plain, self.WHOLE, self.GAP if veil else None, **options)))

    def test_the_gap_is_seen(self):
        """The shadow that is left out is not filled by the draw that goes past it."""
        from ashen_core import Renderer
        s = self.panels(self.soft())
        with Renderer(192, 108, 128, 1) as r:
            gap = r.render(s.scene, s.view)
            s.scene.objects[-3].casts_shadow = True
            self.assertEqual(self.ranges(r, s), [self.WHOLE, self.WHOLE])
            self.assertGreater(np.count_nonzero(r.render(s.scene, s.view) != gap), 30)


class OneGroup(unittest.TestCase):
    """Copies of one mesh in one material are placed together, with the bits each gets alone."""

    def mesh(self, points, corners, **more):
        rng = np.random.default_rng(points)
        order = None if corners is None else rng.integers(0, points, corners).astype("u4")
        return SimpleNamespace(positions=rng.normal(size=(points, 3)).astype("f4"), normals=rng.normal(size=(points, 3)).astype("f4"),
                               corners=order, paint=object(), **more)

    def copies(self, mesh, count=7):
        from ashen_core.scene import Instance
        from studio.scene import Surface
        from studio.swarm import turns
        rng = np.random.default_rng(5)
        look = Surface("#54a6af", emission=.2, tag=17, transmission=.3, brush=.5, thickness=.02)
        # The second and the fifth are mirrored: one way, and all three.
        ways = {1: (.4, -1.3, 2), 4: (-1, -1, -1)}
        return [Instance(mesh, look, rng.normal(size=3)+(128.000001, 0, 0),
                         turns([1, 2, 3], k*.37) @ np.diag(ways.get(k, (.4+.1*k, 1.3, 2))), k != 3) for k in range(count)]

    def packed(self, items):
        from studio.flatten import flatten
        return flatten(SimpleNamespace(objects=items), local=True, optics=True)

    def test_a_group_is_each_copy_alone(self):
        from studio import flatten
        layer = dict(alive=flatten.LAYER)
        for name, mesh in dict(shared=self.mesh(40, 180), shared_layer=self.mesh(40, 180, **layer), long=self.mesh(1500, 2100),
                               as_many=self.mesh(60, 60), few=self.mesh(90, 30), plain=self.mesh(60, None),
                               plain_layer=self.mesh(60, None, **layer)).items():
            items = self.copies(mesh)
            single = [self.packed([item]) for item in items]
            for batch in (flatten.BATCH, 400):
                with self.subTest(mesh=name, batch=batch), patch.object(flatten, "BATCH", batch), \
                        patch.object(flatten, "_copies", wraps=flatten._copies) as groups:
                    rows, casters = self.packed(items)
                    if name != "long" or batch > 400:
                        # The fourth throws no shadow, so it is by itself.
                        self.assertEqual([len(call.args[1]) for call in groups.call_args_list][:1], [min(3, batch//max(mesh.positions.shape[0], 180 if "shared" in name else 0))])
                    np.testing.assert_array_equal(rows, np.concatenate([one for one, _ in single]))
                    np.testing.assert_array_equal(casters, np.concatenate([dark for _, dark in single if dark is not None]))
                    if "layer" in name:
                        self.assertTrue((rows[:, 11] == -flatten.LAYER).all())
            # A mirrored copy is not the one that stands the right way round.
            self.assertFalse(np.array_equal(single[4][0][:, :3], single[5][0][:, :3]))

    def test_a_corner_that_is_not_there_stops_a_group_too(self):
        for bad in (40, -1):
            mesh = self.mesh(40, 180)
            mesh.corners = mesh.corners.astype(int)
            mesh.corners[7] = bad
            for count in (1, 3):                    # a single object, and one group with nothing beside it
                with self.subTest(corner=bad, count=count), self.assertRaisesRegex(IndexError, "does not have"):
                    self.packed(self.copies(mesh, count)[:count])


if __name__ == "__main__":
    unittest.main()
