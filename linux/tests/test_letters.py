"""Letters that stand in a scene: their outlines, the solids cut from them, and their places in a line.

The fonts are made here, so this runs on a computer without any. Fonts it has are tried as well.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageFont

EM, TALL = 1000, 700
STEM = [[(100, 0, 1), (100, 700, 1), (250, 700, 1), (250, 0, 1)]]
BAR_H = [[(80, 0, 1), (80, 700, 1), (220, 700, 1), (220, 420, 1), (480, 420, 1), (480, 700, 1), (620, 700, 1), (620, 0, 1), (480, 0, 1),
          (480, 280, 1), (220, 280, 1), (220, 0, 1)]]


def round_(x, y, wide, tall, turn=1):
    """A round contour of four quadratic curves, clockwise as TrueType has it."""
    c = [(x, y-tall, 1), (x-wide, y-tall, 0), (x-wide, y, 1), (x-wide, y+tall, 0), (x, y+tall, 1), (x+wide, y+tall, 0), (x+wide, y, 1), (x+wide, y-tall, 0)]
    return c[::turn]


RING = [round_(350, 350, 300, 350), round_(350, 350, 160, 200, -1)]
# Two strokes laid over each other, as in the letters of variable fonts.
CROSS = [[(50, 0, 1), (450, 700, 1), (600, 700, 1), (200, 0, 1)], [(50, 700, 1), (200, 700, 1), (600, 0, 1), (450, 0, 1)]]
WEDGE = [[(20, 700, 1), (160, 700, 1), (310, 200, 1), (460, 700, 1), (600, 700, 1), (380, 0, 1), (240, 0, 1)]]
ROOF = [[(20, 0, 1), (240, 700, 1), (380, 700, 1), (600, 0, 1), (460, 0, 1), (310, 500, 1), (160, 0, 1)]]
HAIR = [[(100, 0, 1), (100, 700, 1), (112, 700, 1), (112, 0, 1)]]
# name: (contours or parts (glyph, x, y), width)
GLYPHS = [(STEM, 400), ([], 300), (BAR_H, 700), (RING, 700), (CROSS, 650), (WEDGE, 620), (ROOF, 620), (HAIR, 220),
          ([round_(100, 100, 100, 100), round_(100, 100, 50, 50, -1)], 200), ([(3, 0, 0), (8, 250, 720)], 700), (STEM, 400)]
CODES = {" ": 1, "H": 2, "O": 3, "X": 4, "V": 5, "A": 6, "l": 7, "Ů": 9, "I": 10}
KERN = {(6, 5): -90, (5, 6): -90}


def simple(contours):
    points = [p for c in contours for p in c]
    ends = np.cumsum([len(c) for c in contours])-1
    out = struct.pack(">hhhhh", len(contours), min(p[0] for p in points), min(p[1] for p in points), max(p[0] for p in points), max(p[1] for p in points))
    out += struct.pack(f">{len(ends)}H", *ends)+b"\0\0"+bytes(p[2] for p in points)
    for axis in (0, 1):
        line = [p[axis] for p in points]
        out += struct.pack(f">{len(line)}h", *np.diff([0, *line]))
    return out


def glyph(shape):
    if not shape:
        return b""
    if isinstance(shape[0][0], int):                                     # put together from others
        parts = [struct.pack(">HHhh", 3 | 32*(k < len(shape)-1), *part) for k, part in enumerate(shape)]
        return struct.pack(">hhhhh", -1, 50, 0, 650, 920)+b"".join(parts)
    return simple(shape)


def sfnt(tables, kind=b"\0\1\0\0", start=0):
    head, body, at = kind+struct.pack(">HHHH", len(tables), 0, 0, 0), b"", start+12+16*len(tables)
    for name, data in sorted(tables.items()):
        head += name.encode()+struct.pack(">III", 0, at+len(body), len(data))
        body += data+bytes(-len(data) % 4)
    return head+body


def tables(name="Tiny Test", glyphs=GLYPHS, codes=CODES, kern=KERN):
    drawn = [glyph(s) for s, _ in glyphs]
    drawn = [d+bytes(-len(d) % 4) for d in drawn]
    n = len(glyphs)
    lows = [min((p[0] for c in s for p in c), default=0) if s and not isinstance(s[0][0], int) else 50 if s else 0 for s, _ in glyphs]
    pairs = sorted((ord(c), g) for c, g in codes.items())
    segs = [*pairs, (0xffff, 0)]
    cmap = struct.pack(">HHHH", 2*len(segs), 0, 0, 0)+struct.pack(f">{len(segs)}H", *(c for c, _ in segs))+b"\0\0"
    cmap += struct.pack(f">{len(segs)}H", *(c for c, _ in segs))+struct.pack(f">{len(segs)}H", *((g-c) & 0xffff for c, g in segs))+bytes(2*len(segs))
    cmap = struct.pack(">HHHHI", 0, 1, 3, 1, 12)+struct.pack(">HHH", 4, 6+len(cmap), 0)+cmap
    words = [w.encode("utf-16-be") for w in (name, "Regular", name)]
    names, at = b"", 0
    for k, w in zip((1, 2, 4), words):
        names += struct.pack(">6H", 3, 1, 0x409, k, len(w), at)
        at += len(w)
    pairs = b"".join(struct.pack(">HHh", a, b, v) for (a, b), v in sorted(kern.items()))
    return {
        "head": struct.pack(">IIIIHHQQhhhhHHhhh", 0x10000, 0, 0, 0x5f0f3cf5, 3, EM, 0, 0, 0, 0, 700, 920, 0, 8, 2, 1, 0),
        "hhea": struct.pack(">IhhhHhhhhhhhhhhhH", 0x10000, 900, -200, 0, 700, 0, 0, 700, 1, 0, 0, 0, 0, 0, 0, 0, n),
        "maxp": struct.pack(">IH13H", 0x10000, n, 64, 4, 64, 4, 2, 0, 0, 0, 0, 0, 0, 4, 2),
        "hmtx": b"".join(struct.pack(">Hh", w, low) for (_, w), low in zip(glyphs, lows)),
        "cmap": cmap, "name": struct.pack(">HHH", 0, 3, 6+len(names))+names+b"".join(words),
        "loca": struct.pack(f">{n+1}I", *np.cumsum([0]+[len(d) for d in drawn])), "glyf": b"".join(drawn),
        "kern": struct.pack(">HHHHHHHHH", 0, 1, 0, 14+len(pairs), 1, len(kern), 0, 0, 0)+pairs,
        "post": struct.pack(">IIhhIIIII", 0x30000, 0, 0, 0, 0, 0, 0, 0, 0)}


def say(*what):
    """The program of a letter: numbers, and steps in brackets."""
    return b"".join(struct.pack(">Bh", 28, w) if isinstance(w, int) else bytes(w) for w in what)


def index(some):
    ends = np.cumsum([1]+[len(s) for s in some])
    return struct.pack(">HB", len(some), 2)+struct.pack(f">{len(ends)}H", *ends)+b"".join(some) if some else b"\0\0"


def compact(programs, shared=b"\x0b", within=0):
    """An OpenType font with cubic curves. `within` makes it so many fonts in one, which share a piece of their own."""
    def number(v):
        return b"\x1d"+struct.pack(">i", v)
    letters = fonts = which = private = 0
    for _ in range(2):                                                   # the places are known the second time
        top = number(letters)+b"\x11"
        if within:
            top = number(0)*3+b"\x0c\x1e"+top+number(fonts)+b"\x0c\x24"+number(which)+b"\x0c\x25"
        cff = bytes([1, 0, 4, 2])+index([b"Tiny"])+index([top])+index([])+index([shared])
        letters = len(cff)
        cff += index(programs)
        if within:
            private = len(cff)
            cff += number(6)+b"\x13"+index([shared])
            fonts = len(cff)
            cff += index([number(6)+number(private)+b"\x12"]*within)
            which = len(cff)
            cff += bytes([0]+[0]*len(programs))
    t = tables()
    del t["glyf"], t["loca"]
    return sfnt({**t, "maxp": struct.pack(">IH", 0x5000, len(programs)), "CFF ": cff}, b"OTTO")


def space(contours):
    """The area inside, from the corners and the bulge of every curve."""
    total = 0
    for c in contours:
        q = np.array([p[:2] for p in c], float)
        on = np.array([p[2] for p in c], bool)
        line = q[on]
        cross = lambda a, b: a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
        total += cross(line, np.roll(line, -1, 0)).sum()/2
        for k in np.flatnonzero(~on):
            a, b = q[k-1], q[(k+1) % len(q)]
            total += cross(q[k]-a, b-a)/3
    return abs(total)


def corners(mesh):
    return mesh.positions[mesh.corners].reshape(-1, 3, 3).astype(float)


def volume(mesh):
    t = corners(mesh)
    return (t[:, 0]*np.cross(t[:, 1], t[:, 2])).sum()/6


def pierced(mesh, x, z):
    """How many triangles a line along y passes."""
    t = corners(mesh)[:, :, (0, 2)]-(x, z)
    s = np.stack([t[:, k, 0]*t[:, (k+1) % 3, 1]-t[:, k, 1]*t[:, (k+1) % 3, 0] for k in range(3)], 1)
    return int(((s > 0).all(1) | (s < 0).all(1)).sum())


class Fonts(unittest.TestCase):
    def setUp(self):
        from studio import letters, outlines, solid_letters
        self.letters, self.outlines, self.solid = letters, outlines, solid_letters
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.real = letters.FOLDERS
        change = patch.object(letters, "FOLDERS", (str(self.folder),))
        change.start()
        self.addCleanup(self.forget)
        self.addCleanup(change.stop)
        self.write(sfnt(tables()))

    def forget(self):
        for name in ("fonts", "face", "opened", "draws", "instead", "_open", "ink", "sized", "lay", "cast", "_solid"):
            getattr(self.letters, name).cache_clear()

    def write(self, data, name="tiny.ttf"):
        (self.folder/name).write_bytes(data)
        self.forget()

    def cut(self, text, **more):
        return self.letters.solid(text, **{"font": "Tiny Test", **more})

    def closed(self, mesh, often=1):
        """Every edge is there once each way, by the places of its ends."""
        _, ids = np.unique(mesh.positions, axis=0, return_inverse=True)
        f = ids.ravel()[mesh.corners].reshape(-1, 3)
        self.assertFalse((f == np.roll(f, 1, 1)).any(), "a triangle without an inside")
        there, a = np.unique(np.concatenate([f[:, [k, (k+1) % 3]] for k in range(3)]), axis=0, return_counts=True)
        back, b = np.unique(np.concatenate([f[:, [(k+1) % 3, k]] for k in range(3)]), axis=0, return_counts=True)
        np.testing.assert_array_equal(there, back)
        np.testing.assert_array_equal(a, b)
        self.assertLessEqual(a.max(), often)
        np.testing.assert_allclose(np.linalg.norm(mesh.normals, axis=1), 1, atol=1e-5)


class Solids(Fonts):
    def test_a_letter_is_closed_and_as_large_as_its_outline(self):
        for text, shape in (("H", BAR_H), ("O", RING), ("V", WEDGE), ("I", STEM)):
            with self.subTest(text):
                mesh = self.cut(text, depth=.2, bevel=0)
                self.closed(mesh)
                self.assertAlmostEqual(volume(mesh)/(space(shape)/TALL**2*.2), 1, delta=.002)
                np.testing.assert_allclose([mesh.positions[:, 1].min(), mesh.positions[:, 1].max()], [-.1, .1], atol=1e-6)
                np.testing.assert_allclose([mesh.positions[:, 2].min(), mesh.positions[:, 2].max()], [0, 1], atol=1e-3)

    def test_a_hole_is_open(self):
        mesh = self.cut("O", align="left")
        middle, stroke = (.5, .47), (120/TALL, .47)
        self.assertEqual(pierced(mesh, *middle), 0)
        self.assertGreaterEqual(pierced(mesh, *stroke), 2)
        ring = self.cut("Ů", align="left")
        self.closed(ring)
        self.assertEqual([pierced(ring, *at) for at in ((.5, .47), (350/TALL, 810/TALL))], [0, 0])
        self.assertGreater(pierced(ring, 275/TALL, 810/TALL), 1)

    def test_outlines_may_run_either_way(self):
        turned = [(s if s and isinstance(s[0][0], int) else [c[::-1] for c in s], w) for s, w in GLYPHS]
        want = self.cut("HOŮ", bevel=.02)
        self.write(sfnt(tables(glyphs=turned)))
        mesh = self.cut("HOŮ", bevel=.02)
        self.closed(mesh)
        self.assertAlmostEqual(volume(mesh), volume(want), delta=1e-5)

    def test_strokes_that_overlap_become_one(self):
        mesh = self.cut("X", depth=.1, bevel=0)
        self.closed(mesh)
        x, z = (v.ravel() for v in np.meshgrid(np.arange(650)+.5, np.arange(700)+.5))
        one = (x > 50+z*4/7) & (x < 200+z*4/7)
        other = (x > 450-z*4/7) & (x < 600-z*4/7)
        self.assertAlmostEqual(volume(mesh)*TALL**2/.1/(one | other).sum(), 1, delta=.002)
        self.assertEqual(pierced(mesh, 1e-4, .5003), 2)                  # one front and one back in the middle, nothing within
        self.closed(self.cut("X", bevel=.03))

    def test_the_edge_is_rounded_by_the_bevel(self):
        flat, mesh = self.cut("H", depth=.2, bevel=0), self.cut("H", depth=.2, bevel=.04)
        self.closed(mesh)
        side = mesh.positions[np.abs(mesh.normals[:, 1]) < 1e-6]
        self.assertAlmostEqual(side[:, 1].min(), -.1+.04, delta=1e-4)
        front = mesh.positions[mesh.normals[:, 1] < -.99999]
        self.assertAlmostEqual(front[:, 2].min(), .04, delta=1e-3)
        # What a quarter of a circle leaves out, along the outline. Corners take a little of it back.
        rim = sum(np.hypot(*np.subtract(a[:2], b[:2])) for a, b in zip(BAR_H[0], BAR_H[0][1:]+BAR_H[0][:1]))/TALL
        self.assertAlmostEqual((volume(flat)-volume(mesh))/(rim*.04**2*(1-np.pi/4)), 1, delta=.06)
        # All of it lies on the circle around the edge, and the light sees it so.
        p, n = mesh.positions, mesh.normals
        bent = (n[:, 1] < -.01) & (n[:, 1] > -.99)
        np.testing.assert_allclose(p[bent][:, 1], -.1+.04*(1+n[bent][:, 1]), atol=1e-4)

    def test_curves_are_smooth_and_corners_sharp(self):
        o, h = self.cut("O", bevel=0), self.cut("H", bevel=0)
        for mesh, most in ((o, 1), (h, 2)):
            side = np.abs(mesh.normals[:, 1]) < .5
            _, where = np.unique(mesh.positions[side], axis=0, return_inverse=True)
            self.assertEqual(np.bincount(where.ravel()).max(), most)
        self.assertEqual(len(np.unique(np.round(h.normals, 4), axis=0)), 6)
        self.assertLess(len(o.corners)//3, 1000)

    def test_a_bevel_wider_than_the_stroke_ends_in_a_ridge(self):
        for text in ("l", "HlO", "Ů"):
            mesh = self.cut(text, depth=.3, bevel=.2)
            self.closed(mesh)
            self.assertGreater(volume(mesh), 0)
        self.assertGreater(self.cut("l", depth=.3, bevel=.2).positions[:, 1].min(), -.15+.05)
        self.closed(self.cut("H", depth=.1, bevel=.1))                   # all of the side is round

    def test_the_net_and_the_strips_cut_the_same_letter(self):
        quick = {c: self.cut(c, bevel=.03) for c in "HOVX"}
        self.forget()
        with patch.object(self.solid, "strips", return_value=None):
            for c, one in quick.items():
                other = self.cut(c, bevel=.03)
                self.closed(other)
                self.assertAlmostEqual(volume(other)/volume(one), 1, delta=.001)


class Lines(Fonts):
    def test_a_line_is_as_long_as_the_title(self):
        """With the room between A and V taken in as the font says."""
        L, which = self.letters, self.letters.face("Tiny Test")
        for text in ("AVAVA", "HOXV", "VA H"):
            font = L.carved(which)
            self.assertAlmostEqual(font.place(text)[1]*EM, L.opened(which, EM).getlength(text), delta=.51)
        self.assertAlmostEqual(L.carved(which).place("AVA")[1]*EM, 3*620-180, delta=.51)
        for spacing in (0, .3):
            wide = np.ptp(self.cut("AVAHO", bevel=0, spacing=spacing).positions[:, 0])
            title = L.cover("AVAHO", "Tiny Test", "center", spacing, 1.25, 200).shape[1]-2
            self.assertAlmostEqual(wide*200, title, delta=1.6)

    def test_letters_come_one_by_one_and_stand_where_the_word_has_them(self):
        ones, whole = self.letters.singles("HO\nOŮ", font="Tiny Test"), self.cut("HO\nOŮ")
        self.assertEqual(len(ones), 4)
        self.assertIs(ones[1][0], ones[2][0])                            # cut once
        for mesh, middle in ones:
            self.closed(mesh)
            np.testing.assert_allclose(mesh.positions.min(0)[[0, 2]], -mesh.positions.max(0)[[0, 2]], atol=1e-4)
        every = np.concatenate([mesh.positions+middle for mesh, middle in ones])
        np.testing.assert_allclose([every.min(0), every.max(0)], [whole.positions.min(0), whole.positions.max(0)], atol=1e-4)
        self.assertAlmostEqual(ones[0][1][2]-ones[2][1][2], 1.25*EM/TALL, delta=1e-3)
        self.assertIs(whole, self.cut("HO\nOŮ"))

    def test_without_the_library_that_shapes_words(self):
        want = self.cut("HOX", spacing=.1).positions
        self.forget()
        with patch.object(self.letters, "_shaper", return_value=None):
            np.testing.assert_allclose(self.cut("HOX", spacing=.1).positions, want, atol=2e-3)
            with self.assertRaisesRegex(ValueError, "joins and orders"):
                self.letters.carved(self.letters.face("Tiny Test")).place("\u0633\u0644")

    def test_a_computer_without_fonts(self):
        """The one Pillow carries is cut, and its line is as long as the title too."""
        L = self.letters
        with patch.object(L, "FOLDERS", ()):
            self.forget()
            self.assertIsNone(L.face(L.FONT))
            font = L.carved(None)
            for text in ("Hello & AVA", "ASHEN"):
                self.closed(L.solid(text))
                self.assertAlmostEqual(font.place(text)[1]*font.em, L.opened(None, font.em).getlength(text), delta=.51)

    def test_nothing_typed_is_a_speck(self):
        for text in ("", " ", "\n"):
            self.assertLess(np.abs(self.cut(text).positions).max(), 1e-5)

    def test_what_cannot_be_drawn_is_said(self):
        for text, more, words in (("H", {"font": "Tiny Tesst"}, "No font called Tiny Tesst on this computer. Close to it: Tiny Test"),
                                  ("Hж", {}, "No font on this computer draws ж"), ("H", {"bevel": .5}, "Choose a bevel from 0 to 0.12"),
                                  ("H", {"align": "middle"}, "Align text"), ("H"*5001, {}, "5,000"), ("H", {"depth": float("nan")}, "Choose a depth")):
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                self.cut(text, **more)
        with patch.object(self.letters, "MOST", 100), self.assertRaisesRegex(ValueError, "more than 100 triangles"):
            self.cut("OH")

    def test_every_letter_of_czech_and_more(self):
        """With the fonts of this computer, if it has any."""
        with patch.object(self.letters, "FOLDERS", self.real):
            self.forget()
            named = self.letters.fonts()[0]
            some = [n for n in ("DejaVu Sans Bold", "Liberation Serif", "Ubuntu Sans Bold", "FreeSerif", "Loma Bold") if self.letters.plain(n) in named]
            if not some:
                self.skipTest("no fonts here")
            for font in some:
                for text in ("Příliš žluťoučký kůň", "ĎÁBELSKÉ ÓDY", "B8&@iß"):
                    mesh = self.letters.solid(text, font=font, bevel=.02)
                    self.closed(mesh, often=2)
                    which = self.letters.face(font)
                    self.assertAlmostEqual(self.letters.carved(which).place(text)[1]*self.letters.carved(which).em,
                                           self.letters.opened(which, self.letters.carved(which).em).getlength(text), delta=len(text))


class Files(Fonts):
    def read(self, data, index=0, style=None):
        return self.outlines.Outlines(data, index, style)

    def test_a_cut_or_crooked_file_is_an_error_with_words(self):
        whole = sfnt(tables())
        random, said = np.random.default_rng(5), 0
        files = [whole[:k] for k in range(0, len(whole), 97)]
        for _ in range(400):
            data = bytearray(whole)
            for at in random.integers(0, len(data), random.integers(1, 12)):
                data[at] = random.choice((0, 1, 127, 128, 255))
            files.append(bytes(data))
        for data in files:
            try:
                font = self.read(data)
                font.letters()
                for k in range(11):
                    self.solid.clean(self.solid.flatten(font(k), 1.4))
            except ValueError as e:
                said += 1
                self.assertGreater(len(str(e)), 10)
        self.assertGreater(said, 100)

    def test_limits(self):
        def but(**more):
            return sfnt({**tables(), **more})
        circle = [(STEM, 400), ([(2, 0, 0)], 400), ([(1, 0, 0)], 400)]
        bomb = [(STEM, 400)]+[([(k, 0, 0)]*9, 400) for k in range(6)]
        many = struct.pack(">hhhhhHH", 1, 0, 0, 0, 0, 65000, 0)
        for data, k, words in ((sfnt(tables(glyphs=circle)), 1, "too many others"), (sfnt(tables(glyphs=bomb)), 6, "too many others"),
                               (but(glyf=many, loca=struct.pack(">12I", 0, *[len(many)]*11)), 0, "too many points"),
                               (but(loca=struct.pack(">12I", *[2**31]*6, *[2**32-1]*6)), 5, "past its end"),
                               (but(hhea=bytes(36)), 0, "width"), (b"ttcf"+struct.pack(">III", 0, 1, 2**31), 0, "too early")):
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                self.read(data)(k)
        few = tables()
        del few["glyf"]
        with self.assertRaisesRegex(ValueError, "no outlines"):
            self.read(sfnt(few))

    def test_a_font_that_cannot_be_cut_names_one_that_can(self):
        self.write(sfnt(tables("DejaVu Sans Bold")), "good.ttf")
        read = self.outlines.Outlines

        def broken(data, *more):
            if b"D\0e\0j\0a" not in data:
                raise ValueError("it holds pictures of letters and no outlines")
            return read(data, *more)
        with patch.object(self.outlines, "Outlines", broken):
            with self.assertRaisesRegex(ValueError, "No solid letters can be cut from Tiny Test.*no outlines. DejaVu Sans Bold works"):
                self.cut("H")
        # A damaged letter is known when it is needed.
        self.forget()
        with patch.object(read, "_truetype", side_effect=self.outlines.Broken("it ends too early")):
            with self.assertRaisesRegex(ValueError, "cannot be cut from the font file tiny.ttf: it ends too early"):
                self.cut("H")

    def test_a_font_from_a_collection(self):
        one, two = tables("Tiny First"), tables("Tiny Second", glyphs=[(STEM, 400)]*len(GLYPHS))
        start = 12+4*2
        first = sfnt(one, start=start)
        data = b"ttcf"+struct.pack(">IIII", 0x10000, 2, start, start+len(first))+first+sfnt(two, start=start+len(first))
        self.assertEqual([len(self.read(data, k)(3)) for k in (0, 1)], [2, 1])
        self.write(data, "both.ttc")
        self.assertGreater(len(self.cut("O", font="Tiny First").corners), len(self.cut("O", font="Tiny Second").corners))
        self.closed(self.cut("O", font="Tiny Second"))

    def test_a_style_of_a_variable_font(self):
        """At its end the right side of the stem lies 100 units further right. The font names one point of each side."""
        axis = struct.pack(">4siiiHH", b"wght", 100*65536, 400*65536, 900*65536, 0, 1)
        styles = b"".join(struct.pack(">HHi", 1, 0, v*65536) for v in (400, 900, 650))
        fvar = struct.pack(">HHHHHHHH", 1, 0, 16, 2, 1, 20, 3, 8)+axis+styles
        tuple_ = struct.pack(">HHh", 0, 0xa000, 16384)                   # its own peak and its own points
        body = bytes([2, 1, 0, 2])+bytes([1, 0, 100])+bytes([129])       # points 0 and 2, moved 0 and 100, and not up or down
        data = struct.pack(">HH", 1, 4+6)+struct.pack(">H", len(body))+tuple_[2:]+body
        data += bytes(len(data) % 2)
        n = len(GLYPHS)
        gvar = struct.pack(">HHHHIHHI", 1, 0, 1, 0, 20+4*(n+1), n, 1, 20+4*(n+1))+struct.pack(f">{n+1}I", *[0]*n, len(data))+data
        font = sfnt({**tables(), "fvar": fvar, "gvar": gvar})
        right = [max(p[0] for start, pieces in self.read(font, 0, style)(10) for p in (start, *pieces)) for style in (None, 0, 1, 2)]
        self.assertEqual(right, [250, 250, 350, 300])
        left = [min(p[0] for start, pieces in self.read(font, 0, style)(10) for p in (start, *pieces)) for style in (0, 1)]
        self.assertEqual(left, [100, 100])
        with self.assertRaisesRegex(ValueError, "style"):
            self.read(font, 0, 3)

    def test_a_font_of_cubic_curves(self):
        square = say(100, 0, [21], 300, [6], 700, [7], -300, [6], [14])  # hlineto and vlineto
        curve = say(500, 100, 0, [21], 0, 200, 300, 200, 0, -400, [8], -107, [29], [14])    # a width first, then a piece they share
        shared = say(-300, 0, [5], [11])
        font = self.read(compact([square, curve], shared))
        self.assertEqual(font(0), [((100, 0), [(400, 0), (400, 700), (100, 700)])])
        self.assertEqual(font(1), [((100, 0), [(100, 200, 400, 400, 400, 0), (100, 0)])])
        loops = self.solid.clean(self.solid.flatten(font(1), 1))
        t = np.linspace(0, 1, 100001)
        x, y = 100*(1-t)**3+300*(1-t)**2*t+1200*(1-t)*t*t+400*t**3, 600*(1-t)**2*t+1200*(1-t)*t*t
        self.assertAlmostEqual(sum(self.solid.twice(l.p) for l in loops)/2/1024**2/np.trapezoid(y, x), 1, delta=.003)
        with self.assertRaisesRegex(ValueError, "missing"):              # a piece that is not there
            self.read(compact([say(1, [10]), square], shared))(0)
        for k in range(len(font.cff.data)):                              # cut anywhere, it says so
            with self.assertRaises(ValueError):
                self.outlines._Cff(font.cff.data[:k], EM).draw(1)

    def test_a_program_that_counts_without_end_is_stopped(self):
        """Its numbers stay as small as the format has them, and so does its place."""
        grow = say(2, *[[12, 27], [12, 24]]*40, [22], [14])              # dup and mul: 2, 4, 16, 256 and on
        add = say(30000, 30000, [12, 10], 0, [21], [14])
        walk = say(0, 0, [21], *[30000, 0, [5]]*4, [14])
        fine = say(181, 180, [12, 24], 0, [21], 5, 5, [5], 5, 0, [5], [14])
        self.assertEqual(self.read(compact([fine, fine]))(0)[0][0], (32580, 0))
        for program, words in ((grow, "too large"), (add, "too large"), (walk, "too far")):
            with self.assertRaisesRegex(ValueError, words):
                self.read(compact([program, program]))(0)

    def test_fonts_within_a_font_are_few_and_read_when_needed(self):
        square = say(100, 0, [21], 300, [6], 700, [7], -300, [6], [14])
        with self.assertRaisesRegex(ValueError, "too many fonts"):
            self.read(compact([square, square], within=300))
        cff = self.outlines._Cff
        with patch.object(cff, "_index", autospec=True, side_effect=cff._index) as index:
            font = self.read(compact([say(-107, [10], [14]), square], say(100, 0, [21], 300, [6], 700, [7], [11]), within=200))
            before = index.call_count
            self.assertLess(before, 10)
            for _ in range(3):
                font.cff.draw(0)
                self.assertEqual(index.call_count, before+1)
        self.assertEqual(font(0), [((100, 0), [(400, 0), (400, 700)])])

    def test_a_curve_is_refused_before_it_is_divided(self):
        big, long = 1e9, [((0, 0), [(300, 700, 600, 0)]*200)]*20
        with patch.object(np, "linspace", side_effect=AssertionError("made room first")):
            with self.assertRaisesRegex(ValueError, "too large"):
                self.solid.flatten([((0, 0), [(big, 0, big, big)])], 1)
            with self.assertRaisesRegex(ValueError, "too large"):
                self.solid.flatten([((0, 0), [(big, 0), (big, big)])], 1)
        with patch.object(self.solid, "MOST", 500), patch.object(np, "linspace", side_effect=np.linspace) as made:
            with self.assertRaisesRegex(ValueError, "too many corners"):
                self.solid.flatten(long, 1)
            self.assertLessEqual(sum(call.args[2]-1 for call in made.call_args_list), 500)
        with self.assertRaisesRegex(ValueError, "reach too far"):
            self.solid.cut([(self.solid.clean(self.solid.flatten([((0, 0), [(9, 0), (9, 9)])], 100)), (1e9, 0))], .1, 0)


class Scenes(Fonts):
    def test_a_word_stands_in_a_scene(self):
        """Drawn small. The middle of O shows what is behind it, and its stroke does not."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader

        def draw(words):
            s = Stage(0, 4)
            s.camera((0, -9, .5), (0, 0, .5), 24)
            s.light((-.3, -1, .4), 1.6, ambient=.4, fog=0, horizon=(.1, .1, .1), zenith=(.1, .1, .1))
            if words:
                many = s.text(words, (0, 0, 0), 1, font="Tiny Test", depth=.1, color="#e0a040", letters=True)
                self.assertEqual(len(many), 3)
                many[2].position += (0, 0, 40)                           # each goes its own way
            with Renderer(192, 108, 256, 1, source=shader({})) as r:
                picture = r.render(s.scene, s.view).astype(int)[..., :3]
                self.assertEqual(r.ctx.error, "GL_NO_ERROR")
            return picture
        there = np.abs(draw("HOI")-draw("")).max(-1) > 40
        ones = self.letters.singles("HOI", font="Tiny Test")

        def at(x, z):
            scale = 54/(9*np.tan(np.radians(12)))
            return there[round(54-(z-.5)*scale), round(96+x*scale)]
        middle = ones[1][1][0]
        self.assertFalse(at(middle, .5))
        self.assertTrue(at(middle-.32, .5) and at(middle+.32, .5))
        self.assertTrue(at(ones[0][1][0], .5))
        self.assertFalse(at(ones[2][1][0], .5))

    def test_a_scene_of_data_takes_text(self):
        from studio.scene import Shot
        from studio.schema import Problem
        from studio.agent import load

        def shot(**more):
            data = load("start")
            data["objects"]["word"] = {"shape": "text", "text": "AVA", "font": "Tiny Test", "material": next(iter(data["materials"])), **more}
            return Shot(data)
        mesh = shot(size=2, spacing=.1).meshes["word"]
        self.closed(mesh)
        self.assertGreater(np.ptp(mesh.positions[:, 0]), 2)
        with self.assertRaises(Problem) as said:
            shot(font="Tiny Tests")
        self.assertIn("No font called Tiny Tests", str(said.exception))
        self.assertIn("word.font", str(vars(said.exception)))


if __name__ == "__main__":
    unittest.main()
