"""Czech letters, solid and flat, and what a damaged or hostile font file may do to them.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import unicodedata
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import find_objects, label
import shapely as sh

from studio import letters, type_mesh

FONTS = "DejaVu Sans", "Liberation Sans Bold", "Ubuntu Sans Bold", "Arial Bold", "Noto Sans Bold"
ABOVE, BESIDE = "řůňěŘŮŇŤĎĚ", "ťď"


def forget():
    for f in (letters.fonts, letters.face, letters.opened, letters.draws, letters.instead, type_mesh._font, type_mesh._glyph, type_mesh._cluster,
              type_mesh._letter, type_mesh.build):
        f.cache_clear()


class CzechLetters(unittest.TestCase):
    """A letter falls into its body and its mark. Both come as boxes: left, bottom, right, top, in capitals."""

    def setUp(self):
        self.fonts = [f for f in FONTS if letters.plain(f) in letters.fonts()[0]]
        if not self.fonts:
            self.skipTest("none of these fonts is here: "+", ".join(FONTS))

    def fits(self, letter, body, mark, plain):
        np.testing.assert_allclose(body, plain, atol=.03)                # the letter below its mark is the plain one
        middle, height = (mark[0]+mark[2])/2, body[3]-body[1]
        if letter in ABOVE:
            self.assertGreater(mark[1], body[1]+.85*height)              # the ring of DejaVu's Ů sits down between its arms
            self.assertGreater(mark[3], body[3]+.1)
            self.assertLess(abs(middle-(body[0]+body[2])/2), .25*(body[2]-body[0]))
        else:                                                            # beside the stem, near its top
            self.assertGreater(middle, body[0]+.6*(body[2]-body[0]))
            self.assertGreater(mark[1], body[1]+.5*height)

    def test_every_mark_of_solid_letters_is_on_its_own_letter(self):
        def shape(mesh, at):
            front = mesh.positions.reshape(-1, 3, 3)[mesh.normals[::3, 1] < -.99][:, :, (0, 2)]
            parts = sh.get_parts(sh.unary_union(sh.polygons(front+at[[0, 2]]).tolist()).buffer(1e-4))
            return sorted(parts, key=lambda p: -p.area)
        for font in self.fonts:
            plain = {c: letters.singles(c, font=font, bevel=0, align="left")[0] for c in "runteRUNTDEd"}
            for text in (ABOVE+BESIDE, unicodedata.normalize("NFD", ABOVE+BESIDE)):
                ones = letters.singles(text, font=font, bevel=0, align="left", spacing=.4)
                self.assertEqual(len(ones), len(ABOVE+BESIDE))
                for letter, (mesh, at) in zip(ABOVE+BESIDE, ones):
                    with self.subTest(font=font, letter=letter, composed=text == ABOVE+BESIDE):
                        parts = shape(mesh, at)
                        self.assertEqual(len(parts), 2)
                        body, mark = parts
                        own, = shape(*plain[unicodedata.normalize("NFD", letter)[0]])
                        shift = np.tile([body.bounds[0]-own.bounds[0], 0], 2)
                        self.fits(letter, body.bounds, mark.bounds, np.add(own.bounds, shift))
                        self.assertEqual(len(mark.interiors), int(letter in "ůŮ"))      # a ring has a hole, a caron has none

    def test_every_mark_of_flat_letters_is_on_its_own_letter(self):
        high = 160

        def boxes(text, font):
            """Of everything between two capitals that hold the line, by its left side and from the line up."""
            ink = letters.cover(f"I{text}I", font, "left", .4, 1.3, high) > .5
            seen, _ = label(ink, np.ones((3, 3)))
            found = [(c.start/high, 1-r.stop/high, c.stop/high, 1-r.start/high) for r, c in find_objects(seen)]
            first, *between, last = sorted(found)
            self.assertAlmostEqual(first[1], last[1])
            return sorted((np.subtract(b, np.tile([0, first[1]], 2)) for b in between), key=lambda b: (b[0]-b[2])*(b[3]-b[1]))
        for font in self.fonts:
            for letter in ABOVE+BESIDE:
                with self.subTest(font=font, letter=letter):
                    found = boxes(letter, font)
                    self.assertEqual(len(found), 2)
                    own, = boxes(unicodedata.normalize("NFD", letter)[0], font)
                    self.fits(letter, found[0], found[1], own+np.tile([found[0][0]-own[0], 0], 2))


def sfnt(tables, kind=b"\0\1\0\0"):
    head, body, at = kind+struct.pack(">HHHH", len(tables), 0, 0, 0), b"", 12+16*len(tables)
    for name, data in sorted(tables.items()):
        head += name.encode()+struct.pack(">III", 0, at+len(body), len(data))
        body += data+bytes(-len(data) % 4)
    return head+body


def outline(*contours):
    """A TrueType letter of points (x, y, on the line)."""
    points = np.array([p for c in contours for p in c])
    low, top = points.min(0), points.max(0)
    out = struct.pack(">hhhhh", len(contours), low[0], low[1], top[0], top[1])
    out += (np.cumsum([len(c) for c in contours])-1).astype(">u2").tobytes()+b"\0\0"+points[:, 2].astype("u1").tobytes()
    return out+b"".join(np.diff(points[:, k], prepend=0).astype(">i2").tobytes() for k in (0, 1))


BAR = outline([(80, 0, 1), (80, 700, 1), (620, 700, 1), (620, 0, 1)])
DIAMOND = outline([(100, 350, 1), (350, 700, 1), (600, 350, 1), (350, 0, 1)])


def font(letter=DIAMOND, capital=BAR, em=1000, name="Tiny Test".encode("utf-16-be"), platform=(3, 1, 0x409), **more):
    """A TrueType font with H and O, and more tables if need be."""
    glyphs = [g+bytes(-len(g) % 4) for g in (BAR, capital, letter)]
    segments = [(72, 1-72), (79, 2-79), (0xffff, 1)]
    ends, steps = (struct.pack(">3H", *(s[k] & 0xffff for s in segments)) for k in (0, 1))
    cmap = struct.pack(">HHHH", 6, 0, 0, 0)+ends+b"\0\0"+ends+steps+bytes(6)
    cmap = struct.pack(">HHHHI", 0, 1, 3, 1, 12)+struct.pack(">HHH", 4, 6+len(cmap), 0)+cmap
    names = b"".join(struct.pack(">6H", *platform, k, len(name), 0) for k in (1, 4))
    return sfnt({
        "head": struct.pack(">IIIIHHQQhhhhHHhhh", 0x10000, 0, 0, 0x5f0f3cf5, 3, em, 0, 0, 0, 0, 700, 700, 0, 8, 2, 1, 0),
        "hhea": struct.pack(">IhhhHhhhhhhhhhhhH", 0x10000, 900, -200, 0, 700, 0, 0, 700, 1, 0, 0, 0, 0, 0, 0, 0, 3),
        "maxp": struct.pack(">IH13H", 0x10000, 3, 65535, 4, 64, 4, 2, 0, 0, 0, 0, 0, 0, 4, 2),
        "hmtx": struct.pack(">HhHhHh", 700, 0, 700, 0, 700, 0), "cmap": cmap, "name": struct.pack(">HHH", 0, 2, 30)+names+name,
        "loca": struct.pack(">4I", *np.cumsum([0]+[len(g) for g in glyphs])), "glyf": b"".join(glyphs),
        "post": struct.pack(">IIhhIIIII", 0x30000, 0, 0, 0, 0, 0, 0, 0, 0), **more})


class FontFiles(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        change = patch.object(letters, "FOLDERS", (str(self.folder),))
        change.start()
        self.addCleanup(forget)
        self.addCleanup(change.stop)
        self.write(font())

    def write(self, data, name="tiny.ttf"):
        (self.folder/name).write_bytes(data)
        forget()

    def draw(self, text="HO", name="Tiny Test"):
        with redirect_stderr(io.StringIO()):                              # which other font it takes
            solid = letters.solid(text, font=name, bevel=.01)
        self.assertTrue(np.isfinite(solid.positions).all())
        return solid, letters.cover(text, name, "center", 0, 1.3, 20)

    def test_the_small_font_draws(self):
        solid, flat = self.draw()
        np.testing.assert_allclose(np.ptp(solid.positions[:, 2]), 1, atol=1e-4)
        self.assertEqual(flat.shape[0], 22)

    def test_a_cut_or_crooked_file_never_breaks_off(self):
        """It draws, with another font if need be, or it says why not."""
        whole, random = font(), np.random.default_rng(5)
        files = [whole[:k] for k in range(0, len(whole), 23)]
        for _ in range(150):
            data = bytearray(whole)
            for at in random.integers(0, len(data), random.integers(1, 12)):
                data[at] = random.choice((0, 1, 127, 128, 255))
            files.append(bytes(data))
        said = drawn = 0
        for data in files:
            self.write(data)
            try:
                self.draw()
                drawn += 1
            except ValueError as e:
                self.assertNotIsInstance(e, UnicodeError)
                said += 1
        self.assertGreater(min(said, drawn), 5)

    def test_what_is_no_font_file_is_passed_over(self):
        pipe = self.folder/"pipe.ttf"
        os.mkfifo(pipe)
        with (self.folder/"huge.ttf").open("wb") as f:
            f.write(font(name="Huge".encode("utf-16-be")))
            f.truncate(2**28+1)                                         # takes no room on the disk
        # Opened after a while, so that waiting for it ends.
        late = subprocess.Popen(["sh", "-c", 'sleep 4; : <> "$0"', str(pipe)])
        self.addCleanup(late.wait)
        self.addCleanup(late.kill)
        forget()
        start = time.monotonic()
        self.assertEqual(set(letters.fonts()[0].values()), {(str(self.folder/"tiny.ttf"), 0, None)})
        self.assertLess(time.monotonic()-start, 3)

    def test_a_style_whose_name_is_no_text_stops_no_other_font(self):
        axis = struct.pack(">4siiiHH", b"wght", 100*65536, 400*65536, 900*65536, 0, 1)
        fvar = struct.pack(">HHHHHHHH", 1, 0, 16, 2, 1, 20, 1, 8)+axis+struct.pack(">HHi", 1, 0, 400*65536)
        self.write(font(name=b"\xc9t\xe9", platform=(1, 0, 0), fvar=fvar), "aaa.ttf")
        self.assertIn((str(self.folder/"aaa.ttf"), 0, None), letters.fonts()[0].values())      # in its plain style
        self.draw()

    def test_a_style_without_a_name_does_not_end_the_program(self):
        for named, weight in ((1, 700), (9, 400)):                       # the style FreeType adds has none, then that of the font
            axis = struct.pack(">4siiiHH", b"wght", 100*65536, 400*65536, 900*65536, 0, 1)
            fvar = struct.pack(">HHHHHHHH", 1, 0, 16, 2, 1, 20, 1, 8)+axis+struct.pack(">HHi", named, 0, weight*65536)
            self.write(font(fvar=fvar))
            self.draw()

    def test_a_font_without_a_height_says_so(self):
        for capital in (b"", outline([(80, -700, 1), (80, -10, 1), (620, -10, 1)])):
            self.write(font(capital=capital))
            with self.assertRaisesRegex(ValueError, "no capital H|No font on this computer draws H"):
                letters.cover("O", "Tiny Test", "center", 0, 1.3, 20)
        # One whose capitals are a dot makes everything else endless.
        self.write(font(capital=outline([(0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)]), em=16384))
        with self.assertRaisesRegex(ValueError, "larger than any screen"):
            letters.cover("O", "Tiny Test", "center", 0, 1.3, 20)

    def test_a_letter_asks_for_no_more_than_a_letter_needs(self):
        random = np.random.default_rng(2)
        scribble = np.c_[random.integers(-16000, 16000, (6000, 2)), np.ones(6000, int)]
        bends = np.c_[random.integers(-16000, 16000, (3000, 2)), np.arange(3000) % 2]
        nest = [[(k, k, 1), (k, 9000-k, 1), (9000-k, 9000-k, 1), (9000-k, k, 1)] for k in range(2600)]
        many = [[(x, y, 1), (x, y+9, 1), (x+9, y+9, 1)] for x in range(0, 800, 10) for y in range(0, 800, 10)]
        for name, data in (("lines across each other", font(outline(scribble))), ("long curves in a tiny grid", font(outline(bends), em=16)),
                           ("contours within contours", font(outline(*nest))), ("many contours", font(outline(*many)))):
            with self.subTest(name):
                self.write(data)
                start = time.monotonic()
                with patch.object(letters, "draws", return_value=True), self.assertRaisesRegex(ValueError, "tiny.ttf holds a letter with too many"):
                    letters.solid("O", font="Tiny Test")
                self.assertLess(time.monotonic()-start, 20)
        # A letter as large as they come is no glyph that Pillow has to paint.
        self.write(font(outline([(-16000, -16000, 1), (-16000, 16000, 1), (16000, 16000, 1), (16000, -16000, 1)]), em=16))
        with self.assertRaisesRegex(ValueError, "No font on this computer draws O"):
            letters.solid("O", font="Tiny Test")


if __name__ == "__main__":
    unittest.main()
