"""Letters on Linux: any font this computer has, by the names mac/studio/letters.py takes.

CoreText finds and places letters on the Mac. Here Pillow does, with the fonts in the usual folders and
the one it carries. Letters that stand in a scene are placed by the same code as titles. outlines.py reads
their outlines from the font file and solid_letters.py cuts them, and what is cut is kept.

Modified 2026-12-25 by qxp1X, unofficial Linux work: letters that stand in a scene.
"""
import ctypes as ct
from difflib import get_close_matches
from functools import cache, lru_cache
import os
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features
from scipy.sparse.csgraph import connected_components

from ashen_core import Mesh
from . import outlines, solid_letters
from .world import settle

FONT = "Helvetica Neue Bold"
FINE = 4                                             # dots across one pixel
FOLDERS = ("/usr/share/fonts", "/usr/local/share/fonts", "~/.local/share/fonts", "~/.fonts")
ALIKE = ("Helvetica Bold", "Nimbus Sans Bold", "Liberation Sans Bold", "Arimo Bold", "Inter Bold", "Noto Sans Bold", "Open Sans Bold",
         "Roboto Bold", "Ubuntu Sans Bold", "Ubuntu Bold", "Cantarell Bold", "DejaVu Sans Bold", "FreeSans Bold")
MOST = 2000000                                       # triangles of one text
PLAINEST = ("regular", "book", "roman", "normal", "medium", "")


def plain(name):
    return re.sub(r"[\W_]+", "", name.lower())


@cache
def fonts():
    """Every font by the names it goes by, as (file, number in it, style of a variable font), and the full names of each family."""
    named, families = {}, {}
    files = [Path(root, f) for folder in FOLDERS for root, _, some in os.walk(Path(folder).expanduser()) for f in some
             if f.lower().endswith((".ttf", ".otf", ".ttc", ".otc"))]
    for file in sorted(files):
        for index in range(64 if file.suffix.lower() in (".ttc", ".otc") else 1):
            try:
                font = ImageFont.truetype(file, 32, index)
            except OSError:                                              # past the last one, or one Pillow cannot scale
                break
            family, style = font.getname()
            try:
                styles = [s.decode() for s in font.get_variation_names()]
            except OSError:
                styles = []
            for one in styles or [style or ""]:
                full = f"{family} {one}".strip()
                named.setdefault(plain(full), (str(file), index, one if styles else None))
                families.setdefault(plain(family or ""), {}).setdefault(full, one)
    for family, some in families.items():                                # the family alone is its plainest style
        best = min(some, key=lambda full: PLAINEST.index(plain(some[full])) if plain(some[full]) in PLAINEST else 9)
        named.setdefault(family, named[plain(best)])
    return named, {family: list(some) for family, some in families.items()}


@cache
def face(name):
    """Find a font by the name a person would type. None is the one Pillow carries, for a computer without any."""
    named, families = fonts()
    want = plain(name)
    if want in named:
        return named[want]
    family = max((f for f in families if f and want.startswith(f)), key=len, default=None)
    near = families[family] if family else [families[f][0] for f in get_close_matches(want, families, 5, .8)]
    if near and want != plain(FONT):
        raise ValueError(f"No font called {name} on this computer. Close to it: "+", ".join(near[:12]))
    # A shot from another computer still draws, in the standard font and as heavy as it asked.
    heavy = any(w in want for w in ("bold", "heavy", "black"))
    alike = next((n if heavy else n.removesuffix(" Bold") for n in ALIKE if plain(n) in named), None)
    if want != plain(FONT):
        print(f"{name} is not on this computer, so its words are drawn in {alike or 'the font Pillow carries'}. A font file in ~/.local/share/fonts is found by name.", file=sys.stderr)
    return named[plain(alike)] if alike else None


@cache
def opened(which, size):
    if which is None:
        return ImageFont.load_default(size)
    file, index, style = which
    font = ImageFont.truetype(file, size, index)
    if style:
        font.set_variation_by_name(style)
    return font


@cache
def draws(which, letter):
    """Whether a font has a letter. One it lacks looks like a code that no font has."""
    try:
        font = opened(which, 64)
        seen, none = (font.getmask(c) for c in (letter, "\U0010ffff"))
    except OSError:
        return False
    return seen.size != none.size or bytes(seen) != bytes(none)


@cache
def instead(which, letter, fit=None):
    """The font to draw a letter with: the title's own, or the first that has it and is `fit`."""
    if letter.isspace() or unicodedata.category(letter) in ("Cc", "Cf", "Mn", "Me") or draws(which, letter):
        return which
    named = fonts()[0]
    for other in dict.fromkeys((*(named[plain(n)] for n in ALIKE if plain(n) in named), *named.values())):
        if draws(other, letter) and (fit is None or fit(other)):
            return other
    raise ValueError(f"No font on this computer draws {letter}. Show it with a picture instead")


def pieces(words, own, spacing, fit=None):
    """A line as what one font draws at once: [font, letters]. Letters that keep a distance are drawn one by one, accents
    along with them."""
    parts = []
    for letter in words:
        which = own if own is not None and letter.isspace() else instead(own, letter, fit)
        if parts and which == parts[-1][0] and (not spacing or unicodedata.combining(letter)):
            parts[-1][1] += letter
        else:
            parts.append([which, letter])
    return parts


def joins(text):
    """Whether letters of a text join and change order."""
    return any(unicodedata.bidirectional(c) in ("R", "AL") or unicodedata.category(c) == "Mc" for c in text)


def joined(text):
    if not features.check("raqm") and joins(text):
        raise ValueError("This script joins and orders its letters, which needs FriBidi on this computer: sudo apt install libfribidi0")


def cover(text, font, align, spacing, line, high):
    """How much of each pixel flat words cover, for capitals `high` pixels tall."""
    if align not in ("left", "center", "right"):
        raise ValueError("Align text left, center or right")
    if not -1 <= spacing <= 20 or not .1 <= line <= 20:
        raise ValueError("Choose a spacing from -1 to 20 capitals and a line from 0.1 to 20 times the size of the font")
    joined(text)
    own = face(font)
    box = opened(own, 1000).getbbox("H", anchor="ls")
    em = high*FINE*1000/-box[1]                                          # the size that makes capitals `high` pixels
    runs = []
    for row, words in enumerate(text.split("\n")):
        parts, x = pieces(words, own, spacing), 0.
        for which, some in parts:
            runs.append((row, x, which, some))
            x += opened(which, em).getlength(some)+spacing*high*FINE
        wide = max(0, x-spacing*high*FINE if parts else 0)
        shift = -wide*{"left": 0, "center": .5, "right": 1}[align]
        runs = [(r, a+shift if r == row else a, *rest) for r, a, *rest in runs]
    boxes = np.array([np.add(opened(which, em).getbbox(some, anchor="ls"), np.tile([x, row*line*em], 2)) for row, x, which, some in runs])
    low, top = np.floor(boxes[:, :2].min(0)/FINE).astype(int)-2, np.ceil(boxes[:, 2:].max(0)/FINE).astype(int)+2
    w, h = (top-low).tolist()
    if w*h*FINE*FINE > 4e8:
        raise ValueError("These words are larger than any screen. Choose a smaller size")
    sheet = Image.new("L", (w*FINE, h*FINE))
    draw = ImageDraw.Draw(sheet)
    for row, x, which, some in runs:
        draw.text((x-low[0]*FINE, row*line*em-low[1]*FINE), some, 255, opened(which, em), "ls")
    ink = np.asarray(sheet, "f4").reshape(h, FINE, w, FINE).mean((1, 3))/255
    rows, columns = np.flatnonzero(ink.max(1)), np.flatnonzero(ink.max(0))
    if not len(rows):
        return np.zeros((2, 2), "f4")
    return np.pad(ink[rows[0]:rows[-1]+1, columns[0]:columns[-1]+1], 1)


# ---- letters that stand in a scene ---------------------------------------------------------------

class _Glyph(ct.Structure):
    _fields_ = [("number", ct.c_uint), ("step", ct.c_int), ("_", ct.c_int), ("x", ct.c_int), ("y", ct.c_int), ("letter", ct.c_uint32),
                ("face", ct.c_void_p)]


@cache
def _shaper():
    """The library Pillow lays words out with, or None. Pillow tells how long a line is, and it tells which glyphs are in it."""
    if not features.check("raqm"):
        return None
    try:
        lib = ct.PyDLL(ImageFont.core.__file__)                          # PyDLL keeps other threads out, as Pillow does
        ptr = ct.c_void_p
        lib.FT_Init_FreeType.argtypes = [ptr]
        lib.FT_New_Memory_Face.argtypes = [ptr, ct.c_char_p, ct.c_long, ct.c_long, ptr]
        lib.FT_Set_Named_Instance.argtypes = lib.FT_Set_Pixel_Sizes.argtypes = None
        lib.raqm_create.argtypes, lib.raqm_create.restype = [], ptr
        lib.raqm_destroy.argtypes, lib.raqm_destroy.restype = [ptr], None
        lib.raqm_set_text.argtypes, lib.raqm_set_freetype_face.argtypes = [ptr, ptr, ct.c_size_t], [ptr, ptr]
        lib.raqm_set_par_direction.argtypes = lib.raqm_set_freetype_load_flags.argtypes = [ptr, ct.c_int]
        lib.raqm_layout.argtypes = [ptr]
        for name in ("set_text", "set_freetype_face", "set_par_direction", "set_freetype_load_flags", "layout"):
            getattr(lib, "raqm_"+name).restype = ct.c_bool
        lib.raqm_get_glyphs.argtypes, lib.raqm_get_glyphs.restype = [ptr, ct.POINTER(ct.c_size_t)], ct.POINTER(_Glyph)
        library = ptr()
        return (lib, library) if not lib.FT_Init_FreeType(ct.byref(library)) else None
    except (OSError, AttributeError):                                    # a Pillow built in another way
        return None


class Font:
    """A font opened to be cut: its outlines, and where its letters go."""

    def __init__(self, which):
        self.which = which
        font = opened(which, 64)
        if which is None:
            self.data, index, style = font.path.getvalue(), 0, None
        else:
            file, index, style = which
            if os.path.getsize(file) > 2**28:
                raise ValueError("it is larger than 256 MB")
            self.data = Path(file).read_bytes()
            if style:
                style = [s.decode() for s in font.get_variation_names()].index(style)
        self.read = outlines.Outlines(self.data, index, style)
        self.em, self.face = self.read.em, None
        self.place, self.letters = lru_cache(maxsize=1024)(self._place), cache(self.read.letters)
        if _shaper() and font.layout_engine == ImageFont.Layout.RAQM:    # Pillow lays its own font out the simple way
            lib, library = _shaper()
            face = ct.c_void_p()
            if (not lib.FT_New_Memory_Face(library, self.data, len(self.data), index, ct.byref(face))
                    and (style is None or not lib.FT_Set_Named_Instance(face, ct.c_uint(style+1)))
                    and not lib.FT_Set_Pixel_Sizes(face, ct.c_uint(0), ct.c_uint(self.em))):
                self.face = face

    def _place(self, words):
        """The glyphs of some words as (number, first letter it stands for, x, y), and how long they are, in ems."""
        if self.face:
            lib, _ = _shaper()
            line, n = lib.raqm_create(), ct.c_size_t()
            try:
                codes = np.array([ord(c) for c in words], "u4")
                if (lib.raqm_set_text(line, codes.ctypes.data, len(codes)) and lib.raqm_set_par_direction(line, 0)
                        and lib.raqm_set_freetype_face(line, self.face) and lib.raqm_set_freetype_load_flags(line, 2) and lib.raqm_layout(line)):
                    out, x, some = [], 0, lib.raqm_get_glyphs(line, ct.byref(n))
                    for g in some[:n.value]:
                        out.append((g.number, g.letter, (x+g.x)/64/self.em, g.y/64/self.em))
                        x += g.step
                    return out, x/64/self.em
            finally:
                lib.raqm_destroy(line)
        if joins(words):
            raise ValueError("This script joins and orders its letters, and the Pillow on this computer does not say how. Show it with a picture instead")
        known, font = self.letters(), opened(self.which, self.em)
        return ([(known.get(ord(c), 0), k, (font.getlength(words[:k+1])-font.getlength(c))/self.em, 0) for k, c in enumerate(words)],
                font.getlength(words)/self.em)


@cache
def _open(which):
    try:
        return Font(which)
    except (ValueError, OSError) as e:
        return e


def cuts(which):
    return isinstance(_open(which), Font)


def carved(which):
    """A font to cut letters from, or an error that names one that works."""
    font = _open(which)
    if isinstance(font, Font):
        return font
    name = " ".join(filter(None, (opened(which, 64).getname()[0], which and which[2]))) if which else "the font Pillow carries"
    named = fonts()[0]
    other = next((n for n in ALIKE if plain(n) in named and cuts(named[plain(n)])), None)
    raise ValueError(f"No solid letters can be cut from {name}: {font}. "+(f"{other} works" if other else "Try another font")) from None


@cache
def ink(which, glyph, size):
    """The clean outlines of a glyph and the box around them. `size` is the size of the font for capitals 1 high."""
    font = carved(which)
    try:
        contours = font.read(glyph)
    except ValueError as e:
        raise ValueError(f"A letter cannot be cut from the font file {Path(which[0]).name if which else 'of Pillow'}: {e}. Try another font") from None
    loops = solid_letters.clean(solid_letters.flatten(contours, size*solid_letters.CAP/font.em))
    if not loops:
        return loops, None
    p = np.concatenate([l.p for l in loops])/(solid_letters.CAP*solid_letters.FINE)
    return loops, np.r_[p.min(0), p.max(0)]


@cache
def sized(which):
    """The size of a font whose capitals are 1 high. Fonts without capitals say anything here."""
    font = carved(which)
    glyph = font.place("H")[0]
    _, box = ink(which, glyph[0][0], 1.) if glyph else (None, None)
    return 1/box[3] if box is not None and .3 < box[3] < 1.5 else 1/.7


@lru_cache(maxsize=256)
def lay(text, font, align, spacing, line):
    """Where every letter goes, in reading order: its glyphs as (font, glyph, x, y), and the box of its ink."""
    joined(text)
    own = face(font)
    size = sized(own)
    out, missing = [], []
    for row, words in enumerate(text.split("\n")):
        # Letters that follow each other from the right are laid as one, and then spread.
        turned = spacing and any(unicodedata.bidirectional(c) in ("R", "AL") for c in words)
        letters, x, first = {}, 0., 0
        for which, some in pieces(words, own, 0 if turned else spacing, cuts):
            glyphs, wide = carved(which).place(some)
            shown, before = set(), None
            for number, k, gx, gy in glyphs:
                if turned and before not in (None, k):
                    x += spacing
                before = k
                box = ink(which, number, size)[1]
                if box is not None and number:
                    at = x+gx*size, gy*size
                    letters.setdefault(first+k, []).append(((which, number, *at), box+np.tile(at, 2)))
                    shown.add(k)
            starts = sorted({k for _, k, *_ in glyphs}) or [0]
            for a, b in zip(starts, starts[1:]+[len(some)]):
                if a not in shown and not all(c.isspace() or unicodedata.category(c) in ("Cc", "Cf") for c in some[a:b]):
                    missing.append(some[a:b])
            x += wide*size+spacing
            first += len(some)
        wide = max(0, x-spacing if words else 0)
        shift = np.array([-wide*{"left": 0, "center": .5, "right": 1}[align], -row*line*size])
        for k in sorted(letters):                                        # an accent belongs to its letter
            some = letters[k]
            box = np.array([b for _, b in some])
            out.append(([(which, number, *np.add(at, shift).tolist()) for (which, number, *at), _ in some],
                        np.r_[box[:, :2].min(0), box[:, 2:].max(0)]+np.tile(shift, 2)))
    if missing:
        raise ValueError(f"No font on this computer draws {' '.join(dict.fromkeys(missing))} with an outline. Show it with a picture instead")
    return out, size


class Letters(Mesh):
    """A closed mesh whose triangles share corners."""

    def __init__(self, positions, normals, corners):
        self.positions, self.normals, self.corners = positions, normals, corners
        settle(self).corners.flags.writeable = False


@lru_cache(maxsize=1024)
def cast(glyphs, size, depth, bevel):
    """Glyphs as one solid, placed around the middle of what they cover."""
    return Letters(*solid_letters.cut([(ink(which, number, size)[0], (x, y)) for which, number, x, y in glyphs], depth, bevel))


def around(glyphs, box):
    middle = (box[:2]+box[2:])/2
    return tuple((which, number, round(x-middle[0], 5), round(y-middle[1], 5)) for which, number, x, y in glyphs), np.array([middle[0], 0, middle[1]])


def checked(text, font, depth, bevel, align, spacing, line):
    if not isinstance(text, str) or len(text) > 5000:
        raise ValueError("Text is up to 5,000 letters between quotes")
    if align not in ("left", "center", "right"):
        raise ValueError("Align text left, center or right")
    for name, value, low, high in (("depth", depth, .001, 20), ("bevel", bevel, 0, depth), ("spacing", spacing, -1, 20), ("line", line, .1, 20)):
        if not low <= value <= high:
            raise ValueError(f"Choose a {name} from {low} to {high:g}, as a share of the height of a capital letter" if name != "line" else "Choose a line from 0.1 to 20 times the size of the font")
    return text, font, float(depth), float(bevel), align, float(spacing), float(line)


def singles(text, font=FONT, depth=.12, bevel=.012, align="center", spacing=0, line=1.25):
    """Every letter as its own mesh around its own middle, and where that middle goes, for capitals one metre high."""
    text, font, depth, bevel, *rest = checked(text, font, depth, bevel, align, spacing, line)
    letters, size = lay(text, font, *rest)
    return few([(cast(glyphs, size, depth, bevel), middle) for glyphs, middle in (around(*one) for one in letters)])


def few(some):
    """Letters that a computer can hold."""
    if sum(len(mesh.corners) for mesh, _ in some) > 3*MOST:
        raise ValueError(f"These words have more than {MOST:,} triangles. Use fewer letters, a plainer font or no bevel")
    return some


@lru_cache(maxsize=64)
def _solid(text, font, depth, bevel, *rest):
    letters, size = lay(text, font, *rest)
    if not letters:                                                      # nothing typed yet: a speck too small to see
        return Letters(np.eye(3, dtype="f4")*1e-6, np.tile(np.float32([0, -1, 0]), (3, 1)), np.arange(3, dtype="u4"))
    boxes = np.array([box for _, box in letters])
    touch = (boxes[:, None, :2] <= boxes[None, :, 2:]).all(-1)
    count, whose = connected_components(touch & touch.T, directed=False)
    parts = []
    for k in range(count):                                               # letters that run into each other become one
        some = np.flatnonzero(whose == k)
        glyphs, middle = around([g for i in some for g in letters[i][0]], np.r_[boxes[some, :2].min(0), boxes[some, 2:].max(0)])
        parts.append((cast(glyphs, size, depth, bevel), middle))
    starts = np.cumsum([0]+[len(mesh.positions) for mesh, _ in few(parts)])
    return Letters(np.concatenate([mesh.positions+middle.astype("f4") for mesh, middle in parts]), np.concatenate([mesh.normals for mesh, _ in parts]),
                   np.concatenate([mesh.corners+np.uint32(start) for (mesh, _), start in zip(parts, starts)]))


def solid(text, font=FONT, depth=.12, bevel=.012, align="center", spacing=0, line=1.25):
    """The whole text as one mesh, for capitals one metre high: standing on z = 0 and read from -y."""
    return _solid(*checked(text, font, depth, bevel, align, spacing, line))
