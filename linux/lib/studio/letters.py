"""Letters for titles on Linux: any font this computer has, by the names mac/studio/letters.py takes.

CoreText finds and places letters on the Mac. Here Pillow does, with the fonts in the usual folders and
the one it carries. Solid letters use the same font choices and extrude their outlines.

Modified 2026-12-25 by qxp1X, unofficial Linux work: a broken font file is left out and stops no title.
"""
from difflib import get_close_matches
from functools import cache
from gc import get_referents
import os
from pathlib import Path
import re
from stat import S_ISREG
import sys
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

FONT = "Helvetica Neue Bold"
FINE = 4                                             # dots across one pixel
FOLDERS = ("/usr/share/fonts", "/usr/local/share/fonts", "~/.local/share/fonts", "~/.fonts")
ALIKE = ("Helvetica Bold", "Nimbus Sans Bold", "Liberation Sans Bold", "Arimo Bold", "Inter Bold", "Noto Sans Bold", "Open Sans Bold",
         "Roboto Bold", "Ubuntu Sans Bold", "Ubuntu Bold", "Cantarell Bold", "DejaVu Sans Bold", "FreeSans Bold")
LARGEST = 2**28                                      # bytes of a font file
PLAINEST = ("regular", "book", "roman", "normal", "medium", "")


def readable(file):
    """Whether this is a file of a size a font has. A pipe would be waited for without end."""
    try:
        there = file.stat()
    except OSError:
        return False
    return S_ISREG(there.st_mode) and there.st_size <= LARGEST


def styles_of(font):
    """The named styles of a variable font. Pillow leaves a hole for one without a name, and reading it ends the program.

    The garbage collector passes over holes, so it counts what is really there."""
    try:
        there = font.font.getvarnames()
        return [s.decode() for s in font.get_variation_names()] if len(get_referents(there)) == len(there) else []
    except (OSError, NotImplementedError, UnicodeDecodeError):
        return []


def plain(name):
    return re.sub(r"[\W_]+", "", name.lower())


@cache
def fonts():
    """Every font by the names it goes by, as (file, number in it, style of a variable font), and the full names of each family."""
    named, families = {}, {}
    files = [Path(root, f) for folder in FOLDERS for root, _, some in os.walk(Path(folder).expanduser()) for f in some
             if f.lower().endswith((".ttf", ".otf", ".ttc", ".otc"))]
    for file in filter(readable, sorted(files)):
        for index in range(64 if file.suffix.lower() in (".ttc", ".otc") else 1):
            try:
                font = ImageFont.truetype(file, 32, index)
            except OSError:                                              # past the last one, or one Pillow cannot scale
                break
            family, style = font.getname()
            styles = styles_of(font)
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
    except (OSError, ValueError, Image.DecompressionBombError):          # damaged, or larger than any letter
        return False
    return seen.size != none.size or bytes(seen) != bytes(none)


@cache
def instead(which, letter):
    """The font to draw a letter with: the title's own, or the first that has it."""
    if letter.isspace() or unicodedata.category(letter) in ("Cc", "Cf", "Mn", "Me") or draws(which, letter):
        return which
    named = fonts()[0]
    for other in dict.fromkeys((*(named[plain(n)] for n in ALIKE if plain(n) in named), *named.values())):
        if draws(other, letter):
            return other
    raise ValueError(f"No font on this computer draws {letter}. Show it with a picture instead")


def cover(text, font, align, spacing, line, high):
    """How much of each pixel flat words cover, for capitals `high` pixels tall."""
    if align not in ("left", "center", "right"):
        raise ValueError("Align text left, center or right")
    if not -1 <= spacing <= 20 or not .1 <= line <= 20:
        raise ValueError("Choose a spacing from -1 to 20 capitals and a line from 0.1 to 20 times the size of the font")
    if not features.check("raqm") and any(unicodedata.bidirectional(c) in ("R", "AL") or unicodedata.category(c) == "Mc" for c in text):
        raise ValueError("This script joins and orders its letters, which needs FriBidi on this computer: sudo apt install libfribidi0")
    own = face(font)
    try:
        tall = -opened(own, 1000).getbbox("H", anchor="ls")[1]
    except OSError:
        tall = 0
    if tall <= 0:
        raise ValueError(f"The font {font} has no capital H to measure it by. Choose another font")
    em = high*FINE*1000/tall                                             # the size that makes capitals `high` pixels
    if em > 65535:                                                       # no font is drawn larger than that
        raise ValueError("These words are larger than any screen. Choose a smaller size")
    runs = []
    for row, words in enumerate(text.split("\n")):
        # A run is what one font draws at once. Letters that keep a distance are drawn one by one, accents along with them.
        parts, x = [], 0.
        for letter in words:
            which = own if own is not None and letter.isspace() else instead(own, letter)
            joins = parts and which == parts[-1][0] and (not spacing or unicodedata.combining(letter))
            if joins:
                parts[-1][1] += letter
            else:
                parts.append([which, letter])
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


def solid(text, font=FONT, depth=.12, bevel=.012, align="center", spacing=0, line=1.25):
    from .type_mesh import build
    return build(text, font, depth, bevel, align, spacing, line, False)


def singles(text, font=FONT, depth=.12, bevel=.012, align="center", spacing=0, line=1.25):
    from .type_mesh import build
    layout = build(text, font, depth, bevel, align, spacing, line, True)
    return [(mesh, pivot.copy()) for mesh, pivot in layout]
