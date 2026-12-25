"""Pictures as shots of a film, and a folder of pictures as a whole film.

A shot may name a picture instead of a scene. A camera moves over the flat picture: every frame is a part of it, cut
between its pixels on the processor, so a slow move does not tremble and no graphics card is needed. After that it is a
frame like any other, with the same blends, titles, sound and encoder.

A folder becomes an ordinary film.json in takes/films. pictures.json beside it notes what was in the folder, so that the
next run can tell what is new there. The folder itself is only read.

extend() adds all of this to the film module at the end of film.py. It also lets --set change single shots by their names,
in every film.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shlex
import unicodedata
import warnings

import numpy as np
from PIL import Image, ImageCms

from .schema import Problem, array, choice, number, record
from .titles import PLACES

KINDS = (".png", ".jpg", ".jpeg", ".webp")
OTHERS = (".heic", ".heif", ".avif", ".gif", ".bmp", ".tif", ".tiff", ".svg", ".jxl", ".dng", ".cr2", ".cr3", ".nef", ".arw")
MOVES = ("push", "pull", "drift", "rise", "into", "still")
WAYS = {"drift": ("right", "left"), "rise": ("up", "down")}            # the first is the usual one
PIXELS = 100_000_000                                                   # of one picture. Checked before it is decoded
MOST = 200                                                             # pictures in one film, as many as a film has shots
ENTRIES = 20_000                                                       # names in the folder
LEAST = 64                                                             # pixels on the shorter side of a picture in a folder
KEEP = .7                                                              # a picture that would lose more to fill the frame is shown whole
BACKGROUND = "#24272d"
SPEED = {"push": .022, "pull": .022, "into": .09, "drift": .02, "rise": .02}     # share of the view each second
FARTHEST = {"push": .3, "pull": .3, "into": 1.5, "drift": .3, "rise": .3}
MARGIN = .06                                                           # round a whole picture that holds still
FINE = 2                                                               # pixels of the prepared picture for one of the frame, at the closest
SHEET = 40_000_000                                                     # pixels of a whole picture with its background
SOFT = 1.6                                                             # enlarged more than this looks soft
HOW = "A camera moves over the flat pictures. Nothing in them moves by itself."

CAMERA = record({
    "move": {**choice(*MOVES), "description": "push comes closer, pull goes back, drift slides sideways, rise slides up, into goes far in, still holds. Default push."},
    "look": {"anyOf": [choice(*PLACES), array(number(0, 1), 2, 2)], "description": "What it looks at: [x, y] from 0 to 1 from the top left of the picture, or "+", ".join(PLACES)+"."},
    "amount": {**number(.005, 8), "description": "push, pull, into: how much closer, 0.2 is a fifth. drift, rise: how far, as a share of the view. Defaults to a calm speed."},
    "way": {**choice("left", "right", "up", "down"), "description": "drift: right (default) or left. rise: up (default) or down."}})
FIELDS = {
    "camera": {**CAMERA, "description": "For a picture: the move over it."},
    "fit": {**choice("fill", "whole"), "description": "For a picture: fill the frame, or show it whole on a plain background. Without it, whole if filling would show less than 70% of the picture."},
    "background": {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$", "description": f"For a picture: the colour round a whole one and behind a see-through one. Default {BACKGROUND}."}}


def is_picture(scene):
    return isinstance(scene, str) and Path(scene).suffix.lower() in KINDS


def spoken(name):
    """A file name as one line of words that any font and terminal can take."""
    text = os.fsencode(str(name)).decode("utf-8", "replace")
    return " ".join("".join(" " if unicodedata.category(c)[0] == "C" else c for c in text).split())


# One picture.

class Unusable(ValueError):
    """Why a picture cannot be drawn, to follow its name."""


class TooLarge(Unusable):
    """It is whole, but does not fit in memory."""


def opened(file):
    """The header of a picture. Nothing is decoded yet, and what is too large never is."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(file, formats=("PNG", "JPEG", "WEBP"))
    except Image.DecompressionBombError:
        raise TooLarge(f"has more than {PIXELS//10**6} million pixels. Make it smaller first") from None
    except Exception as exc:                                           # a decoder fails in many ways on a broken file
        raise Unusable("is damaged or no PNG, JPEG or WebP") from exc
    if image.width*image.height > PIXELS:
        size = f"{image.width} x {image.height}"
        image.close()
        raise TooLarge(f"is {size}. More than {PIXELS//10**6} million pixels do not fit. Make it smaller first")
    return image


def turned(image):
    """How the camera was held, from 1 to 8, as it is noted in the file."""
    try:
        return image.getexif().get(0x0112, 1)
    except Exception:
        return 1


def measure(file):
    """Width and height as a person sees the picture, and whether the file holds an animation."""
    with opened(file) as image:
        w, h = image.size
        moves = image.format in ("PNG", "WEBP") and getattr(image, "is_animated", False)      # phones add a small second picture to a JPEG
        return (h, w) if turned(image) in (5, 6, 7, 8) else (w, h), moves


def decode(file, size=None):
    """The upright picture as RGB or RGBA in sRGB. With a size it may come smaller, but not smaller than that."""
    with opened(file) as image:
        way = turned(image)
        try:
            if size:                                                   # a JPEG can leave out its finest detail while it is read
                image.draft(None, size[::-1] if way in (5, 6, 7, 8) else size)
            image.load()
        except Exception as exc:
            raise Unusable("is damaged") from exc
        profile, clear = image.info.get("icc_profile"), image.has_transparency_data
        if image.mode in ("I", "F") or image.mode.startswith("I;"):    # 16 bits of grey
            grey = np.asarray(image).astype(np.float64)
            image = Image.fromarray(np.rint(np.clip(grey/257, 0, 255)).astype(np.uint8))
        elif image.mode != "CMYK":
            image = image.convert("RGBA" if clear else "RGB")
        if way in (2, 3, 4, 5, 6, 7, 8):
            image = image.transpose({2: 0, 3: 3, 4: 1, 5: 5, 6: 4, 7: 6, 8: 2}[way])
        if size and (image.width > size[0] or image.height > size[1]):
            image = image.resize((min(image.width, size[0]), min(image.height, size[1])), Image.LANCZOS, reducing_gap=3)
        return in_srgb(image, profile)


def in_srgb(image, profile):
    """Phones and cameras save in wider colours and say so in the file."""
    plain = "RGBA" if image.mode == "RGBA" else "RGB"
    if profile and image.mode != "L":
        try:
            own = ImageCms.ImageCmsProfile(BytesIO(profile))
            if own.profile.xcolor_space.strip() == ("CMYK" if image.mode == "CMYK" else "RGB") and "srgb" not in (own.profile.profile_description or "").lower():
                return ImageCms.profileToProfile(image, own, ImageCms.createProfile("sRGB"), ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                                 outputMode=plain, flags=ImageCms.Flags.BLACKPOINTCOMPENSATION)
        except Exception:                                              # a broken profile is as good as none
            pass
    return image.convert(plain)


def on(image, colour):
    """A see-through picture on a plain colour."""
    if image.mode != "RGBA":
        return image
    under = Image.new("RGBA", image.size, colour)
    under.alpha_composite(image)
    return under.convert("RGB")


# The way of the camera.

class Way:
    """What part of a picture is in view, from the first frame to the last. All views have the shape of the film.

    They lie on a sheet: the picture itself, or the picture in the middle of its background.
    """

    def __init__(self, size, shape, seconds, camera=None, fit=None):
        camera = camera or {}
        (w, h), a = size, shape[0]/shape[1]
        move = self.move = camera.get("move", "push")
        look = camera.get("look")
        self.filled = min(w, h*a)*min(w, h*a)/a/(w*h)                  # share of the picture that is seen when it fills the frame
        self.whole = fit == "whole" or (fit is None and look is None and move != "into" and self.filled < KEEP)
        m = camera.get("amount", min(FARTHEST[move], SPEED[move]*seconds) if move != "still" else 0)
        if self.whole:
            all_ = max(w, h*a)                                         # the narrowest view with all of the picture
            slides = move in WAYS
            wide = all_*(1+(2*m if slides else m if move in ("push", "pull") else MARGIN))
            self.sheet = wide, wide/a
            self.corner = (wide-w)/2, (wide/a-h)/2
            widest, x, y = all_*(1+m) if slides else wide, wide/2, wide/a/2
            travel = all_*m if slides else 0
            if move == "rise":
                travel /= a
        else:
            self.sheet, self.corner = (w, h), (0, 0)
            widest, x, y = min(w, h*a), w/2, h*(.4 if h*a > w else .5)     # heads are in the upper part of a tall picture
            if move == "drift":
                widest = min(widest, w/(1+m))
            elif move == "rise":
                widest = min(widest, h/(1+m)*a)
            travel = m*widest/(a if move == "rise" else 1)
        if look is not None:
            u, v = PLACES[look] if isinstance(look, str) else look
            x, y = self.corner[0]+u*w, self.corner[1]+v*h
        self.a = a
        if move in WAYS:
            axis = 0 if move == "drift" else 1
            part, size, p = (widest, widest/a)[axis], self.sheet[axis], (x, y)[axis]
            low, high = 0, max(0, size-part)
            if look is not None:                                       # a slide rather ends early than lose what it looks at
                edge = min(.1*part, p/2, (size-p)/2)
                low, high = max(low, p+edge-part), min(high, p-edge)
            travel = min(travel, high-low)
            start = min(max(p-part/2-travel/2, low), high-travel)+part/2
            middle = self.held(x, y, widest, widest/a)
            self.ends = [(at, middle[1], widest) if move == "drift" else (middle[0], at, widest) for at in (start, start+travel)]
            if camera.get("way", WAYS[move][0]) in ("left", "up"):
                self.ends.reverse()
        else:
            far = (*self.held(x, y, widest, widest/a), widest)
            near = widest/(1+m)
            near = (*self.held(x, y, near, near/a), near)
            self.ends = [near, far] if move == "pull" else [far, near]
        self.closest = min(v for *_, v in self.ends)

    def held(self, x, y, w, h):
        """The nearest middle for a view of this size that stays on the sheet."""
        W, H = self.sheet
        return tuple(size/2 if part >= size else min(max(p, part/2), size-part/2) for p, part, size in ((x, w, W), (y, h, H)))

    def __call__(self, u):
        """Left, top, width and height of the view, with u from 0 to 1."""
        (x0, y0, w0), (x1, y1, w1) = self.ends
        if w0 == w1:
            w, s = w0, u
        else:                                                          # as much closer each second, round one point that stays
            w = w0*(w1/w0)**u
            s = (w0-w)/(w0-w1)
        return x0+(x1-x0)*s-w/2, y0+(y1-y0)*s-w/self.a/2, w, w/self.a


class Moving:
    """Frames of a camera over a picture, by number."""

    def __init__(self, draw, size, fps):
        file = Path(draw["file"])
        self.size, self.count = tuple(size), max(1, round(draw["seconds"]*fps))
        colour = draw.get("background", BACKGROUND)
        try:
            (w, h), _ = measure(file)
            way = self.way = Way((w, h), size, draw["seconds"], draw.get("camera"), draw.get("fit"))
            dense = FINE*size[0]/way.closest                           # pixels wanted for one of the picture
            if way.whole:
                dense = min(dense, (SHEET/(way.sheet[0]*way.sheet[1]))**.5)
            part = tuple(max(1, round(v*(dense if way.whole else min(1, dense)))) for v in (w, h))
            picture = on(decode(file, part), colour)
        except Unusable as exc:
            raise Problem("scene", f"{spoken(file.name)} {exc}") from None
        if way.whole:
            if picture.size != part:
                picture = picture.resize(part, Image.BICUBIC)
            sheet = Image.new("RGB", tuple(max(p, round(v*dense)) for p, v in zip(part, way.sheet)), colour)
            sheet.paste(picture, tuple((s-p)//2 for s, p in zip(sheet.size, part)))
            picture = sheet
        self.picture = picture
        self.scale = tuple(have/want for have, want in zip(picture.size, way.sheet))
        # The filter never changes within a shot. Enlarging with the sharper one would draw lines along hard edges.
        self.filter = Image.LANCZOS if self.scale[0]*way.closest >= size[0] else Image.BICUBIC
        self.kept = None

    def box(self, k):
        """The part for one frame in pixels of the prepared picture, never past its edge."""
        x, y, w, h = self.way(min(k, self.count-1)/max(1, self.count-1))
        (sx, sy), (W, H) = self.scale, self.picture.size
        return max(0., x*sx), max(0., y*sy), min(float(W), (x+w)*sx), min(float(H), (y+h)*sy)

    def __call__(self, k):
        box = self.box(k)
        if self.kept is None or self.kept[0] != box:
            self.kept = box, np.array(self.picture.resize(self.size, self.filter, box=box))
        return self.kept[1]


def source(film, item, path):
    """A shot over a picture, as Film.source() tells it."""
    for word in ("patch", "look", "from", "footsteps", "impacts"):
        if item.get(word):
            raise Problem(f"{path}.{word}", "A picture does not take this. Use camera, fit, background, seconds, titles and cues")
    camera = item.get("camera", {})
    move = camera.get("move", "push")
    if "way" in camera and camera["way"] not in WAYS.get(move, ()):
        raise Problem(f"{path}.camera.way", "A drift goes left or right and a rise up or down. The other moves have no way")
    if item.get("fit") == "whole" and "look" in camera and move != "into":
        raise Problem(f"{path}.camera.look", "A picture shown whole is looked at as a whole. Choose fit fill, or the move into")
    file = film.find(item["scene"], path+".scene")
    try:
        measure(file)
    except Unusable as exc:
        raise Problem(path+".scene", f"{spoken(file.name)} {exc}") from None
    return dict(kind="picture", aspect=None, look={}, **{"from": 0}, footsteps=False, impacts=False, file=str(file),
                seconds=item.get("seconds", 5), **{k: item[k] for k in FIELDS if k in item})


# Music that follows the cuts.

CHORDS = (((0, 7, 12, 16), (16, 19)), ((-3, 4, 9, 12), (16, 21)), ((-7, 0, 9, 12), (17, 21)), ((-5, 2, 7, 11), (14, 19)),
          ((-3, 4, 7, 12), (12, 16)), ((-7, 5, 9, 12), (12, 21)))       # strings and choir, in half tones above the key
NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
LAP = 500                                                              # milliseconds a chord sounds on into the next


def harmony(film):
    """Parts for the score: a new chord where a shot begins, and one in between in a long shot. Home at the end."""
    end = round(1000*film.seconds)
    begins = [round(1000*(s["start"]+s["fade"]/2)/film.fps) if i else 0 for i, s in enumerate(film.shots)]
    times, longest = [], max(6500, end/330)
    for a, b in zip(begins, [*begins[1:], end]):
        if not times or a-times[-1] >= 700:
            times.append(a)
        parts = -(-(b-times[-1])//longest)
        times += [round(times[-1]+(b-times[-1])*k/parts) for k in range(1, int(parts))]
    seed = film.doc["sound"].get("sound_seed", 0)
    key = 48+seed % 5
    spell = lambda tones: "+".join(NOTES[(key+t) % 12]+str((key+t)//12-1) for t in tones)
    lanes = {(voice, lane): [[], 0] for voice in (0, 1) for lane in (0, 1)}
    for i, (a, b) in enumerate(zip(times, [*times[1:], end])):
        chord = CHORDS[0 if i == len(times)-1 else i % len(CHORDS)]
        until = min(end, b+LAP)
        for voice in (0, 1):
            lane = lanes[voice, i % 2]
            while a > lane[1]:                                         # a rest lasts twelve seconds at most
                rest = min(a-lane[1], 11000)
                if 0 < a-lane[1]-rest < 80:
                    rest -= 80
                lane[0].append(f"-:{rest/1000:.3f}")
                lane[1] += rest
            if until-a >= 80:
                lane[0].append(f"{spell(chord[voice])}:{(until-a)/1000:.3f}")
                lane[1] = until
    return [dict(voice=("strings", "choir")[voice], bpm=60, gain=(.9, .5)[voice], notes=" ".join(words))
            for (voice, _), (words, _) in lanes.items() if any(w[0] != "-" for w in words)]


# A folder.

OVERVIEW = {"overview", "contactsheet", "thumb", "thumbs", "thumbnail", "thumbnails", "montage", "collage"}
SIDES = {"front", "back", "left", "right", "side"}
LENGTHS = (5, 4.4, 5.6, 4.8, 5.3, 4.2, 5.9)                            # seconds, in turn
REST, ALONE = 7, 8                                                     # the last picture, and one by itself
FADE_IN, FADE_OUT, BLEND = 1, 1.5, .8


def in_order(name):
    """2 comes before 10, and before 02 only if nothing else tells them apart."""
    parts = re.split(r"(\d+)", unicodedata.normalize("NFC", spoken(name)).casefold())
    return [int(p) if k % 2 else p for k, p in enumerate(parts)], name


def words(name):
    stem = re.sub(r"contact[\W_]+sheet", "contactsheet", Path(spoken(name)).stem.lower())
    return set(re.findall(r"[^\W\d_]+", stem))


def listing(folder):
    """The names of the pictures in a folder, in order, and why others are not read. Nothing below it is looked at."""
    names, out = [], {}
    with os.scandir(folder) as entries:
        for i, entry in enumerate(entries):
            if i >= ENTRIES:
                raise Problem("film", f"{spoken(folder)} holds more than {ENTRIES} files. Put the pictures of the film in a folder of their own")
            kind = Path(entry.name).suffix.lower()
            if entry.name.startswith(".") or kind not in (*KINDS, *OTHERS):
                continue
            if entry.is_symlink():
                out[entry.name] = "is a link. Put the picture itself in the folder"
            elif not entry.is_file(follow_symlinks=False):
                continue
            elif kind in OTHERS:
                out[entry.name] = f"is a {kind[1:].upper()} file. Save it as PNG, JPEG or WebP"
            else:
                names.append(entry.name)
    return sorted(names, key=in_order), out


def facts(file, stamp):
    """What the film needs to know about a picture. Decodes all of it, so a damaged one is found before anything is drawn."""
    (w, h), moves = measure(file)
    with opened(file) as image:
        if image.format == "PNG":                                      # the only kind with checksums, and decoding skips them
            try:
                image.verify()
            except Exception as exc:
                raise Unusable("is damaged") from exc
    image = decode(file, (max(1, min(w, 256)), max(1, min(h, 256))))
    clear = image.mode == "RGBA" and image.getextrema()[3][0] < 255
    return dict(mark=stamp, size=[w, h], clear=clear, moves=moves, tiny=on(image, BACKGROUND).resize((12, 12), Image.BOX).tobytes().hex())


def copies(seen):
    """Pictures that are smaller copies of others, with the name of the larger one."""
    tiny = {n: np.frombuffer(bytes.fromhex(f["tiny"]), np.uint8).astype(int) for n, f in seen.items()}
    out = {}
    for n, f in seen.items():
        for o, g in seen.items():
            if f["size"][0]*1.5 <= g["size"][0] and abs(f["size"][0]*g["size"][1]/f["size"][1]/g["size"][0]-1) < .03 and np.abs(tiny[n]-tiny[o]).mean() < 3:
                out[n] = o
                break
    return out


def usable(folder, note, wishes, listed, mark, leave):
    """The pictures of a folder that become shots, with their facts, and why others do not.

    wishes says which ones the user wants or not, and listed which ones the film has already. Both count more than a guess.
    leave gives the command that leaves pictures out.
    """
    names, out = listing(folder)
    out.update({n: "is left out, as you asked" for n in names if wishes.get(n) is False})
    names = [n for n in names if n not in out]
    kept = {n for n in names if wishes.get(n) or n in listed}
    guess = [n for n in names if n not in kept]
    if len(names) > 1:
        for n in guess:
            if words(n) & OVERVIEW:
                out[n] = "looks like an overview by its name"
        left = [n for n in names if n not in out]
        numbered = [n for n in left if re.search(r"\d", Path(n).stem)]
        if len(numbered) > 1 and 2*(len(left)-len(numbered)) <= len(numbered):
            out.update({n: "has no number, and the others do" for n in guess if n not in out and n not in numbered})
    names = [n for n in names if n not in out]
    if len(names) > MOST:
        raise Problem("film", f"{spoken(folder)} holds {len(names)} pictures, and a film takes {MOST}. Divide them among several folders")

    def study(name):
        try:
            stamp, before = mark(folder/name), note.get(name, {})
            return before if before.get("mark") == stamp and "tiny" in before else facts(folder/name, stamp)
        except (Unusable, OSError) as exc:
            return exc

    with ThreadPoolExecutor(2) as pool:
        seen = dict(zip(names, pool.map(study, names)))
    damaged = {n: s for n, s in seen.items() if isinstance(s, (Unusable, OSError)) and not isinstance(s, TooLarge)}
    if damaged:
        told = ". ".join(f"{spoken(n)} {s if isinstance(s, Unusable) else 'cannot be read'}" for n, s in list(damaged.items())[:12])
        more = f". So are {len(damaged)-12} more" if len(damaged) > 12 else ""
        raise Problem("film", f"{told}{more}. Put a good copy in its place, or leave it out with {leave(dict.fromkeys(damaged, False))}")
    out.update({n: str(s) for n, s in seen.items() if isinstance(s, Unusable)})
    seen = {n: s for n, s in seen.items() if n not in out}
    small = {n: "is only {} x {} pixels".format(*s["size"]) for n, s in seen.items() if n not in kept and min(s["size"]) < LEAST}
    out.update(small)
    out.update({n: f"is a small copy of {spoken(o)}" for n, o in copies(seen).items() if n not in kept and n not in small})
    return {n: s for n, s in seen.items() if n not in out}, dict(sorted(out.items(), key=lambda one: in_order(one[0])))


def label(name, taken):
    """A name for a shot that can be typed: the name of the file in plain letters."""
    plain = unicodedata.normalize("NFKD", spoken(Path(name).stem)).encode("ascii", "ignore").decode()
    plain = re.sub(r"[^A-Za-z0-9 _.-]+", " ", plain)
    plain = re.sub(r"^[^A-Za-z0-9]+", "", " ".join(plain.split()))[:40].strip() or "picture"
    return next(n for n in (plain, *(f"{plain} {k}" for k in range(2, 9999))) if n not in taken)


def moved(items, at, facts, shape):
    """A calm move for the picture at a place in the list, other than those beside it."""
    (w, h), i = facts["size"], at
    beside = [items[k].get("camera", {}).get("move") for k in (at-1, at+1) if 0 <= k < len(items)]
    way = Way((w, h), shape, 5)
    lean = h*way.a/w                                                   # above one the picture is taller than the film
    some = ("push", "pull") if way.whole else ("rise", "push", "pull") if lean > 1.05 else ("drift", "push", "pull") if lean < .95 else ("push", "drift", "pull", "rise")
    move = next((m for m in (*some[i % len(some):], *some) if m not in beside), some[0])
    if move != "drift":
        return {"move": move}
    last = next((item["camera"].get("way", "right") for item in reversed(items[:at]) if item.get("camera", {}).get("move") == "drift"), "left")
    return {"move": "drift", "way": "left" if last == "right" else "right"}


def shot(folder, name, items, at, facts, shape):
    """The list entry for a picture that comes to a place in the list."""
    made = {"name": label(name, {n for n in called(items)}), "scene": str(folder/name), "seconds": LENGTHS[at % len(LENGTHS)],
            "camera": moved([*items[:at], {}, *items[at:]], at, facts, shape)}
    if at % 4 == 2:
        made["fade"] = BLEND
    return made


def begin(folder, seen):
    """A new film from the pictures of a folder."""
    tall = 2*sum(f["size"][1] > f["size"][0] for f in seen.values()) > len(seen)
    title = " ".join(re.sub(r"[_-]+", " ", spoken(folder.name)).split()) or "Pictures"
    doc = {"title": title, "shots": [], **({"aspect": "portrait"} if tall else {}),
           "sound": {"harmony": "cuts", "sound_seed": int(sha256(title.encode()).hexdigest()[:4], 16)}, "fade_out": FADE_OUT}
    shape = (9, 16) if tall else (16, 9)
    for n, f in seen.items():
        doc["shots"].append(shot(folder, n, doc["shots"], len(doc["shots"]), f, shape))
    first, last = doc["shots"][0], doc["shots"][-1]
    first["fade"] = FADE_IN
    last["seconds"] = ALONE if len(seen) == 1 else REST
    return doc


def catch_up(doc, note, folder, seen, wishes, shape):
    """Bring the list of a film up to its folder. Everything the user changed in it stays. Says what came and went."""
    items = [dict(item) for item in doc.get("shots", [])]
    named = lambda item: Path(item["scene"]).name if isinstance(item.get("scene"), str) and Path(item["scene"]).parent == folder else None
    before, stash = note.get("pictures", {}), dict(note.get("kept", {}))
    news = dict(added=[], renamed=[], changed=[], gone=[])
    first = items[0] if items else {}
    for item in list(items):
        n = named(item)
        if n and n not in seen:
            items.remove(item)
            if n not in news["gone"]:
                news["gone"].append(n)
            if n in before:                                            # it may come back, or have a new name
                stash[before[n]["mark"]] = item
    here = {named(item) for item in items}
    order = list(seen)
    for k, n in enumerate(order):
        if n in here or (n in before and not wishes.get(n)):           # one the user took out stays out
            if n in here and n in before and before[n]["mark"] != seen[n]["mark"]:
                news["changed"].append(n)
            continue
        earlier = set(order[:k])
        at = max((i+1 for i, item in enumerate(items) if named(item) in earlier), default=0)
        known = stash.pop(seen[n]["mark"], None)
        if known:
            old = named(known)
            item = dict(known, scene=str(folder/n))
            if item.get("name") in called(items):
                item["name"] = label(n, set(called(items)))
            if old != n and old in news["gone"]:
                news["gone"].remove(old)
                news["renamed"].append([old, n])
            else:
                news["added"].append(n)
        else:
            item = shot(folder, n, items, at, seen[n], shape)
            news["added"].append(n)
        items.insert(at, item)
        here.add(n)
    if items and first.get("fade") and items[0].get("scene") != first.get("scene"):      # the film still opens from black
        items[0] = dict(items[0], fade=first["fade"])
        items = [{k: v for k, v in item.items() if k != "fade"} if i and item.get("scene") == first.get("scene") else item for i, item in enumerate(items)]
    return dict(doc, shots=items), stash, {k: v for k, v in news.items() if v}


# One shot by its name.

def called(items):
    """The names of the shots as Film gives them."""
    names = []
    for i, item in enumerate(items):
        name = item.get("name") or (Path(item["scene"]).stem if isinstance(item.get("scene"), str) else f"shot {i+1}")
        names.append(next(n for n in (name, *(f"{name} {k}" for k in range(2, 999))) if n not in names))
    return names


def corrected(items, changes, merge, fits):
    """The list with some of its shots changed, or removed with null."""
    names = called(items)
    if not names:
        raise Problem("set.shots", "This film has no shots yet. List them first: {\"shots\": [{\"name\": \"open\", \"scene\": \"halo\"}]}")
    for name, change in changes.items():
        if name not in names:
            raise Problem("set.shots", f"There is no shot {name}. This film has {', '.join(names)}")
        if change is not None and not isinstance(change, dict):
            raise Problem(f"set.shots.{name}", "Give what changes, such as {\"seconds\": 6}, or null to remove the shot")
    out = []
    for name, item in zip(names, items):
        change = changes.get(name, {})
        if change is None:
            continue
        if fits(name):                                                 # so that a name never moves on to another shot
            item = dict(item, name=name)
        camera = change.get("camera")
        if isinstance(camera, dict) and "move" in camera and isinstance(item.get("camera"), dict):     # another move has its own way
            item = dict(item, camera={k: v for k, v in item["camera"].items() if k not in ("way", "amount")})
        out.append(merge(item, change))
    names = [item.get("name") for item in out if item.get("name")]
    if twice := next((n for n in names if names.count(n) > 1), None):
        raise Problem("set.shots", f"Two shots would be called {twice}. Choose another name")
    return out


# How it joins the films.

def extend(film):
    """Add pictures, folders and corrections by name to the film module."""
    film.SHOT["properties"].update(FIELDS)
    film.SHOT["properties"]["scene"]["description"] += " On Linux also a picture: .png, .jpg or .webp."
    film.FILM["properties"]["sound"]["anyOf"][2]["properties"]["harmony"] = {
        **choice("cuts"), "description": "Calm strings and voices whose chord changes where a shot begins, however long the shots are."}
    from . import watch
    advance, track, shown, pictures = film.advance, film.track, film.shown, watch.pictures

    class Film(film.Film):
        def source(self, item, path):
            if is_picture(item["scene"]):
                return source(self, item, path)
            for word in FIELDS:
                if word in item:
                    raise Problem(f"{path}.{word}", "Only a shot over a picture takes this")
            return super().source(item, path)

        def draw(self, one):
            if one["kind"] == "picture":
                return {k: one[k] for k in ("kind", "file", "seconds", *FIELDS) if k in one}
            return super().draw(one)

    class Drawn(film._Drawn):
        picture = None

        def __init__(self, draw, job, open_):
            if draw["kind"] != "picture":
                super().__init__(draw, job, open_)
                return
            self.file, self.cues, self.picture = draw["file"], [], Moving(draw, job["size"], job["fps"])

        def __call__(self, k):
            return (lambda: self.picture(k)) if self.picture else super().__call__(k)

    def score(one, cues):
        want = one.doc.get("sound")
        if isinstance(want, dict) and want.get("harmony"):
            one = copy(one)
            parts = [*harmony(one), *want.get("parts", [])]
            one.doc = dict(one.doc, sound={**{k: v for k, v in want.items() if k != "harmony"}, "parts": parts})
        return track(one, cues)

    def spans(one):
        return [dict(s, picture=True) if own["kind"] == "picture" else s for s, own in zip(shown(one), one.shots)]

    def noticed(reel, shots, *more):
        """A picture cannot be lit otherwise, and one that seems to stand still was meant to."""
        flat = {s["name"] for s in shots if s.get("picture")}
        found = [f for f in pictures(reel, shots, *more) if not (f["id"].endswith(" still") and f.get("shot") in flat)]
        return [dict(f, fix="Choose another picture, or leave it if the picture is meant so.") if f.get("shot") in flat and f["id"].endswith((" dark", " bright", " black", " empty")) else f
                for f in found]

    def go_on(name, change=None, final=False, near=None, wait=None, stop=False, way="cli"):
        folder = asked(film, name, change) if way == "cli" else None
        if folder is None and not (isinstance(change, dict) and isinstance(change.get("shots"), dict)) and not _noted(film, name, way):
            return advance(name, change, final, near, wait, stop, way)
        name = belongs(film, folder) if folder else str(name)
        home = film.place(name, way == "cli")
        note = film.read(home/"pictures.json")
        folder = folder or (Path(note["folder"]) if way == "cli" and isinstance(note.get("folder"), str) else None)
        quiet = (near is not None or stop) and not change and (home/"film.json").is_file()
        if folder is None or quiet:
            if change and isinstance(change.get("shots"), dict):
                change = dict(change, shots=_corrected(film, _listed(film, home, name), change["shots"]))
            return advance(name, change, final, near, wait, stop, way)
        report = follow(film, name, home, folder, note, change or {}, final)
        answer = advance(name, None, final, near, wait, stop, way)
        return _told(answer, report)

    film.Film, film._Drawn, film.track, film.shown, watch.pictures, film.advance = Film, Drawn, score, spans, noticed, go_on


def _noted(film, name, way):
    try:
        return way == "cli" and (film.place(name)/"pictures.json").is_file()
    except Problem:                                                    # advance() says the same
        return False


def _listed(film, home, name):
    """The shots of a film. The film that ships with Ashen may not have been copied yet."""
    file = home/"film.json"
    if not file.exists() and home == film.FILMS/name:
        file = film.ROOT/"examples"/name/"film.json"
    items = film.read(file).get("shots", [])
    return items if isinstance(items, list) and all(isinstance(i, dict) for i in items) else []


def _corrected(film, items, changes):
    from .agent import merge
    pattern = film.SHOT["properties"]["name"]["pattern"]
    return corrected(items, changes, merge, lambda name: re.fullmatch(pattern, name))


def asked(film, name, change):
    """The folder of pictures that is meant with a name, or None for a film as before."""
    path = Path(name).expanduser()
    if not path.is_dir():
        if "/" in name and path.name != "film.json" and not path.exists():
            raise Problem("film", f"There is no folder {spoken(name)}")
        return None
    real = path.resolve()
    if (path/"film.json").exists() or real.parent == film.FILMS.resolve():
        return None
    if isinstance(change, dict) and isinstance(change.get("shots"), list):      # a film of one's own in a folder of one's own
        return None
    names = os.listdir(real)
    if "/" not in name and ((film.FILMS/name).exists() or (film.ROOT/"examples"/name/"film.json").is_file() or not any(is_picture(n) for n in names)):
        return None
    return None if any(n.endswith(".py") for n in names) else real


def belongs(film, folder):
    """The name of the film that was made from a folder, or a free one."""
    for note in sorted(film.FILMS.glob("*/pictures.json")):
        if film.read(note).get("folder") == str(folder):
            return note.parent.name
    plain = unicodedata.normalize("NFKD", spoken(folder.name)).encode("ascii", "ignore").decode()
    plain = re.sub(r"[^A-Za-z0-9]+", "-", plain).strip("-")[:40].strip("-") or "pictures"
    return next(n for n in (plain, *(f"{plain}-{k}" for k in range(2, 9999)))
                if not os.path.lexists(film.FILMS/n) and not (film.ROOT/"examples"/n/"film.json").exists())


def follow(film, name, home, folder, note, change, final):
    """Write the list of a film from its folder and what the user wants changed. Nothing is written unless all of it holds."""
    from .agent import merge
    listed, fresh = home/"film.json", not (home/"film.json").is_file()
    try:
        doc = {} if fresh else json.loads(listed.read_text())
    except ValueError as exc:                                          # it is never written over
        raise Problem("film", f"{listed} is not JSON: {exc}") from None
    if not fresh:
        film.validate(doc, film.FILM, "film")
    command = lambda some: f"./run.sh agent film {shlex.quote(str(folder) if fresh else name)} --set {shlex.quote(json.dumps(some))}"
    if not folder.is_dir():
        raise Problem("film", f"The pictures of this film were in {spoken(folder)}, which is not there. Put the folder back")
    change = dict(change)
    asked_ = change.pop("pictures", {})
    if not isinstance(asked_, dict) or any(v not in (True, False, None) for v in asked_.values()):
        raise Problem("set.pictures", "Give file names with true to take a picture in or false to leave it out, such as {\"cover.png\": false}")
    for n in asked_:
        if not os.path.lexists(folder/n) or Path(n).name != n:
            raise Problem("set.pictures", f"There is no {spoken(n)} in {spoken(folder)}")
    wishes = {**note.get("wishes", {}), **asked_}
    listed_ = {Path(item["scene"]).name for item in _listed(film, home, name) if isinstance(item.get("scene"), str) and Path(item["scene"]).parent == folder}
    seen, out = usable(folder, note.get("pictures", {}), wishes, listed_, film.mark, lambda some: command({"pictures": some}))
    if not seen:
        why = " "+". ".join(f"{spoken(n)} {w}" for n, w in list(out.items())[:8])+"." if out else ""
        raise Problem("film", f"There is no picture to use in {spoken(folder)}. Put PNG, JPEG or WebP pictures in it, at least one, not in folders below it.{why}"
                      + (" For a film of your own shots, list them with --set '{\"shots\": [...]}'." if fresh and not out else ""))
    news = {}
    if fresh:
        doc, kept = begin(folder, seen), {}
    else:
        shape = {"portrait": (9, 16), "square": (1, 1)}.get(doc.get("aspect"), (16, 9))
        doc, kept, news = catch_up(doc, note, folder, seen, asked_, shape)
    if isinstance(change.get("shots"), dict):
        opening = doc["shots"][0]
        change["shots"] = _corrected(film, doc["shots"], change["shots"])
        first = change["shots"][0] if change["shots"] else {}
        if opening.get("fade") and first.get("scene") != opening["scene"]:
            first["fade"] = opening["fade"]
    doc = film.validated(merge(doc, change))
    if not doc["shots"]:
        raise Problem("set.shots", "That would leave no shot in the film")
    if len(doc["shots"]) > MOST:
        raise Problem("film", f"A film takes {MOST} shots")
    if any(p.is_symlink() for p in (film.FILMS.parent, film.FILMS, home, listed, home/"pictures.json")):
        raise Problem("film", "A link stands where the film should be")
    before = None if fresh else listed.read_text()
    home.mkdir(parents=True, exist_ok=True)
    if before is None or doc != json.loads(before):
        film.write(listed, doc)
    try:
        finished = film.Film(home, True)
    except BaseException:
        if before is None:
            listed.unlink()
            home.rmdir()
        else:
            listed.write_text(before)
        raise
    film.write(home/"pictures.json", dict(folder=str(folder), pictures=seen, wishes={k: v for k, v in wishes.items() if v is not None}, kept=kept))
    used = {Path(s["file"]).name for s in finished.shots if s["kind"] == "picture"}
    out.update({n: "was taken out of the film. Put it back with "+command({"pictures": {n: True}}) for n in seen if n not in used})
    one = finished.shots[len(finished.shots)//2]
    return dict(folder=str(folder), left_out=out, news=news, notes=remarks(finished, seen, {**seen, **out}), change=dict(
        shots={one["name"]: {"seconds": round(one["seconds"]+1.5, 1), "camera": {"move": "into", "look": [.5, .4]}}} if one["kind"] == "picture"
        else {one["name"]: {"seconds": round(one["seconds"], 1)}}))


def remarks(finished, seen, names):
    """What a person should know about single pictures before they see the film."""
    out = []
    for s in finished.shots:
        n = Path(s.get("file", "")).name
        if s["kind"] != "picture" or n not in seen:
            continue
        (w, h), said = seen[n]["size"], spoken(n)
        way = Way((w, h), (finished.wide, finished.high), s["seconds"], s.get("camera"), s.get("fit"))
        larger = finished.wide/way.closest
        if larger > SOFT:
            out.append(f"{said} is small, {w} x {h}. The finished film enlarges it {larger:.1f} times, which looks soft.")
        if way.whole and "fit" not in s:
            out.append(f"{said} is shown whole on a plain background, because only {way.filled:.0%} of it would be seen at a time if it filled the frame. fit fill changes that.")
        if seen[n]["moves"]:
            out.append(f"{said} is an animation. Only its first picture is used.")
        if seen[n]["clear"]:
            out.append(f"{said} is see-through and stands on {s.get('background', BACKGROUND)}. background changes that.")
    if len({w for n in names for w in words(n) & SIDES}) > 2:
        out.append("Some names sound like one figure seen from several sides. A film shows them one after the other.")
    return out[:24]+([f"And {len(out)-24} more like these."] if len(out) > 24 else [])


def _told(answer, report):
    """The answer of a film with what became of the folder."""
    news, left_out = report["news"], report["left_out"]
    some = lambda names: ", ".join(names[:12])+(f" and {len(names)-12} more" if len(names) > 12 else "")
    lines = []
    if new := news.get("added"):
        lines.append(f"New and put in by name: {some([spoken(n) for n in new])}.")
    if new := news.get("renamed"):
        lines.append(f"Renamed: {some([f'{spoken(a)} is now {spoken(b)}' for a, b in new])}.")
    if new := news.get("changed"):
        lines.append(f"Changed, so drawn again: {some([spoken(n) for n in new])}.")
    if gone := news.get("gone"):
        for names, why in (([n for n in gone if n not in left_out], "No longer in the folder, so out of the film"), ([n for n in gone if n in left_out], "Out of the film")):
            if names:
                lines.append(f"{why}: {some([spoken(n) for n in names])}.")
    if lines:
        lines.append("All else in the list stays as it was.")
    left = [dict(file=spoken(n), why=w) for n, w in left_out.items()]
    if left:
        lines.append(f"{len(left)} {'picture is' if len(left) == 1 else 'pictures are'} not in the film. See pictures.left_out.")
    change = f"./run.sh agent film {shlex.quote(answer['film'])} --set {shlex.quote(json.dumps(report['change']))}"
    told = dict(answer, change=change, pictures=dict(
        folder=report["folder"], how=HOW, **({"notes": report["notes"]} if report["notes"] else {}), **{k: [list(map(spoken, n)) if isinstance(n, list) else spoken(n) for n in v] for k, v in news.items()}, **({"left_out": left} if left else {})))
    do = answer["do"].replace("Change a shot's file and run film again to redraw only that. ", "")
    told["do"] = " ".join([*lines, do, "change shows how to correct one shot by its name, and null in place of the braces removes it."])
    return told
