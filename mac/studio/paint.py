"""The materials of a model: which picture does what, where it is, and how the GPU gets it.

Files name the same thing in many ways, link half of their pictures or none, and
point at folders of another computer. So a picture is looked for in the file, then
where the file says, then by its name beside the model, and last by its set: a
material that has Robot_BaseColor also gets Robot_Normal and Robot_Roughness.

Modified 2026-12-25 by qxp1X, unofficial Linux work: pictures are measured before they are opened, and
an .fbx file no longer gets pictures from folders that are not its own.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PureWindowsPath
import re

import numpy as np
from PIL import Image

from .found import MAC, MEMORY, Broken, Unfit, budget

KINDS = (".png", ".jpg", ".jpeg", ".tga", ".tif", ".tiff", ".bmp", ".webp", ".psd", ".dds", ".gif")
ROLES = ("base", "normal", "rough", "gloss", "metal", "ao", "glow", "opacity", "packed")
WORDS = {                                            # how pictures of a set end
    "base": "basecolor basecolour basemap albedo diffuse diff color colour col dif bc alb d c",
    "normal": "normal normals nrm norm nor nml normalgl normaldx normalopengl normaldirectx bump n",
    "rough": "roughness rough rgh r", "gloss": "glossiness gloss smoothness smooth",
    "metal": "metallic metalness metal mtl met m", "ao": "ao occlusion ambientocclusion mixedao",
    "glow": "emissive emission emit emis glow selfillum e", "opacity": "opacity alpha transparency cutout",
    "packed": "orm arm rma mra occlusionroughnessmetallic metallicroughness metallicsmoothness metalrough"}
ENDS = {w: role for role, words in WORDS.items() for w in words.split()}
CHANNELS = {"orm": "arm", "arm": "arm", "occlusionroughnessmetallic": "arm", "metallicroughness": "-rm", "metalrough": "-rm",
            "rma": "rma", "mra": "mra", "metallicsmoothness": "m--g", "specularglossiness": "---g"}
OPENS = ("PNG", "JPEG", "MPO", "TGA", "TIFF", "BMP", "DIB", "WEBP", "PSD", "DDS", "GIF", "JPEG2000", "AVIF", "PPM", "SGI", "PCX")
MOST, ROOM = 8192, 3 << 29 if MAC else min(3 << 29, MEMORY//8)      # pixels across, and bytes for all pictures of a model
WHOLE, HANDS = (1 << 28, 8) if MAC else (1 << 26, 3)  # pixels in a file that may be opened, and how many are open at once
LARGE = 1 << 24                                     # and one with more than this many is open alone


def words(stem):
    stem = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", stem)
    return [w for w in re.split(r"[^a-zA-Z0-9]+", stem.lower()) if w and not re.fullmatch(r"\d+k|1\d\d\d|\d{3,5}x\d{3,5}|t|tex|texture|map", w)]


def told(stem):
    """The set a picture belongs to and what it is for, from its name."""
    w = words(stem)
    for n in (3, 2, 1):
        if len(w) >= n and (role := ENDS.get("".join(w[-n:]))) and (len(w) > n or len("".join(w[-n:])) > 1):
            return "".join(w[:-n]), role, "".join(w[-n:])
    return "".join(w), None, ""


class Shelf:
    """The pictures lying beside a model."""

    def __init__(self, file, folder=None, closed=False):
        here = file.parent
        near, self.closed, self.folder = [here], closed, folder
        if folder is not None:                             # the user said where they are
            near = [folder, *(d for d in sorted(folder.rglob("*"))[:20000] if d.is_dir()), here]
        try:
            near += [d for d in here.iterdir() if d.is_dir() and re.search(r"tex|map|mat|image|\.fbm$", d.name, re.I) or d.is_dir() and d.stem.lower() == file.stem.lower()]
            near += [] if closed else [d for d in here.parent.iterdir() if d != here and d.is_dir() and re.search(r"^(tex|map|mat|image)", d.name, re.I)]
        except OSError:
            pass
        self.names, self.stems, self.sets, self.here, self.near = {}, {}, {}, here, near
        for folder in near:
            try:
                files = sorted(folder.iterdir())
            except OSError:
                continue
            for p in files[:4000]:
                if p.suffix.lower() in KINDS and p.is_file() and self.ours(p):
                    self.names.setdefault(p.name.lower(), p)
                    self.stems.setdefault(p.stem.lower(), p)
                    name, use, word = told(p.stem)
                    if use:
                        self.sets.setdefault(name, {}).setdefault(use, (p, word))

    def ours(self, p):
        """A closed shelf holds what lies in the model's own folder and in the one the user named, and an open one
        also what is in a folder for pictures next to that. A file from a stranger must not reach for any others."""
        return any(p.resolve().is_relative_to(d.resolve()) for d in ((self.here, self.folder) if self.closed else self.near) if d is not None)

    def find(self, paths, chosen=False):
        """The first of some paths that leads to a picture. The user may have `chosen` it from anywhere."""
        for path in paths:
            if not path:
                continue
            name = PureWindowsPath(path).name
            for p in (self.here/path.replace("\\", "/"), Path(path)):
                try:
                    if p.suffix.lower() in KINDS and p.is_file() and (chosen or self.ours(p)):
                        return p
                except (OSError, ValueError):
                    pass
            if found := self.names.get(name.lower()) or self.stems.get(PureWindowsPath(name).stem.lower()):
                return found
        return None


def pixels(source, notes, name):
    """A picture as rows of 8-bit L, RGB or RGBA, or None."""
    try:
        Image.init()                                        # Pillow stops at a kind it has no reader for, and MPO never has one
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source, formats=[k for k in OPENS if k in Image.OPEN]) as im:
            # Its header says so. A JPEG can be opened at a half, a quarter or an eighth. One of 12000 by 12000 comes in at 6000 and
            # not at MOST, as that needs all of it open: 144 million dots with four bytes each, besides what is worked out from them.
            if im.size[0]*im.size[1] > WHOLE:
                part = next((k for k in (2, 4) if im.size[0]*im.size[1] <= WHOLE*k*k), 8)
                im.draft(None, (im.size[0]//part, im.size[1]//part))
            if im.size[0]*im.size[1] > WHOLE:
                notes.append(f"{name} has {im.size[0]:,} by {im.size[1]:,} pixels, too many to open. Save it smaller")
                return None
            budget.spend(dots=im.size[0]*im.size[1])
            budget.need(10*im.size[0]*im.size[1])           # the most that any use of it takes below
            if im.mode.startswith("I;16") or im.mode == "I":
                out = eight_bit(im)
                if max(im.size) > MOST:
                    small = Image.fromarray(out[..., 0])
                    small.thumbnail((MOST, MOST), Image.BOX)
                    out = np.array(small)[..., None]
                return out
            if max(im.size) > MOST:
                im.draft(None, (MOST, MOST))
                im.thumbnail((MOST, MOST), Image.BOX)
            alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
            mode = "RGBA" if alpha else "L" if im.mode in ("1", "L") else "RGB"
            return rows(im, lambda some: np.asarray(some if some.mode == mode else some.convert(mode)), len(mode))
    except Broken:
        raise
    except Image.DecompressionBombError:                        # Pillow's own limit, met before the size can be asked for
        notes.append(f"{name} has more than {2*Image.MAX_IMAGE_PIXELS:,} pixels, too many to open. Save it smaller")
        return None
    except Exception:
        notes.append(f"{name} could not be read and is left out")
        return None


def eight_bit(im):
    """An opened picture with one channel of 16 bits as rows of 8-bit L. Pillow's own way cuts everything above 255 to white."""
    im.load()
    deep = max(np.asarray(im.crop((0, some.start, im.size[0], some.stop))).max() for some in strips(im.size[1], im.size[0])) > 255
    return rows(im, lambda some: np.clip(np.asarray(some).astype("f4")/(257 if deep else 1)+.5, 0, 255).astype("u1"), 1)


def strips(n, wide):
    """A picture goes by a few rows at a time, fewer when they are long. In floats all of it would take gigabytes."""
    step = min(64, max(1, (1 << 19)//wide))
    return [slice(i, min(i+step, n)) for i in range(0, n, step)]


def rows(im, turned, channels):
    """An opened picture as an array, without a second copy of all of it."""
    im.load()
    out = np.empty((im.size[1], im.size[0], channels), "u1")
    for some in strips(*im.size[::-1]):
        out[some] = turned(im.crop((0, some.start, im.size[0], some.stop))).reshape(-1, *out.shape[1:])
    return out


def counted(a):
    """How many dots have each of the 256 values."""
    return sum((np.bincount(a[some].reshape(-1), minlength=256) for some in strips(*a.shape)), np.zeros(256, int))


def sized(a, shape):
    if a.shape[:2] == shape:
        return a
    return np.stack([np.asarray(Image.fromarray(a[..., k]).resize(shape[::-1], Image.BILINEAR)) for k in range(a.shape[-1])], -1)


def grey(a):
    if a.shape[-1] < 3:
        return a[..., 0].copy()                          # and the rest of it can go
    out = np.empty(a.shape[:2], "u1")
    for some in strips(*a.shape[:2]):
        out[some] = a[some, :, :3] @ np.float32([.299, .587, .114])+.5
    return out


def slopes(a, axis):
    """How much it climbs from dot to dot. A single one has nothing beside it to climb to."""
    return np.gradient(a, axis=axis) if a.shape[axis] > 1 else np.zeros_like(a)


def upside(a):
    """Whether green points down in a normal map. Bumps are heights, and heights cannot curl:
    going right then up must climb as much as going up then right, and only one sign lets it."""
    if a.shape[-1] < 3:
        return False
    step = max(1, max(a.shape[:2])//1024)
    n = a[::step, ::step, :3].astype("f4")/127.5-1
    z = np.maximum(n[..., 2], .2)
    p, q = -n[..., 0]/z, -n[..., 1]/z
    along = slopes(p, 0)*-1                 # rows go down and green goes up
    across = slopes(q, 1)
    near = (np.abs(along) < .5) & (np.abs(across) < .5)
    return float((along*across)[near].sum()) < 0


def bleed(a, ours=False):
    """Give clear pixels the colour beside them, so no dark line shows round a leaf or a strand. An array that
    is `ours` is changed in place."""
    share = np.arange(256, dtype="f4")/255
    many = counted(a[..., 3])
    if not many[~(share > .02)].any() or not many[share > .5].any():
        return a
    out, (h, v) = a if ours else a.copy(), a.shape[:2]

    def first(some):
        w = out[some, :, 3:].astype("f4")/255
        return out[some, :, :3].astype("f4")*w, w

    def half(read, h, v):
        """Four dots become one."""
        c, k = np.empty((h//2, v//2, 3), "f4"), np.empty((h//2, v//2, 1), "f4")
        for some in strips(h//2, v):
            for x, small in zip(read(slice(2*some.start, 2*some.stop)), (c, k)):
                x = x[:, :v//2*2]
                small[some] = (x[::2, ::2]+x[1::2, ::2]+x[::2, 1::2]+x[1::2, 1::2])/4
        return c, k

    # The whole picture in floats would be four times as large as it is. Only its halves are made, and it goes by in strips.
    stack = []
    while min(h, v) > 1:
        stack.append(half((lambda some, one=stack[-1]: (one[0][some], one[1][some])) if stack else first, h, v))
        h, v = h//2, v//2
    if stack:
        c, k = stack.pop()
        fill = c/np.maximum(k, 1e-6)
    else:
        c, k = first(slice(None))
        fill = c/np.maximum(k, 1e-6)

    def over(c, k, some, tall, wide):
        """A strip where every dot that is clear takes the colour of the half below."""
        up = fill[np.minimum(np.arange(some.start, min(some.stop, tall))//2, len(fill)-1)][:, np.minimum(np.arange(wide)//2, fill.shape[1]-1)]
        near = np.clip(k*8, 0, 1)
        return np.where(k > 1e-4, c/np.maximum(k, 1e-4), up)*near+up*(1-near)

    while stack:
        c, k = stack.pop()
        for some in strips(*c.shape[:2]):
            c[some] = over(c[some], k[some], some, *c.shape[:2])
        fill = c
    h, v = out.shape[:2]
    for some in strips(h, v):
        c, k = first(some)
        full = over(c, k, some, h, v) if min(h, v) > 1 else fill[some]
        clear = k[..., 0] < .98
        out[some, :, :3][clear] = np.clip(full[clear]+.5, 0, 255).astype("u1")
    return out


def straight(rgb):
    rgb = np.clip(np.asarray(rgb, float), 0, None)
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def gather(name, look, shelf, alone, own):
    """Everything known about one material: its pictures by role, and its numbers.
    `look` is what the file says and `own` what the user set.

    A look has pictures, missing ones, color, opacity, rough, metal and glow. It may also say what those
    are multiplied by where a picture covers them (tint, times, bright), which layer of places the pictures
    use (sheet, scale), whether they can be seen through (clear, cutoff, least), how strong the bumps are,
    which way green points in them, how much of it is glass (opaque where a picture does not say so, whatever
    the color's own opacity), whether its tangents turn the bumps over, and that it is exact, so that nothing
    has to be guessed."""
    look = {"sheet": "", "scale": (np.eye(2), np.zeros(2)), "tint": np.ones(3), "times": {}, "bumps": 1., "green": None,
            "clear": None, "cutoff": .5, "least": 0, "exact": False, "notes": [], "glass": 0., "opaque": False, "over": False, **look}
    pictures, sets, beside = dict(look["pictures"]), {} if look["exact"] else shelf.sets, {}
    # The rest of a set often lies beside the picture that is linked.
    if "base" in pictures:
        beside = sets.get(told(Path(pictures["base"][1]).stem)[0], {})
    elif sets:
        plain = "".join(words(name or ""))
        near = [k for k in sets if k and plain and (k == plain or k.endswith(plain) or plain.endswith(k))]
        beside = sets[max(near, key=len)] if near else next(iter(sets.values())) if alone and len(sets) == 1 else {}
    for use, (p, word) in beside.items():
        if use in ("rough", "gloss") and ("rough" in pictures or "gloss" in pictures):
            continue
        if use == "packed":
            pictures["packed"] = (p, word)
        elif use not in pictures:
            pictures[use] = (p, p.name)
    for use, path in own.items():
        if use in ROLES:
            if path is None:
                pictures.pop(use, None)
            else:
                p = shelf.find([path], True)
                if p is None:
                    raise Unfit(f"No picture at {path}")
                pictures[use] = (p, told(p.stem)[2] if use == "packed" else p.name)
    glass = 0. if {"opacity", "see_through"} & {*own} else look["glass"]
    if not glass:
        pictures.pop("glass", None)
    # What the user set, as a picture or a number, is not missed any more.
    numbers = {"base": "color", "rough": "roughness", "gloss": "roughness", "metal": "metallic", "opacity": "see_through", "glow": "glows"}
    here = {*pictures, *({"rough", "gloss"} if {"rough", "gloss", "packed"} & {*pictures} else ()), *({"metal", "ao"} if "packed" in pictures else ())}
    lost = [(use, m) for use, m in look["missing"] if use not in here and numbers.get(use) not in own]
    # Numbers. A picture takes the place of the colour it is linked to.
    linked = lambda use: use in look["pictures"] and pictures.get(use) is look["pictures"][use]
    color, glow = look["color"], np.asarray(look["bright"] if "glow" in pictures else look["glow"], float)
    if "base" in pictures:
        color = look["tint"] if linked("base") else np.ones(3)
    if isinstance(own.get("color"), str):
        h = own["color"].lstrip("#")
        color = straight([int(h[k:k+2], 16)/255 for k in (0, 2, 4)])
    rough, metal, opacity = (float(own.get(k, v)) for k, v in (("roughness", look["rough"]), ("metallic", look["metal"]), ("see_through", 1-look["opacity"])))
    if "glows" in own:
        glow = np.full(3, float(own["glows"])) if "glow" in pictures or not glow.any() else glow/glow.max()*float(own["glows"])
    samplers = {use: settings for use, settings in look.get("samplers", {}).items() if linked(use)}
    return dict(unlit=look.get("unlit", False), samplers=samplers, glass=glass, opaque=look["opaque"], over=look["over"] and "normals" not in own and linked("normal"), name="plain" if name is None else name, pictures=pictures, lost=lost, color=[float(v) for v in color], opacity=1-opacity, rough=float(np.clip(rough, .03, 1)), metal=float(np.clip(metal, 0, 1)),
                glow=[float(v) for v in glow], sheet=look["sheet"], scale=look["scale"], notes=list(look["notes"]), set={k: own[k] for k in ("roughness", "metallic") if k in own},
                flip=own.get("normals", look["green"] if linked("normal") else None), bumps=look["bumps"] if linked("normal") else 1., heights=not (look["exact"] and linked("normal")),
                times={c: v for c, v in look["times"].items() if not {"packed", *{"r": ("rough", "gloss"), "m": ("metal",), "a": ("ao",)}[c]} & {*own}}, exact=look["exact"],
                **({"clear": None, "least": 0} if {"opacity", "see_through"} & {*own} or "base" in pictures and not linked("base") else {k: look[k] for k in ("clear", "least")}), cutoff=look["cutoff"])


def pack(q, tile=None, *, raw_mask=False, raw_blend=False, exact=False, done=lambda word, a: a):
    """The four pictures the GPU reads: colour with opacity, finish (roughness, metal, shade), normals and glow.
    `done` takes each as soon as it is made, so that a set of large ones need not be held all at once. `exact`
    follows the file where it says which part is glass and which way its bumps lie."""
    notes, ways = q["notes"], {}
    if exact and q.get("over"):
        q = dict(q, flip="directx")
    if exact and q.get("glass"):
        if q["clear"] == "holes":
            notes.append("cut out and glass at once. Here its holes are cut and the rest is solid")
            q = dict(q, glass=0., pictures={k: v for k, v in q["pictures"].items() if k != "glass"})
        elif q["opaque"] and q["clear"] == "soft":
            q = dict(q, clear="glass")                   # what the picture of the colours says of opacity is not meant
    elif "glass" in q["pictures"]:
        notes.append("its glass picture is left out, so all of it is glass")
        q = dict(q, pictures={k: v for k, v in q["pictures"].items() if k != "glass"})
    for use, (source, _) in q["pictures"].items():
        ways[use] = tiles(source).get(tile, source) if tile is not None and isinstance(source, Path) else source

    def load(use):
        return pixels(ways[use], notes, q["pictures"][use][1]) if use in ways else None

    def one(job):
        word, work = job
        a, *more = work(q, load)
        return None if a is None else done(word, a), *more

    jobs = [("base", lambda *a: _base(*a, raw_mask, raw_blend)), ("finish", _finish), ("normal", _normal), ("glow", _glow)]
    if len(ways) < 2 or not MAC and any(dots(source) > LARGE for source in ways.values()):
        got = [one(job) for job in jobs]                # no two large ones at the same time
    else:
        with ThreadPoolExecutor(4 if MAC else HANDS) as pool:
            got = list(pool.map(one, jobs))
    (base, solid, veil), (finish, parts), (normal, flip), (glow, bright) = got
    times = [q["times"].get(c, 1.) for c in "rma"]
    numbers = [*q["color"], solid,
               times[0] if "r" in parts else q["rough"], times[1] if "m" in parts else q["metal"], times[2] if "a" in parts else 0., -1. if flip else 1.,
               *bright, float(veil), 0., 0., 0., 0.]
    most = [1e3]*3+[1.]*4+[1.]+[1e5]*3+[3.]+[0.]*4       # a number past any light would leave black holes in the picture
    numbers = [min(max(float(v), -1. if k == 7 else 0.), m) for k, (v, m) in enumerate(zip(numbers, most))]
    return [base, finish, normal, glow], numbers


def dots(source):
    """How large a picture says it is, or 0. Only its header is read."""
    try:
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source, formats=[k for k in OPENS if k in Image.OPEN]) as im:
            return im.size[0]*im.size[1]
    except Exception:
        return 0


def _base(q, load, raw_mask, raw_blend):
    """Colour with opacity, how solid all of it is, and how light passes through."""
    solid, glass = q["opacity"], load("glass")
    if glass is None:
        solid *= 1-.85*q.get("glass", 0.)
    else:                                                    # red says how much of the light goes through
        glass = (255-.85*q["glass"]*np.arange(256)+.5).astype("u1")[glass[..., 0]]
    opacity, alpha = load("opacity"), None
    if opacity is not None:
        whole = opacity.shape[-1] == 4 and opacity[..., 3].min() < 250
        alpha = opacity[..., 3].copy() if whole else grey(opacity)
        if not whole and re.search(r"transparen", q["pictures"]["opacity"][1], re.I):
            alpha = 255-alpha
        opacity = None
    base = load("base")
    if alpha is None and base is not None and base.shape[-1] == 4:
        a = base[..., 3]
        # Many files leave out that a picture of leaves or hair has holes. Some hide other data there.
        many = counted(a)
        if q["clear"] in ("holes", "soft", "blend") or q["clear"] is None and (many[:13].sum()+many[243:].sum())/a.size > .85 and .01 < many[:13].sum()/a.size < .995:
            alpha = a
    if q["clear"] == "holes" and not raw_mask:               # legacy half-opacity threshold
        x, c = np.arange(256)/255*solid, min(max(q["cutoff"], 1e-3), 1)
        cut = (np.where(x < c-1e-6, .499*x/c, .5+.5*(x-c)/max(1-c, 1e-3)).clip(0, 1)*255+.5).astype("u1")
        solid = 1. if alpha is not None or cut[255] > 127 else 0.
        alpha = cut[alpha] if alpha is not None else None
    if glass is not None:
        if alpha is None:
            alpha = glass
        else:
            shape = max(alpha.shape, glass.shape)
            alpha = ((sized(alpha[..., None], shape)[..., 0].astype("u2")*sized(glass[..., None], shape)[..., 0]+127)//255).astype("u1")
    if alpha is not None and not raw_mask and alpha.min() > (254 if raw_blend else 250):
        alpha = None
    veil = 1 if raw_mask else 0
    if alpha is not None:
        if not raw_mask:
            many = counted(alpha)
            soft = many[14:242].sum()/max(1, many[14:].sum())
            veil = {"holes": 1, "soft": 2, "blend": 2}.get(q["clear"], 2 if soft > .35 or glass is not None else 1)
        shape = max(alpha.shape, base.shape[:2]) if base is not None else alpha.shape
        if base is None or base.shape != (*shape, 4) or alpha.shape != shape:
            if base is not None:
                base = np.repeat(base, 3, -1) if base.shape[-1] == 1 else base[..., :3]
            flat = np.full((*shape, 3), 255, "u1") if base is None else sized(base, shape)
            base = np.dstack((flat, sized(alpha[..., None], shape)))
            del flat
        elif alpha.base is not base:
            base[..., 3] = alpha
        del alpha
        if not raw_mask:
            base = bleed(base, True)
    elif base is not None:
        base = np.repeat(base, 3, -1) if base.shape[-1] == 1 else base[..., :3]
    veil = max(veil, q["least"])
    if solid < 1 and not raw_mask:
        veil = 2
    # Straight alpha. Keep reflectance separate from coverage.
    return base, solid, 3 if raw_blend and veil else veil


def _finish(q, load):
    """One picture with a channel for roughness, metal and shade, and which of them it holds."""
    parts = {}
    if (a := load("packed")) is not None:
        for k, c in enumerate(CHANNELS.get(q["pictures"]["packed"][1], "arm")):
            if c != "-" and k < a.shape[-1]:
                parts[c] = a[..., k]
    del a
    for use, c in (("rough", "r"), ("gloss", "g"), ("metal", "m"), ("ao", "a")):
        if (a := load(use)) is not None:
            parts[c] = a[..., 0].copy() if use == "ao" and q["exact"] else grey(a)
        del a
    if "g" in parts:
        g = 255-parts.pop("g")
        parts.setdefault("r", g)
    if "roughness" in q["set"]:
        parts.pop("r", None)
    if "metallic" in q["set"]:
        parts.pop("m", None)
    held = set(parts)
    if not parts:
        return None, held
    shape = max(p.shape for p in parts.values())
    finish = np.full((*shape, 3), 255, "u1")
    for k, c in enumerate("rma"):
        if c in parts:
            finish[..., k] = sized(parts.pop(c)[..., None], shape)[..., 0]
    return finish, held


def _normal(q, load):
    """Which way the surface faces, and whether green points down."""
    normal = load("normal")
    if normal is None:
        return None, False
    if normal.shape[-1] == 1 and not q["heights"]:
        normal = np.repeat(normal, 3, -1)
    normal = normal[..., :3]
    # A picture in greys holds heights, also with three channels. What a glTF file links never does.
    if q["heights"] and (normal.shape[-1] < 3 or np.abs(normal[..., 2].mean()-normal[..., 0].mean()) < 6):
        h = grey(normal)
        del normal
        out = np.empty((*h.shape, 3), "u1")
        for some in strips(*h.shape):
            y = max(some.start-1, 0)                    # a slope needs the rows beside it
            near = h[y:some.stop+1].astype("f4")/255
            dx, dy = slopes(near, 1)*h.shape[1]*.01, -slopes(near, 0)*h.shape[0]*.01
            out[some] = straightened(np.dstack((-dx, -dy, np.ones_like(near))))[some.start-y:some.stop-y]
        return out, False
    flip = q["flip"] == "directx" if q["flip"] else upside(normal)
    if q["bumps"] != 1:
        for some in strips(*normal.shape[:2]):
            n = normal[some].astype("f4")/127.5-1
            n[..., :2] *= q["bumps"]
            normal[some] = straightened(n, 1e-6)
    return normal, flip


def straightened(n, least=0.):
    """Directions of any length as the colours of a normal map."""
    return ((n/np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), least)*.5+.5)*255+.5).astype("u1")


def _glow(q, load):
    glow = load("glow")
    if glow is None:
        return None, q["glow"]
    glow = np.repeat(glow, 3, -1) if glow.shape[-1] == 1 else glow[..., :3]
    return (None, [0., 0., 0.]) if glow.max() < 4 else (glow, q["glow"])


def tiles(path):
    """The files of a picture that is spread over numbered squares, 1001 and up."""
    m = re.search(r"(?<!\d)(1\d\d\d)(?!\d)", path.stem)
    if not m:
        return {}
    pattern = re.compile(re.escape(path.name[:m.start()])+r"(1\d\d\d)"+re.escape(path.name[m.end():])+"$", re.I)
    try:
        home = path.resolve().parent                            # a link to somewhere else is not one of them
        return {int(f[1]): p for p in path.parent.iterdir() if (f := pattern.match(p.name)) and p.resolve().parent == home}
    except OSError:
        return {}


# glTF wrapS, wrapT, minFilter, magFilter. Zero selects the renderer's filter.
DEFAULT_SAMPLER = (10497, 10497, 0, 0)


class Paint:
    """What covers a solid: up to four pictures, 16 numbers, and how light passes through it
    (0 not at all, 1 through holes, 2 like glass or gauze, 3 straight alpha)."""

    def __init__(self, pictures, numbers, samplers=None, unlit=False, cutoff=-1.):
        self.cutoff = cutoff
        self.unlit = unlit
        # Saved imports before filter support only have the two wrap modes.
        self.samplers = tuple(tuple(s) + DEFAULT_SAMPLER[len(s):] for s in samplers) if samplers else (DEFAULT_SAMPLER,)*4
        self.pictures, self.numbers, self.veil = pictures, np.asarray(numbers, "f4"), int(numbers[11])


def written(here, k, word, a, shared=None):
    """Write one packed picture and return the name of its file. `shared` knows those that are there."""
    name = f"paint-{k}-{word}.png"
    if shared is not None:
        # Compare packed pixels, since cutoffs and normal strength can
        # produce different maps from the same input file.
        a = np.ascontiguousarray(a)
        key = a.shape, a.dtype, sha256(a).digest()
        first = shared.setdefault(key, name)            # in one step, as others may write beside this
        if first != name:
            return first
    im = Image.new("RGB" if a.shape[-1] == 3 else "RGBA", a.shape[1::-1])
    for some in strips(*a.shape[:2]):                   # all at once it would be there three times
        im.paste(Image.fromarray(np.ascontiguousarray(a[some])), (0, some.start))
    im.save(here/name, compress_level=1)
    return name


def store(here, k, pictures, numbers, *, shared=None, samplers=None):
    """Write the packed pictures of one paint, but for those that are names already. Returns what brings them back."""
    names = [a if a is None or isinstance(a, str) else written(here, k, word, a, shared) for word, a in zip(("base", "finish", "normal", "glow"), pictures)]
    saved = dict(pictures=names, numbers=[round(float(v), 6) for v in numbers])
    if samplers:
        saved["samplers"] = [samplers.get(use, DEFAULT_SAMPLER) for use in
                          ("base" if "base" in samplers else "glass", "packed" if "packed" in samplers else "ao", "normal", "glow")]
    return saved


def _merge_duplicate_maps(here, jobs):
    """Older imports saved the same PNG under a different name for every paint."""
    from hashlib import file_digest

    # Only read encoded bytes when another file of the same size could match.
    groups = {}
    for name, color in jobs:
        groups.setdefault((color, (here/name).stat().st_size), []).append(name)
    for (color, _), names in groups.items():
        if len(names) < 2:
            continue
        seen = {}
        for name in names:
            with (here/name).open("rb") as file:
                digest = file_digest(file, "sha256").digest()
            first = seen.setdefault(digest, name)
            if first != name:
                jobs[first, color].extend(jobs.pop((name, color)))


def _map_plan(here, jobs):
    """Budget RGBA pixels from headers before keeping any decoded images."""
    import heapq

    sizes = []
    for index, job in enumerate(jobs):
        with Image.open(here/job[0]) as image:
            w, h = image.size
        sizes.append((-w*h, index, w, h))
    pixels = -sum(item[0] for item in sizes)
    steps = [0]*len(sizes)
    if len(sizes)*4 > ROOM:
        raise ValueError("The model has too many maps to fit even at one pixel each")
    if not sizes:
        return steps, 1
    heapq.heapify(sizes)
    # Leave space for conversion and reduction copies. Allow one very large
    # source even if its decoded pixels alone exceed a quarter of the budget.
    largest_bytes = -4*sizes[0][0]
    workers = max(1, min(8, ROOM // (4*largest_bytes)))
    while pixels*4 > ROOM:
        # Reduce every tie together, even when the first would free enough.
        largest = -sizes[0][0]
        while -sizes[0][0] == largest:
            _, index, w, h = heapq.heappop(sizes)
            w, h = (w+1)//2, (h+1)//2
            pixels -= largest - w*h
            steps[index] += 1
            heapq.heappush(sizes, (-w*h, index, w, h))
    return steps, workers


def restore(here, saved, *, share=False):
    """Read each texture once when the renderer can share it between paints."""
    jobs = {}
    for i, s in enumerate(saved):
        for j, name in enumerate(s["pictures"]):
            if name:
                # Color and data use separate GPU formats. Other renderers
                # may allocate a texture for every slot, even for the same file.
                key = (name, j in (0, 3)) if share else (name, i, j)
                jobs.setdefault(key, []).append((i, j))

    if share and len(jobs) > 1:
        _merge_duplicate_maps(here, jobs)

    steps, workers = _map_plan(here, jobs)              # settled before any is opened

    def large(job):
        with Image.open(here/job[0]) as im:
            return im.size[0]*im.size[1] > LARGE
    # While one is opened it is there twice, so on Linux those past 4096 by 4096 come one after another.
    workers = min(workers, HANDS if MAC or not any(map(large, jobs)) else 1)

    def one(job, times):
        with Image.open(here/job[0]) as im:
            if im.mode not in ("L", "LA", "RGB", "RGBA"):
                im = im.convert("RGBA")
            for _ in range(times):
                im = im.reduce(2)
            out = rows(im, lambda some: np.asarray(some.convert("RGBA")), 4)
        out.flags.writeable = False                     # materials that share it are drawn together
        return out

    with ThreadPoolExecutor(workers) as pool:
        read = list(pool.map(one, jobs, steps))
    # Also cover files replaced between the header pass and decode.
    while sum(a.nbytes for a in read) > ROOM:
        big = max(a.size for a in read)
        read = [np.asarray(Image.fromarray(a).reduce(2)) if a.size == big else a for a in read]
    table = [[None]*4 for _ in saved]
    for slots, a in zip(jobs.values(), read):
        for i, j in slots:
            table[i][j] = a
    return [Paint(p, s["numbers"], s.get("samplers", s.get("wraps")), s.get("unlit", False), s.get("cutoff", -1.))
            for p, s in zip(table, saved)]
