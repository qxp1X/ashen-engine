"""The materials of a model: which picture does what, where it is, and how the GPU gets it.

Files name the same thing in many ways, link half of their pictures or none, and
point at folders of another computer. So a picture is looked for in the file, then
where the file says, then by its name beside the model, and last by its set: a
material that has Robot_BaseColor also gets Robot_Normal and Robot_Roughness.
"""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PureWindowsPath
import re

import numpy as np
from PIL import Image

from .fbx import content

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
            "rma": "rma", "mra": "mra", "metallicsmoothness": "m--g"}
MOST, ROOM = 8192, 3 << 29                          # pixels across, and bytes for all pictures of a model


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


def role(where):
    """What a picture linked to a setting of a material is for. Every program has its own words."""
    w = where.split("|")[-1].lower().replace("_", "")
    for found, marks in (("normal", ("normal", "bump")), ("glow", ("emis", "emit", "incandes", "selfillum")), ("gloss", ("gloss",)),
                         ("rough", ("rough", "shininess")), ("metal", ("metal", "reflectionfactor")),
                         ("opacity", ("opacity", "transparen", "cutout", "alpha")), ("ao", ("aomap", "occlusion")),
                         ("base", ("diffusecolor", "basecolor", "colormap", "albedo", "diffusemap", "maincolor")), ("base", ("diffuse",))):
        if any(m in w for m in marks):
            return found
    return None


class Shelf:
    """The pictures lying beside a model."""

    def __init__(self, file, folder=None):
        here = file.parent
        near = [here]
        if folder is not None:                             # the user said where they are
            near = [folder, *(d for d in sorted(folder.rglob("*"))[:20000] if d.is_dir()), here]
        try:
            near += [d for d in here.iterdir() if d.is_dir() and re.search(r"tex|map|mat|image|\.fbm$", d.name, re.I) or d.is_dir() and d.stem.lower() == file.stem.lower()]
            near += [d for d in here.parent.iterdir() if d != here and d.is_dir() and re.search(r"^(tex|map|mat|image)", d.name, re.I)]
        except OSError:
            pass
        self.names, self.stems, self.sets, self.here = {}, {}, {}, here
        for folder in near:
            try:
                files = sorted(folder.iterdir())
            except OSError:
                continue
            for p in files[:4000]:
                if p.suffix.lower() in KINDS and p.is_file():
                    self.names.setdefault(p.name.lower(), p)
                    self.stems.setdefault(p.stem.lower(), p)
                    name, use, word = told(p.stem)
                    if use:
                        self.sets.setdefault(name, {}).setdefault(use, (p, word))

    def find(self, paths):
        for path in paths:
            if not path:
                continue
            name = PureWindowsPath(path).name
            for p in (self.here/path.replace("\\", "/"), Path(path)):
                try:
                    if p.suffix.lower() in KINDS and p.is_file():
                        return p
                except (OSError, ValueError):
                    pass
            if found := self.names.get(name.lower()) or self.stems.get(PureWindowsPath(name).stem.lower()):
                return found
        return None


def pixels(source, notes, name):
    """A picture as rows of 8-bit L, RGB or RGBA, or None."""
    try:
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as im:
            if im.mode.startswith("I;16") or im.mode == "I":
                wide = np.asarray(im).astype("f4")
                return np.clip(wide/(257 if wide.max(initial=0) > 255 else 1)+.5, 0, 255).astype("u1")[..., None]
            if max(im.size) > MOST:
                im.draft(None, (MOST, MOST))
                im.thumbnail((MOST, MOST), Image.BOX)
            alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
            im = im.convert("RGBA" if alpha else "L" if im.mode in ("1", "L") else "RGB")
            out = np.asarray(im)
            return out if out.ndim == 3 else out[..., None]
    except Exception as e:
        notes.append(f"{name} could not be read ({type(e).__name__})")
        return None


def sized(a, shape):
    if a.shape[:2] == shape:
        return a
    return np.stack([np.asarray(Image.fromarray(a[..., k]).resize(shape[::-1], Image.BILINEAR)) for k in range(a.shape[-1])], -1)


def grey(a):
    return a[..., 0] if a.shape[-1] < 3 else (a[..., :3] @ np.float32([.299, .587, .114])+.5).astype("u1")


def upside(a):
    """Whether green points down in a normal map. Bumps are heights, and heights cannot curl:
    going right then up must climb as much as going up then right, and only one sign lets it."""
    if a.shape[-1] < 3:
        return False
    step = max(1, max(a.shape[:2])//1024)
    n = a[::step, ::step, :3].astype("f4")/127.5-1
    z = np.maximum(n[..., 2], .2)
    p, q = -n[..., 0]/z, -n[..., 1]/z
    along = np.gradient(p, axis=0)*-1                 # rows go down and green goes up
    across = np.gradient(q, axis=1)
    near = (np.abs(along) < .5) & (np.abs(across) < .5)
    return float((along*across)[near].sum()) < 0


def bleed(a):
    """Give clear pixels the colour beside them, so no dark line shows round a leaf or a strand."""
    rgb, w = a[..., :3].astype("f4"), (a[..., 3:].astype("f4")/255)
    if (w > .02).all() or not (w > .5).any():
        return a
    stack = [(rgb*w, w)]
    while min(stack[-1][0].shape[:2]) > 1:
        c, k = stack[-1]
        h, v = c.shape[0]//2*2, c.shape[1]//2*2
        half = lambda x: (x[:h:2, :v:2]+x[1:h:2, :v:2]+x[:h:2, 1:v:2]+x[1:h:2, 1:v:2])/4
        stack.append((half(c), half(k)))
    fill = stack[-1][0]/np.maximum(stack[-1][1], 1e-6)
    for c, k in stack[-2::-1]:
        up = np.repeat(np.repeat(fill, 2, 0), 2, 1)
        up = np.pad(up, ((0, max(0, c.shape[0]-up.shape[0])), (0, max(0, c.shape[1]-up.shape[1])), (0, 0)), "edge")[:c.shape[0], :c.shape[1]]
        near = np.clip(k*8, 0, 1)
        fill = np.where(k > 1e-4, c/np.maximum(k, 1e-4), up)*near+up*(1-near)
    out = a.copy()
    clear = w[..., 0] < .98
    out[..., :3][clear] = np.clip(fill[clear]+.5, 0, 255).astype("u1")
    return out


class Source:
    """Where a picture linked in the file really is."""

    def __init__(self, file, texture, shelf):
        if texture.kind == "LayeredTexture":
            inside = file.under(texture, "Texture")
            texture = inside[0][0] if inside else texture
        clips = [v for v, _ in file.under(texture, "Video")]
        paths = [n.value(k) for n in [texture.node, *(v.node for v in clips)] for k in ("RelativeFilename", "FileName", "Filename")]
        self.paths = [p for p in paths if isinstance(p, str) and p]
        self.name = PureWindowsPath(self.paths[0]).name if self.paths else texture.name
        self.raw = next((c for v in clips if (c := content(v))), None)
        self.path = shelf.find(self.paths)
        self.sheet = texture.get("UVSet", [""])[0]
        size, move = texture.three("Scaling", (1, 1, 1)), texture.three("Translation")
        old = texture.node.get("ModelUVScaling"), texture.node.get("ModelUVTranslation")
        if (size[:2] == 1).all() and old[0] is not None and len(old[0].values) > 1:
            size = np.array([*old[0].values[:2], 1.], float)
        if (move[:2] == 0).all() and old[1] is not None and len(old[1].values) > 1:
            move = np.array([*old[1].values[:2], 0.], float)
        self.scale = np.where(np.abs(size[:2]) < 1e-9, 1, size[:2]), move[:2]

    @property
    def picture(self):
        return self.raw if self.raw is not None else self.path


def number(thing, *names, other=None):
    """The first of some settings that the file itself gives, by the last word of its name."""
    own = {k.split("|")[-1].lower().replace("_", ""): v for k, v in thing.own.items()}
    for name in names:
        v = own.get(name)
        if v and isinstance(v[0], (int, float)):
            return [float(x) for x in v if isinstance(x, (int, float))]
    return other


def straight(rgb):
    rgb = np.clip(np.asarray(rgb, float), 0, None)
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def gather(file, thing, shelf, alone, own):
    """Everything known about one material: its pictures by role, and its numbers.
    `own` holds what the user set for it."""
    blender = "blender" in file.maker.lower()
    notes, found, missing = [], {}, []
    links = file.under(thing) if thing is not None else []
    for t, where in links:
        if t.kind not in ("Texture", "LayeredTexture") or not (use := role(where)):
            continue
        s = Source(file, t, shelf)
        if s.picture is None:
            missing.append((use, s.name))
            continue
        if use == "rough" and not blender and "shininess" in where.lower() and (told(Path(s.name).stem)[1] or "gloss") != "rough":
            use = "gloss"
        if use == "base" and "base" in found:
            continue
        found[use] = s
    # The rest of a set often lies beside the picture that is linked.
    beside = {}
    sets = shelf.sets
    if "base" in found:
        beside = sets.get(told(Path(found["base"].name).stem)[0], {})
    elif sets:
        name = "".join(words(thing.name if thing is not None else ""))
        near = [k for k in sets if k and name and (k == name or k.endswith(name) or name.endswith(k))]
        beside = sets[max(near, key=len)] if near else next(iter(sets.values())) if alone and len(sets) == 1 else {}
    pictures = {use: (s.picture, s.name) for use, s in found.items()}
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
                p = shelf.find([path])
                if p is None:
                    raise ValueError(f"No picture at {path}")
                pictures[use] = (p, told(p.stem)[2] if use == "packed" else p.name)
    # What the user set, as a picture or a number, is not missed any more.
    numbers = {"base": "color", "rough": "roughness", "gloss": "roughness", "metal": "metallic", "opacity": "see_through", "glow": "glows"}
    here = {*pictures, *({"rough", "gloss"} if {"rough", "gloss", "packed"} & {*pictures} else ()), *({"metal", "ao"} if "packed" in pictures else ())}
    lost = [(use, m) for use, m in missing if use not in here and numbers.get(use) not in own]
    # Numbers. A picture takes the place of the colour it is linked to.
    get = (lambda *names, other=None: number(thing, *names, other=other)) if thing is not None else (lambda *names, other=None: other)
    pbr = get("basecolor", "metalness", "metallic", "roughness", "baseweight") is not None
    color = get("basecolor", "color", other=None) if pbr else None
    if color is None or len(color) < 3:
        color = list(thing.three("DiffuseColor", (.8, .8, .8))*thing.real("DiffuseFactor", 1)) if thing is not None else [.72]*3
    color = np.asarray(color[:3], float)
    if not blender and not pbr:
        color = straight(color)
    opacity = 1.
    if (v := get("opacity")) is not None:
        opacity = v[0]
    elif thing is not None:
        opacity = 1-thing.real("TransparencyFactor", 0)*float(np.mean(thing.three("TransparentColor", (1, 1, 1) if "TransparencyFactor" in thing.own else (0, 0, 0))))
    opacity = 1. if not .004 < opacity < 1 else opacity
    rough = get("roughness", "specularroughness")
    if rough is None:
        shine = get("shininessexponent", "shininess")
        if shine is None:
            rough = .65
        else:
            rough = 1-np.sqrt(np.clip(shine[0], 0, 100))/10 if blender else np.sqrt(2/(max(shine[0], 0)+2))
    else:
        rough = rough[0]
    metal = get("metalness", "metallic")
    metal = metal[0] if metal is not None else thing.real("ReflectionFactor", 0) if blender and thing is not None else 0.
    glow = thing.three("EmissiveColor")*thing.real("EmissiveFactor", 1) if thing is not None else np.zeros(3)
    if pbr and (e := get("emissioncolor", "emissivecolor", "emissive", "emitcolor")) is not None and len(e) >= 3:
        glow = np.array(e[:3])*(get("emission", "emissionweight", "emissiveintensity", other=[1.])[0])
    if "glow" in pictures:
        k = thing.real("EmissiveFactor", 1) if thing is not None else 1.
        glow = np.full(3, k if k > 0 else 1.)
    if isinstance(own.get("color"), str):
        h = own["color"].lstrip("#")
        color = straight([int(h[k:k+2], 16)/255 for k in (0, 2, 4)])
    tinted = isinstance(own.get("color"), str)
    rough, metal, opacity = (float(own.get(k, v)) for k, v in (("roughness", rough), ("metallic", metal), ("see_through", 1-opacity)))
    opacity = 1-opacity
    if "glows" in own:
        glow = np.full(3, float(own["glows"])) if "glow" in pictures or not glow.any() else glow/glow.max()*float(own["glows"])
    s = found.get("base") or next(iter(found.values()), None)
    return dict(pictures=pictures, lost=lost, color=[1., 1., 1.] if "base" in pictures and not tinted else color.tolist(), opacity=opacity, rough=float(np.clip(rough, .03, 1)), metal=float(np.clip(metal, 0, 1)),
                glow=[float(v) for v in glow], sheet=s.sheet if s else "", scale=s.scale if s else (np.ones(2), np.zeros(2)), notes=notes, set={k: own[k] for k in ("roughness", "metallic") if k in own},
                flip=own.get("normals"), linked=len(found))


def pack(q, tile=None):
    """The four pictures the GPU reads: colour with opacity, finish (roughness, metal, shade), normals and glow."""
    notes = q["notes"]

    def load(use):
        if use not in q["pictures"]:
            return None
        source, name = q["pictures"][use]
        if tile is not None and isinstance(source, Path):
            source = tiles(source).get(tile, source)
        return pixels(source, notes, name)

    with ThreadPoolExecutor(8) as pool:
        got = dict(zip(ROLES, pool.map(load, ROLES)))
    base, opacity = got["base"], got["opacity"]
    alpha = None
    if opacity is not None:
        whole = opacity.shape[-1] == 4 and opacity[..., 3].min() < 250
        alpha = opacity[..., 3] if whole else grey(opacity)
        if not whole and re.search(r"transparen", q["pictures"]["opacity"][1], re.I):
            alpha = 255-alpha
    elif base is not None and base.shape[-1] == 4:
        a = base[..., 3]
        # Many files leave out that a picture of leaves or hair has holes. Some hide other data there.
        if ((a < 13) | (a > 242)).mean() > .85 and .01 < (a < 13).mean() < .995:
            alpha = a
    if alpha is not None and alpha.min() > 250:
        alpha = None
    if base is not None:
        base = np.repeat(base, 3, -1) if base.shape[-1] == 1 else base[..., :3]
    if alpha is not None:
        shape = max(alpha.shape, base.shape[:2]) if base is not None else alpha.shape
        flat = np.full((*shape, 3), 255, "u1") if base is None else sized(base, shape)
        base = bleed(np.dstack((flat, sized(alpha[..., None], shape))))
    veil = 0
    if alpha is not None:
        soft = ((alpha > 13) & (alpha < 242)).sum()/max(1, (alpha > 13).sum())
        veil = 2 if soft > .35 else 1
    if q["opacity"] < 1:
        veil = 2
    # One picture for the finish, with a channel for each part of it.
    parts = {}
    if got["packed"] is not None:
        a = got["packed"]
        for k, c in enumerate(CHANNELS.get(q["pictures"]["packed"][1], "arm")):
            if c != "-" and k < a.shape[-1]:
                parts[c] = a[..., k]
    for use, c in (("rough", "r"), ("gloss", "g"), ("metal", "m"), ("ao", "a")):
        if got[use] is not None:
            parts[c] = grey(got[use])
    if "g" in parts:
        g = 255-parts.pop("g")
        parts.setdefault("r", g)
    if "roughness" in q["set"]:
        parts.pop("r", None)
    if "metallic" in q["set"]:
        parts.pop("m", None)
    finish = None
    if parts:
        shape = max(p.shape for p in parts.values())
        finish = np.stack([sized(parts[c][..., None], shape)[..., 0] if c in parts else np.full(shape, 255, "u1") for c in "rma"], -1)
    normal, flip = got["normal"], False
    if normal is not None and normal.shape[-1] == 1:           # a height map
        h = normal[..., 0].astype("f4")/255
        dx, dy = np.gradient(h, axis=1)*h.shape[1]*.01, -np.gradient(h, axis=0)*h.shape[0]*.01
        n = np.dstack((-dx, -dy, np.ones_like(h)))
        normal = ((n/np.linalg.norm(n, axis=-1, keepdims=True)*.5+.5)*255+.5).astype("u1")
    elif normal is not None:
        normal = normal[..., :3]
        if np.abs(normal[..., 2].mean()-normal[..., 0].mean()) < 6:          # grey in three channels is a height map too
            q["pictures"]["normal"], got["normal"] = q["pictures"]["normal"], None
            return pack(dict(q, pictures={**q["pictures"], "normal": (Image_bytes(normal), q["pictures"]["normal"][1])}), tile)
        flip = q["flip"] == "directx" if q["flip"] else upside(normal)
    glow = got["glow"]
    if glow is not None:
        glow = np.repeat(glow, 3, -1) if glow.shape[-1] == 1 else glow[..., :3]
        if glow.max() < 4:
            glow = None
            q = dict(q, glow=[0., 0., 0.])
    numbers = [*q["color"], q["opacity"],
               1. if "r" in parts else q["rough"], 1. if "m" in parts else q["metal"], 1. if "a" in parts else 0., -1. if flip else 1.,
               *q["glow"], float(veil), 0., 0., 0., 0.]
    return [base, finish, normal, glow], numbers


def Image_bytes(a):
    out = BytesIO()
    Image.fromarray(grey(a)).save(out, "PNG", compress_level=1)
    return out.getvalue()


def tiles(path):
    """The files of a picture that is spread over numbered squares, 1001 and up."""
    m = re.search(r"(?<!\d)(1\d\d\d)(?!\d)", path.stem)
    if not m:
        return {}
    pattern = re.compile(re.escape(path.name[:m.start()])+r"(1\d\d\d)"+re.escape(path.name[m.end():])+"$", re.I)
    try:
        return {int(f[1]): p for p in path.parent.iterdir() if (f := pattern.match(p.name))}
    except OSError:
        return {}


class Paint:
    """What covers a solid: up to four pictures, 16 numbers, and how light passes through it
    (0 not at all, 1 through holes, 2 like glass or gauze)."""

    def __init__(self, pictures, numbers):
        self.pictures, self.numbers, self.veil = pictures, np.asarray(numbers, "f4"), int(numbers[11])


def store(here, k, pictures, numbers):
    """Write the packed pictures of one paint. Returns what brings them back."""
    names = []
    for word, a in zip(("base", "finish", "normal", "glow"), pictures):
        if a is None:
            names.append(None)
            continue
        names.append(f"paint-{k}-{word}.png")
        Image.fromarray(a).save(here/names[-1], compress_level=1)
    return dict(pictures=names, numbers=[round(float(v), 6) for v in numbers])


def restore(here, saved):
    """All paints of a model, read at once."""
    jobs = [(i, j, n) for i, s in enumerate(saved) for j, n in enumerate(s["pictures"]) if n]

    def one(job):
        with Image.open(here/job[2]) as im:
            return np.asarray(im.convert("RGBA"))

    with ThreadPoolExecutor(8) as pool:
        read = list(pool.map(one, jobs))
    while sum(a.nbytes for a in read) > ROOM:
        big = max(a.size for a in read)
        read = [np.asarray(Image.fromarray(a).reduce(2)) if a.size == big else a for a in read]
    table = [[None]*4 for _ in saved]
    for (i, j, _), a in zip(jobs, read):
        table[i][j] = a
    return [Paint(p, s["numbers"]) for p, s in zip(table, saved)]
