"""Bring in a model made somewhere else, look at it, and keep it by name.

`./run.sh agent bring robot.glb` reads the file once, finds its pictures, stands it
on the floor and draws a sheet of it from four sides and in each of its clips.
What it made lives in takes/models/NAME and opens in a moment after that.

Modified 2026-12-31 by qxp1X, unofficial Linux work: limbs for models without bones, limits for copies, damaged points and import numbers
above embwl0x's.
"""
from contextlib import suppress
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import warnings

import numpy as np
from PIL import Image, ImageDraw
from ashen_core import Renderer

from . import limbs, model as model_, paint
from .cloth import LIBRARY
from .flatten import LIMIT
from .found import Broken, beside
from .once import bytes_of, limit, reads
from .render import ROOT, TAKES
from .schema import Problem
from .shared import NEW, alone, font, local, put, said, slug

LOCAL_IMPORT = getattr(Renderer, "supports_models", False)
# A small file can ask for millions of copies. Where each is made into triangles they stop at what a scene can have of those.
# A copy of a dozen triangles takes about 9 KB to draw, so this many need less memory than that many triangles do.
COPIES = (LIMIT, 1 << 18) if LOCAL_IMPORT else None
HOME = TAKES/"models"
NAME = r"^[a-z0-9][a-z0-9_-]{0,39}$"
KINDS = tuple(model_.READERS)                       # how the files end that Ashen reads
FORMAT = 2                                          # goes up when what is kept changes
KNOBS = {"turn", "height", "materials", "pictures", "vertex_colors", "keep_origin", "without_pictures", "kind", "joints"}
INK = ("#ff5a5f", "#ffd166", "#4dd599", "#4cc9f0", "#c77dff", "#ff9f1c", "#a0e426", "#ff70a6", "#72ddf7", "#f4f1de")
LOOKS = {*paint.ROLES, "color", "roughness", "metallic", "see_through", "glows", "normals"}
HERE, INSIDE = f"{ROOT}{os.sep}", "ashen:/"            # how a path in this copy of Ashen begins, and how it is kept, so the copy can be moved
OURS = re.compile(r"(arrays|paint-\d+-(base|finish|normal|glow|ao))(-[0-9a-f]{12})?\.(npz|png)|sheet\.png")          # what Ashen keeps with a model, which is nothing it was made with
_open = {}


def folder(name):
    if not isinstance(name, str) or not re.fullmatch(NAME, name):
        raise Problem("model", "Name models with small letters, numbers, - and _")
    if not (local(HOME/name)/"model.json").is_file():
        raise Problem("model", f"No model called {name}. Bring one in with ./run.sh agent bring FILE.glb. Here now: "+(", ".join(names()) or "none"))
    return HOME/name


def moved(what, old, new):
    """The same data with every path that begins with `old` beginning with `new`."""
    if isinstance(what, str):
        return new+what[len(old):] if what.startswith(old) else what
    if isinstance(what, dict):
        return {moved(k, old, new): moved(v, old, new) for k, v in what.items()}
    return [moved(v, old, new) for v in what] if isinstance(what, list) else what


def kept(name):
    """What is kept of a model, with its paths as they are now."""
    saved = said(HOME/name/"model.json")
    return {**saved, **{k: moved(saved[k], INSIDE, HERE) for k in ("source", "own")}}


def names():
    return sorted(p.parent.name for p in HOME.glob("*/model.json") if p.parent.name[0] != ".")


def cleared():
    """Throw away what a run left that was ended while it took a model in. Only for who has HOME alone."""
    for left in HOME.glob(NEW+"[0-9a-f]"*12):
        shutil.rmtree(left, ignore_errors=True)


def placed(fresh, name):
    """Put a model that was just read where it is kept. Its files have names nobody had before, and model.json, which says
    them, changes in one go. So the model is there all the time, and what somebody else laid beside it stays."""
    here = local(HOME/name)
    if not here.exists():
        os.replace(fresh, here)
        return
    old, mark = kept(name), (here/"model.json").stat().st_mtime_ns
    for p in sorted(fresh.iterdir(), key=lambda p: p.name == "model.json"):
        os.replace(p, here/p.name)
    for p in {here/n for n in (old.get("arrays", "arrays.npz"), *(n for one in old["paints"] for n in one["pictures"])) if n and OURS.fullmatch(n)}:
        with suppress(FileNotFoundError):
            if p.lstat().st_mtime_ns <= mark:            # what is newer than its model.json was changed by somebody since
                p.unlink()


def stamp(p):
    """How a file is now, None when there is none. Opens it, as a film notes what Python opens,
    to draw a shot again when it changes. What is no file, such as a pipe, is not waited for."""
    try:
        with open(p, "rb", opener=lambda q, how: os.open(q, how | os.O_NONBLOCK)) as file:
            s = os.fstat(file.fileno())
    except (OSError, ValueError):
        return None
    return [s.st_size, s.st_mtime_ns] if stat.S_ISREG(s.st_mode) else None


def same(source, more=False):
    """Whether a file and all that lay beside it are as they were when it was read. There may be `more` beside it now."""
    return all([stamp(p) == m for p, m in {source["path"]: source["mark"], **source.get("beside", {})}.items() if m or not more])


@lru_cache(32)
def contents(path, changed):
    """A replacement can keep both size and modification time. Check once per change."""
    with path.open("rb") as file: return file_digest(file, "sha256").hexdigest()


def reader(path):
    """What reads a file. Goes up when it learns something, so the next use of a model reads its file again.
    The two renderers keep materials in their own ways, so each has its own number."""
    end = Path(path).suffix.lower()
    if end in (".gltf", ".glb"): return 19 if LOCAL_IMPORT else 20
    return 5 if end == ".fbx" else 4


def near(path, own):
    """The pictures that lie where those of a file are looked for."""
    folder = own.get("pictures")
    names = paint.Shelf(Path(path), folder and Path(folder).expanduser().resolve()).names.values()
    return sha256("\n".join(sorted(str(p) for p in names if not OURS.fullmatch(p.name))).encode()).hexdigest()


def turned_up(saved):
    """Whether pictures have come since a file was read that missed some."""
    source = saved["source"]
    return bool(saved["meta"]["lost"]) and Path(source["path"]).is_file() and (
        any([m is None and stamp(p) for p, m in source.get("beside", {}).items()]) or source.get("near") != near(source["path"], saved["own"]))


def current(saved):
    """Whether what is kept is what reading the file would give now."""
    source = saved["source"]
    return saved["format"] == FORMAT and source.get("reader", 1) == reader(source["path"]) and not turned_up(saved)


def stale(saved):
    """Whether to read a file again by itself: this Ashen would make more of it, and it is still the file that was brought in."""
    source = saved["source"]
    # Older OBJ saves cannot tell whether their material library is still there. Wait for an explicit import.
    if Path(source["path"]).suffix.lower() == ".obj" and source.get("reader", 1) < 2: return False
    return not current(saved) and same(source, more=True)


@reads
def load(name):
    """A model by its name, or by the path of its file."""
    if not LIBRARY.exists() and not LOCAL_IMPORT:
        raise RuntimeError("Models from other programs need the Mac renderer. Run ./run.sh setup on an Apple Silicon Mac")
    if str(name).lower().endswith(KINDS):
        name = take_in(Path(name).expanduser(), automatic=True)[0]
    with alone(HOME):                                    # the helpers of a film all come for a changed model at once
        here = folder(name)
        mark = (here/"model.json").stat().st_mtime_ns
        cached = _open.pop(name, None)
        if cached and cached[0] == mark and not (cached[2] and stale(cached[2])):
            _open[name] = cached
            return cached[1]
        saved = kept(name)
        again = stale(saved)
        if again:
            try:
                _, saved = take_in(saved["source"]["path"], name=name, automatic=True)
                again = not current(saved)
            except (Problem, OSError):                   # what is kept still plays, and is not tried again in this run
                pass
            mark = (here/"model.json").stat().st_mtime_ns
        with np.load(here/saved.get("arrays", "arrays.npz"), allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        paints = paint.restore(here, saved["paints"], share=LOCAL_IMPORT)
        made = model_.Model(saved["meta"], arrays, paints, saved["place"])
        made.report = saved["report"]
        entry = mark, made, None if again else saved
        size, budget = bytes_of(entry), limit()//4
        if size <= budget:
            room = budget-size-sum(q[3] for q in _open.values())
            while room < 0: room += _open.pop(next(iter(_open)))[3]
            _open[name] = *entry, size
        return made


def checked(own):
    """What the user may set, looked over before any work is done."""
    if extra := set(own)-KNOBS:
        raise Problem("set."+sorted(extra)[0], "Unknown setting. Use "+", ".join(sorted(KNOBS)))
    angles = own.get("turn", [0, 0, 0])
    if not isinstance(angles, list) or len(angles) != 3 or not all(isinstance(v, (int, float)) and abs(v) <= 360 for v in angles):
        raise Problem("set.turn", "Give three angles in degrees, such as [90, 0, 0]")
    if own.get("kind", "person") not in limbs.KINDS:
        raise Problem("set.kind", "Choose person or animal for a model that is to move by itself, or null")
    if "joints" in own and "kind" not in own:
        raise Problem("set.joints", "Say with kind what it is as well, person or animal")
    if not isinstance(own.get("joints", {}), dict):
        raise Problem("set.joints", "Give points for each limb by its name, such as {\"left_arm\": [[0.18, 0, 1.4], [0.3, 0, 1.15], [0.35, 0, 0.9]]}")
    limbs.given(own.get("joints", {}))
    if not isinstance(own.get("height", 1), (int, float)) or not .001 <= own.get("height", 1) <= 10000:
        raise Problem("set.height", "Give a height in metres from 0.001 to 10000")
    if "pictures" in own and not (isinstance(own["pictures"], str) and Path(own["pictures"]).expanduser().is_dir()):
        raise Problem("set.pictures", "Give the path of the folder the pictures are in")
    for name, looks in own.get("materials", {}).items():
        if not isinstance(looks, dict) or (extra := set(looks)-LOOKS):
            raise Problem(f"set.materials.{name}", "Use "+", ".join(sorted(LOOKS)))
        for k in ("roughness", "metallic", "see_through"):
            if k in looks and not (isinstance(looks[k], (int, float)) and 0 <= looks[k] <= 1):
                raise Problem(f"set.materials.{name}.{k}", "Give a number from 0 to 1")
        if "glows" in looks and not (isinstance(looks["glows"], (int, float)) and 0 <= looks["glows"] <= 100):
            raise Problem(f"set.materials.{name}.glows", "Give a number from 0 to 100")
        if "color" in looks and not re.fullmatch("#[0-9a-fA-F]{6}", str(looks["color"])):
            raise Problem(f"set.materials.{name}.color", "Give a colour such as #7a8f5a")
        if looks.get("normals", "opengl") not in ("opengl", "directx"):
            raise Problem(f"set.materials.{name}.normals", "Choose opengl or directx")
    return own


def stand(made, own):
    """Turn, size and place a model so it stands on the floor over the origin."""
    place = np.eye(4)
    place[:3, :3] = model_.turn(np.array([own.get("turn", [0, 0, 0])], float), "XYZ")[0]
    low, high = made.extremes(place[:3, :3])
    tall = high[2]-low[2]
    if "height" in own and tall > 1e-9:
        scale = own["height"]/tall
        place[:3] *= scale
        low *= scale
        high *= scale
    size = high-low
    moved = np.zeros(3)
    if not own.get("keep_origin"):
        # A model far from its own origin would swing round nothing. One close to it keeps it.
        for k in (0, 1):
            if low[k] > 0 or high[k] < 0:
                moved[k] = -(low[k]+high[k])/2
        if abs(low[2]) > .03*max(size[2], .2*size.max()):
            moved[2] = -low[2]
    place[:3, 3] = moved
    return place, size


def take_in(path, change=None, height=None, name=None, patience=600, *, automatic=False):
    """Read a file, or read it again when it or its settings changed. Returns its name and what was kept."""
    with alone(HOME, patience):
        local(HOME/"any")
        cleared()
        try:
            return taken_in(path, change, height, name, automatic)
        finally:
            cleared()


def taken_in(path, change, height, name, automatic):
    path = Path(path)
    if not path.is_file():
        raise Problem("model", f"No file at {path}")
    path = path.resolve()
    mark, named = stamp(path), name is not None
    if name is None:
        base = slug(path.stem, "model", 36)
        name, n = base, 1
        while (HOME/name).exists() and not ((HOME/name/"model.json").is_file() and kept(name)["source"]["path"] == str(path)):
            n += 1
            name = f"{base}-{n}"
    here = local(HOME/name)
    saved = kept(name) if (here/"model.json").is_file() else None
    own = dict(saved["own"]) if saved else {}
    for k, v in (change or {}).items():
        if k == "materials" and isinstance(v, dict):
            looks = {n: dict(q) for n, q in own.get("materials", {}).items()}
            for n, q in v.items():
                if q is None:
                    looks.pop(n, None)
                elif isinstance(q, dict):
                    looks[n] = {**looks.get(n, {}), **q}
                else:
                    raise Problem(f"set.materials.{n}", "Give an object, such as {\"base\": \"skin.png\"}")
            own["materials"] = looks
        elif k == "joints" and isinstance(v, dict):
            mine = {n: q for n, q in {**own.get("joints", {}), **v}.items() if q is not None}
            own.pop(k, None)
            own.update({k: mine} if mine else {})
        elif v is None:
            own.pop(k, None)
        else:
            own[k] = v
    if height:
        own["height"] = height
    checked(own)
    changed = path.stat().st_ctime_ns
    source = saved and saved["source"]
    unchanged = saved and source["path"] == str(path) and saved["own"] == own and same(source)
    if unchanged and (automatic or saved.get("measured")) and current(saved) and not change:
        if source.get("changed") == changed or contents(path, changed) == source.get("sha256"): return name, saved
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if automatic and saved and digest != source.get("sha256") and (named or not current(saved)):
        note = f"The source of {name} no longer matches its saved hash. Keeping the saved model. Bring the file again to replace it."
        if change or height: raise Problem("model", note)
        warnings.warn(note)
        saved["meta"]["notes"].insert(0, note)
        return name, saved
    try:
        beside.asked.clear()
        # Only a change of reader may leave the old measure in place.
        keep = automatic and unchanged and source.get("reader", 1) != reader(path) and source.get("sha256") == digest
        options = {**own, "pictures": Path(own["pictures"]).expanduser().resolve()} if "pictures" in own else own
        meta, arrays, paints = model_.read(data, path, options, map_transforms=LOCAL_IMPORT, most=COPIES)
        plain = model_.Model(meta, {k: v.copy() for k, v in arrays.items()}, [None]*len(paints))
        if own.get("kind") and (plain.bones or plain.clips):
            raise Problem("kind", f"This model has {'bones' if plain.bones else 'clips'} of its own, so Ashen leaves it as it is. "+("Play its clips" if plain.clips else "Turn its bones")+(" with clip" if plain.clips else " with pose")+(", and turn its bones with pose" if plain.clips and plain.bones else ""))
        if keep:
            place, size = saved["place"], saved["report"]["size_m"]
        else:
            place, size = limbs.placed(plain, own, stand) if own.get("kind") else stand(plain, own)
            if not np.isfinite(size).all():
                raise Broken("The file is damaged: a point is nowhere")
            if size.max() == 0:
                raise Broken("There is no surface to see in this file: it has no size")
            place, size = place.tolist(), [round(float(v), 4) for v in size]
        if own.get("kind"):
            meta, arrays = limbs.strung(meta, arrays, np.array(place, float), own)
        token = os.urandom(6).hex()
        fresh = HOME/f"{NEW}{token}"
        fresh.mkdir(parents=True)
        shared = {} if LOCAL_IMPORT and len(paints) > 1 else None
        packed = []
        for k, (q, tile) in enumerate(paints):
            mask = q["clear"] == "holes"
            maps, numbers = paint.pack(q, tile, raw_mask=mask, raw_blend=q["clear"] == "blend", independent_ao=LOCAL_IMPORT)
            if mask and not LOCAL_IMPORT and maps[0] is not None and maps[0].shape[2] == 4:
                maps[0] = paint.bleed(maps[0])                   # the Mac mixes colors across the edge of a hole
            saved_paint = paint.store(fresh, k, maps, numbers, shared=shared, samplers=q.get("samplers"))
            if q.get("transforms"):
                uses = ("base", "packed" if "packed" in q["pictures"] else "ao", "normal", "glow")
                # One texture can still need two lookups for its finish and occlusion.
                if "packed" in q["pictures"] and "ao" in q["pictures"] and (
                        q["sheets"].get("packed") != q["sheets"].get("ao") or
                        q["transforms"].get("packed") != q["transforms"].get("ao")):
                    uses += ("ao",)
                saved_paint["uv_rows"] = [row for use in uses for row in q["transforms"].get(use, paint.IDENTITY_UV)]
            if mask:
                # Test after texture filtering and vertex alpha interpolation.
                saved_paint["cutoff"] = max(0., q["cutoff"])
                saved_paint["numbers"][3] = numbers[3]
            packed.append(saved_paint)
    except Broken as e:
        raise Problem("model", str(e)) from None
    except ValueError as e:
        raise Problem("set", str(e)) from None
    for (q, _), one in zip(paints, packed):
        if q.get("unlit"):
            one["unlit"] = True
        meta["notes"] += [n for n in dict.fromkeys(f"{q['name']}: {n}" for n in q["notes"]) if n not in meta["notes"]]
    np.savez(fresh/"arrays.npz", **arrays)
    new = {p.name: f"{p.stem}-{token}{p.suffix}" for p in fresh.iterdir()}
    for was, now in new.items():
        os.replace(fresh/was, fresh/now)
    for one in packed:
        one["pictures"] = [n and new[n] for n in one["pictures"]]
    asked = beside.asked | {source for q, _ in paints for source, _ in q["pictures"].values() if isinstance(source, Path)}
    pictures = {}
    for q, _ in paints:
        pictures[q["name"]] = {use: name_ if use != "packed" else f"{source.name if isinstance(source, Path) else name_}" for use, (source, name_) in q["pictures"].items()}
    report = dict(size_m=size, polygons=meta["polygons"], triangles=plain.triangles, parts=len(plain.parts), pictures=pictures)
    saved = dict(format=FORMAT, source=dict(path=str(path), reader=reader(path), mark=mark, changed=changed, beside={str(p): stamp(p) for p in sorted(asked)}, near=near(path, own), sha256=digest), own=own, meta=meta, arrays=new["arrays.npz"], paints=packed, place=place, measured=not keep, report=report)
    (fresh/"model.json").write_text(json.dumps({**saved, **{k: moved(saved[k], HERE, INSIDE) for k in ("source", "own")}}))
    placed(fresh, name)
    return name, saved


def bounds(made, clip=None, times=(0,)):
    ends = []
    for t in times:
        p = made.points(t, clip, max(20000, 24*len(made.parts)))      # some of every part, also where there are thousands
        if not np.isfinite(p).all():
            raise Problem("model", "The file is damaged: a point is nowhere"+(f" in the clip {clip}" if clip not in (None, "none") else ""))
        ends += p.min(0), p.max(0)
    return np.min(ends, 0), np.max(ends, 0)


def rests(clip):
    """Seconds a clip stands still before the first of its numbers changes. A jump is seen from half a second before."""
    i = np.setdiff1d(np.arange(len(clip.t)-1), clip.start[1:]-1)
    a, b, t, then, how = clip.v[i], clip.v[i+1], clip.t[i], clip.t[i+1], clip.mode[i]
    swing = (how == 2)*np.abs(clip.slopes[i]).max(1, initial=0)*(then-t)               # a curve can leave and come back between two equal keys
    first = np.where(how == 0, np.maximum(t, then-.5), t-.5*(how == 3))[np.maximum(np.abs(b-a), swing) > 1e-5*np.maximum(1, np.abs(a))]
    return max(0., float(first.min())-clip.begin) if len(first) else 0.


def stage(name, box, looks, aspect="wide", duration=4.):
    """A plain set as an ordinary scene, with the camera where everything in `box` fits."""
    low, high = (np.asarray(v, float) for v in box)
    centre, size = (low+high)/2, np.maximum(high-low, 1e-4)
    around, tall = np.hypot(size[0], size[1]), size[2]
    # Something flat is seen from higher up, someone standing from the height of the waist.
    lift = np.radians(9+24*max(0, 1-1.6*tall/around))
    ratio = {"wide": 16/9, "square": 1, "portrait": 9/16}[aspect]
    need = max(tall*np.cos(lift)+around*np.sin(lift), around*.94/ratio)*1.08
    far = float(need/2/np.tan(np.radians(12))+around/2)
    eye = centre+[0, -far*np.cos(lift), far*np.sin(lift)]
    if not np.abs(eye).max() < 10000:
        raise Problem("height", f"{name} needs {size.max():,.0f} m of room, more than a scene has. Give its height in metres, such as 1.8")
    rnd = lambda v: round(float(v), 5)
    reach = max(far, around)*6
    ground = min(500, max(.001, rnd(reach)))               # a box reaches this far to each side, and a group of one further
    thick = min(500, max(.001, rnd(reach*.01)))
    floor = {"shape": "box", "material": "floor", "casts_shadow": False, "scale": [ground, ground, thick]}
    if reach > 500:
        floor = {"objects": {"floor": floor}, "scale": [rnd(reach/500), rnd(reach/500), 1]}
    return {"version": "1", "duration": duration, "aspect": aspect,
            "camera": {"eye": [rnd(v) for v in eye], "target": [rnd(v) for v in centre], "fov": 24},
            "light": {"direction": [-.5, -.7, .8], "power": 1.7, "ambient": .5, "fog": 0},
            "materials": {"floor": {"color": "#8f9c98", "roughness": .9}},
            "objects": {"ground": {**floor, "position": [rnd(centre[0]), rnd(centre[1]), rnd(min(low[2], 0)-thick-.002*size.max())]},
                        "model": {"shape": "model", "model": name, "material": "floor", **looks}}}


def drawn(name, made):
    """Four sides and up to eight clips, drawn by the engine itself."""
    from .render import glimpses
    from .scene import Shot
    low, high = bounds(made, "none")
    tiles = []
    for angle, word in ((0, "front"), (45, "turned"), (90, "side"), (180, "back")):
        a = np.radians(angle)
        q = made.points(0, "none", 20000) @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
        tiles.append((word, (q.min(0), q.max(0)), {"rotation": [0, 0, angle], "clip": "none"}))
    for c in made.clips[:8]:
        at = round(.6*rests(c)+.4*c.length, 4)
        tiles.append((f"{c.name}  {c.length:.1f} s", bounds(made, c.name, (at,)), {"clip": [{"clip": c.name, "start": at}]}))
    if made.frame is not None:                         # it has no clips, but moves by itself
        tiles[:0] = [(word, *seat, {"rotation": [0, 0, angle], "clip": "none"}) for word, angle, *seat in (("joints", 0, tiles[0][1]), ("joints from the side", 90, tiles[2][1]))]
        for move in moves(made):
            tiles.append((move, moving(made, move, (.42,)), {"do": move}))
    pictures = []
    for (word, box, looks), im in zip(tiles, glimpses((Shot(stage(name, box, looks, "square")), dict(size="hd")) for _, box, looks in tiles)):
        im = im.resize((640, 640), Image.LANCZOS)
        if word.startswith("joints"):
            im = charted(im, made, box, looks["rotation"][2])
        ImageDraw.Draw(im).text((320, 626), word if len(word) < 44 else word[:42]+"…", font=font(24, word), fill="white", stroke_width=3, stroke_fill="black", anchor="mb")
        pictures.append(im)
    page = Image.new("RGB", (2560, 640*((len(pictures)+3)//4)), "#8f9c98")
    page.info["cells"] = [(k%4*640,k//4*640,640,640,word) for k,(word,_,_) in enumerate(tiles)]
    for k, im in enumerate(pictures):
        page.paste(im, (k%4*640, k//4*640))
    return page


def moves(made):
    """What to show of what it can do."""
    return [m for m in ("walk", "wave", "dance", "cheer", "look", "hop", "sway") if m in made.frame.mover.can()][:4]


def moving(made, move, times):
    """The room a model takes in a move."""
    ends = []
    for t in times:
        parts, _ = made.at(t, do=move)
        p = np.concatenate([m.positions for _, m, _ in parts])
        ends += p.min(0), p.max(0)
    return np.min(ends, 0), np.max(ends, 0)


def charted(im, made, box, angle):
    """The joints on a picture of the model from the front or from its left side, with a ruler in metres."""
    camera, d, a = stage("model", box, {}, "square")["camera"], ImageDraw.Draw(im, "RGBA"), np.radians(angle)
    eye, look = np.array(camera["eye"]), np.array(camera["target"])
    ahead = (look-eye)/np.linalg.norm(look-eye)
    up = np.cross([1., 0, 0], ahead)
    far = im.height/2/np.tan(np.radians(camera["fov"]/2))

    def dot(p):                                        # where a place of the model that faces the front is on the picture
        q = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.asarray(p, float)-eye
        return im.width/2+q[0]*far/(q @ ahead), im.height/2-(q @ up)*far/(q @ ahead)
    low, high = np.array(box, float)
    tall, across = high[2]-low[2], (0, "x") if angle == 0 else (1, "y")
    step = next(s for s in (.001, .002, .005, .01, .02, .05, .1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 1e9) if tall/s <= 11)
    own = made.points(0, "none", 20000)
    for k, (axis, word) in enumerate(((2, "z"), across)):
        for v in np.arange(np.ceil(own[:, axis].min()/step), np.floor(own[:, axis].max()/step)+1)*step:
            p = np.zeros(3)
            p[axis] = v
            x, y = dot(p)
            said = f"{word} {v:.3g}"
            if k == 0:
                d.line([(0, y), (im.width, y)], fill=(255, 255, 255, 50))
                d.text((3, y), said, font=font(14), fill="white", stroke_width=2, stroke_fill="black", anchor="lb")
            else:
                d.line([(x, 0), (x, im.height)], fill=(255, 255, 255, 50))
                d.text((x, 14), said, font=font(14), fill="white", stroke_width=2, stroke_fill="black", anchor="mb")
    for i, l in enumerate(made.frame.limbs if made.frame is not None else ()):
        ink, line = INK[i % len(INK)], [dot(p) for p in l.joints]
        d.line(line, fill=ink, width=4)
        for n, (x, y) in enumerate(line, 1):
            d.ellipse([x-8, y-8, x+8, y+8], fill=ink, outline="black")
            d.text((x, y), str(n), font=font(12), fill="black", anchor="mm")
        if angle == 0 or l.name in ("body", "head", "tail"):
            x, y = line[len(line)//2]
            d.text((x+11, y), l.name, font=font(15, l.name), fill=ink, stroke_width=3, stroke_fill="black", anchor="lm")
    return im


def sheet(name):
    """A model, what is kept of it and the sheet of the two. Another run may change it meanwhile. Then all three are of the new one."""
    while True:
        with alone(HOME):
            made, saved = load(name), kept(name)
            mark = (HOME/name/"model.json").stat().st_mtime_ns
        still = lambda: (folder(name)/"model.json").stat().st_mtime_ns == mark
        try:
            page = drawn(name, made)
        except Problem:
            if still():
                raise
            continue
        with alone(HOME):
            if still():
                put(HOME/name/"sheet.png", page)
                return made, saved, str(HOME/name/"sheet.png")


def unstrung(name, made):
    """A model that has no limbs yet from the front and the side, with a ruler to say where they are."""
    from .render import glimpses
    from .scene import Shot
    out = Image.new("RGB", (1280, 640))
    boxes = []
    for angle in (0, 90):
        a = np.radians(angle)
        q = made.points(0, "none", 20000, np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]))
        boxes.append((q.min(0), q.max(0)))
    for k, (box, angle, im) in enumerate(zip(boxes, (0, 90), glimpses((Shot(stage(name, box, {"rotation": [0, 0, angle], "clip": "none"}, "square")), dict(size="hd")) for box, angle in zip(boxes, (0, 90))))):
        out.paste(charted(im.resize((640, 640), Image.LANCZOS), made, box, angle), (640*k, 0))
    return out


def example(kind, low, high):
    """Points to start from where nobody was found: the usual figure in the room the model takes."""
    tall, mid = high[2]-low[2], (low+high)/2
    if kind == "person":
        lines = {n: q[:, :3]*tall for n, q in limbs.usual("down", "down").items()}
    else:
        size = (high-low)/2
        long = int(size[1] > size[0])
        at = lambda u, v, z: np.array([v, u] if long else [u, v]).tolist()+[z*tall]
        near, side = -.6*size[long], .5*size[1-long]
        lines = {"body": [at(-near, 0, .6), at(0, 0, .6), at(near, 0, .6)], "head": [at(1.2*near, 0, .7), at(1.5*near, 0, .9)],
                 **{f"{s}_{n}leg": [at(u, w*side, z) for z in (.5, .28, .1, .03)] for n, u in (("fore", near), ("hind", -near)) for s, w in (("left", 1), ("right", -1))}}
    return {n: (np.asarray(q)+[mid[0], mid[1], low[2]]).round(3).tolist() for n, q in lines.items()}


def advance(source, change=None, height=None, way="cli", kind=None):
    """Bring in a model file or change one that is here, and say what comes next. The same fields as for a picture.
    `kind` gives limbs to a model that has no bones."""
    if kind:
        change = {**(change or {}), "kind": kind}
    fresh, patience = str(source).lower().endswith(KINDS), 30 if way == "mcp" else 600
    if fresh:
        name, saved = take_in(Path(source).expanduser(), change, height, patience=patience)
    else:
        folder(source)
        name, saved = source, kept(source)
        if change or height:
            if not Path(saved["source"]["path"]).is_file():
                raise Problem("model", "Its file is no longer where it was. Run bring with the path of the file")
            name, saved = take_in(saved["source"]["path"], change, height, name, patience, automatic=True)

    def say(**q):
        if way == "mcp" and not LOCAL_IMPORT:
            return {"tool": "ashen_bring", "arguments": {"model": name, **q}}
        if way == "call" and not LOCAL_IMPORT:
            return {"action": "bring", "model": name, **q}
        return f"./run.sh agent bring {shlex.quote(str(name))}"+"".join(f" --{k} {shlex.quote(v if isinstance(v, str) else json.dumps(v))}" for k, v in q.items())


    made, saved, look = sheet(name)
    meta, report = saved["meta"], saved["report"]
    size = report["size_m"]
    clips = [dict(clip=c.name, seconds=round(c.length, 3), **({"start": round(q, 3)} if (q := rests(c)) > .05 else {})) for c in made.clips]
    from .agent import save
    # A film to start from: it plays its first clip, or turns once so every side is seen.
    clip = made.clips[0].name if made.clips else None
    begins = clips[0].get("start", 0) if clips else 0
    first = {"clip": [{"clip": clip, "start": begins}] if begins else clip} if clips else {}
    seconds = round(min(max(made.clips[0].length-begins, 2), 10), 2) if clips else 6
    if made.frame is not None:
        lead = moves(made)[0]
        first, seconds = {"do": lead}, 4
        film = stage(name, moving(made, lead, np.linspace(0, seconds, 9)), first, duration=seconds)
    elif clips:
        film = stage(name, bounds(made, clip, begins+np.linspace(0, seconds, 9)), first, duration=seconds)
    else:                                              # turning, it sweeps a circle round its origin
        low, high = bounds(made)
        r = float(np.hypot(*np.maximum(abs(low), abs(high))[:2]))
        film = stage(name, ([-r, -r, low[2]], [r, r, high[2]]), first, duration=seconds)
        film["tracks"] = {"objects.model.rotation": [[0, [0, 0, 0]], [seconds, [0, 0, 360]]]}
    scene = save(film)
    follow = ({"tool": "ashen_render", "arguments": {"scene": scene}} if way == "mcp" else {"action": "render", "scene": scene} if way == "call" else f"./run.sh agent render {shlex.quote(str(scene))}")
    answer = dict(model=name, look=look, size_m=size, polygons=report["polygons"], clips=clips, materials=report["pictures"], bones=len(meta["bones"]))
    for k in ("shapes", "cameras", "lights"):
        if meta[k]:
            answer[k] = meta[k][:80]
    if made.meta["notes"]:
        answer["notes"] = made.meta["notes"][:12]
    rig = meta.get("rig")
    if made.frame is not None:
        answer.update(can=made.frame.mover.can(), joints={l.name: l.joints.round(3).tolist() for l in made.frame.limbs}, height_m=round(size[2], 3))
        if rig["unsure"]:
            answer["unsure"] = rig["unsure"]
    lost = [] if saved["own"].get("without_pictures") else meta["lost"]
    use = {"json": {"shape": "model", "model": name, **first, "material": "floor"}, "python": f's.model("{name}"'+(f', clip={first["clip"]!r})' if clips else f', do={first["do"]!r})' if made.frame is not None else ")")}
    if lost:
        many = len(lost) > 1
        missing = [dict(material=m, use=use, picture=p) for m, use, p in lost]
        return dict(step="1 of 2: find its pictures", do=f"The file names {len(lost)} picture{'s' if many else ''} that {'are' if many else 'is'} not beside it: {', '.join(dict.fromkeys(p for _, _, p in lost[:8]))}. Say which folder {'they are' if many else 'it is'} in with `change`. To go on without, run `next`.",
                    change=say(set={"pictures": "FOLDER"}), next=say(set={"without_pictures": True}), ready=False, **answer, missing=missing)
    if rig and made.frame is None:
        put(HOME/name/"sheet.png", unstrung(name, made))
        return dict(step="1 of 2: say where its joints are", do=f"{rig['why']}, so it stands still. Look at the sheet with its ruler in metres. If it lies down, send other angles with `turn`. Otherwise say where each limb runs with `change`: a list of [x, y, z] from the trunk outwards, the body from the hips up. Every limb with leg, arm, head or tail in its name moves as one. The points in `change` are an example. To use it as it is, run `still`.",
                    change=say(set={"joints": example(rig["kind"], *bounds(made))}), turn=say(set={"turn": [90, 0, 0]}), still=say(set={"kind": None, "joints": None}), next=say(set={"joints": example(rig["kind"], *bounds(made))}), ready=False, **answer)
    if made.frame is not None:
        some = "left_arm" if "left_arm" in answer["joints"] else made.frame.limbs[-1].name
        doubt = f" Ashen is not sure about {' and '.join(rig['unsure'])}, so look there first." if rig["unsure"] else ""
        return dict(step="2 of 2: alive", do=f"Look at the sheet: the joints Ashen found with a ruler in metres, the model from four sides and in motion.{doubt} If a joint sits wrong, send the points of its limb with `change`. If it faces away, send `turn`. Otherwise it is done, and `next` films it.",
                    change=say(set={"joints": {some: answer["joints"][some]}}), turn=say(set={"turn": [0, 0, 180]}), size=say(height=1.8), next=follow, ready=True, **answer, scene=scene, use=use)
    limbs_ = ""
    if not clips and not meta["bones"] and min(size) < .7*max(size):     # nobody is as deep as tall
        answer["alive"] = say(kind="person")
        limbs_ = f" Is it a person? Then `alive` gives it limbs to walk with, and for an animal {'--kind' if way == 'cli' else 'kind'} animal does."
    tall = size[2]
    odd = f" It is {tall:.3g} m tall. If that is wrong, send its height in metres with `size`." if not .02 < tall < 60 else ""
    if meta.get("unit") and "height" not in saved["own"]:
        odd = f" This kind of file does not say its unit. Taken as {meta['unit']} it is {round(tall, 4):,g} m tall. If that is wrong, send its height in metres with `size`."
    return dict(step="2 of 2: ready", do="Look at the sheet: the model from four sides"+(" and in its clips" if clips else "")+". If it lies down or faces away, send `change` with other angles. Otherwise it is done, and `next` films it."+odd+limbs_,
                change=say(set={"turn": [0, 0, 180]}), size=say(height=1.8), next=follow, ready=True, **answer, scene=scene, use=use)
