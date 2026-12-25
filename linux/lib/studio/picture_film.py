"""Films from a folder of pictures on Linux: what mac/studio/film.py does with one, and a few things more.

The Mac's film turns each picture into a place that a camera flies through. All of that is embwl0x's and stays as it is.
Here a folder is looked at more closely: links, pictures of another kind and pictures too small to show are left out and
named with the reason. A film keeps up with its folder: what is new there comes in at its place, what is gone goes out, and
everything the user changed or took out stays that way. Shots of the same scene can be told apart by their names.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import json
import os
from pathlib import Path
import re
import unicodedata

from PIL import Image

from .schema import Problem

KINDS = (".png", ".jpg", ".jpeg", ".webp")
OTHERS = (".heic", ".heif", ".avif", ".gif", ".bmp", ".tif", ".tiff", ".svg", ".jxl", ".dng", ".cr2", ".cr3", ".nef", ".arw")
ENTRIES = 20_000  # names in the folder
MOST = 200        # pictures in one film, as many as a film has shots
LEAST = 64        # pixels on the shorter side
NOTE = "pictures.json"  # beside film.json: the folder, and which of its pictures the film knows


def spoken(name):
    """A file name as one line of words that any font and terminal can take."""
    text = os.fsencode(str(name)).decode("utf-8", "replace")
    return " ".join("".join(" " if unicodedata.category(c)[0] == "C" else c for c in text).split())


def in_order(name):
    """2 comes before 10, and before 02 only if nothing else tells them apart."""
    parts = re.split(r"([0-9]+)", unicodedata.normalize("NFC", spoken(name)).casefold())
    return [int(p) if k % 2 else p for k, p in enumerate(parts)], name


def looked_at(folder, usual):
    """The pictures of a folder in order, and the others with the reason. `usual` is the Mac's own choice by the names."""
    from .figures import begun
    folder, names, out, more = Path(folder), [], {}, False
    with os.scandir(folder) as entries:
        for i, entry in enumerate(entries):
            if i >= ENTRIES:
                raise Problem("film", f"{spoken(folder)} holds more than {ENTRIES:,} files. Put the pictures of the film in a folder of their own")
            kind = Path(entry.name).suffix.lower()
            if entry.name.startswith("."):
                continue
            if kind in (*KINDS, *OTHERS) and entry.is_symlink():
                out[entry.name] = "a link. Put the picture itself in the folder"
            elif kind in OTHERS and entry.is_file():
                out[entry.name] = f"a {kind[1:].upper()} file. Save it as PNG, JPEG or WebP"
            elif kind in KINDS and entry.is_file():
                names.append(entry.name)
            else:
                more = True
    if not names:
        if out and not more:
            raise Problem("film", f"There is no picture to use in {spoken(folder)}. "+". ".join(f"{spoken(n)} is {why}" for n, why in list(out.items())[:8]))
        return [], out
    chosen = {p.name for p in usual(folder)[0]}
    for name in names:
        if name not in chosen:
            out[name] = "an overview by its name, or without a number where the others have one"
            continue
        try:  # what cannot be read stops the film later, by its name. It is not left out in silence
            with begun(folder/name, ("PNG", "JPEG", "MPO", "WEBP")) as image:
                if min(image.size) < LEAST:
                    out[name] = "only {} by {} pixels".format(*image.size)
        except Exception:
            pass
    names = sorted((n for n in names if n not in out), key=in_order)
    out.update(dict.fromkeys(names[MOST:], f"one too many. A film takes {MOST} pictures"))
    return [folder/n for n in names[:MOST]], out


def whole(file):
    """Look over a picture before it becomes a place, and say how many dots that place will have.

    A PNG is the only kind with checksums, and decoding skips them: a wrong byte would show as a slightly wrong picture.
    """
    from .figures import WHOLE, begun
    from .places import MOST as LONGEST
    try:
        with begun(file, ("PNG", "JPEG", "MPO", "WEBP")) as image:
            (w, h), png = image.size, image.format == "PNG"
            if png and w*h <= WHOLE:
                image.verify()
            return w*h*min(1, LONGEST/max(w, h))**2
    except Image.DecompressionBombError:  # one that is too large is refused by its size, before it is read
        return 0
    except Exception:
        raise Problem("film", f"{spoken(Path(file).name)} is damaged or not a picture. Put a good copy in its place, or take it out of the folder") from None


def rounds(files, room):
    """The pictures in groups, each as many as this many bytes hold while they become places. One of 1920 by 1080 dots
    takes 1.1 GB, one of 2000 by 2000 2.2 GB. Two that are called alike go one after the other: they may be the same picture
    twice, and then they share a place."""
    groups, taken = [], 0
    for file in files:
        takes = 200_000_000+500*whole(file)
        alike = groups and Path(file).stem.lower() in [Path(p).stem.lower() for p in groups[-1]]
        if not groups or alike or taken+takes > room:
            groups.append([])
            taken = 0
        groups[-1].append(file)
        taken += takes
    return groups


def called(items):
    """The names of the shots as Film gives them, so that no two are the same."""
    names = []
    for i, item in enumerate(items):
        name = item.get("name") or (Path(item["scene"]).stem if isinstance(item.get("scene"), str) else f"shot {i+1}")
        names.append(next(n for n in (name, *(f"{name} {k}" for k in range(2, 999))) if n not in names))
    return names


def extend(film):
    """Add this to the film module."""
    usual, by_name, awake, place, advance = film.pictures_in, film.by_name, film.awake, film.place, film.advance

    def pictures_in(folder):
        found, out = looked_at(folder, usual)
        return found, [f"{spoken(n)} is {out[n]}" for n in sorted(out, key=in_order)]

    def one_each(name, local=True):
        """Two folders of the same name have a film each."""
        home, path = place(name, local), Path(name).expanduser()
        if not (local and path.is_dir() and "/" in name) or (path/"film.json").is_file():
            return home
        folder = path.resolve()
        if home == folder:  # no picture is there any more. Its film still is, and says so
            return next((p.parent for p in sorted(film.FILMS.glob(f"*/{NOTE}")) if noted(film, p.parent).get("folder") == str(folder)), home)
        home = next(p for p in (home, *(home.with_name(f"{home.name[:42]}-{k}") for k in range(2, 9999))) if noted(film, p).get("folder") in (None, str(folder)))
        if any(p.is_symlink() for p in (film.FILMS.parent, film.FILMS, home, home/"film.json", home/NOTE, home/"pieces")):
            raise Problem("film", "A link stands where the film should be")
        return home

    def told_apart(doc, change):
        """Changes by the names that the answers show: the second shot of one scene is "halo 2", and stays it."""
        items = [dict(item) for item in doc.get("shots", [])]
        for item, name in zip(items, called(items)):
            own = item.get("name") or Path(str(item.get("scene"))).stem
            if own != name and re.fullmatch(film.SHOT["properties"]["name"]["pattern"], name):
                item["name"] = name
            if isinstance(item.get("camera"), str) and any(isinstance(q, dict) and isinstance(q.get("camera"), dict) and name.lower().startswith(n.lower()) for n, q in change.items()):
                item["camera"] = {"move": item["camera"]}  # so that its move is not lost under what is added to it
        return by_name(dict(doc, shots=items), change)

    def few_at_once(files):
        from .native import budget
        for some in rounds(files, budget()):
            awake(some)

    def go_on(name, change=None, final=False, near=None, wait=None, stop=False, way="cli"):
        news = {}
        home, folder = _belongs(film, name) if way == "cli" else (None, None)
        if folder and near is None and not stop:
            news = follow(film, home, folder)
        answer = advance(name, change, final, near, wait, stop, way)
        lines = [f"{words}: {', '.join(map(spoken, news[k][:12]))}{' and more' if len(news[k]) > 12 else ''}." for k, words in
                 (("new", "New in the folder and put in by name"), ("gone", "No longer in the folder, so out of the film")) if news.get(k)]
        return dict(answer, do=" ".join([*lines, answer["do"]]), **{k: [spoken(n) for n in v] for k, v in news.items() if v}) if lines else answer

    film.pictures_in, film.by_name, film.awake, film.place, film.advance = pictures_in, told_apart, few_at_once, one_each, go_on


def noted(film, home):
    """What a film knows of the folder it was made from."""
    note = film.read(home/NOTE)
    return note if isinstance(note, dict) else {}


def _belongs(film, name):
    """The folder of a film and the folder of the pictures it was made from, or None for any other film."""
    path = Path(name).expanduser()
    home = film.place(name)
    if path.is_dir() and "/" in name and home != path.resolve():
        return home, path.resolve()
    folder = noted(film, home).get("folder")
    return home, Path(folder) if isinstance(folder, str) and Path(folder).is_dir() else None


def follow(film, home, folder):
    """Bring the list of a film up to its folder. Says what came and went."""
    if (home/NOTE).is_symlink():  # place() looked at the others
        raise Problem("film", "A link stands where the film should be")
    listed, now = home/"film.json", film.pictures_in(folder)[0]
    try:
        doc = json.loads(listed.read_text()) if listed.is_file() else {}
    except ValueError as exc:  # it is never written over
        raise Problem("film", f"{listed} is not JSON: {exc}") from None
    note = noted(film, home)
    known = note.get("pictures") if note.get("folder") == str(folder) else None
    known = set(known) if isinstance(known, list) else {p.name for p in now}
    items = doc.get("shots", []) if isinstance(doc, dict) else []
    news = {"new": [], "gone": []}
    if items:
        film.validated(doc)
        own = lambda item: Path(item["scene"]).name if isinstance(item["scene"], str) and Path(item["scene"]).parent == folder else None
        news["gone"] = list(dict.fromkeys(n for n in map(own, items) if n and not (folder/n).is_file()))
        items = [item for item in items if own(item) not in news["gone"]]
        here = {own(item) for item in items}
        fresh = [p for p in now if p.name not in known and p.name not in here]
        if fresh:
            usual = {item["scene"]: item for item in film.from_pictures(home, now)["shots"]}
            order = [p.name for p in now]
            for p in fresh:
                before = set(order[:order.index(p.name)])
                at = max((i+1 for i, item in enumerate(items) if own(item) in before), default=0)
                if not at and items:  # only the first one opens from black
                    items[0] = {k: v for k, v in items[0].items() if k != "fade"}
                items.insert(at, usual[str(p)])
            news["new"] = [p.name for p in fresh]
        if any(news.values()) and items:
            film.write(listed, film.validated(dict(doc, shots=items)))
        elif news["gone"]:
            raise Problem("film", f"None of the pictures of this film is in {spoken(folder)} any more. Put them back")
    home.mkdir(parents=True, exist_ok=True)
    film.write(home/NOTE, dict(folder=str(folder), pictures=sorted(known | {p.name for p in now})))
    return news
