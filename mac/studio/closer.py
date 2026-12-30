"""A part of a take, drawn again as large as someone wants to see it. The Mac app asks for it when a
person goes closer than the dots of a film. One question a line comes in, one answer a line goes out,
and the scene stays ready in between.

Modified 2026-12-30 by qxp1X, unofficial Linux work: embwl0x's note of a film drawn with even poses.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import select

import numpy as np

from . import bench, live
from .direct import Script
from .hand import both, laid_out, written
from .once import stamp
from .quality import OPTIONS, resolve
from .reel import Home
from .render import Drawing
from .scene import Shot
from .surfaces import Refinement
from .update import changed, use
from .view import Camera

REST = 40                                    # seconds without a question until this ends
LONG = 600                                   # and after a question of somebody who is changing something


@dataclass(frozen=True)
class Part(Camera):
    """The same camera, looking through a part of its picture: left, top, width and height from 0 to 1."""
    box: tuple = (0, 0, 1, 1)
    shape: float = 1.

    def matrix(self, aspect):
        whole = super().matrix(self.shape)
        x, y, w, h = self.box
        whole[0] = (whole[0]-(2*x+w-1)*whole[3])/w
        whole[1] = (whole[1]-(1-2*y-h)*whole[3])/h
        return whole


class Closer(Drawing):
    box, shape, quick = (0, 0, 1, 1), 1., False

    def survey(self, t, lo, hi):
        """Somebody who looks around has no way to learn. A town is cut anew once he stands still far from where it was cut for."""
        if not self.shot.data.get("look"): return super().survey(t, lo, hi)
        self.next_pose = None
        if lenses := self.shot.sites.get("lenses"): self.shot.sites["lenses"] = {**{k: v for k, v in lenses.items() if k != "still"}, **({"still": True} if self.quick else {})}

    def pose_at(self, time):
        if not self.shot.data.get("look"): return super().pose_at(time)
        learned, self.lenses = self.lenses, {}
        try:
            return super().pose_at(time)
        finally:
            self.lenses = learned

    def seen(self, scene, camera):
        return super().seen(scene, Part(**vars(camera), box=self.box, shape=self.shape))


@dataclass(frozen=True)
class Code:
    """A Python shot that somebody asked for: its file and the bytes that were read then. Those are what runs."""
    file: str
    text: bytes
    focus: tuple = None

    def mark(self):
        return sha256(self.text + (repr(self.focus).encode() if self.focus else b"")).hexdigest()[:20]


def ours(*files):
    """Going closer is only looking, so it runs no Python that nobody asked for."""
    out, strange = [], []
    for file in files:
        try: out.append(Code(str(file), live.asked(file)))
        except live.NotAsked as exc: strange += exc.files
    if strange: raise live.NotAsked(dict.fromkeys(strange))
    return out


def data(text):
    """A scene from its file. Whatever else is in there, a word for instance, is none."""
    try: scene = json.loads(text)
    except json.JSONDecodeError: scene = None
    if not isinstance(scene, dict): raise ValueError("This file holds no scene")
    return scene


def made(what):
    """The shot itself, from Python or from the data of a scene."""
    return Script(what.file, text=what.text).in_film(what.focus) if isinstance(what, Code) else Shot(what)


def looked(view):
    """Where somebody stands who looks around by themselves."""
    return dict(eye=tuple(map(float, view["eye"])), target=tuple(map(float, view["target"])), fov=float(view["fov"]))


def told(what):
    """What stands for a shot as it is written now."""
    from .agent import digest
    return what.mark() if isinstance(what, Code) else digest(what)


class NotHere(ValueError):
    """The film shows more than one shot drawn alone at this moment, so its own picture is the right one."""


class Another(ValueError):
    """Changes that were made to one shot cannot go on another."""


def alone(film, k):
    """Whether a frame of a film is one shot and nothing else, without a fade, a blend or a title."""
    piece = next(p for p in film.pieces() if p.start <= k < p.start+p.frames)
    task, i = piece.task, k-piece.start
    return not (task["dim"] or any(l["fade"] for l in task["layers"]) or any(first <= i < last for first, last, _ in (w["show"] for w in task.get("words", ()))))


def source(take, movie, at, *, point=None, receipt=None, local=True, scene=None, shape=None):
    """The shot a take shows at a second: what to draw it from, its second in there, how long it runs, its look, its rate and its shape.
    A movie that lies outside a take comes with its `scene`, and with its receipt or at least its shape."""
    take = Path(take)
    if not scene and (take/"film.json").is_file():
        from .film import Film, plan_key, read, recorded
        doc = data((take/"film.json").read_text())
        scenes = [s["scene"] for s in doc["shots"]]
        code = {str(Path(c.file).resolve()): c for c in ours(*(take/Path(s).expanduser() for s in scenes if isinstance(s, str) and s.lower().endswith(".py")))}
        drawing = read(take/"pieces"/"now.json") if movie is None else {}
        final, done = (drawing["final"], drawing) if drawing else recorded(take, Path(movie))
        with live.looking(): film = Film(take, final=final, local=local, doc=doc, calm=bool(done.get("steady_blend")))
        k = min(film.frames-1, max(0, round(at*film.fps)))
        if point is not None:
            k = min(film.frames-1, int((at+.0005)*film.fps))
            if not done:
                raise NotHere("There is no record of drawing this movie")
            if done.get("film") != plan_key(film):
                raise NotHere("The film has changed since it was drawn")
        shot = [s for s in film.shots if s["start"] <= k < s["start"]+s["frames"]][-1]
        if point is not None:
            point.update(frame=k, at=k/film.fps, shot=shot["name"], shot_at=round((k-shot["start"])/film.fps,6), height=film.high)
            if not drawing and not next(p for p in film.pieces() if p.start <= k < p.start+p.frames).good():
                raise NotHere("The engine or a file used by this shot has changed or is missing")
        if shot["kind"] == "movie":
            raise NotHere("This shot is a movie, so there is nothing to draw again")
        if not alone(film, k):
            raise NotHere("A fade, a blend or a title is on the picture")
        draw, fps = film.draw(shot, film.final), film.fps/shot["speed"]             # frames in a second of the shot
        what = draw["data"] if draw["kind"] != "shot" else code.get(str(Path(draw["file"]).resolve())) or ours(draw["file"])[0]
        if "focus" in draw: what = replace(what, focus=draw["focus"])
        return shot["name"], what, draw["from"]+(k-shot["start"])/fps, draw["from"]+draw.get("seconds", 0), draw["look"], fps, film.wide/film.high
    receipt = receipt or ({} if scene else json.loads((take/"receipt.json").read_text()))
    if "stills" in receipt:
        if point is None and not receipt.get("sheet"):
            raise NotHere("Open a single still to look closer")
        width, height = receipt["plan"]["output"]
    else:
        width, height = (receipt["width"], receipt["height"]) if receipt else (shape or 16/9, 1)
    file = Path(scene) if scene else take/"shot.py"
    python = file.suffix == ".py" and file.is_file()
    if python:
        if not local:
            raise NotHere("Ask about Python shots on the command line")
    return "", ours(file)[0] if python else data((file if scene else take/"scene.json").read_text()), at, at, receipt.get("options", {}), receipt.get("fps", 60), width/height


class Ready:
    """The scene of the last question, with what a hand changed in it, and a renderer for each size it is asked for in."""

    def __init__(self):
        self.key = self.shot = self.sheet = self.moves = self.word = None
        self.draws, self.high, self.owed, self.home = {}, 0, False, Home()

    def close(self):
        for draw in self.draws.values(): draw.__exit__(None, None, None)
        self.__init__()

    def find(self, ask):
        """What the question is about, read from the disk. Nothing of it runs yet. What was made of another shot goes, with
        the modules that lay beside it."""
        self.word = None
        beside = ask.get("scene"), ask.get("receipt")
        receipt = json.loads(Path(beside[1]).read_text()) if all(beside) else None
        name, what, at, until, look, fps, shape = source(ask["take"], ask.get("media"), ask["at"], scene=beside[0], receipt=receipt, shape=ask.get("shape"))
        key = ask["take"], ask.get("media"), *beside, name, told(what)
        word = sha256(json.dumps([str(Path(beside[0] or ask["take"]).resolve()), name, key[-1]]).encode()).hexdigest()[:20]
        if key != self.key or any(stamp(m.__file__) != self.home.files.get(os.path.abspath(m.__file__)) for m in self.home.modules.values()): self.close()
        self.word, self.found = word, (key, name, what, at, until, look, fps, shape)
        if ask.get("hand") and ask.get("shot", word) != word: raise Another("These changes were made to another shot")

    def open(self, ask):
        """The shot this is about, as the hand has it, and the second in it. Only what changed is made again."""
        key, name, what, at, until, look, fps, shape = self.found
        w, h = (max(64, min(4096, int(v)//2*2)) for v in ask.get("size") or (1400, 1400/shape))
        if key != self.key or not ask.get("quick") and h > 1.25*self.high:
            for draw in self.draws.values(): draw.__exit__(None, None, None)
            self.draws, self.key, self.sheet, self.moves, self.owed = {}, None, None, None, False
            self.shot = self.first = made(what)
            self.own, self.high = self.shot.data.get("hand", {}), max(1080, 0 if ask.get("quick") else h)      # as finely as in the film, at any size
            self.look, self.fps, self.shape, self.until, self.name = look, fps, shape, until, name
            self.key, self.hand, self.view = key, {}, None
            self.shot.data["duration"] = max(self.shot.data["duration"], until)
        hand, quick = ask.get("hand") or {}, bool(ask.get("quick"))
        if hand != self.hand or self.owed and not quick: self.lay(hand, quick)
        if (view := ask.get("view")) != self.view: self.turn(view)
        return self.shot, min(at, self.shot.data["duration"]), (w, h)

    def lay(self, hand, quick=False):
        """Lay another table over the shot. The way of the camera is learned again only if the camera is what changed, and
        while a slider still moves that is owed until the full picture."""
        old, self.hand, self.sheet, self.moves = self.hand, None, None, None
        moved = self.owed or old is None or old.get("camera") != hand.get("camera")
        self.owed, moved = moved and quick, moved and not quick
        shot = self.shot
        if isinstance(shot, Script):
            shot.data["hand"] = both(self.own, laid_out(hand))
            kept = {} if moved else {k: v for k, v in shot.sites.items() if k in ("lenses", "passage", "route", "legs", "late")}
            shot.sites.clear()
            shot.sites.update(kept)
            shot.pieces.clear(); shot.airs.clear()
            if moved or self.owed: shot.flights.clear()
        else:
            shot = self.shot = Shot(written(self.first.written, hand)) if hand else self.first
            shot.data["duration"] = max(shot.data["duration"], self.until)
            self.view = None
        for draw in self.draws.values():
            ways = draw.paths, draw.lenses
            draw.show(shot)
            if not moved: draw.paths, draw.lenses = ways
        self.hand = hand

    def turn(self, view):
        """Look from somewhere else, or through the film's own camera again."""
        self.shot.data.pop("look", None)
        if view: self.shot.data["look"] = looked(view)
        for draw in self.draws.values(): draw.next_pose, draw.frozen = None, None
        self.view, self.sheet = view, None

    def drawing(self, size, quick=False):
        """Whoever draws the shot at this size. A quick picture is a single look."""
        key = *size, quick
        if key not in self.draws:
            for old in [k for k in self.draws if k[2] == quick]: self.draws.pop(old).__exit__(None, None, None)
            shot = self.shot
            look = {k: v for k, v in self.look.items() if k in OPTIONS and k not in ("codec", "scale")}
            if quick:
                look.update(subframes=1, shutter=0)
            elif look.get("quality", "film") == "film":
                look["subframes"] = max(16, look.get("subframes", 0), 48 if getattr(shot, "places", None) else 32 if getattr(shot, "soft", False) else 0)
            if quick: look.pop("aperture", None); look.pop("focus", None)      # one look has everything sharp
            elif getattr(shot, "has_focus", False) and not getattr(shot, "soft", False):
                look.setdefault("aperture", 6)
            plan, settings = resolve(look, "closer", "full", *size, 1, self.fps)
            plan["internal"] = [round(self.high*size[0]/size[1]), self.high]
            draw = Closer(shot, plan, settings, size, action="closer", reusable=False)
            draw.__enter__()
            for other in self.draws.values(): draw.paths, draw.lenses = other.paths, other.lenses
            self.draws[key] = draw
        return self.draws[key]

    def __call__(self, ask):
        """A picture."""
        with self.home: return self.picture(ask)

    def picture(self, ask):
        shot, at, size = self.open(ask)
        draw = self.drawing(size, bool(ask.get("quick")))
        fine = 2**min(3, max(0, round(-np.log2(max(1e-3, ask["box"][3])))))      # round things get more sides the closer they are
        if draw.refine and draw.refine.height != self.high*fine: draw.refine = Refinement(shot.data, self.high*fine)
        draw.box, draw.shape, draw.quick = tuple(ask["box"]), self.shape, bool(ask.get("quick"))
        return draw.start(at)()[0]


def main():
    from PIL import Image
    ready, out, asks = Ready(), os.fdopen(os.dup(1), "w"), os.fdopen(os.dup(0))
    os.dup2(2, 1)                                                              # a shot may print, or read what is typed
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    rest = REST
    os.environ[live.ASKED] = "1"                                               # here people only look
    try:
        while select.select([asks], [], [], rest)[0] and (line := asks.readline()):
            ask = json.loads(line)
            rest = LONG if ask.keys() & {"do", "hand", "view", "quick"} else REST
            ready.word = None
            try:
                with use():
                    if changed():                                              # the app asks the new engine
                        break
                    if ask.get("do") != "keep": ready.find(ask)                # what was kept already needs no look at its scene
                    if do := ask.get("do"):
                        said = bench.answer(ready, do, ask)
                    else:
                        Image.fromarray(ready(ask)).save(ask["out"], "JPEG", quality=95, subsampling=0)
                        said = {"file": ask["out"]}
            except NotHere as exc:
                said = {"no": str(exc), "here": True}
            except Another as exc:
                said = {"no": str(exc), "other": True}
            except live.NotAsked as exc:
                said = {"no": str(exc), "asks": exc.files}
            except FileNotFoundError as exc:
                ready.close()
                said = {"no": "There is nothing to change here. The scene this was drawn from is not beside it" if ask.get("do") == "things" else f"{Path(exc.filename or 'The scene').name} is not there. This picture needs it to be drawn again"}
            except NotADirectoryError:
                said = {"no": "This movie came without its scene, so there is nothing to draw again"}
            except Exception as exc:
                if not isinstance(exc, ValueError):                            # a wrong value is taken back, and the scene stays
                    word = ready.word
                    ready.close()
                    ready.word = word
                said = {"no": str(exc) or type(exc).__name__}
            if ask.get("do") == "things" and "no" in said: said = {"things": [], "changes": False, "why": said.pop("no"), "view": None, **said}
            if ready.word: said["shot"] = ready.word
            if "ask" in ask: said["ask"] = ask["ask"]
            print(json.dumps(said), file=out, flush=True)
    finally:
        ready.close()
    return 0
