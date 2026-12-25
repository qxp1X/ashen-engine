"""Films on Linux: mac/studio/film.py with pieces that remember their encoder and blends that keep two shots apart.

A finished piece is kept for as long as its name fits. The Mac has one encoder, so the name leaves it out. Here
ASHEN_ENCODER may change between two runs, and one film would be joined from pieces of two encoders.

While one shot blends into the next, one process has a renderer for each. OpenGL draws and cleans up in whatever context
is current, which is the one made last. So each renderer of a blend gets its own back before it does anything.

A look can name the subject that stays sharp: for the whole film, or for one shot, which wins. focus.py does the rest.
Pictures as shots, folders of pictures and corrections of one shot by its name come from picture_film.py.

Added 2026-12-24 by qxp1X, unofficial Linux work. The module below takes the place of this one in studio.film.
Modified 2026-12-25: the subject of a look, and films from pictures.
"""
from functools import cache
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys

import encode
from . import focus, picture_film
from .schema import CAMERA, Problem

_spec = importlib.util.spec_from_file_location(__name__, Path(__file__).resolve().parents[3] / "mac/studio/film.py")
_film = importlib.util.module_from_spec(_spec)
sys.modules[__name__] = _film
_spec.loader.exec_module(_film)
_python, _finish, _plan_key = _film.python, _film.finish, _film.plan_key
_film.LOOK["subject"] = CAMERA["subject"]
SETTLED = "ASHEN_FILM_ENCODER"  # what the first process of a film came to. The ones it starts take it as it is
AUTO = "ASHEN_FILM_AUTO"  # set if auto came to it, not the user
_last, _auto = None, False


@cache
def _settle(wanted, codec, *shape):
    """auto becomes one name. A card that does not work stops the film before anything is started."""
    if wanted == "auto" or wanted.endswith("_nvenc"):
        return encode.select(codec, None, *shape).name
    return wanted


def _note(film):
    return film.folder / "pieces" / f"encoder-{'final' if film.final else 'draft'}.json"


def _plain(film):
    """The names of its pieces as on the Mac, without an encoder."""
    film.plain = True
    try:
        return [piece.key for piece in film.pieces()]
    finally:
        film.plain = False


def _kept(film):
    """What auto came to for just this film, while that is being drawn and as long as its pieces are whole.

    Every question about a film is a new process. A card that is busy just then must not start the film again.
    """
    note = _film.read(_note(film))
    name = note.get("encoder") if isinstance(note, dict) else None
    if not isinstance(name, str) or name not in {encode.requested(film.codec, n) for n in ("h264_nvenc", encode.DEFAULT)} or note.get("pieces") != _plain(film):
        return None
    if (_film.running(film.folder) or {}).get("pid") == note.get("pid"):
        return name
    film.encoder = name
    try:
        return name if all(piece.good() for piece in film.pieces()) else None
    finally:
        film.encoder = None


def settle(film):
    global _last, _auto
    if not getattr(film, "encoder", None):
        try:
            film.encoder = os.environ.get(SETTLED)
            if not film.encoder:
                wanted = encode.requested(film.codec)
                _auto = wanted == "auto"
                film.encoder = _auto and _kept(film) or _settle(wanted, film.codec, film.wide, film.high, film.fps)
        except (ValueError, RuntimeError) as exc:
            raise Problem("encoder", str(exc)) from None
    _last = film.encoder
    return _last


class _InItsContext:
    """A renderer that makes its own OpenGL context the current one before any of its methods runs."""

    def __init__(self, renderer):
        self._renderer = renderer

    def __getattr__(self, name):
        found = getattr(self._renderer, name)
        if not callable(found):
            return found

        def work(*args, **options):
            if self._renderer.ctx is not None:  # None once it is closed
                self._renderer.ctx.__enter__()
            return found(*args, **options)
        return work


class Film(_film.Film):
    def source(self, item, path):
        """The subject of a look becomes part of the scene. A scene with a focus of its own only gives way to its shot."""
        one = super().source(item, path)
        subject = one["look"].pop("subject", None)
        if one["kind"] == "scene":
            if subject:
                one["data"] = focus.asked(one["data"], subject, gently="subject" not in item.get("look", {}))
            focus.check(one["data"], path)
        elif "subject" in item.get("look", {}):
            raise Problem(path + ".look.subject", "Only JSON scenes take a subject. Give a Python shot s.camera(..., focus=metres)")
        return one

    def draw(self, one):
        found = super().draw(one)
        if "data" in one and any("subject" in view for _, view in focus.views(one["data"])):
            found["counted"] = "subframes" in one["look"]  # a number of the user is kept
        return found


class _Drawn(_film._Drawn):
    def __init__(self, draw, job, open_):
        follow = None
        if "counted" in draw:
            from .scene import Shot
            look, start = dict(draw["look"]), draw["from"]
            follow = Shot(draw["data"]).follow
            if look.get("subframes", 4) > 1:
                follow.prepare(look, job["size"], aperture=look.get("aperture"), focus=look.get("focus"),
                               counted=draw["counted"], window=(start, start+draw["seconds"]))
                draw = dict(draw, look=look)
        super().__init__(draw, job, open_)
        if follow:
            self.draw.shot.follow = follow
            print("lens", follow.report(), file=sys.stderr)
        if not self.movie and len(job["draws"]) > 1:
            self.draw.renderer = _InItsContext(self.draw.renderer)


class Piece(_film.Piece):
    def __init__(self, film, *place):
        super().__init__(film, *place)
        if getattr(film, "plain", False):
            return
        # Blends drawn before each shot had its own context may be wrong. Under another name they are drawn again.
        apart = " apart" if len(self.layers) > 1 else ""
        self.key = sha256(f"{self.key} {settle(film)}{apart}".encode()).hexdigest()[:20]
        self.file = self.file.with_stem(self.key)


def python(call):
    """The command for another process of this film, with its encoder. ASHEN_ENCODER names a CPU encoder libx264."""
    command = _python(call)
    if _last:
        name = _last if _last.endswith("_nvenc") else encode.DEFAULT
        more = f", {AUTO}='1'" if _auto else ""
        command[-1] = f"import os; os.environ.update(ASHEN_ENCODER={name!r}, {SETTLED}={_last!r}{more}); {command[-1]}"
    return command


def plan_key(film):
    """The first process of a film asks for this before it says that it runs. It leaves word of the encoder."""
    key = _plan_key(film)
    if os.environ.get(AUTO):
        _film.write(_note(film), dict(pid=os.getpid(), encoder=settle(film), pieces=_plain(film)))
    return key


def finish(film, *work):
    return dict(_finish(film, *work), encoder=settle(film))


_film.Film, _film.Piece, _film._Drawn = Film, Piece, _Drawn
_film.python, _film.finish, _film.plan_key = python, finish, plan_key
picture_film.extend(_film)  # last: it builds on what stands above
