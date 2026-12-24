"""Films on Linux: mac/studio/film.py with pieces that remember their encoder.

A finished piece is kept for as long as its name fits. The Mac has one encoder, so the name leaves it out. Here
ASHEN_ENCODER may change between two runs, and one film would be joined from pieces of two encoders.

Added 2026-12-24 by qxp1X, unofficial Linux work. The module below takes the place of this one in studio.film.
"""
from functools import cache
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys

import encode
from .schema import Problem

_spec = importlib.util.spec_from_file_location(__name__, Path(__file__).resolve().parents[3] / "mac/studio/film.py")
_film = importlib.util.module_from_spec(_spec)
sys.modules[__name__] = _film
_spec.loader.exec_module(_film)
_python, _finish = _film.python, _film.finish
SETTLED = "ASHEN_FILM_ENCODER"  # what the first process of a film came to. The ones it starts take it as it is
_last = None


@cache
def _settle(wanted, codec, *shape):
    """auto becomes one name. A card that does not work stops the film before anything is started."""
    if wanted == "auto" or wanted.endswith("_nvenc"):
        return encode.select(codec, None, *shape).name
    return wanted


def settle(film):
    global _last
    try:
        _last = os.environ.get(SETTLED) or _settle(encode.requested(film.codec), film.codec, film.wide, film.high, film.fps)
    except (ValueError, RuntimeError) as exc:
        raise Problem("encoder", str(exc)) from None
    return _last


class Piece(_film.Piece):
    def __init__(self, film, *place):
        super().__init__(film, *place)
        self.key = sha256(f"{self.key} {settle(film)}".encode()).hexdigest()[:20]
        self.file = self.file.with_stem(self.key)


def python(call):
    """The command for another process of this film, with its encoder. ASHEN_ENCODER names a CPU encoder libx264."""
    command = _python(call)
    if _last:
        name = _last if _last.endswith("_nvenc") else encode.DEFAULT
        command[-1] = f"import os; os.environ.update(ASHEN_ENCODER={name!r}, {SETTLED}={_last!r}); {command[-1]}"
    return command


def finish(film, *work):
    return dict(_finish(film, *work), encoder=settle(film))


_film.Piece, _film.python, _film.finish = Piece, python, finish
