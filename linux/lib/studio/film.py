"""Films on Linux: mac/studio/film.py with pieces that remember their encoder.

A finished piece is kept for as long as its name fits. The Mac has one encoder, so the name leaves it out. Here
ASHEN_ENCODER may change between two runs, and one film would be joined from pieces of two encoders.

Added 2026-12-24 by qxp1X, unofficial Linux work. The module below takes the place of this one in studio.film.
"""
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
_crew, _finish = _film.crew, _film.finish


def chosen(film):
    """The encoder of all pieces. One that cannot work stops the film before its first frame."""
    try:
        return encode.select(film.codec, None, film.wide, film.high, film.fps)
    except (ValueError, RuntimeError) as exc:
        raise Problem("encoder", str(exc)) from None


class Piece(_film.Piece):
    def __init__(self, film, *place):
        super().__init__(film, *place)
        made = chosen(film)
        self.key = sha256(f"{self.key} {made.name} {made.version}".encode()).hexdigest()[:20]
        self.file = self.file.with_stem(self.key)


def crew(film, *work):
    """Give the helpers the encoder that auto came to, so that none of them decides for itself."""
    before, name = os.environ.get("ASHEN_ENCODER"), chosen(film).name
    os.environ["ASHEN_ENCODER"] = {"libx265": "libx264", "prores_ks": "libx264"}.get(name, name)
    try:
        return _crew(film, *work)
    finally:
        os.environ.pop("ASHEN_ENCODER")
        if before is not None:
            os.environ["ASHEN_ENCODER"] = before


def finish(film, *work):
    return dict(_finish(film, *work), **chosen(film).report())


_film.Piece, _film.crew, _film.finish = Piece, crew, finish
