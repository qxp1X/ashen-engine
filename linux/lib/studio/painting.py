"""What a picture needs on its way to a place, on Linux: hidden parts painted in, edges pulled tight, and nothing noticed.

mac/metal/Picture.mm does the first two in plain C++ between calls to Apple's frameworks. So they are cut out of that file
and compiled here once, like cloth and clay in native.py. A cut that does not find what it looks for stops with words
instead of building something else. Without a compiler NumPy does the work: edges come out the same, and what was hidden
is a soft mix of the colours round it instead of their texture.

The third, finding people and things in a picture, is Apple's Vision. Nothing here can do it, so the user draws round them.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import ctypes as ct
from functools import cache
import hashlib
import os
from threading import RLock

import numpy as np
from scipy.ndimage import correlate1d

from . import native
from .native import ROOT, SECONDS, budget

SOURCE, FRAME = ROOT/"mac/metal/Picture.mm", ROOT/"linux/native/picture.cpp"
READ = FRAME, ROOT/"linux/native/dispatch.cpp", *(ROOT/"linux/native"/n for n in ("limits.h", "exports.map", "dispatch/dispatch.h"))
FIRST, LAST, HERE = "namespace {\nstruct Dice {", "// ---- a first look ---", "//// mac/metal/Picture.mm\n"
BLOCK, BLOCKS = "^(int y0, int y1)", 5
BANDS = """void bands(int n, void (^work)(int, int)) {
    const int k = std::max(1, std::min(n/8, 48));
    dispatch_apply(k, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) { work(int(n*i/k), int(n*(i+1)/k)); });
}
"""
PTR, F32 = ct.c_void_p, ct.c_float


def cut():
    """The two functions as C++, with a lambda for each block and the threads of dispatch.cpp."""
    text = SOURCE.read_text()
    if not (text.count(FIRST) == text.count(LAST) == text.count(BANDS) == 1 and text.index(FIRST) < text.index(BANDS) < text.index(LAST)
            and (part := text[text.index(FIRST):text.index(LAST)]).count(BLOCK) == BLOCKS and part.count("^(") == BLOCKS+1):
        raise RuntimeError("mac/metal/Picture.mm has changed since linux/lib/studio/painting.py learned to read it, so its two functions cannot be built here")
    part = part.replace(BANDS, "").replace(BLOCK, "[=](int y0, int y1)")
    frame = FRAME.read_text()
    if frame.count(HERE) != 1:
        raise RuntimeError(f"{FRAME.name} has no place for the functions of Picture.mm")
    return frame.replace(HERE, part)


def build():
    """The path of the library, compiled if it is not there yet."""
    text = cut()
    mark = native.digest(text, *(hashlib.sha256(p.read_bytes()).hexdigest() for p in READ))
    own = native.home("native")/f"picture-{mark}.cpp"
    if not (native.private(own) and own.read_text() == text):
        new = own.with_name(f"new-{os.getpid()}-{own.name}")
        new.write_text(text)
        new.chmod(0o600)
        os.replace(new, own)
    return native.build("picture", (own, READ[1]), (*READ, own))


class Compiled:
    """The calls by the names place.py uses, with an error in words when one gives up."""

    why = ""

    def __init__(self, path):
        self._lib, self._lock = ct.CDLL(str(path)), RLock()
        self._lib.ashen_linux_threads(ct.c_int(native.threads()))
        for name, args in dict(fill=[PTR]*3+[ct.c_int]*2, sharpen=[PTR, ct.c_int, ct.c_int, ct.c_int, F32, F32]).items():
            call = getattr(self._lib, "ashen_linux_picture_"+name)
            call.argtypes, call.restype = [*args, ct.c_int64, ct.c_double], ct.c_int

    def _call(self, name, *args):
        most = budget()
        with self._lock:
            failed = getattr(self._lib, "ashen_linux_picture_"+name)(*args, most, SECONDS)
        if failed:
            raise ValueError({1: f"This picture needs more than {most/2**30:.1f} GB of memory. Use a smaller one",
                              2: f"This picture takes longer than {SECONDS/60:.0f} minutes. Use a smaller one"}.get(failed, "The picture could not be painted"))

    def fill(self, rgb, hole, known):
        h, w = hole.shape
        self._call("fill", rgb.ctypes.data, hole.ctypes.data, known.ctypes.data, w, h)

    def sharpen(self, light, rounds, width, strength):
        h, w = light.shape
        self._call("sharpen", light.ctypes.data, w, h, rounds, width, strength)


class Plain:
    """The same without a compiler."""

    def __init__(self, why):
        self.why = why

    def fill(self, rgb, hole, known):
        """Every hole takes the colours round it, the near ones first: halved until none is left, and back up again."""
        own = known.astype("f4")[..., None]
        steps = [(rgb[..., :3]*own, own)]
        while min(steps[-1][1].shape[:2]) > 1 and (steps[-1][1] == 0).any():
            c, k = (np.pad(a, ((0, a.shape[0] % 2), (0, a.shape[1] % 2), (0, 0))) for a in steps[-1])
            steps.append(tuple(a[::2, ::2]+a[1::2, ::2]+a[::2, 1::2]+a[1::2, 1::2] for a in (c, k)))
        c, k = steps.pop()
        out = c/np.maximum(k, 1e-6)
        while steps:
            c, k = steps.pop()
            smooth = np.pad(out, ((1, 1), (1, 1), (0, 0)), "edge")                          # between four dots of the coarser one
            y, x = (np.arange(n) for n in k.shape[:2])
            row = lambda n, i: (n//2+1, n//2+(2 if i else 0))
            (a, b), (d, e) = [(n//2+1, n//2+np.where(n % 2, 2, 0)) for n in (y, x)]
            up = (9*smooth[a][:, d]+3*smooth[a][:, e]+3*smooth[b][:, d]+smooth[b][:, e])/16
            near = np.minimum(k, 1)
            out = np.where(k > 0, c/np.maximum(k, 1e-6), 0)*near+up*(1-near)
        rgb[..., :3][hole > 0] = out[hole > 0]

    def sharpen(self, light, rounds, width, strength):
        n = max(1, int(np.ceil(3*width)))
        kernel = np.exp(-.5*np.arange(-n, n+1)**2/width**2).astype("f4")
        kernel /= kernel.sum()
        for _ in range(rounds):
            s = correlate1d(correlate1d(light, kernel, 1, mode="nearest"), kernel, 0, mode="nearest")
            mid, left, right, up, down = s[1:-1, 1:-1], s[1:-1, :-2], s[1:-1, 2:], s[:-2, 1:-1], s[2:, 1:-1]
            gx, gy, xx, yy = .5*(right-left), .5*(down-up), right-2*mid+left, down-2*mid+up
            xy = .25*(s[2:, 2:]-s[2:, :-2]-s[:-2, 2:]+s[:-2, :-2])
            a = np.tanh((yy*gy*gy+2*xy*gx*gy+xx*gx*gx)*strength)
            own = light[1:-1, 1:-1]
            sides = own, light[1:-1, :-2], light[1:-1, 2:], light[:-2, 1:-1], light[2:, 1:-1]
            low, high = np.minimum.reduce(sides), np.maximum.reduce(sides)
            light[1:-1, 1:-1] = own+np.float32(.22)*np.where(a > 0, (low-own)*a, (high-own)*-a)


@cache
def touch():
    """Whoever does the work here. `why` says what is missing, or nothing."""
    try:
        return Compiled(build())
    except (OSError, RuntimeError) as exc:
        return Plain(str(exc).replace("Cloth, hair and sculptures need", "Hidden parts with their texture, cloth, hair and sculptures need"))


def notice(rgb):
    """No masks, nobody's joints and no eyes."""
    return np.zeros((0, *rgb.shape[:2]), "f4"), {"people": [], "faces": []}
