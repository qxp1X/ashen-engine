"""Cloth and clay on Linux: the one builder of the Mac's C++ files here, and a look at what goes into them.

mac/metal/Cloth.cpp and Clay.cpp are plain C++ apart from two of Apple's headers. linux/native holds small ones of our
own in their place, and the threads. The first scene with cloth or a sculpture compiles them in a few seconds into
.build/native. The name of the library says what it was made from, so an old one is never used and checkouts that
share a .build do not disturb each other. Nothing is downloaded, and nothing else needs a compiler. cloth.py asks here
too, so there is one library and one report of whether it can be built. nirzaf wrote the first build of Cloth.cpp for
Linux, and how cloth behaves is theirs.

A sculpture is JSON that may come from anywhere. So sizes, counts and links are checked before C++ sees them, and
one call may take a limited amount of memory and time.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import ctypes as ct
import fcntl
from functools import cache
import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import stat
import subprocess
import tempfile
from threading import RLock

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MADE = (ROOT/"linux/native/native.cpp", ROOT/"linux/native/dispatch.cpp")
READ = (Path(__file__), *MADE, *(ROOT/"linux/native"/n for n in ("limits.h", "exports.map", "simd/simd.h", "dispatch/dispatch.h")),
        ROOT/"mac/metal/Cloth.cpp", ROOT/"mac/metal/Clay.cpp")
# No -march=native: the same machine code whatever processor builds it. Only the libraries of the system may differ.
FLAGS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-pthread", "-fno-math-errno", "-ffp-contract=off", "-w")
COMPILERS = ("clang++", "g++", "c++")
MISSING = ("Cloth, hair and sculptures need a C++17 compiler once, to build a small library. On Debian or Ubuntu: sudo apt install g++. "
           "On Fedora: sudo dnf install gcc-c++. On Arch: sudo pacman -S gcc. CXX names another one. Everything else works without it")

DETAIL = .4                                                             # of the Mac's, which draws a mesh once and places it. OpenGL here takes every corner by itself
BENDS = 14                                                              # points along a hair, where the Mac takes up to 26
LOCK = 3                                                                # hairs drawn as one that is as wide as all of them
HEAD = 20_000                                                           # strands from which on that is done. Brows and lashes keep theirs
KEEP = 600_000_000                                                      # bytes of finished parts that stay on disk, for all sculptures together
LENGTH = 1e6                                                            # centimetres, and any other number of a sculpture
MOST = {"count": 500_000, "per": 4096, "smooth": 1000}                  # settings that say how many of something to make
STROKES = 20_000                                                        # after groups and mirrors have opened up
WORK = 1_000_000                                                        # shapes that one point may have to be measured against
DEEP = 64                                                               # parts that wrap parts that wrap parts
AIR = 20_000_000                                                        # cells of the grid that cloth hangs in
AXIS = 4096                                                             # and along each side. Clay.cpp counts them in single precision
FAR = 5e8                                                               # the furthest number of a stroke's own frame. Clay.cpp begins its search for the nearest at 1e9
MEMORY = 4 << 30                                                        # bytes for one call, and never most of what is free
SECONDS = 900
STRIDE = {1: 5, 3: 5, 4: 2, 7: 4}                                       # numbers in one row of a limb, a loft, a plate and a web
PTR, I64, F32 = ct.c_void_p, ct.c_int64, ct.c_float


# ---- a place of our own ------------------------------------------------------------------------
def private(path, folder=False):
    """Whether this is a real file or folder that nobody but this user can change."""
    try:
        s = path.lstat()
    except OSError:
        return False
    return (stat.S_ISDIR if folder else stat.S_ISREG)(s.st_mode) and s.st_uid == os.getuid() and not s.st_mode & 0o022


def places(name, root=None):
    own = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()/"ashen-engine"
    return (root or ROOT)/".build"/name, own/name


@cache
def home(name, root=None):
    """A folder that only this user can write to: in .build, or in the user's cache where .build cannot be one, as on a Windows drive."""
    for folder in places(name, root):
        try:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError:
            continue
        if private(folder, True) and os.access(folder, os.W_OK | os.X_OK):
            return folder
    raise RuntimeError("Cloth and sculptures need a folder that only you can write to. Neither {} nor {} is one".format(*places(name, root)))


# ---- building it once --------------------------------------------------------------------------
def compilers():
    """The commands to try, the user's own first."""
    chosen = shlex.split(os.environ.get("CXX", ""))
    if chosen:
        if not shutil.which(chosen[0]):
            raise RuntimeError(f"CXX names {chosen[0]}, which is not on this computer. {MISSING}")
        return [chosen]
    return [[name] for name in COMPILERS if shutil.which(name)]


def digest(*parts):
    return hashlib.sha256("\0".join(map(str, parts)).encode()).hexdigest()[:16]


@cache
def source(read=None):
    return digest(platform.machine(), platform.libc_ver(), *FLAGS, *(hashlib.sha256(p.read_bytes()).hexdigest() for p in read or READ[1:]))


def moved(paths, root):
    """The same files in another checkout."""
    return tuple(root/p.relative_to(ROOT) for p in paths) if root else paths


def known(read, root=None):
    return source(moved(read or READ[1:], root)) if read or root else source()


def named(command, name="ashen", read=None, root=None):
    """The library that this compiler makes of these sources."""
    tool = Path(shutil.which(command[0])).resolve()
    s = tool.stat()
    return f"{name}-{known(read, root)}-{digest(*command, tool, s.st_size, s.st_mtime_ns)}.so"


def compile(command, target, made=MADE, root=None):
    """Write a library beside its place and move it there whole. Returns what went wrong, or nothing."""
    include = (root or ROOT)/"linux/native"
    number, new = tempfile.mkstemp(dir=target.parent, prefix="new-", suffix=".so")
    os.close(number)
    try:
        run = subprocess.run([*command, *FLAGS, f"-I{include}", *map(str, moved(made, root)),
                              "-Xlinker", f"--version-script={include/'exports.map'}", "-o", new],  # -Wl would split a path at its commas
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace")
        if run.returncode:
            return run.stderr.strip()[-1500:] or f"it ended with {run.returncode}"
        os.chmod(new, 0o700)
        os.replace(new, target)
    except OSError as exc:
        return str(exc)
    finally:
        Path(new).unlink(missing_ok=True)


def finished(folder, name="ashen", read=None, root=None):
    """A library of these sources that is there already, whoever built it."""
    return next((path for path in sorted(folder.glob(f"{name}-{known(read, root)}-*.so")) if private(path)), None)


def build(name="ashen", made=MADE, read=None, root=None):
    """The path of the library, compiled if it is not there yet. Processes that ask at once wait for the first.
    Another library than that of cloth and clay names the files it is `made` of and all that are `read` for it."""
    found = compilers()
    if not found:                                                       # a library that was built while there was a compiler still fits
        path = next((p for p in (finished(f, name, read, root) for f in places("native", root) if private(f, True)) if p), None)
        if path:
            return path
        raise RuntimeError(MISSING)
    folder, wrong = home("native", root), []
    paths = [folder/named(command, name, read, root) for command in found]
    for path in paths:                                                  # before any is asked: the first may be one that cannot build it
        if private(path):
            return path
    for command, path in zip(found, paths):
        with open(folder/"lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX)
            except OSError:                                             # a disk without locks: both compile, and the last one stays
                pass
            if private(path):
                return path
            said = compile(command, path, made, root)
        if not said:
            return path
        wrong.append(f"{shlex.join(command)}: {said}")
    raise RuntimeError("The library for cloth and sculptures did not compile. "+"\n".join(wrong))


def status(root=None):
    """Whether the library is there or can be built, without building or writing anything."""
    try:
        known(None, root)
        found = compilers()
        for folder in places("native", root):
            if private(folder, True) and (any(private(folder/named(c, root=root)) for c in found) or not found and finished(folder, root=root)):
                return {"status": "cached"}
    except OSError:
        return {"status": "source_unavailable"}
    except RuntimeError:                                                # CXX names a compiler that is not there
        found = []
    return {"status": "build_on_use", "compiler": Path(found[0][0]).name} if found else {"status": "compiler_required"}


def threads():
    """How many threads the sculptor uses: every processor this process may use, or as many as ASHEN_THREADS says."""
    text = os.environ.get("ASHEN_THREADS", "")
    if text and not (text.isascii() and text.isdigit() and 1 <= int(text) <= 256):
        raise RuntimeError("ASHEN_THREADS is a number from 1 to 256")
    return int(text) if text else min(os.process_cpu_count() or 1, 64)


def budget():
    """Bytes that one call may take."""
    try:
        free = next(int(line.split()[1])*1024 for line in open("/proc/meminfo") if line.startswith("MemAvailable"))
    except (OSError, StopIteration, ValueError):
        return MEMORY
    return min(MEMORY, int(free*.6))


class Library:
    """The calls of mac/metal/Cloth.cpp and Clay.cpp by their own names, with an error in words when one gives up."""

    def __init__(self, path):
        self._name, self._lib, self._lock = str(path), ct.CDLL(str(path)), RLock()
        self._lib.ashen_linux_threads.argtypes, self._lib.ashen_linux_threads.restype = [ct.c_int], None
        self._threads = threads()
        self._lib.ashen_linux_threads(self._threads)
        for name, args in dict(cloth=[PTR], clay=[PTR, ct.c_int, PTR, ct.c_int, ct.c_int, PTR, PTR, PTR, PTR], clay_take=[PTR]*4,
                               clay_field=[PTR, ct.c_int, PTR, ct.c_int, ct.c_int, PTR, I64, F32, PTR],
                               clay_wear=[PTR, I64, PTR, PTR, PTR, I64, PTR, PTR, PTR, PTR, F32, F32, F32, F32, ct.c_int]).items():
            call = getattr(self._lib, "ashen_linux_"+name)
            call.argtypes, call.restype = [*args, I64, ct.c_double], ct.c_int

    def _call(self, name, *args):
        most = budget()
        with self._lock:                                                # a sculpted part waits in the library until it is taken
            failed = getattr(self._lib, "ashen_linux_"+name)(*args, most, SECONDS)
        if failed:
            raise ValueError({1: f"This needs more than {most/2**30:.1f} GB of memory. Make it smaller or coarser, or give finest a larger number",
                              2: f"This takes longer than {SECONDS/60:.0f} minutes. Make it smaller, coarser or of fewer strokes"}.get(failed, "The sculptor failed"))

    def ashen_cloth(self, step):
        self._call("cloth", ct.cast(step, PTR))

    def ashen_clay(self, rows, count, data, groups, group, base, box, cells, sizes):
        lo, hi, (coarse, finest) = *np.ctypeslib.as_array(ct.cast(box, ct.POINTER(F32)), (2, 3)).astype(float), np.ctypeslib.as_array(ct.cast(cells, ct.POINTER(F32)), (2,)).astype(float)
        if not (np.isfinite([*lo, *hi, coarse, finest]).all() and coarse > 0 and finest > 0):
            raise ValueError("coarse and finest are sizes in centimetres, more than 0")
        blocks = np.maximum(np.ceil((hi-lo)/(coarse*8)), 1)             # as Clay.cpp counts them, with 20 bits for a place along each axis
        if blocks.max()*2**np.clip(np.ceil(np.log2(coarse/finest)), 0, 12) >= 2**20 or blocks.prod() > 5e6:
            raise ValueError(f"Cells of {coarse:.3g} to {finest:.3g} cm are too small for something {(hi-lo).max():.0f} cm large. Give coarse and finest larger numbers")
        self._call("clay", rows, count, data, groups, group, base, box, cells, sizes)

    def ashen_clay_take(self, *args):
        self._call("clay_take", *args)

    def ashen_clay_field(self, *args):
        self._call("clay_field", *args)

    def ashen_clay_wear(self, xyz, n, link, rest, give, m, hold, grid, dims, corner, cell, gap, grip, seconds, steps):
        look = lambda p, kind, size: np.ctypeslib.as_array(ct.cast(p, ct.POINTER(kind)), (size,))
        n, m = getattr(n, "value", n), getattr(m, "value", m)
        size = look(dims, ct.c_int32, 3).astype(int)
        links, lengths, gives = look(link, ct.c_uint32, 2*m), look(rest, F32, m), look(give, F32, m)
        if not (size.min() >= 2 and size.max() <= AXIS and np.prod(size.astype(float)) <= AIR and all(np.isfinite(look(p, F32, k)).all() for p, k in ((xyz, 3*n), (hold, n), (grid, int(size.prod())), (corner, 3)))
                and (lengths >= 0).all() and (lengths <= LENGTH).all() and (gives >= 0).all() and np.isfinite(gives).all()
                and links.max(initial=0) < n and all(np.isfinite(getattr(v, "value", v)) for v in (cell, gap, grip, seconds)) and steps > 0):
            raise ValueError("This cannot be hung as cloth. Use slack, stiff and gap above 0, such as slack 1.04, stiff 2 and gap 0.3")
        crowded = np.bincount(links, minlength=1).max() > 62            # Clay.cpp puts the links past that in one heap that threads would fight over
        with self._lock:
            if crowded:
                self._lib.ashen_linux_threads(1)
            try:
                self._call("clay_wear", xyz, n, link, rest, give, m, hold, grid, dims, corner, cell, gap, grip, seconds, steps)
            finally:
                self._lib.ashen_linux_threads(self._threads)


@cache
def library():
    return Library(build())


# ---- what a sculpture may ask for ----------------------------------------------------------------
def sane(thing, where="set"):
    """Look through the JSON of a sculpture for numbers that are none, or that nothing could be made of."""
    if isinstance(thing, dict):
        for key, value in thing.items():
            if key in MOST and isinstance(value, (int, float, str)):
                try:
                    fits = 0 <= float(value) <= MOST[key]
                except ValueError:
                    fits = False
                if not fits:
                    raise ValueError(f"{where}.{key} takes a number up to {MOST[key]:,}")
            if key in ("stiff", "fine") and isinstance(value, (int, float)) and value <= 0:
                raise ValueError(f"{where}.{key} takes a number above 0")
            sane(value, f"{where}.{key}")
    elif isinstance(thing, (list, tuple)):
        for value in thing:
            sane(value, where)
    elif isinstance(thing, (int, float)) and not abs(thing) <= LENGTH:  # also when it is not a number
        raise ValueError(f"{where} has {thing}. Use numbers up to {LENGTH:,.0f}")


def opened(strokes):
    """Groups inside groups double with every mirror."""
    if len(strokes) > STROKES:
        raise ValueError(f"These groups open up to more than {STROKES:,} strokes. Use fewer groups or mirrors inside each other")
    return strokes


def tape(rows, data, names, far=LENGTH):
    """Look over the packed strokes, which C++ takes as they are. `far` is how far out it will ask about them."""
    if len(data) > 20_000_000:
        raise ValueError("The paths and outlines of this sculpture have too many points")
    if not len(rows):
        return
    def refuse(bad, why):
        if bad.any():
            raise ValueError(f"{names[rows['group'][np.argmax(bad)]]} {why}")
    shape, start, count, a = rows["shape"], rows["start"].astype("i8"), rows["count"].astype("i8"), rows["a"]
    numbers = np.column_stack((rows["m"], a, rows["look"], rows["noise"], *(rows[k] for k in ("blend", "amount", "width"))))
    refuse(~(np.abs(numbers) <= 20*LENGTH).all(1) | ~np.isfinite(rows["detail"]), "has a stroke with a number that is none or far too large")
    if not (np.abs(data) <= 20*LENGTH).all():
        ends = np.r_[start[1:], len(data)]
        bad = np.array([not (np.abs(data[s:e]) <= 20*LENGTH).all() for s, e in zip(start, ends)])
        refuse(bad, "has a path or an outline with a number that is none or far too large")
    refuse(np.isin(shape, (0, 1)) & (a[:, :3].min(1) < 1e-6), "has a ball or a limb that is flat to nothing. Use sizes above 0")
    refuse((shape == 3) & (a[:, 1] <= a[:, 0]), "has a loft without a height")
    room = np.zeros(len(rows), "i8")
    for kind, width in STRIDE.items():
        mine = shape == kind
        room[mine] = count[mine]*width
        refuse(mine & (count < (2 if kind != 1 else 1)), "has a stroke with too few points")
    refuse((shape == 7) & (a[:, 1] != 16), "has a web that is none")
    refuse((shape == 7) & (count % 16 > 0), "has a web that is none")
    refuse((start < 0) | (start+room > len(data)), "has a stroke that ends nowhere")
    # A turn that is none, as it stretches, or a flat of next to nothing can move a place out of reach. Then no part of a
    # path or a web is the nearest, and Clay.cpp would look for one before its first.
    turn = np.abs(rows["m"][:, [[0, 1, 2], [4, 5, 6], [8, 9, 10]]]).sum(2).astype(float)
    own = turn*far+np.abs(rows["m"][:, [3, 7, 11]])
    limb = shape == 1
    own[limb] /= a[limb, :3]
    refuse(~(own <= FAR).all(1), "has a stroke with a turn or a flat that moves it too far away. A turn is three angles, or three directions of length one")
    # Every place in the grain has to fit into a whole number.
    grain = rows["noise"][:, :3]
    with np.errstate(divide="ignore", invalid="ignore"):
        fine = (grain > 0).all(1) & ((turn*max(far, LENGTH)/grain).max(1)*4.2+np.abs(a[:, 7])*4.2 < 2e9)
    refuse((rows["mode"] == 4) & ~fine, "has a grain that is too small, or a seed that is too large")
    # A part that wraps a part takes all of its work along, and the work doubles where one is wrapped twice.
    other, group, wraps = rows["other"], rows["group"], shape == 5
    refuse((group < 0) | (group >= len(names)) | wraps & ((other < 0) | (other >= len(names))), "wraps a part that is not there")
    own = np.bincount(group, 1.+np.where(np.isin(shape, tuple(STRIDE)), count, 0), len(names))
    work = own.copy()
    pairs = np.column_stack((group[wraps], other[wraps]))
    for _ in range(DEEP):
        new = own+np.bincount(pairs[:, 0], work[pairs[:, 1]], len(names)) if len(pairs) else own
        if (new == work).all():
            break
        work = new
    else:
        raise ValueError(f"Parts wrap each other more than {DEEP} deep")
    if work.max() > WORK:
        raise ValueError(f"{names[int(work.argmax())]} has too many strokes and points, with those of the parts it wraps")


def air(dims):
    """The grid that cloth hangs in."""
    dims = np.asarray(dims, float)
    if not (np.isfinite(dims).all() and dims.min() >= 2 and dims.max() <= AXIS and np.prod(dims) <= AIR):
        raise ValueError("This garment is too large to hang. Cloth can be about two metres in every direction")


def thinner(path, width, color):
    """The same hair in fewer triangles. A hair of a tenth of a millimetre is also far thinner than a pixel, and drew dots."""
    path, color = np.asarray(path, "f4"), np.asarray(color, "f4")
    if len(path) >= HEAD:
        width = np.broadcast_to(width, len(path))[::LOCK]*LOCK
        path, color = path[::LOCK], color[::LOCK]
    some = np.linspace(0, path.shape[1]-1, min(path.shape[1], BENDS)).round().astype(int)
    return path[:, some], width, color if color.ndim == 2 or color.shape[1] == 1 else color[:, some]


def kept():
    """Where sculpted parts are kept, on disk and out of reach of other users. /tmp is often memory, and shared."""
    try:
        return home("clay")
    except RuntimeError:                                                # nothing is kept then
        return Path("/nonexistent")


def keep(root, folder, arrays):
    """Write arrays whole or not at all. The same numbers under two names take their room once, and the oldest go first."""
    try:
        same = root/"same"
        same.mkdir(mode=0o700, parents=True, exist_ok=True)
        new = Path(tempfile.mkdtemp(dir=root, prefix="new-"))
        try:
            for name, a in arrays.items():
                a, file = np.ascontiguousarray(a), new/f"{name}.npy"
                twin = same/hashlib.sha256(repr((a.dtype.descr, a.shape)).encode()+a.tobytes()).hexdigest()[:32]
                try:
                    os.link(twin, file)
                except OSError:                                         # the first of its kind, or a disk without links
                    np.save(file, a)
                    try:
                        os.link(file, twin)
                    except OSError:
                        pass
            new.rename(folder)
        except OSError:
            shutil.rmtree(new, ignore_errors=True)
        size, seen = 0, set()
        for old in sorted((q for q in root.iterdir() if q != same), key=lambda q: -q.stat().st_mtime):
            for s in (q.stat() for q in old.iterdir()):
                size += 0 if s.st_ino in seen else s.st_size
                seen.add(s.st_ino)
            if size > KEEP:
                shutil.rmtree(old, ignore_errors=True)
        for twin in same.iterdir():
            if twin.stat().st_nlink == 1:
                twin.unlink(missing_ok=True)
    except OSError:                                                     # a full disk, or another process that tidies up as well
        pass
