"""Checks for cloth, clay and hair on Linux: the small headers, the build, what goes in and what comes out.

Everything is built in a temporary folder, with each compiler of this computer. Without one the tests that build are skipped.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from contextlib import redirect_stderr, redirect_stdout
import ctypes as ct
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in ("mac", "linux/lib", "linux"):
    if str(ROOT/folder) not in sys.path:
        sys.path.insert(0, str(ROOT/folder))

from studio import clay, cloth, native, sculpture, strands
from studio.schema import Problem

COMPILERS = [name for name in ("clang++", "g++") if shutil.which(name)]
BALL = {"add": "ball", "at": [0, 0, 5], "size": 4}

PROBE = r"""
#include <simd/simd.h>
#include <dispatch/dispatch.h>
#include <vector>
extern "C" void probe(const float *p, const float *q, float *out) {
    const simd_float3 a = {p[0], p[1], p[2]}, b = {q[0], q[1], q[2]}; simd_float3 c = a; c += b; c -= 2.f; c *= a; c /= 4.f; c[1] = b[2];
    const simd_float3 all[] = {a+b, a-b, a*b, a/b, a*3.f, 3.f*a, a/2.f, a-1.f, -a, c, simd_cross(a, b), simd_min(a, b), simd_max(a, b), simd_abs(a),
        {simd_dot(a, b), simd_length(a), simd_length_squared(a)}, {simd_distance_squared(a, b), simd_reduce_min(a), simd_clamp(p[0], -.5f, .5f)},
        {float(simd_any(a < b)), float(simd_any(a > b)), float(sizeof(simd_float3)+alignof(simd_float3))}};
    int k = 0; for (simd_float3 v : all) for (int i = 0; i < 3; ++i) out[k++] = v[i];
}
extern "C" int each(size_t n, int *seen, size_t bad) {
    struct Job { int *seen; size_t bad; } job = {seen, bad};
    try { dispatch_apply_f(n, DISPATCH_APPLY_AUTO, &job, [](void *c, size_t i) { Job *j = (Job *)c; if (i == j->bad) throw 7; ++j->seen[i]; }); } catch (int e) { return e; }
    return 0;
}
"""


def edges(raw):
    """How many triangles meet at each edge, and the volume they enclose."""
    p, t = raw[0].astype(float), raw[3].reshape(-1, 3).astype("i8")
    e = np.sort(np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])), 1)
    return np.unique(e@[len(p), 1], return_counts=True)[1], abs(np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum()/6)


class Checks(unittest.TestCase):
    """What is looked at before C++ gets it. A stand-in takes the calls, so nothing here needs a compiler, and a check that is missing hurts nobody."""

    def setUp(self):
        self.reached = []

    def library(self):
        """native.Library as it is, over a stand-in for the compiled file."""
        library = native.Library.__new__(native.Library)
        library._lock, library._threads = RLock(), 1
        library._lib = SimpleNamespace(ashen_linux_threads=lambda n: None)
        library._call = lambda name, *args: self.reached.append(name)
        return library

    def test_a_stroke_reads_only_numbers_that_are_there(self):
        names = ["a", "b"]
        def one(shape, count, start=0, **more):
            row = np.zeros(1, clay.STROKE)
            row["shape"], row["count"], row["start"], row["a"][:, :4], row["other"] = clay.SHAPES.index(shape), count, start, (1, 16, 1, 1), 1
            for key, value in more.items():
                row[key] = value
            return row
        for shape, count, width in (("limb", 1, 5), ("limb", 9, 5), ("loft", 2, 5), ("plate", 3, 2), ("web", 32, 4)):
            size = count*width
            row = one(shape, count)
            if shape == "loft":
                row["a"][:, :2] = 0, 1
            for start, room in ((0, size), (7, size+7)):            # up to the last number, and not one further
                row["start"] = start
                with self.subTest(shape, count=count, start=start):
                    native.tape(row, np.zeros(room, "f4"), names)
                    with self.assertRaisesRegex(ValueError, "^a has a stroke that ends nowhere"):
                        native.tape(row, np.zeros(room-1, "f4"), names)
            row["start"] = -1
            with self.subTest(shape, count=count, start=-1), self.assertRaisesRegex(ValueError, "ends nowhere"):
                native.tape(row, np.zeros(size+9, "f4"), names)
        much = np.zeros(400, "f4")
        with self.assertRaisesRegex(ValueError, "^b has a stroke that ends nowhere"):  # the stroke that is wrong is named, not the first
            native.tape(np.concatenate((one("limb", 2), one("limb", 2, 395, group=1))), much, names)
        with self.assertRaisesRegex(ValueError, "ends nowhere"):
            native.tape(one("limb", 2**31-1), much, names)
        for row, why in ((one("limb", 0), "too few points"), (one("plate", -5), "too few points"), (one("web", 33), "web that is none"),
                         (one("web", 32, a=[1, 17, 0, 0, 0, 0, 0, 0]), "web that is none"), (one("wrap", 0, other=2), "not there"), (one("wrap", 0, other=-1), "not there")):
            with self.subTest(why), self.assertRaisesRegex(ValueError, why):
                native.tape(row, much, names)

    def test_no_call_for_clay_goes_round_the_check(self):
        with patch.object(clay, "library", self.library):
            clay._native.cache_clear()
            self.addCleanup(clay._native.cache_clear)
            c = clay.Clay({"a": {"strokes": [{"add": "limb", "path": [[0, 0, 0, 1], [0, 0, 5, 1]]}]}})
            c.distance("a", np.zeros((1, 3)))
            self.assertEqual(self.reached, ["clay_field"])
            c.rows[0]["count"] += 1
            for call in (lambda: c.distance("a", np.zeros((1, 3))), lambda: c.raw("a")):
                with self.assertRaisesRegex(ValueError, "ends nowhere"):
                    call()
            self.assertEqual(self.reached, ["clay_field"])

    def test_a_stroke_stays_where_it_can_be_counted(self):
        """Clay.cpp takes the nearest piece of a path from 1e9 down. With every piece further away it read before the first."""
        path, size = [[0, 0, z, 1] for z in range(0, 40, 4)], 1e6
        stretch = lambda k: [[k, 0, 0], [0, k, 0], [0, 0, k]]
        web = {"add": "web", "paths": [[[0, 0, 0], [0, 0, 9]], [[9, 0, 0], [9, 0, 9]]]}
        with patch.object(clay, "library", self.library):
            clay._native.cache_clear()
            self.addCleanup(clay._native.cache_clear)
            def ask(stroke, place=(0, 0, 0)):
                clay.Clay({"a": {"strokes": [BALL, stroke]}}).distance("a", np.array([place]))
            for good in ({"add": "limb", "path": path}, {"add": "limb", "path": path, "turn": [30, 0, 10], "flat": [1, .05, 9]}, {**web, "turn": stretch(1.02)},
                         {"add": "limb", "path": path, "at": [1e5, 0, 0]}, {"rough": .2, "grain": .5}):
                with self.subTest(good):
                    ask(good)
            reached = len(self.reached)
            self.assertGreater(reached, 0)
            for bad, place in (({"add": "limb", "path": path, "turn": stretch(size)}, (0, 0, 0)), ({**web, "turn": stretch(size)}, (0, 0, 0)), ({"add": "ball", "size": 2, "turn": stretch(1e7)}, (0, 0, 0)),
                               ({"add": "limb", "path": path, "flat": [1, 1e-5, 1], "at": [1e4, 0, 0]}, (0, 0, 0)), ({"add": "limb", "path": path, "flat": [1, 1e-3, 1]}, (0, 1e6, 0))):
                with self.subTest(bad), self.assertRaisesRegex(ValueError, "^a has a stroke with a turn or a flat"):
                    ask(bad, place)
            self.assertEqual(len(self.reached), reached)

    def test_the_air_for_cloth_is_bounded_along_each_side(self):
        """The product alone let one side grow until single precision rounds its last cell past the end."""
        long = 5_000_000
        self.assertGreater(int(np.float32(long)-np.float32(1.001)), long-2)
        native.air(np.array([300, 200, 300]))
        for dims in ((2, 2, long), (2, native.AXIS+1, 2), (1, 9, 9), (-9, -9, 9), (4000, 4000, 4000), (np.nan, 9, 9)):
            with self.subTest(dims), self.assertRaisesRegex(ValueError, "too large to hang"):
                native.air(np.array(dims))

    def test_a_garment_is_held_by_its_own_points(self):
        def wear(**change):
            v = {**dict(xyz=np.zeros((4, 3), "f4"), link=np.array([[0, 1], [2, 3]], "u4"), rest=np.ones(2, "f4"), give=np.zeros(2, "f4"), hold=np.ones(4, "f4"),
                        grid=np.ones(64, "f4"), dims=np.array([2, 2, 2], "i4"), corner=np.zeros(3, "f4"), gap=.1, steps=5), **change}
            at = lambda name: ct.c_void_p(v[name].ctypes.data)
            self.library().ashen_clay_wear(at("xyz"), ct.c_int64(4), at("link"), at("rest"), at("give"), ct.c_int64(2), at("hold"), at("grid"), at("dims"), at("corner"),
                                           *(ct.c_float(k) for k in (.6, v["gap"], .3, 1)), v["steps"])
        wear()
        self.assertEqual(self.reached, ["clay_wear"])
        nan = float("nan")
        for change in (dict(link=np.array([[0, 1], [2, 4]], "u4")), dict(link=np.array([[0, 1], [2, 1000]], "u4")), dict(dims=np.array([1, 2, 2], "i4")),
                       dict(dims=np.array([2, 2, native.AXIS+1], "i4"), grid=np.ones(4*native.AXIS+4, "f4")),
                       dict(xyz=np.full((4, 3), nan, "f4")), dict(hold=np.full(4, nan, "f4")), dict(grid=np.full(64, nan, "f4")), dict(corner=np.full(3, nan, "f4")),
                       dict(rest=np.array([1, -1], "f4")), dict(rest=np.array([1, 1e9], "f4")), dict(give=np.array([0, -1], "f4")), dict(give=np.array([0, np.inf], "f4")),
                       dict(gap=nan), dict(steps=0)):
            with self.subTest(change), self.assertRaisesRegex(ValueError, "cannot be hung as cloth"):
                wear(**change)
        self.assertEqual(self.reached, ["clay_wear"])

    def test_cloth_names_only_points_it_has(self):
        with patch.object(cloth.native, "library", self.library):
            cloth._native.cache_clear()
            self.addCleanup(cloth._native.cache_clear)
            points = np.eye(3)
            for wrong in (dict(links=[[0, 3]]), dict(links=[[0, -1]]), dict(links=[[0, 1, 2]]), dict(faces=[[0, 1, 3]]), dict(faces=[[0, 1, 2**32-1]]), dict(faces=[[0, 1]]),
                          dict(freedom=[1, 1])):
                with self.subTest(wrong), self.assertRaisesRegex(ValueError, "three for a face"):
                    cloth.Cloth(points, **{"links": np.array([[0, 1]]), **{k: np.array(v).astype("u4") for k, v in wrong.items()}}).step(0, .01)
            whole = cloth.Cloth(points, [[0, 1]], faces=[[0, 1, 2]])
            for wrong in (dict(pins=np.zeros((2, 3))), dict(bodies=np.zeros((1, 7))), dict(bodies=np.zeros(8)), dict(steps=0)):
                with self.subTest(wrong), self.assertRaisesRegex(ValueError, "Expected"):
                    whole.step(0, .01, **wrong)
            self.assertEqual(self.reached, [])
            whole.step(0, .01)
            self.assertEqual(self.reached, ["cloth"])


@unittest.skipUnless(COMPILERS, "needs clang++ or g++ to build the library for cloth and clay")
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.home = Path(cls.folder.name)/"native"
        cls.home.mkdir(mode=0o700)
        cls.libraries = {}
        for name in COMPILERS:
            said = native.compile([name], cls.home/f"{name}.so")
            if said:
                raise AssertionError(f"{name}: {said}")
            cls.libraries[name] = native.Library(cls.home/f"{name}.so")

    def setUp(self):
        self.use(self.libraries[COMPILERS[0]])

    def use(self, library, threads=2):
        """Let cloth and clay use this library, and keep nothing."""
        library._threads = threads
        library._lib.ashen_linux_threads(threads)
        nowhere = Path("/nonexistent/ashen")
        for module, name, value in ((clay, "library", lambda: library), (cloth.native, "library", lambda: library), (clay, "KEPT", nowhere)):
            change = patch.object(module, name, value)
            change.start()
            self.addCleanup(change.stop)
        for cached in (clay._native, cloth._native, sculpture._build):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    # ---- the headers and the build ------------------------------------------------------------
    def test_the_small_headers_count_like_numpy(self):
        source = self.home/"probe.cpp"
        source.write_text(PROBE)
        rng = np.random.default_rng(4)
        for name in COMPILERS:
            file = self.home/f"probe-{name}.so"
            subprocess.run([name, *native.FLAGS, f"-I{ROOT/'linux/native'}", str(source), str(ROOT/"linux/native/dispatch.cpp"), "-o", str(file)], check=True)
            lib = ct.CDLL(str(file))
            for _ in range(20):
                a, b = rng.uniform(-3, 3, (2, 3)).astype("f4")
                out = np.empty(51, "f4")
                lib.probe(*(ct.c_void_p(v.ctypes.data) for v in (a, b, out)))
                c = (a+b-2)*a/4
                c[1] = b[2]
                want = [a+b, a-b, a*b, a/b, a*3, a*3, a/2, a-1, -a, c, np.cross(a, b), np.minimum(a, b), np.maximum(a, b), abs(a),
                        (a@b, np.linalg.norm(a), a@a), (((a-b)**2).sum(), a.min(), np.clip(a[0], -.5, .5)), ((a < b).any(), (a > b).any(), 32)]
                np.testing.assert_allclose(out, np.concatenate(want), rtol=2e-5, atol=2e-6)
            lib.ashen_linux_threads(4)
            lib.each.argtypes = [ct.c_size_t, ct.c_void_p, ct.c_size_t]
            for n in (0, 1, 3, 5000):
                seen = np.zeros(n+1, "i4")
                self.assertEqual(lib.each(n, seen.ctypes.data, n+5), 0)
                np.testing.assert_array_equal(seen, [1]*n+[0])  # each once, and nothing past the end
            seen = np.zeros(5000, "i4")
            self.assertEqual(lib.each(5000, seen.ctypes.data, 1234), 7)  # what goes wrong on a thread arrives here

    def child(self, code, **more):
        env = {**os.environ, "XDG_CACHE_HOME": self.folder.name, **more}
        return subprocess.Popen([sys.executable, "-B", "-c", f"import sys; sys.path[:0]={[str(ROOT/'linux/lib'), str(ROOT/'mac')]!r}\n"
                                 f"from pathlib import Path\nfrom studio import native\nnative.places = lambda *_: [Path({str(self.home)!r})]*2\n{code}"],
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def test_processes_at_once_share_one_library(self):
        some = [self.child("print(native.library()._name)", CXX=COMPILERS[0]) for _ in range(3)]
        said = {p.communicate(timeout=300)[0].strip() for p in some}
        self.assertEqual(len(said), 1, said)
        path = Path(said.pop())
        self.assertTrue(path.is_file())
        self.assertEqual(list(self.home.glob("new-*")), [])
        self.assertTrue(native.private(path))
        # Without a compiler the finished library still serves, and a changed source would not find it.
        self.assertEqual(self.child("print(native.library()._name)", PATH="/nonexistent", CXX="").communicate(timeout=60)[0].strip(), str(path))
        said = self.child("native.source = lambda *_: 'other'\ntry: native.library()\nexcept RuntimeError as e: print(e)", PATH="/nonexistent", CXX="").communicate(timeout=60)[0]
        self.assertIn("sudo apt install g++", said)
        self.assertIn("Everything else works without it", said)

    def test_a_checkout_in_a_folder_with_a_comma_and_a_space_builds(self):
        root = Path(self.folder.name)/"mine, too"
        shutil.copytree(ROOT/"linux/native", root/"linux/native")
        (root/"mac/metal").mkdir(parents=True)
        for name in ("Cloth.cpp", "Clay.cpp"):
            shutil.copy(ROOT/"mac/metal"/name, root/"mac/metal")
        with patch.object(native, "ROOT", root):
            for name in COMPILERS:
                file = root/f"{name}.so"
                self.assertIsNone(native.compile([name], file, [root/p.relative_to(ROOT) for p in native.MADE]))
                self.assertEqual(ct.CDLL(str(file)).ashen_linux_stroke_size(), clay.STROKE.itemsize)

    def test_cloth_and_clay_share_one_library(self):
        from studio.cloth import LIBRARY
        with tempfile.TemporaryDirectory(dir=self.folder.name) as folder:
            root = Path(folder)
            for name in ("linux", "mac"):
                (root/name).symlink_to(ROOT/name)
            with patch.object(cloth, "LIBRARY", root/".build"/LIBRARY.name):
                path = cloth._linux_library()
                self.assertEqual(path.parent, root/".build/native")
                self.assertEqual([p.name for p in path.parent.glob("*.so")], [path.name])
                self.assertEqual(cloth.linux_status(), {"status": "cached"})
                library = ct.CDLL(str(path))
                self.assertTrue(library.ashen_linux_cloth and library.ashen_linux_clay)
                # A compiler that cannot build it is not asked again once another one has.
                with patch.object(native, "compilers", return_value=[["false"], [COMPILERS[0]]]), patch.object(native, "compile", side_effect=AssertionError):
                    self.assertEqual(native.build(root=root), path)

    def test_warp_finds_the_builder_of_cloth(self):
        """python -m gpu has only the folder mac on its path."""
        code = f"import sys; sys.path[:0]=[{str(ROOT/'mac')!r}]\nfrom studio import cloth; print(cloth.native.__file__, cloth.linux_status()['status'])"
        said = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
        self.assertRegex(said.stdout, r"linux/lib/studio/native\.py (cached|build_on_use)", said.stderr)

    def test_a_library_that_others_can_change_is_not_used(self):
        file = self.home/"open.so"
        file.write_bytes(b"")
        for mode, good in ((0o700, True), (0o720, False), (0o702, False)):
            file.chmod(mode)
            self.assertEqual(native.private(file), good)
        file.chmod(0o700)
        link = self.home/"link.so"
        link.symlink_to(file)
        self.assertFalse(native.private(link))
        with patch.dict(os.environ, CXX="no-such-compiler"), self.assertRaisesRegex(RuntimeError, "no-such-compiler"):
            native.compilers()

    # ---- cloth ----------------------------------------------------------------------------------
    def test_a_sheet_keeps_its_lengths_and_stops_at_the_floor(self):
        points, quads = cloth.sheet(1, 1, 9, 9)
        links, give = cloth.weave(points, quads)
        for library in self.libraries.values():
            self.use(library)
            free = np.ones(len(points))
            free[:9] = 0
            hung = cloth.Cloth(points+[0, 0, 2], links, faces=cloth.triangles(quads), freedom=free, give=give)
            for i in range(60):
                p = hung.step(i/60, 1/60, wind=(0, 1, 0))
            tight = give < 1e-7
            long = np.linalg.norm(p[links[tight, 0]]-p[links[tight, 1]], axis=1)
            np.testing.assert_allclose(long, hung.rest[tight], rtol=.02)
            np.testing.assert_allclose(p[:9], points[:9]+[0, 0, 2], atol=1e-6)  # the pins hold
            self.assertGreater(np.ptp(p[:, 1]), .01)                            # and the wind moves it
            fall = cloth.Cloth([[0, 0, 5]], np.zeros((0, 2)), damping=0, floor=0)
            for i in range(30):
                fall.step(i/60, 1/60)
            self.assertAlmostEqual(float(fall.p[0, 2]), 5-9.81*.5**2/2, delta=.02)
            for i in range(60):
                fall.step(i/60, 1/60)
            self.assertEqual(float(fall.p[0, 2]), 0)

    def test_cloth_that_does_not_fit_together_is_refused(self):
        with self.assertRaisesRegex(ValueError, "pairs of them"):
            cloth.Cloth(np.zeros((3, 3)), [[0, 3]])
        with self.assertRaisesRegex(ValueError, "pairs of them"):
            cloth.Cloth(np.zeros((3, 3)), [[0, 1]], freedom=[1, 1])
        sheet = cloth.Cloth(np.eye(3), [[0, 1]])
        for wrong in (dict(pins=np.zeros((2, 3))), dict(bodies=np.zeros((1, 7))), dict(steps=0)):
            with self.assertRaisesRegex(ValueError, "Expected"):
                sheet.step(0, .01, **wrong)
        sheet.step(0, .01, bodies=np.ones((1, 8)))
        sheet.step(0, .01, bodies=np.ones((40, 8)))  # there is no earlier place for the new ones

    # ---- clay -----------------------------------------------------------------------------------
    def test_a_ball_is_closed_and_has_its_volume(self):
        for library in self.libraries.values():
            self.use(library)
            c = clay.Clay({"a": {"strokes": [BALL]}})
            raw = c.raw("a")
            uses, volume = edges(raw)
            self.assertEqual(set(uses), {2})
            self.assertAlmostEqual(volume/(4/3*np.pi*4**3), 1, delta=.005)
            np.testing.assert_allclose((raw[1]*(raw[0]-[0, 0, 5])/4).sum(1), 1, atol=1e-3)
            np.testing.assert_allclose(c.distance("a", [[0, 0, 5], [0, 0, 10], [0, 6, 5]]), [-4, 1, 2], atol=1e-4)

    def test_threads_do_not_change_a_byte(self):
        parts = {"a": {"strokes": [BALL, {"rough": .2, "grain": .7, "kind": "plates"}, {"add": "limb", "path": [[0, 0, 5, 1], [0, 6, 9, .5], [3, 9, 9, .3]], "soft": .5}]},
                 "c": {"strokes": [{"add": "wrap", "of": "a", "out": .6}, {"open": "plane", "away": [0, 0, -1], "at": [0, 0, 3]}]}}
        for library in self.libraries.values():
            made = []
            for threads in (1, 4, 4):
                self.use(library, threads)
                c = clay.Clay(parts)
                many = np.random.default_rng(1).uniform(-6, 12, (5000, 3))
                made.append(b"".join(a.tobytes() for a in (*c.raw("a"), *c.worn("c", "a", steps=200), c.distance("a", many, 2.))))
            self.assertEqual(made[0], made[1])
            self.assertEqual(made[1], made[2])

    def test_a_fork_can_sculpt_as_well(self):
        self.use(self.libraries[COMPILERS[0]], 4)
        want = clay.Clay({"a": {"strokes": [BALL]}}).raw("a")[0].tobytes()
        read, write = os.pipe()
        child = os.fork()
        if not child:
            try:
                os.write(write, b"y" if clay.Clay({"a": {"strokes": [BALL]}}).raw("a")[0].tobytes() == want else b"n")
            finally:
                os._exit(0)
        os.close(write)
        with open(read, "rb") as file:
            self.assertEqual(file.read(), b"y")
        os.waitpid(child, 0)

    def test_a_thin_wall_keeps_its_two_sides(self):
        """Cells as wide as the wall is thick joined both sides of a jacket, which drew as dark specks."""
        shell = {"parts": {"a": {"finest": .11, "outer": {"add": "ball", "at": [0, 0, 30], "size": [28, 14, 24]}, "inner": {"cut": "ball", "at": [0, 0, 30], "size": [27.66, 13.66, 23.66]},
                                 "front": {"cut": "plane", "at": [0, -8, 30], "away": [0, 1, 0]}}}}
        p, n, _, i = sculpture.clay(*sculpture.expand(shell)).raw("a")
        t = i.reshape(-1, 3)
        way = np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]])
        size = np.linalg.norm(way, axis=1)
        turned = np.min([(way*n[t[:, k]]).sum(1) for k in range(3)], 0) < 0
        self.assertLess(size[turned].sum()/size.sum(), .01)
        self.assertLess((edges((p, n, None, i))[0] > 2).mean(), 1e-3)

    # ---- sculptures nobody means well with ------------------------------------------------------
    def test_numbers_that_make_no_sense_get_a_message(self):
        one = lambda **q: {"parts": {"a": {"b": BALL, **q}}}
        bomb = {"strokes": [BALL], "mirror": True}
        for _ in range(40):
            bomb = {"strokes": [bomb], "mirror": True}
        chain = {"p0": {"b": BALL}, **{f"p{i}": {f"w{k}": {"add": "wrap", "of": f"p{i-1}", "out": .01} for k in range(3)} for i in range(1, 30)}}
        loft = {"add": "loft", "rows": [[0, 1, -1, 1], [5, 1, -1, 1]]}
        for doc, why in ((one(c={"add": "ball", "size": float("nan")}), "nan"), (one(c={"add": "ball", "size": "nan"}), "a number that is none"),
                         (one(c={"add": "ball", "size": 1e30}), "up to 1,000,000"), (one(coarse=1e-9), "too small for something"), (one(coarse=-1), "more than 0"),
                         (one(c={**loft, "per": 1}), "loft"), (one(c={**loft, "per": 1e9}), "up to 4,096"), (one(c={**loft, "per": "1000000000"}), "up to 4,096"),
                         (one(c={**loft, "smooth": 1e7}), "up to 1,000"), (one(c={"add": "plate", "outline": [[0, 0]]}), "too few points"),
                         (one(c={"rough": .1, "grain": 0}), "grain"), (one(c={"add": "limb", "path": [[0, 0, 0, 1], [0, 0, 3, 1]], "flat": [0, 1, 1]}), "far too large"),
                         (one(g=bomb), "20,000 strokes"), ({"parts": chain}, "too many strokes"),
                         ({"parts": {f"p{i}": q for i, q in enumerate([{"b": BALL}, *({"w": {"add": "wrap", "of": f"p{i}"}} for i in range(90))])}}, "64 deep"),
                         ({"parts": {"a": {"b": BALL}, "c": {"s": {"add": "wrap", "of": "a", "out": .6}, "worn": ["a"], "slack": 1e7}}}, "up to 1,000,000"),
                         ({"parts": {"a": {"b": BALL}, "c": {"s": {"add": "wrap", "of": "a", "out": .6}, "worn": ["a"], "stiff": 0}}}, "above 0"),
                         ({"parts": {"a": {"b": BALL}, "f": {"grow": "fur", "on": "a", "count": 1e12}}}, "up to 500,000")):
            with self.subTest(why), np.errstate(all="ignore"), self.assertRaisesRegex(ValueError, why):
                sculpture.build(doc)

    def test_too_much_memory_and_time_end_in_words(self):
        c = clay.Clay({"a": {"strokes": [BALL, {"rough": .1, "grain": .1}]}})
        for library in self.libraries.values():
            self.use(library)
            with patch.object(native, "MEMORY", 3 << 20), self.assertRaisesRegex(ValueError, "GB of memory"):
                c.raw("a")
            with patch.object(native, "SECONDS", 0), self.assertRaisesRegex(ValueError, "takes longer"):
                c.raw("a")
            self.assertGreater(len(clay.Clay({"a": {"strokes": [BALL]}}).raw("a")[0]), 1000)  # and the next one works again

    # ---- what the Linux renderer needs ------------------------------------------------------------
    def test_hair_takes_fewer_triangles_and_covers_as_much(self):
        n = native.HEAD+100
        path = np.random.default_rng(2).uniform(-5, 5, (n, 1, 3))+np.linspace(0, 1, 26)[None, :, None]*[0, 0, -20]
        ink = np.random.default_rng(3).uniform(0, 1, (n, 26, 3))
        few = strands.ribbons(path, np.full(n, .01), ink)
        with patch.object(strands, "thinner", lambda *q: q):
            all_ = strands.ribbons(path, np.full(n, .01), ink)
        area = lambda f: np.linalg.norm(np.cross(*(f.positions[f.corners.reshape(-1, 3)[:, k]]-f.positions[f.corners.reshape(-1, 3)[:, 0]] for k in (1, 2))), axis=1).sum()
        self.assertLess(len(few.corners)*5, len(all_.corners))
        self.assertAlmostEqual(area(few)/area(all_), 1, delta=.01)
        brow = strands.ribbons(path[:300], .01, ink[:300, 0])
        self.assertEqual(len(brow.positions), 300*2*native.BENDS)

    def test_kept_parts_take_their_room_once_and_have_an_end(self):
        root = Path(self.folder.name)/"clay"
        a, b = np.arange(30000, dtype="f4"), np.ones(5, "u4")
        room = lambda: sum({q.stat().st_ino: q.stat().st_size for q in root.rglob("*.npy")}.values())+sum(q.stat().st_size for q in (root/"same").iterdir() if q.stat().st_nlink == 1)
        native.keep(root, root/"one", dict(p=a, i=b))
        native.keep(root, root/"two", dict(p=a, i=b+1))
        np.testing.assert_array_equal(np.load(root/"two/p.npy"), a)
        self.assertLess(room(), 1.1*a.nbytes)
        for old in ("one", "two"):
            os.utime(root/old, (1e8, 1e8))
        with patch.object(native, "KEEP", 4*a.nbytes):
            for k in range(8):
                native.keep(root, root/f"more{k}", dict(p=a+k+1))
                os.utime(root/f"more{k}", (1e9+k, 1e9+k))
        self.assertLess(room(), 5.1*a.nbytes)
        self.assertFalse((root/"one").exists())
        self.assertTrue((root/"more7/p.npy").exists())

    def test_a_name_of_a_part_never_becomes_a_path(self):
        """The bones of a part are kept on disk under its name, which comes from a file somebody else may have written."""
        top = Path(self.folder.name)/"names"
        root = top/"a/b/clay"
        root.mkdir(parents=True)
        names = ("../../x", str(top/"absolute"), "nul\0name", "l"*300, ".", "..", "Skin", "skin", "text")
        made = sculpture.Sculpture.__new__(sculpture.Sculpture)
        made.doc, made.made = {}, {n: None for n in names}
        with patch.object(clay, "KEPT", root), \
                patch.object(sculpture, "bound", return_value={n: np.full(9, k) for k, n in enumerate(names)}) as bound:
            first, again = made.bonded("one"), made.bonded("one")
        bound.assert_called_once()  # the second time all of it was read back
        self.assertEqual(set(again), set(names))
        for n in names:
            np.testing.assert_array_equal(again[n], first[n])
        files = [p for p in top.rglob("*") if p.is_file()]
        self.assertTrue(files)
        for p in files:
            self.assertIn(root, p.parents)
            self.assertRegex(p.name, r"^([a-z0-9-]{1,40}\.npy|[0-9a-f]{32})$")
        self.assertEqual(len({clay.shelf(n) for n in names}), len(names))
        for n in names[:7]:  # all but the two that are plain letters
            with self.subTest(n[:20]), self.assertRaises(ValueError):
                clay.keep(root/"never", {n: np.ones(3)})
        self.assertFalse((root/"never").exists())

    def test_a_file_gets_the_same_look_as_a_change(self):
        home = Path(self.folder.name)/"sculptures"
        with patch.object(sculpture, "HOME", home):
            for text, why in ((json.dumps({"parts": {"../../x": {"b": BALL}}}), "Name parts with small letters"), (json.dumps({"parts": {"Skin": {"b": BALL}}}), "Name parts with small letters"),
                              ('{"parts": []}', "holds no sculpture"), ('{"parts": {"a": 3}}', "holds no sculpture"), ("[]", "holds no sculpture")):
                (home/"odd").mkdir(parents=True, exist_ok=True)
                (home/"odd/sculpture.json").write_text(text)
                with self.subTest(text), self.assertRaisesRegex(Problem, why):
                    sculpture.read("odd")
            with self.assertRaisesRegex(Problem, "Name parts with small letters"):
                sculpture.merge(sculpture.BLANK, {"../../x": {"b": BALL}})
        for name in ("dragon", "traveler"):
            self.assertTrue(sculpture.read(name)["parts"])

    # ---- from the command to the picture -----------------------------------------------------------
    def test_agent_sculpt_and_a_still_of_it(self):
        from PIL import Image
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        takes = Path(self.folder.name)/"takes"
        (takes/"scenes").mkdir(parents=True)
        small = lambda shot, tile, at=0., lit=True: drawn(shot, 96, at, lit).resize((tile, tile))
        drawn, seen = sculpture.draw, render.render
        def little(shot, action, args, rev, **more):
            return seen(shot, action, {**args, "size": "128x128", "subframes": 2}, rev, **more)
        out = io.StringIO()
        with patch.object(sculpture, "HOME", takes/"sculptures"), patch.object(sculpture, "draw", small), patch.object(render, "render", little), \
                patch.object(render, "TAKES", takes), patch.object(agent, "TAKES", takes), patch.object(agent, "STORE", takes/"scenes"), redirect_stdout(out), redirect_stderr(io.StringIO()):
            status = agent.main(["sculpt", "pear", "--set", json.dumps({"body": {"color": "#c02010", "low": BALL, "high": {"add": "ball", "at": [0, 0, 10], "size": 2.4, "soft": 2}}})], backend=OpenGLStudio())
            said = json.loads(out.getvalue())
            self.assertEqual(status, 0, said)
            self.assertEqual(said["sculpture"], "pear")
            self.assertTrue(said["ready"], said)
            sheet = np.asarray(Image.open(said["look"]).convert("RGB")).astype(int)
            self.assertEqual(sheet.shape, (1200, 1800, 3))
            for row in range(2):
                for column in range(3):  # five sides and the lit one, each with something red in the middle
                    r, g, b = sheet[600*row+280:600*row+360, 600*column+280:600*column+360].reshape(-1, 3).mean(0)
                    self.assertGreater(r, 1.6*max(g, b), (row, column))
            made = sculpture.load("pear")
            from ashen_core import Renderer
            from studio.direct import Stage
            pictures = []
            for shown in (True, False):
                s = Stage(0, 1)
                s.camera((.5, -.5, .1), (0, 0, .06), 20)
                s.light((-.5, -.6, .7), 2, fog=0)
                if shown:
                    s.sculpt("pear")
                with Renderer(96, 96, samples=1) as r:
                    pictures.append(np.asarray(r.render(s.scene, s.view))[..., :3].astype(int))
            moved = np.abs(pictures[0]-pictures[1]).max(2) > 20
            self.assertTrue(.03 < moved.mean() < .6, moved.mean())
            self.assertGreater(made.triangles, 5000)

    def test_a_caller_from_the_wire_names_no_files(self):
        """Scenes refuse a picture that comes with a request. A sculpture took any file to match, and drew it on its sheet."""
        from studio import agent
        from studio.opengl import OpenGLStudio
        secret = Path(self.folder.name)/"secret.png"
        home, backend = Path(self.folder.name)/"known/sculptures", OpenGLStudio()
        (home/"known").mkdir(parents=True)
        (home/"known/sculpture.json").write_text(json.dumps({"parts": {"a": {"b": BALL}}, "match": {"face": {"picture": "/kept/face.jpg"}}}))
        with patch.object(sculpture, "HOME", home), patch.object(sculpture, "advance", return_value={}) as advance:
            ask = lambda name, picture, **more: {"sculpture": name, "set": {"match": {"face": {"picture": picture, "points": {}}}}, **more}
            for request in (ask("pear", str(secret)), ask("known", str(secret)), ask("pear", str(secret), start="known"), ask("pear", "/kept/face.jpg"), ask("pear", 5)):
                with self.subTest(request):
                    with self.assertRaisesRegex(Problem, "Add pictures on the command line") as said:
                        agent.run("sculpt", request, backend=backend, way="mcp")
                    self.assertEqual(said.exception.path, "set.match.face.picture")
                    self.assertTrue(agent.tool_result("ashen_sculpt", request, backend=backend)["isError"])
            advance.assert_not_called()
            for request in (ask("known", "/kept/face.jpg"), ask("pear", "/kept/face.jpg", start="known"), {"sculpture": "known", "set": {"match": {"face": None}}}, {"sculpture": "pear"}):
                agent.run("sculpt", request, backend=backend, way="mcp")
            agent.run("sculpt", ask("pear", str(secret)), backend=backend, local=True)
            self.assertEqual(advance.call_count, 5)

    def test_a_backend_without_sculptures_says_where_they_are_made(self):
        from studio import agent
        from studio.headless import HeadlessStudio
        with self.assertRaisesRegex(Problem, "Linux OpenGL launcher"):
            agent.run("sculpt", {"sculpture": "pear"}, backend=HeadlessStudio(None, None))


if __name__ == "__main__":
    unittest.main()
