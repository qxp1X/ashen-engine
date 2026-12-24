"""Studytomy: The Moment Understanding Begins. A 55-second cinematic intro.

Six scenes keyed to the narration: a question assembles from particles, a flight
through a universe of knowledge, a mechanical book that brings ideas to life,
personalised learning paths, a brain sculpture of thousands of components, and
a pull-back that hands over to the logo reveal (composited in post).
Palette: Deep Navy #01304C, Vibrant Orange #F27B1F, Signature Red #D52927, White.
"""
from functools import lru_cache
from math import cos, pi, sin, tau

import numpy as np
from ashen_core import Mesh, box, lathe, prism, ring

DURATION = 55
ASPECT = "wide"

NAVY, ORANGE, RED, WHITE = "#01304C", "#E25A16", "#D52927", "#FFFFFF"
# ORANGE is the lit 3D material: after lighting and tone mapping it reads as the brand #F27B1F.
SCENES = (0, 7, 16, 26, 36, 46, 55)


# ---------------------------------------------------------------- helpers
def clamp(x, a=0., b=1.):
    return max(a, min(b, x))


def seg(t, a, b):
    return clamp((t - a) / (b - a))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_in_out(x):
    x = clamp(x)
    return x * x * x * (x * (6 * x - 15) + 10)


def lerp(a, b, f):
    return tuple(np.asarray(a, float) * (1 - f) + np.asarray(b, float) * f)


def path(keys, t, smooth=ease_in_out):
    """Piecewise interpolation of (time, value) keys."""
    if t <= keys[0][0]:
        return tuple(keys[0][1])
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        if t <= t1:
            return lerp(a, b, smooth((t - t0) / (t1 - t0)))
    return tuple(keys[-1][1])


def join(*meshes):
    return Mesh(np.concatenate([m.positions for m in meshes]), np.concatenate([m.normals for m in meshes]))


def _octa():
    tips = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    faces = [(4, 0, 2), (4, 2, 1), (4, 1, 3), (4, 3, 0), (5, 2, 0), (5, 1, 2), (5, 3, 1), (5, 0, 3)]
    p = tips[np.array(faces)].reshape(-1, 3)
    n = np.repeat(np.cross(p[1::3] - p[::3], p[2::3] - p[::3]), 3, axis=0)
    return p, n / np.linalg.norm(n, axis=1, keepdims=True)


OCTA = _octa()
_cube = box()
CUBE = (_cube.positions - [0, 0, .5], _cube.normals)


def batch(template, centers, sizes, spin=None):
    """One mesh of many small solids. spin rotates each about Z (radians)."""
    p, n = template
    centers = np.asarray(centers, float)
    sizes = np.asarray(sizes, float).reshape(-1, 1, 1)
    pts = np.broadcast_to(p, (len(centers),) + p.shape) * sizes
    nrm = np.broadcast_to(n, (len(centers),) + n.shape)
    if spin is not None:
        c, s = np.cos(spin)[:, None], np.sin(spin)[:, None]
        def rot(a):
            out = a.copy()
            out[..., 0] = a[..., 0] * c - a[..., 1] * s
            out[..., 1] = a[..., 0] * s + a[..., 1] * c
            return out
        pts, nrm = rot(pts), rot(nrm)
    pts = pts + centers[:, None, :]
    return Mesh(pts.reshape(-1, 3), np.array(nrm).reshape(-1, 3))


def tube(points, radius, sides=8):
    """A swept tube along a polyline, open ended."""
    P = np.asarray(points, float)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]
    P = P[keep]
    if len(P) < 2:
        P = np.vstack([P[:1], P[:1] + [0, 1e-3, 0]])
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    up = np.where(np.abs(T[:, 2:3]) > .9, [[1., 0, 0]], [[0, 0, 1.]])
    U = np.cross(T, up)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    V = np.cross(T, U)
    a = np.linspace(0, tau, sides, endpoint=False)
    N = np.cos(a)[None, :, None] * U[:, None] + np.sin(a)[None, :, None] * V[:, None]
    R = P[:, None] + radius * N
    i, j = np.meshgrid(np.arange(len(P) - 1), np.arange(sides), indexing="ij")
    k = (j + 1) % sides
    quads = np.stack([np.stack([i, j], -1), np.stack([i + 1, j], -1), np.stack([i + 1, k], -1),
                      np.stack([i, j], -1), np.stack([i + 1, k], -1), np.stack([i, k], -1)], 2).reshape(-1, 2)
    return Mesh(R[quads[:, 0], quads[:, 1]], N[quads[:, 0], quads[:, 1]])


def sticks(pairs, radius, sides=6):
    return join(*[tube(np.linspace(a, b, 2), radius, sides) for a, b in pairs])


@lru_cache(None)
def ball():
    """A light sphere for small parts (radius 1)."""
    rings = [(max(sin(pi * k / 8), .05), -cos(pi * k / 8)) for k in range(9)]
    return lathe(rings, 14)


def balls(centers, radius):
    m = ball()
    return Mesh((m.positions[None] * radius + np.asarray(centers, float)[:, None]).reshape(-1, 3),
                np.tile(m.normals, (len(centers), 1)))


# ----------------------------------------------------------- shared shapes
@lru_cache(None)
def question_points(n=1100, seed=3):
    """Targets for the particles: the hook and stem of a question mark in XZ."""
    rng = np.random.default_rng(seed)
    curve = [(1.05 * cos(a), 2.95 + 1.05 * sin(a)) for a in np.linspace(np.radians(205), np.radians(-90), 160)]
    curve += [(0, z) for z in np.linspace(1.88, 1.05, 50)]
    curve = np.array([(x, 0, z) for x, z in curve])
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    s = rng.uniform(0, lengths[-1], n)
    base = np.column_stack([np.interp(s, lengths, curve[:, k]) for k in range(3)])
    r = np.sqrt(rng.random(n)) * .2
    a = rng.uniform(0, tau, n)
    base += np.column_stack([r * cos(0) * np.cos(a), r * np.sin(a), r * np.cos(a) * .0])
    base[:, 0] += r * np.cos(a) * .6
    order = s / lengths[-1]
    start = rng.normal(size=(n, 3))
    start = start / np.linalg.norm(start, axis=1, keepdims=True) * rng.uniform(7, 15, (n, 1))
    start[:, 1] = np.abs(start[:, 1]) * .6 + 1
    return base, start, order, rng.uniform(.028, .062, n), rng.uniform(0, tau, n), rng.random(n)


@lru_cache(None)
def icosa_frame():
    g = (1 + 5 ** .5) / 2
    v = np.array([(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g),
                  (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)], float)
    v /= np.linalg.norm(v[0])
    edges = [(i, j) for i in range(12) for j in range(i + 1, 12) if abs(np.linalg.norm(v[i] - v[j]) - 1.0515) < .05]
    return join(sticks([(v[i], v[j]) for i, j in edges], .035), balls(v, .07))


@lru_cache(None)
def torus_knot(p=2, q=3):
    a = np.linspace(0, tau, 420)
    r = 1 + .42 * np.cos(q * a)
    pts = np.column_stack([r * np.cos(p * a), r * np.sin(p * a), .42 * np.sin(q * a)])
    return tube(pts, .12, 10)


@lru_cache(None)
def molecule():
    """A benzene-like ring with outward atoms, ball and stick."""
    c = np.array([(cos(k * tau / 6), sin(k * tau / 6), 0) for k in range(6)]) * .8
    h = c * 1.75
    bonds = [(c[k], c[(k + 1) % 6]) for k in range(6)] + [(c[k], h[k]) for k in range(6)]
    return sticks(bonds, .05), balls(c, .2), balls(h, .13)


@lru_cache(None)
def helix(length=7.0, turns=3.2, count=44):
    z = np.linspace(-length / 2, length / 2, count)
    a = np.linspace(0, turns * tau, count)
    s1 = np.column_stack([np.cos(a), np.sin(a), z])
    s2 = np.column_stack([np.cos(a + pi), np.sin(a + pi), z])
    rungs = sticks([(s1[k] * .92, s2[k] * .92) for k in range(0, count, 2)], .035)
    back1 = tube(np.column_stack([np.cos(np.linspace(0, turns * tau, 200)), np.sin(np.linspace(0, turns * tau, 200)),
                                  np.linspace(-length / 2, length / 2, 200)]), .05)
    back2 = tube(np.column_stack([np.cos(np.linspace(pi, pi + turns * tau, 200)),
                                  np.sin(np.linspace(pi, pi + turns * tau, 200)),
                                  np.linspace(-length / 2, length / 2, 200)]), .05)
    return balls(s1, .17), balls(s2, .17), join(rungs, back1, back2)


def _slab(poly, depth=.32):
    return prism(poly, depth)


@lru_cache(None)
def letter(ch):
    """Block letters about one metre tall in XZ, extruded along Y."""
    w = .2
    if ch == "A":
        return join(_slab([(-.5, 0), (-.28, 0), (.02, 1), (-.18, 1)]), _slab([(.28, 0), (.5, 0), (.18, 1), (-.02, 1)]),
                    _slab([(-.25, .3), (.25, .3), (.22, .44), (-.22, .44)]))
    if ch == "B":
        parts = [_slab([(-.42, 0), (-.42 + w, 0), (-.42 + w, 1), (-.42, 1)])]
        for z0, z1, x1 in ((0, .52, .38), (.48, 1, .3)):
            parts += [_slab([(-.3, z0), (x1 - .1, z0), (x1 - .1, z0 + w * .8), (-.3, z0 + w * .8)]),
                      _slab([(-.3, z1 - w * .8), (x1 - .1, z1 - w * .8), (x1 - .1, z1), (-.3, z1)]),
                      _slab([(x1 - .15, z0 + .06), (x1 + .05, z0 + .16), (x1 + .05, z1 - .16), (x1 - .15, z1 - .06)])]
        return join(*parts)
    if ch == "C":
        parts = []
        for k in range(9):
            a0, a1 = np.radians(50 + k * 29), np.radians(50 + (k + 1) * 29 + 1)
            o, i = .5, .3
            parts.append(_slab([(i * cos(a0), .5 + i * sin(a0)), (o * cos(a0), .5 + o * sin(a0)),
                                (o * cos(a1), .5 + o * sin(a1)), (i * cos(a1), .5 + i * sin(a1))][::-1]))
        return join(*parts)
    if ch == "pi":
        return join(_slab([(-.5, .78), (.5, .78), (.5, .96), (-.5, .96)]),
                    _slab([(-.3, 0), (-.13, 0), (-.13, .8), (-.3, .8)]), _slab([(.13, 0), (.3, 0), (.3, .8), (.13, .8)]))
    if ch == "sigma":
        return join(_slab([(-.4, 0), (.45, 0), (.45, .18), (-.4, .18)]), _slab([(-.4, .82), (.45, .82), (.45, 1), (-.4, 1)]),
                    _slab([(-.08, .5), (.14, .5), (-.16, .82), (-.4, .82)]), _slab([(-.4, .18), (-.16, .18), (.14, .5), (-.08, .5)]))
    if ch == "+":
        return join(_slab([(-.5, .41), (.5, .41), (.5, .59), (-.5, .59)]), _slab([(-.09, 0), (.09, 0), (.09, 1), (-.09, 1)]))
    raise ValueError(ch)


def brain_surface(d):
    """Map unit directions to a stylised brain: frontal lobe at -X, cerebellum low at +X."""
    side = np.where(d[:, 1] >= 0, 1., -1.)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    fold = np.sin(11 * (x + .25 * np.sin(5 * z + 3 * side))) * np.sin(9 * (z + .2 * np.sin(6 * x)))
    r = 1 + .045 * np.sign(fold) * np.abs(fold) ** .5
    zz = np.where(z < 0, z * (.72 + .18 * np.exp(-((x + .1) / .45) ** 2)), z * (1 + .1 * np.clip(-x, 0, 1)))
    p = np.column_stack([2.3 * x * r, (1.0 * y * r) + .1 * side, 1.5 * zz * r])
    return p, fold


@lru_cache(None)
def _icosa_vertices():
    g = (1 + 5 ** .5) / 2
    v = np.array([(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g),
                  (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)], float)
    v /= np.linalg.norm(v[0])
    edges = {(i, j) for i in range(12) for j in range(i + 1, 12) if abs(np.linalg.norm(v[i] - v[j]) - 1.0515) < .05}
    return v, edges


@lru_cache(None)
def buckyball():
    """A carbon-60 cage: atoms and bonds of a truncated icosahedron, radius about one."""
    v, edges = _icosa_vertices()
    at = lambda i, j: v[i] + (v[j] - v[i]) / 3
    bonds = [(at(i, j), at(j, i)) for i, j in edges]
    for i in range(12):
        near = [j for j in range(12) if (min(i, j), max(i, j)) in edges]
        for a in near:
            for b in near:
                if a < b and (a, b) in edges:
                    bonds.append((at(i, a), at(i, b)))
    atoms = np.unique(np.round(np.array([p for b in bonds for p in b]), 6), axis=0)
    scale = 1 / np.linalg.norm(atoms[0])
    return sticks([(a * scale, b * scale) for a, b in bonds], .035, 6), balls(atoms * scale, .075)


@lru_cache(None)
def nanotube(rings=14, around=10, radius=.5, step=.2):
    """A rolled lattice tube along Z, centred on the origin."""
    atom = lambda m, n: np.array([radius * cos(tau * (n + .5 * (m % 2)) / around),
                                  radius * sin(tau * (n + .5 * (m % 2)) / around), (m - rings / 2) * step])
    bonds, atoms = [], []
    for m in range(rings):
        for n in range(around):
            atoms.append(atom(m, n))
            if m + 1 < rings:
                bonds += [(atom(m, n), atom(m + 1, n)), (atom(m, n), atom(m + 1, n - 1 + (m % 2)))]
    return sticks(bonds, .022, 5), balls(np.array(atoms), .05)


@lru_cache(None)
def flat_ring(inner, outer, pieces=96, depth=.03):
    """A flat annulus in the XY plane, like Saturn's rings."""
    parts = []
    for k in range(pieces):
        a0, a1 = tau * k / pieces, tau * (k + 1.02) / pieces
        parts.append(_slab([(inner * cos(a0), inner * sin(a0)), (outer * cos(a0), outer * sin(a0)),
                            (outer * cos(a1), outer * sin(a1)), (inner * cos(a1), inner * sin(a1))][::-1], depth))
    m = join(*parts)
    turn = lambda a: np.column_stack([a[:, 0], -a[:, 2], a[:, 1]])
    return Mesh(turn(m.positions) + [0, 0, 0], turn(m.normals))


def icosphere(level=5):
    """Unit sphere vertices and triangles by repeated subdivision of an icosahedron."""
    g = (1 + 5 ** .5) / 2
    v = [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g),
         (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    verts = [np.array(x, float) / np.linalg.norm(x) for x in v]
    for _ in range(level):
        cache, out = {}, []
        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = out
    return np.array(verts), np.array(f)


def brain_gyri(d):
    """Rounded, winding folds like the logo's lobes, instead of a grid of stripes."""
    side = np.where(d[:, 1] >= 0, 1., -1.)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    fold = (np.sin(6.5 * x + 2.2 * np.sin(3.1 * z + 1.7 * side) + 1.1 * np.sin(2.3 * y))
            + .85 * np.sin(7.5 * z + 1.9 * np.sin(3.7 * x + side) + .6)
            + .35 * np.sin(11 * (x + z) + 2 * side))
    fold /= 2.2
    r = 1 + .03 * np.tanh(2.0 * fold)
    zz = np.where(z < 0, z * (.72 + .18 * np.exp(-((x + .1) / .45) ** 2)), z * (1 + .1 * np.clip(-x, 0, 1)))
    gap = .07 * np.exp(-(y / .09) ** 2)  # the cleft between the two halves
    p = np.column_stack([2.3 * x * r, (1.0 * y * r) + .1 * side, 1.5 * zz * r * (1 - gap)])
    return p, fold


@lru_cache(None)
def brain_sculpture():
    """The assembled brain as smooth sculpted surfaces: raised folds and the grooves between them."""
    d, faces = icosphere(5)
    keep_v = ~((d[:, 2] < -.45) & (d[:, 0] > .35))
    pts, fold = brain_gyri(d)
    # Deeper, rounder folds than the particle targets, for a sculpted look.
    tri = pts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(pts)
    for k in range(3):
        np.add.at(vn, faces[:, k], n)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9
    ok = keep_v[faces].all(axis=1)
    ridge = ok  # one glossy surface; occlusion and reflections draw the grooves
    groove = (~ridge) & ok
    def mesh(sel):
        if not sel.any():
            return None
        idx = faces[sel].ravel()
        return Mesh(pts[idx], vn[idx])
    # Cerebellum and brain stem.
    c, cf = icosphere(3)
    cp = np.column_stack([1.35 + .8 * c[:, 0], .85 * c[:, 1], -.85 + .5 * c[:, 2] * (1 + .06 * np.sin(c[:, 2] * 30))])
    ctri = cp[cf]
    cn = np.cross(ctri[:, 1] - ctri[:, 0], ctri[:, 2] - ctri[:, 0])
    cvn = np.zeros_like(cp)
    for k in range(3):
        np.add.at(cvn, cf[:, k], cn)
    cvn /= np.linalg.norm(cvn, axis=1, keepdims=True) + 1e-9
    cereb = Mesh(cp[cf.ravel()], cvn[cf.ravel()])
    # Raised lobes like the logo's: thick rounded ribbons that sweep front to back
    # over a dark body, each ending in a ball.
    ribbons, tips = [], []
    for side in (-1., 1.):
        for k, (phi0, th0, th1) in enumerate(((.18, .16, .80), (.50, .12, .86), (.84, .15, .80), (1.16, .20, .72), (1.46, .22, .70), (1.78, .26, .62), (2.08, .32, .55))):
            th = np.linspace(np.pi * th0, np.pi * th1, 80)
            phi = phi0 + .22 * np.sin(3.3 * th + 1.7 * k + side) + .08 * np.sin(9 * th + k)
            ring = np.sin(th)
            d = np.column_stack([-np.cos(th), side * ring * np.sin(phi), ring * np.cos(phi)])
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            q, _ = brain_gyri(d)
            q = q * 1.035
            cut = 30 + 7 * k  # break each fold in two, like the logo's separate lobes
            for part in (q[:cut], q[cut + 6:]):
                rad = max(.11, .19 - .012 * k)
                ribbons.append(tube(part, rad, 12))
                ribbons.append(balls(np.array([part[0], part[-1]]), rad * 1.02))
    lobes = join(*ribbons)
    # The logo's stem: two strokes meeting in a V below the brain.
    stem = join(tube(np.array([(.75, 0, -1.0), (.35, 0, -2.2), (.15, 0, -3.0)]), .11, 12),
                tube(np.array([(.05, 0, -.8), (.1, 0, -2.0), (.15, 0, -3.0)]), .11, 12))
    return mesh(ridge), lobes, cereb, stem


@lru_cache(None)
def brain_targets(n=5600, seed=11):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(int(n * 1.25), 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    keep = ~((d[:, 2] < -.45) & (d[:, 0] > .35))  # the cerebellum sits there instead
    d = d[keep][:n - 900]
    pts, fold = brain_surface(d)
    c = rng.normal(size=(700, 3))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    cereb = np.column_stack([1.35 + .8 * c[:, 0], .85 * c[:, 1], -.85 + .5 * c[:, 2] * (1 + .06 * np.sin(c[:, 2] * 30))])
    s_ = rng.random(200)
    a_ = rng.uniform(0, tau, 200)
    stem = np.column_stack([.55 + .25 * s_ + .28 * np.cos(a_), .28 * np.sin(a_), -.9 - 1.0 * s_])
    pts = np.vstack([pts, cereb, stem])
    fold = np.r_[fold, np.sin(c[:, 2] * 30), np.zeros(200)]
    m = len(pts)
    start = rng.normal(size=(m, 3))
    start = start / np.linalg.norm(start, axis=1, keepdims=True) * rng.uniform(8, 20, (m, 1))
    start[:, 2] = np.abs(start[:, 2]) * .4 + .4
    return pts, start, rng.uniform(.07, .11, m), rng.uniform(0, tau, m), rng.random(m), fold


@lru_cache(None)
def brain_paths(seed=5):
    """Thin circuit traces over the front of the brain: short runs with sharp turns, like the logo's lines."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(10):
        d = np.array([rng.uniform(-1, -.25), rng.uniform(-.8, .8), rng.uniform(-.1, .9)])
        d /= np.linalg.norm(d)
        head = rng.normal(size=3)
        pts = []
        for i in range(70):
            if i % 18 == 0:
                head = head + rng.normal(size=3) * 1.2
            head = head - head.dot(d) * d
            head /= np.linalg.norm(head)
            d = d + .022 * head
            d /= np.linalg.norm(d)
            pts.append(d.copy())
        q, _ = brain_gyri(np.array(pts))
        out.append(q * 1.04)
    return out


@lru_cache(None)
def page_fan(W, D, height, side=1, sheets=12):
    """Pages of an open book: thin sheets that rise from the spine and curve flat, slightly fanned."""
    xs = np.linspace(0, 1, 28)
    ys = np.linspace(-.5, .5, 2)
    meshes = []
    for k in range(sheets):
        f = (k + 1) / sheets
        h = height * f
        reach = W * (1 - .025 * (sheets - k))
        z = h * (1 - np.exp(-7 * xs)) * (1 - .25 * xs) + .02 * f * np.sin(xs * pi)
        x = side * xs * reach
        P = np.array([[(x[i], ys[j] * D * (1 - .01 * (sheets - k)), z[i]) for j in range(2)] for i in range(len(xs))])
        tri = []
        for i in range(len(xs) - 1):
            a, b, c, d = P[i, 0], P[i + 1, 0], P[i + 1, 1], P[i, 1]
            tri += [a, b, c, a, c, d] if side > 0 else [a, c, b, a, d, c]
        tri = np.array(tri)
        n = np.cross(tri[1::3] - tri[::3], tri[2::3] - tri[::3])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        n = np.repeat(n, 3, axis=0)
        meshes.append(Mesh(np.vstack([tri, tri[:, :][::-1]]), np.vstack([n, -n[::-1]])))
    return join(*meshes)


@lru_cache(None)
def cube_frame():
    """Edges of a unit cube as rods with balls at the corners."""
    v = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(v[i] != v[j]) == 1]
    return join(sticks([(v[i], v[j]) for i, j in edges], .045, 8), balls(v, .1))


@lru_cache(None)
def city(seed=9):
    """A field of dark blocks on the far plain, like a city at dusk."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(-60, 61, 2.4), np.arange(34, 110, 2.4))
    pts = np.column_stack([gx.ravel(), gy.ravel()]) + rng.uniform(-.5, .5, (gx.size, 2))
    keep = np.abs(pts[:, 0]) > 4 + .15 * (pts[:, 1] - 34)
    pts = pts[keep]
    heights = rng.gamma(2.0, .5, len(pts)) * (1 + .02 * (pts[:, 1] - 34))
    p, n = CUBE
    tiles = np.broadcast_to(p, (len(pts),) + p.shape).copy()
    tiles[..., 0] *= .95
    tiles[..., 1] *= .95
    tiles[..., 2] = (tiles[..., 2] + .5) * heights[:, None]
    tiles[..., :2] += pts[:, None, :]
    return Mesh(tiles.reshape(-1, 3), np.broadcast_to(n, (len(pts),) + n.shape).reshape(-1, 3))


# ---------------------------------------------------------------- scenes
def sky_navy(s, deep=1.0, stars=.5, fog=.012, power=2.0, direction=(-.45, -.6, .62)):
    s.light(direction, power, (1, .9, .78), ambient=.32, fog=fog,
            horizon=(.03, .23 * deep + .02, .36 * deep + .03), zenith=(.002, .07, .13), stars=stars)


def scene1(s, t):
    """00:00-07:00 The spark of curiosity."""
    sky_navy(s, stars=.55, fog=.006)
    dot = (0, 0, .32 + .05 * sin(t * 1.7))
    s.add("sphere", ORANGE, dot, .46, (0, 0, 40 * t), metallic=1, roughness=.1, emission=.04, tag=1, name="spark")
    s.add("ring", WHITE, dot, .55, (70, 10, 30 * t), tube=.006, emission=2.2, metallic=1, tag=1, shadow=False)
    base, start, order, size, spin, kind = question_points()
    delay = .5 + order * 2.6
    f = np.array([ease_in_out(seg(t, d, d + 2.2)) for d in delay])[:, None]
    swirl = (1 - f[:, 0]) * 2.4
    c, sn = np.cos(swirl), np.sin(swirl)
    flown = start.copy()
    flown[:, 0], flown[:, 1] = start[:, 0] * c - start[:, 1] * sn, start[:, 0] * sn + start[:, 1] * c
    shimmer = .03 * np.sin(t * 3 + spin)[:, None] * f
    pts = flown * (1 - f) + base * f + shimmer
    grow = np.clip(.4 + 1.2 * f[:, 0], 0, 1) * size
    orange = kind < .55
    red = (kind >= .55) & (kind < .7)
    s.add(batch(OCTA, pts[orange], grow[orange], spin[orange] + t), ORANGE, metallic=.9, roughness=.25,
          emission=.1, tag=1, name="question")
    s.add(batch(OCTA, pts[red], grow[red], spin[red] + t), RED, metallic=.9, roughness=.25, emission=.1, tag=1)
    orange = kind < .7
    s.add(batch(OCTA, pts[~orange], grow[~orange] * .8, spin[~orange] - t), WHITE, metallic=.6, roughness=.3,
          emission=1.1, tag=1, shadow=False, name="sparkles")
    if t < 5.7:
        eye = path([(0, (.9, -4.2, .75)), (2.4, (.6, -6.0, 1.1)), (5.7, (-.5, -9.6, 2.0))], t)
    else:  # Rush into the hollow of the question mark.
        eye = lerp((-.5, -9.6, 2.0), (0, -.2, 2.95), seg(t, 5.7, 7.0) ** 2.4)
    aim = path([(0, (0, 0, .9)), (2.4, (0, 0, 1.5)), (5.7, (0, 0, 2.05)), (7.0, (0, 3, 2.95))], t)
    s.camera(eye, aim, 38 + 24 * ease(seg(t, 6.0, 7)))


def scene2(s, t):
    """00:07-16:00 A universe of knowledge, along a corridor in +Y."""
    u = t - 7
    sky_navy(s, deep=.8, stars=.9, fog=.05, direction=(.3, -.7, .65))
    y = 52 * (.08 * u + .92 * ease_in_out(u / 9.4)) / (.08 * 9 + .92 * ease_in_out(9 / 9.4))
    sway = .8 * sin(u * .55)
    s.camera((sway, y - 2, 1.0 + .35 * sin(u * .4)), (sway * .6, y + 8, 1.15), 46 - 6 * ease(seg(u, 0, 1.5)))
    knots = (
        ("icosa", (-2.6, 7, 1.6)), ("planets", (3.6, 11, 1.0)), ("dna", (-3.2, 15, 1.2)),
        ("A", (2.6, 18.5, .2)), ("molecule", (-2.4, 22, 2.2)), ("knot", (2.8, 26, 1.6)),
        ("B", (-3.0, 30, .1)), ("pi", (2.4, 33.5, 1.8)), ("planets", (-3.8, 37, 1.4)),
        ("icosa", (3.0, 41, .9)), ("C", (-2.6, 45, .4)), ("molecule", (2.6, 49, 2.0)),
        ("dna", (3.4, 54, 1.0)), ("knot", (-3.0, 58, 1.8)), ("A", (-.4, 66, 1.0)),
    )
    for k, (kind, p) in enumerate(knots):
        spin = 25 * u + 40 * k
        if kind == "icosa":
            s.add(icosa_frame(), ORANGE if k % 2 else WHITE, p, 1.6, (spin * .7, 20, spin), metallic=.95,
                  roughness=.2, emission=.25, tag=3)
        elif kind == "knot":
            s.add(torus_knot(), ORANGE, p, 1.15, (60 + spin * .4, 0, spin), metallic=1, roughness=.18, tag=3)
        elif kind == "planets":
            s.add("sphere", ORANGE, p, .62, (0, 0, spin), emission=.9, metallic=.4, tag=4)
            for j, (r, sp, col) in enumerate(((1.35, 1.3, WHITE), (2.0, .8, RED), (2.6, .55, "#7fb4d6"))):
                a = sp * u + j * 2.1 + k
                s.add("ring", WHITE, p, r, (16, 0, 0), tube=.01, emission=.8, shadow=False, tag=3)
                s.add("sphere", col, (p[0] + r * cos(a), p[1] + r * sin(a) * .96, p[2] + r * sin(a) * .28),
                      .13 + .05 * j, metallic=.5, roughness=.35, tag=3)
        elif kind == "dna":
            a, b, c = helix()
            rot = (0, 0, 60 * u + k * 30)
            s.add(a, ORANGE, p, .85, rot, metallic=.8, roughness=.25, emission=.15, tag=3)
            s.add(b, RED, p, .85, rot, metallic=.8, roughness=.25, emission=.15, tag=3)
            s.add(c, WHITE, p, .85, rot, metallic=.7, roughness=.3, tag=3)
        elif kind == "molecule":
            st, c1, h1 = molecule()
            rot = (spin * .6, 35, spin)
            s.add(st, WHITE, p, 1.3, rot, metallic=.8, roughness=.3, tag=3)
            s.add(c1, "#2a5a7c", p, 1.3, rot, metallic=.9, roughness=.2, tag=3)
            s.add(h1, ORANGE, p, 1.3, rot, metallic=.6, roughness=.3, emission=.2, tag=3)
        else:
            colour = RED if kind == "pi" else (WHITE if k % 3 else ORANGE)
            s.add(letter(kind), colour, p, 1.5 if kind == "pi" else 2.2, (0, 0, -25 + 30 * sin(u * .5 + k)),
                  metallic=.9, roughness=.16, emission=.08, tag=3)
    # A ringed planet, a carbon cage and a lattice tube drift past early in the flight.
    sat = (7.6, 40.0, 2.6)
    s.add("sphere", "#e9a35a", sat, 1.7, (0, 0, 8 * u), metallic=.2, roughness=.45, emission=.05, tag=3)
    tilt = (-18, 14, 0)
    for inner, outer, col in ((2.2, 2.8, "#f1e3cf"), (2.9, 3.1, ORANGE), (3.2, 3.7, "#c9d6e2")):
        s.add(flat_ring(inner, outer), col, sat, 1, tilt, metallic=.5, roughness=.3, emission=.06, tag=3)
    for pos, size, rot in (((1.7, 5.2, 2.6), .75, (20 * u, 15, 30 * u)), ((-1.9, 40, 2.4), .9, (25 * u, 0, 18 * u))):
        bonds, atoms = buckyball()
        s.add(bonds, "#24435c", pos, size, rot, metallic=.8, roughness=.25, tag=3)
        s.add(atoms, WHITE, pos, size, rot, metallic=.6, roughness=.25, emission=.08, tag=3)
    bonds, atoms = nanotube()
    for pos, rot in (((1.1, 7.6, .4), (60, 0, 40 + 22 * u)), ((-2.2, 27, 2.6), (75, 0, -30 + 18 * u))):
        s.add(bonds, "#2a5a7c", pos, 1.1, rot, metallic=.85, roughness=.22, tag=3)
        s.add(atoms, WHITE if pos[1] < 10 else ORANGE, pos, 1.1, rot, metallic=.6, roughness=.25, emission=.1, tag=3)
    # Dust of light that streams past the camera.
    rng = np.random.default_rng(21)
    dust = rng.uniform([-9, 0, -3], [9, 70, 6], (700, 3))
    s.add(batch(OCTA, dust, rng.uniform(.01, .025, 700)), WHITE, emission=2.0, shadow=False, tag=3)


def hinged(hinge, angle, offset):
    """Position for a mesh whose origin sits at offset from a hinge on the Y axis, turned by angle."""
    r = np.radians(angle)
    x, y, z = offset
    return (hinge[0] + x * cos(r) + z * sin(r), hinge[1] + y, hinge[2] - x * sin(r) + z * cos(r))


def scene3(s, t):
    """00:16-26:00 Learning comes alive: a mechanical book opens and ideas rise from it."""
    sky_navy(s, deep=.9, stars=.45, fog=.018, direction=(-.35, -.55, .76), power=1.9)
    s.water(-.02, color="#011a2b", tag=6)
    open_ = ease_in_out(seg(t, 16.3, 18.3))
    ta = t + 1.5  # ideas rise sooner, as in the reference
    W, D, T, P = 2.5, 3.3, .1, .32
    z0 = .3
    s.add("cylinder", NAVY, (0, 0, -.02), (3.7, 3.7, .32), metallic=.6, roughness=.3, tag=3)
    s.add("ring", ORANGE, (0, 0, .3), 3.7, tube=.018, emission=.5, metallic=1, tag=3, shadow=False)
    # Right half: cover and page block, fixed.
    s.add(box(W, D, T), NAVY, (W / 2, 0, z0), metallic=.6, roughness=.3, tag=3, name="cover")
    s.add(page_fan(W * .95, D * .94, P), "#a89c88", (0, 0, z0 + T), roughness=.7, tag=2, shadow=True)
    for y in (-D / 2, D / 2):
        s.add(box(W, .07, .05), ORANGE, (W / 2, y, z0 + T * .4), metallic=1, roughness=.2, tag=3)
    # Left half turns about the spine, from closed (180) to open (0).
    angle = 180 * (1 - open_)
    hinge = (0, 0, z0)
    s.add(box(W, D, T), NAVY, hinged(hinge, angle, (-W / 2, 0, 0)), 1, (0, angle, 0), metallic=.6, roughness=.3, tag=3)
    s.add(page_fan(W * .95, D * .94, P, -1), "#a89c88", hinged(hinge, angle, (0, 0, T)), 1, (0, angle, 0),
          roughness=.7, tag=2)
    for y in (-D / 2, D / 2):
        s.add(box(W, .07, .05), ORANGE, hinged(hinge, angle, (-W / 2, y, T * .4)), 1, (0, angle, 0), metallic=1, tag=3)
    # Brass gears along the spine.
    for k in range(5):
        yk = -D / 2 + (k + .5) * D / 5
        s.add("ring", ORANGE, (0, yk, z0 + .2), .17, (90, 0, 0), tube=.045, metallic=1, roughness=.2, tag=3)
        s.add(box(.06, .3, .06), WHITE, (0, yk, z0 + .2), 1, (0, 120 * t * (1 if k % 2 else -1), 0), metallic=1, tag=3)
    # Loose pages flutter from right to left as the book opens.
    top = z0 + T + P
    for k in range(7):
        f = ease_in_out(seg(ta, 18.4 + k * .28, 19.9 + k * .28))
        if f <= 0 or f >= 1:
            continue
        ang = 180 * f
        s.add(box(W * .93, D * .9, .01), "#c9bfad", hinged((0, 0, top), ang, (W * .93 / 2, 0, 0)), 1, (0, ang, 0),
              roughness=.8, emission=.06, tag=2, shadow=False)
    glow = ease(seg(ta, 18.6, 20.0))
    lift = ease(seg(ta, 19.0, 21.6))
    if ta > 18.6:
        s.add("sparks", ORANGE, (0, 0, top), (1.4, 1.2, 1.2), count=600, emission=2.2 * glow, shadow=False, tag=1, seed=4)
    # Geometric plates assemble into a cube over the left page.
    gx, gz = -1.3, top + .7 + 1.1 * lift
    for k, (off, rot) in enumerate((((0, 0, -.5), (0, 0, 0)), ((0, 0, .5), (0, 0, 0)), ((.5, 0, 0), (0, 90, 0)),
                                    ((-.5, 0, 0), (0, 90, 0)), ((0, .5, 0), (90, 0, 0)), ((0, -.5, 0), (90, 0, 0)))):
        f = ease_in_out(seg(ta, 19.4 + k * .3, 20.8 + k * .3))
        if f <= 0:
            continue
        pos = np.array(off) * (.62 + 1.6 * (1 - f)) - [0, 0, .5 * (1 - f)]
        r = np.radians(30 * t)
        pos = (pos[0] * cos(r) - pos[1] * sin(r), pos[0] * sin(r) + pos[1] * cos(r), pos[2])
        s.add(box(1.1, 1.1, .06), ORANGE if k % 2 else WHITE, (gx + pos[0] * .55, pos[1] * .55, gz + pos[2] * .55 - .03), .5 * f + .01,
              (rot[0], rot[1], rot[2] + 30 * t), metallic=.9, roughness=.22, tag=3)
    pyr = prism([(-.5, 0), (.5, 0), (0, .9)], .9)
    py = ease(seg(ta, 20.6, 22.6))
    if py > 0:
        s.add(pyr, RED, (-1.5, -1.25, top + .1 + 1.2 * py), .55 * py + .01, (0, 0, 40 * t), metallic=.8, roughness=.25, tag=3)
    # A planet with orbiting moons over the right page.
    pl = ease(seg(ta, 19.6, 22.0))
    if pl > 0:
        px, pz = 1.35, top + .5 + 1.4 * pl
        s.add("sphere", ORANGE, (px, 0, pz), .5 * pl + .01, (0, 0, 30 * t), emission=.35, metallic=.4, tag=4)
        s.add("ring", WHITE, (px, 0, pz), .9 * pl + .02, (72, 12, 0), tube=.012, emission=.9, shadow=False, tag=3)
        for j in range(2):
            a = 1.6 * t + j * pi
            rr = (1.1 + .35 * j) * pl + .01
            s.add("sphere", WHITE if j else RED, (px + rr * cos(a), rr * sin(a) * .5, pz + rr * sin(a) * .86),
                  .11 * pl + .01, metallic=.6, tag=3)
    # Letters and small solids lift off the pages.
    for k, (kind, col, x, y, h, size) in enumerate((("B", "#8fb4cc", -1.1, -.7, 1.5, .55), ("A", ORANGE, -.35, -1.0, 1.1, .5),
                                                    ("pi", "#8fb4cc", 1.6, .9, 1.3, .4), ("sigma", RED, -2.3, .4, 2.8, .5))):
        f = ease(seg(ta, 19.8 + .35 * k, 22.4 + .35 * k))
        if f > 0:
            s.add(letter(kind), col, (x, y, top + .05 + h * f), size * f + .01, (0, 0, -20 + 15 * sin(t * .6 + k)),
                  metallic=.85, roughness=.2, emission=.05, tag=3)
    for k, (x, y, h, col) in enumerate(((2.0, -1.2, 2.5, ORANGE), (-2.1, -1.4, 3.1, "#5f7f96"), (2.4, .6, 2.0, RED))):
        f = ease(seg(ta, 20.2 + .4 * k, 22.8 + .4 * k))
        if f > 0:
            s.add(batch(OCTA, [[0, 0, 0]], [1]), col, (x, y, top + h * f), (.3 if k != 1 else .4) * f + .01,
                  (35 * t + 40 * k, 30, 20 * t), metallic=.85, roughness=.22, emission=.05, tag=3)
    # A molecule turns above the spine.
    mo = ease(seg(ta, 20.4, 23.0))
    if mo > 0:
        st, c1, h1 = molecule()
        mz = top + .6 + 2.0 * mo
        rot = (30 * t, 40, 50 * t)
        m = .55 * mo + .01
        s.add(st, WHITE, (0, .9, mz), m, rot, metallic=.8, tag=3)
        s.add(c1, "#2a5a7c", (0, .9, mz), m, rot, metallic=.9, roughness=.2, tag=3)
        s.add(h1, ORANGE, (0, .9, mz), m, rot, metallic=.6, emission=.2, tag=3)
    eye = path([(16, (-1.0, -8.8, 6.2)), (19.2, (-2.6, -5.6, 2.3)), (22.6, (1.8, -6.8, 2.7)), (26, (5.2, -3.8, 3.0))], t)
    aim = path([(16, (0, 0, .6)), (19.2, (0, 0, 1.5)), (22.6, (-.2, 0, 1.8)), (26, (.4, .3, 2.1))], t)
    s.camera(eye, aim, 40)


@lru_cache(None)
def routes():
    """Branching light paths over the plain; route 2 is the personalised one."""
    rng = np.random.default_rng(9)
    out = []
    for k, (bend, end) in enumerate(((-.9, (-16, 36)), (-.4, (-7, 42)), (.15, (3, 46)), (.7, (12, 40)),
                                     (1.1, (19, 30)))):
        s = np.linspace(0, 1, 160)
        x = end[0] * s + 3.2 * bend * np.sin(s * pi * 1.3) + .6 * np.sin(s * 11 + k)
        y = end[1] * s ** .92
        out.append(np.column_stack([x, y, np.full_like(s, .06)]))
    return out


def scene4(s, t):
    """00:26-36:00 Designed around you: illuminated paths across a landscape."""
    u = seg(t, 26.6, 35.0)
    sky_navy(s, deep=1.1, stars=.3, fog=.02, direction=(.08, .99, .07), power=2.2)
    s.add(box(140, 140, .1), "#021f33", (0, 30, -.1), roughness=.2, metallic=.35, tag=5, shadow=False)
    s.add(city(), "#06182a", (0, 0, 0), 1, metallic=.7, roughness=.3, tag=6, shadow=False)
    paths = routes()
    for k, p in enumerate(paths):
        if k == 2:
            continue
        reveal = ease(seg(t, 26.2 + .25 * k, 28.0 + .25 * k))
        n = max(2, int(len(p) * reveal))
        s.add(tube(p[:n], .05, 6), RED if k % 2 else WHITE, emission=1.0 if k % 2 else .7, shadow=False, tag=3)
    chosen = paths[2]
    total = len(chosen) - 1
    pos_f = ease_in_out(u) * total
    i = int(pos_f)
    head = chosen[min(i, total)] + (chosen[min(i + 1, total)] - chosen[min(i, total)]) * (pos_f - i)
    s.add(tube(chosen, .06, 6), "#5a6f80", emission=.4, shadow=False, tag=3)
    if i >= 1:
        s.add(tube(np.vstack([chosen[:i + 1], head]), .11, 8), ORANGE, emission=3.2, shadow=False, tag=3)
    s.add("sphere", ORANGE, head + [0, 0, .42], .38, (0, 0, 200 * t), metallic=.9, roughness=.2, emission=1.2,
          tag=1, name="learner")
    s.add("ring", WHITE, head + [0, 0, .42], .62, (90, 0, 120 * t), tube=.01, emission=2, shadow=False, tag=1)
    # Structures unlock as the learner arrives: each more complex than the last.
    nodes = (.18, .42, .66, .9)
    for k, at in enumerate(nodes):
        node = chosen[int(at * total)]
        f = ease_in_out(seg(pos_f / total, at - .04, at + .06))
        if f <= 0:
            s.add("cylinder", "#203a4f", node, (.6, .6, .08), emission=.2, tag=3, shadow=False)
            continue
        base = node + [1.6 if k % 2 else -1.6, 0, 0]
        s.add("cylinder", ORANGE, base, (.75, .75, .1), emission=1.5 * f, metallic=1, tag=3)
        h = 2.2 * f
        if k == 0:
            s.add(cube_frame(), WHITE, base + [0, 0, .1 + .55 * f], .55 * f + .01, (0, 0, 30 * t), metallic=.95,
                  roughness=.15, tag=3)
            s.add(batch(OCTA, [(0, 0, 0)], [1.]), RED, base + [0, 0, .1 + .55 * f], .34 * f + .01, (20, 35, -40 * t),
                  metallic=.85, roughness=.2, tag=3)
        elif k == 1:
            for j in range(3):
                s.add(box(), ORANGE if j % 2 else WHITE, base + [0, 0, .1 + j * .62 * f], .55 * f + .01,
                      (0, 0, 25 * t * (1 if j % 2 else -1) + j * 15), metallic=.9, tag=3)
        elif k == 2:
            s.add("cylinder", WHITE, base + [0, 0, .1], (.12, .12, h + .01), metallic=1, tag=3)
            for j in range(4):
                s.add("ring", ORANGE, base + [0, 0, .5 + j * .5 * f], .55 - .08 * j, (60 + 20 * j, 0, 90 * t + j * 40),
                      tube=.03, metallic=1, emission=.6, tag=3)
        else:
            s.add(icosa_frame(), WHITE, base + [0, 0, 1.4 * f], 1.0 * f + .01, (40 * t, 20, 30 * t), metallic=.95,
                  emission=.4, tag=3)
            s.add(torus_knot(), ORANGE, base + [0, 0, 1.4 * f], .5 * f + .01, (70, 0, -50 * t), metallic=1, tag=3)
    lead = head + [0, 0, .4]
    behind = chosen[max(0, i - 22)] + [0, 0, 0]
    eye = lerp(behind + [-3.2, -6.5, 3.6], behind + [-2.0, -4.0, 2.4], ease(u))
    if t > 34.0:
        eye = lerp(eye, (2, -6, 18), ease(seg(t, 34.0, 36.0)))
    s.camera(eye, lead + [0, 4, 0], 46)


def scene5(s, t, settle=0.0):
    """00:36-46:00 Thousands of components converge into a brain over polished navy."""
    az = path([(36, (-120,)), (40, (-75,)), (43, (-40,)), (46, (-12,))], t)[0] if t < 46 else \
        lerp((-12,), (-90,), ease_in_out(seg(t, 46, 49.6)))[0]
    a = np.radians(az)
    # The sun sits low behind the brain, whichever way the camera turns.
    sun = a + np.radians(22)  # the sun sits low beside the brain, not behind it
    sky_navy(s, deep=.9, stars=.25, fog=.014, direction=(-cos(sun) * .999, -sin(sun) * .999, .015), power=2.4)
    s.water(0, color="#011a2c", tag=6)
    s.add(city(), "#06182a", (0, 0, 0), (1, 1, .45), (0, 0, az + 90), metallic=.7, roughness=.3, tag=6, shadow=False)
    for k, (r, c, e) in enumerate(((3.2, ORANGE, .8), (5.4, WHITE, .35), (8.0, ORANGE, .55), (11.5, WHITE, .25))):
        s.add("ring", c, (0, 0, .02), r, (0, 0, 0), tube=.022 / r, emission=e, metallic=1, tag=7, shadow=False)
    centre = np.array([0, 0, 3.0])
    pts, start, size, spin, kind, fold = brain_targets()
    delay = 35.9 + kind * 2.8
    f = np.clip((t - delay) / 2.4, 0, 1)
    f = f * f * f * (f * (6 * f - 15) + 10)
    swirl = (1 - f) * 3.0
    c, sn = np.cos(swirl), np.sin(swirl)
    fly = start.copy()
    fly[:, 0], fly[:, 1] = start[:, 0] * c - start[:, 1] * sn, start[:, 0] * sn + start[:, 1] * c
    breathe = 1 + .01 * sin(t * 2.2)
    world = fly * (1 - f[:, None]) + (pts * breathe + centre) * f[:, None]
    turn = spin + (1 - f) * 6
    ridge = (fold >= 0) & (kind < .9)
    groove = (fold < 0) & (kind < .9)
    accent = kind >= .9
    # Components fly in, then the smooth sculpture takes their place.
    solid = ease_in_out(seg(t, 38.6, 40.6))
    shrink = 1 - solid
    if shrink > 0:
        s.add(batch(CUBE, world[ridge], size[ridge] * shrink, turn[ridge]), "#e8eef4", metallic=.95, roughness=.18,
              tag=4, shadow=False, name="brain")
        s.add(batch(CUBE, world[groove], size[groove] * .95 * shrink, turn[groove]), "#16466a", metallic=.9,
              roughness=.25, tag=4, shadow=False)
        s.add(batch(CUBE, world[accent], size[accent] * shrink, turn[accent]), ORANGE, metallic=.9, roughness=.2,
              emission=.15, tag=4, shadow=False)
    if solid > 0:
        ridges, grooves, cereb, stem = brain_sculpture()
        k = .9 + .1 * solid
        place = centre + [0, 0, 0]
        s.add(ridges, "#082a45", place, k * breathe, metallic=.85, roughness=.14, tag=4, shadow=False,
              name="sculpture")
        s.add(grooves, ORANGE, place, k * breathe, metallic=.85, roughness=.12, emission=.05, tag=4, shadow=False)
        s.add(stem, "#0b3350", place, k, metallic=.85, roughness=.2, tag=4, shadow=False)
    energy = ease(seg(t, 40.0, 43.0))
    if energy > 0:
        for k, p in enumerate(brain_paths()):
            on = ease(seg(t, 40.0 + k * .12, 41.2 + k * .12))
            if on <= 0:
                continue
            n = max(2, int(len(p) * on))
            fade = 1 - ease(seg(t, 47.0, 49.0))
            if fade <= 0:
                continue
            s.add(tube(p[:n] * 1.03 + centre, .011, 6), WHITE if k % 3 == 0 else ORANGE, emission=(.6 + .9 * energy) * fade,
                  shadow=False, tag=7)
            for j in range(1):
                q = p[int(((t * .55 + j * .5 + k * .13) % 1) * (len(p) - 1))] * 1.03 + centre
                s.add(balls([q], (.03 + .015 * energy) * fade + .001), WHITE if j else ORANGE,
                      emission=(3 + 3 * energy) * fade, shadow=False, tag=7)
    if t < 46:
        az = path([(36, (-120,)), (40, (-75,)), (43, (-40,)), (46, (-12,))], t)[0]
        el = path([(36, (10,)), (40, (16,)), (43, (8,)), (46, (6,))], t)[0]
        rad = path([(36, (22,)), (40, (12,)), (43, (9.2,)), (46, (10.5,))], t)[0]
        a, e = np.radians(az), np.radians(el)
        tgt = centre + [0, 0, -.2]
        s.camera(tgt + rad * np.array([cos(a) * cos(e), sin(a) * cos(e), sin(e)]), tgt, 40)


def scene6(s, t):
    """00:46-55:00 The signature reveal: pull back to where the logo's brain symbol sits."""
    scene5(s, t)
    u = ease_in_out(seg(t, 46, 49.6))
    a = np.radians(lerp((-12,), (-90,), u)[0])
    rad = lerp((10.5,), (18.9,), u)[0]
    tgt = np.array(lerp((0, 0, 2.8), (0.15, 0, 0.9), u))
    eye = tgt + rad * np.array([cos(a), sin(a), 0]) + [0, 0, lerp((.9,), (0,), u)[0]]
    s.camera(eye, tgt, lerp((40,), (33,), u)[0])


def build(s, t):
    t = min(max(t, 0), DURATION - 1e-6)
    (scene1, scene2, scene3, scene4, scene5, scene6)[sum(t >= b for b in SCENES[1:-1])](s, t)


COMMON = """
float fbm3(float3 p) {
    return coreGrain(p)*.5 + coreGrain(p*2.03)*.27 + coreGrain(p*4.11)*.14 + coreGrain(p*8.3)*.09;
}
"""

SKY = """
float h = max(ray.z, 0.f);
float n = fbm3(ray*3.1 + float3(t*.012, 0, 0));
float band = exp(-abs(ray.z - .05 - .1*n)*9.);
sky += float3(.95,.48,.12)*band*.05*n + float3(.84,.16,.15)*pow(n,4.)*.05*(1.-h);
sky = mix(sky, float3(.004,.11,.19), smoothstep(.2f, .9f, h)*.35);
// Nebula: blue wisps with darker lanes, strongest when the sun is high (deep space scenes).
float3 sunDir = view.directionAndPower.xyz;
float low = smoothstep(.42, .08, sunDir.z);
// Take out the engine's hard sun disc at sunset; the glow below stands in for it.
float cs = max(dot(ray, sunDir), 0.);
sky -= low*(float3(.6, .51, .32)*smoothstep(.9994, .99983, cs)*.92 + float3(.25, .17, .08)*pow(cs, 24.)*.5);
float n2 = fbm3(ray*6.7 + float3(3., t*.008, 1.));
float wisp = smoothstep(.40, .80, n)*(.55 + .9*n2);
float space = 1. - .9*low;
sky *= 1. - .5*smoothstep(.56, .34, n2)*space;
sky += (float3(.02, .09, .19)*wisp*.8 + float3(.05, .17, .30)*pow(wisp, 3.)*.35)*space;
// A big warm sun low over the horizon in the sunset scenes.
float3 toward = normalize(float3(sunDir.x, sunDir.y, max(sunDir.z, .0)));
float c = max(dot(ray, toward), 0.);
float hz = exp(-abs(ray.z)*7.);
sky += low*(float3(1., .40, .10)*pow(c, 220.)*.55 + float3(.90, .22, .06)*pow(c, 40.)*.22
            + float3(.70, .13, .05)*pow(c, 4.)*.42*hz);
sky = mix(sky, sky*float3(1.1, .75, .7), low*.35*(1. - h));
// Soft studio panels behind the camera in the opening, seen only in reflections.
float studio = 1. - smoothstep(7., 7.6, t);
float panel = smoothstep(.08, .0, abs(ray.z - .35)) * smoothstep(-.55, -.8, ray.y)
            + .7*smoothstep(.05, .0, abs(ray.x + .55)) * smoothstep(-.4, -.7, ray.y) * smoothstep(-.2, .1, ray.z);
sky += float3(1., .93, .85)*panel*1.8*studio;
"""

SURFACE = """
float edge = pow(1. - saturate(dot(n, v)), 3.);
if (tag == 1.) {
    rgb += float3(1., .55, .18)*edge*.55;
} else if (tag == 2.) {
    rgb = rgb*float3(1., .97, .92) + float3(1., .6, .25)*.03*sin(p.x*40.)*sin(p.y*3.);
} else if (tag == 3.) {
    rgb += float3(.95, .5, .16)*edge*.25;
} else if (tag == 4.) {
    float energy = smoothstep(40., 43., t) - .45*smoothstep(48.5, 51., t);
    float wave = pow(saturate(sin(dot(p, float3(.55, .25, .8))*3.2 - t*4.5)), 14.);
    float wave2 = pow(saturate(sin(dot(p, float3(-.7, .4, .3))*4.1 - t*3.1)), 18.);
    rgb += (float3(1., .48, .12)*wave + float3(.84, .16, .15)*wave2)*energy*.22;
    float3 qq = (p - float3(0., 0., 3.))/float3(2.3, 1., 1.5);
    float formed = smoothstep(38.6, 40.6, t);
    float3 tint = mix(float3(1.0, .42, .62), float3(1.0, 1.0, 1.0), smoothstep(-.55, .35, qq.x));
    rgb = mix(rgb, rgb*tint, formed);
    rgb += float3(.7, .82, 1.)*edge*.22;
    float b = smoothstep(46.6, 49.4, t);
    float3 q = (p - float3(0., 0., 3.))/float3(2.3, 1., 1.5);
    float3 navyL = float3(.004, .188, .298), orangeL = float3(.949, .482, .122), redL = float3(.835, .161, .153);
    float upper = smoothstep(-.2, .05, q.z - .1*q.x);
    float right = smoothstep(-.3, .05, q.x);
    float3 warm = mix(orangeL, redL, saturate((q.x + .1)*1.05));
    float3 left = mix(redL, navyL, saturate((q.x + 1.05)*.8 + (.35 - q.z)*.55));
    float3 logo = mix(mix(navyL, left, smoothstep(-.75, -.45, q.z)), warm, upper*right);
    rgb = mix(rgb, logo*(.78 + .3*max(dot(n, light), 0.)), b);
} else if (tag == 5.) {
    float2 g = abs(fract(p.xy*.5) - .5);
    float line = 1. - smoothstep(.0, .025, min(g.x, g.y));
    float fade = exp(-length(eyeVector)*.045);
    rgb += float3(.12, .32, .48)*line*fade*.6;
} else if (tag == 6.) {
    rgb *= float3(.85, .95, 1.05);
}
"""

POST = """
float2 wh = view.viewportAndFlags.xy;
float3 bloom = 0;
for (int i = 0; i < 24; ++i) {
    float angle = 2.39996*float(i);
    float radius = wh.y*.03*pow((float(i)+.5)/24., 1.5);
    int2 delta = int2(float2(cos(angle), sin(angle))*radius);
    float3 c = image.read(uint2(clamp(int2(xy) + delta, int2(0), int2(wh) - 1))).rgb;
    bloom += c*smoothstep(.62, 1., max(c.r, max(c.g, c.b)));
}
color += bloom*.034;
color = pow(saturate(color), float3(1.02, 1., .97));
color *= 1. - .55*dot(uv - .5, uv - .5);
color += (studioHash(float3(float2(xy), t)) - .5)*.012;
"""
