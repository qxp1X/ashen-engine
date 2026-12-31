"""Where the limbs of somebody are in a model that came without bones, so it can walk, wave and dance.

The surface is filled to a solid first, whatever pieces, gaps and holes it has. Then the usual figure of its kind is slid into
that solid from several stances, as `figures.draft` slides one onto a picture. In a solid nothing hides anything, so an arm
before the body is where it is. What the tries do not agree about is said, and joints somebody gives stay where they are given.

Added 2026-12-30 by qxp1X, unofficial Linux work.
"""
from functools import partial
from itertools import combinations

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .bones import Binding, Limb, Skeleton, lumps
from .crew import each
from .flatten import LIMIT
from .found import upright
from .schema import Problem

CELLS = 170                                      # along the height of a figure
KINDS = {"person": 1.7, "animal": .7}            # and how tall one is that comes in no size anybody has
SIZES = {"person": (.3, 4.), "animal": (.05, 6.)}
DOTS = 2e8                                       # what a surface may come to in dots before they are thinned out
KEPT = 6_000_000                                 # and how many may be left then. Somebody has less than one million
HEAVY = 2e9                                      # bytes that a model may take when none of its copies share anything any more
POOR = 75.                                       # what costs more than this to fill is nobody


# ---- the solid -----------------------------------------------------------------------------
def spots(p, f, step):
    """Dots all over some triangles, no further apart than `step`. Many triangles in one place leave few dots there, so what a file repeats takes no memory."""
    a, b, c = (p[f[:, k]] for k in range(3)); n = np.ceil(np.sqrt(np.maximum(((b-a)**2).sum(1), np.maximum(((c-b)**2).sum(1), ((a-c)**2).sum(1))))/step).astype(int).clip(1)
    much = Problem("kind", "This model has too much surface to look for limbs in it. Use one with fewer or smaller triangles, without the things around it")
    if ((n+1.)*(n+2)/2).sum() > DOTS: raise much
    low = p[f].min((0, 1)); few = lambda q: q[np.unique(np.floor((q-low)/step).astype(np.int64) @ [1 << 40, 1 << 20, 1], return_index=True)[1]]; out = [few(p[np.unique(f)])]; held = len(out[0])
    for k in np.unique(n[n > 1]):
        m = np.flatnonzero(n == k); i, j = np.triu_indices(k+1); u, v = i/k, (j-i)/k
        for s in np.array_split(m, max(1, len(m)*len(u)//min(2_000_000, KEPT))):
            out.append(few((a[s, None]*(1-u-v)[:, None]+b[s, None]*u[:, None]+c[s, None]*v[:, None]).reshape(-1, 3))); held += len(out[-1])
            if held > 2*KEPT:                                          # half of it has to go each time, or the same dots are sorted over and over
                out = [few(np.concatenate(out))]; held = len(out[0])
                if held > KEPT: raise much
    out = few(np.concatenate(out))
    if len(out) > KEPT: raise much
    return out


class Solid:
    """What a surface holds, in cells. `spots` are dots on it, a cell apart at most."""

    def __init__(self, spots, h, low=None):
        self.h = h; pad = 9; self.lo = (spots.min(0) if low is None else low)-pad*h; n = np.ceil((spots.max(0)-self.lo)/h).astype(int)+pad; at = ((spots-self.lo)/h).astype(int); shell = np.zeros(n, bool); shell[tuple(at.T)] = True
        self.full = full = ~outside(shell); self.torn = 0.; two = np.array(n)+np.array(n) % 2; half = lambda q: np.pad(q, [(0, b-a) for a, b in zip(n, two)]).reshape(two[0]//2, 2, two[1]//2, 2, two[2]//2, 2)
        wall, whole = half(shell).any((1, 3, 5)), half(full).all((1, 3, 5)); away = distance_transform_edt(~wall)
        for r in (1, 2, 4):                                            # what only a gap of so many double cells lets out is inside too, but no space between two limbs
            more = ~(distance_transform_edt(~outside(away <= r)) <= r+.5) & ~whole & ~wall; deep = distance_transform_edt(more) > r+1
            if not deep.any(): continue
            name, _ = label(more); new = np.isin(name, np.unique(name[deep])) & more; whole |= new; new = binary_dilation(np.repeat(np.repeat(np.repeat(new, 2, 0), 2, 1), 2, 2)[:n[0], :n[1], :n[2]], iterations=2) & ~full; self.torn += float(new.sum()); full |= new
        self.torn /= max(1, full.sum()); self.field = ((distance_transform_edt(~full)-distance_transform_edt(full))*h).astype("f4"); self.volume = float(full.sum())*h**3

    def __call__(self, p):
        """How far places are from the solid, less than nothing inside."""
        at = (np.asarray(p, float)-self.lo)/self.h-.5; return map_coordinates(self.field, at.T, order=1, mode="nearest")

    def coarse(self, k, most=14000):
        """The middles of blocks of k cells on every side with some solid in or near them, and how full each is."""
        n = -(-np.array(self.full.shape)//k)*k; q = np.pad(self.full, [(0, b-a) for a, b in zip(self.full.shape, n)]).reshape(n[0]//k, k, n[1]//k, k, n[2]//k, k).mean((1, 3, 5)); near = binary_dilation(q > 0, iterations=2)
        if near.sum() > most: return self.coarse(k+1, most)
        return self.lo+(np.argwhere(near)+.5)*k*self.h, q[near]


def outside(wall):
    """The empty cells that the rim reaches."""
    name, _ = label(~wall); return (name == name[0, 0, 0]) & ~wall


# ---- the usual figure in it ----------------------------------------------------------------
# x to the side, y away from the viewer and z up, in heights of the figure, then how wide
ARMS = {"down": [(.13, 0, -.99), (.05, -.08, -.99)], "out": [(.7, 0, -.7), (.7, 0, -.7)], "level": [(1, 0, 0), (1, 0, 0)], "up": [(.6, 0, .8), (.3, 0, .95)],
        "hip": [(.6, .2, -.77), (-.6, -.35, -.72)], "front": [(.25, -.25, -.93), (-.45, -.85, .25)], "ahead": [(.1, -.95, -.2), (.05, -1, 0)]}
LONG = (.165, .145, .06)                         # shoulder to elbow, to wrist, to the middle of the fingers
PARTS = ("body", "head", "right_arm", "left_arm", "right_leg", "left_leg")


SHAPES = ((.175, .52, 1.), (.25, .45, 1.15), (.33, .37, 1.4), (.42, .31, 1.6), (.41, .21, 1.8), (.5, .21, 1.6))      # how big the head is, how high the hips are and how stout somebody is, from a grown one to the little ones of games


def usual(right, left, shape=SHAPES[0]):
    """A person who holds each arm in one of ARMS."""
    head, hips, stout = shape; k = (1-head)/.825; z = lambda u: hips+u*(1-head-hips); wide = .105*stout**.8
    parts = {"body": [(0, 0, hips, .083*stout), (0, 0, z(.38), .074*stout), (0, 0, z(.8), .085*stout)], "head": [(0, 0, 1-head, .035*stout), (0, 0, 1-.52*head, max(.062, .42*head))]}
    for name, way, s in (("right_arm", right, -1), ("left_arm", left, 1)):
        at = np.array([wide*s, 0, z(.87)]); line = [at]; ways = [*ARMS[way], ARMS[way][-1]]
        for d, l in zip(ways, LONG): d = np.array(d)*[s, 1, 1]; line.append(line[-1]+d/np.linalg.norm(d)*l*k)
        parts[name] = [(*q, r*stout**.5) for q, r in zip(line, (.034, .028, .022, .024))]
    for name, s in (("right_leg", -1), ("left_leg", 1)): x = s*stout**.7; parts[name] = [(.052*x, 0, hips-.015, .052*stout**.6), (.055*x, 0, .05+.505*(hips-.065), .036*stout**.6), (.058*x, .005, .05, .026*stout**.5), (.064*x, -.07, .018, .02*stout**.5)]
    return {n: np.array(q, float) for n, q in parts.items()}


def joined(parts):
    P = np.concatenate([parts[n] for n in parts]); at, bones, k = {}, [], 0
    for n, q in parts.items(): at[n] = slice(k, k+len(q)); bones += [(k+i, k+i+1) for i in range(len(q)-1)]; k += len(q)
    return P[:, :3], P[:, 3], np.array(bones), at


def far(q, P, R, bones, trunk, flat):
    """How far dots are outside every stretch. The trunk is flatter than it is wide."""
    a, b = P[bones[:, 0]], P[bones[:, 1]]; ra, rb = R[bones[:, 0]], R[bones[:, 1]]; out = np.empty((len(bones), len(q)), "f4")
    for k in range(len(bones)):
        s = np.array([1, 1/flat, 1]) if k < trunk else 1.; v = (b[k]-a[k])*s; d = (q-a[k])*s; t = np.clip(d @ v/max(v @ v, 1e-9), 0, 1); d = d-t[:, None]*v; out[k] = np.sqrt((d*d).sum(1))-(ra[k]+(rb[k]-ra[k])*t)
    return out


def slide(cloud, at, bones, held, rounds, blurs, start, shape=None):
    """Slide joints and widen limbs until they fill the solid and nothing else. Lengths keep their proportions, and left and right each other's."""
    q, m = cloud; P, R, flat = start; P, R = P.astype(float).copy(), np.log(R); size = np.sqrt(300/m.sum()); trunk = at["body"].stop-at["body"].start-1; many = len(P); P0 = P.copy()
    pairs = [(k, l, e) for name in ("arm", "leg") for i in range(3) for k, l, e in [(at["right_"+name].start+i, at["left_"+name].start+i, .06)]]; long = lambda P, i: np.log(np.linalg.norm(P[i+1]-P[i])+1e-6)
    lines = [(at[f"{s}_{n}"].start, w, e) for s in ("right", "left") for n, w, e in (("arm", np.log(.145/.165), .06), ("leg", np.log(.23/.225), .06))]; ends = [(at[f"{s}_{n}"].start, w, e) for s in ("right", "left") for n, w, e in (("arm", np.log(.06/.145), .12), ("leg", np.log(.082/.23), .25))]
    body, neck = at["body"], at["head"].start; loose = np.full((many, 3), .25); loose[body] = loose[neck] = .08; hips, shoulders = ([at[f"{s}_{n}"].start for s in ("right", "left")] for n in ("leg", "arm")); chest = body.stop-1; form = joined(usual("down", "down", shape or SHAPES[0])); home, thick = form[0], np.log(form[1]); reach = sum(LONG[:2])*(1-(shape or SHAPES[0])[0])/.825; free = [(j, c) for j in range(many) if not held[j] for c in range(4)]+[(-1, 0)]

    def rest(P, R, flat):
        r = [((P-P0)/loose).ravel(), (R-thick)/.4, [(flat-.68)/.12]]
        r.append([(long(P, k)-long(P, l))/e for k, l, e in pairs]+[(long(P, i+1)-long(P, i)-w)/e for i, w, e in lines]+[(long(P, i+2)-long(P, i+1)-w)/e for i, w, e in ends])
        r.append([(R[k+i]-R[l+i])/.15 for k, l in (hips, shoulders) for i in range(4)])
        r.append(((P[hips].mean(0)-P[body.start])/[.015, .03, .03]).tolist()+((P[shoulders].mean(0)-P[chest]-[0, 0, home[shoulders[0], 2]-home[chest, 2]])/[.02, .03, .03]).tolist()+[(P[hips[0], 2]-P[hips[1], 2])/.012, (P[shoulders[0], 2]-P[shoulders[1], 2])/.02])
        r.append(((P[neck]-P[chest])*[1, 1, 0]/.04).tolist()+[(P[k+2, 2]-.05)/.008 for k in hips]+[(P[k, 0]-P[k+1, 0]-home[k, 0]+home[k+1, 0])/.04 for k in hips]+[(np.log(np.linalg.norm(P[k+1]-P[k])+np.linalg.norm(P[k+2]-P[k+1]))-np.log(reach))/(.15 if (shape or SHAPES[0])[2] == 1 else .3) for k in shoulders]+[v for k in shoulders for v in (P[k]-P[chest]-home[k]+home[chest])/[.03, .035, .03]]); mid = P[body.start:body.stop]; r.append(((mid[1]-(mid[0]+mid[2])/2)/.03).tolist()); return np.concatenate([np.ravel(a) for a in r])
    fill = lambda d, blur: .5-.5*np.tanh(d/blur); touch = [np.flatnonzero((bones == j).any(1)) for j in range(many)]; cost = np.inf
    for n, blur in zip(rounds, blurs):
        lam = 1e-2; D = far(q, P, np.exp(R), bones, trunk, flat); r = np.concatenate([(fill(D.min(0), blur)-m)*size, rest(P, R, flat)]); cost = r @ r
        for _ in range(n):
            J = np.zeros((len(r), len(free)), "f4")
            for i, (j, c) in enumerate(free):
                A, B, g, some = P, R, flat, touch[j] if j >= 0 else np.arange(trunk); e = .004 if c < 3 and j >= 0 else .03
                if j < 0: g = flat+e
                elif c < 3: A = P.copy(); A[j, c] += e
                else: B = R.copy(); B[j] += e
                b = bones[some]; new = far(q, A, np.exp(B), b, int((some < trunk).sum()), g).min(0); others = np.delete(D, some, 0).min(0)
                J[:, i] = (np.concatenate([(fill(np.minimum(others, new), blur)-m)*size, rest(A, B, g)])-r)/e
            H, G = (J.T @ J).astype(float), J.T @ r
            for _ in range(5):
                s = np.linalg.solve(H+lam*np.diag(np.diag(H)+1e-6), -G); A, B, g = P.copy(), R.copy(), flat
                for v, (j, c) in zip(s, free):
                    if j < 0: g = float(np.clip(flat+v, .4, 1.1))
                    elif c < 3: A[j, c] += np.clip(v, -.08, .08)
                    else: B[j] = np.clip(B[j]+v, np.log(.008), np.log(.4))
                E = far(q, A, np.exp(B), bones, trunk, g); t = np.concatenate([(fill(E.min(0), blur)-m)*size, rest(A, B, g)]); new = t @ t
                if new < cost: break
                lam *= 6
            if new >= cost: break
            done = cost-new < 1e-4*cost; P, R, flat, D, r, cost, lam = A, B, g, E, t, new, lam*.3
            if done: break
    return P, np.exp(R), flat, cost


def begun(cloud, at, bones, held, how):
    shape, a = how; return slide(cloud, at, bones, held, (4,), (.06,), (*joined(usual(a, a, shape))[:2], .68), shape)


def around():
    """Ways to point, even all round."""
    n = 110; k = np.arange(n)+.5; z = 1-2*k/n; a = np.pi*(1+5**.5)*k; s = np.sqrt(1-z*z); return np.stack((s*np.cos(a), s*np.sin(a), z), 1)


def reaching(solid, cloud, into, out, P, R, bones, at, name, trunk, flat, shape, keep=5):
    """Ways an arm may go, best first: its middle runs in the solid about as deep as it is thick, and it fills what the rest of the figure leaves."""
    k = at[name]; q, m = cloud; own = (bones >= k.start).all(1) & (bones < k.stop).all(1); rest = far(q, P, R, bones[~own], trunk, flat).min(0); left = q[(m > .5) & (rest > .012)]; s = np.sign(P[k.start, 0]); left = left[left[:, 0]*s > -.04]
    ways, r = around(), .026*shape[2]**.5; home = joined(usual("down", "down", shape))[0]; root = P[trunk]+home[k.start]-home[trunk]; more = (1-shape[0])/.825; u, v = (i.ravel() for i in np.meshgrid(*[np.arange(len(ways))]*2, indexing="ij")); fits = (ways[u]*ways[v]).sum(1) > -.75; u, v = u[fits], v[fits]; found = []
    for size in np.array([.8, 1., 1.25] if shape[2] == 1 else [.8, 1., 1.25, 1.6])*more:
        a, b = LONG[0]*size, LONG[1]*size; bend = root+ways*a; tip = bend[u]+ways[v]*(b+.5*LONG[2]*size); tall = (out(np.ones(3))-out(np.zeros(3)))[2]
        def depth(p): w = p.reshape(-1, 3); d = -solid(out(w))/(r*tall); return np.where(far(w, P, R, bones[~own], trunk, flat).min(0) < -.022, -.3, d).reshape(p.shape[:-1])      # deep in the trunk is no arm
        good = lambda d: np.where(d < 0, np.maximum(2*d, -3), np.minimum(d/.6, 1)-.35*np.clip((d-2)/1.5, 0, 1)); one = good(depth(root+ways[:, None]*a*np.array([.5, .66, .83, 1.])[:, None])).sum(1); two = np.concatenate([good(depth(bend[c][:, None]+ways[d][:, None]*b*np.array([.25, .5, .75, 1., 1.25])[:, None])).sum(1) for c, d in zip(np.array_split(u, 4), np.array_split(v, 4))]); score = (one[u]+two)/9
        found += [(score[i], bend[u[i]], bend[u[i]]+ways[v[i]]*b, tip[i], size) for i in np.argsort(-score)[:80]]
    def fills(f): line = np.array([root, f[1], f[2], f[3]]); return f[0]+3*float((far(left, line, np.full(4, r*1.35), np.array([(0, 1), (1, 2), (2, 3)]), 0, 1.).min(0) < 0).mean()) if len(left) > 5 else f[0]
    found = sorted(((fills(f), f) for f in found), key=lambda f: -f[0]); some = []
    for c, f in found:
        if all(np.linalg.norm(f[1]-g[1])+np.linalg.norm(f[2]-g[2]) > .09 for _, g in some): some.append((c, f))
        if len(some) == keep: break
    return [np.array([root, f[1], f[2], f[2]+(f[2]-f[1])/np.linalg.norm(f[2]-f[1])*LONG[2]*f[4]]) for _, f in some]


def stands(solid, limbs, H):
    """Whether these limbs are really there: each runs through something, and little is left that belongs to none of them."""
    def runs(c): line = np.concatenate([a+(b-a)*np.linspace(0, 1, 9)[:, None] for a, b in zip(c[:-1], c[1:])]); return float((solid(line) < .03*H).mean())
    lines = {n: runs(c[:-1] if len(c) > 2 and "leg" in n else c) for n, (c, _) in limbs.items() if n != "body"}; q, m = solid.coarse(max(1, round(H/solid.h/30))); near = np.stack([Limb(n, {}, np.asarray(c), np.asarray(r)).near(q)[0] for n, (c, r) in limbs.items()]); loose = near.min(0) > .05*H; who = near.argmin(0)
    apart = [max(solid([(limbs["left_leg"][0][k]+limbs["right_leg"][0][k])/2])[0] for k in (1, 2)) > 0]+[max(solid(limbs["body"][0][0]+(limbs[n][0][k]-limbs["body"][0][0])*np.linspace(.2, .95, 12)[:, None]).max() for k in (1, 2)) > 0 for n in ("left_arm", "right_arm")]      # air between the legs, or beside an arm
    return lines, float(1-m[loose].sum()/m.sum()) if any(apart) else 0., {n: float(m[loose & (who == i)].sum()/m.sum()) for i, n in enumerate(limbs)}


def crown(solid, low, high):
    """How tall somebody in a solid is. Hands held over the head are no part of that."""
    H = high[2]-low[2]; q, m = solid.coarse(max(1, round(H/solid.h/26))); beside = np.linalg.norm(q[:, :2]-np.average(q[:, :2], axis=0, weights=m), axis=1) < .07*H
    top = q[beside & (m > .3), 2].max(initial=low[2])+.02*H-low[2]; return top if .5*H < top < .97*H else H


def person(solid, low, high, tell=lambda *a: None, rough=False):
    """The limbs of somebody who stands in a solid and looks at the viewer, as (joints, widths) by name, in metres."""
    H = crown(solid, low, high); q, m = solid.coarse(max(1, round(H/solid.h/26)))
    fine, full = solid.coarse(max(1, round(H/solid.h/44))); mid = np.array([np.average(q[:, 0], weights=m), np.average(q[:, 1], weights=m), low[2]]); into, out = lambda p: (p-mid)/H, lambda p: p*H+mid
    starts = [(shape, a) for shape in SHAPES for a in ("down", "out", "level", "up", "front")]; P, R, bones, at = joined(usual("down", "down")); held = np.zeros(len(P), bool); trunk = at["body"].stop-1; some, sharp = (into(q), m), (into(fine), full)
    first = each(partial(begun, some, at, bones, held), starts); order = np.argsort([f[3] for f in first]); tell("first", [(starts[i], round(float(first[i][3]), 1)) for i in order[:5]])
    if rough: return first[order[0]][3]
    if first[order[0]][3] > 1.5*POOR: P, R, flat, cost = first[order[0]]; return {n: (out(P[k]), R[k]*H) for n, k in at.items()}, flat, cost, {}
    best, shape = first[order[0]][:3], starts[order[0]][0]; tries = {}
    def odd(line):                                                     # what looks alike is an arm that hangs, sooner than one that is held up or bent
        a, b = (d/np.linalg.norm(d) for d in np.diff(line[:3], axis=0)); return .8*np.arccos(np.clip(-a[2], -1, 1))+.5*np.arccos(np.clip(a @ b, -1, 1))
    def tried(begin, which, rounds=(6, 5)):
        still = np.ones(len(P), bool)
        for n in which: still[at[n]] = False
        done = each(partial(slide, some, at, bones, still, rounds, (.05, .025), shape=shape), begin); return sorted(((d[3]+sum(odd(d[0][at[n]]) for n in which), d) for d in done), key=lambda d: d[0])
    def put(base, **lines):
        A = base[0].copy()
        for n, line in lines.items(): A[at[n]] = line
        return A, *base[1:3]
    for name in ("right_arm", "left_arm"):                             # each arm by itself, while all the rest holds still
        P, R, flat = best; form = joined(usual("down", "down", shape))[0]; hangs = form[at[name]]-form[trunk]+P[trunk]
        done = tried([put(best, **{name: line}) for line in (P[at[name]], hangs, *reaching(solid, some, into, out, P, R, bones, at, name, trunk, flat, shape))], [name]); tell(name, [round(float(c), 1) for c, _ in done]); best = done[0][1][:3]; tries[name] = [(c, d[0][at[name]]) for c, d in done]
    other = {"right_arm": "left_arm", "left_arm": "right_arm"}; P = best[0]; middle = P[trunk, 0]
    pairs = [put(best)]+[put(best, **{other[n]: P[at[n]]*[-1, 1, 1]+[2*middle, 0, 0]}) for n in other]      # most stand alike on either side
    done = tried(pairs, list(other), (5, 4)); tell("pairs", [round(float(c), 1) for c, _ in done]); best = done[0][1][:3]
    P, R, flat, cost = slide(sharp, at, bones, held, (9, 8, 8), (.05, .025, .012), best, shape); tell("then", round(float(cost), 1))
    return {n: (out(P[k]), R[k]*H) for n, k in at.items()}, flat, cost, tries


# ---- somebody on four legs -----------------------------------------------------------------
def flooded(room, start):
    """How many steps every cell of a room is from some of them, -1 where nobody gets."""
    far = np.full(room.shape, -1); front = start & room; d = 0
    while front.any(): far[front] = d; d += 1; front = binary_dilation(front, np.ones((3, 3, 3), bool)) & room & (far < 0)
    return far


def animal(solid, low, high, tell=lambda *a: None):
    """The limbs of an animal that stands on four legs, whichever way it looks. None where four legs are not to be told apart."""
    H, h = high[2]-low[2], solid.h; full, z0 = solid.full, int(round((low[2]-solid.lo[2])/h)); at = lambda c: solid.lo+(np.asarray(c, float)+.5)*h; row = lambda s: z0+int(round(s*H/h)); names = None
    def square(c):                                                     # how far four spots are from two pairs beside each other, whichever way the animal looks
        out = []
        for long in (0, 1): o = c[np.argsort(c[:, long])]; a, b = o[:2], o[2:]; out.append((abs(np.ptp(a[:, long]))+abs(np.ptp(b[:, long]))+2*abs(a[:, 1-long].mean()-b[:, 1-long].mean()))/max(1, b[:, long].mean()-a[:, long].mean())+.2*(min(np.ptp(a[:, 1-long]), np.ptp(b[:, 1-long])) < .02*H/h))
        return min(out)
    for s in np.arange(.05, .45, .02):                                 # as high as four legs still stand apart, each has its own spot. A tail may touch the ground as well
        name, n = label(full[:, :, row(s)]); size = np.bincount(name.ravel(), minlength=n+1)[1:]; big = np.argsort(-size)[:7]+1; big = big[size[big-1] > .1*size.max(initial=0)]
        if len(big) < 4:
            if names is not None: break
            continue
        spot = {k: np.argwhere(name == k).mean(0) for k in big}; best = min(combinations(big, 4), key=lambda q: square(np.array([spot[k] for k in q])))
        if square(np.array([spot[k] for k in best])) < .9: names, top = (name, np.array(best), size), s
    if names is None: return None
    feet = np.array([at([*np.argwhere(names[0] == k).mean(0), 0])[:2] for k in names[1]]); mid = feet.mean(0); long = int(np.argmax(np.argwhere(full).std(0)[:2])); order = np.argsort(feet[:, long]); pairs = [sorted(order[k:k+2], key=lambda i: feet[i, 1-long]) for k in (0, 2)]
    if np.ptp(feet[order[:2], long]) > .6*np.ptp(feet[:, long]) or min(np.ptp(feet[p, 1-long]) for p in pairs) < .02*H: return None
    legs = {}; belly = top
    for i, k in enumerate(names[1]):                                   # down to the ground and up to the body, through the middle of what is there
        line = {}
        for way in (-1, 1):
            c, size = names[0] == k, names[2][k-1]; r = row(top)
            while z0 < r < full.shape[2]-1:
                line[r] = (np.argwhere(c).mean(0), np.sqrt(c.sum()/np.pi)*h); r += way; name, _ = label(full[:, :, r]); near = np.unique(name[c & (name > 0)])
                if not len(near): break
                new = np.isin(name, near); wide = new.sum()
                if way > 0 and wide > 2.2*size: break
                c, size = new, wide if way > 0 else size
        rs = np.array(sorted(line)); zs = (rs-z0)*h/H; P = np.array([line[r][0] for r in rs]); R = np.array([line[r][1] for r in rs]); up = min(zs[-1]*1.12, .75); marks = np.array([up, .55*up, .2*up, .05*up]); pick = lambda v: np.interp(np.clip(marks, zs[0], zs[-1]), zs, v)
        legs[i] = np.c_[at(np.c_[pick(P[:, 0]), pick(P[:, 1]), np.zeros(4)])[:, :2], low[2]+marks*H], np.clip(pick(R), .01*H, .12*H); belly = max(belly, min(zs[-1], .7))
    ends = feet[order[:2]].mean(0), feet[order[2:]].mean(0); cells = np.argwhere(full); place = at(cells); u = place[:, long]; out = []
    for e, (mine, sign) in enumerate(((ends[0], -1), (ends[1], 1))):   # what lies beyond the feet at either end: a head is more than a tail
        far = (u-mine[long])*sign > .02*H; far &= (place[:, 2] > low[2]+.35*belly*H) & (np.abs(place[:, 1-long]-mid[1-long]) < .75*np.ptp(feet[:, 1-long])+.05*H); high_ = place[far, 2].max()-low[2] if far.any() else 0; out.append((far.sum()*h**3/H**3+.02*high_/H, far, sign, mine))
    front = 0 if out[0][0] > out[1][0] else 1; ahead = out[front][2]; tell("ends", [round(float(o[0]), 4) for o in out])
    def body(at_):                                                     # the middle of the trunk there
        m = (np.abs(u-at_) < .03*H) & (place[:, 2] > low[2]+belly*H*.9) & (np.abs(place[:, 1-long]-mid[1-long]) < .2*H); q = place[m]
        if not len(q): return None
        z = np.median(q[:, 2]); return np.r_[np.median(q[:, :2], 0), z], .5*min(np.ptp(np.percentile(q[:, 2], (5, 95))), 1.3*np.ptp(np.percentile(q[:, 1-long], (5, 95))))
    a, b = ends[1-front][long], ends[front][long]; trunk = [body(v) for v in (a, a*.62+b*.38, a*.28+b*.72, b)]
    if any(t is None for t in trunk): return None
    limbs = {"body": (np.array([t[0] for t in trunk]), np.clip([t[1] for t in trunk], .04*H, .3*H))}
    def run(end, some):                                                # a line through all that lies beyond an end, from the trunk out
        far = out[end][1]; own = cells[far]; own = own[(own % 2 == 0).all(1)]//2
        if len(own) < 30: return None
        base = own.min(0); c = own-base+1; room = np.zeros(c.max(0)+2, bool); room[tuple(c.T)] = True; spot = lambda v: at((v+base-1)*2); joint = trunk[-1 if end == front else 0][0]; start = np.zeros_like(room); start[tuple(c[np.argsort(np.linalg.norm(spot(c)-joint, axis=1))[:max(12, int((.025*H/h)**2))]].T)] = True      # every other cell says enough
        d = flooded(room, start); most = d.max(); inside = d >= 0; marks = np.quantile(d[inside], some)
        if most*2*h < .1*H: return None
        P, R = [], []
        for v in marks:
            m = np.argwhere(inside & (np.abs(d-v) <= max(1, .05*most))); P.append(spot(m.mean(0))); R.append(np.sqrt(len(m)/max(1, 2*max(1, .05*most)+1)/np.pi)*2*h)
        return np.array(P), np.clip(R, .008*H, .2*H)
    head, tail = run(front, (.03, .5, .95)), run(1-front, (.03, .5, .82, .985))
    if head is None: return None
    limbs["head"] = head
    for e, pair in enumerate(pairs):
        for i in pair:
            left = (feet[i, 1-long]-mid[1-long])*(-ahead if long == 1 else ahead) > 0; limbs[f"{'left' if left else 'right'}_{'fore' if e == front else 'hind'}leg"] = legs[i]
    if tail is not None and len(np.unique(tail[0].round(6), axis=0)) == 4: limbs["tail"] = tail
    return limbs


# ---- a model that gets them ----------------------------------------------------------------
class Strung(Skeleton):
    """The bones of a model that came without any."""
    by_hand = False      # its arms can be of one stretch, so how far they are held out goes by the upper arm

    def __init__(self, rig):
        self.string([Limb(q["name"], {k: q[k] for k in ("on", "flat") if k in q}, np.array(q["points"], float), np.array(q["wide"], float)) for q in rig["limbs"]], rig["height"]); self.palms = {k: np.array(v) for k, v in rig["palms"].items()}; self.stance = {"turns": {k: np.array(v) for k, v in rig["ease"].items()}, "straight": True}

    @property
    def names(self): return [l.name+(f".{k}" if k else "") for l in self.limbs for k in range(max(1, len(l.joints)-1))]


def turned(p, kind):
    """Ways to stand a model up that lies on its back or its side, as angles, with the way it stands now first."""
    size = np.ptp(p, axis=0); ways = [(0, 0, 0)]
    if size[2] < (.6 if kind == "person" else .3)*size.max(): ways = [w for w, k in (((90, 0, 0), 1), ((-90, 0, 0), 1), ((0, 90, 0), 0), ((0, -90, 0), 0)) if size[k] > .6*size.max()]
    return ways


def ahead(p):
    """How far the toes of somebody who stands lie before the ankles, as a share of the height, to every side. Hands that hang as low do not count."""
    H = np.ptp(p[:, 2]); z = (p[:, 2]-p[:, 2].min())/H; cell = .012; at = ((p[:, :2]-p[:, :2].min(0))/H/cell).astype(int); flat = lambda m: (lambda a: (a.__setitem__(tuple(at[m].T), True), a)[1])(np.zeros(at.max(0)+3, bool)); feet = binary_dilation(flat(z < .035)); above = flat((z > .07) & (z < .12)) & feet; out = []
    name, n = label(feet)
    for k in range(1, n+1):
        a, b = np.argwhere(name == k), np.argwhere((name == k) & above)
        if len(a) > 8 and len(b) > 2: out.append((len(a), ((a.min(0)+a.max(0))/2-(b.min(0)+b.max(0))/2)*cell))
    return np.average([v for _, v in out], axis=0, weights=[w for w, _ in out]) if out else np.zeros(2)


def placed(made, own, stand):
    """Where a model stands that is to get limbs: upright, with the toes to the viewer and as tall as its kind, but for what somebody has set."""
    kind = own["kind"]; way = lambda turn: stand(made, {**own, "turn": [float(v) for v in turn]})
    if "turn" in own: place, size = stand(made, own); turn = own["turn"]
    else:
        p = made.points(0, "none", 30000, np.eye(3)); ways = turned(p, kind); turn = ways[0]
        if len(ways) > 1 or turn != (0, 0, 0): costs = [standing(made, w, kind) for w in ways]; turn = ways[int(np.argmin(costs))]
        if kind == "person":                                           # someone is wider than deep, and stands on feet that point ahead
            p = made.points(0, "none", 60000, spun(turn)); size = np.ptp(p, axis=0); round_ = 90 if size[1] > 1.15*size[0] else 0; toes = (p := p @ spun((0, 0, round_)).T, ahead(p))[1]; round_ += 180 if toes[1] > .012 else 0
            if round_: M = spun((0, 0, round_)) @ spun(turn); from scipy.spatial.transform import Rotation; turn = Rotation.from_matrix(M).as_euler("xyz", degrees=True).round(3).tolist()
        place, size = way(turn) if any(turn) else stand(made, own)
    if "height" not in own and not SIZES[kind][0] <= size[2] <= SIZES[kind][1]:
        tall = KINDS[kind]
        if kind == "person":                                           # up to the head, wherever the hands are
            affordable(made.meta, made.arrays); _, _, P, F = surface(made); p = P @ place[:3, :3].T+place[:3, 3]; low, high = p.min(0), p.max(0); h = max(float(high[2]-low[2])/60, float(np.max(high-low))/120); tall *= float((high-low)[2]/crown(Solid(spots(p, F, .5*h), h, low), low, high))
        place, size = stand(made, {**own, "turn": [float(v) for v in turn], "height": tall})
    return place, size


def spun(turn):
    from .model import turn as turns
    return turns(np.array([turn], float), "XYZ")[0]


def standing(made, turn, kind):
    """How badly somebody of its kind fits into a model that is turned like that."""
    p = made.points(0, "none", 60000, spun(turn)); low, high = p.min(0), p.max(0); solid = Solid(p, max(float(high[2]-low[2])/60, float(np.max(high-low))/120))
    if kind == "animal": return animal(solid, low, high) is None
    return person(solid, low, high, rough=True)


def given(joints, low=None, high=None):
    """Joints somebody has set, looked over: [x, y, z] in metres as the model stands, and how wide the limb is there if they know.
    With the ends of the model they also have to lie in it or near it."""
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e6; metres = lambda c: "["+", ".join(f"{v:.4g}" for v in c)+"]"
    out = {}
    for name, q in joints.items():
        q = q if isinstance(q, dict) else {"points": q}; points = q.get("points")
        if set(q)-{"points", "on"} or not isinstance(points, list) or not 1 < len(points) < 13 or not all(isinstance(c, list) and len(c) in (3, 4) and all(number(v) for v in c) and (len(c) == 3 or c[3] > 0) for c in points): raise Problem("set.joints."+name, "Give two or more points as [x, y, z] in metres, as the ruler of the sheet shows them, such as [[0.18, 0, 1.4], [0.3, 0, 1.15], [0.35, 0, 0.9]]")
        if "on" in q and not (isinstance(q["on"], str) and q["on"]): raise Problem(f"set.joints.{name}.on", 'Name the limb it grows on, such as "body"')
        c = np.array([a[:3] for a in points], float)
        if np.linalg.norm(np.diff(c, axis=0), axis=1).min() < 1e-4: raise Problem("set.joints."+name, "Two points after each other are the same. Give every joint a place of its own")
        if low is not None:
            near = .5*float(np.max(high-low)); off = ((c < low-near) | (c > high+near)).any(1) | np.array([len(a) > 3 and a[3] > near for a in points])
            if off.any(): raise Problem("set.joints."+name, f"{metres(points[int(off.argmax())])} does not fit the model, which reaches from {metres(low)} to {metres(high)} in metres. Read the points off the ruler of the sheet again, or send null for this limb")
        out[name] = q
    return out


def filled(limbs, solid, H, own):
    """Every limb with what it grows on and how wide it is, the trunk first."""
    out = []
    for name in sorted(limbs, key=lambda n: n != "body"):
        points, wide = limbs[name]; q = {"name": name, "points": np.asarray(points, float).tolist(), "wide": np.asarray(wide, float).tolist()}
        if name != "body": q["on"] = own.get(name, {}).get("on", "body")
        out.append(q)
    for q in out:
        if q.get("on") and q["on"] not in limbs: raise Problem(f"set.joints.{q['name']}.on", "Choose "+", ".join(n for n in limbs if n != q["name"]))
    return out


def found(p, f, own, tell=lambda *a: None):
    """The limbs in a model as it stands, what is not sure about them, and why there are none where there are none."""
    low, high = p.min(0), p.max(0); H = float(high[2]-low[2]); kind, mine = own["kind"], given(own.get("joints", {}), low, high); h = max(H/CELLS, float(np.max(high-low))/250); solid = Solid(spots(p, f, .5*h), h, p[f].min((0, 1))); unsure, flat, limbs, why = [], .7, None, ""
    if "body" not in mine or kind == "person" and not {*PARTS} <= {*mine}:
        if kind == "person":
            limbs, flat, cost, tries = person(solid, low, high, tell); near = lambda a, b: np.linalg.norm(a[1:3]-b[1:3], axis=1).max() < .09
            lines, share, beside = stands(solid, limbs, H)
            if cost > POOR or min(lines.values()) < .6 or share < .75: why = "Ashen finds nobody in it who stands on two legs with a head and two arms"
            unsure = [n for n, some in tries.items() if n not in mine and (lines[n] < .8 or beside[n] > .015 or any(c < some[0][0]+.45 and not near(q, some[0][1]) for c, q in some[1:]))]
        elif (limbs := animal(solid, low, high, tell)) is None: why = "Ashen cannot tell four legs apart in it, with a body on them and a head at one end"
    limbs = {} if why or limbs is None else limbs
    for name, q in mine.items():
        c = np.array([a[:3] for a in q["points"]], float); r = [a[3] if len(a) > 3 else None for a in q["points"]]; deep = np.clip(-solid(c), .008*H, .15*H); limbs[name] = c, np.array([d if v is None else v for v, d in zip(r, deep)])
    if why and "body" not in mine: return None, [], why, solid
    rows = filled(limbs, solid, H, mine); rows[0]["flat"] = round(float(np.clip(flat, .4, 1)), 3); return rows, unsure, "", solid


def parted(W, limb, f, piece):
    """A hand that rests on a hip holds none of the shirt, and the hip none of the hand: what one limb has of a surface hangs together,
    and a small patch apart from the rest of it goes with what lies around it."""
    n = len(W); e = np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])); A = csr_matrix((np.ones(2*len(e), "f4"), (e.ravel(), e[:, ::-1].ravel())), (n, n)); A.data[:] = 1; many = int(limb.max())+1; W, gone = W.copy(), np.zeros(n, bool)
    count = np.bincount(piece)
    for i in range(1, many):                                           # from where it begins a limb only fades along a surface. What does not hang on that is of something beside it
        mine = W[:, limb == i].sum(1); some = mine > .4; g = e[some[e].all(1)]; patch = connected_components(csr_matrix((np.ones(len(g), "u1"), (g[:, 0], g[:, 1])), (n, n)), directed=False)[1]; size = np.bincount(patch, some); most = np.zeros(len(count)); np.maximum.at(most, piece, size[patch])
        root = np.bincount(patch, W[:, np.flatnonzero(limb == i)[0]]*some); roots = np.zeros(len(count)); np.maximum.at(roots, piece, root[patch]); much = np.bincount(piece, mine)/count
        good = some & (size[patch] >= .35*most[piece]) & np.where(much[piece] > .5, True, (root[patch] >= .05*roots[piece]) & (root[patch] > .05*size[patch])); held = mine > .004; h = e[held[e].all(1)]; h = np.concatenate((h, h[:, ::-1])); low = np.where(good, mine, 0)
        while len(h):
            h = h[~good[h[:, 1]]]; new = h[good[h[:, 0]] & (low[h[:, 0]] > mine[h[:, 1]]-.03)]
            if not len(new): break
            np.maximum.at(low, new[:, 1], np.minimum(low[new[:, 0]], mine[new[:, 1]])); good[new[:, 1]] = True
        off = held & ~good; W[np.ix_(off, limb == i)] = 0; left = W[off].sum(1); gone[np.flatnonzero(off)[left < .1]] = True; W[off] /= np.maximum(left, 1e-6)[:, None]
    whole = np.stack([W[:, limb == i].sum(1) for i in range(many)], 1); who = whole.argmax(1); same = e[who[e[:, 0]] == who[e[:, 1]]]
    patch = connected_components(csr_matrix((np.ones(len(same), "u1"), (same[:, 0], same[:, 1])), (n, n)), directed=False)[1]; size = np.bincount(patch); first = np.unique(patch, return_index=True)[1]; group = piece[first].astype(np.int64)*many+who[first]; most = np.zeros(int(group.max())+1, int); np.maximum.at(most, group, size); alone_ = size < .35*most[group]
    if not alone_.any() and not gone.any(): return W
    for i in np.unique(who[first][alone_]):
        m = alone_[patch] & (who == i) & ~gone; held = whole[:, i] > .02
        for _ in range(60):
            new = (A @ m.astype("f4") > 0) & held & (who != i) & ~m
            if not new.any(): break
            m |= new
        W[np.ix_(m, limb == i)] = 0; gone |= m & (who == i)
    left = W.sum(1); ok = left > .05; W[ok] /= left[ok, None]; W[gone] = 0; todo = gone.copy()
    for _ in range(400):                                               # from the rim of a patch inwards
        if not todo.any(): break
        near = A[np.flatnonzero(todo)] @ (~todo).astype("f4"); at = np.flatnonzero(todo)[near > 0]
        if not len(at): break
        W[at] = (A[at] @ np.where(todo[:, None], 0, W))/near[near > 0, None]; todo[at] = False
    W[todo] = np.eye(W.shape[1], dtype=W.dtype)[0]; at = np.flatnonzero(gone); B = A[at]; count = np.asarray(B.sum(1))
    for _ in range(60): W[at] = (B @ W)/np.maximum(count, 1)
    return W


def affordable(meta, arrays):
    """Say so when a model is too large to look for limbs in it."""
    much = sum(len(arrays[f"{q['mesh']}.c"])//3 for q in meta["parts"])
    if much > LIMIT: raise Problem("kind", f"This model comes to {much:,} triangles with all its copies, and limbs are found in {LIMIT:,} at most. Use a lighter one")
    heavy = sum(sum(arrays[k].nbytes for word in ("p", "n", "w", "c", "uv", "looks", "steps") if (k := f"{q['mesh']}.{word}") in arrays)+16*len(arrays[f"{q['mesh']}.p"]) for q in meta["parts"])
    if heavy > HEAVY: raise Problem("kind", f"With all its copies and shapes this model takes {heavy/1e9:.1f} GB, too much to give it limbs. Use a lighter one")


def surface(M):
    """The parts of a model as it stands at rest, where the points of each begin, and all its points and triangles."""
    shown = [(q, m, A) for q, (_, m, A) in zip(M.parts, M.at(0, "none")[0]) if abs(np.linalg.det(A[:3, :3])) > 1e-17]; rest = lambda m: getattr(m, "rest", m); many = np.cumsum([0]+[len(rest(m).positions) for _, m, _ in shown])
    return shown, many, np.concatenate([rest(m).positions @ A[:3, :3].T+A[:3, 3] for _, m, A in shown]).astype(float), np.concatenate([rest(m).corners.reshape(-1, 3)+n for (_, m, _), n in zip(shown, many)]).astype(int)


def strung(meta, arrays, place, own, tell=lambda *a: None):
    """A model with bones in it: its parts as they stood, a tree of joints and how much of each moves every point.
    Where no limbs are found it stays as it was, and `rig` in what is kept says why."""
    from .around import Around
    from .model import Model, QUATERNION, quaternion
    affordable(meta, arrays); M = Model(meta, {k: v.copy() for k, v in arrays.items()}, [None]*(1+max(q["paint"] for q in meta["parts"]))); shown, many, P, F = surface(M); inner = np.linalg.inv(place); rest = lambda m: getattr(m, "rest", m); p = P @ place[:3, :3].T+place[:3, 3]
    H = float(np.ptp(p[:, 2])); _, first, one = np.unique(np.round((p-p.min(0))/(2e-5*H)).astype(np.int64), axis=0, return_index=True, return_inverse=True); one = one.ravel(); q, f = p[first], one[F]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    rows, unsure, why, solid = found(q, f, own, tell)
    if why: return {**meta, "rig": {"kind": own["kind"], "why": why, "limbs": []}}, arrays
    rig = {"kind": own["kind"], "height": H, "limbs": rows, "unsure": unsure, "torn": round(solid.torn, 3), "palms": {}, "ease": {}}; s = Strung(rig); s.palms = Around.facing(s, q, np.zeros(len(q))); rig["palms"] = {k: v.tolist() for k, v in s.palms.items()}; rig["ease"] = {k: np.asarray(v).tolist() for k, v in Around.at_ease(s).items()}
    lo, hi = q.min(0), q.max(0); hold = Binding(s, lambda at, reach: solid(at), lo, hi, cells=int(np.clip(170*np.max(hi-lo)/H, 120, 220))); W = hold.weights(q); W /= np.maximum(W.sum(1, keepdims=True), 1e-6); W = Around.eased(s, q, W, f, np.ones(len(q), bool), rounds=150) if any("arm" in l.name for l in s.limbs) else W
    piece = lumps(f, len(q)); n = piece.max()+1; size = np.maximum(np.bincount(piece, minlength=n), 1); share = lambda: np.stack([np.bincount(piece, W[:, b], n) for b in range(W.shape[1])], 1)/size[:, None]; mean = share()
    limb = np.repeat(np.arange(len(s.limbs)), np.diff(s.start)); whose = np.stack([mean[:, limb == i].sum(1) for i in range(len(s.limbs))], 1); few = (whose < .025)[:, limb]; clean = np.where(few[piece], 0, W); some = clean.sum(1) > .05; W[some] = clean[some]/clean[some].sum(1, keepdims=True)      # trousers are not held by a hand that hangs beside them
    W = parted(W, limb, f, piece); mean = share(); whose = np.stack([mean[:, limb == i].sum(1) for i in range(len(s.limbs))], 1)
    for i in range(1, len(s.limbs)):                                   # a piece that is nearly all one limb's has nothing to do with what it hangs beside
        own = slice(s.start[i], s.start[i+1]); m = np.flatnonzero((whose[:, i] > .66)[piece]); keep = W[m, own]; none = keep.sum(1) < 1e-3; keep[none] = mean[piece[m[none]], own]; W[m] = 0; W[m, own] = keep/np.maximum(keep.sum(1, keepdims=True), 1e-9)
    mean = share(); ends = np.full((2, n, 3), np.inf)
    for k in range(3): np.minimum.at(ends[0][:, k], piece, q[:, k]); np.minimum.at(ends[1][:, k], piece, -q[:, k])
    wide = (-ends[1]-ends[0]).max(1); stiff = (mean.max(1) > .72) | (wide < .07*H); some = stiff[piece]; W[some] = np.eye(W.shape[1], dtype=W.dtype)[mean.argmax(1)[piece[some]]]      # a hard piece, such as an eye, a shoe or the plate of a robot, goes with one bone
    top = np.argsort(-W, axis=1, kind="stable")[:, :4]; w = np.take_along_axis(W, top, 1); w[w < .004] = 0; w /= np.maximum(w.sum(1, keepdims=True), 1e-9); w = np.round(w*65535).astype(int); w[:, 0] += 65535-w.sum(1); skin = np.concatenate((np.pad(top, ((0, 0), (0, 4-top.shape[1]))), np.pad(w, ((0, 0), (0, 4-w.shape[1])))), 1).astype("u2")[one]

    # the file's own nodes made place for these: one that holds all of it, and the bones
    out, parts, axes = {}, [], M.axes; joints = np.concatenate([l.joints[:-1] if len(l.joints) > 1 else l.joints for l in s.limbs]) @ inner[:3, :3].T+inner[:3, 3]; above = np.full(1+len(joints), 0); above[0] = -1
    for i, l in enumerate(s.limbs):
        for k in range(max(1, len(l.joints)-1)): b = s.start[i]+k; above[1+b] = b if k else 1+s.start[s.up[i]]+s.grown[i] if s.up[i] >= 0 else 0
    back = np.linalg.inv(axes); scale = np.cbrt(np.linalg.det(back[:3, :3])); turn = quaternion((back[:3, :3]/scale)[None])[0]; nine = np.zeros((len(above), 9)); nine[:, 6:] = 1; nine[0] = [*back[:3, 3], *turn[:3], *[scale]*3]; fourth = np.ones(len(above)); fourth[0] = turn[3]
    local = np.array([j-(joints[a-1] if a > 0 else 0) for j, a in zip(joints, above[1:])]); nine[1:, :3] = local; amounts = M.base[9*len(M.nodes):][:len(M.shapes)]
    for i, ((part, m, A), n) in enumerate(zip(shown, many)):
        k = part["mesh"]; r = rest(m); L = np.linalg.inv(A[:3, :3]); unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12); out[f"{i}.p"], out[f"{i}.n"], out[f"{i}.w"], out[f"{i}.c"] = P[n:n+len(r.positions)].astype("f4"), unit(r.normals @ L).astype("f4"), arrays[f"{k}.w"], arrays[f"{k}.c"]
        for word in ("uv", "steps"):
            if f"{k}.{word}" in arrays: out[f"{i}.{word}"] = arrays[f"{k}.{word}"]
        if f"{k}.looks" in arrays: rows_ = arrays[f"{k}.looks"].copy(); rows_["p"], rows_["n"] = rows_["p"] @ A[:3, :3].T, rows_["n"] @ L; out[f"{i}.looks"] = rows_
        out[f"{i}.skin"], out[f"{i}.bones"] = skin[n:n+len(r.positions)], np.arange(1, len(above)); out[f"{i}.bind"] = np.tile(np.eye(4), (len(joints), 1, 1)); out[f"{i}.bind"][:, :3, 3] = -joints
        parts.append({**{a: v for a, v in part.items() if a != "instance"}, "mesh": i, "node": 0, "still": False, "bent": True})
    for k, v in upright(above, QUATERNION).items(): out["tree."+k] = v
    out["tree.own"], out["tree.base"] = np.tile(np.eye(4), (len(above), 1, 1)), np.concatenate((nine.ravel(), amounts, np.ones(len(above)), fourth)); names = ["figure", *s.names]
    return {**meta, "nodes": names, "bones": sorted(names[1:]), "parts": parts, "rig": rig}, out
