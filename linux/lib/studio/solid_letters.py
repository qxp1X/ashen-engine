"""Outlines cut into closed solids with a rounded front edge.

The Mac does this in mac/metal/Letters.mm, and what a letter looks like follows it: a flat front, an edge rounded
over by the bevel, straight sides and a flat back. The way there is another one. Where the edge can be moved in
corner by corner, NumPy lays the rounding as strips. Where a stroke is too thin for that, or pieces of a letter
overlap, a net of triangles sorts it out.

Lengths in here are whole numbers, FINE to a thousandth of the height of a capital, so no test of a side can be
wrong. x runs right and y up, as on paper. The letter lies left of its outline.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from math import ceil, pi, sqrt

import numpy as np

CAP = 1000                      # the height of a capital
FINE = 1024                     # whole numbers in a thousandth of it
CHORD = .3                      # how far a straight piece may leave its curve, in thousandths
BEND = pi/15                    # and how far one may turn from the last
SMOOTH = .98                    # a corner this slight is part of a curve
MOST = 10000                    # corners of letters that touch
WIDEST = 1 << 20                # and how far they reach, in thousandths
NOTCH = -.875                   # how sharp a notch gets its corner cut, as the cosine of the turn
LARGE = "A letter of this font is too large or has too many corners"
TINY = 2                        # whole numbers below which a side is gone


class Loop:
    """A closed outline: its corners, and which way the line comes to each and leaves it."""

    def __init__(self, p, come, go):
        self.p, self.come, self.go = p, come, go

    def back(self):
        return Loop(self.p[::-1], -self.go[::-1], -self.come[::-1])


def cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def unit(a):
    return a/np.maximum(np.sqrt((a*a).sum(-1, keepdims=True)), 1e-12)


def twice(p):
    """Twice the area inside, above zero if the inside is on the left."""
    p = p-p[0]
    return int(cross(p, np.roll(p, -1, 0)).sum())


# ---- from curves to corners ----------------------------------------------------------------------

def flatten(contours, scale):
    """Contours in the units of a font as loops of corners. `scale` makes them thousandths."""
    out, many = [], 0
    for start, pieces in contours:
        if not all(abs(v)*scale <= WIDEST for piece in (start, *pieces) for v in piece):
            raise ValueError(LARGE)
        at = np.array(start, float)
        P, come, go = [at[None]], [], []
        for piece in pieces:
            q = np.vstack((P[-1][-1:], np.reshape(piece, (-1, 2))))
            d = np.diff(q, axis=0)
            size = np.sqrt((d*d).sum(1))*scale
            if size.sum() < .05:                                         # a scrap too small to see
                continue
            d = d[size > 1e-6]
            ways = unit(d)
            if len(ways) == 1 or np.abs(cross(ways[1:], ways[:-1])).max() < 1e-6 and (ways[1:]*ways[:-1]).sum(1).min() > 0:
                n, ways = 1, ways[[0, -1]]
            else:
                turn = np.abs(np.arctan2(cross(ways[:-1], ways[1:]), (ways[1:]*ways[:-1]).sum(1))).sum()
                power = len(q)-1
                second = np.sqrt((np.diff(q, 2, axis=0)**2).sum(1)).max()*scale*power*(power-1)
                n = max(1, ceil(sqrt(second/(8*CHORD))), ceil(turn/BEND))
            many += n
            if many > MOST:                                              # known before there is room for them
                raise ValueError(LARGE)
            if n == 1:
                P.append(q[-1:])
                go.append(ways[:1])
                come.append(ways[-1:])
                continue
            t = np.linspace(0, 1, n+1)[:, None]
            s = 1-t
            if len(q) == 3:
                p, w = s*s*q[0]+2*s*t*q[1]+t*t*q[2], s*(q[1]-q[0])+t*(q[2]-q[1])
            else:
                p = s**3*q[0]+3*s*s*t*q[1]+3*s*t*t*q[2]+t**3*q[3]
                w = s*s*(q[1]-q[0])+2*s*t*(q[2]-q[1])+t*t*(q[3]-q[2])
            p[-1] = q[-1]
            w = unit(w)
            w[0], w[-1] = ways[0], ways[-1]
            P.append(p[1:])
            go.append(w[:-1])
            come.append(w[1:])
        if not go:
            continue
        P, come, go = np.concatenate(P), np.concatenate(come), np.concatenate(go)
        if np.abs(P[-1]-P[0]).max()*scale > .05:                         # the file leaves the last line to us
            last = unit(P[:1]-P[-1:])
            come, go = np.vstack((come, last)), np.vstack((go, last))
        else:
            P = P[:-1]
        loop = tidy(np.rint(P*scale*FINE).astype("i8"), np.roll(come, 1, 0), go)
        if loop:
            out.append(loop)
    return out


def tidy(p, come, go):
    """Join corners in one place. Where a line does not run the way its corner says, believe the line."""
    while True:
        same = (p == np.roll(p, 1, 0)).all(1)
        if not same.any():
            break
        if len(p)-same.sum() < 3:
            return None
        go = go.copy()
        for k in np.flatnonzero(same)[::-1]:                             # the one before takes over its way out
            go[k-1] = go[k]
        p, come, go = p[~same], come[~same], go[~same]
    if len(p) < 3 or abs(twice(p)) < 2*FINE*FINE:
        return None
    way = unit((np.roll(p, -1, 0)-p).astype(float))
    before = np.roll(way, 1, 0)
    come = np.where(((before*come).sum(1) < .97)[:, None], before, come)
    go = np.where(((way*go).sum(1) < .97)[:, None], way, go)
    return Loop(p, come, go)


# ---- does it cross itself -------------------------------------------------------------------------

def crosses(loops):
    """Whether any two sides meet anywhere but in a corner they share."""
    A, B = np.concatenate([l.p for l in loops]), np.concatenate([np.roll(l.p, -1, 0) for l in loops])
    n = len(A)
    after, start = np.empty(n, "i8"), 0
    for l in loops:
        m = len(l.p)
        after[start:start+m] = start+(np.arange(m)+1) % m
        start += m
    d = B-A
    fold = d[after]
    if ((cross(d, fold) == 0) & ((d*fold).sum(1) < 0)).any():
        return True
    low, high = np.minimum(A, B), np.maximum(A, B)
    some = max(1, 2**20//n)                                              # sides at a time, for a million pairs
    for k in range(0, n, some):
        near = ((low[k:k+some, None] <= high) & (low <= high[k:k+some, None])).all(-1)
        i, j = np.nonzero(near)
        i += k
        keep = (i < j) & (after[i] != j) & (after[j] != i)
        i, j = i[keep], j[keep]
        a, b = np.sign(cross(d[i], A[j]-A[i])), np.sign(cross(d[i], B[j]-A[i]))
        c, e = np.sign(cross(d[j], A[i]-A[j])), np.sign(cross(d[j], B[i]-A[j]))
        if ((a*b <= 0) & (c*e <= 0)).any():
            return True
    return False


def around(points, loop):
    """How often a loop runs around each of some points that do not lie on it."""
    a, b = loop.p, np.roll(loop.p, -1, 0)
    up = (a[:, 1] <= points[:, None, 1]) & (b[:, 1] > points[:, None, 1])
    down = (b[:, 1] <= points[:, None, 1]) & (a[:, 1] > points[:, None, 1])
    side = cross(b-a, points[:, None]-a)
    return (up & (side > 0)).sum(1)-(down & (side < 0)).sum(1)


def within(loops):
    """How often the others run around each of some loops that do not meet."""
    first = np.array([l.p[0] for l in loops])
    count = np.zeros(len(loops), "i8")
    for k, l in enumerate(loops):
        others = np.arange(len(loops)) != k
        count[others] += around(first[others], l)
    return count.tolist()


def clean(loops):
    """What is inside, with the inside on the left of every loop. A spot is inside if the outline runs around it at all,
    as it is when a title is drawn. That also joins pieces that overlap, as in the letters of variable fonts."""
    if not loops:
        return []
    if crosses(loops):
        net = Net()
        for l in loops:
            net.loop(l.p, 1)
        return net.outline(lambda n: n != 0, loops)
    out = []
    for l, n in zip(loops, within(loops)):
        turn = 1 if twice(l.p) > 0 else -1
        if (n != 0) != (n+turn != 0):                                    # else both sides of it are the same
            out.append(l if (n == 0) == (turn > 0) else l.back())
    return out


# ---- triangles ------------------------------------------------------------------------------------

class Net:
    """Delaunay triangles over some points that keep the lines they are given.

    A triangle is known by its three sides: `E[a, b]` is the corner across from the side from a to b, which has the
    triangle on its left. `held` has the lines that stay, and how much more often the outline runs around the left of
    each than around its right. Where two lines cross, both get a corner there."""

    def __init__(self):
        far = 16*WIDEST*FINE
        self.p = [(-far, -far), (far, -far), (0, far)]
        self.E = {(0, 1): 2, (1, 2): 0, (2, 0): 1}
        self.at, self.held, self.known = [1, 2, 0], {}, {}
        self.steps = 0

    def side(self, a, b, c):
        (ax, ay), (bx, by), (cx, cy) = self.p[a], self.p[b], self.p[c]
        return (bx-ax)*(cy-ay)-(by-ay)*(cx-ax)

    def flip(self, a, b):
        """Turn the side that two triangles share."""
        E, at = self.E, self.at
        c, d = E.pop((a, b)), E.pop((b, a))
        E[a, d], E[d, c], E[c, a] = c, a, d
        E[d, b], E[b, c], E[c, d] = c, d, b
        at[a], at[b] = d, c
        return c, d

    def settle(self, sides):
        """Flip until no triangle has a corner of its neighbour inside its circle."""
        E, held, points = self.E, self.held, self.p
        while sides:
            a, b = sides.pop()
            c, d = E.get((a, b)), E.get((b, a))
            if c is None or d is None or (a, b) in held:
                continue
            x, y = points[d]
            ax, ay = points[a]
            bx, by = points[b]
            cx, cy = points[c]
            ax -= x
            ay -= y
            bx -= x
            by -= y
            cx -= x
            cy -= y
            if (ax*ax+ay*ay)*(bx*cy-by*cx)-(bx*bx+by*by)*(ax*cy-ay*cx)+(cx*cx+cy*cy)*(ax*by-ay*bx) > 0:
                self.flip(a, b)
                sides += (a, d), (d, b), (b, c), (c, a)

    def add(self, q, near=None):
        """A point, or the one that is there already."""
        v = self.known.get(q)
        if v is not None:
            return v
        E, points, at = self.E, self.p, self.at
        v = self.known[q] = len(points)
        points.append(q)
        x, y = q
        a = v-1 if near is None else near
        b = at[a]
        c = E[a, b]
        passed, on = 0, None
        while passed < 3:                                                # walk to where it falls
            ax, ay = points[a]
            bx, by = points[b]
            s = (bx-ax)*(y-ay)-(by-ay)*(x-ax)
            if s < 0:
                self.step()                                              # over that side, which is fine from here
                if self.steps*40503 >> 12 & 1:
                    b, c, passed = E[b, a], b, 1
                else:                                                    # by turns, so that it never walks in circles
                    a, c, passed = E[b, a], a, 0
                on = None
                continue
            if s == 0:
                on = a, b, c
            passed += 1
            a, b, c = b, c, a
        if on is None:
            E[a, b], E[b, v], E[v, a] = v, a, b
            E[b, c], E[c, v], E[v, b] = v, b, c
            E[c, a], E[a, v], E[v, c] = v, c, a
            at.append(a)
            self.settle([(a, b), (b, c), (c, a)])
            return v
        a, b, c = on
        d = E.pop((b, a))                                                # it lies on the side from a to b
        del E[a, b]
        E[b, c], E[c, v], E[v, b] = v, b, c
        E[c, a], E[a, v], E[v, c] = v, c, a
        E[a, d], E[d, v], E[v, a] = v, a, d
        E[d, b], E[b, v], E[v, d] = v, d, b
        at[a] = at[b] = v
        at.append(a)
        n = self.held.pop((a, b), None)
        if n is not None:
            del self.held[b, a]
            self.hold(a, v, n)
            self.hold(v, b, n)
        self.settle([(b, c), (c, a), (a, d), (d, b)])
        return v

    def step(self):
        self.steps += 1
        if self.steps > 200*MOST:
            raise ValueError("The outlines of these letters are too tangled to cut")

    def hold(self, a, b, n):
        held = self.held
        held[a, b] = held.get((a, b), 0)+n
        held[b, a] = held.get((b, a), 0)-n

    def loop(self, p, n):
        """Hold a closed line through some points, around `n` letters more."""
        ids = []
        for q in map(tuple, p.tolist()):
            ids.append(self.add(q, ids[-1] if ids else None))
        for a, b in zip(ids, ids[1:]+ids[:1]):
            self.line(a, b, n)
        return ids

    def line(self, a, b, n):
        """Keep the line from a to b. One that tells nothing apart, with n = 0, gives way to those that are there."""
        E, points, held = self.E, self.p, self.held
        todo = [(a, b, n)]
        while todo:
            a, b, n = todo.pop()
            self.step()
            if a == b:
                continue
            if (a, b) in E:
                self.hold(a, b, n)
                continue
            (ax, ay), (bx, by) = points[a], points[b]
            c = self.at[a]
            s = self.side(a, b, c)
            for _ in range(len(points)):                                 # around a, to the triangle the line leaves by
                d = E[a, c]
                r = self.side(a, b, d)
                if s < 0 < r or s == 0 and (points[c][0]-ax)*(bx-ax)+(points[c][1]-ay)*(by-ay) > 0:
                    break
                c, s = d, r
            else:
                raise ValueError("The outlines of these letters are too tangled to cut")
            if s == 0:                                                   # it runs through c
                todo += (c, b, n), (a, c, n)
                continue
            crossed = []
            while True:                                                  # c on its right, d on its left
                if (c, d) in held:
                    break
                crossed.append((c, d))
                e = E[d, c]
                if e == b:
                    break
                s = self.side(a, b, e)
                if s == 0:
                    break
                if s < 0:
                    c = e
                else:
                    d = e
            if (c, d) in held:
                if not n:
                    continue
                f, g = self.side(a, b, c), self.side(a, b, d)
                (cx, cy), (dx, dy) = points[c], points[d]
                own = held.pop((c, d))
                del held[d, c]
                f = -f
                g += f
                v = self.add((cx+(2*f*(dx-cx)+g)//(2*g), cy+(2*f*(dy-cy)+g)//(2*g)), c)
                todo += (v, b, n), (a, v, n), (v, d, own), (c, v, own)
                continue
            if e != b:
                todo += (e, b, n), (a, e, n)
                continue
            made = []
            while crossed:                                               # turn the sides in its way
                self.step()
                c, d = crossed.pop(0)
                u, w = E[c, d], E[d, c]
                if self.side(u, w, d) <= 0 or self.side(w, u, c) <= 0:
                    crossed.append((c, d))                               # not yet: the two do not make a convex shape
                    continue
                self.flip(c, d)
                su, sw = self.side(a, b, u), self.side(a, b, w)
                (crossed if su*sw < 0 else made).append((u, w))
            self.hold(a, b, n)
            self.settle(made)

    def spots(self, keep):
        """The triangles where the outline runs around a number of times that `keep` likes, one side of each."""
        E, held = self.E, self.held
        a, b = 0, self.at[0]
        count, todo, out = {}, [(a, b, 0)], []
        while todo:
            a, b, n = todo.pop()
            if (a, b) in count:
                continue
            c = E[a, b]
            count[a, b] = count[b, c] = count[c, a] = n
            if keep(n):
                out.append((a, b, c))
            for i, j in ((a, b), (b, c), (c, a)):
                if (j, i) in E and (j, i) not in count:
                    todo.append((j, i, n-held.get((i, j), 0)))
        return out, count

    def rim(self, keep):
        """The triangles inside and the sides between inside and outside."""
        some, count = self.spots(keep)
        return some, [(i, j) for a, b, c in some for i, j in ((a, b), (b, c), (c, a)) if not keep(count.get((j, i), 0))]

    def outline(self, keep, loops):
        """What is inside as new loops, that know the ways of the old ones at the corners they still have."""
        _, rim = self.rim(keep)
        after = {}
        for a, b in rim:
            after.setdefault(a, []).append(b)
        known = {}
        for l in loops:
            for q, come, go in zip(map(tuple, l.p.tolist()), l.come, l.go):
                known.setdefault(q, (come, go))
        out = []
        while after:
            a = next(iter(after))
            ids = [a]
            while True:
                some = after[ids[-1]]
                b = some.pop()
                if not some:
                    del after[ids[-1]]
                if b == a:
                    break
                ids.append(b)
            p = np.array([self.p[k] for k in ids], "i8")
            way = unit((np.roll(p, -1, 0)-p).astype(float))
            come, go = np.roll(way, 1, 0), way.copy()
            for k, i in enumerate(ids):
                if self.p[i] in known:
                    x, y = known[self.p[i]]
                    if x@come[k] > .97:
                        come[k] = x
                    if y@go[k] > .97:
                        go[k] = y
            loop = tidy(p, come, go)
            if loop:
                out.append(loop)
        return out


# ---- the rounded edge ------------------------------------------------------------------------------

def notched(l):
    """A loop ready to be moved in, and the way of its sides. Where two strokes meet in a sharp notch it gets a side with
    no length, which cuts off the corner that would otherwise go far into the letter."""
    way = unit((np.roll(l.p, -1, 0)-l.p).astype(float))
    before = np.roll(way, 1, 0)
    at = np.flatnonzero((cross(before, way) < 0) & ((before*way).sum(1) < NOTCH))
    if not len(at):
        return l, way
    over = unit(before[at]+way[at])
    come, go = l.come.copy(), np.insert(l.go, at, over, 0)
    return Loop(np.insert(l.p, at, l.p[at], 0), np.insert(come, at+1, over, 0), go), np.insert(way, at, over, 0)


def moved(loop, way, far):
    """The corners of a loop moved in, one for each it had, with None if that is not a matter of corners alone.
    Sides too short to keep up go, and their corners fall together."""
    p = loop.p.astype(float)
    kept = np.arange(len(p))                                             # side k runs from corner k to the next
    while True:
        if len(kept) < 3:
            return None
        u, q = way[kept], p[kept]
        before = np.roll(u, 1, 0)
        turn, along = cross(before, u), (before*u).sum(1)
        if (along < -.999).any():
            return None
        nb, nu = np.column_stack((-before[:, 1], before[:, 0])), np.column_stack((-u[:, 1], u[:, 0]))
        c, d = (np.roll(q, 1, 0)*nb).sum(1)+far, (q*nu).sum(1)+far        # both sides as lines: nb.x = c, nu.x = d
        flat = np.abs(turn) < 1e-4
        if (flat & (np.abs(np.roll(kept, 1)+1-kept) % len(p) != 0)).any():
            return None
        safe = np.where(flat, 1, turn)
        at = np.column_stack(((c*nu[:, 1]-d*nb[:, 1])/safe, (nb[:, 0]*d-nu[:, 0]*c)/safe))
        at = np.where(flat[:, None], q+far*unit(nb+nu), at)
        long = ((np.roll(at, -1, 0)-at)*u).sum(1)
        worst = long.argmin()
        if long[worst] > TINY:
            break
        kept = np.delete(kept, worst)
    # The corner a side begins at. One whose side is gone goes where the next side begins.
    whose = np.searchsorted(kept, np.arange(len(p))) % len(kept)
    return np.rint(at[whose]).astype("i8")


def shrunk(loops, far):
    """The outline moved in by any distance. Every side lays a strip that wide on the letter, and what no strip covers is
    left. The line below runs around each spot once, less once for every strip on it."""
    easy = []
    for l, way in map(notched, loops):                                   # corner by corner is ten times faster
        p = moved(l, way, far)
        if p is None:
            break
        one = tidy(p, l.come, l.go)
        if one is None or (twice(one.p) > 0) != (twice(l.p) > 0):
            break
        easy.append(one)
    else:
        if not crosses(easy) and within(easy) == within(loops):
            return easy
    net = Net()
    for l in loops:
        p = l.p.astype(float)
        way = unit(np.roll(p, -1, 0)-p)
        before = np.roll(way, 1, 0)
        left, right = (np.column_stack((-w[:, 1], w[:, 0]))*far for w in (before, way))
        turn, along = cross(before, way), 1+(before*way).sum(1)
        some = []
        for k in range(len(p)):
            if turn[k] > 1e-4:                                           # the strips lie over each other here
                some += p[k]+left[k], p[k], p[k]+right[k]
            elif along[k] > .125:
                some.append(p[k]+(left[k]+right[k])/along[k])
            else:
                some += p[k]+left[k], p[k]+right[k]
        net.loop(np.rint(some).astype("i8"), 1)
    # Corners that moved keep their ways. outline() knows them by place, so tell it the new places.
    ways = []
    for l in loops:
        p = l.p.astype(float)
        way = unit(np.roll(p, -1, 0)-p)
        before = np.roll(way, 1, 0)
        left, right = (np.column_stack((-w[:, 1], w[:, 0]))*far for w in (before, way))
        at = p+(left+right)/np.maximum(1+(before*way).sum(1), .1)[:, None]
        ways.append(Loop(np.rint(at).astype("i8"), l.come, l.go))
    return net.outline(lambda n: n > 0, ways)


def carve(loops, depth, bevel):
    """Clean outlines as one closed solid: positions, normals and three corners for each triangle, for capitals 1 high.
    `depth` and `bevel` are shares of that height."""
    deep, over = depth*CAP*FINE, bevel*CAP*FINE
    steps = min(12, max(4, ceil(4*sqrt(bevel*CAP/12)))) if over >= 8*TINY else 0
    ins = [over*(1-np.cos(pi/2*k/steps)) for k in range(steps+1)] if steps else [0]
    y = [-deep/2+(over*(1-np.sin(pi/2*k/steps)) if steps else 0) for k in range(steps+1)]
    parts = strips(loops, ins, y) if steps else None
    if parts:
        front, last = Net(), parts.pop()
        for p in last:
            front.loop(p, 1)
        flat, _ = front.rim(lambda n: n > 0)
        # Rings that went past each other enclose less than nothing somewhere.
        if sum(front.side(*tri) for tri in flat) != sum(map(twice, last)):
            parts = None
    if parts is None:
        front = Net()
    if parts is None and steps:
        parts, rim = woven(loops, ins, y, front)
    else:
        if not steps:
            parts = []
            for l in loops:
                front.loop(l.p, 1)
            flat, _ = front.rim(lambda n: n > 0)
        rim = [(l.p, np.roll(l.p, -1, 0), out(l.go), np.roll(out(l.come), -1, 0)) for l in map(bends, loops)]
        parts.append(face(front, flat, y[-1], -1))
    A, B, NA, NB = (np.concatenate(some) for some in zip(*rim))
    if deep/2-y[0] > TINY:                                               # the straight sides
        near, far = np.full(len(A), y[0]), np.full(len(A), deep/2)
        a, b, c, d = lift(A, near), lift(A, far), lift(B, far), lift(B, near)
        na, nb = lift(NA, 0*near), lift(NB, 0*near)
        parts += (np.stack((a, b, c), 1), np.stack((na, na, nb), 1)), (np.stack((a, c, d), 1), np.stack((na, nb, nb), 1))
    back = Net()
    ends = [(back.add(tuple(a)), back.add(tuple(b))) for a, b in zip(A.tolist(), B.tolist())]
    for a, b in ends:
        back.line(a, b, 1)
    some, _ = back.rim(lambda n: n > 0)
    parts.append(face(back, some, deep/2, 1))
    P, N = np.concatenate([p for p, _ in parts]).reshape(-1, 3), np.concatenate([n for _, n in parts]).reshape(-1, 3)
    keys = np.column_stack((np.rint(P), np.rint(N*16383))).astype("i8")
    order = np.lexsort(keys.T)
    fresh = np.r_[True, (keys[order[1:]] != keys[order[:-1]]).any(1)]
    corners = np.empty(len(P), "u4")
    corners[order] = np.cumsum(fresh)-1
    first = order[fresh]
    return (P[first]/(CAP*FINE)).astype("f4"), N[first].astype("f4"), corners


def lift(p, y):
    return np.column_stack((p[..., 0], y, p[..., 1])).astype(float)


def out(way):
    """The way out of a letter that lies left of a line."""
    return np.column_stack((way[:, 1], -way[:, 0]))


def bends(l):
    """A bend this slight is one curve, so both sides of it share a normal."""
    slight = ((l.come*l.go).sum(1) > SMOOTH)[:, None]
    both = unit(l.come+l.go)
    return Loop(l.p, np.where(slight, both, l.come), np.where(slight, both, l.go))


def face(net, some, y, way):
    """The flat front or back over some triangles of a net."""
    if not some:
        return np.empty((0, 3, 3)), np.empty((0, 3, 3))
    p = np.array(net.p[3:], "i8")[np.array(some, "i8")[:, ::-1 if way > 0 else 1]-3]
    P = np.stack((p[..., 0], np.full(p.shape[:2], y), p[..., 1]), -1).astype(float)
    N = np.zeros_like(P)
    N[..., 1] = way
    return P, N


def strips(loops, ins, y):
    """The rounding as strips from ring to ring, and the last ring. None if the rings do not follow each other corner by corner."""
    ready = [notched(l) for l in loops]
    rings = [[l.p for l, _ in ready]]
    for far in ins[1:]:
        ring = [moved(l, way, far) for l, way in ready]
        if any(p is None for p in ring):
            return None
        rings.append(ring)
    # What the last ring is made of. Corners that fell together count once.
    last = [p[(p != np.roll(p, 1, 0)).any(1)] for p in rings[-1]]
    if any(len(p) < 3 or twice(p)*twice(l.p) <= 0 for p, l in zip(last, loops)) or crosses([Loop(p, p, p) for p in last]):
        return None
    parts, steps = [], len(ins)-1
    for which, l in enumerate(bends(l) for l, _ in ready):
        go, come = out(l.go), np.roll(out(l.come), -1, 0)
        for k in range(steps):
            a, d = rings[k][which], rings[k+1][which]
            b, c = np.roll(a, -1, 0), np.roll(d, -1, 0)
            # Either way across will do if it leaves no triangle on its back.
            one = cross(b-a, c-a), cross(c-a, d-a)
            two = cross(b-a, d-a), cross(c-b, d-b)
            pick = np.minimum(*one) >= np.minimum(*two)
            worst = np.where(pick, np.minimum(*one), np.minimum(*two))
            if (worst < -2*TINY*np.abs(np.concatenate((b-a, c-a, d-a), 1)).max(1)).any():   # rounding aside
                return None
            lean = pi/2*np.array([k, k+1])/steps
            pa, pb, pc, pd = lift(a, np.full(len(a), y[k])), lift(b, np.full(len(a), y[k])), lift(c, np.full(len(a), y[k+1])), lift(d, np.full(len(a), y[k+1]))
            na, nb = (lift(n*np.cos(lean[0]), np.full(len(a), -np.sin(lean[0]))) for n in (go, come))
            nd, nc = (lift(n*np.cos(lean[1]), np.full(len(a), -np.sin(lean[1]))) for n in (go, come))
            for area, first, second, mask in ((one, ((pa, na), (pb, nb), (pc, nc)), ((pa, na), (pc, nc), (pd, nd)), pick),
                                              (two, ((pa, na), (pb, nb), (pd, nd)), ((pb, nb), (pc, nc), (pd, nd)), ~pick)):
                for size, tri in zip(area, (first, second)):
                    keep = mask & ~same(tri)
                    parts.append((np.stack([p for p, _ in tri], 1)[keep], np.stack([n for _, n in tri], 1)[keep]))
    return [*parts, last]


def same(tri):
    """Triangles of which two corners fell together."""
    a, b, c = (p for p, _ in tri)
    return (a == b).all(1) | (b == c).all(1) | (c == a).all(1)


def woven(loops, ins, y, net):
    """The front of a letter whose strokes are thinner than the bevel, or whose corners come in each other's way. All rings
    go into one net. Where a stroke is too thin for a ring, that ring is not there, and its edges meet in a ridge."""
    steps, level, ways, lines = len(ins)-1, {}, {}, {}
    for k, far in enumerate(ins):
        for l in map(bends, shrunk(loops, far) if k else loops):
            ids = [net.add(q) for q in map(tuple, l.p.tolist())]
            go, come = out(l.go), out(l.come)
            for q, i in enumerate(ids):
                level.setdefault(i, k)
                ways.setdefault(i, []).extend((come[q], go[q]))
            for q, i in enumerate(ids):
                j = ids[(q+1) % len(ids)]
                net.line(i, j, 0 if k else 1)
                if not k:
                    lines[i, j] = go[q], come[(q+1) % len(ids)]
    some, rim = net.rim(lambda n: n > 0)
    p = np.array(net.p, float)
    high = np.array([y[level.get(i, 0)] for i in range(len(p))])
    P, N = [], []
    for tri in some:
        q = p[list(tri)]
        h = high[list(tri)]
        d, e = q[1]-q[0], q[2]-q[0]
        area = d[0]*e[1]-d[1]*e[0]
        u, v = h[1]-h[0], h[2]-h[0]
        slope = np.array([u*e[1]-v*d[1], v*d[0]-u*e[0]])/area                # how y grows: away from the edge it falls
        size = sqrt(slope@slope)
        for i, (x, z), hi in zip(tri, q, h):
            lean = pi/2*level.get(i, 0)/steps
            own, way = ways.get(i, ()), np.zeros(2)
            if size > 1e-9:
                way = slope/size
                near = max(own, key=lambda w: w@way, default=way)
                if near@way > .5:
                    way = near
            elif own:                                                    # level, between two sides of a ring: go on as they do
                way = unit(sum(own))
            n = np.array([way[0]*np.cos(lean), -np.sin(lean), way[1]*np.cos(lean)])
            if n@n < 1e-6:
                n = np.array([0., -1, 0])
            P.append((x, hi, z))
            N.append(n/sqrt(n@n))
    sides = []
    for a, b in rim:
        straight = out(unit(p[[b]]-p[[a]]))[0]
        sides.append((p[a], p[b], *lines.get((a, b), (straight, straight))))
    return [(np.array(P).reshape(-1, 3, 3), np.array(N).reshape(-1, 3, 3))], [tuple(np.array([s[k] for s in sides]).astype("i8" if k < 2 else float) for k in range(4))]


def cut(letters, depth, bevel):
    """Letters that belong together as one solid. `letters` are (clean outlines, place) of each."""
    many = sum(len(l.p) for loops, _ in letters for l in loops)
    if many > MOST or max(abs(v) for _, place in letters for v in place)*CAP > WIDEST:
        raise ValueError(f"These letters touch and reach too far or have more than {MOST} corners together. Set them further apart or break the line")
    whole = [Loop(l.p+np.rint(np.multiply(place, CAP*FINE)).astype("i8"), l.come, l.go) for loops, place in letters for l in loops]
    return carve(whole if len(letters) == 1 else clean(whole), depth, bevel)
