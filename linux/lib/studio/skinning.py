"""Bend a model from a file on the processor, as coreSkin and coreShape do on the Mac's GPU.

Every bone carries a point along with its whole matrix and the shares of up to eight are added. A normal
goes with the cofactors of the same sum, which keeps it upright where a bone also stretches. What holds
for every pose, the table of shares, is made once for each skin. A pose that comes again is not worked out again.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from weakref import ref

import numpy as np
from scipy.sparse import csr_matrix

from .found import together

BLOCK = 16384                                        # points at a time, which stay in the processor's cache
_shares, _posed = {}, {}


def _kept(table, thing, make):
    """What was made for an array or a mesh, for as long as that is there."""
    key = id(thing)
    if key not in table or table[key][0]() is not thing:
        table[key] = ref(thing, lambda gone: table.pop(key, None) if key in table and table[key][0] is gone else None), make()
    return table[key][1]


def shares(skin):
    """The bones of each point in blocks: which points, and a sparse table of the share of each bone."""
    ways = skin.shape[1]//2
    out = []
    for start in range(0, len(skin), BLOCK):
        own = skin[start:start+BLOCK]
        rows, k = np.nonzero(own[:, ways:])
        table = csr_matrix((own[rows, ways+k].astype("f4")/np.float32(65535), (rows, own[rows, k].astype("i4"))),
                           (len(own), int(own[:, :ways].max(initial=0))+1))
        out.append((slice(start, start+len(own)), table))
    return out


def bend(p, n, skin, bones):
    """Points and normals where the bones take them."""
    rows = np.ascontiguousarray(bones, "f4").reshape(-1, 12)
    pieces = _kept(_shares, skin, lambda: shares(skin))
    if len(skin) != len(p) or any(table.shape[1] > len(rows) for _, table in pieces):
        raise ValueError("Every vertex needs a place on the bones")
    P, N = np.empty((len(p), 3), "f4"), np.empty((len(p), 3), "f4")

    def work(piece):
        some, table = piece
        x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3 = (table @ rows[:table.shape[1]]).T
        a, b, c = p[some].T
        P[some] = np.stack((x0*a+x1*b+x2*c+x3, y0*a+y1*b+y2*c+y3, z0*a+z1*b+z2*c+z3), 1)
        u, v, w = n[some].T
        a0, a1, a2 = y1*z2-y2*z1, y2*z0-y0*z2, y0*z1-y1*z0
        m = np.stack((a0*u+a1*v+a2*w,
                      (z1*x2-z2*x1)*u+(z2*x0-z0*x2)*v+(z0*x1-z1*x0)*w,
                      (x1*y2-x2*y1)*u+(x2*y0-x0*y2)*v+(x0*y1-x1*y0)*w), 1)
        size = np.sqrt((m*m).sum(1))*np.where(x0*a0+x1*a1+x2*a2 < 0, -1, 1).astype("f4")
        flat = np.abs(size) <= 1e-20
        size[flat] = 1
        N[some] = np.where(flat[:, None], n[some], m/size[:, None])

    together(work, pieces)
    return P, N


def posed(mesh):
    """The solid that a `Moved` of model.py is in its pose, with a normal of its own at every point."""
    from .model import Solid
    rest = mesh.rest
    now = b"" if mesh.bones is None else mesh.bones.tobytes(), tuple(mesh.amounts)
    seen = _kept(_posed, rest, dict)
    if seen.get("pose") != now:
        p, n = rest.positions, rest.normals
        if mesh.amounts:
            p, n = p.copy(), n.copy()
            for first, count, amount in mesh.amounts:
                row = mesh.shapes[first:first+count]
                p[row["at"]] += np.float32(amount)*row["p"]
                n[row["at"]] += np.float32(amount)*row["n"]
        if mesh.bones is not None:
            p, n = bend(p, n, mesh.skin, mesh.bones)
        size = np.sqrt((n*n).sum(1))
        if (lost := ~(size > 1e-12)).any():              # a shape can turn a normal into nothing
            n = np.where(lost[:, None], rest.normals, n)
        for a in (p, n):
            a.setflags(write=False)
        seen["pose"], seen["solid"] = now, Solid(p, n, rest.wrap, rest.corners, rest.paint)
    return seen["solid"]
