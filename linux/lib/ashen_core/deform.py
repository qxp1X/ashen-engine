"""Evaluate the poses of imported models and sculptures before expanding the indexed mesh for OpenGL."""
from copy import copy
import ctypes as ct

import numpy as np

from studio.flatten import LIMIT, filled


def _cofactors(linear):
    """Signed cofactors give the normal transform even at singular blends."""
    # Keep each component contiguous while forming the nine minors.
    (a, b, c), (d, e, f), (g, h, i) = np.ascontiguousarray(linear.transpose(1, 2, 0))
    cof = np.empty((3, 3, len(linear)), dtype=linear.dtype)
    cof[0] = e*i - f*h, f*g - d*i, d*h - e*g
    cof[1] = h*c - i*b, i*a - g*c, g*b - h*a
    cof[2] = b*f - c*e, c*d - a*f, a*e - b*d
    det = a*cof[0, 0] + b*cof[0, 1] + c*cof[0, 2]
    cof *= np.where(det < 0, -1, 1).astype(linear.dtype)
    return cof.transpose(2, 0, 1)


def pose_scene(scene):
    """Share local deformation within one pose, before applying each placement."""
    from studio.bones import Bent
    from studio.model import Moved
    result = copy(scene)
    result.objects = []
    shared = {}
    for item in scene.objects:
        mesh = item.mesh
        if isinstance(mesh, Moved):
            # Instances share the imported arrays but receive fresh joint
            # matrices. Compare those exactly. The scene keeps the source
            # arrays alive until this per-pose table goes out of scope.
            bones = mesh.bones
            joints = None if bones is None else (bones.shape, bones.dtype, bones.tobytes())
            key = id(mesh.rest), id(mesh.skin), id(mesh.shapes), tuple(mesh.amounts), joints
            if key not in shared:
                shared[key] = posed(mesh)
            item = copy(item)
            item.mesh = shared[key]
        elif isinstance(mesh, Bent) and "bind" not in vars(mesh):   # a figure from a picture brings its own and needs the Mac
            key = id(mesh.rest), mesh.bones.shape, mesh.bones.tobytes()
            if key not in shared:
                shared[key] = bent(mesh)
            item = copy(item)
            item.mesh = shared[key]
        result.objects.append(item)
    return result


def fitted(scene):
    """Take sculptures in fewer points when they would not fit: all of them as seen from further off."""
    from studio.clay import FINEST
    result, dot = scene, FINEST
    while sum(map(filled, result.objects)) > 3*LIMIT and any(hasattr(item.mesh, "seen") for item in result.objects) and dot < .1:
        dot *= 2**.5
        result = copy(scene)
        result.objects = [copy(item) for item in scene.objects]
        for item in result.objects:
            if hasattr(item.mesh, "seen"):
                item.mesh = item.mesh.seen(dot)
    return result


def posed(mesh):
    """Apply shape deltas, then skin the vertices and inverse-transpose their normals."""
    out = copy(mesh.rest)
    if hasattr(mesh, "alive"):
        out.alive = mesh.alive  # a layer of a place keeps the light of its picture
    p, n = out.positions.copy(), out.normals.copy()
    for start, size, weight in mesh.amounts:
        changes = mesh.shapes[start:start+size]
        p[changes["at"]] += weight * changes["p"]
        n[changes["at"]] += weight * changes["n"]
    if mesh.bones is not None:
        ways = mesh.skin.shape[1] // 2
        bone_normals = None
        # Bound temporary storage even for a large skin with many influences.
        for start in range(0, len(p), 16384):
            part = slice(start, start+16384)
            skin = mesh.skin[part]
            # Import sorts weights largest first and quantizes each row to sum
            # to 65535. A rigid batch needs just one transform per bone.
            if np.all(skin[:, ways] == 65535):
                if bone_normals is None:
                    bone_normals = _cofactors(mesh.bones[:, :, :3])
                matrix = np.take(mesh.bones, skin[:, 0], axis=0)
                cof = np.take(bone_normals, skin[:, 0], axis=0)
            else:
                matrix = np.zeros((len(skin), 3, 4), "f4")
                for k in range(ways):
                    weights = skin[:, ways+k]
                    if not weights.any():
                        continue
                    weight = weights.astype("f4") / 65535
                    matrix += np.take(mesh.bones, skin[:, k], axis=0) * weight[:, None, None]
                cof = _cofactors(matrix[:, :, :3])
            p[part] = np.einsum("nij,nj->ni", matrix[:, :, :3], p[part]) + matrix[:, :, 3]
            turned = np.einsum("nij,nj->ni", cof, n[part])
            length = np.sqrt(np.einsum("ij,ij->i", turned, turned))[:, None]
            np.divide(turned, length, out=n[part], where=length > 1e-20)
    out.positions, out.normals = p, n
    return out


def bent(mesh):
    """Bend a sculpture by its bones, as coreBend does on the Mac. The bones turn the run of a hair and the skin
    that stretches between them turns the rest. `still` is where each point was before."""
    from studio.clay import _at, _native
    rest = mesh.rest
    points, normals, bones = (np.ascontiguousarray(a, "f4") for a in (rest.positions, rest.normals, mesh.bones))
    bind, corners = np.ascontiguousarray(mesh.bind), np.ascontiguousarray(rest.corners, "u4")
    if len(bind) != len(points) or bind.dtype.itemsize != 32 or bones.shape[1:] != (18, 4) or bind["bone"].max(initial=0) >= len(bones):
        raise ValueError("Every vertex needs a place on the bones")
    out = copy(rest)
    out.positions, out.normals, out.still = np.empty_like(points), np.empty_like(points), points
    flows = getattr(rest, "alive", 0) == 11             # hair has no faces, only a way it runs
    _native().ashen_bend(_at(points), _at(normals), _at(bind), ct.c_int64(len(points)), _at(bones), ct.c_int64(len(bones)),
                         None if flows else _at(corners), ct.c_int64(len(corners)//3), _at(out.positions), _at(out.normals))
    return out


def sculpted(mesh):
    """Whether this is a part of a sculpture, as it is or in fewer points or in a pose, or lit as one."""
    from studio.sculpt import Figure
    return isinstance(mesh, Figure) and (hasattr(mesh, "seen") or hasattr(mesh, "own") or 9 <= getattr(mesh, "alive", 0) <= 12)


class Spread:
    """Lays out the corners of sculptures natively, for their millions of triangles change with every pose. `still` keeps
    four more numbers for each corner. Skin has its place on the body at rest there, so its pores stay on it. Hair has the
    middle of its strand and half its width, to turn it to the eye. Lifelike corners also bring their openness."""

    def __init__(self, scene, kept, lifelike=False):
        self.kept, self.still, self.lifelike = kept, None, lifelike
        self.living = any(9 <= getattr(item.mesh, "alive", 0) <= 12 for item in scene.objects)

    def rows(self, count, wide):
        """Room for the corners. A sculpture gets what the pose before it had, for fresh memory costs more than filling it."""
        if not self.living:
            return np.empty((count, wide), "f4")
        for name, columns in (("vertices", wide), ("still", 4)):
            if name not in self.kept or self.kept[name].shape != (count, columns):
                self.kept.pop(name, None)
                self.kept[name] = np.zeros((count, columns), "f4")
        self.still = self.kept["still"]
        return self.kept["vertices"]

    def __call__(self, vertices, start, end, item, row):
        """Fill the rows from start to end. False leaves them to flatten."""
        mesh, wide = item.mesh, vertices.shape[1]
        if not sculpted(mesh) or getattr(item.material, "matter", 0):
            return False
        from studio.clay import _at, _native
        count = getattr(item, "count", 1)
        if hasattr(item, "records"):
            place, turn = item.records[:, :12].reshape(-1, 3, 4), item.records[:, 12:24].reshape(-1, 3, 4)
        else:
            place = np.column_stack((item.transform, item.position))[None]
            turn = np.zeros((1, 3, 4))
            turn[0, :, :3] = np.linalg.inv(item.transform).T
        place, turn = np.ascontiguousarray(place, "f4"), np.ascontiguousarray(turn, "f4")
        rows, surface, corners = np.ascontiguousarray(row, "f4"), np.ascontiguousarray(mesh.surface, "f4"), np.ascontiguousarray(mesh.corners, "u4")
        points, normals = np.ascontiguousarray(mesh.positions, "f4"), np.ascontiguousarray(mesh.normals, "f4")
        rest = np.ascontiguousarray(getattr(mesh, "still", points), "f4")
        size = len(corners)
        for k in range(count):
            a = start+k*size
            still = None if self.still is None else _at(self.still[a:a+size])
            _native().ashen_spread(_at(points), _at(normals), _at(surface), _at(rest), _at(corners), ct.c_int64(size), _at(place[k]), _at(turn[k]),
                                   _at(rows[k % len(rows)]), ct.c_int64(wide), _at(vertices[a:a+size]), still, int(getattr(mesh, "alive", 0)))
            if self.lifelike and still is not None:
                # Hair has a free slot in its finish. The others have one beside their place at rest.
                share = getattr(mesh, "open", (None, None))[1]
                share = 1. if share is None else share[corners]
                if getattr(mesh, "alive", 0) == 11:
                    vertices[a:a+size, 9] = share
                else:
                    self.still[a:a+size, 3] = share
        return True
