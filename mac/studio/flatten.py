"""World-space triangles for the renderers that do not place shared meshes on the GPU.

The Metal renderer uploads each mesh once and places it in the vertex stage.
OpenGL and Warp take one packed row per corner instead: position, normal,
albedo, finish, reflection, emission and tag. A swarm becomes one copy after
another.

Modified 2026-12-25 by qxp1X, unofficial Linux work: sculptures arrive bent by their bones, with their eyes, cloth
and hair in the kinds that OpenGL shades. A vertex that several triangles share is worked out once as a whole row.
"""
from copy import copy

import numpy as np

BATCH = 16384  # corners per batch of temporary transforms and normal lengths
EYE = -4  # studio.sculpt surface kinds are negative. An eye runs down to -4.45.
STRAND = -11  # and this is a hair of a sculpture
LAYER = 8  # what a mesh is `alive` with when it is a layer of a picture, which keeps its own light. See place.py
LIMIT = 8_000_000  # triangles, about 1.5 GB of rows


def _figure(surface):
    """Plain materials for a generated character.

    Its finish holds local coordinates and a negative surface kind that only
    Core.metal shades. Use the matte finish Metal gives figures in reflections
    and colour the pupil and the white of the eye from the iris coordinates.
    """
    out = np.array(surface, "f4")
    kind = out[:, 5]
    figure = kind < 0
    eye = figure & ((np.round(kind) == EYE) | (np.round(kind) == -10))  # -10 is that of a sculpture
    radius = np.hypot(out[eye, 3], out[eye, 4])[:, None]
    colour = np.where(radius < .38, (.003, .002, .005), out[eye, :3])
    out[eye, :3] = np.where(radius > .97, (.54, .50, .47), colour)
    out[figure, 3:] = .57, 0, 0
    return out


def _known(surface):
    """The eyes and the cloth of a sculpture as those of a character. Its skin and its hair have programs of their own."""
    kind = surface[:, 5]
    eye, cloth = (kind < -9.6) & (kind >= -10.5), kind < -11.5
    if eye.any() or cloth.any():
        surface = surface.copy()
        surface[eye, 5], surface[cloth, 5] = EYE, -5
    return surface


def _strands(chunk, item, mesh, pick):
    """Hairs in the scene: two corners across each, along it as the normal, and half its width with a sign.

    The vertex shader finds the middle from that and turns the hair to the eye. mesh has the two corners in turn.
    """
    turn = item.transform.T.astype("f4")
    p = mesh.positions @ turn+np.asarray(item.position, "f4")
    middle, half = np.repeat((p[::2]+p[1::2])/2, 2, 0), np.repeat(np.linalg.norm(p[::2]-p[1::2], axis=1)/2, 2)
    along = np.asarray(mesh.normals @ turn, "f4")
    _normalize(along)
    side = np.cross(along, np.where(np.abs(along[:, 2:]) < .95, (0, 0, 1), (0, 1, 0)).astype("f4"))
    _normalize(side)
    half[1::2] *= -1
    chunk[:, :3], chunk[:, 3:6], chunk[:, 10] = (middle+side*half[:, None])[pick], along[pick], half[pick]


def bent(item):
    """A sculpture in its pose. The Mac's GPU bends one by its bones, here its points have to be ready."""
    if hasattr(item.mesh, "whole"):
        item = copy(item)
        item.mesh = item.mesh.whole()
    return item


def material_row(mat):
    """The nine values shared by every corner of a plain object."""
    return (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
            getattr(mat, "emission", 0), getattr(mat, "tag", 0))


def _normalize(normals):
    # Three components in float32, in the same order as the row-wise norm.
    for first in range(0, len(normals), BATCH):
        rows = normals[first:first+BATCH]
        x, y, z = rows.T
        length = x*x + y*y + z*z
        rows /= np.sqrt(length)[:, None]


def _single(chunk, item, pick, optics):
    mesh = item.mesh
    chunk[:, :3] = (mesh.positions @ item.transform.T + item.position)[pick]
    chunk[:, 3:6] = (mesh.normals @ np.linalg.inv(item.transform))[pick]
    _finish(chunk, item, optics)


def _finish(chunk, item, optics):
    mat = item.material
    chunk[:, 6:15] = material_row(mat)
    if optics:
        # How much light passes, brushing and wall thickness, packed as in a Metal record.
        packed = (round(getattr(mat, "transmission", 0)*255) + 256*round(getattr(mat, "brush", 0)*255)
                  + 65536*round(getattr(mat, "thickness", 0)*1000))
        chunk[:, 15] = packed if item.casts_shadow else -packed-1


def _copies(chunk, items, pick, optics):
    """Transform adjacent copies together, keeping the original matrix precision."""
    mesh = items[0].mesh
    transforms = np.stack([item.transform for item in items])
    positions = np.stack([item.position for item in items])
    out = chunk.reshape(len(items), -1, chunk.shape[1])
    out[..., :3] = (mesh.positions @ transforms.transpose(0, 2, 1) + positions[:, None, :])[:, pick]
    out[..., 3:6] = (mesh.normals @ np.linalg.inv(transforms))[:, pick]
    _finish(chunk, items[0], optics)


def swarm_materials(out, rows):
    """Broadcast each record's material over corners or triangles."""
    out[..., :3] = rows[:, None, 24:27]
    out[..., 3:6] = rows[:, None, 28:31]
    out[..., 6:9] = rows[:, None, 15:24:4]


def _swarm(chunk, item, pick, optics):
    """Place every copy from its record. See studio.swarm for the layout."""
    r, mesh = item.records, item.mesh
    copies = chunk.reshape(item.count, -1, chunk.shape[1])
    points, normals = mesh.positions[pick], mesh.normals[pick]
    # Keep each copy intact, even if a single mesh exceeds the target.
    step = max(1, BATCH // len(points))
    for first in range(0, item.count, step):
        out, rows = copies[first:first+step], r[first:first+step]
        # Translations and material fields sit in the last column. When the
        # other columns agree, transform and normalize just one mesh.
        matrices = rows[:, :24].reshape(-1, 6, 4)[:, :, :3]
        if len(rows) > 1 and (matrices == matrices[:1]).all():
            matrices = matrices[:1]
        place, normal = matrices[:, :3], matrices[:, 3:]
        np.add(points @ place.transpose(0, 2, 1), rows[:, None, 3:12:4], out=out[..., :3])
        directions = np.asarray(normals @ normal.transpose(0, 2, 1), "f4")
        _normalize(directions.reshape(-1, 3))
        out[..., 3:6] = directions
        # Assemble the material once per copy before broadcasting to corners.
        material = np.empty((len(rows), 1, 9+optics), "f4")
        swarm_materials(material, rows)
        if optics:
            material[:, 0, 9] = rows[:, 27]
        out[..., 6:15+optics] = material


def flatten(scene, shadows=True, local=False, optics=False):
    """Return (vertices, casters).

    local adds three columns with each corner's position in its own mesh.
    optics is for a renderer with all of Core.metal's surfaces, such as OpenGL.
    It adds a column for glass and brushed metal, keeps the skin, hair and eyes
    of a generated character and draws smoke. Otherwise characters get plain
    materials and smoke is left out.
    """
    width = 15+optics+3*local
    items = [item for item in scene.objects if optics or not hasattr(item.mesh, "smoke")]
    if not optics and any(getattr(item.mesh, "paint", None) for item in items):
        raise RuntimeError("Pictures need the Metal or the OpenGL renderer")
    items = [bent(item) for item in items]
    if not items:
        return np.empty((0, width), "f4"), None
    corners = [getattr(item.mesh, "corners", None) for item in items]
    sizes = [len(item.mesh.positions if c is None else c)*getattr(item, "count", 1) for item, c in zip(items, corners)]
    if sum(sizes) > 3*LIMIT:
        raise ValueError(f"This scene has {sum(sizes)//3:,} triangles and this renderer draws up to {LIMIT:,}. "
                         "Use fewer or simpler copies, or render it on a Mac")
    vertices = np.empty((sum(sizes), width), "f4")
    start = pending = 0
    stop = 0
    while stop < len(items):
        i = stop
        stop += 1
        item, order, size = items[i], corners[i], sizes[i]
        mesh, count = item.mesh, getattr(item, "count", 1)
        pick = slice(None) if order is None else order
        if not size:
            continue
        swarm = hasattr(item, "records")
        if not swarm and getattr(mesh, "paint", None) is not None:
            # Bound both the transformed vertices and the expanded corners.
            limit = min(len(items), i+BATCH//max(size, len(mesh.positions)))
            while stop < limit:
                other = items[stop]
                if (other.mesh is not mesh or hasattr(other, "records") or other.material is not item.material or
                        other.casts_shadow != item.casts_shadow or other.transform.dtype != item.transform.dtype or
                        np.asarray(other.position).dtype != np.asarray(item.position).dtype):
                    break
                stop += 1
            count = stop-i
        end = start + size*(stop-i)
        chunk = vertices[start:end]
        shared = order is not None and not swarm and len(order) > len(mesh.positions)
        if shared and (np.max(order) >= len(mesh.positions) or np.min(order) < 0):
            raise IndexError("A triangle names a vertex that its mesh does not have")
        if swarm:
            # Normalize consecutive single objects together. A swarm already
            # normalizes its directions while they are contiguous in cache.
            _normalize(vertices[pending:start, 3:6])
            _swarm(chunk, item, pick, optics)
            pending = end
        elif stop > i+1:
            _copies(chunk, items[i:stop], pick, optics)
            shared = False  # every copy has its corners by now
        elif shared:
            _normalize(vertices[pending:start, 3:6])
            pending = end
            corners_, chunk, pick = chunk, np.empty((len(mesh.positions), width), "f4"), slice(None)
            _single(chunk, item, pick, optics)
            with np.errstate(invalid="ignore"):  # a vertex without a triangle may have no normal
                _normalize(chunk[:, 3:6])
        else:
            _single(chunk, item, pick, optics)
        if hasattr(mesh, "surface"):
            surface = _known(np.asarray(mesh.surface, "f4")) if optics else _figure(mesh.surface)
            chunk.reshape(count, -1, width)[..., 6:12] = surface[pick]
            if optics and count == 1 and len(surface) and surface[0, 5] == STRAND:
                _strands(chunk, item, mesh, pick)
        if getattr(mesh, "alive", 0) == LAYER:
            chunk[:, 11] = -LAYER
        if hasattr(mesh, "smoke"):
            chunk.reshape(count, -1, width)[..., 11] = 2+np.asarray(mesh.smoke, "f4")[pick]
        if local:
            chunk.reshape(count, -1, width)[..., -3:] = mesh.positions[pick]
        if shared:
            np.take(chunk, order, axis=0, out=corners_, mode="clip")  # nothing to clip. The other modes copy twice
        start = end
    _normalize(vertices[pending:, 3:6])
    casters = None
    if shadows:
        casts = [item.casts_shadow for item in items]
        if len(vertices) and all(casts):
            casters = np.ascontiguousarray(vertices[:, :3])
        elif any(casts):
            # Copy adjacent casting objects together. A per-corner mask
            # would also allocate an integer index for every selected row.
            edges = np.flatnonzero(np.diff(np.asarray(casts, bool), prepend=False, append=False))
            spans = np.cumsum([0, *sizes])[edges].reshape(-1, 2)
            if (spans[:, 1] > spans[:, 0]).any():
                casters = np.concatenate([vertices[a:b, :3] for a, b in spans])
    return vertices, casters
