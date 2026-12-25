"""World-space triangles for the renderers that do not place shared meshes on the GPU.

The Metal renderer uploads each mesh once and places it in the vertex stage.
OpenGL and Warp take one packed row per corner instead: position, normal,
albedo, finish, reflection, emission and tag. A swarm becomes one copy after
another.

Modified 2026-12-24 by qxp1X, unofficial Linux work: bodies with bones arrive bent, and
sculptures in plain materials.
Modified 2026-12-25 by qxp1X, unofficial Linux work: models from files arrive bent too, and a shared
vertex is worked out as a whole row before it is copied to its corners.
"""
from copy import copy

import numpy as np

EYE = -4  # studio.sculpt surface kinds are negative. An eye runs down to -4.45.
LIMIT = 8_000_000  # triangles, about 1.5 GB of rows
BLOCK = 4096  # corners at a time, so that every step finds the last one's numbers in the processor's cache


def _figure(surface):
    """Plain materials for a generated character.

    Its finish holds local coordinates and a negative surface kind that only
    Core.metal shades. Use the matte finish Metal gives figures in reflections
    and colour the pupil and the white of the eye from the iris coordinates.
    """
    out = np.array(surface, "f4")
    kind = out[:, 5]
    figure = kind < 0
    eye = figure & (np.round(kind) == EYE)
    radius = np.hypot(out[eye, 3], out[eye, 4])[:, None]
    colour = np.where(radius < .38, (.003, .002, .005), out[eye, :3])
    out[eye, :3] = np.where(radius > .97, (.54, .50, .47), colour)
    out[figure, 3:] = .57, 0, 0
    return out


def _unit(normals):
    """Normals of length one, in the precision of the rows."""
    normals = normals.astype("f4")
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    return normals


def _single(chunk, item, shared, optics):
    mesh, mat = item.mesh, item.material
    inverse = np.linalg.inv(item.transform)
    with np.errstate(invalid="ignore" if shared else None):  # a vertex without a triangle may have no normal
        for start in range(0, len(chunk), BLOCK):
            part = slice(start, start+BLOCK)
            chunk[part, :3] = mesh.positions[part] @ item.transform.T + item.position
            chunk[part, 3:6] = _unit(mesh.normals[part] @ inverse)
    chunk[:, 6:15] = (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
                      getattr(mat, "emission", 0), getattr(mat, "tag", 0))
    if optics:
        # How much light passes, brushing and wall thickness, packed as in a Metal record.
        packed = (round(getattr(mat, "transmission", 0)*255) + 256*round(getattr(mat, "brush", 0)*255)
                  + 65536*round(getattr(mat, "thickness", 0)*1000))
        chunk[:, 15] = packed if item.casts_shadow else -packed-1


def _swarm(chunk, item, pick, optics):
    """Place every copy from its record. See studio.swarm for the layout."""
    r, mesh = item.records, item.mesh
    copies = chunk.reshape(item.count, -1, chunk.shape[1])
    place, normal = r[:, :12].reshape(-1, 3, 4), r[:, 12:24].reshape(-1, 3, 4)
    positions, normals = mesh.positions[pick], mesh.normals[pick]
    step = max(1, BLOCK//len(positions))
    for start in range(0, item.count, step):
        part = slice(start, start+step)
        copies[part, :, :3] = positions @ place[part, :, :3].transpose(0, 2, 1) + place[part, None, :, 3]
        copies[part, :, 3:6] = _unit(normals @ normal[part, :, :3].transpose(0, 2, 1))
    copies[..., 6:9], copies[..., 9:12], copies[..., 12:15] = r[:, None, 24:27], r[:, None, 28:31], normal[:, None, :, 3]
    if optics:
        copies[..., 15] = r[:, None, 27]


def _corners(chunk, rows, order):
    """Copy the rows of shared vertices to their corners."""
    if order.min() >= 0 and order.max() < len(rows):
        np.take(rows, order, axis=0, out=chunk, mode="clip")  # nothing to clip. The other modes copy twice
    else:
        chunk[:] = rows[order]


def _bent(item):
    """The Mac's GPU bends a body by its bones and shades a sculpture. Here points and colours have to be ready."""
    mesh = item.mesh.whole() if hasattr(item.mesh, "whole") else item.mesh
    if hasattr(mesh, "surface"):
        own = mesh.surface[:, 5] < -8.5  # core.glsl knows the kinds above. A sculpture's own are below
        if own.any():
            mesh = copy(mesh)
            mesh.surface = np.array(mesh.surface, "f4")
            mesh.surface[np.round(mesh.surface[:, 5]) == -10, 5] = EYE
            mesh.surface[own] = _figure(mesh.surface[own])
    if mesh is not item.mesh:
        item = copy(item)
        item.mesh = mesh
    return item


def bent(scene):
    """The scene with every model from a file in its pose, bent once for all that ask."""
    if not any(getattr(getattr(item.mesh, "rest", None), "paint", None) for item in scene.objects):
        return scene
    scene = copy(scene)
    scene.objects = [_bent(item) if getattr(getattr(item.mesh, "rest", None), "paint", None) else item for item in scene.objects]
    return scene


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
    if not optics and any(getattr(getattr(item.mesh, "rest", item.mesh), "paint", None) for item in items):
        raise RuntimeError("Pictures and models from files need the Metal or the OpenGL renderer")
    items = [_bent(item) for item in items]
    if not items:
        return np.empty((0, width), "f4"), None
    corners = [getattr(item.mesh, "corners", None) for item in items]
    sizes = [len(item.mesh.positions if c is None else c)*getattr(item, "count", 1) for item, c in zip(items, corners)]
    if sum(sizes) > 3*LIMIT:
        raise ValueError(f"This scene has {sum(sizes)//3:,} triangles and this renderer draws up to {LIMIT:,}. "
                         "Use fewer or simpler copies, or render it on a Mac")
    vertices = np.empty((sum(sizes), width), "f4")
    start = 0
    for item, order, size in zip(items, corners, sizes):
        mesh, count = item.mesh, getattr(item, "count", 1)
        pick = slice(None) if order is None else order
        chunk = vertices[start:start+size]
        start += size
        if not size:
            continue
        # A vertex that several triangles share is worked out once and then copied to its corners.
        shared = order is not None and not hasattr(item, "records")
        if shared:
            corner, chunk, pick = chunk, np.empty((len(mesh.positions), width), "f4"), slice(None)
        if hasattr(item, "records"):
            _swarm(chunk, item, pick, optics)
        else:
            _single(chunk, item, shared, optics)
        if hasattr(mesh, "surface"):
            surface = np.asarray(mesh.surface, "f4") if optics else _figure(mesh.surface)
            chunk[:, 6:12] = np.tile(surface[pick], (count, 1))
        if hasattr(mesh, "smoke"):
            chunk[:, 11] = 2+np.asarray(mesh.smoke, "f4")[pick]
        if local:
            chunk[:, -3:] = np.tile(mesh.positions[pick], (count, 1))
        if shared:
            _corners(corner, chunk, np.asarray(order))
    casters = None
    if shadows:
        mask = np.repeat([item.casts_shadow for item in items], sizes)
        if mask.any():
            casters = np.ascontiguousarray(vertices[mask, :3])
    return vertices, casters
