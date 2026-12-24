"""World-space triangles for the renderers that do not place shared meshes on the GPU.

The Metal renderer uploads each mesh once and places it in the vertex stage.
OpenGL and Warp take one packed row per corner instead: position, normal,
albedo, finish, reflection, emission and tag. A swarm becomes one copy after
another.
"""
import numpy as np

EYE = -4  # studio.sculpt surface kinds are negative. An eye runs down to -4.45.
LIMIT = 8_000_000  # triangles, about 1.5 GB of rows


def _figure(surface):
    """Plain materials for a generated character.

    Its finish holds local coordinates and a negative surface kind that
    Core.metal shades, and core.glsl on request. Use the matte finish Metal
    gives figures in reflections and colour the pupil and the white of the eye
    from the iris coordinates.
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


def _single(chunk, item, pick):
    mesh, mat = item.mesh, item.material
    chunk[:, :3] = (mesh.positions @ item.transform.T + item.position)[pick]
    chunk[:, 3:6] = (mesh.normals @ np.linalg.inv(item.transform))[pick]
    chunk[:, 6:15] = (*mat.linear_rgb(), mat.roughness, mat.metallic, mat.grain, mat.reflection,
                      getattr(mat, "emission", 0), getattr(mat, "tag", 0))


def _swarm(chunk, item, pick):
    """Place every copy from its record. See studio.swarm for the layout."""
    r, mesh = item.records, item.mesh
    copies = chunk.reshape(item.count, -1, chunk.shape[1])
    place, normal = r[:, :12].reshape(-1, 3, 4), r[:, 12:24].reshape(-1, 3, 4)
    copies[..., :3] = mesh.positions[pick] @ place[:, :, :3].transpose(0, 2, 1) + place[:, None, :, 3]
    copies[..., 3:6] = mesh.normals[pick] @ normal[:, :, :3].transpose(0, 2, 1)
    copies[..., 6:9], copies[..., 9:12], copies[..., 12:15] = r[:, None, 24:27], r[:, None, 28:31], normal[:, None, :, 3]


def _optics(item):
    """Transmission, brush and thickness in three bytes of one float, packed like a record in Metal."""
    mat = item.material
    packed = 0 if hasattr(item.mesh, "surface") else (
        round(getattr(mat, "transmission", 0)*255) + 256*round(getattr(mat, "brush", 0)*255)
        + 65536*round(getattr(mat, "thickness", 0)*1000))
    return packed if item.casts_shadow else -packed-1


def flatten(scene, shadows=True, local=False, *, figures=False, optics=False, smoke=False):
    """Return (vertices, casters). Smoke needs a translucent pass, so it is left out.

    local adds three columns with each corner's position in its own mesh.
    figures keeps the surface kinds and coordinates of characters for a shader that knows them.
    optics adds one last column with the packed glass and brush of each object.
    smoke returns the puffs of smoke for that pass, and nothing else.
    """
    width = (18 if local else 15)+bool(optics)
    items = [item for item in scene.objects if hasattr(item.mesh, "smoke") == smoke]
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
        (_swarm if hasattr(item, "records") else _single)(chunk, item, pick)
        if hasattr(mesh, "surface"):
            surface = mesh.surface if figures else _figure(mesh.surface)
            chunk[:, 6:12] = np.tile(surface[pick], (count, 1))
        if smoke:
            chunk[:, 11] = 0  # No grain. The Mac keeps the seed of its dither in this place.
        if local:
            chunk[:, 15:18] = np.tile(mesh.positions[pick], (count, 1))
        if optics:
            chunk[:, -1] = _optics(item)
    normals = vertices[:, 3:6]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    casters = None
    if shadows:
        mask = np.repeat([item.casts_shadow for item in items], sizes)
        if mask.any():
            casters = np.ascontiguousarray(vertices[mask, :3])
    return vertices, casters
