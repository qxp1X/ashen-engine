"""Headless ray renderer for the shared Ashen scene and camera API.

Modified 2026-12-28 by qxp1X, unofficial Linux work: stops at lamps, and pictures nearer to OpenGL's.
"""
from hashlib import sha256
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import numpy as np
import warp as wp

from ashen_core.scene import unit, vector
from studio.flatten import flatten, mirror, material_row, plain_finish, swarm_materials
import kernels

LAMPS = "Warp does not draw lamps. Take them out of the scene, or draw it with ./run.sh, whose OpenGL renderer has them"


def device_for(name):
    # stdout belongs to the CLI / stdio MCP, including during first-time JIT.
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    if name == "cpu":
        return wp.get_device("cpu")
    prefix, _, index = name.partition(":")
    if prefix != "cuda" or not index.isdecimal():
        raise ValueError("Select cuda:N or cpu")
    if int(index) >= wp.get_cuda_device_count():
        raise RuntimeError(f"{name} unavailable. Check nvidia-smi, driver and CUDA_VISIBLE_DEVICES. "
                           "For an explicit CPU reference run use --device cpu.")
    return wp.get_device(name)


def check_atmosphere(scene):
    nature = getattr(scene, "_nature", None) or {}
    world = getattr(scene, "world", None) or {}
    if nature.get("vols"):
        raise ValueError("Use OpenGL or Metal for volumes such as fire, smoke and falling water")
    if nature.get("water"):
        raise ValueError("Use OpenGL or Metal for moving water and waves")
    if nature.get("weather") or world.get("rain") or world.get("snow") or world.get("wet"):
        raise ValueError("Use OpenGL or Metal for weather such as rain, snow and puddles")
    sky = getattr(scene, "atmosphere", ())
    if len(sky) > 10 and sky[10,2] > 0:
        raise ValueError("Use OpenGL or Metal for water, volumes and weather")
    if len(sky) and (sky[0,0] > 1 or sky[0,1] > 0):
        raise ValueError("Use OpenGL or Metal for a second sun or moon and for layers of mist")


def view_for(scene, camera, aspect):
    check_atmosphere(scene)
    vp = camera.matrix(aspect)
    view = kernels.View()
    view.eye = wp.vec3(*camera.eye)
    # A perspective camera's first two rows include the inverse frustum scale.
    view.forward = wp.vec3(*vp[3, :3])
    for name, axis in zip(("right", "up"), vp[:2, :3]):
        setattr(view, name, wp.vec3(*(axis / np.dot(axis, axis))))
    view.near, view.far = camera.near, camera.far
    view.sun = wp.vec3(*unit(scene.sun.direction, "sun direction"))
    view.sunlight = wp.vec3(*vector(scene.sun.color, "sun color"))
    view.horizon = wp.vec3(*vector(scene.horizon, "horizon"))
    view.zenith = wp.vec3(*vector(scene.zenith, "zenith"))
    clouds, stars = getattr(scene, "clouds", 0), getattr(scene, "stars", 0)
    shown = mirror(scene, camera.eye)
    plane = 0.0 if shown is None else shown
    if (not np.isfinite([scene.ambient, scene.fog, scene.surface_time, clouds, stars, plane]).all()
            or min(scene.ambient, scene.fog) < 0):
        raise ValueError("Use finite lighting, time and plane, and nonnegative ambient and fog")
    view.power, view.ambient, view.fog = scene.sun.power, scene.ambient, scene.fog
    view.time, view.clouds, view.stars = scene.surface_time, clouds, stars
    view.mirror, view.plane = int(shown is not None), plane
    return view


def mesh(points):
    return wp.Mesh(points=wp.array(np.ascontiguousarray(points), dtype=wp.vec3),
                   indices=wp.array(np.arange(len(points), dtype=np.int32), dtype=wp.int32))


def _placements(objects):
    """Collect placement views. Snapshot only when storing a new device mesh."""
    parts = []
    for item in objects:
        m = item.mesh
        if (any(hasattr(m, k) for k in ("surface", "smoke", "paint", "rest"))
                or getattr(m, "corners", None) is not None
                or m.positions.flags.writeable or m.normals.flags.writeable):
            return None
        if hasattr(item, "records"):
            if item.records.shape != (item.count, 36):
                return None
            # The last column of each normal row holds material values.
            position = item.records[:, :12]
            transform = item.records[:, 12:24].reshape(-1, 3, 4)[:, :, :3]
        else:
            position, transform = np.asarray(item.position), np.asarray(item.transform)
        parts.append(SimpleNamespace(points=m.positions, normals=m.normals, casts=item.casts_shadow,
                                     position=position, transform=transform))
    return parts or None


def _same_placements(parts, old):
    if parts is None or old is None or len(parts) != len(old):
        return False
    for a, b in zip(parts, old):
        if a.points is not b.points or a.normals is not b.normals or a.casts != b.casts:
            return False
        for x, y in ((a.position, b.position), (a.transform, b.transform)):
            if x.dtype != y.dtype or not np.array_equal(x, y):
                return False
    return True


def _materials(objects):
    """Repack only the nine shading values per triangle in scene order."""
    sizes = [len(item.mesh.positions)//3 * getattr(item, "count", 1) for item in objects]
    rows = np.empty((sum(sizes), 9), "f4")
    start = 0
    for item, size in zip(objects, sizes):
        if not size:
            continue
        out = rows[start:start+size]
        if hasattr(item, "records"):
            finish = plain_finish(item.material) if getattr(item.material, "matter", 0) else None
            swarm_materials(out.reshape(item.count, -1, 9), item.records, finish)
        else:
            out[:] = material_row(item.material, plain=True)
        # Only the first triangle of each copy needs validation.
        if not np.isfinite(out[::len(item.mesh.positions)//3]).all():
            raise ValueError("Expected finite geometry and materials")
        start += size
    return rows.reshape(-1, 3, 3)


class Renderer:
    """One device per renderer. Shadow rays do not use the API's shadow map size."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *,
                 source=None, device="cuda:0", reuse_meshes=False):
        if source is not None:
            raise ValueError("Warp runs no Metal shader hooks (COMMON, SKY, MOVE, MATERIAL, SURFACE, POST). Take them "
                             "out of the shot, or draw it with ./run.sh shot")
        if not all(type(n) is int and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        if type(samples) is not int or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        self.width, self.height, self.samples = width, height, samples
        self._lock = Lock()
        self._reuse_meshes = reuse_meshes
        self._frozen = None
        self._device = device_for(device)
        self.shader_sha256 = sha256(Path(kernels.__file__).read_bytes()).hexdigest()
        self._pixels = wp.empty((height, width, 3), dtype=wp.uint8, device=self._device)

    @property
    def device(self):
        d = self._device
        return dict(backend="CUDA" if d.is_cuda else "CPU", name=d.name, device=d.alias,
                    arch=d.arch if d.is_cuda else None, warp=wp.__version__, samples=self.samples)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock, wp.ScopedDevice(self._device):
            self._frozen = None
            self._pixels = None

    def _world(self, scene, shadows):
        # Studio shares one token only while geometry and materials are
        # frozen. Ordinary mutable scenes must be packed on every call.
        token = getattr(scene, "_static_token", None)
        # A Python shot can add a city at any moment, even without traffic.
        if any(getattr(item.mesh, "alive", 0) == 20 for item in scene.objects):
            raise ValueError("Use the OpenGL or Metal renderer for a city with streets and rooms")
        if any(getattr(item, "light", False) for item in scene.objects):
            raise ValueError("light=True needs ./run.sh on a Mac or Linux. The CUDA backend draws solid things only")
        parts = _placements(scene.objects) if self._reuse_meshes and token is None else None
        if self._frozen is not None and self._frozen.shadows == shadows:
            if token is not None and self._frozen.token is token:
                return self._frozen
            if _same_placements(parts, self._frozen.parts):
                # Material tracks leave the mesh and its acceleration structure intact.
                if self._frozen.geometry is not None:
                    self._frozen.world.materials = wp.array(_materials(scene.objects), dtype=wp.vec3)
                return self._frozen
        self._frozen = None
        vertices, casters = flatten(scene, shadows)
        if not np.isfinite(vertices).all():
            raise ValueError("Expected finite geometry and materials")
        world = kernels.World()
        geometry = shadow = None
        if len(vertices):
            # The full caster array already contains contiguous positions.
            all_cast = casters is not None and len(casters) == len(vertices)
            geometry = mesh(casters if all_cast else vertices[:, :3])
            world.mesh = geometry.id
            if casters is not None:
                shadow = geometry if all_cast else mesh(casters)
                world.casters = shadow.id
            world.normals = wp.array(np.ascontiguousarray(vertices[:, 3:6]), dtype=wp.vec3)
            # Only a painted figure varies inside a triangle. The rest needs a third of the rows.
            mats = vertices[:, 6:].reshape(-1, 3, 9)
            world.painted = int((mats[:, 1:] != mats[:, :1]).any())
            mats = mats if world.painted else mats[:, 0]
            world.materials = wp.array(np.ascontiguousarray(mats).reshape(-1, 3, 3), dtype=wp.vec3)
        # World holds only mesh IDs. Keep both owners through readback.
        packed = SimpleNamespace(token=token, parts=parts, shadows=shadows, world=world, geometry=geometry, shadow=shadow)
        if parts is not None:
            for part in parts:
                part.position = part.position.copy()
                part.transform = part.transform.copy()
        if token is not None or parts is not None:
            self._frozen = packed
        return packed

    def render(self, scene, camera, *, shadows=True):
        if len(getattr(scene, "lamps", ())):
            raise ValueError(LAMPS)                   # the picture would not show that they are missing
        view = view_for(scene, camera, self.width / self.height)
        with self._lock, wp.ScopedDevice(self._device):
            if self._pixels is None:
                raise RuntimeError("Renderer has been closed")
            packed = self._world(scene, shadows)
            wp.launch(kernels.render, dim=(self.height, self.width), device=self._device,
                      inputs=[packed.world, view, self.samples], outputs=[self._pixels])
            rgb = self._pixels.numpy()
            return rgb if self._device.is_cuda else rgb.copy()

    def still(self, scene, camera, *, shadows=True):
        """The shared Studio loop collects each frame with a call, as on Metal."""
        rgb = self.render(scene, camera, shadows=shadows)
        return lambda: rgb
