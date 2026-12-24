"""Headless ray renderer for the shared Ashen scene and camera API.

Modified 2026-12-23 by qxp1X, unofficial Linux work: world() uploads geometry
for gpu/parity.py too, and keeps the materials of painted figures per corner.
"""
from hashlib import sha256
from pathlib import Path
from threading import Lock

import numpy as np
import warp as wp

from ashen_core.scene import unit, vector
from studio.flatten import flatten
import kernels

LAMPS = ("Warp does not draw lamps. Take them out of the scene, or draw it with ./run.sh, whose OpenGL renderer has "
         "them")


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


def view_for(scene, camera, aspect):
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
    plane = 0.0 if scene.reflection_z is None else scene.reflection_z
    if (not np.isfinite([scene.ambient, scene.fog, scene.surface_time, clouds, stars, plane]).all()
            or min(scene.ambient, scene.fog) < 0):
        raise ValueError("Use finite lighting, time and plane, and nonnegative ambient and fog")
    view.power, view.ambient, view.fog = scene.sun.power, scene.ambient, scene.fog
    view.time, view.clouds, view.stars = scene.surface_time, clouds, stars
    view.mirror, view.plane = int(scene.reflection_z is not None), plane
    return view


def mesh(points):
    return wp.Mesh(points=wp.array(np.ascontiguousarray(points), dtype=wp.vec3),
                   indices=wp.array(np.arange(len(points), dtype=np.int32), dtype=wp.int32))


class Renderer:
    """One device per renderer. Shadow rays do not use the API's shadow map size."""

    def __init__(self, width=1280, height=720, shadow_size=1536, samples=4, *,
                 source=None, device="cuda:0"):
        if source is not None:
            raise ValueError("Warp runs no Metal shader hooks (COMMON, SKY, MOVE, MATERIAL, SURFACE, POST). Take them "
                             "out of the shot, or draw it with ./run.sh shot")
        if not all(type(n) is int and 0 < n <= 16384 for n in (width, height, shadow_size)):
            raise ValueError("Dimensions and shadow size must be integers from 1 to 16384")
        if type(samples) is not int or samples not in (1, 2, 4):
            raise ValueError("Expected 1, 2 or 4 samples")
        self.width, self.height, self.samples = width, height, samples
        self._lock = Lock()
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
        with self._lock:
            self._pixels = None

    @staticmethod
    def world(vertices, casters):
        """Upload flattened geometry. Retain the returned Mesh objects through
        readback: the kernel only sees their IDs."""
        world, meshes = kernels.World(), []
        if len(vertices):
            meshes.append(mesh(vertices[:, :3]))
            world.mesh = meshes[0].id
            if casters is not None:
                if len(casters) != len(vertices):
                    meshes.append(mesh(casters))
                world.casters = meshes[-1].id
            world.normals = wp.array(np.ascontiguousarray(vertices[:, 3:6]), dtype=wp.vec3)
            # Only a painted figure varies inside a triangle. Send the rest a third of the rows.
            mats = vertices[:, 6:].reshape(-1, 3, 9)
            world.painted = int((mats[:, 1:] != mats[:, :1]).any())
            mats = mats if world.painted else mats[:, 0]
            world.materials = wp.array(np.ascontiguousarray(mats).reshape(-1, 3, 3), dtype=wp.vec3)
        return world, meshes

    def render(self, scene, camera, *, shadows=True):
        if len(getattr(scene, "lamps", ())):
            raise ValueError(LAMPS)  # the picture would not show that they are missing
        view = view_for(scene, camera, self.width / self.height)
        vertices, casters = flatten(scene, shadows)
        if not np.isfinite(vertices).all():
            raise ValueError("Expected finite geometry and materials")
        with self._lock, wp.ScopedDevice(self._device):
            if self._pixels is None:
                raise RuntimeError("Renderer has been closed")
            world, keep = self.world(vertices, casters)
            wp.launch(kernels.render, dim=(self.height, self.width), device=self._device,
                      inputs=[world, view, self.samples], outputs=[self._pixels])
            rgb = self._pixels.numpy()
            return rgb if self._device.is_cuda else rgb.copy()

    def still(self, scene, camera, *, shadows=True):
        """The shared Studio loop collects each frame with a call, as on Metal."""
        rgb = self.render(scene, camera, shadows=shadows)
        return lambda: rgb
