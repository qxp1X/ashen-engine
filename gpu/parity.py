"""Compare a Warp still with one the OpenGL renderer drew (gpu/reference.py).

  python -I -B gpu/parity.py meridian OPENGL.png --device cpu --save FOLDER

Every pixel gets one class before the colours are compared. Rays through the
scene decide the class, never the picture, so a shading fault cannot hide in it:

  edge      an outline or a sharp crease crosses the pixel
  shadow    a sun shadow edge is close enough for OpenGL's shadow map to blur it
  mirror    a reflective surface. OpenGL reads a half-size picture there
  interior  everything else. The formulas agree here but for detail finer than a pixel
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "gpu"), str(ROOT / "mac")]

from ashen_core import save_png
from ashen_core.scene import unit, view_matrix
from studio.flatten import flatten
from studio.sculpt import triangle_count
from backend import Renderer, view_for
from kernels import View, World, sunlit
from reference import SCENES, SHADOW, frame

CLASSES = ("interior", "edge", "shadow", "mirror")
GRID = 4        # rays per pixel side. They include the four multisample positions
CREASE = .35    # change of a normal's component inside one pixel
REACH = 2.0     # texels. OpenGL averages 3 x 3 of them, up to 1.5 from the centre plus rounding


@wp.kernel(enable_backward=False)
def probe(world: World, view: View, across: wp.vec3, along: wp.vec3, faces: wp.array2d(dtype=int),
          normals: wp.array2d(dtype=wp.vec3), blurred: wp.array2d(dtype=int)):
    y, x = wp.tid()
    sx = 2.0*(float(x)+0.5)/float(faces.shape[1]) - 1.0
    sy = 1.0 - 2.0*(float(y)+0.5)/float(faces.shape[0])
    screen = view.forward + sx*view.right + sy*view.up
    faces[y, x] = -1
    normals[y, x] = wp.vec3(0.0)
    blurred[y, x] = 0
    hit = wp.mesh_query_ray(world.mesh, view.eye + view.near*screen, wp.normalize(screen),
                            (view.far-view.near)*wp.length(screen))
    if not hit.result:
        return
    i = hit.face*3
    n = wp.normalize(hit.u*world.normals[i] + hit.v*world.normals[i+1] + (1.0-hit.u-hit.v)*world.normals[i+2])
    faces[y, x] = hit.face
    normals[y, x] = n
    slope = wp.dot(hit.normal, view.sun)
    if wp.dot(n, view.sun) <= 0.0 or wp.abs(slope) < 1.0e-4:
        return
    # Look at the sun from the corners and sides of the shadow map's filter on this facet.
    p = wp.mesh_eval_position(world.mesh, hit.face, hit.u, hit.v)
    seen = int(0)
    for k in range(9):
        shift = float(k % 3 - 1)*across + float(k // 3 - 1)*along
        shift = shift - view.sun*(wp.dot(shift, hit.normal)/slope)
        if sunlit(world, view, p + shift, hit.normal):
            seen += 1
    if seen % 9 != 0:
        blurred[y, x] = 1


def spread(values):
    """The largest minus the smallest value inside each pixel."""
    h, w = values.shape
    blocks = values.reshape(h//GRID, GRID, w//GRID, GRID)
    return blocks.max(axis=(1, 3)) - blocks.min(axis=(1, 3))


def classify(renderer, scene, camera, shadows=True):
    """Return {class: mask}. Each pixel belongs to exactly one class."""
    vertices, casters = flatten(scene, shadows)
    view = view_for(scene, camera, renderer.width/renderer.height)
    items = [o for o in scene.objects if not hasattr(o.mesh, "smoke")]
    owner = np.repeat(np.arange(len(items)), [triangle_count(o.mesh)*getattr(o, "count", 1) for o in items])
    device, shape = renderer._device, (renderer.height*GRID, renderer.width*GRID)
    # The shadow map covers the casters' box along the sun with this margin (linux/lib/ashen_core/renderer.py).
    solid = vertices[:, :3] if casters is None else casters
    low, high = solid.min(axis=0), solid.max(axis=0)
    axes = view_matrix((low+high)/2 + unit(scene.sun.direction, "sun"), (low+high)/2)[:3, :3]
    span = np.linalg.norm(high - low)
    corners = np.array(np.meshgrid(*zip(low, high))).reshape(3, -1).T @ axes.T
    texel = (np.ptp(corners, axis=0) + 2*max(.12, span*.025))/SHADOW
    with wp.ScopedDevice(device):
        world, keep = renderer.world(vertices, casters)
        faces, normals, blurred = wp.empty(shape, dtype=int), wp.empty(shape, dtype=wp.vec3), wp.empty(shape, dtype=int)
        wp.launch(probe, dim=shape, inputs=[world, view, *(wp.vec3(*(axes[k]*texel[k]*REACH)) for k in (0, 1))],
                  outputs=[faces, normals, blurred])
        faces, normals, blurred = faces.numpy(), normals.numpy(), blurred.numpy()
    edge = spread(np.where(faces < 0, -1, owner[faces])) > 0
    for axis in range(3):
        edge |= spread(normals[..., axis]) > CREASE
    centre = faces[GRID//2::GRID, GRID//2::GRID]
    mirror = (centre >= 0) & (vertices[centre*3, 12] > 0) & (scene.reflection_z is not None)
    masks, free = {}, np.ones(edge.shape, bool)
    for name, mask in (("edge", edge), ("mirror", mirror), ("shadow", spread(blurred) + blurred[::GRID, ::GRID] > 0)):
        masks[name] = mask & free
        free &= ~mask
    return {**masks, "interior": free}


def measure(ours, reference, masks):
    """Differences in 8-bit steps, per class and over the whole picture."""
    signed = ours.astype(int) - reference.astype(int)
    worst = np.abs(signed).max(axis=2)
    report = {}
    for name in (*CLASSES, "all"):
        mask = masks[name] if name != "all" else np.ones(worst.shape, bool)
        report[name] = dict(share=round(float(mask.mean()), 4))
        if mask.any():
            report[name].update(mean=round(float(np.abs(signed[mask]).mean()), 3),
                                bias=signed[mask].mean(axis=0).round(2).tolist(),
                                over2=round(float((worst[mask] > 2).mean()), 5),
                                over8=round(float((worst[mask] > 8).mean()), 5),
                                over32=round(float((worst[mask] > 32).mean()), 5),
                                max=int(worst[mask].max()))
    return report


def compare(name, reference, device, samples=4, save=None):
    """Draw a scene at the reference's size. Returns the differences per class."""
    reference = np.asarray(Image.open(reference).convert("RGB"))
    height, width = reference.shape[:2]
    scene, camera = frame(name)
    shadows = SCENES[name].get("shadows", True)
    with Renderer(width, height, samples=samples, device=device) as renderer:
        ours = renderer.render(scene, camera, shadows=shadows)
        masks = classify(renderer, scene, camera, shadows)
    if save:
        gap = np.abs(ours.astype(int) - reference.astype(int))
        colours = {"interior": (0, 0, 0), "edge": (255, 255, 255), "shadow": (255, 160, 0), "mirror": (0, 120, 255)}
        picture = np.zeros_like(ours)
        for key, colour in colours.items():
            picture[masks[key]] = colour
        for suffix, image in (("warp", ours), ("difference-x8", np.minimum(gap*8, 255).astype(np.uint8)),
                              ("classes", picture)):
            Image.fromarray(image).save(Path(save) / f"{name}-{suffix}.png")
    return measure(ours, reference, masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("reference", type=Path, help="PNG from gpu/reference.py")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--save", type=Path, help="existing folder for the picture, difference and classes")
    args = parser.parse_args()
    for name, row in compare(args.scene, args.reference, args.device, args.samples, args.save).items():
        print(f"{name:9}", json.dumps(row))


if __name__ == "__main__":
    main()
