"""Draw a still with the OpenGL renderer, for gpu/parity.py to compare with.

OpenGL and Warp ship their own ashen_core package and their own locked
environment, so this half runs in the Linux OpenGL one (./run.sh setup):

  .venv-linux/bin/python -I -B gpu/reference.py meridian OUT.png --width 320
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
# at      seconds into the scene
# source  the built-in Core scene or example, if it is not the name itself
# subject an object of an example to fill the picture with
# shadows a shadow map draws a face mostly in its own blur, which would hide the paint
# mirror  size of OpenGL's reflected picture. It normally draws half of each side
# matte   plain materials for the character, as Warp draws it. OpenGL shades skin and eyes
SCENES = {"meridian": dict(at=2.5), "halo": dict(at=1.0),
          "portrait": dict(source="person", at=.8, subject="hero.head", shadows=False, matte=True),
          "water": dict(source="meridian", at=2.5, shadows=False, mirror=8)}
SHADOW = 1536  # texels along one side of the OpenGL shadow map
# OpenGL fades detail finer than a pixel, Warp has no such filters. A picture with one sample checks the
# formulas behind them, so it is drawn without: coarse grain, fine grain, ripples, narrow highlights.
FILTERS = (("(1.0 - smoothstep(.4, 1.4, footprint * 2.5))", "1.0"),
           ("(1.0 - smoothstep(.4, 1.4, footprint * 18.0))", "1.0"),
           ("sin(phase) * exp(-dot(gradient, gradient) / (24.0 * max(1.0, samples)))", "sin(phase)"),
           ("min(.04, (dot(hx, hx) + dot(hy, hy)) / (24.0 * coverage))", "0.0"))


def unfiltered(source):
    """core.glsl without the filters. If one of them was rewritten upstream, somebody has to look."""
    for found, plain in FILTERS:
        if source.count(found) != 1:
            raise SystemExit(f"linux/core.glsl has no such filter any more, see FILTERS in {Path(__file__).name}: {found}")
        source = source.replace(found, plain)
    return source


def frame(name):
    """A built-in Core scene or a data-only example, posed at one time."""
    options = SCENES[name]
    source, time, subject = options.get("source", name), options["at"], options.get("subject")
    path = ROOT / "examples" / f"{source}.json"
    if not path.is_file():
        from ashen_core.examples import SCENES as core
        return core[source](time)
    from studio.scene import Shot, reframe
    shot = Shot(json.loads(path.read_text()))
    if subject:
        shot = Shot(reframe(shot, subject, time, .8, 16/9))
    scene, camera = shot.frame(time)
    if options.get("matte"):
        from studio.flatten import _figure
        from studio.sculpt import Figure
        for item in scene.objects:
            mesh = item.mesh
            if hasattr(mesh, "surface"):
                item.mesh = Figure(mesh.positions, mesh.normals, _figure(mesh.surface), mesh.corners)
    return scene, camera


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--shadow-size", type=int, default=SHADOW)
    args = parser.parse_args()
    options = SCENES[args.scene]
    mirror = options.get("mirror", .5)
    sys.path[:0] = [str(ROOT / "linux"), str(ROOT / "linux/lib"), str(ROOT / "mac")]
    import gl
    gl.install()
    from PIL import Image, PngImagePlugin
    from ashen_core import Renderer
    from ashen_core.renderer import SOURCE
    shader = SOURCE.read_text()

    class Reference(Renderer):
        def _mirror_target(self, *kind):
            # The renderer halves its own size here. Let a scene ask for a sharper reflection.
            size = self._size
            self._size = tuple(round(2*mirror*n) for n in size)
            try:
                return super()._mirror_target(*kind)
            finally:
                self._size = size

    with Reference(args.width, args.width*9//16, args.shadow_size, args.samples,
                   source=unfiltered(shader) if args.samples == 1 else shader) as renderer:
        picture = renderer.render(*frame(args.scene), shadows=options.get("shadows", True))
        note = PngImagePlugin.PngInfo()
        # gpu/test_parity.py asks which shader this is. The file counts, with or without its filters.
        note.add_text("core.glsl", sha256(shader.encode()).hexdigest())
        Image.fromarray(picture).save(args.output, pnginfo=note)
        print(json.dumps(renderer.device))


if __name__ == "__main__":
    main()
