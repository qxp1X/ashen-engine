"""Draw a still with the OpenGL renderer, for gpu/parity.py to compare with.

OpenGL and Warp ship their own ashen_core package and their own locked
environment, so this half runs in the Linux OpenGL one (./run.sh setup):

  .venv-linux/bin/python -I -B gpu/reference.py meridian OUT.png --width 320
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SCENES = {"meridian": 2.5}  # seconds into each scene
SHADOW = 1536  # texels along one side of the OpenGL shadow map


def frame(name, time=None):
    """A built-in Core scene or a data-only example, posed at one time."""
    time = SCENES[name] if time is None else time
    path = ROOT / "examples" / f"{name}.json"
    if path.is_file():
        from studio.scene import Shot
        return Shot(json.loads(path.read_text())).frame(time)
    from ashen_core.examples import SCENES as core
    return core[name](time)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--shadow-size", type=int, default=SHADOW)
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT / "linux"), str(ROOT / "linux/lib"), str(ROOT / "mac")]
    import gl
    gl.install()
    from ashen_core import Renderer, save_png
    with Renderer(args.width, args.width*9//16, args.shadow_size, args.samples) as renderer:
        save_png(args.output, renderer.render(*frame(args.scene)))
        print(json.dumps(renderer.device))


if __name__ == "__main__":
    main()
