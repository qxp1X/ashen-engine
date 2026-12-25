"""Isolated launcher for Linux checkouts. Run via ./run.sh (or linux/run.sh).

Modified 2026-12-24 by qxp1X, unofficial Linux work: doctor names the kind of device, previews can be
logged, and flicker measures a movie.
Modified 2026-12-25 by qxp1X, unofficial Linux work: a question is answered without loading what draws, and a shot
given to `script` or an agent command given to Bridge is told where it belongs.
"""
import importlib.util
from pathlib import Path
import platform
import runpy
import sys

LINUX = Path(__file__).resolve().parent
ROOT = LINUX.parent
MAC = ROOT / "mac"
CORE = ROOT / "Ashen Core"
PACK = ROOT / "Ashen Bridge" / "Bridge"
GALLERY = ROOT / "takes" / "gallery"
TOOLS = ("setup", "doctor", "test", "agent", "shot", "core", "compare", "encode", "flicker", "script", "gallery")


def prepare_gallery():
    """Reuse the Mac fork's editable gallery copies. Its device name patch also suits Linux."""
    spec = importlib.util.spec_from_file_location("mac_main", MAC / "main.py")
    mac = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mac)
    mac.prepare_gallery()


def only_builds(path):
    """Whether a script does nothing but define build(s, t), so that running it shows nothing."""
    import ast
    body = ast.parse(path.read_bytes()).body
    plain = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)
    return (any(isinstance(node, ast.FunctionDef) and node.name == "build" for node in body)
            and all(isinstance(node, plain) or isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) for node in body))


def misplaced(args):
    """What to say when Bridge gets a command that belongs to the agent, or a shot."""
    import re
    if args[0].endswith(".py"):
        return f"To draw a Python shot use ./run.sh shot {args[0]}"
    table = (MAC / "studio/agent.py").read_text().partition("\nACTIONS = {")[2].partition("\n}")[0]
    if args[0] in (*re.findall(r'^    "(\w+)": \(', table, re.M), "describe", "serve", "call"):
        return f"{args[0]} is a command of the agent: ./run.sh agent {' '.join(args)}"
    return 'For a question use ./run.sh agent describe "how do I ..."'


def execute(path, args):
    sys.argv = [str(path), *args]
    runpy.run_path(str(path), run_name="__main__")


def doctor():
    """Report the OpenGL device and render a small lit, shadowed test scene."""
    import json
    import encode
    import gl
    from ashen_core.cli import main as core
    from ashen_core.renderer import capabilities
    print(f"Linux {platform.machine()} · CPython {sys.version.split()[0]}", flush=True)
    gl.quiet = True
    status = core(["doctor"])
    if not status:
        device = capabilities()["device"]
        print(gl.summary(device))
        hint = gl.nvidia_egl_hint(device)
        if hint:
            print(hint, flush=True)
    try:
        print(f"FFmpeg {encode.ffmpeg()}")
    except RuntimeError as exc:
        print(json.dumps({"ffmpeg": str(exc)}))
        status = status or 1
    return status


def main(args):
    if not (sys.flags.isolated and sys.dont_write_bytecode and sys.platform == "linux"
            and sys.version_info[:3] == (3, 14, 11)):
        raise SystemExit("Launch the project using ./run.sh on Linux.")
    command, *rest = args or ["photo"]
    sys.path.insert(0, str(LINUX))
    import gl
    gl.install()
    # Bridge renders with the original, verified Core package. Everything else
    # uses the Linux port of the Mac renderer layered over the same Core modules.
    if command not in TOOLS:
        sys.path[1:1] = [str(CORE / "src"), str(PACK)]
    else:
        sys.path[1:1] = [str(LINUX / "lib"), str(PACK)]
    # Shared Mac modules such as frame_rates come last, so linux/ wins on names both have.
    sys.path.append(str(MAC))
    asked = command == "agent" and rest[:1] == ["describe"]
    if asked:
        from studio.help import light
        light()
    elif command in ("agent", "shot", "doctor", "setup", "test"):
        import encode
        try:
            encode.ffmpeg()  # Puts the pinned FFmpeg on PATH for soundtracks.
        except RuntimeError:
            pass
    if command == "setup":
        status = doctor()
        if not status:
            print("Ready on Linux. Try ./run.sh agent preview start --quality film")
        return status
    if command == "doctor":
        return doctor()
    if command == "test":
        import unittest
        suite = unittest.defaultTestLoader.discover(str(LINUX / "tests"), top_level_dir=str(LINUX / "tests"))
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if command in ("agent", "shot"):
        from studio.agent import main as agent
        from studio.edit_log import logged
        from studio.opengl import OpenGLStudio
        return agent(rest, script=command == "shot", backend=logged(OpenGLStudio()))
    if command == "core":
        from ashen_core.cli import main as core
        return core(rest)
    if command == "compare":
        from compare import main as compare
        return compare(rest)
    if command == "encode":
        return execute(LINUX / "encode.py", rest)
    if command == "flicker":
        from flicker import main as flicker
        return flicker(rest)
    if command == "script":
        if not rest or rest[0] in ("--help", "-h"):
            raise SystemExit("Usage: ./run.sh script path/to/scene.py [arguments]")
        path = Path(rest[0]).expanduser().resolve()
        if not path.is_file() or path.suffix != ".py":
            raise SystemExit(f"Expected a Python script: {path}")
        if path.parent == CORE and path.name in ("shot.py", "scene.py", "gallery.py"):
            prepare_gallery()
            path = GALLERY / path.name
        execute(path, rest[1:])
        if path.is_file() and only_builds(path):
            print(f"{path.name} defines build(s, t), and nothing in it calls that. Draw it with ./run.sh shot {rest[0]}", file=sys.stderr)
        return
    if command == "gallery":
        if rest and rest[0] not in ("shot", "scene"):
            raise SystemExit("Usage: ./run.sh gallery [shot|scene TAKE [--film]]")
        prepare_gallery()
        return execute(GALLERY / ((rest[0] if rest else "gallery") + ".py"), rest[1:])
    if not PACK.is_dir():
        raise SystemExit("Bridge needs the full repository with its terrain and artwork: "
                         "https://github.com/embwl0x/ashen-engine")
    from bridge import main as bridge
    try:
        return bridge(args or ["photo"])
    except SystemExit as exc:
        if exc.code == 2 and args and not args[0].startswith("-") and args[0] not in ("still", "preview", "photo", "gate", "crossing", "full"):
            print(misplaced(args), file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
