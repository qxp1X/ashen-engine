"""Headless OpenGL contexts for Linux.

ModernGL picks X11 by default on Linux. Ashen renders offscreen, so this module
makes EGL the default backend for every standalone context, including the ones
the original Core and Bridge code create. EGL works on a GPU-less server through
Mesa llvmpipe and on NVIDIA, AMD or Intel GPUs through their EGL drivers.

ASHEN_GL_BACKEND=x11 restores the X11 path. ASHEN_EGL_DEVICE picks an EGL device
by index when a machine exposes several (0 by default).

Under WSL2 the Windows GPU is behind Mesa's d3d12 driver. Mesa does not try that one
by itself here and draws with llvmpipe. ASHEN_WSL_GPU=1 asks for the Windows GPU, and
use_windows_gpu() then tries the driver once. Without that wish nothing is tried.

On Google Colab and many GPU containers the NVIDIA EGL library is mounted but not
registered with libglvnd, so EGL quietly falls back to llvmpipe. nvidia_egl_hint()
spots that case and says how to register it (found by halthinks/ashen-engineX).
"""
import functools
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import moderngl

SOFTWARE = ("llvmpipe", "softpipe", "swiftshader", "lavapipe", "microsoft basic render")
_original = moderngl.create_standalone_context


def settings():
    backend = os.environ.get("ASHEN_GL_BACKEND", "egl").strip().lower() or "egl"
    if backend not in ("egl", "x11"):
        raise SystemExit("Set ASHEN_GL_BACKEND to egl or x11.")
    result = {"backend": backend}
    if backend == "egl" and os.environ.get("ASHEN_EGL_DEVICE"):
        try:
            result["device_index"] = int(os.environ["ASHEN_EGL_DEVICE"])
        except ValueError:
            raise SystemExit("ASHEN_EGL_DEVICE should be a device number such as 0 or 1.") from None
    return result


# Lists what every EGL device offers with the driver in GALLIUM_DRIVER.
PROBE = """
import moderngl
for index in range(8):
    try:
        context = moderngl.create_standalone_context(backend="egl", device_index=index)
    except Exception:
        continue
    print(index, context.version_code, context.info["GL_RENDERER"], flush=True)
"""


def windows_gpu():
    """The EGL device that draws on the Windows GPU, or None.

    Asked in a process of its own, because a driver that was loaded once stays for the
    whole process, also when it turns out to be of no use.
    """
    try:
        found = subprocess.run([sys.executable, "-I", "-B", "-c", PROBE], env={**os.environ, "GALLIUM_DRIVER": "d3d12"},
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60).stdout
    except subprocess.TimeoutExpired as late:
        found = late.stdout or b""  # A device that answered counts, also when the next one hangs.
    except OSError:
        return None
    for line in found.decode(errors="replace").splitlines():
        # A driver may print lines of its own. Studio needs OpenGL 4.1, which an old card may not have.
        said = re.fullmatch(r"(\d+) (\d+) (D3D12.*)", line)
        if said and int(said[2]) >= 410 and not describe({"GL_RENDERER": said[3]})[1]:
            return said[1]
    return None


def use_windows_gpu():
    """With ASHEN_WSL_GPU=1, let this process and those it starts draw on the Windows GPU.

    The environment keeps what came of it, so that none of them asks again.
    """
    if os.environ.get("ASHEN_WSL_GPU") != "1" or os.environ.get("GALLIUM_DRIVER") == "d3d12":
        return
    chosen = [name for name in ("GALLIUM_DRIVER", "LIBGL_ALWAYS_SOFTWARE", "ASHEN_EGL_DEVICE", "ASHEN_GL_BACKEND") if os.environ.get(name)]
    if chosen:
        why = f"{chosen[0]} is set too"
    elif not os.path.exists("/dev/dxg"):
        why = "there is no /dev/dxg, through which WSL2 reaches the Windows GPU"
    elif (index := windows_gpu()) is None:
        why = "Mesa's d3d12 driver did not give OpenGL 4.1 on a GPU"
    else:
        os.environ.update(GALLIUM_DRIVER="d3d12", ASHEN_EGL_DEVICE=index)
        return
    os.environ["ASHEN_WSL_GPU"] = "0"
    print(f"ASHEN_WSL_GPU=1 has no effect because {why}.", file=sys.stderr, flush=True)


@functools.wraps(_original)
def create_standalone_context(*args, **kwargs):
    use_windows_gpu()
    for key, value in settings().items():
        kwargs.setdefault(key, value)
    egl = kwargs["backend"] == "egl"
    if not egl:
        del kwargs["backend"]  # glcontext only knows the name egl and uses X11 without one.
    try:
        return _original(*args, **kwargs)
    except Exception as exc:
        if egl:
            raise RuntimeError(
                f"Could not create a headless OpenGL 3.3+ context through EGL ({exc}). "
                "Install the Mesa EGL drivers, for example: sudo apt install libegl1 libgl1-mesa-dri. "
                "See LINUX.md.") from exc
        raise


def install():
    """Route every standalone context through EGL. Safe to call more than once.

    Every command begins here, so what draws is settled before it starts helpers or a film.
    """
    use_windows_gpu()
    moderngl.create_standalone_context = create_standalone_context


VENDOR_FILE = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
NVIDIA_EGL = ("/usr/lib64-nvidia/libEGL_nvidia.so.0", "/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0",
              "/usr/local/nvidia/lib64/libEGL_nvidia.so.0", "/usr/lib/aarch64-linux-gnu/libEGL_nvidia.so.0")


def nvidia_egl_library():
    """Path of an NVIDIA EGL library that libglvnd has not been told about, if any."""
    if not shutil.which("nvidia-smi") or os.path.exists(VENDOR_FILE):
        return None
    for path in NVIDIA_EGL:
        if os.path.isfile(path):
            return path
    # Check common driver locations first. Do not follow directory symlinks
    # while looking for a driver installed in an alternate location.
    for directory in Path("/usr").glob("lib*"):
        for candidate in directory.rglob("libEGL_nvidia.so.0"):
            if candidate.is_file():
                return str(candidate)
    return None


def nvidia_egl_hint(renderer):
    """Advice when an NVIDIA GPU is present but rendering landed on a software rasteriser."""
    if not describe({"GL_RENDERER": renderer})[1]:
        return None
    library = nvidia_egl_library()
    if not library:
        return None
    return (f"An NVIDIA GPU is present but EGL is using {renderer}. Register its EGL driver with "
            f"`sudo linux/register-nvidia-egl.sh` (it points {VENDOR_FILE} at {library}), then run again.")


def describe(info):
    """A short device description and whether it is a software rasteriser."""
    name = info.get("GL_RENDERER", "unknown")
    return name, any(word in name.lower() for word in SOFTWARE)
