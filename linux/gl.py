"""Headless OpenGL contexts for Linux.

ModernGL picks X11 by default on Linux. Ashen renders offscreen, so this module
makes EGL the default backend for every standalone context, including the ones
the original Core and Bridge code create. EGL works on a GPU-less server through
Mesa llvmpipe and on NVIDIA, AMD or Intel GPUs through their EGL drivers.

ASHEN_RENDERER chooses what draws:
    auto      (default) whatever the OpenGL stack offers first
    gpu       stop if that turns out to be a software rasteriser
    software  Mesa llvmpipe, also on a machine with a GPU

ASHEN_GL_BACKEND=x11 restores the X11 path. ASHEN_EGL_DEVICE picks an EGL device
by index when a machine exposes several (0 by default). ASHEN_RENDERER=software
finds Mesa's software device itself and ignores that index, which counts GPUs.

On WSL2 the Windows GPU is behind Mesa's d3d12 driver, which Mesa does not try on
its own. auto and gpu ask for it unless GALLIUM_DRIVER or LIBGL_ALWAYS_SOFTWARE is
set, and auto returns to llvmpipe if that fails.

On Google Colab and many GPU containers the NVIDIA EGL library is mounted but not
registered with libglvnd, so EGL quietly falls back to llvmpipe. nvidia_egl_hint()
spots that case and says how to register it (found by halthinks/ashen-engineX).

Modified 2026-12-24 by qxp1X, unofficial Linux work: the choice of the device,
the Windows GPU and messages that say what is missing.
"""
import ctypes
import functools
import glob
import os
from pathlib import Path
import shutil
import sys

import moderngl

SOFTWARE = ("llvmpipe", "softpipe", "swiftshader", "lavapipe", "swrast", "software rasterizer",
            "microsoft basic render")
RENDERERS = ("auto", "gpu", "software")
# Without these names glcontext asks ctypes.util.find_library, which starts ldconfig and
# compilers, and then falls back to libEGL.so and libGL.so from the development packages.
LIBRARIES = {"libegl": "libEGL.so.1", "libgl": "libGL.so.1"}
PACKAGES = {"libEGL.so.1": "libegl1 (Debian, Ubuntu) or mesa-libEGL (Fedora)",
            "libGL.so.1": "libgl1 (Debian, Ubuntu) or mesa-libGL (Fedora)"}
DRIVERS = "libgl1-mesa-dri (Debian, Ubuntu) or mesa-dri-drivers (Fedora)"
_moderngl = moderngl.create_standalone_context
_windows = None  # Outcome of the one d3d12 attempt per process: "" worked, otherwise why not.
_announce = False  # Name the device once, after that attempt.
quiet = False    # doctor prints the device itself.


class WrongDevice(RuntimeError):
    """A context that works, but not on the kind of device that was asked for."""


def mode():
    choice = os.environ.get("ASHEN_RENDERER", "auto").strip().lower() or "auto"
    if choice not in RENDERERS:
        raise SystemExit("Set ASHEN_RENDERER to auto, gpu or software.")
    return choice


def settings():
    backend = os.environ.get("ASHEN_GL_BACKEND", "egl").strip().lower() or "egl"
    if backend not in ("egl", "x11"):
        raise SystemExit("Set ASHEN_GL_BACKEND to egl or x11.")
    result = {"backend": backend}
    if backend == "egl":
        result.update(LIBRARIES)
        # On WSL Mesa reaches d3d12 through its software device, not a DRM device.
        if mode() == "software" or _windows == "" and not os.environ.get("ASHEN_EGL_DEVICE"):
            devices = software_devices()
            if True in devices:
                result["device_index"] = devices.index(True)
        elif os.environ.get("ASHEN_EGL_DEVICE"):
            try:
                result["device_index"] = int(os.environ["ASHEN_EGL_DEVICE"])
            except ValueError:
                raise SystemExit("ASHEN_EGL_DEVICE should be a device number such as 0 or 1.") from None
    return result


def force_software():
    """Point Mesa at llvmpipe.

    Mesa reads these when it lists devices and loads a driver, so they must be set
    before the first context. A driver that is already loaded stays: the check in
    create_standalone_context then stops instead of rendering on the GPU.
    """
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "mesa"  # X11 on a machine with NVIDIA's driver


def windows_gpu():
    """Whether to ask for the Windows GPU: on WSL, unless the user already chose a driver."""
    return os.path.exists("/dev/dxg") and not (
        os.environ.get("GALLIUM_DRIVER") or os.environ.get("LIBGL_ALWAYS_SOFTWARE"))


def try_windows_gpu(require):
    """Ask Mesa for d3d12 with a short EGL context and keep the outcome in _windows.

    The attempt uses EGL for X11 too: there a d3d12 failure crashes the process, while EGL
    reports it and lets the next context in this process use llvmpipe.
    """
    global _windows
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    _windows = ""
    try:
        context = _moderngl(require=require, **{**settings(), "backend": "egl", **LIBRARIES})
    except Exception as exc:
        _windows = windows_reason(exc)
    else:
        name = context.info["GL_RENDERER"]
        context.release()
        if is_software(name):
            _windows = f"d3d12 offers only {name}"
        if _windows or settings()["backend"] == "x11":
            forget_driver()
    if _windows:
        del os.environ["GALLIUM_DRIVER"]


def forget_driver():
    """Close the current EGL display.

    It would keep its driver for the whole process, and its released context stays current,
    which X11 refuses for the next one (BadAccess).
    """
    egl = ctypes.CDLL(LIBRARIES["libegl"])
    egl.eglGetCurrentDisplay.restype = ctypes.c_void_p
    egl.eglMakeCurrent.argtypes = [ctypes.c_void_p] * 4
    egl.eglTerminate.argtypes = [ctypes.c_void_p]
    display = egl.eglGetCurrentDisplay()
    egl.eglMakeCurrent(display, None, None, None)
    egl.eglTerminate(display)


def windows_reason(exc):
    """Which part of the way to the Windows GPU is missing."""
    missing = missing_library()
    if missing:
        return missing
    for name in ("libdxcore.so", "libd3d12.so"):
        try:
            ctypes.CDLL(name)
        except OSError:
            return f"{name} from /usr/lib/wsl/lib does not load. Update WSL and the Windows GPU driver"
    if not any(glob.glob(f"/usr/lib{path}/dri/d3d12_dri.so") for path in ("/*", "*")):
        return f"Mesa's d3d12 driver was not found. Install {DRIVERS}"
    return (f"Mesa's d3d12 driver did not start ({exc}). Update the Windows GPU driver, or name the "
            "adapter with MESA_D3D12_DEFAULT_ADAPTER_NAME, for example NVIDIA")


def software_devices():
    """For each EGL device, in device_index order, whether it is Mesa's software device."""
    try:
        egl = ctypes.CDLL(LIBRARIES["libegl"])
    except OSError:
        return []
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    query, describe_device = (egl.eglGetProcAddress(name) for name in
                              (b"eglQueryDevicesEXT", b"eglQueryDeviceStringEXT"))
    if not query or not describe_device:
        return []
    query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
                             ctypes.POINTER(ctypes.c_int))(query)
    describe_device = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(describe_device)
    count = ctypes.c_int()
    if not query(0, None, ctypes.byref(count)) or count.value < 1:
        return []
    devices = (ctypes.c_void_p * count.value)()
    if not query(count.value, devices, ctypes.byref(count)):
        return []
    extensions = 0x3055  # EGL_EXTENSIONS
    return [b"EGL_MESA_device_software" in (describe_device(device, extensions) or b"")
            for device in devices[:count.value]]


def offered(index):
    """The version and renderer an EGL device has without a minimum version, or None."""
    import glcontext
    try:
        context = glcontext.get_backend_by_name("egl")(mode="standalone", glversion=210,
                                                       device_index=index, **LIBRARIES)
    except Exception:
        return None
    try:
        text = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_uint)(context.load("glGetString"))
        version, name = ((text(key) or b"").decode(errors="replace") for key in (0x1F02, 0x1F01))
    finally:
        context.release()
    return f"OpenGL {version} on {name}" if version else None


def missing_library():
    for name in LIBRARIES.values():
        try:
            ctypes.CDLL(name)
        except OSError as error:
            return f"Could not load {name} ({error}). Install {PACKAGES[name]}"
    return None


def explain(exc, require, index):
    """Say which part of the EGL stack is missing after a context could not be created."""
    missing = missing_library()
    if missing:
        return missing + ". See LINUX.md."
    count = len(software_devices())
    if 0 < count <= index:
        return f"ASHEN_EGL_DEVICE={index} does not exist. EGL lists {count} device(s), counted from 0."
    found = offered(index) if count else None
    if found:
        scenes = "Studio and Core scenes need" if require >= 410 else "The original Core and Bridge need"
        return f"{scenes} OpenGL {require // 100}.{require // 10 % 10}, but this device offers {found}."
    return (f"EGL found no usable OpenGL driver ({exc}). Install {DRIVERS}, "
            "or the driver of your GPU's vendor. See LINUX.md.")


def advice(name):
    """What to check when a GPU was required and a software rasteriser came back."""
    if os.environ.get("LIBGL_ALWAYS_SOFTWARE") or is_software(os.environ.get("GALLIUM_DRIVER", "")):
        return "LIBGL_ALWAYS_SOFTWARE or GALLIUM_DRIVER in your environment forces software. Unset it."
    hint = nvidia_egl_hint(name)
    if hint:
        return hint
    return "Check the GPU driver, access to /dev/dri/renderD*, and ASHEN_EGL_DEVICE if there are several devices."


def choose(require):
    """Prepare the kind of device ASHEN_RENDERER asks for, before Mesa is asked for a context."""
    global _announce
    choice = mode()
    _announce = choice != "software" and _windows is None and windows_gpu()
    if choice == "software":
        force_software()
    elif _announce:
        try_windows_gpu(require)
    elif _windows == "":
        os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
    if choice == "gpu" and _windows:
        raise RuntimeError(f"ASHEN_RENDERER=gpu, but the Windows GPU is not available. {_windows}.")


@functools.wraps(_moderngl)
def _original(*args, **kwargs):
    """ModernGL's own function, and an error if the device is not of the kind that was asked for."""
    context, choice = _moderngl(*args, **kwargs), mode()
    name = context.info["GL_RENDERER"]
    if _announce and not quiet:
        print(summary(name), file=sys.stderr, flush=True)
    if choice == "auto" or is_software(name) == (choice == "software"):
        return context
    context.release()
    if choice == "gpu":
        raise WrongDevice(f"ASHEN_RENDERER=gpu, but OpenGL offers only {name}, a software rasteriser. "
                          f"{advice(name)}")
    raise WrongDevice(f"ASHEN_RENDERER=software, but OpenGL returned {name}. Set the variable before "
                      "the first context of the process and check that Mesa is installed.")


@functools.wraps(_original)
def create_standalone_context(*args, **kwargs):
    require = kwargs.get("require") or 330
    choose(require)
    for key, value in settings().items():
        kwargs.setdefault(key, value)
    egl = kwargs["backend"] == "egl"
    if not egl:
        del kwargs["backend"]  # glcontext only knows the name egl and uses X11 without one.
    try:
        return _original(*args, **kwargs)
    except WrongDevice:
        raise
    except Exception as exc:
        if egl:
            raise RuntimeError(
                explain(exc, require, kwargs.get("device_index", 0))) from exc
        raise RuntimeError(f"Could not create an OpenGL context on the X display ({exc}). "
                           "Check DISPLAY, or unset ASHEN_GL_BACKEND to render without one.") from exc


def install():
    """Route every standalone context through EGL. Safe to call more than once."""
    moderngl.create_standalone_context = create_standalone_context


def is_software(name):
    return any(word in name.lower() for word in SOFTWARE)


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
    if mode() == "software" or not is_software(renderer):
        return None
    library = nvidia_egl_library()
    if not library:
        return None
    return (f"An NVIDIA GPU is present but EGL is using {renderer}. Register its EGL driver with "
            f"`sudo linux/register-nvidia-egl.sh` (it points {VENDOR_FILE} at {library}), then run again.")


def describe(info):
    """A short device description and whether it is a software rasteriser."""
    name = info.get("GL_RENDERER", "unknown")
    return name, is_software(name)


def summary(name):
    """One line for people: the real device, what kind it is, the mode asked for and why no Windows GPU."""
    line = f"OpenGL · {name} · {'software' if is_software(name) else 'hardware'} · ASHEN_RENDERER={mode()}"
    return f"{line} · no Windows GPU: {_windows}" if _windows else line
