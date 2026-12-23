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
"""
import ctypes
import functools
import os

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
_original = moderngl.create_standalone_context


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
        if mode() == "software":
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


def explain(exc, require, index):
    """Say which part of the EGL stack is missing after a context could not be created."""
    for name in LIBRARIES.values():
        try:
            ctypes.CDLL(name)
        except OSError as error:
            return f"Could not load {name} ({error}). Install {PACKAGES[name]}. See LINUX.md."
    count = len(software_devices())
    if 0 < count <= index:
        return f"ASHEN_EGL_DEVICE={index} does not exist. EGL lists {count} device(s), counted from 0."
    found = offered(index) if count else None
    if found:
        scenes = "Studio and Core scenes need" if require >= 410 else "The original Core and Bridge need"
        return f"{scenes} OpenGL {require // 100}.{require // 10 % 10}, but this device offers {found}."
    return (f"EGL found no usable OpenGL driver ({exc}). Install {DRIVERS}, "
            "or the driver of your GPU's vendor. See LINUX.md.")


def advice():
    """What to check when a GPU was required and a software rasteriser came back."""
    if os.environ.get("LIBGL_ALWAYS_SOFTWARE") or is_software(os.environ.get("GALLIUM_DRIVER", "")):
        return "LIBGL_ALWAYS_SOFTWARE or GALLIUM_DRIVER in your environment forces software. Unset it."
    if os.path.exists("/dev/dxg"):
        return ("On WSL check the Windows GPU driver, that /usr/lib/wsl/lib has libd3d12.so, and "
                "MESA_D3D12_DEFAULT_ADAPTER_NAME, which picks an adapter by part of its name such as NVIDIA.")
    return "Check the GPU driver, access to /dev/dri/renderD*, and ASHEN_EGL_DEVICE if there are several devices."


@functools.wraps(_original)
def create_standalone_context(*args, **kwargs):
    choice = mode()
    if choice == "software":
        force_software()
    for key, value in settings().items():
        kwargs.setdefault(key, value)
    egl = kwargs["backend"] == "egl"
    if not egl:
        del kwargs["backend"]  # glcontext only knows the name egl and uses X11 without one.
    try:
        context = _original(*args, **kwargs)
    except Exception as exc:
        if egl:
            message = explain(exc, kwargs.get("require") or 330, kwargs.get("device_index", 0))
        else:
            message = (f"Could not create an OpenGL context on the X display ({exc}). "
                       "Check DISPLAY, or unset ASHEN_GL_BACKEND to render without one.")
        raise RuntimeError(message) from exc
    name = context.info["GL_RENDERER"]
    if choice == "auto" or is_software(name) == (choice == "software"):
        return context
    context.release()
    if choice == "gpu":
        raise RuntimeError(f"ASHEN_RENDERER=gpu, but OpenGL offers only {name}, a software rasteriser. {advice()}")
    raise RuntimeError(f"ASHEN_RENDERER=software, but OpenGL returned {name}. Set the variable before "
                       "the first context of the process and check that Mesa is installed.")


def install():
    """Route every standalone context through EGL. Safe to call more than once."""
    moderngl.create_standalone_context = create_standalone_context


def is_software(name):
    return any(word in name.lower() for word in SOFTWARE)


def describe(info):
    """A short device description and whether it is a software rasteriser."""
    name = info.get("GL_RENDERER", "unknown")
    return name, is_software(name)


def summary(name):
    """One line for people: the real device, what kind it is and the mode asked for."""
    return f"OpenGL · {name} · {'software' if is_software(name) else 'hardware'} · ASHEN_RENDERER={mode()}"
