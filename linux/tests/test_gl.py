"""Choosing a GPU or software rendering. Mocked, except Headless, which uses Mesa llvmpipe."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import gl

GPU = "D3D12 (NVIDIA GeForce RTX 5060)"
CPU = "llvmpipe (LLVM 21.1.8, 256 bits)"


def context(name):
    return Mock(info={"GL_RENDERER": name})


class Choice(unittest.TestCase):
    def create(self, result, devices=(True,), found=None, missing=None, require=410, **env):
        """Make one context with fake EGL devices. result is a context or an exception."""
        def load(name, *args):
            if name == missing:
                raise OSError(f"{name}: cannot open shared object file")

        with patch.dict(os.environ, env, clear=True), \
                patch.object(gl, "_original", side_effect=[result]) as self.original, \
                patch.object(gl, "software_devices", return_value=list(devices)), \
                patch.object(gl, "offered", return_value=found), \
                patch.object(gl.ctypes, "CDLL", side_effect=load):
            try:
                return gl.create_standalone_context(require=require)
            finally:
                self.env = dict(os.environ)

    def fails(self, *parts, **options):
        with self.assertRaises(RuntimeError) as caught:
            self.create(**options)
        for part in parts:
            self.assertIn(part, str(caught.exception))
        return str(caught.exception)

    def test_modes(self):
        for value, expected in (("", "auto"), (" GPU ", "gpu"), ("software", "software")):
            with patch.dict(os.environ, ASHEN_RENDERER=value):
                self.assertEqual(gl.mode(), expected)
        with self.assertRaisesRegex(SystemExit, "auto, gpu or software"):
            self.create(context(GPU), ASHEN_RENDERER="fast")
        self.original.assert_not_called()

    def test_auto_takes_what_comes_first(self):
        for name in (GPU, CPU):
            self.assertEqual(self.create(context(name)).info["GL_RENDERER"], name)
            self.original.assert_called_once_with(require=410, backend="egl",
                                                  libegl="libEGL.so.1", libgl="libGL.so.1")
            self.assertEqual(self.env, {})

    def test_software_forces_mesa_and_finds_its_device(self):
        # The index counts GPUs, so it does not apply to Mesa's software device.
        for env in ({}, {"ASHEN_EGL_DEVICE": "5", "GALLIUM_DRIVER": "d3d12"}):
            self.create(context(CPU), devices=(False, True), ASHEN_RENDERER="software", **env)
            self.assertEqual(self.original.call_args.kwargs["device_index"], 1)
            self.assertEqual(self.env["LIBGL_ALWAYS_SOFTWARE"], "1")
            self.assertEqual(self.env["GALLIUM_DRIVER"], "llvmpipe")

    def test_software_never_continues_on_a_gpu(self):
        used = context(GPU)
        self.fails("ASHEN_RENDERER=software", GPU, "before", result=used, ASHEN_RENDERER="software")
        used.release.assert_called_once_with()

    def test_gpu_rejects_software(self):
        self.assertEqual(self.create(context(GPU), ASHEN_RENDERER="gpu").info["GL_RENDERER"], GPU)
        for backend in ("egl", "x11"):
            slow = context(CPU)
            self.fails("ASHEN_RENDERER=gpu", CPU, result=slow, ASHEN_RENDERER="gpu", ASHEN_GL_BACKEND=backend)
            slow.release.assert_called_once_with()

    def test_gpu_advice_fits_the_machine(self):
        self.fails("Unset it", result=context(CPU), ASHEN_RENDERER="gpu", LIBGL_ALWAYS_SOFTWARE="1")
        for wsl, text in ((True, "MESA_D3D12_DEFAULT_ADAPTER_NAME"), (False, "/dev/dri")):
            with patch.object(gl.os.path, "exists", return_value=wsl):
                self.fails(text, result=context(CPU), ASHEN_RENDERER="gpu")

    def test_egl_device(self):
        self.create(context(GPU), ASHEN_RENDERER="gpu", ASHEN_EGL_DEVICE="1")
        self.assertEqual(self.original.call_args.kwargs["device_index"], 1)
        self.fails("ASHEN_EGL_DEVICE=3", "1 device(s)", result=Exception("index"), ASHEN_EGL_DEVICE="3")

    def test_x11(self):
        # glcontext uses X11 when no backend is named and does not know the name x11.
        self.create(context(CPU), ASHEN_GL_BACKEND="x11", ASHEN_RENDERER="software", ASHEN_EGL_DEVICE="1")
        self.original.assert_called_once_with(require=410)
        self.assertEqual(self.env["LIBGL_ALWAYS_SOFTWARE"], "1")
        self.fails("DISPLAY", result=Exception("cannot open display"), ASHEN_GL_BACKEND="x11")

    def test_each_failure_names_its_package(self):
        broken = Exception("eglInitialize failed (0x3001)")
        for missing, packages in (("libEGL.so.1", ("libegl1", "mesa-libEGL")), ("libGL.so.1", ("libgl1 ", "mesa-libGL"))):
            message = self.fails(missing, *packages, result=broken, missing=missing)
            self.assertNotIn("dri", message)
        for devices in ((), (True,)):
            message = self.fails("0x3001", "libgl1-mesa-dri", "mesa-dri-drivers", result=broken, devices=devices)
            self.assertNotIn("libegl1", message)

    def test_old_opengl_says_what_is_needed_and_offered(self):
        old = "OpenGL 3.3 on old card"
        self.fails("Studio and Core", "OpenGL 4.1", old, result=Exception("0x3009"), found=old)
        self.fails("Bridge", "need OpenGL 3.3", result=Exception("0x3009"), found="OpenGL 2.1 on old card", require=330)

    def test_summary(self):
        with patch.dict(os.environ, ASHEN_RENDERER="auto"):
            self.assertEqual(gl.summary(CPU), f"OpenGL · {CPU} · software · ASHEN_RENDERER=auto")
            self.assertIn("· hardware ·", gl.summary(GPU))
        self.assertTrue(gl.is_software("D3D12 (Microsoft Basic Render Driver)"))


class Headless(unittest.TestCase):
    """Real contexts in a child process without a display."""

    def child(self, code, **extra):
        env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
        env.update(ASHEN_RENDERER="software", **extra)
        code = f"import sys; sys.path.insert(0, {str(Path(gl.__file__).parent)!r}); import gl, json, os\n" + code
        result = subprocess.run([sys.executable, "-I", "-B", "-c", code], env=env,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_software_without_a_display(self):
        name, display = self.child("c = gl.create_standalone_context(require=410)\n"
                                   "print(json.dumps([c.info['GL_RENDERER'], 'DISPLAY' in os.environ]))")
        self.assertTrue(gl.is_software(name), name)
        self.assertFalse(display)

    def test_real_errors(self):
        code = ("try: gl.create_standalone_context(require=410)\n"
                "except RuntimeError as error: print(json.dumps(str(error)))")
        self.assertRegex(self.child(code, MESA_GL_VERSION_OVERRIDE="3.3"), r"need OpenGL 4\.1.* offers OpenGL 3\.\d")
        self.assertIn("libgl1-mesa-dri", self.child(code, __EGL_VENDOR_LIBRARY_FILENAMES="/nonexistent.json"))


if __name__ == "__main__":
    unittest.main()
