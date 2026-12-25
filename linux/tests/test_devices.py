"""Choosing a GPU or software rendering. Mocked, except Headless, which uses Mesa llvmpipe.

Added 2026-12-23 by qxp1X, unofficial Linux work.
"""
from contextlib import redirect_stderr
import io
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


class Fake(unittest.TestCase):
    def create(self, *results, result=None, devices=(True,), found=None, missing=None, require=410,
               wsl=False, driver=True, library=None, **env):
        """Make one context with fake EGL devices. Results are contexts or exceptions, in order."""
        def load(name, *args):
            if name == missing:
                raise OSError(f"{name}: cannot open shared object file")

        self.forgotten, self.stderr = Mock(), io.StringIO()
        with patch.dict(os.environ, env, clear=True), redirect_stderr(self.stderr), \
                patch.object(gl, "_windows", None), patch.object(gl, "_announce", False), \
                patch.object(gl, "quiet", False), \
                patch.object(gl, "forget_driver", self.forgotten), \
                patch.object(gl.os.path, "exists", side_effect=lambda path: wsl and path == "/dev/dxg"), \
                patch.object(gl.glob, "glob", return_value=["d3d12_dri.so"] if driver else []), \
                patch.object(gl, "_moderngl", side_effect=results or [result]) as self.original, \
                patch.object(gl, "software_devices", return_value=list(devices)), \
                patch.object(gl, "offered", return_value=found), \
                patch.object(gl, "nvidia_egl_library", return_value=library), \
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


class Choice(Fake):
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
        self.fails("/dev/dri", result=context(CPU), ASHEN_RENDERER="gpu")

    def test_the_nvidia_hint_fits_the_choice(self):
        """An unregistered NVIDIA driver is worth a hint unless someone asked for software."""
        library = "/usr/lib64-nvidia/libEGL_nvidia.so.0"
        self.fails("register-nvidia-egl.sh", library, result=context(CPU), library=library, ASHEN_RENDERER="gpu")
        for choice, shown in (("auto", True), ("gpu", True), ("software", False)):
            with patch.dict(os.environ, ASHEN_RENDERER=choice), \
                    patch.object(gl, "nvidia_egl_library", return_value=library):
                self.assertEqual(bool(gl.nvidia_egl_hint(CPU)), shown, choice)

    def test_egl_device(self):
        self.create(context(GPU), ASHEN_RENDERER="gpu", ASHEN_EGL_DEVICE="1")
        self.assertEqual(self.original.call_args.kwargs["device_index"], 1)
        self.fails("ASHEN_EGL_DEVICE=3", "1 device(s)", result=Exception("index"), ASHEN_EGL_DEVICE="3")

    def test_every_way_to_a_context_has_the_choice(self):
        """The renderer imports the function, everything else finds it in ModernGL."""
        from ashen_core import renderer
        with patch.object(gl.moderngl, "create_standalone_context"):
            gl.install()
            for make in (renderer.capabilities, lambda: gl.moderngl.create_standalone_context(require=330)):
                with patch.dict(os.environ, ASHEN_RENDERER="gpu"), patch.object(gl, "_windows", "no driver"), \
                        patch.object(gl, "_moderngl", side_effect=AssertionError("no choice")), \
                        self.assertRaisesRegex(RuntimeError, "ASHEN_RENDERER=gpu"):
                    make()

    def test_software_over_x11(self):
        self.create(context(CPU), ASHEN_GL_BACKEND="x11", ASHEN_RENDERER="software", ASHEN_EGL_DEVICE="1")
        self.assertNotIn("device_index", self.original.call_args.kwargs)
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
        # An earlier test of the suite may have looked for a Windows GPU in vain, which the line would mention.
        with patch.dict(os.environ, ASHEN_RENDERER="auto"), patch.object(gl, "_windows", None):
            self.assertEqual(gl.summary(CPU), f"OpenGL · {CPU} · software · ASHEN_RENDERER=auto")
            self.assertIn("· hardware ·", gl.summary(GPU))
        self.assertTrue(gl.is_software("D3D12 (Microsoft Basic Render Driver)"))


class Windows(Fake):
    """On WSL the GPU has to be asked for through Mesa's d3d12 driver."""

    def test_auto_and_gpu_ask_for_d3d12(self):
        for choice in ("auto", "gpu"):
            probe = context(GPU)
            got = self.create(probe, context(GPU), wsl=True, devices=(False, True), ASHEN_RENDERER=choice)
            self.assertEqual(got.info["GL_RENDERER"], GPU)
            self.assertEqual(self.env["GALLIUM_DRIVER"], "d3d12")
            probe.release.assert_called_once_with()
            # Mesa reaches d3d12 through its software device.
            self.assertEqual([c.kwargs["device_index"] for c in self.original.call_args_list], [1, 1])
            self.assertIn(f"{GPU} · hardware · ASHEN_RENDERER={choice}", self.stderr.getvalue())
            self.forgotten.assert_not_called()

    def test_x11_starts_after_the_egl_attempt_is_closed(self):
        self.create(context(GPU), context(GPU), wsl=True, ASHEN_GL_BACKEND="x11")
        self.forgotten.assert_called_once_with()
        self.assertEqual(self.original.call_args.kwargs, {"require": 410})
        self.assertEqual(self.env["GALLIUM_DRIVER"], "d3d12")

    def test_the_user_decides_first(self):
        for env in ({"GALLIUM_DRIVER": "llvmpipe"}, {"GALLIUM_DRIVER": "d3d12"}, {"LIBGL_ALWAYS_SOFTWARE": "1"}):
            self.create(context(CPU), wsl=True, **env)
            self.assertEqual(self.env, env)
            self.assertEqual(self.original.call_count, 1)
        self.create(context(CPU), wsl=True, ASHEN_RENDERER="software")
        self.assertEqual(self.env["GALLIUM_DRIVER"], "llvmpipe")

    def test_native_linux_is_left_alone(self):
        for choice, name in (("auto", CPU), ("auto", GPU), ("gpu", GPU)):
            self.create(context(name), ASHEN_RENDERER=choice)
            self.assertEqual(self.original.call_count, 1)
            self.assertNotIn("GALLIUM_DRIVER", self.env)
            self.assertEqual(self.stderr.getvalue(), "")

    def test_auto_falls_back_and_says_why(self):
        broken = Exception("eglInitialize failed (0x3001)")
        for options, reason in (({"driver": False}, "libgl1-mesa-dri"), ({"missing": "libd3d12.so"}, "Update WSL"),
                                ({}, "0x3001")):
            for backend in ("egl", "x11"):
                got = self.create(broken, context(CPU), wsl=True, ASHEN_GL_BACKEND=backend, **options)
                self.assertEqual(got.info["GL_RENDERER"], CPU)
                self.assertNotIn("GALLIUM_DRIVER", self.env)
                # A failed d3d12 attempt over X11 would crash, so the attempt is always EGL.
                self.assertEqual(self.original.call_args_list[0].kwargs["backend"], "egl")
                self.assertIn("software · ASHEN_RENDERER=auto · no Windows GPU: ", self.stderr.getvalue())
                self.assertIn(reason, self.stderr.getvalue())
            self.fails("Windows GPU is not available", reason, result=broken, wsl=True, ASHEN_RENDERER="gpu", **options)

    def test_a_software_adapter_is_not_the_gpu(self):
        warp = context("D3D12 (Microsoft Basic Render Driver)")
        self.assertEqual(self.create(warp, context(CPU), wsl=True).info["GL_RENDERER"], CPU)
        warp.release.assert_called_once_with()
        self.forgotten.assert_called_once_with()
        self.assertIn("Basic Render", self.stderr.getvalue())
        self.fails("Basic Render", result=warp, wsl=True, ASHEN_RENDERER="gpu")

    def test_one_attempt_per_process(self):
        with patch.dict(os.environ, {}, clear=True), redirect_stderr(io.StringIO()), \
                patch.object(gl, "_windows", "no driver"), patch.object(gl.os.path, "exists", return_value=True), \
                patch.object(gl, "_moderngl", return_value=context(CPU)) as original:
            gl.create_standalone_context(require=410)
            self.assertIn("no Windows GPU: no driver", gl.summary(CPU))
        original.assert_called_once()

    def test_later_contexts_keep_the_driver(self):
        """Even if something put the environment back after the first one."""
        with patch.dict(os.environ, {}, clear=True), patch.object(gl, "_windows", ""), \
                patch.object(gl, "software_devices", return_value=[True]), \
                patch.object(gl, "_moderngl", return_value=context(GPU)):
            gl.create_standalone_context(require=410)
            self.assertEqual(os.environ["GALLIUM_DRIVER"], "d3d12")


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

    def test_doctor_names_the_device_and_the_choice(self):
        env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
        main = Path(gl.__file__).with_name("main.py")
        done = subprocess.run([sys.executable, "-I", "-B", str(main), "doctor"], env={**env, "ASHEN_RENDERER": "software"},
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertRegex(done.stdout, r"\nOpenGL · llvmpipe .* · software · ASHEN_RENDERER=software\n")


if __name__ == "__main__":
    unittest.main()
