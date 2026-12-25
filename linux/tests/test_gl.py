"""The OpenGL context settings in linux/gl.py."""
import os
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gl

CARD = "D3D12 (NVIDIA GeForce RTX 5060)"
SOFT = "llvmpipe (LLVM 21.1.8, 256 bits)"


class Choice(unittest.TestCase):
    def test_x11(self):
        with patch.dict(os.environ, ASHEN_GL_BACKEND="x11"), patch.object(gl, "_original") as original:
            gl.create_standalone_context(require=410)
        original.assert_called_once_with(require=410)


class Windows(unittest.TestCase):
    """Under WSL2 Mesa has to be asked for the Windows GPU. These tests need neither."""

    def contexts(self, offered="", wsl=True, count=1, **env):
        """Make contexts where the devices offer this. Gives what the last one was made with, and the environment."""
        answer = {"side_effect": offered} if isinstance(offered, Exception) else {"return_value": SimpleNamespace(stdout=offered)}
        gl.windows_gpu.cache_clear()
        self.addCleanup(gl.windows_gpu.cache_clear)
        with patch.dict(os.environ, env, clear=True), patch.object(gl, "_original") as original, \
                patch.object(gl.os.path, "exists", side_effect=lambda path: wsl and path == "/dev/dxg"), \
                patch.object(gl.subprocess, "run", **answer) as self.asked:
            for _ in range(count):
                gl.create_standalone_context(require=410)
            return original.call_args.kwargs, dict(os.environ)

    def test_the_windows_gpu_draws(self):
        made, env = self.contexts(f"a driver says this\n0 450 {SOFT}\n1 460 {CARD}\n", count=2)
        self.assertEqual(made, {"require": 410, "backend": "egl", "device_index": 1})
        self.assertEqual(env, {"GALLIUM_DRIVER": "d3d12", "ASHEN_EGL_DEVICE": "1"})  # what a process started from here gets
        self.asked.assert_called_once()
        self.assertEqual(self.asked.call_args.kwargs["env"], {"GALLIUM_DRIVER": "d3d12"})

    def test_nothing_changes_when_it_does_not_work(self):
        for offered in ("", f"0 450 {SOFT}\n", f"0 330 {CARD}\n", "0 460 D3D12 (Microsoft Basic Render Driver)\n", "note\n\ntwo words\n",
                        OSError("no process"), subprocess.TimeoutExpired("python", 60)):
            with self.subTest(offered=offered):
                self.assertEqual(self.contexts(offered, count=2), ({"require": 410, "backend": "egl"}, {}))
                self.asked.assert_called_once()

    def test_other_computers_and_own_choices_are_left_alone(self):
        works = f"0 460 {CARD}\n"
        self.assertEqual(self.contexts(works, wsl=False), ({"require": 410, "backend": "egl"}, {}))
        self.asked.assert_not_called()
        for env in ({"GALLIUM_DRIVER": "llvmpipe"}, {"LIBGL_ALWAYS_SOFTWARE": "1"}, {"ASHEN_EGL_DEVICE": "0"}, {"ASHEN_GL_BACKEND": "x11"}):
            with self.subTest(**env):
                self.assertEqual(self.contexts(works, **env)[1], env)
                self.asked.assert_not_called()

    def test_the_question_works(self):
        """Asked for Mesa's own rasteriser, so that this needs no card."""
        listed = subprocess.run([sys.executable, "-I", "-B", "-c", gl.PROBE], env={**os.environ, "GALLIUM_DRIVER": "llvmpipe", "LIBGL_ALWAYS_SOFTWARE": "1"},
                                stdout=subprocess.PIPE, text=True, timeout=60).stdout
        self.assertRegex(listed, r"(?m)^\d \d{3} llvmpipe ")


if __name__ == "__main__":
    unittest.main()
