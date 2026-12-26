"""The OpenGL context settings in linux/gl.py."""
from contextlib import redirect_stderr
from io import StringIO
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
    """The Windows GPU under WSL2 draws for whoever asks for it. These tests need neither."""

    def contexts(self, offered=b"", wsl=True, count=2, **env):
        """Make contexts where the devices offer this. Gives what the last one was made with, and the environment."""
        answer = {"side_effect": offered} if isinstance(offered, Exception) else {"return_value": SimpleNamespace(stdout=offered)}
        with patch.dict(os.environ, env, clear=True), patch.object(gl, "_original") as original, \
                patch.object(gl.os.path, "exists", side_effect=lambda path: wsl and path == "/dev/dxg"), \
                patch.object(gl.subprocess, "run", **answer) as self.asked, redirect_stderr(StringIO()) as said:
            for _ in range(count):
                gl.create_standalone_context(require=410)
            self.said = said.getvalue()
            return original.call_args.kwargs, dict(os.environ)

    def test_without_the_wish_nothing_is_asked(self):
        for env in ({}, {"ASHEN_WSL_GPU": ""}, {"ASHEN_WSL_GPU": "0"}):
            with self.subTest(**env):
                self.assertEqual(self.contexts(f"0 460 {CARD}\n".encode(), **env), ({"require": 410, "backend": "egl"}, env))
                self.asked.assert_not_called()
                self.assertEqual(self.said, "")

    def test_the_windows_gpu_draws(self):
        answer = f"a driver says this\n0 450 {SOFT}\n1 460 {CARD}\n".encode()
        # The third device hangs after the second one answered.
        for offered in (answer, subprocess.TimeoutExpired("python", 60, output=answer)):
            with self.subTest(offered=offered):
                made, env = self.contexts(offered, ASHEN_WSL_GPU="1")
                self.assertEqual(made, {"require": 410, "backend": "egl", "device_index": 1})
                # What a process started from here gets.
                self.assertEqual(env, {"ASHEN_WSL_GPU": "1", "GALLIUM_DRIVER": "d3d12", "ASHEN_EGL_DEVICE": "1"})
                self.asked.assert_called_once()
                self.assertEqual(self.asked.call_args.kwargs["env"]["GALLIUM_DRIVER"], "d3d12")
                self.assertEqual(self.said, "")

    def test_it_says_once_when_that_does_not_work(self):
        for offered in (b"", f"0 450 {SOFT}\n".encode(), f"0 330 {CARD}\n".encode(), b"0 460 D3D12 (Microsoft Basic Render Driver)\n",
                        b"note\n\ntwo words \xff\n", OSError("no process"), subprocess.TimeoutExpired("python", 60)):
            with self.subTest(offered=offered):
                self.assertEqual(self.contexts(offered, ASHEN_WSL_GPU="1"), ({"require": 410, "backend": "egl"}, {"ASHEN_WSL_GPU": "0"}))
                self.asked.assert_called_once()
                self.assertEqual(self.said, "ASHEN_WSL_GPU=1 has no effect because Mesa's d3d12 driver did not give OpenGL 4.1 on a GPU.\n")

    def test_other_computers_and_own_choices_are_left_alone(self):
        works = f"0 460 {CARD}\n".encode()
        self.assertEqual(self.contexts(works, wsl=False, ASHEN_WSL_GPU="1")[0], {"require": 410, "backend": "egl"})
        self.asked.assert_not_called()
        self.assertRegex(self.said, r"\AASHEN_WSL_GPU=1 has no effect because there is no /dev/dxg.*\.\n\Z")
        for env in ({"GALLIUM_DRIVER": "llvmpipe"}, {"LIBGL_ALWAYS_SOFTWARE": "1"}, {"ASHEN_EGL_DEVICE": "0"}, {"ASHEN_GL_BACKEND": "x11"}):
            with self.subTest(**env):
                self.assertEqual(self.contexts(works, ASHEN_WSL_GPU="1", **env)[1], {**env, "ASHEN_WSL_GPU": "0"})
                self.asked.assert_not_called()
                self.assertEqual(self.said, f"ASHEN_WSL_GPU=1 has no effect because {next(iter(env))} is set too.\n")
        self.contexts(works, ASHEN_WSL_GPU="1", GALLIUM_DRIVER="d3d12")  # chosen by hand, or by the process that started this one
        self.asked.assert_not_called()
        self.assertEqual(self.said, "")

    def test_a_command_asks_before_it_starts_others(self):
        """Every launcher and every helper calls install. A film and its helpers get the answer and ask no more."""
        names = "ASHEN_WSL_GPU", "GALLIUM_DRIVER", "ASHEN_EGL_DEVICE"
        helper = f"import sys; sys.path.insert(0, {os.path.dirname(gl.__file__)!r}); import gl, os; gl.install(); print([os.environ.get(k) for k in {names}])"
        for index, want in ((None, ["0", None, None]), ("7", ["1", "d3d12", "7"])):
            with self.subTest(index=index), patch.dict(os.environ, {"ASHEN_WSL_GPU": "1"}), patch.object(gl, "windows_gpu", return_value=index) as asked, \
                    patch.object(gl.os.path, "exists", return_value=True), redirect_stderr(StringIO()):
                for name in ("GALLIUM_DRIVER", "LIBGL_ALWAYS_SOFTWARE", "ASHEN_EGL_DEVICE", "ASHEN_GL_BACKEND"):
                    os.environ.pop(name, None)
                gl.install()
                gl.install()
                got = subprocess.run([sys.executable, "-I", "-B", "-c", helper], stdout=subprocess.PIPE, text=True, timeout=60)
                self.assertEqual(got.stdout.strip(), str(want))
                asked.assert_called_once()

    def test_the_question_works(self):
        """Asked for Mesa's own rasteriser, so that this needs no card."""
        listed = subprocess.run([sys.executable, "-I", "-B", "-c", gl.PROBE], env={**os.environ, "GALLIUM_DRIVER": "llvmpipe", "LIBGL_ALWAYS_SOFTWARE": "1"},
                                stdout=subprocess.PIPE, text=True, timeout=60).stdout
        self.assertRegex(listed, r"(?m)^\d \d{3} llvmpipe ")


if __name__ == "__main__":
    unittest.main()
