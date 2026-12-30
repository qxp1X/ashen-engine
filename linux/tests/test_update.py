"""This fork never looks for a newer release by itself. A `curl` that leaves a mark stands in for the network.

Added 2026-12-28 by qxp1X, unofficial Linux work.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [p for p in (str(ROOT/"linux"/"lib"), str(ROOT/"mac")) if p not in sys.path]

from studio import update

NEWER = {"version": "20990101-000000-"+"0"*40, "name": "9.9"}


class NoLook(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        self.note, self.mark = self.folder/"cache"/"ashen"/"update.json", self.folder/"asked"
        curl = self.folder/"bin"/"curl"
        curl.parent.mkdir()
        curl.write_text(f"#!/bin/sh\ntouch '{self.mark}'\nexit 7\n")
        curl.chmod(0o755)

    def test_an_answer_starts_nothing(self):
        with patch.object(update, "NOTE", self.note), patch.object(update, "OFF", self.folder/"off"), \
                patch.object(update.subprocess, "Popen", side_effect=AssertionError("a look was started")) as started:
            self.assertIsNone(update.notice())
            self.assertFalse(self.note.exists())
            update.keep({"looked": time.time(), **NEWER})             # what another Ashen on this computer found
            self.assertIsNone(update.notice())
            with patch.object(update, "LOOKS", True), patch.object(update, "newer", bool):        # upstream does both
                self.assertIn("9.9 is out", update.notice())
                self.note.unlink()
                update.notice()
            started.assert_called_once()

    def test_the_help_promises_no_look_that_never_comes(self):
        with patch("builtins.print") as said:
            update.main(["help"])
            self.assertIn("The commands never look by themselves", said.call_args[0][0])
            with patch.object(update, "LOOKS", True):
                update.main(["help"])
            self.assertNotIn("never", said.call_args[0][0])

    def ask(self, *words):
        env = {**os.environ, "HOME": str(self.folder), "XDG_CACHE_HOME": str(self.folder/"cache"), "PATH": f"{self.folder/'bin'}:{os.environ['PATH']}"}
        env.pop("ASHEN_HELD", None)
        done = subprocess.run([sys.executable, "-I", "-B", str(ROOT/"linux"/"main.py"), "agent", *words], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=240)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        return json.loads(done.stdout)

    def test_commands_stay_off_the_network(self):
        (ROOT/"takes").mkdir(exist_ok=True)                           # run.sh does it, and these commands go past it
        scene = self.folder/"short.json"
        scene.write_text(json.dumps({**json.loads((ROOT/"examples"/"start.json").read_text()), "duration": .125}))
        for words in (("capabilities",), ("render", str(scene), "--size", "64x64", "--fps", "24", "--quality", "standard")):
            with self.subTest(words[0]):
                answer = self.ask(*words)
                if "receipt" in answer:
                    self.addCleanup(shutil.rmtree, Path(answer["receipt"]).parent)
                self.assertNotIn("update", answer)
                self.assertFalse(self.note.exists())                  # it is written before a look begins
        time.sleep(1)                                                 # a look would go on beside the command
        self.assertFalse(self.mark.exists())


if __name__ == "__main__":
    unittest.main()
