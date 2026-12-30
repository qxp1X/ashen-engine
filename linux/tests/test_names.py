"""Which file answers to a name on Linux. linux/ and linux/lib come first, so a file there hides the one the Mac has under
the same name, together with everything it can do. mac/studio/export.py saves sculptures; linux/encode.py writes movies.

Added 2026-12-28 by qxp1X, unofficial Linux work.
"""
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# Each of these is written for OpenGL and gives all that the shared code asks of the Mac's.
STAND_INS = {"studio": {"__init__.py", "dialogue.py", "direct.py", "letters.py", "quality.py"},
             "": {"bridge.py", "compare.py", "encode.py", "main.py"}}


class Names(unittest.TestCase):
    def test_nothing_else_is_hidden(self):
        for folder, known in STAND_INS.items():
            here = ROOT/"linux"/("lib/studio" if folder else "")
            with self.subTest(folder or "linux"):
                both = {p.name for p in here.glob("*.py")} & {p.name for p in (ROOT/"mac"/folder).glob("*.py")}
                self.assertEqual(both, known, "\nGive a new file in linux/ a name that mac/ does not have, or say here that it stands in for that one")

    def ask(self, *words):
        done = subprocess.run([sys.executable, "-I", "-B", str(ROOT/"linux"/"main.py"), *words], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=240)
        self.assertEqual(done.returncode, 0, done.stdout[-600:]+done.stderr[-1500:])
        return done.stdout

    def test_the_launcher_finds_both_exports(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder)/"where.py"
            script.write_text("import encode, json; from studio import export\n"
                              "print(json.dumps([encode.__file__, callable(encode.stream), export.__file__, callable(export.export)]))\n")
            self.assertEqual(json.loads(self.ask("script", str(script)).splitlines()[-1]),
                             [str(ROOT/"linux"/"encode.py"), True, str(ROOT/"mac"/"studio"/"export.py"), True])

    def test_a_sculpture_is_saved_and_a_movie_written(self):
        if not (shutil.which("g++") or shutil.which("clang++")):
            self.skipTest("Sculpting needs a C++ compiler")
        name = "names-"+uuid.uuid4().hex[:8]
        self.addCleanup(shutil.rmtree, ROOT/"takes"/"sculptures"/name, ignore_errors=True)
        ball = {"parts": {"body": {"look": "matte", "color": "#3d7ea6", "strokes": [{"add": "ball", "at": [0, 0, 8], "size": 7}]}}}
        self.ask("agent", "sculpt", name, "--start", "blank", "--set", json.dumps(ball))
        file = Path(json.loads(self.ask("agent", "export", name))["file"])
        self.addCleanup(file.unlink)
        data = file.read_bytes()
        self.assertEqual((data[:4], struct.unpack_from("<I", data, 8)[0]), (b"glTF", len(data)))
        saved = json.loads(data[20:20+struct.unpack_from("<I", data, 12)[0]])
        self.assertEqual(len(saved["meshes"]), 1)
        import encode
        import media
        with tempfile.TemporaryDirectory() as folder:
            film = Path(folder)/"film.mp4"
            encode.stream(film, lambda t: lambda: np.full((64, 64, 3), round(t*24)*20, np.uint8), 6, 24, 64, 64)
            self.assertEqual(len(media.frame_index(film)[1]), 6)


if __name__ == "__main__":
    unittest.main()
