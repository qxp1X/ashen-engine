"""Checks for the log of what an edit changed. Nothing here draws: a stand-in paints one square per picture.

Added 2026-12-28 by qxp1X, unofficial Linux work.
"""
from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SCENE = {"version": "1", "duration": 2, "camera": {"eye": [0, -6, 1], "target": [0, 0, 1], "fov": 40},
         "materials": {"gold": {"color": "#f5ac4c"}},
         "objects": {"orb": {"shape": "sphere", "material": "gold", "position": [0, 0, 1]}}}
MOVED = {"objects": {"orb": {"position": [2, 0, 1]}}}


class Painter:
    """Takes the place of a renderer. A white square of 32 pixels stands where the first object is."""
    shader_sha256, device = "0"*64, {"name": "stand-in"}

    def __init__(self, width, height, shadow_size, *, source=None, **settings):
        self.size = height, width

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def still(self, scene, camera):
        picture = np.zeros((*self.size, 3), np.uint8)
        left = 64*(1+round(float(scene.objects[0].position[0])))
        picture[36:68, left:left+32] = 255
        return lambda: picture


class Differences(unittest.TestCase):
    def test_names_of_changed_fields(self):
        from studio.edit_log import fields
        old = {"a": {"b": 1, "c": [1, 2]}, "gone": {"x": 1}, "same": None}
        new = {"a": {"b": 2, "c": [1, 2]}, "new": {"y": 1}, "same": None}
        self.assertEqual(list(fields(old, new)), ["a.b", "gone", "new"])
        self.assertEqual(list(fields(old, old)), [])
        self.assertEqual(list(fields({"a": None}, {})), ["a"])  # empty is not the same as missing

    def test_where_and_how_much(self):
        from studio.edit_log import difference
        old = np.full((10, 20, 3), 100, np.uint8)
        new = old.copy()
        self.assertEqual(difference(old, new), dict(mean=0, max=0, share=0, box=None))
        new[2:4, 5:10, 1] = 0  # darker, so that unsigned numbers would wrap around
        self.assertEqual(difference(old, new), dict(mean=1.6667, max=100, share=.05, box=[.25, .2, .5, .4]))

    def test_changes_nobody_sees_have_no_box(self):
        from studio.edit_log import difference
        old = np.full((4, 4, 3), 100, np.uint8)
        self.assertEqual(difference(old, old+2), dict(mean=2, max=2, share=0, box=None))


class Appending(unittest.TestCase):
    def test_two_commands_at_a_time_keep_their_lines(self):
        """Two processes that each write 200 lines longer than a page of memory."""
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder)/"edits.jsonl"
            code = ("import sys; sys.path[:] = %r\nfrom pathlib import Path\nfrom studio.edit_log import append\n"
                    "for n in range(200): append(Path(sys.argv[1]), [sys.argv[2], n, 'x'*5000])" % (sys.path,))
            writers = [subprocess.Popen([sys.executable, "-I", "-B", "-c", code, str(log), who]) for who in "ab"]
            self.assertEqual([writer.wait(60) for writer in writers], [0, 0])
            found = [json.loads(line)[:2] for line in log.read_text().splitlines() if line]
        for who in "ab":
            self.assertEqual([n for name, n in found if name == who], list(range(200)))


class Previews(unittest.TestCase):
    """Real requests through the shared Studio loop, with its folders and receipts."""

    def setUp(self):
        from studio import agent, render
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        self.log = self.folder/"edits.jsonl"
        for change in (patch.dict(os.environ, ASHEN_EDIT_LOG=str(self.log)), patch.object(render, "TAKES", self.folder),
                       patch.object(agent, "TAKES", self.folder), patch.object(agent, "STORE", self.folder/"scenes")):
            change.start()
            self.addCleanup(change.stop)

    def request(self, edit=None, action="preview", script=None, **options):
        from studio.agent import run
        from studio.edit_log import logged
        from studio.headless import HeadlessStudio

        class Studio(HeadlessStudio):
            lighting = "raster"
        params = options if script else {"scene": SCENE, "patch": edit or {}, **options}
        return run(action, params, script, backend=logged(Studio(Painter, None)))

    def lines(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_off_by_default(self):
        logged = self.request()
        del os.environ["ASHEN_EDIT_LOG"]
        plain = self.request()
        self.assertEqual(set(logged)-set(plain), {"changed"})
        self.assertEqual(len(self.lines()), 1)

    def test_a_backend_without_a_log_is_left_alone(self):
        from studio.edit_log import logged
        backend = type("Backend", (), {})()
        backend.render = draw = object()
        with patch.dict(os.environ):
            del os.environ["ASHEN_EDIT_LOG"]
            self.assertIs(logged(backend), backend)
        self.assertIs(backend.render, draw)

    def test_an_edit_says_what_where_and_how_long(self):
        first, second, third = self.request(), self.request(MOVED), self.request(MOVED)
        self.assertIsNone(first["changed"])
        self.assertEqual(second["changed"], dict(
            since=first["take"], fields=["objects.orb.position"],
            picture=dict(mean=round(255*2*32*32/(1280*720), 4), max=255, share=round(2*32*32/(1280*720), 4),
                         box=[.05, .05, .175, .0944])))  # around the old and the new place
        self.assertEqual(third["changed"], dict(since=second["take"], fields=[],
                                                picture=dict(mean=0, max=0, share=0, box=None)))
        lines = self.lines()
        for line, reply in zip(lines, (first, second, third), strict=True):
            self.assertEqual({key: line[key] for key in ("take", "revision", "elapsed", "changed")},
                             {key: reply[key] for key in ("take", "revision", "elapsed", "changed")})
        self.assertEqual((lines[0]["kind"], lines[0]["at"], lines[0]["size"], lines[0]["device"]),
                         ("scene", 0, [1280, 720], "stand-in"))
        self.assertNotIn(str(self.folder), self.log.read_text())  # no local paths

    def test_options_count_as_a_change(self):
        self.request()
        self.assertEqual(self.request(samples=4)["changed"]["fields"], ["options.samples"])

    def test_only_the_same_moment_and_size_are_compared(self):
        first = self.request()
        self.assertIsNone(self.request(at=1)["changed"])
        self.assertIsNone(self.request(size="draft")["changed"])
        self.assertEqual(self.request()["changed"]["since"], first["take"])

    def test_a_python_shot_is_one_field(self):
        path = self.folder/"shot.py"
        text = "DURATION = 1\ndef build(s, t):\n    s.camera((0, -5, 2), (0, 0, .5), 45)\n    s.add('box', '#cc7722', (%d, 0, 0))\n"
        self.request()  # a scene is never compared with a shot
        path.write_text(text % 0)
        self.assertIsNone(self.request(script=path)["changed"])
        path.write_text(text % 1)
        changed = self.request(script=path)["changed"]
        self.assertEqual(changed["fields"], ["shot.py"])
        self.assertEqual(changed["picture"]["max"], 255)

    def test_long_lists_are_cut(self):
        from studio import edit_log
        self.request()
        with patch.object(edit_log, "NAMES", 1):
            changed = self.request({"duration": 3, "camera": {"fov": 50}})["changed"]
        self.assertEqual((changed["fields"], changed["more_fields"]), (["camera.fov"], 1))

    def test_foreign_lines_are_skipped(self):
        first = self.request()
        line = self.lines()[0]
        with self.log.open("a") as file:
            file.write("not json\n[]\n3\n" + json.dumps({**line, "take": "../elsewhere"}) + "\n")
            file.write(json.dumps({**line, "take": "shot-deleted"}) + "\n")
        self.assertEqual(self.request()["changed"]["since"], first["take"])

    def test_a_log_that_cannot_be_written_keeps_the_picture(self):
        os.environ["ASHEN_EDIT_LOG"] = str(self.folder/"missing"/"edits.jsonl")
        reply = self.request()
        self.assertTrue(Path(reply["file"]).is_file())
        self.assertIn("Not written", reply["edit_log"])
        self.assertNotIn("changed", reply)

    def test_a_line_that_did_not_fit_is_reported_and_harms_no_other(self):
        from studio import edit_log
        first, write = self.request(), os.write
        with patch.object(edit_log.os, "write", lambda target, data: write(target, data[:20])):
            short = self.request()
        self.assertIn("Not written: only 20 of", short["edit_log"])
        self.assertNotIn("changed", short)
        self.assertEqual(self.request()["changed"]["since"], first["take"])
        good = [json.loads(line) for line in self.log.read_text().splitlines() if line.endswith("}")]
        self.assertEqual(len(good), 2)

    def test_a_file_without_a_last_line_end(self):
        first = self.request()
        self.log.write_text(self.log.read_text().rstrip("\n"))
        self.assertEqual(self.request()["changed"]["since"], first["take"])
        self.assertEqual(len(self.lines()), 2)

    def test_a_damaged_take_stops_nothing(self):
        for name in ("preview.png", "receipt.json"):
            with self.subTest(damaged=name):
                old = self.request()
                (self.folder/old["take"]/name).write_bytes(b"damaged")
                second, third = self.request(), self.request()
                self.assertIsNone(second["changed"])
                # Only the kind of error. Its message can name folders, and damaged files.
                kind = {"preview.png": "UnidentifiedImageError", "receipt.json": "JSONDecodeError"}[name]
                self.assertEqual(second["not_compared"], {"take": old["take"], "error": kind})
                self.assertEqual(self.lines()[-2]["not_compared"], second["not_compared"])
                self.assertEqual(third["changed"]["since"], second["take"])
                self.assertNotIn("not_compared", third)

    def test_a_home_that_does_not_exist(self):
        os.environ["ASHEN_EDIT_LOG"] = "~nobody-has-this-name/edits.jsonl"
        reply = self.request()
        self.assertTrue(Path(reply["file"]).is_file())
        self.assertIn("Not written", reply["edit_log"])

    def test_a_pipe_does_not_wait(self):
        def late(*_):
            raise AssertionError("still waiting for the pipe")
        os.mkfifo(self.log)
        before = signal.signal(signal.SIGALRM, late)
        self.addCleanup(signal.signal, signal.SIGALRM, before)
        self.addCleanup(signal.alarm, 0)
        signal.alarm(20)
        self.assertIn("Not written", self.request()["edit_log"])  # nobody reads
        reader = os.open(self.log, os.O_RDONLY | os.O_NONBLOCK)
        self.addCleanup(os.close, reader)
        reply = self.request()
        self.assertEqual(json.loads(os.read(reader, 65536))["take"], reply["take"])

    def test_a_failed_preview_leaves_the_kind_of_error(self):
        first = self.request()
        error = RuntimeError(f"no memory in {self.folder}")
        with patch.object(Painter, "still", side_effect=error):
            with self.assertRaises(RuntimeError) as raised:
                self.request(MOVED)
            self.assertIs(raised.exception, error)
            os.environ["ASHEN_EDIT_LOG"] = str(self.folder/"missing"/"edits.jsonl")
            with self.assertRaises(RuntimeError) as raised, redirect_stderr(StringIO()) as said:
                self.request(MOVED)
            self.assertIs(raised.exception, error)
            self.assertEqual(said.getvalue(), "Edit log not written: FileNotFoundError\n")
        os.environ["ASHEN_EDIT_LOG"] = str(self.log)
        line = self.lines()[1]
        self.assertEqual({key: line[key] for key in ("error", "kind", "at", "size", "changed")},
                         dict(error="RuntimeError", kind="scene", at=0, size=self.lines()[0]["size"], changed=None))
        self.assertNotIn("take", line)
        self.assertNotIn(str(self.folder), self.log.read_text())
        self.assertEqual(self.request()["changed"]["since"], first["take"])

    def test_a_size_that_cannot_be_drawn_is_no_edit(self):
        """It is refused before anything is drawn."""
        from studio.schema import Problem
        with self.assertRaises(Problem):
            self.request(size="101x100")
        self.assertFalse(self.log.exists())
        self.assertEqual(self.request(size="100x100")["revision"], self.lines()[0]["revision"])
        self.assertEqual(self.lines()[0]["size"], [100, 100])

    def test_plans_boards_and_several_moments_are_not_logged(self):
        for reply in (self.request(dry_run=True), self.request(action="board"), self.request(at=[0, 1])):
            self.assertNotIn("changed", reply)
        self.assertFalse(self.log.exists())


class Launcher(unittest.TestCase):
    def test_agent_and_shot_use_the_log(self):
        import main
        for command in ("agent", "shot"):
            for name in ("", "edits.jsonl"):
                with self.subTest(command=command, log=name), patch.dict(os.environ, ASHEN_EDIT_LOG=name), \
                        patch.object(sys, "path", list(sys.path)), patch("studio.agent.main", return_value=0) as agent:
                    self.assertEqual(main.main([command, "file"]), 0)
                    draw = agent.call_args.kwargs["backend"].render
                    self.assertEqual(getattr(draw, "__module__", None) == "studio.edit_log", bool(name))


if __name__ == "__main__":
    unittest.main()
