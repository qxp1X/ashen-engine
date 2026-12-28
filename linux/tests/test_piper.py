"""Lines that Piper reads. A small script stands in for it, so no test needs Piper, a voice or a network."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from studio import dialogue, piper, sound
from studio.schema import Problem

JOE, JIRKA = "en_US-joe-medium", "cs_CZ-jirka-medium"

# Answers like Piper: keeps its arguments, the text and the two files of its voice, then writes a tone at 22,050 Hz.
ENGINE = """#!{python}
import json, math, os, pathlib, struct, sys, time, wave
args = sys.argv[1:]
after = lambda name: pathlib.Path(args[args.index(name)+1])
with pathlib.Path(__file__).with_suffix(".log").open("a") as log:
    log.write(json.dumps(dict(args=args, text=after("--input-file").read_bytes().decode(),
                              voice=[[after(o).name, after(o).read_text(), after(o).stat().st_mode & 0o777] for o in ("--model", "--config")])) + "\\n")
mode = os.environ.get("FAKE_ENGINE", "")
if mode == "fail":
    print("Traceback (most recent call last):\\nValueError: no such phoneme", file=sys.stderr)
    raise SystemExit(3)
if mode == "slow":
    time.sleep(20)
if mode != "nothing":
    level = 0 if mode == "silent" else 9000
    with wave.open(str(after("--output-file")), "wb") as out:
        out.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
        out.writeframes(b"".join(struct.pack("<h", int(level*math.sin(i*.06))) for i in range(22050)))
"""


def line(text="The morning fog lifts slowly.", **more):
    return dict(at=.2, duration=1, text=text, **more)


class Piper(unittest.TestCase):
    """On a computer with Piper and without eSpeak NG, unless a test says otherwise."""

    def setUp(self):
        import encode
        encode.ffmpeg()
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        self.home = self.folder/"it's here"
        self.voices = self.home/"voices"
        self.program = self.home/"piper"/"bin"/"piper-tts"
        for change in (patch.dict(os.environ), patch.dict(piper.VOICES), patch.object(dialogue, "ESPEAK", None), patch.object(sound, "SAY", sys.executable)):
            change.start()
            self.addCleanup(change.stop)
        for name in ("ASHEN_SPEECH", "ASHEN_PIPER", "FAKE_ENGINE"):
            os.environ.pop(name, None)
        os.environ.update(ASHEN_SPEECH_HOME=str(self.home), PATH="/usr/bin:/bin:"+str(encode.BIN))

    def install(self, *names):
        self.program.parent.mkdir(parents=True)
        self.program.write_text(ENGINE.format(python=sys.executable))
        self.program.chmod(0o755)
        for name in names: self.voice(name)

    def voice(self, name):
        """Small files in place of a real voice, approved for this test only."""
        self.voices.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for key, end in (("sha256", ".onnx"), ("config", ".onnx.json")):
            (self.voices/(name+end)).write_text(name+end)
            hashes[key] = hashlib.sha256((name+end).encode()).hexdigest()
        piper.VOICES[name] = {**piper.VOICES[name], **hashes}

    def calls(self):
        log = self.program.with_suffix(".log")
        return [json.loads(row) for row in log.read_text().splitlines()] if log.exists() else []

    def heard(self, *lines):
        return np.concatenate(list(sound.mixed(sound.plan({"dialogue": list(lines)}, 2.))))

    def problem(self, *lines, field="dialogue.0.voice"):
        with self.assertRaises(Problem) as caught:
            self.heard(*lines)
        self.assertEqual(caught.exception.path, field)
        return str(caught.exception)

    def test_who_reads_a_line(self):
        for setting, plain in ((None, None), ("", None), ("espeak", None), (" Piper ", JOE)):
            with self.subTest(setting), patch.dict(os.environ, {} if setting is None else {"ASHEN_SPEECH": setting}):
                self.assertEqual([piper.reads(name) for name in (None, "en-us", "cs", JIRKA, JOE.upper())], [plain, None, None, JIRKA, JOE])

    def test_a_line_becomes_sound(self):
        self.install(JOE, JIRKA)
        text = "-v $(touch x); `id` \"quoted\" & more"
        audio = self.heard(line(text, voice=JOE), dict(line("Příliš žluťoučký kůň.", voice=JIRKA), at=1.3, duration=.6))
        self.assertGreater(np.abs(audio[10000:57000]).max(), .1)
        self.assertGreater(np.abs(audio[63000:90000]).max(), .1)
        self.assertLess(np.abs(audio[:9000]).max(), .002)
        first, second = self.calls()
        self.assertEqual((first["text"], second["text"]), (text+"\n", "Příliš žluťoučký kůň.\n"))
        self.assertNotIn(text, first["args"])
        # What it opens is a private copy of what was checked.
        self.assertEqual(first["voice"], [[JOE+end, JOE+end, 0o400] for end in (".onnx", ".onnx.json")])
        self.assertFalse([a for a in first["args"] if a.startswith(str(self.voices))])

    def test_it_reads_lines_without_a_voice_when_asked(self):
        self.install(JOE)
        self.assertIn("espeak-ng", self.problem(line()))
        self.assertEqual(self.calls(), [])
        os.environ["ASHEN_SPEECH"] = "piper"
        self.heard(line())
        self.assertEqual(len(self.calls()), 1)

    def test_what_is_missing_comes_with_the_commands(self):
        message = self.problem(line(voice=JIRKA))
        self.assertLess(len(message), 3000)                          # agent.failure cuts there
        for part in ("Piper was not found", "79 MB", "pypi.org", "piper-tts==1.9.2", "GPL-3.0-or-later", f"Voice {JIRKA} is missing. 63 MB",
                     "huggingface.co/rhasspy/piper-voices", "CC0", "Hi-Fi TTS", "No published statement", "MODEL_CARD"):
            self.assertIn(part, message)
        self.assertFalse(self.home.exists())
        # A shell puts the files where they are looked for, whatever the folder is called.
        ran = [row.replace("curl -fL --create-dirs -o", "echo") for row in message.splitlines() if "curl" in row]
        told = subprocess.run(["sh", "-c", "\n".join(ran)], capture_output=True, text=True, check=True).stdout
        for path in piper.files(JIRKA): self.assertIn(f"{path} https://", told)

    def test_only_approved_files_are_used(self):
        self.install()
        for end in (".onnx", ".onnx.json"):
            self.voice(JOE)
            self.heard(line(voice=JOE))
            file, spoken = self.voices/(JOE+end), len(self.calls())
            before = file.stat()
            file.write_text(file.read_text()[::-1])                  # as long as before, and below as old
            os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertIn("not the approved ones", self.problem(line(voice=JOE)))
            with patch.object(piper, "state", return_value="ready"):    # the change may also come right after that look
                self.assertIn("changed after the check", self.problem(line(voice=JOE), field="dialogue.0"))
            self.assertEqual(len(self.calls()), spoken)

    def test_trouble_is_one_clear_line(self):
        self.install(JOE)
        for mode, message in (("fail", "Piper stopped with code 3: ValueError: no such phoneme"), ("slow", "Piper took longer than 1 seconds"), ("nothing", "Piper wrote no sound")):
            with self.subTest(mode), patch.dict(os.environ, FAKE_ENGINE=mode), patch.object(piper, "LIMIT", 1):
                self.assertEqual(self.problem(line(voice=JOE), field="dialogue.0"), message)
        with patch.dict(os.environ, FAKE_ENGINE="silent"):
            self.assertIn("silence", self.problem(line(voice=JOE), field="dialogue.0"))
        self.program.write_text("#!/nowhere/python\n")
        self.assertIn("Piper did not start", self.problem(line(voice=JOE), field="dialogue.0"))
        os.environ["ASHEN_PIPER"] = str(self.folder/"gone")
        self.assertIn("Piper was not found", self.problem(line(voice=JOE)))

    def test_a_computer_with_piper_alone_offers_dialogue(self):
        """The programs are looked for when the engine starts."""
        self.install(JOE)
        code = f"import sys; sys.path[:] = {sys.path!r}; from studio import sound, dialogue; print(sound.capabilities()['dialogue'], dialogue.ESPEAK)"
        path = self.folder/"bin"
        path.mkdir()
        for home, able in ((self.home, "True"), (self.folder/"none", "False")):
            told = subprocess.run([sys.executable, "-I", "-B", "-c", code], env={**os.environ, "PATH": str(path), "ASHEN_SPEECH_HOME": str(home)},
                                  capture_output=True, text=True, timeout=60)
            self.assertEqual(told.stdout.split(), [able, "None"], told.stderr[-500:])

    def test_the_list_holds_full_hashes_and_licences(self):
        for name, voice in piper.VOICES.items():
            self.assertTrue(voice["licence"])
            self.assertRegex(voice["sha256"]+voice["config"], r"^[0-9a-f]{128}$")
            self.assertTrue(name.startswith(voice["folder"].split("/")[1]))


if __name__ == "__main__":
    unittest.main()
