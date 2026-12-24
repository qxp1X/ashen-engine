"""Checks for spoken lines. Run with ./run.sh test.

Small scripts stand in for Piper and eSpeak NG, so no test needs an engine, a voice or a network.
"""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for folder in ("mac", "linux/lib", "linux"):
    if str(ROOT / folder) not in sys.path:
        sys.path.insert(0, str(ROOT / folder))

import encode
from studio import agent, dialogue, sound, speech
from studio.schema import Problem

JOE, JIRKA = "en_US-joe-medium", "cs_CZ-jirka-medium"

# Answers like both engines: keeps its arguments and the text, then writes a tone at 22,050 Hz.
ENGINE = """#!{python}
import json, math, os, pathlib, struct, sys, time, wave
here, args = pathlib.Path(__file__), sys.argv[1:]
if args == ["--version"]:
    print({version!r})
    raise SystemExit
def after(*names):
    return next(args[i+1] for i, arg in enumerate(args) if arg in names)
text = pathlib.Path(after("--input-file", "-f") if "--input-file" in args else after("-f")).read_bytes()
with here.with_suffix(".log").open("a") as log:
    log.write(json.dumps(dict(args=args, text=text.decode("utf-8"))) + "\\n")
mode = os.environ.get("FAKE_ENGINE", "")
if mode == "fail":
    print("Traceback (most recent call last):\\nValueError: no such phoneme", file=sys.stderr)
    raise SystemExit(3)
if mode == "slow":
    time.sleep(20)
if mode != "nothing":
    level = 0 if mode == "silent" else 9000
    with wave.open(after("--output-file", "-w"), "wb") as out:
        out.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
        out.writeframes(b"".join(struct.pack("<h", int(level*math.sin(i*.06))) for i in range(22050)))
"""


def line(text="The morning fog lifts slowly.", **more):
    return dict(at=.2, duration=1, text=text, **more)


class Speech(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        (self.folder / "empty").mkdir()
        encode.ffmpeg()
        for change in (patch.dict(os.environ), patch.dict(speech.VOICES)):
            change.start()
            self.addCleanup(change.stop)
        for name in ("ASHEN_SPEECH", "ASHEN_PIPER", "ASHEN_ESPEAK", "FAKE_ENGINE"):
            os.environ.pop(name, None)
        os.environ["ASHEN_SPEECH_HOME"] = str(self.folder / "home")
        # The real programs of this machine stay out of the tests.
        which = speech.shutil.which
        names = {spec["program"] for spec in speech.ENGINES.values()}
        change = patch.object(speech.shutil, "which", lambda name: None if str(name) in names else which(name))
        change.start()
        self.addCleanup(change.stop)

    def engine(self, name):
        program = {"piper": "piper-tts", "espeak": "espeak-ng"}[name]
        path = self.folder / "home" / name / "bin" / program
        path.parent.mkdir(parents=True)
        version = {"piper": "piper 1.9.2", "espeak": "eSpeak NG text-to-speech: 1.52.0  Data at: /usr/lib"}[name]
        path.write_text(ENGINE.format(python=sys.executable, version=version))
        path.chmod(0o755)
        return path

    def voice(self, name):
        """Small files in place of a real voice, approved for this test only."""
        folder = self.folder / "home" / "voices"
        folder.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for key, end in (("sha256", ".onnx"), ("config", ".onnx.json")):
            data = f"{name}{end}".encode()
            (folder / (name + end)).write_bytes(data)
            hashes[key] = hashlib.sha256(data).hexdigest()
        speech.VOICES[name] = {**speech.VOICES[name], **hashes}

    def calls(self, path):
        log = path.with_suffix(".log")
        return [json.loads(row) for row in log.read_text().splitlines()] if log.exists() else []

    def problem(self, *lines, field="dialogue"):
        with self.assertRaises(Problem) as caught, redirect_stderr(io.StringIO()):
            speech.check(list(lines))
        self.assertEqual(caught.exception.path, field)
        return str(caught.exception)

    def command(self, *lines, **more):
        """Run the real command line and return its code and its JSON."""
        out, err = io.StringIO(), io.StringIO()
        mix = json.dumps(dict(dialogue=list(lines), **more))
        with patch.object(agent, "TAKES", self.folder), redirect_stdout(out), redirect_stderr(err):
            backend = SimpleNamespace(options={"quality": {"enum": ["standard"]}}, codecs=["h264"])
            code = agent.main(["sound", "2", "--mix", mix], backend=backend)
        return code, json.loads(out.getvalue()), err.getvalue()

    # Off

    def test_off_refuses_lines_and_leaves_other_sound_alone(self):
        self.engine("piper"), self.engine("espeak"), self.voice(JOE)
        for value in (None, "", "off", "OFF"):
            if value is not None:
                os.environ["ASHEN_SPEECH"] = value
            self.assertFalse(sound.capabilities()["dialogue"])
            message = self.problem(line())
            self.assertTrue(message.startswith("Use macOS with an installed speech voice"))
            self.assertIn("ASHEN_SPEECH=piper", message)
        plan = sound.plan({"soundtrack": "ambient"}, 2)
        self.assertEqual(plan, {"soundtrack": "ambient", "seconds": 2, "rate": 48000, "original": "none"})

    def test_an_unknown_setting_names_the_choices(self):
        os.environ["ASHEN_SPEECH"] = "piper2"
        self.assertEqual(self.problem(line()), "Set ASHEN_SPEECH to off, piper, espeak")
        self.assertFalse(speech.available())

    # Choosing a voice

    def test_languages_go_to_their_default_voice(self):
        cases = {("piper", "en"): JOE, ("piper", "cs"): "espeak-cs",
                 ("espeak", "en"): "espeak-en", ("espeak", "cs"): "espeak-cs"}
        for (mode, language), name in cases.items():
            self.assertEqual(speech.pick(line(language=language), mode, "x"), name)
        self.assertEqual(speech.pick(line(), "piper", "x"), JOE)
        self.assertNotIn(JIRKA, [name for voices in speech.DEFAULTS.values() for name in voices.values()])
        self.assertEqual(speech.pick(line(voice=JIRKA), "piper", "x"), JIRKA)

    def test_a_voice_must_fit_the_language_and_the_engine(self):
        os.environ["ASHEN_SPEECH"] = "piper"
        self.assertIn("speaks cs, not en", self.problem(line(voice=JIRKA, language="en"), field="dialogue.0.voice"))
        os.environ["ASHEN_SPEECH"] = "espeak"
        self.assertIn("ASHEN_SPEECH=piper", self.problem(line(), line(voice=JOE), field="dialogue.1.voice"))

    def test_other_languages_and_voices_are_refused(self):
        os.environ["ASHEN_SPEECH"] = "piper"
        for more, hint in ((dict(language="de"), "Choose en, cs"), (dict(voice="somebody"), JOE),
                           (dict(voice="../../voice.onnx"), JOE)):
            code, result, _ = self.command(line(**more))
            self.assertEqual((code, result["error"]), (1, "Problem"))
            self.assertIn(hint, result["message"])

    # Something is missing

    def test_missing_pieces_come_in_one_message_with_commands(self):
        os.environ["ASHEN_SPEECH"] = "piper"
        code, result, err = self.command(line(), line("Ráno.", language="cs"), line("Večer.", voice=JIRKA))
        self.assertEqual((code, result["path"], err), (1, "dialogue", result["message"] + "\n"))
        message = result["message"]
        self.assertLess(len(message), 3000)  # agent.failure cuts there
        for part in ("Piper was not found", "79 MB", "pypi.org", "piper-tts==1.9.2", "GPL-3.0-or-later",
                     "eSpeak NG was not found", "apt install espeak-ng", f"Voice {JOE} is missing. 63 MB",
                     "huggingface.co/rhasspy/piper-voices", "CC0", "MODEL_CARD", f"Voice {JIRKA} is missing",
                     "Hi-Fi TTS", "No published statement", str(self.folder / "home" / "voices")):
            self.assertIn(part, message)
        self.assertNotIn("Traceback", message)
        self.assertEqual(list(self.folder.glob("sound-*")), [])
        self.assertFalse((self.folder / "home").exists())

    def test_czech_without_espeak_mentions_the_other_voice(self):
        os.environ["ASHEN_SPEECH"] = "piper"
        self.engine("piper"), self.voice(JOE)
        message = self.problem(line(language="cs"))
        self.assertIn(JIRKA, message)
        self.assertIn("No published statement", message)
        self.assertNotIn("Piper was not found", message)

    def test_only_approved_files_are_used(self):
        os.environ["ASHEN_SPEECH"] = "piper"
        path = self.engine("piper")
        for end in (".onnx", ".onnx.json"):
            self.voice(JOE)
            self.assertTrue(speech.available())
            (self.folder / "home" / "voices" / (JOE + end)).write_bytes(b"another voice")
            self.assertIn("not the approved ones", self.problem(line()))
            self.assertFalse(speech.available())
            with self.assertRaises(Problem):
                speech.speak(line(), self.folder, None, "dialogue.0")
        self.assertEqual(self.calls(path), [])

    def test_a_voice_swapped_between_two_uses_is_refused(self):
        os.environ["ASHEN_SPEECH"] = "piper"
        path = self.engine("piper")
        for end in (".onnx", ".onnx.json"):
            self.voice(JOE)
            speech.check([line()])
            with tempfile.TemporaryDirectory() as folder:
                speech.speak(line(), Path(folder), None, "dialogue.0")
            file = self.folder / "home" / "voices" / (JOE + end)
            before = file.stat()
            file.write_bytes(file.read_bytes()[::-1])  # the same size, and below the same time
            os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
            spoken = len(self.calls(path))
            self.assertIn("not the approved ones", self.problem(line()))
            # The swap may also come right after that check.
            with patch.object(speech, "state", return_value="ready"), tempfile.TemporaryDirectory() as folder, \
                    self.assertRaisesRegex(Problem, "changed after the check"):
                speech.speak(line(), Path(folder), None, "dialogue.0")
            self.assertEqual(len(self.calls(path)), spoken)

    def test_the_engine_reads_a_private_copy(self):
        """What the engine opens is the copy that was checked, whatever happens to the voice folder."""
        os.environ["ASHEN_SPEECH"] = "piper"
        self.engine("piper"), self.voice(JOE)
        voices, seen, execute = self.folder / "home" / "voices", [], speech.execute

        def swap(engine, args, field):
            for end in (".onnx", ".onnx.json"):
                (voices / (JOE + end)).write_bytes(b"another voice")
            for option in ("--model", "--config"):
                file = Path(args[args.index(option)+1])
                seen.append((file.name, file.read_bytes(), file.stat().st_mode & 0o777))
            return execute(engine, args, field)
        with patch.object(speech, "execute", swap), tempfile.TemporaryDirectory() as folder:
            speech.speak(line(), Path(folder), None, "dialogue.0")
        self.assertEqual(seen, [(JOE + end, f"{JOE}{end}".encode(), 0o400) for end in (".onnx", ".onnx.json")])

    def test_the_list_holds_full_hashes_and_licences(self):
        for name, voice in speech.VOICES.items():
            self.assertTrue(voice["licence"])
            self.assertIn(voice["language"], ("en", "cs"))
            if voice["engine"] == "piper":
                for key in ("sha256", "config"):
                    self.assertRegex(voice[key], r"^[0-9a-f]{64}$")
                self.assertTrue(name.startswith(voice["folder"].split("/")[1]))

    # Speaking

    def test_a_line_becomes_sound_with_a_receipt(self):
        os.environ["ASHEN_SPEECH"] = "piper"
        piper, espeak = self.engine("piper"), self.engine("espeak")
        self.voice(JOE)
        self.assertTrue(sound.capabilities()["dialogue"])
        text = "-v $(touch x); `id` \"quoted\" & more"
        czech = "Příliš žluťoučký kůň úpěl ďábelské ódy."
        code, result, err = self.command(dict(line(text), at=0, duration=.9),
                                         dict(line(czech, language="cs"), at=1, duration=.9))
        self.assertEqual((code, err), (0, ""))
        with wave.open(result["file"]) as file:
            self.assertEqual((file.getframerate(), file.getnchannels(), file.getnframes()), (48000, 2, 96000))
            samples = np.frombuffer(file.readframes(96000), "<i2").reshape(-1, 2)
        self.assertGreater(np.abs(samples[:43000]).max(), 3000)
        self.assertEqual(np.abs(samples[43300:47900]).max(), 0)
        self.assertGreater(np.abs(samples[48100:91000]).max(), 3000)
        (first,), (second,) = self.calls(piper), self.calls(espeak)
        self.assertEqual(first["text"], text + "\n")
        self.assertNotIn(text, first["args"])
        model = Path(first["args"][first["args"].index("--model")+1])
        self.assertEqual(model.name, JOE + ".onnx")
        self.assertNotEqual(model.parent, self.folder / "home" / "voices")
        self.assertEqual(second["text"], czech + "\n")
        self.assertEqual(second["args"][:2], ["-v", "cs"])

        receipt = Path(result["receipt"]).read_text()
        spoken = json.loads(receipt)["sound"]["speech"]
        self.assertTrue(spoken["synthesized"])
        self.assertEqual([(v["voice"], v["lines"], v["engine"]) for v in spoken["voices"]],
                         [(JOE, [0], "piper"), ("espeak-cs", [1], "espeak")])
        self.assertEqual(spoken["voices"][0]["sha256"], speech.VOICES[JOE]["sha256"])
        self.assertEqual(spoken["voices"][0]["licence"], "CC0 (voice card)")
        self.assertEqual({e["engine"]: (e["version"], e["licence"]) for e in spoken["engines"]},
                         {"piper": ("1.9.2", "GPL-3.0-or-later"), "espeak": ("1.52.0", "GPL-3.0-or-later")})
        self.assertNotIn(str(self.folder), json.dumps(spoken))

    def test_jirka_speaks_only_by_name_and_with_its_notice(self):
        os.environ["ASHEN_SPEECH"] = "piper"
        path = self.engine("piper")
        self.voice(JIRKA)
        code, result, err = self.command(line("Dobré ráno.", voice=JIRKA))
        self.assertEqual(code, 0)
        self.assertIn("CC0", err)
        self.assertIn("No published statement by the speaker", err)
        self.assertIn("r and ř", err)
        (voice,) = result["sound"]["speech"]["voices"]
        self.assertEqual((voice["voice"], voice["language"]), (JIRKA, "cs"))
        self.assertIn("No published statement", voice["note"])
        self.assertEqual(len(self.calls(path)), 1)

    def test_a_plan_speaks_nothing(self):
        os.environ["ASHEN_SPEECH"] = "piper"
        path = self.engine("piper")
        self.voice(JOE)
        with redirect_stderr(io.StringIO()):
            plan = sound.create(self.folder, "sound", dict(seconds=2, dialogue=[line()], dry_run=True))
        self.assertEqual(plan["sound"]["speech"]["voices"][0]["voice"], JOE)
        self.assertEqual(self.calls(path), [])

    def test_engine_trouble_is_one_clear_line(self):
        os.environ["ASHEN_SPEECH"] = "espeak"
        self.engine("espeak")
        for mode, message in (("fail", "eSpeak NG stopped with code 3: ValueError: no such phoneme"),
                              ("slow", "eSpeak NG took longer than 1 seconds"),
                              ("nothing", "eSpeak NG wrote no sound"), ("silent", speech.SILENT)):
            os.environ["FAKE_ENGINE"] = mode
            with patch.object(speech, "LIMIT", 1):
                code, result, _ = self.command(line())
            self.assertEqual((code, result["path"], result["message"]), (1, "dialogue.0", message))

    def test_a_program_that_does_not_start_is_named(self):
        os.environ.update(ASHEN_SPEECH="espeak", ASHEN_ESPEAK=str(self.folder / "broken"))
        path = self.folder / "broken"
        path.write_text("#!/nowhere/python\n")
        path.chmod(0o755)
        self.assertIn("eSpeak NG did not start", self.problem(line()))
        os.environ["ASHEN_ESPEAK"] = str(self.folder / "gone")
        self.assertIn("eSpeak NG was not found", self.problem(line()))

    def test_folders_follow_xdg(self):
        del os.environ["ASHEN_SPEECH_HOME"]
        os.environ["XDG_CACHE_HOME"] = str(self.folder)
        self.assertEqual(speech.home(), self.folder / "ashen-engine" / "speech")
        os.environ["XDG_CACHE_HOME"] = "relative"
        self.assertEqual(speech.home(), Path.home() / ".cache" / "ashen-engine" / "speech")


class Mac(unittest.TestCase):
    """The shared modules with the Mac's own speech.py, and a recorder in place of `say`."""

    def setUp(self):
        folder = ROOT / "mac" / "studio"
        spec = importlib.util.spec_from_file_location("mac_studio", folder / "__init__.py",
                                                      submodule_search_locations=[str(folder)])
        package = importlib.util.module_from_spec(spec)
        self.addCleanup(lambda: [sys.modules.pop(name) for name in list(sys.modules)
                                 if name.partition(".")[0] == "mac_studio"])
        sys.modules["mac_studio"] = package
        spec.loader.exec_module(package)
        self.sound = importlib.import_module("mac_studio.sound")
        self.speech = importlib.import_module("mac_studio.speech")
        self.dialogue = importlib.import_module("mac_studio.dialogue")
        encode.ffmpeg()

    def test_the_mac_calls_say_as_before(self):
        self.assertEqual(Path(self.speech.__file__), ROOT / "mac" / "studio" / "speech.py")
        seen, real = [], subprocess.run

        def run(args, **options):
            seen.append((args, options))
            if args[0] != "/usr/bin/say":
                return real(args, **options)
            with wave.open(args[2], "wb") as out:  # FFmpeg looks at the content, not at .aiff
                out.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
                out.writeframes((9000*np.sin(np.arange(22050)*.06)).astype("<i2").tobytes())
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

        spoken = "Meet me at the lake."
        with patch.object(self.dialogue.subprocess, "run", run):
            samples = self.dialogue.spoken(dict(at=0, duration=1, text=spoken), encode.ffmpeg(), "dialogue.0")
        self.assertEqual(samples.shape, (48000,))
        args, options = seen[0]
        self.assertEqual(args[:2] + args[3:], ["/usr/bin/say", "-o", "-f", "-"])
        self.assertEqual(Path(args[2]).name, "line.aiff")
        self.assertEqual(options, dict(input=spoken.encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=35))
        self.assertEqual(sum(args[0] == "/usr/bin/say" for args, _ in seen), 1)

    def test_the_mac_keeps_its_fields_messages_and_plan(self):
        self.assertEqual(set(self.sound.LINE["properties"]), {"at", "duration", "gain", "text"})
        self.assertEqual(self.sound.OPTIONS["dialogue"]["description"],
                         "Plain text phrases. Each needs at, duration and text. Uses the installed macOS voice and FFmpeg.")
        wanted = {"dialogue": [line()]}
        asked = []

        def access(value):
            return lambda path, how: asked.append((path, how)) or value
        with patch.object(self.speech.os, "access", access(True)):
            self.assertTrue(self.sound.capabilities()["dialogue"])
            plan = self.sound.plan(wanted, 2)
        self.assertEqual(list(plan), ["dialogue", "soundtrack", "seconds", "rate", "original"])
        with patch.object(self.speech.os, "access", access(False)):
            self.assertFalse(self.sound.capabilities()["dialogue"])
            with self.assertRaises(ValueError) as caught:
                self.sound.plan(wanted, 2)
        self.assertEqual((caught.exception.path, str(caught.exception)),
                         ("dialogue", "Use macOS with an installed speech voice"))
        self.assertEqual({call for call in asked if "say" in str(call[0])}, {("/usr/bin/say", os.X_OK)})


if __name__ == "__main__":
    unittest.main()
