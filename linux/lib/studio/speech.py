"""The voice behind spoken lines on Linux: Piper or eSpeak NG, off unless asked for.

Added 2026-12-23 by qxp1X, unofficial Linux work. It takes the place of mac/studio/speech.py.

ASHEN_SPEECH=piper or espeak turns speech on. Both engines are separate GPL-3.0-or-later
programs. Nothing here imports, ships or downloads them, or their voices: if something is
missing, the message has the commands. Only the voices listed below can speak, and a voice file
must have the listed SHA-256. None of them may imitate a person, so there is no way to clone a
voice or to pass in a file of your own.
"""
from functools import cache
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from .schema import Problem, choice

MODES = "off", "piper", "espeak"
LIMIT = 60  # seconds for one line, with the time Piper takes to load its voice

ENGINES = {
    "piper": dict(name="Piper", program="piper-tts", setting="ASHEN_PIPER", licence="GPL-3.0-or-later",
                  tested="1.9.2"),
    "espeak": dict(name="eSpeak NG", program="espeak-ng", setting="ASHEN_ESPEAK", licence="GPL-3.0-or-later"),
}

SOURCE = "huggingface.co/rhasspy/piper-voices"
REVISION = "97f2183611472245675bc257b5849a85ad0e853e"
VOICES = {
    "en_US-joe-medium": dict(
        engine="piper", language="en", folder="en/en_US/joe/medium", size=63221984,
        sha256="abf4b998e34045cbd00eaf050de2de620f81ded6eb8b85a24b022a1c2b3f08d2",
        config="9b91a652090ffa8a49e36569afa9acc8ead2b3a22a950e8e6ca11914f3e85d56",
        licence="CC0 (voice card)"),
    "cs_CZ-jirka-medium": dict(
        engine="piper", language="cs", folder="cs/cs_CZ/jirka/medium", size=63221984,
        sha256="9bc0b76bb8f26e1d542bf7ed2ce8a6c764605a5f6edcc7663bd637d0b684c5d9",
        config="0f3e02a631b1c17b4d6bb2fda7f113d5d52788c6494884f4e376b4b6f50cea1e",
        licence="CC0 (voice card)",
        credit="Fine-tuned from a voice trained on the Hi-Fi TTS dataset, NVIDIA, CC BY 4.0",
        note="The voice card and the maintainer of Piper call the recordings CC0. No published statement by the "
             "speaker was found. Weak r and ř have been reported."),
    "espeak-en": dict(engine="espeak", language="en", code="en-us", licence="No recorded voice, built from rules"),
    "espeak-cs": dict(engine="espeak", language="cs", code="cs", licence="No recorded voice, built from rules"),
}
# The voice of a line that names none. Jirka speaks only when a line asks for it by name.
DEFAULTS = {"piper": {"en": "en_US-joe-medium", "cs": "espeak-cs"},
            "espeak": {"en": "espeak-en", "cs": "espeak-cs"}}

FIELDS = {
    "language": {**choice("en", "cs"), "description": "Language of the text. Default en, or that of the voice."},
    "voice": {**choice(*VOICES), "description": "Default: the ASHEN_SPEECH engine's voice for the language."},
}
DESCRIPTION = ("Plain text phrases. Each needs at, duration and text. Uses Piper or eSpeak NG, installed separately "
               "and turned on with ASHEN_SPEECH, and FFmpeg.")
FAILED = "Check the installed FFmpeg"
SILENT = "The speech engine returned silence. Check the text and its language."


def mode():
    value = os.environ.get("ASHEN_SPEECH", "").strip().lower() or "off"
    if value not in MODES:
        raise Problem("dialogue", "Set ASHEN_SPEECH to " + ", ".join(MODES))
    return value


def home():
    """Where the commands below put engines and voices, outside the checkout."""
    if os.environ.get("ASHEN_SPEECH_HOME"):
        return Path(os.environ["ASHEN_SPEECH_HOME"]).expanduser().resolve()
    cached = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
    return (cached if cached.is_absolute() else Path.home()/".cache")/"ashen-engine"/"speech"


def program(engine):
    """The engine's executable, or None. Piper's own name is taken by a mouse tool, so ask for piper-tts."""
    spec = ENGINES[engine]
    if os.environ.get(spec["setting"]):
        return shutil.which(Path(os.environ[spec["setting"]]).expanduser())
    return shutil.which(home()/engine/"bin"/spec["program"]) or shutil.which(spec["program"])


def files(name):
    """Voice file and settings file, each with the hash it must have."""
    path = home()/"voices"/f"{name}.onnx"
    return {path: VOICES[name]["sha256"], path.with_name(path.name+".json"): VOICES[name]["config"]}


@cache
def digest(path, *stamp):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def state(name):
    """ready, missing or wrong. The engine's own voices need no files."""
    if VOICES[name]["engine"] != "piper":
        return "ready"
    for path, expected in files(name).items():
        if not path.is_file():
            return "missing"
        info = path.stat()
        # st_ctime moves with every change, also when someone puts the old time of the file back.
        if digest(path, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != expected:
            return "wrong"
    return "ready"


def approved(name, folder, field):
    """Copy a voice into folder, which is private, and return the copies if they are the listed files.

    The engine reads these, so nothing can change between this check and its start.
    """
    copies = []
    for path, expected in files(name).items():
        copy = folder/path.name
        try:
            shutil.copyfile(path, copy)
            copy.chmod(0o400)
            with copy.open("rb") as file:
                found = hashlib.file_digest(file, "sha256").hexdigest()
        except OSError as exc:
            raise Problem(field, f"Voice {name} could not be copied: {exc.strerror or 'not a plain file'}") from None
        if found != expected:
            raise Problem(field, f"The files of voice {name} changed after the check, so they were not used")
        copies.append(copy)
    return copies


def install(engine):
    """What to run for a missing engine, and what it costs."""
    spec = ENGINES[engine]
    intro = f"{spec['name']} was not found. Ashen runs it as a separate program. Licence {spec['licence']}."
    if engine == "espeak":
        return (f"{intro} About 12 MB from your distribution:\n"
                "  sudo apt install espeak-ng    # Debian, Ubuntu\n"
                "  sudo dnf install espeak-ng    # Fedora")
    folder = home()/engine
    return (f"{intro} About 79 MB from pypi.org, 180 MB installed:\n"
            f"  uv venv --python 3.13 {shlex.quote(str(folder))}\n"
            f"  uv pip install --python {shlex.quote(str(folder/'bin'/'python'))} piper-tts=={spec['tested']}")


def fetch(name, found):
    """What to run for a missing or unapproved voice, its size, source and licence."""
    voice = VOICES[name]
    lead = (f"Voice {name} is missing." if found == "missing" else
            f"The files of voice {name} are not the approved ones, so they were not used. Replace them.")
    facts = " ".join(f"{text.rstrip('.')}." for text in (f"Licence {voice['licence']}", voice.get("credit"),
                                                        voice.get("note")) if text)
    base = f"https://{SOURCE}/resolve/{REVISION}/{voice['folder']}"
    folder = home()/"voices"
    commands = [f"  curl -fL --create-dirs -o {shlex.quote(str(folder/(name+'.'+end)))} {base}/{remote}"
                for end, remote in (("onnx", f"{name}.onnx"), ("onnx.json", f"{name}.onnx.json"),
                                    ("MODEL_CARD", "MODEL_CARD"))]
    return f"{lead} {voice['size']/1e6:.0f} MB from {SOURCE}. {facts}\n" + "\n".join(commands)


def pick(line, chosen, field):
    """The voice of one line."""
    name = line.get("voice")
    if name is None:
        return DEFAULTS[chosen][line.get("language", "en")]
    voice = VOICES[name]
    if line.get("language", voice["language"]) != voice["language"]:
        raise Problem(f"{field}.voice", f"{name} speaks {voice['language']}, not {line['language']}")
    if chosen == "espeak" and voice["engine"] == "piper":
        raise Problem(f"{field}.voice", f"Set ASHEN_SPEECH=piper to use {name}")
    return name


def available():
    """True if at least one language can be spoken without naming a voice."""
    try:
        return any(program(VOICES[name]["engine"]) and state(name) == "ready"
                   for name in DEFAULTS.get(mode(), {}).values())
    except (OSError, Problem):
        return False


def version(engine, path):
    """Ask the engine, which also shows that it starts."""
    text = execute(engine, [path, "--version"], "dialogue").stdout.decode(errors="replace")
    found = re.search(r"\d+(?:\.\d+)+", text)
    return found[0] if found else "unknown"


def check(lines):
    """Stop before any work if the lines cannot be spoken. Return what the receipt adds."""
    chosen = mode()
    if chosen == "off":
        raise Problem("dialogue", "Use macOS with an installed speech voice. On Linux, ASHEN_SPEECH=espeak or "
                                  "ASHEN_SPEECH=piper turns on local speech.")
    used = {}
    for i, line in enumerate(lines):
        used.setdefault(pick(line, chosen, f"dialogue.{i}"), []).append(i)
    engines = {engine: program(engine) for engine in dict.fromkeys(VOICES[name]["engine"] for name in used)}
    missing = [install(engine) for engine, path in engines.items() if not path]
    if chosen == "piper" and "espeak-cs" in used and not engines["espeak"]:
        missing.append("Czech uses eSpeak NG unless a line names another voice, such as "
                       "\"voice\":\"cs_CZ-jirka-medium\" for Piper. " + VOICES["cs_CZ-jirka-medium"]["note"])
    states = {name: state(name) for name in used}
    missing += [fetch(name, found) for name, found in states.items() if found != "ready"]
    if missing:
        message = "\n".join(missing)
        print(message, file=sys.stderr, flush=True)  # with real line breaks, to copy the commands
        raise Problem("dialogue", message)
    voices = []
    for name, numbers in used.items():
        voice = VOICES[name]
        if "note" in voice:
            print(f"{name}: {voice['note']}", file=sys.stderr, flush=True)
        voices.append(dict(voice=name, lines=numbers,
                           **{key: voice[key] for key in ("engine", "language", "licence", "credit", "note", "sha256")
                              if key in voice}))
        if voice["engine"] == "piper":
            voices[-1]["source"] = f"{SOURCE}@{REVISION[:12]}"
    return {"speech": dict(synthesized=True, voices=voices, engines=[
        dict(engine=engine, version=version(engine, path), licence=ENGINES[engine]["licence"])
        for engine, path in engines.items()])}


def execute(engine, args, field):
    """Run an engine from a list of arguments, never through a shell."""
    name = ENGINES[engine]["name"]
    try:
        result = subprocess.run([str(arg) for arg in args], stdin=subprocess.DEVNULL, capture_output=True,
                                timeout=LIMIT)
    except subprocess.TimeoutExpired:
        raise Problem(field, f"{name} took longer than {LIMIT} seconds") from None
    except OSError as exc:
        raise Problem(field, f"{name} did not start: {exc.strerror}") from None
    if result.returncode:
        said = result.stderr.decode(errors="replace").strip().splitlines() or ["no reason given"]
        raise Problem(field, f"{name} stopped with code {result.returncode}: {said[-1][:300]}")
    return result


def speak(line, folder, run, field):
    """Speak one line into folder and return the path of a mono WAV at the engine's own rate."""
    name = pick(line, mode(), field)
    voice = VOICES[name]
    path = program(voice["engine"])
    if not path or state(name) != "ready":
        raise Problem(field, f"{name} is no longer installed")
    text, wav = folder/"line.txt", folder/"line.wav"
    text.write_text(line["text"]+"\n", encoding="utf-8")
    if voice["engine"] == "piper":
        model, config = approved(name, folder, field)
        # Without noise the same line gives the same sound every time.
        execute("piper", [path, "--model", model, "--config", config, "--input-file", text, "--output-file", wav,
                          "--noise-scale", 0, "--noise-w-scale", 0], field)
    else:
        execute("espeak", [path, "-v", voice["code"], "-b", 1, "-f", text, "-w", wav], field)
    if not wav.is_file():
        raise Problem(field, f"{ENGINES[voice['engine']]['name']} wrote no sound")
    return str(wav)
