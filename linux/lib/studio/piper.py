"""Two more voices for spoken lines on Linux: Piper, for whoever installs it.

A line whose `voice` is en_US-joe-medium or cs_CZ-jirka-medium is read by Piper. ASHEN_SPEECH=piper lets it read the
lines that name no voice too, in English. Everything else stays with eSpeak NG, as dialogue.py has it.

Piper is a separate GPL-3.0-or-later program. Nothing here imports, ships or downloads it, or its voices: if something
is missing, the message has the commands. Only the voices listed below can speak, and a voice file must have the listed
SHA-256. None of them may imitate a person, so there is no way to clone a voice or to pass in a file of your own.

Added 2026-12-28 by qxp1X, unofficial Linux work.
"""
from functools import cache
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess

PROGRAM, TESTED, LICENCE = "piper-tts", "1.9.2", "GPL-3.0-or-later"
LIMIT = 60  # seconds for one line, with the time Piper takes to load its voice

SOURCE = "huggingface.co/rhasspy/piper-voices"
REVISION = "97f2183611472245675bc257b5849a85ad0e853e"
VOICES = {
    "en_US-joe-medium": dict(
        language="en", folder="en/en_US/joe/medium", size=63221984,
        sha256="abf4b998e34045cbd00eaf050de2de620f81ded6eb8b85a24b022a1c2b3f08d2",
        config="9b91a652090ffa8a49e36569afa9acc8ead2b3a22a950e8e6ca11914f3e85d56",
        licence="CC0 (voice card)"),
    "cs_CZ-jirka-medium": dict(
        language="cs", folder="cs/cs_CZ/jirka/medium", size=63221984,
        sha256="9bc0b76bb8f26e1d542bf7ed2ce8a6c764605a5f6edcc7663bd637d0b684c5d9",
        config="0f3e02a631b1c17b4d6bb2fda7f113d5d52788c6494884f4e376b4b6f50cea1e",
        licence="CC0 (voice card)",
        credit="Fine-tuned from a voice trained on the Hi-Fi TTS dataset, NVIDIA, CC BY 4.0",
        note="The voice card and the maintainer of Piper call the recordings CC0. No published statement by the "
             "speaker was found. Weak r and ř have been reported."),
}
JOE, JIRKA = VOICES


class Trouble(RuntimeError):
    """Why Piper did not read a line, in words for the person."""


def reads(name, language="en"):
    """The voice of Piper that a line means, or None when the line is for eSpeak NG. `name` is None if it names none."""
    if name is None:
        return JOE if language == "en" and os.environ.get("ASHEN_SPEECH", "").strip().lower() == "piper" else None
    return next((voice for voice in VOICES if voice.casefold() == name.casefold()), None)


def home():
    """Where the commands below put engines and voices, outside the checkout."""
    if os.environ.get("ASHEN_SPEECH_HOME"):
        return Path(os.environ["ASHEN_SPEECH_HOME"]).expanduser().resolve()
    cached = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
    return (cached if cached.is_absolute() else Path.home()/".cache")/"ashen-engine"/"speech"


def program():
    """The executable, or None. Piper's own name is taken by a mouse tool, so ask for piper-tts."""
    if os.environ.get("ASHEN_PIPER"):
        return shutil.which(Path(os.environ["ASHEN_PIPER"]).expanduser())
    return shutil.which(home()/"piper"/"bin"/PROGRAM) or shutil.which(PROGRAM)


def files(name):
    """Voice file and settings file, each with the hash it must have."""
    path = home()/"voices"/f"{name}.onnx"
    return {path: VOICES[name]["sha256"], path.with_name(path.name+".json"): VOICES[name]["config"]}


@cache
def digest(path, *stamp):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def state(name):
    """ready, missing or wrong."""
    for path, expected in files(name).items():
        if not path.is_file():
            return "missing"
        info = path.stat()
        # st_ctime moves with every change, also when someone puts the old time of the file back.
        if digest(path, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != expected:
            return "wrong"
    return "ready"


def approved(name, folder):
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
            raise Trouble(f"Voice {name} could not be copied: {exc.strerror or 'not a plain file'}") from None
        if found != expected:
            raise Trouble(f"The files of voice {name} changed after the check, so they were not used")
        copies.append(copy)
    return copies


def install():
    """What to run for Piper itself, and what it costs."""
    folder = home()/"piper"
    return (f"Piper was not found. Ashen runs it as a separate program. Licence {LICENCE}. About 79 MB from pypi.org, 180 MB installed:\n"
            f"  uv venv --python 3.13 {shlex.quote(str(folder))}\n"
            f"  uv pip install --python {shlex.quote(str(folder/'bin'/'python'))} piper-tts=={TESTED}")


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


def missing(name):
    """What to do before this voice can speak, or nothing."""
    found = state(name)
    return "\n".join([*([] if program() else [install()]), *([] if found == "ready" else [fetch(name, found)])])


def speak(text, name, folder):
    """Speak a line into folder and give the path of a mono WAV at Piper's own rate."""
    if wrong := missing(name):
        raise Trouble(wrong)
    said, wav = folder/"line.txt", folder/"line.wav"
    said.write_text(text+"\n", encoding="utf-8")
    model, config = approved(name, folder)
    # Without noise the same line gives the same sound every time.
    args = [program(), "--model", model, "--config", config, "--input-file", said, "--output-file", wav, "--noise-scale", 0, "--noise-w-scale", 0]
    try:
        done = subprocess.run([str(arg) for arg in args], stdin=subprocess.DEVNULL, capture_output=True, timeout=LIMIT)
    except subprocess.TimeoutExpired:
        raise Trouble(f"Piper took longer than {LIMIT} seconds") from None
    except OSError as exc:
        raise Trouble(f"Piper did not start: {exc.strerror}") from None
    if done.returncode:
        lines = done.stderr.decode(errors="replace").strip().splitlines() or ["no reason given"]
        raise Trouble(f"Piper stopped with code {done.returncode}: {lines[-1][:300]}")
    if not wav.is_file():
        raise Trouble("Piper wrote no sound")
    return wav
