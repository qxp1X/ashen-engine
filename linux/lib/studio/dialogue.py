"""Spoken lines on Linux: the Mac's dialogue, room and ducking code, reading each line with eSpeak NG instead of `say`.

eSpeak NG is an optional system program, like FriBidi for titles: `sudo apt install espeak-ng` on Debian or Ubuntu,
`sudo dnf install espeak-ng` on Fedora. Without it `sound.dialogue` stays false and a line asks for it. A line's `voice`
takes what `espeak-ng --voices` lists: a language such as en-us, its name such as English (America), or a variant
such as Alex, which reads in English. MBROLA voices need data that eSpeak NG does not carry, so they are left out.
piper.py has two voices more, for whoever installs Piper.

An English voice reads Czech without a word, and nobody understands it. So a line that is not plain English needs its
`language`, or a voice of another language. Which one it is cannot be told for sure from a short line.

Modified 2026-12-28 by qxp1X, unofficial Linux work: Piper, the language of a line, and voices in the receipt.
"""
from difflib import get_close_matches
from functools import cache
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess

from . import piper
from .schema import Problem

_MAC = Path(__file__).resolve().parents[3] / "mac" / "studio" / "dialogue.py"
_spec = importlib.util.spec_from_file_location("studio.mac_dialogue", _MAC)
_mac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mac)

ESPEAK = shutil.which("espeak-ng")
SAY = ESPEAK or piper.program() or "/usr/bin/espeak-ng"            # whatever can read a line here. Without any there is no dialogue
ROOMS, RATE = _mac.ROOMS, _mac.RATE
LANGUAGES = ("en", "cs")
# Words with accents that English took over, and common Czech words without any that English does not have.
LOANS = frozenset("café cafés cliché clichés déjà décor fiancé fiancée façade naïve résumé touché".split())
CZECH = frozenset("ahoj ano bude budeme budu byl byla bylo byt ctyri dnes dobrou doma jak jako je jeho jej jsem jsi jsme jsou jste kde kdo kdy kdyby kniha kolik ktera ktere ktery mne moje na nad ne nebo nebyl neni nic podle pojd pojdme pozor prosim protoze sejdeme se tady takhle tento toho tohle tomu tvoje uvidime vsechno zde ze".split())
CHECK = "Check that espeak-ng reads this voice: espeak-ng --voices lists them"
MISSING = "Install espeak-ng for spoken lines, such as sudo apt install espeak-ng"
if piper.reads(None):
    MISSING = piper.missing(piper.reads(None)) or MISSING


@cache
def voices():
    """Every voice by the names a person would type, as what espeak-ng takes after -v."""
    out = {}
    if not ESPEAK:
        return out
    for arg, variant in (("--voices", False), ("--voices=variant", True)):
        told = subprocess.run([ESPEAK, arg], capture_output=True, text=True, timeout=35).stdout.splitlines()[1:]
        for row in told:
            cols = row.split(None, 4)
            if len(cols) < 5 or cols[4].startswith("mb/"):
                continue
            # A file name may hold a space, as "Mr serious" does. Other languages follow it in brackets.
            language, name, file = cols[1], cols[3].replace("_", " "), re.split(r"\s{2,}|\s+\(", cols[4].rstrip())[0]
            if variant:
                out.setdefault(name.casefold(), "en+" + file.removeprefix("!v/"))
            else:
                # Two voices can share a language, such as yue. The second is only reached by its file.
                out.setdefault(name.casefold(), file if language.casefold() in out else language)
                out.setdefault(language.casefold(), language)
    return out


def voiced(name, field):
    """The voice of that name. eSpeak NG would read the line in another one without a word."""
    if ours := piper.reads(name):
        if wrong := piper.missing(ours):
            raise Problem(field, wrong)
        return ours
    if not ESPEAK:
        raise Problem(field, MISSING)
    if name is None or name.casefold() in voices():
        return name and voices()[name.casefold()]
    near = get_close_matches(name.casefold(), voices(), 5, .5)
    raise Problem(field, f"No voice called {name} on this computer. " + ("Close to it: " + ", ".join(near) + ". " if near else "") +
                  "espeak-ng --voices lists the languages and espeak-ng --voices=variant the variants")


def plain(text):
    """Whether this can only be English, as far as its letters and a few common words tell."""
    words = re.findall(r"[^\W\d_]+", text.lower())
    return all(word in LOANS if not word.isascii() else word not in CZECH for word in words)


def language_of(voice):
    """The language a voice reads in, from what voiced() gave. eSpeak NG reads in English without one."""
    return piper.VOICES[voice]["language"] if voice in piper.VOICES else re.split(r"[-+]", (voice or "en").rpartition("/")[2])[0]


def chosen(line, field):
    """The voice that reads a line, in the language of the line."""
    said, name = line.get("language"), line.get("voice")
    if name is None and said == "cs":
        if not ESPEAK:
            raise Problem(field+".voice", f"Install espeak-ng for Czech lines without a voice, such as sudo apt install espeak-ng, or name a voice such as {piper.JIRKA}")
        voice = voiced("cs", field+".voice")
    else:
        voice = voiced(name, field+".voice")
    reads = language_of(voice)
    if said and reads != said:
        raise Problem(field+".voice", f"The voice {name} does not read the language {said}. Name another voice, or none")
    if not said and reads == "en" and not plain(line["text"]):
        raise Problem(field+".language", 'This line does not look like plain English, and an English voice would read it. Add "language": "cs" for Czech or "language": "en" for English, or name a voice of its language')
    return voice


def readers(lines):
    """What the receipt says about each voice: who made the sound, and under which licence it stands."""
    out = {}
    for line in lines:
        voice = chosen(line, "dialogue")
        if voice in piper.VOICES:
            about = piper.VOICES[voice]
            told = dict(voice=voice, language=about["language"], engine="Piper", licence=about["licence"], **{k: about[k] for k in ("credit", "note") if k in about})
        else:
            told = dict(voice=voice or "en", language=language_of(voice), engine="eSpeak NG", licence="GPL-3.0-or-later, as eSpeak NG. Made from rules, not from recordings of a person")
        out.setdefault(told["voice"], told)
    return list(out.values())


def synthesized(text, voice, folder):
    """A WAV file of the text, read from standard input so that it is never taken for an option or a path."""
    if voice in piper.VOICES:
        return piper.speak(text, voice, Path(folder))
    path = Path(folder) / "line.wav"
    subprocess.run([ESPEAK, *(["-v", voice] if voice else []), "-w", str(path)], input=text.encode("utf-8"),
                   capture_output=True, timeout=35, check=True)
    return path


def spoken(line, field, read=_mac.spoken):
    """The Mac's, which has one sentence for whatever goes wrong. Piper says what it was."""
    try:
        return read(line, field)
    except Problem as exc:
        if isinstance(exc.__cause__, piper.Trouble):
            raise Problem(field, str(exc.__cause__)) from None
        raise


# The Mac module's own code calls these, so it reads with eSpeak NG too.
_mac.SAY, _mac.CHECK, _mac.MISSING, _mac.voices, _mac.voiced, _mac.synthesized, _mac.spoken = SAY, CHECK, MISSING, voices, voiced, synthesized, spoken
_mac.LANGUAGES, _mac.chosen, _mac.readers = LANGUAGES, chosen, readers
stretch, duck, impulse, finish = _mac.stretch, _mac.duck, _mac.impulse, _mac.finish
