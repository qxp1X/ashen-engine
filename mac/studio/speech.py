"""The voice behind spoken lines: the installed macOS voice through `say`.

Added 2026-12-23 by qxp1X, unofficial Linux work. The calls were in dialogue.py and sound.py
and are unchanged. linux/lib/studio/speech.py takes the place of this module on Linux.
"""
import os

from .schema import Problem

SAY = "/usr/bin/say"
FIELDS = {}  # extra fields of a dialogue line
DESCRIPTION = "Plain text phrases. Each needs at, duration and text. Uses the installed macOS voice and FFmpeg."
FAILED = "Check the installed macOS speech voice and FFmpeg"
SILENT = "The installed system voice returned silence. Check the text and macOS voice."


def available():
    return os.access(SAY,os.X_OK)


def check(lines):
    """Stop before any work if the lines cannot be spoken. Return what the receipt adds."""
    if not available():
        raise Problem("dialogue","Use macOS with an installed speech voice")
    return {}


def speak(line, folder, run, field):
    """Speak one line into folder and return the path of the audio file."""
    path = str(folder/"line.aiff")
    run([SAY,"-o",path,"-f","-"],line["text"].encode("utf-8"))
    return path
