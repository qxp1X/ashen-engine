"""One line of JSON for every preview: what changed in the scene, where in the picture, and how long it took.

Off unless ASHEN_EDIT_LOG names a file, such as takes/edits.jsonl. Each preview then adds one line to it:

    time, take, revision, kind, at, size, device    what was drawn, and on what
    elapsed                                         seconds for the preview, without starting Python
    changed                                         null for the first picture, then an object with
        since        the take it is compared with, the last one in the file at the same time and size
        fields       the fields of the scene and the options that differ, such as objects.orb.position
        picture      mean and max difference from 0 to 255, the share of pixels that moved by more than 2,
                     and the box around them from 0 to 1, like the boxes under framing

The reply of the command gets the same changed. A share of 0 means that nobody can see the edit at this moment.
With two scenes in turn each is compared with the other, so use one file per scene. A Python shot is one field,
shot.py. Boards, previews of several moments, movies and plans are not logged.

If the earlier preview cannot be read any more, changed is null and not_compared names its take and the kind of
error. A preview that fails while it is drawn leaves a line with the kind of error and without a take.

When two commands write at the same time, an empty line can appear between theirs. Skip it when you read the file.

The file names the objects of your scenes and your graphics card. It holds no folders and no error messages.

Added 2026-12-28 by qxp1X, unofficial Linux work.
"""
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from . import render

RECENT = 200  # lines of the log to search for an earlier picture
VISIBLE = 2  # levels of 255. A pixel that moved by no more than this does not count as touched
NAMES = 40  # changed fields that one line lists
PREVIEW = "hd"  # what render() draws without a size
GONE = object()


def fields(old, new, path=""):
    """Dotted names of the fields that differ between two JSON documents."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted({*old, *new}):
            yield from fields(old.get(key, GONE), new.get(key, GONE), f"{path}.{key}" if path else key)
    elif old is GONE or new is GONE or old != new:
        yield path


def difference(old, new):
    """How far two RGB8 pictures are apart, and the box around every pixel that visibly changed."""
    apart = np.abs(new.astype(np.int16) - old)
    touched = apart.max(axis=2) > VISIBLE
    box = None
    if touched.any():
        height, width = touched.shape
        rows, columns = np.flatnonzero(touched.any(axis=1)), np.flatnonzero(touched.any(axis=0))
        box = [round(float(edge), 4) for edge in (columns[0]/width, rows[0]/height,
                                                  (columns[-1]+1)/width, (rows[-1]+1)/height)]
    return dict(mean=round(float(apart.mean()), 4), max=int(apart.max()), share=round(float(touched.mean()), 4), box=box)


def _picture(folder):
    with Image.open(folder/"preview.png") as image:
        return np.asarray(image.convert("RGB"))


def _receipt(folder):
    return json.loads((folder/"receipt.json").read_bytes())


def _document(folder, receipt):
    """Everything that decides a preview: the scene, or the hash of a Python shot, and the options."""
    scene = folder/"scene.json"
    content = json.loads(scene.read_bytes()) if scene.is_file() else {"shot.py": receipt["revision"]}
    return {**content, "options": receipt["options"]}


def _earlier(log, line):
    """The folder of the last picture that can be compared with this one, or None."""
    if not log.is_file():  # none yet, or a pipe, which would wait for a writer
        return None
    with log.open(encoding="utf-8", errors="replace") as file:
        recent = deque(file, RECENT)
    for text in reversed(recent):
        try:
            old = json.loads(text)
            # The name becomes a path, so take nothing but the name of a take from the file.
            if (any(old[key] != line[key] for key in ("kind", "at", "size"))
                    or not re.fullmatch(r"shot-\w+", old["take"])):
                continue
        except (ValueError, KeyError, TypeError):
            continue  # a failed preview, or not a line of ours
        folder = render.TAKES/old["take"]
        if (folder/"preview.png").is_file() and (folder/"receipt.json").is_file():
            return folder
    return None


def _compare(before, folder, receipt):
    names = list(fields(_document(before, _receipt(before)), _document(folder, receipt)))
    changed = dict(since=before.name, fields=names[:NAMES], picture=difference(_picture(before), _picture(folder)))
    if len(names) > NAMES:
        changed["more_fields"] = len(names)-NAMES
    return changed


def append(log, line):
    """Add one line. A line that did not fit is an error, and the next one still starts on its own."""
    data = (json.dumps(line, separators=(",", ":"))+"\n").encode()
    if log.is_file() and log.stat().st_size:
        with log.open("rb") as file:
            file.seek(-1, os.SEEK_END)
            if file.read(1) != b"\n":
                data = b"\n"+data
    # One write, so that the lines of two commands at a time do not mix. A pipe that nobody reads must not wait.
    target = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NONBLOCK | os.O_CLOEXEC, 0o666)
    try:
        done = os.write(target, data)
    finally:
        os.close(target)
    if done != len(data):
        raise OSError(f"only {done} of {len(data)} bytes fit")


def _line(revision, kind, at, size, elapsed, **more):
    return dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), revision=revision, kind=kind, at=at,
                size=size, elapsed=elapsed, **more, changed=None)


def note(reply, name):
    """Write down a finished preview and add what changed to its reply."""
    try:
        log, folder = Path(name).expanduser(), Path(reply["receipt"]).parent
        receipt = _receipt(folder)
        line = _line(receipt["revision"], "scene" if (folder/"scene.json").is_file() else "shot", receipt["at"],
                     [receipt["width"], receipt["height"]], receipt["elapsed"], take=receipt["take"],
                     device=receipt["device"]["name"])
        before = _earlier(log, line)
        if before:
            try:
                line["changed"] = _compare(before, folder, receipt)
            except Exception as exc:  # whatever is wrong with an old take, this one is the next to compare with
                line["not_compared"] = dict(take=before.name, error=type(exc).__name__)
        append(log, line)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        # The picture is done. A log that cannot be written must not take it away.
        return {**reply, "edit_log": f"Not written: {exc}"}
    return {**reply, **{key: line[key] for key in ("changed", "not_compared") if key in line}}


def note_failure(error, name, shot, args, revision, elapsed):
    """Write down a preview that was not finished. Only the kind of error, because messages can hold folders."""
    try:
        try:
            size = list(render.dimensions(shot.data, args.get("size", PREVIEW)))
        except render.Problem:  # exact pixels that cannot be drawn are the error itself
            size = None
        append(Path(name).expanduser(), _line(revision, "shot" if isinstance(shot, render.Script) else "scene",
                                              args.get("at", 0), size, round(elapsed, 3),
                                              error=type(error).__name__))
    except Exception as exc:  # the user needs the first error, not this one
        print(f"Edit log not written: {type(exc).__name__}", file=sys.stderr)


def logged(backend):
    """Let a backend log its previews if ASHEN_EDIT_LOG asks for it. Otherwise it stays exactly as it is."""
    name = os.environ.get("ASHEN_EDIT_LOG")
    if name:
        draw = backend.render

        def noted(shot, action, args, revision):
            if action != "preview" or args.get("dry_run") or isinstance(args.get("at"), list):
                return draw(shot, action, args, revision)
            start = perf_counter()
            try:
                reply = draw(shot, action, args, revision)
            except Exception as exc:
                note_failure(exc, name, shot, args, revision, perf_counter()-start)
                raise
            return note(reply, name)
        backend.render = noted
    return backend
