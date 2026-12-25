"""The next step beside an error on Linux: what to do now, and which line it means.

An error keeps the form programs read, with `error`, `path`, `message`, `line` and `use`. This adds `do`, a sentence with
what to do now, as the answers of film and sculpt have it, and `where`, the line of the user's own file. It speaks only where the message leaves the step open. What the
failed call was given is read from the traceback. A mistake in here leaves the error as it was.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import json
from pathlib import Path
import re
import sys

from . import ask
from .ask import EXAMPLES, LINES, close, method, takes

ROOT = ask.ROOT
OURS = tuple(str(ROOT/part)+"/" for part in ("linux", "mac", "Ashen Core", "Ashen Bridge"))
# The closest here to a choice of the Mac, and other spellings.
INSTEAD = {"cinema": "high", "master": "high", "quick": "standard", "hdr": "hevc", "h265": "hevc", "4K": "4k"}
BRIDGE = ("edit", "png-writers", "png-level", "no-pngs", "encoder", "require-gpu", "format")
FORMATS = {".json": "A scene is a .json file such as examples/solid-letters.json", ".py": "A shot is a .py file such as examples/observatory.py",
           **dict.fromkeys((".png", ".jpg", ".jpeg", ".webp"), "A picture is a .png or .jpg file"),
           **dict.fromkeys((".glb", ".gltf", ".fbx", ".obj", ".stl", ".ply"), "A model is a .glb, .gltf, .fbx, .obj, .stl or .ply file"),
           **dict.fromkeys((".mp4", ".mov"), "A movie is an .mp4 or .mov file"), **dict.fromkeys((".wav", ".mp3", ".m4a"), "A recording is a file such as .wav or .mp3")}


def beside(exc, result, backend):
    try:
        found = Case(exc, result, backend).advice()
    except Exception:                                                      # the user needs the first error, not this one
        return result
    return {**result, **{k: v[:1200] for k, v in found.items() if v and k not in result}}


def brief(value):
    text = json.dumps(int(value) if isinstance(value, float) and value.is_integer() else value, default=str)
    return text if len(text) <= 60 else text[:57]+"..."


def listed(names, most=24):
    names = [str(n) for n in names]
    return ", ".join(names[:most])+(f" and {len(names)-most} more" if len(names) > most else "")


def meant(word, names):
    near = close(word, names)
    return f"Did you mean {near}?" if near else ""


class Case:
    def __init__(self, exc, result, backend):
        self.exc, self.backend, self.message, self.path = exc, backend, str(exc), str(result.get("path", "$"))
        self.frames, tb = [], exc.__traceback__
        while tb:
            self.frames.append((tb.tb_frame, tb.tb_lineno))
            tb = tb.tb_next
        argv = self.given("main").get("argv")
        self.typed = [w for w in argv if isinstance(w, str)] if isinstance(argv, (list, tuple)) else []
        self.script = bool(self.given("main").get("script"))

    def given(self, function):
        """What the innermost call of this function had in hand."""
        return next((f.f_locals for f, _ in reversed(self.frames) if f.f_code.co_name == function and f.f_code.co_filename.startswith(OURS)), {})

    def advice(self):
        said = next((said for look in (self.file, self.shot, self.document, self.option, self.name, self.value) if (said := look())), None)
        return {"where": self.where(), "do": said and said.strip()}

    def where(self):
        """The line of the user's own file, also inside a helper."""
        exc = self.exc
        if isinstance(exc, SyntaxError) and exc.filename:
            return f"{exc.filename}, line {exc.lineno}"+(f": {exc.text.strip()[:120]}" if exc.text else "")
        script = self.given("main").get("script_file")
        folder = str(Path(script).resolve().parent)+"/" if script and script != "-" else None
        for frame, line in reversed(self.frames):
            name = frame.f_code.co_filename
            if folder and name.startswith(folder) and not name.startswith((*OURS, sys.prefix, sys.base_prefix)):
                return f"{name}, line {line}: {Path(name).read_text(errors='replace').splitlines()[line-1].strip()[:120]}"

    def shot(self):
        """Mistakes in a Python shot that the message and `use` leave open."""
        exc = self.exc
        if self.message.startswith("Define build(s, t)"):
            return 'Add a function that draws one moment, such as def build(s, t): s.add("sphere"). ./run.sh agent describe s shows a whole shot'
        if isinstance(exc, TypeError) and re.match(r"(?:Script\.)?build\(\) (?:takes|missing)", self.message):
            return "Write it as def build(s, t), with the shot and the time in seconds"
        if isinstance(exc, SyntaxError):
            return "Python could not read the shot. Put this line, or the one before it, right"
        if isinstance(exc, ModuleNotFoundError):
            return "A shot can import what comes with Python, NumPy, SciPy and Pillow, and a Python file that lies beside it"
        if self.message.startswith("Duplicate object name"):
            return "Give each object a name of its own, or leave name out"
        shape = self.given("add").get("shape")
        if isinstance(exc, KeyError) and isinstance(shape, str) and exc.args == (shape,):
            shapes = method("add")["shapes"]
            return f"There is no shape called {shape[:40]}. "+(f"Use {EXAMPLES[shape]}. " if shape in EXAMPLES else meant(shape, shapes)+" ")+"There are "+listed(shapes)

    def file(self):
        """A file that is not there, or that is something else."""
        exc = self.exc
        name = getattr(exc, "filename", None) if isinstance(exc, OSError) else None
        if name is None and (said := re.match(r"(?:There is no file|No (?:file|picture|model|movie)) at (.+)$", self.message)):
            name = said[1]
        if type(exc).__name__ == "UnidentifiedImageError":
            return "This file is not a picture that can be read. Save it as .png or .jpg and give that"
        if self.message == "Pass a trusted .py shot":
            return "A shot is a Python file that defines build(s, t), such as examples/observatory.py. A scene in JSON is drawn with ./run.sh agent preview FILE.json"
        if not isinstance(name, str) or not ("/" in name or Path(name).suffix):
            return None
        path = Path(name) if Path(name).is_absolute() else Path.cwd()/name
        if isinstance(exc, IsADirectoryError) or path.is_dir():
            return f"{path} is a folder. Name a file in it"
        if isinstance(exc, PermissionError):
            return f"This account may not read {path}. Check its permissions"
        if path.exists():
            return None
        said = f"There is no file at {path}. "
        try:
            near = close(path.name, sorted(p.name for p in path.parent.iterdir())[:2000], .8) if path.parent.is_dir() else None
        except OSError:
            near = None
        if near:
            said += f"Did you mean {path.with_name(near)}? "
        elif not path.parent.is_dir():
            said += "Its folder is not there either. "
        if any(not Path(w.lstrip("@")).is_absolute() and Path(w.lstrip("@")).name == path.name for w in self.typed):
            said += f"A relative path starts at {ROOT}, wherever you run the command. "
        return said+FORMATS.get(path.suffix.lower(), "")

    def document(self):
        """JSON that cannot be read: which file, and where in it. The text itself is not repeated, it may hold secrets."""
        exc = self.exc
        if not isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
            return None
        place = f" at line {exc.lineno}, column {exc.colno}" if isinstance(exc, json.JSONDecodeError) else ""
        rule = "JSON puts names and text in double quotes, and has no comma after the last item"
        text = getattr(exc, "doc", None) or getattr(exc, "object", None)
        for i, word in enumerate(self.typed):
            if word == text:
                option = self.typed[i-1] if i and self.typed[i-1].startswith("--") else "The text"
                return f"{option} is not complete JSON{place}. {rule}. Put single quotes round the whole, or give a file as {option} @FILE.json"
            if word.startswith("@") or word.endswith(".json"):
                try:
                    held = Path(word.lstrip("@")).read_bytes()
                except (OSError, ValueError):
                    continue
                if text in (held, held.decode("utf-8", "replace"), held.decode("utf-8-sig", "replace")):
                    return f"{word.lstrip('@')} is not valid JSON{place}. {rule}" if place else f"{word.lstrip('@')} is not text in UTF-8, so it cannot be JSON"
        return f"The JSON that was sent is not valid{place}. {rule}"

    def option(self):
        """An option that this command does not have, or a word it does not know."""
        if (wrong := re.match(r"unrecognized arguments: (.+)$", self.message)):
            return self.stray(wrong[1].split())
        if (wrong := re.match(r"argument ([\w-]+): invalid choice: '?(.+?)'? \(choose from (.*)\)$", self.message)):
            return self.choice(wrong[1].lstrip("-"), wrong[2], re.findall(r"[\w-]+", wrong[3]))
        if self.message.startswith("argument --focus: invalid float"):
            return "--focus takes metres. For auto or a name set the focus of the camera: --patch '{\"camera\":{\"focus\":\"auto\"}}'"
        if (wrong := re.match(r"argument (--[\w-]+)(?:/\S+)?: ", self.message)):
            entry = ask.entries(self.backend).get(wrong[1])
            return entry and entry.takes and f"{wrong[1]} takes {entry.takes}"+(f", as in {entry.line}" if entry.line else "")
        field, action = re.match(r"arguments\.(\w+)$", self.path), self.given("run").get("action")
        if field and self.message.startswith("Unknown field"):
            return self.elsewhere(field[1], action)
        if field and self.message == "Missing required field" and action:
            return f"Say which {field[1]}, as in {LINES.get(action, f'./run.sh agent {action} start')}"

    def elsewhere(self, field, action):
        """An input that another action takes."""
        from . import agent
        takers = [a for a in agent.ACTIONS if field in agent.inputs(a, local=True, backend=self.backend)["properties"]]
        if not takers:
            return meant(field, agent.inputs(action, local=True, backend=self.backend)["properties"])
        entry = ask.entries(self.backend).get(field)
        line = ask.option_line(field, entry.use[1], takers, known=ask.flags()) if hasattr(entry, "use") else None
        shown = "--"+ask.FLAGS.get(field, field).replace("_", "-") if self.typed else field
        return f"{shown} belongs to {listed(takers)}, not to {action}. Leave it out here"+(f", or use {line}" if line else "")

    def stray(self, words):
        options, known = [w.partition("=")[0] for w in words if w.startswith("--")], ask.flags()
        if not options:
            return "Too many words. Put quotes round a path or JSON with spaces in it"
        option = options[0]
        if option[2:] == "encoder":
            return f"Choose the encoder with ASHEN_ENCODER=auto before the command. {option} belongs to Bridge and ./run.sh encode"
        if option[2:] in BRIDGE:
            return f"{option} belongs to the Bridge flight, such as ./run.sh full. Leave it out here"
        if option == "--scale":
            return ask.elsewhere(["metalfx"], self.backend)+" Leave it out here"
        if option[2:] in known:
            return f"{option} belongs to ./run.sh {'agent' if self.script else 'shot'}, not to ./run.sh {'shot' if self.script else 'agent'}. Leave it out here"
        near = close(option[2:], known, .82)
        return f"Did you mean --{near}?" if near else f"No command here has {option}. ./run.sh agent describe ACTION lists what an action takes"

    def choice(self, name, value, choices):
        there = INSTEAD.get(value)
        if there in choices:
            return f"{ask.elsewhere([value if value != 'quick' else 'metalfx'], self.backend) or ''} Use --{name} {there} here"
        if name == "fps" and value in ("25", "50"):
            return f"A film can have {value}: \"fps\": {value} in its film.json. Here use --fps {listed(choices)}"
        if (near := meant(value, choices)):
            return near
        return 'Ask in plain words what there is: ./run.sh agent describe "how do I ..."' if name == "action" else f"{value[:40]} is not one of them. Use {listed(choices)}"

    def name(self):
        """A name that is not there, with the one that was meant."""
        from . import agent
        if self.path == "scene" and "value" in self.given("load"):
            value = self.given("load")["value"]
            if not isinstance(value, str):
                return None
            if value.endswith(".py"):
                return f"A Python file is drawn with ./run.sh shot {value}"
            if re.fullmatch(agent.REVISION, value):
                return "That revision is not in takes/scenes on this computer. Start again from a scene file or an example"
            return meant(value, agent.BUILTINS)+" A scene of your own is a .json file, given with its ending"
        params, data, wrong = self.given("run").get("params"), self.given("check").get("data"), None
        if isinstance(params, dict) and isinstance(params.get(self.path), str):
            wrong = params[self.path]                                      # the word of the command that the path names, such as subject
        elif self.path.startswith("$.") and isinstance(data, dict):
            wrong = data
            for key in re.findall(r"[^.\[\]$]+", self.path):
                wrong = wrong[int(key)] if isinstance(wrong, list) else wrong[key]
        if self.path.endswith(".view") and isinstance(data, dict):
            names = ["camera", *data.get("views", {})]
            return f"There is no view called {brief(wrong)}. {meant(wrong, names)} There are {listed(names)}. Add one under views with an eye and a target"
        if self.path == "subject" and "shot" in self.given("reframe"):
            things = self.given("reframe")["shot"].data["objects"]
            return meant(wrong, [*things, *(f"{k}.{part}" for k, v in things.items() if v["shape"] == "person" for part in ("head", "chest", "left_hand", "right_hand"))])
        if isinstance(wrong, str) and "value" not in self.given("validate") and (chosen := re.search(r"(?:^Choose|name:|shot:|now:|here:) ([\w.-]+(?:, [\w.-]+)*)", self.message)):
            return meant(wrong, chosen[1].split(", "))
        if self.path in ("movie", "film") and "There is no film" in self.message:
            folders = [p.parent.name for root in (ROOT/"takes/films", ROOT/"examples") for p in sorted(root.glob("*/film.json"))]
            return f"{meant(wrong or '', folders)} Films that are here: {listed(dict.fromkeys(folders))}. A movie file is given by its path"
        if self.path == "field":
            argv = self.given("direct_request").get("argv") or ("", "", "")
            return meant(argv[2], self.message.removeprefix("Choose ").split(", "))+' A question goes in quotes: ./run.sh agent describe "how do I ..."'
        if self.path == "action" and isinstance((word := self.given("direct_request").get("action")), str):
            return meant(word, agent.ACTIONS)
        if "Unknown field" in self.message and "k" in self.given("validate"):
            had = self.given("validate")
            if close(had["k"], had.get("props") or (), .85):
                return None                                                # the message has it
            for section in ("material", "light", "camera", "lamp", "object", "person", "scene"):
                if (other := close(had["k"], agent.SECTIONS[section]["properties"], .85)):
                    return f"{other} is a setting of the {section}, not of this. See ./run.sh agent describe {section} {other}"

    def value(self):
        """A value of the wrong kind or out of its range: what was given, and what it takes."""
        had = self.given("validate")
        if "value" in had and had.get("path") == self.path and isinstance(had.get("spec"), dict):
            value, spec, name = had["value"], had["spec"], self.path.rpartition(".")[2]
            if spec.get("type") == "object" or "Unknown" in self.message or self.message == "Missing required field":
                return None
            if isinstance(value, str) and "enum" in spec:
                return self.choice(name, value, [str(v) for v in spec["enum"]]).replace(f"Use --{name} ", f"Use {name} ")
            return f"{name} was {brief(value)}. It takes {spec['description'] if 'pattern' in spec and 'description' in spec else takes(spec)}"
        if self.path == "at" and (args := self.given("run").get("params")) and "at" in args:
            return f"at was {brief(args['at'])}. A longer shot needs a longer duration"
