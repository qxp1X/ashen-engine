"""The next step beside an error: what is wrong, where, and what to do now.

An error keeps the form programs read, with `error`, `path`, `message` and `line`. This adds `next`, a sentence with what
to do, and `where`, the place it means. The advice reads what the failed call was given from the traceback. It says nothing
when it is not sure, and a mistake in here leaves the error as it was.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import json
from pathlib import Path
import re
import sys

from . import help
from .help import close, listed, nearest_call

ROOT = help.ROOT
OURS = tuple(str(ROOT/part)+"/" for part in ("linux", "mac", "Ashen Core", "Ashen Bridge"))
# What stands in for a choice of the Mac, where this computer has it.
INSTEAD = {"cinema": "high", "master": "high", "quick": "standard", "hdr": "hevc", "h265": "hevc", "4K": "4k"}
FORMATS = {".json": "A scene is a .json file such as examples/start.json", ".py": "A shot is a .py file such as examples/observatory.py",
           **dict.fromkeys((".png", ".jpg", ".jpeg", ".webp", ".heic", ".gif", ".tif", ".tiff", ".bmp", ".svg"), "A picture is a .png or .jpg file"),
           **dict.fromkeys((".glb", ".gltf", ".fbx", ".obj", ".stl", ".ply"), "A model is a .glb, .gltf, .fbx, .obj, .stl or .ply file"),
           **dict.fromkeys((".mp4", ".mov"), "A movie is an .mp4 or .mov file"), **dict.fromkeys((".wav", ".mp3", ".m4a", ".flac", ".ogg"), "A recording is a file such as .wav or .mp3")}


def beside(exc, result, backend):
    try:
        found = Case(exc, result, backend).advice()
    except Exception:                                                      # the user needs the first error, not this one
        return result
    return {**result, **{k: v[:1200] if isinstance(v, str) else v for k, v in found.items() if v and k not in result}}


def brief(value):
    value = int(value) if isinstance(value, float) and value.is_integer() else value
    text = json.dumps(value, default=str)
    return text if len(text) <= 60 else text[:57]+"..."


class Case:
    def __init__(self, exc, result, backend):
        self.exc, self.result, self.backend = exc, result, backend
        self.message, self.path = str(exc), str(result.get("path", "$"))
        self.frames, tb = [], exc.__traceback__
        while tb:
            self.frames.append((tb.tb_frame, tb.tb_lineno))
            tb = tb.tb_next

    def given(self, function):
        """What the innermost call of this function had in hand."""
        return next((f.f_locals for f, _ in reversed(self.frames) if f.f_code.co_name == function and f.f_code.co_filename.startswith(OURS)), {})

    def advice(self):
        found = {}
        if (where := self.where()):
            found["where"] = where
        for look in (self.mac, self.file, self.shot, self.document, self.option, self.name, self.value):
            if (said := look()):
                return {**found, "next": said}
        return found

    # Where

    def where(self):
        """The line of the user's own file."""
        exc = self.exc
        if isinstance(exc, SyntaxError) and exc.filename:
            return f"{exc.filename}, line {exc.lineno}"+(f": {exc.text.strip()[:120]}" if exc.text else "")
        script = self.given("main").get("script_file")
        folder = str(Path(script).resolve().parent)+"/" if script and script != "-" else None
        for frame, line in reversed(self.frames):
            name = frame.f_code.co_filename
            if name == "<shot.py>":
                return f"your shot, line {line}"
            if folder and name.startswith(folder) and not name.startswith((*OURS, sys.prefix, sys.base_prefix)):
                text = Path(name).read_text(errors="replace").splitlines()
                return f"{name}, line {line}: {text[line-1].strip()[:120]}"

    def in_shot(self):
        """The call on `s` that failed, if one did."""
        for frame, _ in reversed(self.frames):
            code = frame.f_code
            if code.co_filename.endswith("studio/direct.py") and code.co_name in help.calls() and "self" in frame.f_locals:
                return code.co_name, frame.f_locals
        return None, {}

    # What to do

    def mac(self):
        """Not a mistake of the user: this computer has no such thing."""
        action = self.given("run").get("action")
        away = isinstance(action, str) and self.message == help.turned_away(action, self.backend, self.path)
        if not away and not re.search(r"\b(?:needs?|on) (?:the|a) Mac\b", self.message):
            return None
        said = "You did nothing wrong. This part of Ashen has no Linux version yet. "
        named = re.findall(r"\bs\.(\w+)", self.message)
        if named:
            return said+"In its place: "+" or ".join(help.CALLS[n] for n in named if n in help.CALLS)
        limits = [help.plain(whole) for one, whole in help.only_on_a_mac() if away and help.stem(action) in help.tokens(one)]
        known = limits[0] if limits else help.beyond(help.tokens(self.message), self.backend)
        return said+(known+" " if known else "")+("What draws here: ready shapes with s.add or the field shape, many copies with s.swarm, people with s.person, "
                                                  +("" if help.turned_away("bring", self.backend, "model") else "models from files with ./run.sh agent bring FILE.glb, ")
                                                  +"and pictures with s.picture. ./run.sh agent describe object shape lists the shapes")

    def shot(self):
        """Mistakes in a Python shot."""
        exc, known = self.exc, help.calls()
        if isinstance(exc, AttributeError) and type(getattr(exc, "obj", None)).__name__ == "Stage":
            return nearest_call(exc.name)
        if self.message.startswith("Define build(s, t)"):
            return "Add a function that draws one moment: def build(s, t): s.add(\"sphere\"). ./run.sh agent describe s shows a whole shot"
        if isinstance(exc, TypeError) and (wrong := re.match(r"(?:Script\.)?build\(\) (?:takes|missing)", self.message)):
            return "Write it as def build(s, t), with the stage and the time in seconds"
        if isinstance(exc, SyntaxError):
            return "Python could not read the shot. Put this line, or the one before it, right"
        if isinstance(exc, ModuleNotFoundError):
            return "A shot can import what comes with Python, NumPy, SciPy and Pillow, and a Python file that lies beside it"
        if self.message.startswith("Duplicate object name"):
            return "Give each object a name of its own, or leave name out"
        name, had = self.in_shot()
        if isinstance(exc, TypeError) and (wrong := re.match(r"Stage\.(\w+)\(\)", self.message)) and wrong[1] in known:
            name = wrong[1]
        elif name == "add" and isinstance(exc, KeyError) and isinstance(had.get("shape"), str):
            near = close(had["shape"], help.shapes())
            called = had["shape"] if had["shape"] in known else None
            return (f"There is no shape called {had['shape'][:40]}. "
                    +(f"Use {help.CALLS[called]}. " if called in help.CALLS else f"Did you mean {near}? " if near else "")+"There are "+listed(help.shapes()))
        if not name or isinstance(exc, (OSError, NameError)):
            return None
        for key, (lo, hi, unit) in help.RANGES.items():
            call, _, argument = key.partition(".")
            value = had.get(argument)
            if call == name and isinstance(value, (int, float)) and not lo <= value <= hi:
                return f"{argument} was {brief(value)}. It takes {lo:g} to {hi:g} {unit}".strip()+f", as in {help.CALLS[name]}"
        if (value := self.value()):
            return value
        if isinstance(exc, ValueError) and name in help.CALLS:                # it says itself what is wrong
            yours = help.YOURS.get(f"s.{name}")
            return f"For example {help.CALLS[name]}{f', with {yours}' if yours else ''}. ./run.sh agent describe s.{name} lists every setting"
        if isinstance(exc, (TypeError, KeyError, IndexError)):
            wrong = re.search(r"unexpected keyword argument '(\w+)'", self.message)
            near = close(wrong[1], help.arguments(known[name])) if wrong else None
            return (f"s.{name} takes {near}, not {wrong[1]}. " if near else f"s.{name} has no {wrong[1]}. " if wrong else "")+f"Write it as {help.form(name, known[name])}, for example {help.CALLS.get(name, f's.{name}(...)')}. See ./run.sh agent describe s.{name}"

    def file(self):
        """A file that is not there, or that is something else."""
        exc = self.exc
        name = getattr(exc, "filename", None) if isinstance(exc, OSError) else None
        if name is None and (said := re.match(r"(?:There is no file|No (?:file|picture|model|movie)) at (.+)$", self.message)):
            name = said[1]
        if type(exc).__name__ == "UnidentifiedImageError":
            return "This file is not a picture that can be read. Save it as .png or .jpg and give that"
        if self.message == "Pass a trusted .py shot":
            return "Give the path of a Python file that defines build(s, t), such as examples/observatory.py. A scene in JSON goes to ./run.sh agent preview FILE.json"
        if not isinstance(name, str) or not ("/" in name or Path(name).suffix):
            return None
        path = Path(name) if Path(name).is_absolute() else Path.cwd()/name
        kinds = FORMATS.get(path.suffix.lower())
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
        typed = self.typed()
        if not Path(name).is_absolute() or any(not Path(word.lstrip("@")).is_absolute() and Path(word.lstrip("@")).name == path.name for word in typed):
            said += f"A relative path starts at {ROOT}, wherever you run the command. "
        return said+(kinds or "")

    def typed(self):
        argv = self.given("main").get("argv")
        return [w for w in argv if isinstance(w, str)] if isinstance(argv, (list, tuple)) else []

    def document(self):
        """JSON that cannot be read: which file, and where in it."""
        exc = self.exc
        if not isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
            return None
        typed, text = self.typed(), getattr(exc, "doc", None) or getattr(exc, "object", None)
        place = f" at line {exc.lineno}, column {exc.colno}" if isinstance(exc, json.JSONDecodeError) else ""
        rule = "JSON puts names and text in double quotes, and has no comma after the last item"
        for i, word in enumerate(typed):
            path = Path(word.lstrip("@"))
            if word == text:
                option = typed[i-1] if i and typed[i-1].startswith("--") else "The text"
                return f"{option} is not complete JSON{place}. {rule}. Put single quotes round the whole, or give a file as {option} @FILE.json"
            if word.startswith("@") or word.endswith(".json"):
                try:
                    held = path.read_bytes()
                except (OSError, ValueError):
                    continue
                if text in (held, held.decode("utf-8", "replace"), held.decode("utf-8-sig", "replace")):
                    self.result.setdefault("file", str(path.resolve()))
                    if isinstance(exc, UnicodeDecodeError):
                        return f"{path} is not text in UTF-8, so it cannot be JSON. {FORMATS['.json']}"
                    return f"{path} is not valid JSON{place}. {rule}. Check it with python3 -m json.tool {path}"
        return f"The JSON that was sent is not valid{place}. {rule}"

    def option(self):
        """An option that this command does not have, or a word it does not know."""
        typed = self.typed()
        script = bool(self.given("main").get("script"))
        if (wrong := re.match(r"unrecognized arguments: (.+)$", self.message)):
            return self.stray(wrong[1].split(), typed, script)
        if (wrong := re.match(r"argument ([\w-]+): invalid choice: (.+?) \(choose from (.*)\)$", self.message)):
            choices = re.findall(r"'([^']*)'|(\d+)", wrong[3])
            return self.choice(wrong[1].lstrip("-"), wrong[2].strip("'"), [a or b for a, b in choices])
        if (wrong := re.match(r"argument (--[\w-]+)(?:/\S+)?: ", self.message)):
            entry = help.entries(self.backend).get(wrong[1])
            return f"{wrong[1]} takes {entry.takes}"+(f", as in {entry.line}" if entry.line else "") if entry and entry.takes else None
        if (wrong := re.match(r"arguments\.(\w+)$", self.path)) and self.message.startswith("Unknown field"):
            return self.elsewhere(wrong[1], self.given("run").get("action"), typed)
        if (wrong := re.match(r"arguments\.(\w+)$", self.path)) and self.message == "Missing required field":
            line = help.LINES.get(self.given("run").get("action"))
            return f"Say which {wrong[1]}"+(f", as in {line}" if line else "")

    def elsewhere(self, field, action, typed):
        from . import agent
        flag = help.FLAGS.get(field, field).replace("_", "-")
        takers = [a for a in agent.ACTIONS if field in agent.inputs(a, local=True, backend=self.backend)["properties"]]
        if not takers:
            near = close(field, agent.inputs(action, local=True, backend=self.backend)["properties"]) if action in agent.ACTIONS else None
            return f"Did you mean {near}?" if near else f"No command takes {field}. See ./run.sh agent describe {action or ''}".strip()
        entry = help.entries(self.backend).get(f"--{flag}") or help.entries(self.backend).get(field)
        line = help.option_line(field, entry.use[1], takers, known=help.flags()) if hasattr(entry, "use") else None
        said = f"{'--'+flag if typed else field} belongs to {listed(takers)}, not to {action}. "
        return said+(f"Leave it out here, or use {line}" if line else "Leave it out here")

    def stray(self, words, typed, script):
        options = [w.partition("=")[0] for w in words if w.startswith("--")]
        if not options:
            return "Too many words. Put quotes round a path or JSON with spaces in it"
        option, known = options[0], help.flags()
        for name, _, where, prose, _ in help.chapters():                     # what LINUX.md says became of an old option
            for _, cells in help.rows(prose) if name == "LINUX.md" and where.startswith("if-you-used") else ():
                if re.search(rf"{re.escape(option)}(?![\w-])", cells[0]):
                    return f"{option} is now: {help.plain(cells[1])}. See LINUX.md#{where}"
        if option[2:] in known:
            return f"{option} belongs to ./run.sh {'agent' if script else 'shot'}, not to ./run.sh {'shot' if script else 'agent'}. Leave it out here"
        bridge = (ROOT/"linux/bridge.py")
        if bridge.is_file() and f'"{option}"' in bridge.read_text():
            return f"{option} belongs to the Bridge flight, such as ./run.sh full. Leave it out here"
        near = close(option[2:], known, .82)
        return f"Did you mean --{near}?" if near else f"No command here has {option}. ./run.sh agent describe lists the commands, and describe with the name of one lists its options"

    def choice(self, name, value, choices):
        there = INSTEAD.get(value)
        if there in choices:
            sentence = help.beyond(help.tokens(value), self.backend) if value in ("cinema", "master", "hdr") else None
            return (f"{value} is for the Mac. " if value not in ("h265", "4K") else "")+f"Use --{name} {there} here"+(f". {sentence}" if sentence else "")
        near = close(value, choices)
        if near:
            return f"Did you mean {near}?"
        if name == "action":
            return f'There is no command called {value[:40]}. Ask in plain words with ./run.sh agent describe "how do I ..."'
        return f"{value[:40]} is not one of them. Use {listed(choices)}"

    def name(self):
        """A name that is not there, with the names that are."""
        if self.path == "scene" and "value" in self.given("load"):
            from . import agent
            value = self.given("load")["value"]
            if not isinstance(value, str):
                return None
            near = close(value, agent.BUILTINS)
            if value.endswith(".py"):
                return f"A Python file is drawn with ./run.sh shot {value}"
            if re.fullmatch(agent.REVISION, value):
                return "That revision is not in takes/scenes on this computer. Start again from a scene file or an example"
            return (f"Did you mean {near}? " if near else "")+"A scene of your own is a .json file, given with its ending"
        data = self.given("check").get("data")
        if self.path.endswith(".view") and isinstance(data, dict):
            wrong = self.at(data)
            names = ["camera", *data.get("views", {})]
            near = close(wrong, names)
            return f"There is no view called {brief(wrong)}. "+(f"Did you mean {near}? " if near else "")+f"There are {listed(names)}. Add one under views with an eye and a target"
        if (chosen := re.match(r"Choose ([\w.-]+(?:, [\w.-]+)*)$", self.message)) and "value" not in self.given("validate"):
            names = chosen[1].split(", ")
            wrong = self.at(data) if isinstance(data, dict) else self.asked()
            if isinstance(wrong, str):
                near = close(wrong, names)
                return f"There is nothing called {wrong[:60]} here. "+(f"Did you mean {near}?" if near else f"There are {listed(names)}")
        if self.path == "subject" and "shot" in self.given("reframe") and isinstance((asked := self.asked()), str):
            things = self.given("reframe")["shot"].data["objects"]
            people = [k for k, v in things.items() if v["shape"] == "person"]
            names = [*things, *(f"{k}.{part}" for k in people for part in ("head", "chest", "left_hand", "right_hand"))]
            near = close(asked, names)
            return f"There is nothing called {asked[:60]} here. "+(f"Did you mean {near}? " if near else "")+f"There are {listed(names)}"
        if self.path == "near" and ": " in self.message and isinstance((asked := self.asked()), str):
            near = close(asked, self.message.partition(": ")[2].split(", "))
            return f"There is no shot called {asked[:60]}. "+(f"Did you mean {near}?" if near else "Use one of the names above")
        if self.path in ("movie", "film") and "There is no film" in self.message:
            folders = [p.parent.name for root in (ROOT/"takes/films", ROOT/"examples") for p in sorted(root.glob("*/film.json"))]
            return f"Films that are here: {listed(dict.fromkeys(folders))}. A movie file is given by its path"
        if self.path == "field":
            argv = self.given("direct_request").get("argv") or ()
            names = [n.strip() for n in self.message.removeprefix("Choose ").split(",")]
            near = close(argv[2], names) if len(argv) > 2 else None
            return (f"Did you mean {near}? " if near else "")+'Put a question in quotes: ./run.sh agent describe "how do I ..."'
        if self.path == "action" and self.message.startswith("Choose ") and isinstance((word := self.given("direct_request").get("action")), str):
            return self.choice("action", word, self.message.removeprefix("Choose ").split(", "))
        if "Unknown field" in self.message and "k" in self.given("validate"):
            had = self.given("validate")
            near = close(had["k"], had.get("props") or ())
            if near:
                return f"There is no {str(had['k'])[:60]} here. Did you mean {near}?"
            from . import agent
            for section in ("material", "light", "camera", "lamp", "object", "person", "scene"):
                if (other := close(had["k"], agent.SECTIONS[section]["properties"], .85)):
                    return f"{other} is a setting of the {section}, not of this. See ./run.sh agent describe {section} {other}"
            return f"There is no {str(had['k'])[:60]} here. There are {listed(had.get('props') or ())}"

    def asked(self):
        """The words of the command that the path names, such as subject."""
        args = self.given("run").get("params")
        return args.get(self.path.rpartition(".")[2]) if isinstance(args, dict) else None

    def at(self, data):
        """What the scene holds at the path of the error."""
        for key in re.findall(r"[^.\[\]$]+", self.path):
            data = data[int(key)] if isinstance(data, list) else data[key]
        return data

    def value(self):
        """A value out of its range, with the range and what was given."""
        had = self.given("validate")
        if "value" in had and had.get("path") == self.path and isinstance(had.get("spec"), dict):
            value, spec, name = had["value"], had["spec"], self.path.rpartition(".")[2]
            if spec.get("type") == "object" or "Unknown" in self.message:
                return None
            if isinstance(value, str) and "enum" in spec:
                return self.choice(name, value, [str(v) for v in spec["enum"]]).replace(f"Use --{name} ", f"Use {name} ")
            wanted = spec["description"] if "pattern" in spec and "description" in spec else help.takes(spec)
            return f"{name} was {brief(value)}. It takes {wanted}"
        if self.path == "at" and (args := self.given("run").get("params")) and "at" in args:
            return f"at was {brief(args['at'])}. {self.message}. A longer shot needs a longer duration"
