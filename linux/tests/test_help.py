"""Checks for help in plain words: ./run.sh agent describe "how do I ..." and the calls on `s`.

The questions were written by somebody else before the answers existed. One tiny still is drawn, nothing else.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
MAC = "a Mac"                                        # the answer has to say that this is for a Mac
# Question, what may come first, what else counts as right further down.
QUESTIONS = [
    ("how do I make a movie", "agent_render", "agent_film"),
    ("how do I see one picture before rendering", "agent_preview", ""),
    ("how to join several shots", "agent_film", "FILMS.md"),
    ("blur the background", "--aperture camera.focus --focus", ""),
    ("make the background sharp again", "--aperture", "--focus"),
    ("add music", "--soundtrack agent_score", "SOUND.md"),
    ("make a character speak", "dialogue ASHEN_SPEECH", "person.speech"),
    ("speak czech", "ASHEN_SPEECH", "dialogue"),
    ("put a title on the picture", "s.title filmed.titles shot.titles", "FILMS.md"),
    ("use my own photo in a scene", "object.picture s.picture", "PICTURES.md"),
    ("load a blender model", "agent_bring", "MODELS.md"),
    ("make a person walk", "s.person person.motion person.route", "MOVEMENT.md"),
    ("slow motion or longer shot", "scene.duration scene.tracks shot.seconds", ""),
    ("change the time of day or sky", "light.zenith light.horizon light.direction s.light", "light.stars"),
    ("render in 4k", "--size", "agent_render"),
    ("60 fps", "--fps", ""),
    ("use my nvidia card for encoding", "ASHEN_ENCODER", ""),
    ("why is it so slow", "--quality --subframes --size", "run.sh_doctor"),
    ("it uses the cpu instead of the graphics card", "ASHEN_RENDERER run.sh_doctor", ""),
    ("make letters glow", "material.emission s.title", "filmed.titles"),
    ("rain or smoke", "object.shape s.add", "light.fog"),
    ("camera moves around an object", "s.orbit scene.tracks", "camera.eye"),
    ("cut between two cameras", "scene.cuts scene.views", ""),
    ("make something shiny like metal", "material.metallic material.roughness", "OPTICS.md"),
    ("glass", "glass material.transmission", "OPTICS.md"),
    ("where are my files", "takes/", ""),
    ("how do I stop a render", "--stop", ""),
    ("hdr video", MAC, ""),
    ("turn a photo into a 3d place", "agent_bring object.place s.place", "PICTURES.md"),
    ("how many frames will it draw", "--dry-run", ""),
    ("smaller file for whatsapp", "--codec --size --final", ""),
    ("transparent background", None, ""),
    ("can it edit my holiday video", None, "")]
SLIPS = {  # the same, typed in a hurry
    "how do I make a moovie": 0, "how do I see one pictrue befor rendering": 1, "how to joni several shtos": 2, "blurr the backgroud": 3,
    "make the backgruond shrap again": 4, "add musik": 5, "make a charcter speek": 6, "speak czehc": 7, "put a titel on the picture": 8,
    "use my own phtoo in a scene": 9, "load a blneder modle": 10, "make a persn wlak": 11, "slow moton or longre shot": 12, "chagne the time of day or skyy": 13,
    "rendr in 4k": 14, "60 fps please": 15, "use my nvdia card for encodign": 16, "why is it so sloow": 17, "it uses the cpu insted of the grahpics card": 18,
    "make leters glwo": 19, "rain or smoek": 20, "camrea moves aruond an object": 21, "cut betwen two camreas": 22, "make somthing shinny like metla": 23,
    "glas": 24, "where are my fiels": 25, "how do I stpo a rendr": 26, "hdr vidoe": 27, "turn a poto into a 3d palce": 28, "how many frmaes will it draw": 29,
    "smaler file for watsapp": 30, "transparant backgroud": 31, "can it edit my holliday vidoe": 32}


def backend():
    from studio.opengl import OpenGLStudio
    return OpenGLStudio()


class Old:
    """The backend without its answers and advice: agent.py as it was."""

    def __init__(self, new):
        self.new = new

    def __getattr__(self, name):
        if name in ("explain", "answer", "advise", "tools", "spoken"):
            raise AttributeError(name)
        return getattr(self.new, name)


def run(argv, script=False, on=None):
    from studio import agent
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(io.StringIO()):
        status = agent.main([str(a) for a in argv], script=script, backend=on or backend())
    return status, out.getvalue()


def asked(question):
    status, text = run(["describe", question])
    return status, json.loads(text)


def place(result, targets):
    """Where in the answers one of these names is, from 0, or None."""
    for i, one in enumerate(result["answers"]):
        if any(one["name"] == t.replace("sh_", "sh ").replace("agent_", "agent ") or t.endswith(".md") and one["name"].startswith(t) for t in targets.split()):
            return i


def score(questions):
    """How many are right at once, how many in the list, and which are not."""
    first, listed, missed = 0, 0, []
    for question, number in questions:
        _, best, more = QUESTIONS[number]
        result = asked(question)[1]
        if best is None or best == MAC:
            right = not result["answers"] if best is None else "Metal only" in result.get("on_linux", "") or "Mac" in result.get("on_linux", "")
            at = 0 if right else None
        else:
            at = place(result, best)
            deeper = place(result, best+" "+more)
            if at != 0:
                missed.append((question, [a["name"] for a in result["answers"]]))
            first += at == 0
            listed += deeper is not None
            continue
        first, listed = first+(at == 0), listed+(at == 0)
        if at is None:
            missed.append((question, [a["name"] for a in result["answers"]]))
    return first, listed, missed


class Questions(unittest.TestCase):
    def test_a_beginner_is_led_to_the_right_thing(self):
        first, listed, missed = score([(q, i) for i, (q, _, _) in enumerate(QUESTIONS)])
        self.assertGreaterEqual(first, 30, missed)
        self.assertGreaterEqual(listed, 32, missed)

    def test_slips_of_the_keyboard_change_little(self):
        self.assertEqual(sorted(SLIPS.values()), list(range(len(QUESTIONS))))
        first, listed, missed = score(SLIPS.items())
        self.assertGreaterEqual(first, 28, missed)
        self.assertGreaterEqual(listed, 30, missed)
        self.assertEqual(asked("blurr the backgroud")[1]["read_as"], {"blurr": "blur", "backgroud": "background"})

    def test_plurals_and_filler_change_nothing(self):
        names = lambda q: [a["name"] for a in asked(q)[1]["answers"]]
        self.assertEqual(names("blur background"), names("Hello, could you please tell me how I can blur the backgrounds?"))
        self.assertEqual(names("join shot"), names("how do I join the shots"))

    def test_what_does_not_fit_is_not_answered(self):
        for question in ("what is the weather in prague", "order a pizza", "translate my essay into french", "who is the president", "qwxz"):
            status, result = asked(question)
            self.assertEqual((status, result["answers"]), (0, []), question)
            self.assertIn("./run.sh agent describe", result["lists"])

    def test_empty_and_endless_questions(self):
        for question, said in (("", "few words"), ("?!", "few words"), ("a"*301, "300")):
            status, result = asked(question)
            self.assertEqual((status, result["path"]), (1, "question"))
            self.assertIn(said, result["message"])

    def test_each_answer_says_what_it_is_and_where_to_read_on(self):
        for question, best, _ in QUESTIONS:
            for one in asked(question)[1]["answers"]:
                self.assertTrue({"kind", "name", "about", "read"} <= one.keys(), one)
                self.assertLess(len(one["about"]), 340)
                page, _, chapter = one["read"].partition("#")
                if page.endswith((".md", ".json", ".py")):
                    self.assertTrue((ROOT/page).is_file(), one["read"])
                else:
                    self.assertEqual(run(shlex.split(page)[2:])[0], 0, page)

    def test_a_person_at_a_terminal_reads_text(self):
        from studio import help
        text = help.spoken(asked("blurr the background")[1])
        self.assertIn("1. --aperture", text)
        self.assertIn("blurr → blur", text)
        self.assertFalse(text.startswith("{"))


class Knowledge(unittest.TestCase):
    def test_a_guide_that_changes_changes_the_answer(self):
        from studio import help
        caches = [f for f in vars(help).values() if hasattr(f, "cache_clear")]
        page = "# Extras\n\n## Knitting patterns\n\nKnit a jumper for a robot with `./run.sh doctor`.\n"
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)
            for name in ("linux", "examples", "gpu", *(p.name for p in ROOT.glob("*.md") if p.name != "FILMS.md")):
                (copy/name).symlink_to(ROOT/name)
            (copy/"EXTRAS.md").write_text(page)
            try:
                with patch.object(help, "ROOT", copy):
                    for f in caches:
                        f.cache_clear()
                    self.assertTrue(asked("knitting patterns")[1]["answers"][0]["name"].startswith("EXTRAS.md, Knitting"))
                    names = [a["name"] for a in asked("how to join several shots")[1]["answers"]]
                    self.assertFalse([n for n in names if n.startswith("FILMS.md")])
            finally:
                for f in caches:
                    f.cache_clear()
        self.assertEqual(asked("knitting patterns")[1]["answers"], [])

    def test_what_needs_a_mac_follows_the_program(self):
        """An action that is turned away says so and gives no line to copy. Once it goes ahead, neither is true any more."""
        from studio import agent, help
        now = backend()
        sample = "def run(action, params, backend=None):\n    if action == 'sculpt':\n        if backend{}: raise Problem('action', 'Sculpt on a Mac')\n"
        for more, away in (("", True), (" and not backend.films", False)):
            source = sample.format(more)
            help.turned_away.cache_clear()
            with patch("inspect.getsource", return_value=source):
                self.assertEqual(help.turned_away("sculpt", now), "Sculpt on a Mac" if away else None)
        help.turned_away.cache_clear()
        for action in agent.ACTIONS:
            away = help.turned_away(action, now)
            entry = help.answer(help.entries(now)[action], now, [])
            self.assertEqual("try" in entry, away is None, action)
            self.assertEqual(entry.get("on_linux"), away)

    def test_a_mac_only_format_says_so(self):
        result = asked("hdr video")[1]
        self.assertIn("HDR", result["on_linux"])
        self.assertIn("high is the closest", result["on_linux"])

    def test_nothing_is_opened_sent_or_written_and_it_is_quick(self):
        """The whole command, watched from inside. SciPy, FFmpeg, OpenGL and the network stay out of it."""
        watch = """
import sys, time
start, seen = time.perf_counter(), []
def look(event, args):
    if event == "open" and (isinstance(args[1], str) and set(args[1]) & set("wax+")) or event.startswith(("socket.", "subprocess.", "os.exec", "os.fork", "os.posix_spawn", "os.mkdir", "os.remove", "os.rename")):
        seen.append((event, str(args[:2])))
    if event == "ctypes.dlopen" and "GL" in str(args[0]):
        seen.append((event, str(args[0])))
sys.addaudithook(look)
sys.path.insert(0, "linux")
import main
status = main.main(["agent", "describe", "how do I blur the background"])
print(status, seen, getattr(sys.modules.get("scipy"), "__file__", None), round(time.perf_counter()-start, 2), file=sys.stderr)
"""
        done = subprocess.run([sys.executable, "-I", "-B", "-c", watch], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(json.loads(done.stdout)["answers"][0]["name"], "--aperture")
        last = done.stderr.strip().splitlines()[-1]
        self.assertTrue(last.startswith("0 [] None "), last)
        self.assertLess(float(last.split()[-1]), 5)    # about 0.3 s on a desktop. A slow board gets its time

    def test_a_module_that_needs_scipy_at_once_gets_it(self):
        program = """
import sys
sys.path[:0] = ["linux/lib", "linux"]; sys.path.append("mac")
from studio import help
real = help.importlib.import_module
def first(name):
    if name != "studio.agent":
        return real(name)
    from scipy.ndimage import gaussian_filter
    gaussian_filter([1.], 1)
help.importlib.import_module = first
help.light()
import scipy.ndimage
assert scipy.ndimage.gaussian_filter([1.], 1)[0] == 1
from studio import agent
"""
        done = subprocess.run([sys.executable, "-I", "-B", "-c", program], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])


class Lines(unittest.TestCase):
    """Whatever can be an answer is checked, not only what these questions bring up."""

    def lines(self):
        from studio import help
        now = backend()
        for key, entry in help.entries(now).items():
            shown = help.answer(entry, now, [])
            if key == entry.key and "try" in shown:
                yield key, shown
        for line in help.WORDS.strip().splitlines():
            for target in line.partition(" > ")[2].split():
                key, _, value = target.partition("=")
                if value and key in help.entries(now) and "try" in (shown := help.answer(help.entries(now)[key], now, [], value)):
                    self.assertIn(value, shown["try"], target)
                    yield target, shown

    def test_every_line_to_copy_works(self):
        from studio import agent
        plans, checked = 0, 0
        for key, shown in self.lines():
            if shown["kind"] == "python":
                continue
            line = shown["try"]
            with self.subTest(key, line=line):
                checked += 1
                words = shlex.split(line, comments=True)
                extra = dict(w.split("=", 1) for w in words if re.match(r"ASHEN_\w+=", w))
                words = [w for w in words if not re.match(r"ASHEN_\w+=", w)]
                if words[0] == "ls":
                    self.assertEqual(ROOT/words[-1], agent.TAKES)
                    continue
                self.assertEqual(words[0], "./run.sh")
                for word in words[1:]:
                    if re.search(r"/|\.(json|py|glb|wav|mp4|png)$", word.lstrip("@")) and "needs" not in shown:
                        self.assertTrue((ROOT/word.lstrip("@")).exists(), word)
                if words[1] not in ("agent", "shot"):
                    self.assertIn(f"  ./run.sh {words[1]}", (ROOT/"linux/run.sh").read_text())
                    continue
                if words[2] == "describe":
                    self.assertEqual(run(words[2:])[0], 0)
                    continue
                if words[2] in ("preview", "board", "render") and "needs" not in shown and "--mix" not in words and "examples/" not in line:
                    plans += 1
                    with patch.dict(os.environ, {k: v for k, v in extra.items() if k == "ASHEN_ENCODER"}):
                        status, said = run([*words[2:], *(() if "--dry-run" in words else ("--dry-run",))])
                    self.assertEqual(status, 0, said)
                    continue
                with patch.object(agent, "run", return_value={}) as reached:
                    status, said = run(words[2:], script=words[1] == "shot")
                self.assertEqual((status, reached.call_count), (0, 1), said)
                action, params = reached.call_args.args[:2]
                agent.validate(params, agent.inputs(action, words[1] == "shot", True, backend=backend()), "arguments")
        self.assertGreater(checked, 150)
        self.assertGreater(plans, 40)

    def test_every_call_on_s_has_a_line_that_runs(self):
        from studio import help
        from studio.direct import Stage
        for name in help.calls():
            _, shown = asked(f"s.{name}")
            self.assertEqual(shown["call"], f"s.{name}")
            self.assertTrue(shown["about"], name)
            self.assertEqual({k.lstrip("*") for k in shown["arguments"]} >= set(help.arguments(help.calls()[name])), True)
            if "example" not in shown or "needs" in shown or "on_linux" in shown:
                continue                              # a new call without a line yet, a file of the user, or something for a Mac
            stage = Stage(1, 4)
            exec(shown["example"], {"s": stage})
            if name not in ("camera", "orbit", "light", "title"):
                self.assertTrue(stage.meshes or getattr(stage.scene, "lamps", None), name)
        self.assertGreaterEqual(len(set(help.CALLS) & set(help.calls())), 16)

    def test_the_ranges_are_the_real_ones(self):
        from studio import help
        from studio.direct import Stage
        from PIL import Image
        beside = {"lamp.spread": {"aim": (0, 0, 0)}}
        base = {"camera": ((0, -6, 2),), "light": (), "lamp": ((0, 0, 1),), "add": ("sphere",), "title": ("A",), "picture": (Image.new("RGB", (4, 4)), )}
        for key, (lo, hi, _) in help.RANGES.items():
            name, _, argument = key.partition(".")
            for value, good in ((lo, key != "lamp.radius"), (hi, True), (lo-.01, False), (hi*1.01, False)):
                stage = Stage(0, 4)
                with self.subTest(key, value=value):
                    if good:
                        getattr(stage, name)(*base[name], **{argument: value}, **beside.get(key, {}))
                    else:
                        with self.assertRaises(ValueError):
                            getattr(stage, name)(*base[name], **{argument: value}, **beside.get(key, {}))

    def test_the_page_for_authors_draws(self):
        from studio import agent, help, render
        _, page = asked("s")
        self.assertEqual(len(page["calls"]), len(help.calls()))
        self.assertTrue({"build", "DURATION", "ASPECT", "score"} <= page["defines"].keys())
        self.assertIn("GLSL_SKY", page["hooks"]["names"])
        for shape in page["shapes"]:
            from studio.direct import Stage
            Stage(0, 4).add(shape)
        with tempfile.TemporaryDirectory() as tmp:
            shot = Path(tmp)/"mine.py"
            shot.write_text(page["shot"])
            with patch.object(render, "TAKES", Path(tmp)), patch.object(agent, "TAKES", Path(tmp)):
                status, said = run([shot, "preview", "--size", "96x64", "--quality", "standard"], script=True)
            self.assertEqual(status, 0, said)
            from PIL import Image
            with Image.open(json.loads(said)["file"]) as picture:
                self.assertEqual(picture.size, (96, 64))
                self.assertGreater(max(hi-lo for lo, hi in picture.getextrema()), 60)


class Exact(unittest.TestCase):
    def test_exact_requests_answer_as_before(self):
        from studio import agent
        new = backend()
        requests = [()]
        for name in (*agent.ACTIONS, *agent.SECTIONS):
            spec = agent.SECTIONS[name] if name in agent.SECTIONS else agent.inputs(name, backend=new)
            requests += [(name,), *((name, field) for field in spec["properties"])]
        for request in requests:
            self.assertEqual(run(["describe", *request], on=new), run(["describe", *request], on=Old(new)), request)
        self.assertGreater(len(requests), 250)
        self.assertEqual(run(["describe", "render fps"]), run(["describe", "render", "fps"]))

    def test_over_mcp(self):
        from studio import agent
        def talk(on):
            ask = lambda n, method, **params: json.dumps(dict(jsonrpc="2.0", id=n, method=method, params=params))
            sent = "\n".join([ask(1, "initialize"), '{"jsonrpc":"2.0","method":"notifications/initialized"}', ask(2, "tools/list"),
                              *(ask(i, "tools/call", name="ashen_describe", arguments={"question": q}) for i, q in enumerate(("blur the background", "render fps", "s.add", "render", ""), 3))])
            out = io.StringIO()
            with patch("sys.stdin", io.TextIOWrapper(io.BytesIO(sent.encode()+b"\n"))), redirect_stdout(out):
                agent.serve(backend=on)
            return [json.loads(line) for line in out.getvalue().splitlines()]
        _, listed, blur, fps, add, render, empty = talk(backend())
        tools = {t["name"]: t for t in listed["result"]["tools"]}
        self.assertEqual(set(tools), {"ashen_"+a for a in agent.ACTIONS} | {"ashen_describe"})
        said = lambda reply: json.loads(reply["result"]["content"][0]["text"])
        self.assertEqual(said(blur)["answers"][0]["name"], "--aperture")
        self.assertEqual(said(fps), json.loads(run(["describe", "render", "fps"])[1]))
        self.assertEqual(said(render), json.loads(run(["describe", "render"])[1]))
        self.assertEqual(said(add)["call"], "s.add")
        self.assertTrue(empty["result"]["isError"])
        _, before, refused, *_ = talk(Old(backend()))
        self.assertEqual({t["name"] for t in before["result"]["tools"]}, {"ashen_"+a for a in agent.ACTIONS})
        self.assertTrue(refused["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
