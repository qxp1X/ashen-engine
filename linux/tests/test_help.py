"""Checks for help in plain words: ./run.sh agent describe "how do I ...", the calls on `s`, and errors that name the next step.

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
    ("can it edit my holiday video", None, ""),
    ("bring in a 3d model from blender", "agent_bring", "MODELS.md"),
    ("make a film from a folder of pictures", "agent_film_FOLDER", "LINUX.md agent_film"),
    ("keep the speaker in focus", "--subject camera.subject", "LINUX.md"),
    ("render the bridge without pngs", "run.sh_full_--no-pngs", "LINUX.md"),
    ("sculpt a dragon", "agent_sculpt", "SCULPTING.md"),
    ("make a flag of cloth", "STUDIO.md examples/standard.py", ""),
    ("turn a drawing of a character into a figure that walks", "agent_bring", "PICTURES.md"),
    ("letters that stand in the scene", "s.text object.text", "s.title"),
    ("change one shot of my film", "agent_film filmed.shots", "LINUX.md"),
    ("slideshow from my holiday photos", "agent_film_FOLDER", "LINUX.md")]
SLIPS = {  # the same, typed in a hurry
    "how do I make a moovie": 0, "how do I see one pictrue befor rendering": 1, "how to joni several shtos": 2, "blurr the backgroud": 3,
    "make the backgruond shrap again": 4, "add musik": 5, "make a charcter speek": 6, "speak czehc": 7, "put a titel on the picture": 8,
    "use my own phtoo in a scene": 9, "load a blneder modle": 10, "make a persn wlak": 11, "slow moton or longre shot": 12, "chagne the time of day or skyy": 13,
    "rendr in 4k": 14, "60 fps please": 15, "use my nvdia card for encodign": 16, "why is it so sloow": 17, "it uses the cpu insted of the grahpics card": 18,
    "make leters glwo": 19, "rain or smoek": 20, "camrea moves aruond an object": 21, "cut betwen two camreas": 22, "make somthing shinny like metla": 23,
    "glas": 24, "where are my fiels": 25, "how do I stpo a rendr": 26, "hdr vidoe": 27, "turn a poto into a 3d palce": 28, "how many frmaes will it draw": 29,
    "smaler file for watsapp": 30, "transparant backgroud": 31, "can it edit my holliday vidoe": 32, "bring in a 3d modle from blendr": 33,
    "make a flim from a foldr of picturs": 34, "keep the speker in foucs": 35, "rendr the brigde without pngs": 36, "sclupt a dargon": 37, "make a falg of clohth": 38,
    "turn a darwing of a charcter into a figrue that walks": 39, "leters that stnad in the scene": 40, "chnage one shot of my flim": 41, "slidshow from my holiday phtoos": 42}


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
        if any(one["name"] in (t, t.replace("_", " ")) or t.endswith(".md") and one["name"].startswith(t) for t in targets.split()):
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
        self.assertGreaterEqual(first, 40, missed)
        self.assertGreaterEqual(listed, 42, missed)

    def test_slips_of_the_keyboard_change_little(self):
        self.assertEqual(sorted(SLIPS.values()), list(range(len(QUESTIONS))))
        first, listed, missed = score(SLIPS.items())
        self.assertGreaterEqual(first, 38, missed)
        self.assertGreaterEqual(listed, 40, missed)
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

    def test_what_arrives_here_is_offered_at_once(self):
        """The sentences about a Mac go from LINUX.md, and the refusals from the agent. Nothing in the help is changed."""
        import inspect
        from studio import agent, help
        caches = [f for f in vars(help).values() if hasattr(f, "cache_clear")]
        questions = {"sculpt a dragon": "agent sculpt", "make a flag of cloth": "examples/standard.py", "letters that stand in the scene": "s.text",
                     "turn a drawing of a character into a figure that walks": "agent bring", "turn a photo into a 3d place": "agent bring"}
        guide = (ROOT/"LINUX.md").read_text()
        def bare(function, real=inspect.getsource):
            return re.sub(r"if backend(?: and [^:]*)?: raise", "if False: raise", real(function))
        def lacking(on_code):
            with patch("inspect.getsource", side_effect=bare if on_code else inspect.getsource):
                for f in caches:
                    f.cache_clear()
                return {q: asked(q)[1] for q in questions}
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)
            for name in ("linux", "examples", "gpu", "takes", *(p.name for p in ROOT.glob("*.md") if p.name != "LINUX.md")):
                (copy/name).symlink_to(ROOT/name)
            try:
                with patch.object(help, "ROOT", copy):
                    # Sentences of the kind the guide has, whatever is left of them by the time this runs.
                    (copy/"LINUX.md").write_text(guide+"\n## More\n\n- Cloth from `studio.cloth` needs the Mac.\n- Letters, `s.text` and the shape `text`, need the Mac. Use `s.title`.\n")
                    before = lacking(False)
                    for question in ("make a flag of cloth", "letters that stand in the scene"):
                        one = before[question]["answers"][place(before[question], questions[question].replace(" ", "_"))]
                        self.assertIn("Mac", one["on_linux"], question)
                        self.assertNotIn("try", one)
                    (copy/"LINUX.md").write_text("\n".join(line for line in guide.splitlines() if line.startswith("|") or not help.ONLY_THERE.search(line)))
                    for question, result in lacking(True).items():
                        one = result["answers"][place(result, questions[question].replace(" ", "_"))]
                        self.assertIn("try", one, question)
                        self.assertNotIn("Mac", json.dumps([a.get("on_linux", "") for a in result["answers"]]), question)
                        self.assertNotIn("on_linux", result, question)
            finally:
                for f in caches:
                    f.cache_clear()

    def test_models_come_in_though_pictures_do_not(self):
        """One action can be open for one kind of file and closed for another."""
        from studio import help
        now = backend()
        source = ("def run(action, params, backend=None):\n    if action == 'bring':\n        if backend and not backend.models: raise Problem('action', 'Models on a Mac')\n"
                  "        if backend: raise Problem('picture', 'Pictures on a Mac')\n")
        try:
            with patch("inspect.getsource", return_value=source):
                help.turned_away.cache_clear()
                self.assertIsNone(help.turned_away("bring", now))
                self.assertIsNone(help.turned_away("bring", now, "model"))
                self.assertEqual(help.turned_away("bring", now, "picture"), "Pictures on a Mac")
        finally:
            help.turned_away.cache_clear()
        if help.turned_away("bring", now, "model") is None:
            self.assertEqual(asked("bring in a 3d model from blender")[1]["answers"][0]["try"], "./run.sh agent bring robot.glb")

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


class Errors(unittest.TestCase):
    """Each row of the table: the old fields stay as they were, and `next` has the next step."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()

    def fails(self, *argv, script=False):
        (status, new), (_, old) = (run(argv, script=script, on=on) for on in (backend(), Old(backend())))
        new, old = json.loads(new), json.loads(old)
        self.assertEqual(status, 1)
        self.assertEqual({k: new[k] for k in old}, old)
        self.assertEqual(list(new)[:3], ["error", "path", "message"])
        return new

    def shot(self, body, top=""):
        file = self.folder/"mine.py"
        file.write_text(f"{top}def build(s, t):\n    {body}\n")
        return self.fails(file, "inspect", script=True)

    def test_a_call_that_does_not_exist(self):
        for body, near in (("s.lampp((0, 0, 1))", "s.lamp("), ("s.sphere((0, 0, 1))", 's.add("sphere"'), ("s.sun(power=3)", "s.light(")):
            said = self.shot(body)
            self.assertIn(near, said["next"])
            self.assertIn(f"mine.py, line 2: {body}", said["where"])
        far = self.shot("s.zzzz()")["next"]
        self.assertNotIn("Did you mean", far)
        self.assertIn("s.camera", far)

    def test_wrong_arguments_in_a_shot(self):
        said = self.shot('s.add("sphere", colour="#ffffff")')
        self.assertIn("takes color, not colour", said["next"])
        self.assertIn("for example s.add(", said["next"])
        self.assertEqual(said["line"], 2)
        self.assertIn("s.camera(eye, target", self.shot("s.camera()")["next"])
        self.assertIn("air was 60. It takes 0 to 50", self.shot("s.light(air=60)")["next"])
        said = self.shot('s.add("spher")')["next"]
        self.assertIn("Did you mean sphere", said)
        self.assertIn("cylinder", said)
        self.assertIn("name of its own", self.shot('s.add("box", name="a"); s.add("box", name="a")')["next"])
        self.assertIn("beside it", self.shot("import no_such_module")["next"])

    def test_the_line_is_named_also_inside_a_helper(self):
        said = self.shot("look(s)", "def look(s):\n    s.person(height=9)\n\n\n")
        self.assertIn("mine.py, line 2: s.person(height=9)", said["where"])
        self.assertIn("height was 9. It takes a number from 1.35 to 2.25", said["next"])

    def test_a_mistake_in_their_own_code_keeps_its_reason(self):
        said = self.shot("x = 1/0")
        self.assertEqual(said["message"], "division by zero")
        self.assertIn("line 2: x = 1/0", said["where"])
        self.assertNotIn("next", said)
        self.assertIn("line 1", self.shot("pass", "def broken(:\n")["where"])

    def test_an_option_at_the_wrong_command(self):
        said = self.fails("preview", "start", "--codec", "hevc")["next"]
        self.assertIn("belongs to render", said)
        self.assertIn("./run.sh agent render start --codec", said)
        self.assertIn("ASHEN_ENCODER", self.fails("render", "start", "--encoder", "auto")["next"])
        self.assertIn("Bridge", self.fails("render", "start", "--png-level", "1")["next"])
        self.assertIn("--samples", self.fails("render", "start", "--sampels", "1")["next"])
        self.assertNotIn("Did you mean", self.fails("render", "start", "--frames", "10")["next"])

    def test_names_that_are_not_there(self):
        self.assertIn("Did you mean halo", self.fails("preview", "hallo")["next"])
        self.assertIn("orb", self.fails("frame", "start", "--subject", "orbb")["next"])
        self.assertIn("Did you mean hero.head", self.fails("frame", "person", "--subject", "hero.heaad")["next"])
        said = self.fails("validate", "reverse", "--patch", '{"cuts":[{"at":1,"view":"detial"}]}')["next"]
        self.assertIn("Did you mean detail", said)
        self.assertIn("camera, detail", said)
        self.assertIn("lightkeeper", self.fails("watch", "no-such-film")["next"])
        self.assertIn("Did you mean focus", self.fails("describe", "camera", "focuss")["next"])
        self.assertIn("Did you mean preview", self.fails("preveiw", "start")["next"])

    def test_a_shot_of_a_film_that_is_not_there(self):
        from studio import agent
        from studio.schema import Problem
        known = Problem("near", "Give a second of the film or a shot: dawn, boat, night")
        with patch.object(agent.films, "advance", side_effect=known):
            self.assertIn("Did you mean boat", self.fails("film", "lightkeeper", "--near", "baot")["next"])

    def test_a_value_out_of_range(self):
        said = self.fails("validate", "start", "--patch", '{"camera":{"fov":400}}')["next"]
        self.assertIn("400", said)
        self.assertIn("3 to 140", said)
        said = self.fails("preview", "start", "--at", "99")["next"]
        self.assertIn("99", said)
        self.assertIn("between 0 and 4", said)
        self.assertIn("1080x1350", self.fails("preview", "start", "--size", "3k")["next"])
        self.assertIn("setting of the material", self.fails("validate", "start", "--patch", '{"objects":{"orb":{"colour":"#ffffff"}}}')["next"])
        self.assertIn("128", self.fails("preview", "start", "--subframes", "500")["next"])

    def test_missing_and_unreadable_files(self):
        (self.folder/"scene.json").write_text('{"version": "1",\n "duration": 2,,}')
        said = self.fails("preview", self.folder/"scen.json")["next"]
        self.assertIn(str(self.folder/"scen.json"), said)
        self.assertIn(f"Did you mean {self.folder/'scene.json'}", said)
        self.assertIn("examples/start.json", said)
        said = self.fails("preview", "not-here.json")["next"]
        self.assertIn(str(Path.cwd()/"not-here.json"), said)
        self.assertIn("relative path starts at", said)
        self.assertIn(".py file", self.fails(self.folder/"gone.py", script=True)["next"])
        said = self.fails("preview", self.folder/"scene.json")
        self.assertEqual(said["file"], str(self.folder/"scene.json"))
        self.assertIn("line 2, column", said["next"])
        self.assertIn("--patch", self.fails("validate", "start", "--patch", '{"a":')["next"])
        self.assertIn(f"{self.folder}/no.png", self.shot(f's.picture("{self.folder}/no.png")')["next"])
        if self.fails("bring", self.folder/"no.glb")["path"] == "model":
            self.assertIn("A model is a .glb", self.fails("bring", self.folder/"no.glb")["next"])
        self.assertIn("is a folder", self.fails("validate", "start", "--patch", f"@{self.folder}")["next"])

    def test_the_text_of_a_broken_file_is_not_repeated(self):
        secret = self.folder/"keys.json"
        secret.write_text('{"token": "hunter2-hunter2",,}')
        self.assertNotIn("hunter2", json.dumps(self.fails("validate", "start", "--patch", f"@{secret}")))

    def test_only_on_a_mac(self):
        for quality in ("cinema", "master"):
            self.assertIn("--quality high", self.fails("preview", "start", "--quality", quality)["next"])
        self.assertIn("--codec hevc", self.fails("render", "start", "--codec", "hdr")["next"])
        from studio import help
        for action in [a for a in ("bring", "sculpt") if help.turned_away(a, backend())]:
            said = self.fails(action, "dragon")["next"]
            self.assertIn("You did nothing wrong", said)
            self.assertIn("s.add", said)

    def test_advice_that_fails_leaves_the_error(self):
        from studio import advice
        with patch.object(advice.Case, "advice", side_effect=RuntimeError):
            status, text = run(["preview", "hallo"])
        self.assertEqual((status, json.loads(text)["path"]), (1, "scene"))
        self.assertNotIn("next", json.loads(text))

    def test_the_launcher_points_to_shot_and_agent(self):
        file = self.folder/"mine.py"
        file.write_text("def build(s, t):\n    s.add('box')\n")
        launch = lambda *a: subprocess.run([sys.executable, "-I", "-B", "linux/main.py", *map(str, a)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        done = launch("script", file)
        self.assertEqual((done.returncode, done.stdout), (0, ""))
        self.assertIn(f"./run.sh shot {file}", done.stderr)
        file.write_text(file.read_text()+'\nif __name__ == "__main__":\n    print("drawn")\n')
        done = launch("script", file)
        self.assertEqual((done.stdout, done.stderr), ("drawn\n", ""))
        if (ROOT/"Ashen Bridge/Bridge").is_dir():
            done = launch("render", "start")
            self.assertEqual(done.returncode, 2)
            self.assertIn("./run.sh agent render start", done.stderr)


if __name__ == "__main__":
    unittest.main()
