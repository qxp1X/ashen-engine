"""Checks for questions in plain words, ./run.sh agent describe "how do I ...", and for errors that name the next step.

Every line that can be an answer is held to the program: it is read and checked, and nothing is drawn.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import ast
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
MAC = "a Mac"                                        # the answer has to say that this needs a Mac
# Each question with all that is right as the first answer.
QUESTIONS = [
    ("how do I make a movie", "render film FILMS.md"),
    ("how do I see one picture before rendering", "preview"),
    ("how to join several shots", "film filmed.shots FILMS.md"),
    ("blur the background", "--aperture camera.focus --focus shot.focus filmed.focus STUDIO.md#film-and-focus"),
    ("make the background sharp again", "--aperture --focus camera.focus shot.focus filmed.focus STUDIO.md#film-and-focus"),
    ("add music", "--soundtrack score filmed.sound SOUND.md SOUNDTRACK"),
    ("make a character speak", "dialogue ASHEN_SPEECH person.speech PERFORMANCE.md SOUND.md#dialogue-and-room-sound LINUX.md#spoken-lines"),
    ("speak czech", "ASHEN_SPEECH LINUX.md#spoken-lines"),
    ("put a title on the picture", "s.title filmed.titles shot.titles FILMS.md#titles"),
    ("use my own photo in a scene", "object.picture s.picture STUDIO.md#letters-and-pictures"),
    ("load a blender model", "bring MODELS.md"),
    ("make a person walk", "s.person person.motion person.route CHARACTERS.md#direct-a-route MOVEMENT.md"),
    ("slow motion or longer shot", "scene.duration scene.tracks shot.seconds DURATION"),
    ("change the time of day or sky", "light.zenith light.horizon light.direction s.light SKY"),
    ("render in 4k", "--size filmed.size STUDIO.md#a-4k60-shot"),
    ("60 fps", "--fps filmed.fps STUDIO.md#a-4k60-shot"),
    ("use my nvidia card for encoding", "ASHEN_ENCODER"),
    ("why is it so slow", "--quality --subframes --size LINUX.md#render-times"),
    ("it uses the cpu instead of the graphics card", "ASHEN_RENDERER run:doctor LINUX.md#nvidia-gpus-on-google-colab-and-in-containers LINUX.md#if-something-stops"),
    ("make letters glow", "material.emission s.title s.text object.text STUDIO.md#letters-and-pictures"),
    ("rain or smoke", "object.shape s.add"),
    ("camera moves around an object", "s.orbit scene.tracks"),
    ("cut between two cameras", "scene.cuts scene.views DIRECTING.md"),
    ("make something shiny like metal", "material.metallic material.roughness OPTICS.md#choose-a-surface s.add"),
    ("glass", "example:glass material.transmission OPTICS.md"),
    ("where are my files", "takes STUDIO.md#output"),
    ("how do I stop a render", "film.stop"),
    ("hdr video", MAC),
    ("turn a photo into a 3d place", "bring object.place s.place PICTURES.md#a-whole-picture-as-a-place"),
    ("how many frames will it draw", "--dry-run STUDIO.md#overrides-and-planning"),
    ("smaller file for whatsapp", "--codec --size"),
    ("transparent background", None),
    ("can it edit my holiday video", "film shot.scene filmed.shots FILMS.md"),
    ("bring in a 3d model from blender", "bring MODELS.md"),
    ("make a film from a folder of pictures", "film FILMS.md#make-a-video-from-a-folder-of-pictures"),
    ("keep the speaker in focus", "camera.focus shot.focus filmed.focus FILMS.md#who-stays-sharp"),
    ("render the bridge without pngs", "run:full-no-pngs LINUX.md#bridge"),
    ("sculpt a dragon", "sculpt SCULPTING.md"),
    ("make a flag of cloth", "STUDIO.md#swarms-and-cloth example:standard LINUX.md#cloth-and-strands"),
    ("turn a drawing of a character into a figure that walks", "bring PICTURES.md"),
    ("letters that stand in the scene", "s.text object.text LINUX.md#solid-letters STUDIO.md#letters-and-pictures"),
    ("change one shot of my film", "film filmed.shots film.set FILMS.md"),
    ("slideshow from my holiday photos", "film FILMS.md#make-a-video-from-a-folder-of-pictures"),
    ("how do I give my character long curly hair", "SCULPTING.md person.cut person.locks sculpt"),
    ("carve a face to look like my own photo", "SCULPTING.md#make-it-look-like-a-picture sculpt sculpt.set"),
    ("my sculpture should wave its arm", "sculpt.move object.do SCULPTING.md#make-it-move SCULPTING.md#put-its-hands-and-feet-somewhere s.sculpt"),
    ("big golden letters standing on the floor", "s.text object.text LINUX.md#solid-letters STUDIO.md#letters-and-pictures"),
    ("keep whoever is talking sharp by itself", "camera.focus shot.focus filmed.focus FILMS.md#who-stays-sharp"),
    ("let the lens follow the car as it drives off", "camera.focus shot.focus filmed.focus FILMS.md#who-stays-sharp STUDIO.md#film-and-focus LINUX.md#quality"),
    ("why does my imported robot show up lying on its side", "MODELS.md bring.set"),
    ("play the run animation inside my fbx file", "object.clip s.model MODELS.md#use-it-in-a-scene"),
    ("have a line read aloud by a computer voice", "dialogue ASHEN_SPEECH SOUND.md#dialogue-and-room-sound LINUX.md#spoken-lines"),
    ("save disk space when I draw the bridge flight", "run:full-no-pngs LINUX.md#bridge"),
    ("encode faster with my rtx card", "ASHEN_ENCODER"),
    ("glue three clips into one film with a fade between", "film shot.fade filmed.shots FILMS.md#write-the-list"),
    ("fly the camera into an old photograph", "bring object.place s.place shot.camera PICTURES.md#a-whole-picture-as-a-place"),
    ("write down every change I make to a scene in a log", "ASHEN_EDIT_LOG"),
    ("my movie shimmers, can I measure it", "run:flicker"),
    ("check my finished movie for mistakes", "watch FILMS.md#watch-any-movie FILMS.md#what-it-notices STUDIO.md#verify-a-take"),
    ("make it draw on the processor only", "ASHEN_RENDERER"),
    ("light a street with many small lamps", "scene.lamps s.lamp STUDIO.md#lamps lamp"),
    ("I want footsteps when she walks", "--footsteps SOUND.md#follow-a-character shot.footsteps"),
    ("redo only the second shot and leave the others", "film film.set filmed.shots FILMS.md"),
    ("how can I put freckles and skin pores on a face", "SCULPTING.md#skin SCULPTING.md#start-with-a-person sculpt"),
    ("turn the sun into moonlight", "light.color light.power light.zenith s.light light.stars"),
    ("which frame rates can I use", "--fps filmed.fps STUDIO.md#render-at-120-fps capabilities"),
    ("shrink the movie so I can send it by mail", "film.final --codec --size filmed.size filmed.codec"),
    ("hang a poster on the wall", "s.picture object.picture STUDIO.md#letters-and-pictures"),
    ("a television that plays a clip", "s.picture object.picture object.glow STUDIO.md#letters-and-pictures"),
    ("undo my last change to the scene", "edit STUDIO.md#edit-without-losing-a-take read"),
    ("start with a finished woman and change her coat", "sculpt SCULPTING.md sculpt.start"),
    ("the picture is too dark", "--exposure light.power light.ambient s.light"),
    ("ten thousand birds in the sky", "s.swarm STUDIO.md#swarms-and-cloth"),
    ("two people talking to each other", "person.speech dialogue PERFORMANCE.md s.person SOUND.md#dialogue-and-room-sound ASHEN_SPEECH"),
    ("sunbeams through dusty air", "light.air lamp.air STUDIO.md#lamps s.light"),
    ("let a ball drop and bounce", "object.drop DYNAMICS.md#drop-a-prop DYNAMICS.md"),
    ("put my company logo in the corner", "s.picture object.picture s.title shot.titles filmed.titles STUDIO.md#letters-and-pictures"),
    ("does it work without a graphics card", "ASHEN_RENDERER run:doctor LINUX.md"),
    ("make her nod and look left", "person.nod person.look"),
    ("add thunder at second three", "cues SOUND.md"),
    ("why is my scene so noisy and speckled", "--subframes --samples --quality"),
    ("put snowflakes in the air", "object.shape s.add s.swarm"),
    ("give the ball a rubber look", "material.roughness s.add"),
    ("start the movie with a fade from black", "shot.fade"),
    ("how do I use a different font for the solid letters", "object.font s.text LINUX.md#solid-letters LINUX.md#films-and-titles"),
    ("draw the final film in full quality", "film.final"),
    ("pause the robot's animation", "object.clip s.model MODELS.md"),
    ("give the statue blue eyes", "SCULPTING.md sculpt.set sculpt"),
    ("which scenes come with it", "guide"),
    ("can claude use this directly", "STUDIO.md#connecting-an-mcp-client"),
    ("move the sun behind the hills", "light.direction s.light"),
    ("make the lens wider", "camera.fov s.camera"),
    ("turn my sketch into a moving figure", "bring PICTURES.md"),
    ("say something in english with piper", "ASHEN_SPEECH dialogue LINUX.md#spoken-lines"),
    ("put curtains by the window", "STUDIO.md#swarms-and-cloth example:standard LINUX.md#cloth-and-strands"),
    ("sound of steps on gravel", "surfaces --footsteps SOUND.md"),
    ("check that my json is correct before drawing", "validate --dry-run"),
    ("how big can a model file be", "MODELS.md"),
    ("make the guy sit down on a bench", "person.route CHARACTERS.md#direct-a-route"),
    ("light comes only from candles", "scene.lamps s.lamp lamp STUDIO.md#lamps"),
    ("zoom in slowly on her face", "camera.fov scene.tracks camera.eye frame CHARACTERS.md#frame-a-portrait"),
    ("how do I export prores for davinci", "--codec filmed.codec"),
    ("play my own song under the movie", "clips score SOUND.md#add-recordings-or-revise-a-movie filmed.sound"),
    ("make a mug fall off the table", "object.drop DYNAMICS.md"),
    ("a wet street with reflections", "material.reflection s.water"),
    ("the imported model is tiny", "bring.height MODELS.md#set-it-right"),
    ("draw only a quick rough version", "--quality --size"),
    ("give the woman gray hair and wrinkles", "SCULPTING.md sculpt.set"),
    ("words that appear for two seconds at the start", "s.title filmed.titles shot.titles FILMS.md#titles"),
    ("where did it save the video", "takes STUDIO.md#output"),
    ("how do I talk to it from another program", "STUDIO.md#one-json-request STUDIO.md#connecting-an-mcp-client"),
    ("stars at night", "light.stars light.zenith"),
    ("write my own shader", "STUDIO.md#custom-metal MATERIAL SURFACE SKY"),
    ("put a robot from sketchfab in my scene", "bring MODELS.md object.model s.model"),
    ("everything looks blurry when the camera moves", "--shutter --subframes --aperture STUDIO.md#film-and-focus"),
    ("make a vertical video for tiktok", "scene.aspect filmed.aspect --size filmed.size ASPECT"),
    ("fix a face that looks too wide", "SCULPTING.md sculpt.set"),
    ("use two graphics cards", "ASHEN_EGL_DEVICE"),
]
SLIPS = {  # typed in a hurry
    "how do I make a moovie": "render film FILMS.md", "how to joni several shtos": "film", "blurr the backgroud": "--aperture", "add musik": "--soundtrack",
    "make a charcter speek": "dialogue", "speak czehc": "ASHEN_SPEECH", "put a titel on the picture": "s.title", "use my own phtoo in a scene": "object.picture",
    "load a blneder modle": "bring", "make a persn wlak": "person.motion", "chagne the time of day or skyy": "light.zenith", "rendr in 4k": "--size",
    "use my nvdia card for encodign": "ASHEN_ENCODER", "it uses the cpu insted of the grahpics card": "ASHEN_RENDERER", "rain or smoek": "object.shape",
    "camrea moves aruond an object": "s.orbit", "cut betwen two camreas": "scene.cuts", "make somthing shinny like metla": "material.metallic", "glas": "material.transmission",
    "where are my fiels": "takes", "how do I stpo a rendr": "film.stop", "how many frmaes will it draw": "--dry-run", "keep the speker in foucs": "camera.focus",
    "rendr the brigde without pngs": "run:full-no-pngs", "sclupt a dargon": "sculpt", "leters that stnad in the scene": "s.text", "slidshow from my holiday phtoos": "film"}
NOTHING = ("what is the weather in prague", "order a pizza", "translate my essay into french", "who is the president", "qwxz", "book a flight to london",
           "print my tax return", "play chess with me", "how tall is mount everest", "write me a poem about autumn", "transparent background")
# Chapters of LINUX.md that come with the guides of this wave. A name that is not there is passed over.
TO_COME = {"LINUX.md#movies", "LINUX.md#spoken-lines", "LINUX.md#if-something-stops"}


def backend():
    from studio.opengl import OpenGLStudio
    return OpenGLStudio()


class Plain:
    """The backend without its answers and advice: what agent.py does by itself."""

    def __init__(self, new):
        self.new = new

    def __getattr__(self, name):
        if name in ("ask", "advise", "tools", "tool", "spoken"):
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
    """Where in the answers one of these is, from 0, or None."""
    from studio import ask
    known = ask.entries(ONE)
    names = {known[t].name for t in targets.split() if t in known and known[t].kind != "guide"}
    guides = [t for t in targets.split() if ".md" in t]
    for i, one in enumerate(result["answers"]):
        if one["name"] in names or one["where"] == "guide" and any(one["read"] == g or one["read"].partition("#")[0] == g for g in guides):
            return i


ONE = None


def setUpModule():
    global ONE
    ONE = backend()


class Questions(unittest.TestCase):
    def test_a_beginner_is_led_to_the_right_thing(self):
        first, listed, missed = 0, 0, []
        for question, targets in QUESTIONS:
            result = asked(question)[1]
            if targets in (None, MAC):
                at = 0 if not result["answers"] and targets is None or targets and "Mac" in result.get("on_linux", "") else None
            else:
                at = place(result, targets)
            first, listed = first+(at == 0), listed+(at is not None)
            if at != 0:
                missed.append((question, [a["name"] for a in result["answers"]]))
        self.assertGreaterEqual(first, len(QUESTIONS)-5, missed)
        self.assertGreaterEqual(listed, len(QUESTIONS)-3, missed)

    def test_slips_of_the_keyboard_change_little(self):
        missed = [q for q, targets in SLIPS.items() if place(asked(q)[1], targets) != 0]
        self.assertLessEqual(len(missed), 3, missed)
        self.assertEqual(asked("blurr the backgroud")[1]["read_as"], {"blurr": "blur", "backgroud": "background"})

    def test_plurals_and_filler_change_nothing(self):
        names = lambda q: [a["name"] for a in asked(q)[1]["answers"]]
        self.assertEqual(names("blur background"), names("Hello, could you please tell me how I can blur the backgrounds?"))
        self.assertEqual(names("join shot"), names("how do I join the shots"))

    def test_what_does_not_fit_is_not_answered(self):
        for question in NOTHING:
            status, result = asked(question)
            self.assertEqual((status, result["answers"]), (0, []), question)
            self.assertIn("./run.sh agent describe", result["do"])

    def test_empty_and_endless_questions(self):
        for question, said in (("", "few words"), ("?!", "few words"), ("a"*401, "400")):
            status, result = asked(question)
            self.assertEqual((status, result["path"]), (1, "question"))
            self.assertIn(said, result["message"])

    def test_a_person_at_a_terminal_reads_text(self):
        from studio import agent
        class Terminal(io.StringIO):
            def isatty(self): return True
        with redirect_stdout(Terminal()) as out:
            self.assertEqual(agent.main(["describe", "blurr the background"], backend=ONE), 0)
        self.assertIn("1. --aperture", out.getvalue())
        self.assertIn("blurr → blur", out.getvalue())
        with redirect_stdout(Terminal()) as out:
            agent.main(["describe", "render", "fps"], backend=ONE)
        self.assertEqual(json.loads(out.getvalue())["field"], "fps")


class Knowledge(unittest.TestCase):
    def test_the_tables_name_what_is_here(self):
        from studio import ask
        known = ask.entries(ONE)
        named = {t.partition("=")[0] for line in ask.WORDS.strip().splitlines() for t in line.partition(" > ")[2].split() if not t.startswith("only:")}
        self.assertEqual({n for n in named if n not in known}-TO_COME, set())
        self.assertEqual({t for _, targets in QUESTIONS if targets and targets != MAC for t in targets.split() if t not in known}-TO_COME, set())
        fields = {*ask.CHANGES, *ask.FILMED, *(k for k in ask.ABOUT if not k.startswith(("option.", "example.")))}
        self.assertEqual({n for n in fields if n not in known}, set())
        self.assertEqual({k for k in ask.ABOUT if k.startswith("example.") and k.replace(".", ":") not in known}, set())
        self.assertEqual({k for k in ask.ABOUT if k.startswith("option.") and k[7:] not in known and "--"+k[7:] not in known}, set())
        self.assertEqual({k for k in ask.LINES if k not in known}, set())

    def test_the_settings_are_real(self):
        from studio import ask, speech
        import encode, gl
        code = "".join(p.read_text() for p in (ROOT/"linux").rglob("*.py") if "tests" not in p.parts and p.name != "ask.py")
        for name in ask.SETTINGS:
            self.assertIn(name, code)
        self.assertEqual(set(ask.SETTINGS["ASHEN_RENDERER"][0]), set(gl.RENDERERS))
        self.assertLessEqual(set(ask.SETTINGS["ASHEN_ENCODER"][0]), set(encode.ENCODERS))
        for value in ask.SETTINGS["ASHEN_SPEECH"][0]:
            with patch.dict("os.environ", ASHEN_SPEECH=value):
                self.assertEqual(speech.mode(), value)

    def test_what_a_backend_does_not_draw_gives_no_line(self):
        """The answers follow the program. Nothing in them has to be changed when a backend learns something."""
        from studio import ask
        class Less(type(ONE)):
            sculpts = pictures = False
        class More(type(ONE)):
            sculpts = pictures = True
        for question, key in (("sculpt a dragon", "sculpt"), ("turn a photo into a 3d place", "bring"), ("slideshow from my holiday photos", "film")):
            for kind in (Less, More):
                one = next(a for a in ask.ask(question, backend=kind())["answers"] if a["name"] == "agent "+key)
                self.assertEqual("try" in one, kind is More, question)
                self.assertEqual("does not draw" in one.get("on_linux", ""), kind is Less, question)
                self.assertEqual("Draw round" in one.get("on_linux", ""), kind is More and key == "bring", question)
        self.assertIn("try", ask.ask("load a blender model", backend=Less())["answers"][0])

    def test_what_needs_a_mac_says_so_and_what_comes_closest(self):
        for question, closest in (("hdr video", "--codec hevc"), ("cinema quality", "--quality high"), ("metalfx upscaling", "--quality standard")):
            said = asked(question)[1]["on_linux"]
            self.assertIn("Mac", said)
            self.assertIn(closest, said)
        self.assertNotIn("on_linux", asked("blur the background")[1])

    def test_a_guide_that_changes_changes_the_answer(self):
        from studio import ask
        caches = [f for f in vars(ask).values() if hasattr(f, "cache_clear")]
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp)
            for name in ("linux", "examples", "gpu", "mac", *(p.name for p in ROOT.glob("*.md") if p.name != "FILMS.md")):
                (copy/name).symlink_to(ROOT/name)
            (copy/"EXTRAS.md").write_text("# Extras\n\n## Knitting patterns\n\nKnit a jumper for a robot with `./run.sh doctor`.\n")
            try:
                with patch.object(ask, "ROOT", copy):
                    for f in caches:
                        f.cache_clear()
                    self.assertTrue(asked("knitting patterns")[1]["answers"][0]["name"].startswith("EXTRAS.md, Knitting"))
                    self.assertFalse([a for a in asked("how to join several shots")[1]["answers"] if a["name"].startswith("FILMS.md")])
            finally:
                for f in caches:
                    f.cache_clear()
        self.assertEqual(asked("knitting patterns")[1]["answers"], [])

    def test_nothing_is_opened_sent_or_written(self):
        """The whole command, watched from inside."""
        watch = """
import sys
seen = []
def look(event, args):
    if event == "open" and (isinstance(args[1], str) and set(args[1]) & set("wax+")) or event.startswith(("socket.", "subprocess.", "os.exec", "os.fork", "os.posix_spawn", "os.mkdir", "os.remove", "os.rename")):
        seen.append((event, str(args[:2])))
    if event == "ctypes.dlopen" and "GL" in str(args[0]):
        seen.append((event, str(args[0])))
sys.path.insert(0, "linux")
import main
sys.addaudithook(look)
print(main.main(["agent", "describe", "how do I blur the background"]), seen, file=sys.stderr)
"""
        done = subprocess.run([sys.executable, "-I", "-B", "-c", watch], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(json.loads(done.stdout)["answers"][0]["name"], "--aperture")
        self.assertEqual(done.stderr.strip().splitlines()[-1], "0 []")


class Lines(unittest.TestCase):
    """Whatever can be an answer is checked, not only what these questions bring up."""

    def lines(self):
        from studio import ask
        class All(type(ONE)):
            sculpts = pictures = True                                      # also what this backend may not draw yet
        everything = All()
        known, asks = ask.entries(everything), [(k, None) for k in ask.entries(everything)]
        for line in ask.WORDS.strip().splitlines():
            for target in line.partition(" > ")[2].split():
                key, _, value = target.partition("=")
                if value and key in known:
                    asks.append((key, value))
        for key, value in dict.fromkeys(asks):
            shown = ask.answer(known[key], everything, [], value)
            if key == known[key].key:
                yield key, value, shown

    def test_every_answer_says_what_it_is_and_where_to_read_on(self):
        for key, _, one in self.lines():
            with self.subTest(key):
                self.assertTrue(one["about"] and one["where"])
                self.assertLess(len(one["about"]), 340)
                page, _, chapter = one["read"].partition("#")
                if page.startswith("./run.sh"):
                    self.assertEqual(run(shlex.split(page)[2:])[0], 0, page)
                else:
                    self.assertTrue((ROOT/page).is_file(), page)
                    if chapter:
                        from studio import ask
                        self.assertIn((page, chapter), [(c[0], c[2]) for c in ask.chapters()])

    def test_every_line_to_copy_is_understood(self):
        from studio import agent, film
        checked, plans = 0, 0
        for key, value, shown in self.lines():
            if "try" not in shown:
                continue
            line = shown["try"]
            with self.subTest(key, line=line):
                checked += 1
                if value and value not in ("FOLDER", "MOVIE"):
                    self.assertIn(value, line)
                words = [w for w in shlex.split(line, comments=True) if not re.match(r"ASHEN_\w+=", w)]
                if words[0] == "ls":
                    self.assertEqual(ROOT/words[-1], agent.TAKES)
                    continue
                self.assertEqual(words[0], "./run.sh")
                if "needs" not in shown:
                    for word in words[1:]:
                        if re.search(r"/|\.(json|py|glb|wav|mp4|png)$", word.lstrip("@")) and not word.startswith("{"):
                            self.assertTrue((ROOT/word.lstrip("@")).exists(), word)
                if words[1] not in ("agent", "shot"):
                    self.assertIn(f"  ./run.sh {words[1]}", (ROOT/"linux/run.sh").read_text())
                    continue
                if words[2] == "describe":
                    status, said = run(words[2:])
                    self.assertEqual(status, 0, said)
                    if " " in words[-1]:                                   # the chapter on asking shows a question
                        self.assertTrue(json.loads(said)["answers"])
                    else:
                        self.assertNotIn("asked", json.loads(said))
                    continue
                if words[2] in ("preview", "board", "render") and {"--patch"} & {*words} and "figure" not in line and "sculpture" not in line:
                    plans += 1                                             # the scene itself is checked too
                    status, said = run([*words[2:], "--dry-run"])
                    self.assertEqual(status, 0, said)
                    continue
                with patch.object(agent, "run", return_value={}) as reached:
                    status, said = run(words[2:], script=words[1] == "shot")
                self.assertEqual((status, reached.call_count), (0, 1), said)
                action, params = reached.call_args.args[:2]
                agent.validate(params, agent.inputs(action, words[1] == "shot", True, backend=ONE), "arguments")
                if action == "film" and "set" in params:
                    doc, change = json.loads((ROOT/"examples/lightkeeper/film.json").read_text()), dict(params["set"])
                    if isinstance(change.get("shots"), dict):
                        change["shots"] = film.by_name(doc, change["shots"])
                    agent.validate(agent.merge(doc, change), film.FILM, "film")
        self.assertGreater(checked, 250)
        self.assertGreater(plans, 25)

    def test_every_python_line_fits_its_call(self):
        """Each is bound to the arguments of its call. What needs no file of its own is run as well."""
        import inspect
        from studio import ask
        from studio.direct import Stage
        for name in ask.methods():
            with self.subTest(name):
                shown = ask.answer(ask.entries(ONE)["s."+name], ONE, [])
                self.assertEqual(shown["example"], ask.EXAMPLES[name])
                call = ast.parse(shown["example"], mode="eval").body
                inspect.signature(getattr(Stage, name)).bind(None, *call.args, **{k.arg: k.value for k in call.keywords})
                if name not in ("bring", "place", "sculpt", "model", "picture"):
                    exec(shown["example"], {"s": Stage(1, 4), "t": 1})

    def test_a_call_that_takes_a_file_says_so(self):
        for name in ("model", "picture"):
            self.assertIn("needs", next(a for a in asked({"model": "load a blender model", "picture": "use my own photo in a scene"}[name])[1]["answers"] if a["name"] == "s."+name))


class Exact(unittest.TestCase):
    def test_exact_requests_answer_as_without_help(self):
        from studio import agent, ask
        requests = [(), ("s",), *(("s."+name,) for name in ask.methods())]
        for name in (*agent.ACTIONS, *agent.SECTIONS):
            spec = agent.SECTIONS[name] if name in agent.SECTIONS else agent.inputs(name, backend=ONE)
            requests += [(name,), *((name, field) for field in spec["properties"])]
        for request in requests:
            new = run(["describe", *request], on=ONE)
            self.assertEqual(new, run(["describe", *request], on=Plain(ONE)), request)
            self.assertEqual(new[0], 0)
            self.assertNotIn("asked", json.loads(new[1]))
        self.assertGreater(len(requests), 250)
        self.assertEqual(run(["describe", "render fps"]), run(["describe", "render", "fps"]))
        self.assertEqual(run(["describe", "s.text(...)"]), run(["describe", "s.text"]))

    def test_over_mcp(self):
        from studio import agent
        def talk(on):
            say = lambda n, method, **params: json.dumps(dict(jsonrpc="2.0", id=n, method=method, params=params))
            sent = [say(1, "initialize"), '{"jsonrpc":"2.0","method":"notifications/initialized"}', say(2, "tools/list")]
            sent += [say(i, "tools/call", name="ashen_describe", arguments={"question": q}) for i, q in enumerate(("blur the background", "render fps", "s.add", ""), 3)]
            sent += [say(7, "tools/call", name="ashen_guide", arguments={"ask": "blur the background"}), say(8, "tools/call", name="ashen_validate", arguments={"scene": "start", "patch": {"camera": {"fov": 400}}}),
                     say(9, "tools/call", name="ashen_describe", arguments={"words": "blur"})]
            out = io.StringIO()
            with patch("sys.stdin", io.TextIOWrapper(io.BytesIO(("\n".join(sent)+"\n").encode()))), redirect_stdout(out):
                agent.serve(backend=on)
            return {r["id"]: r["result"] for r in map(json.loads, out.getvalue().splitlines())}
        new, old = talk(ONE), talk(Plain(ONE))
        said = lambda reply: json.loads(reply["content"][0]["text"])
        self.assertEqual(new[2]["tools"][:-1], old[2]["tools"], "the actions stay as they are")
        self.assertEqual(len(old[2]["tools"]), len(agent.ACTIONS))
        self.assertEqual(new[2]["tools"][-1]["name"], "ashen_describe")
        self.assertEqual(said(new[3])["answers"][0]["name"], "--aperture")
        self.assertEqual(said(new[3]), said(new[7]), "guide has the same answers")
        self.assertEqual(said(new[4]), json.loads(run(["describe", "render", "fps"])[1]))
        self.assertTrue(said(new[5])["call"].startswith("s.add("))
        self.assertTrue(new[6]["isError"] and new[9]["isError"] and old[3]["isError"])
        self.assertEqual({k: v for k, v in said(new[8]).items() if k != "do"}, said(old[8]))
        self.assertIn("fov was 400", said(new[8])["do"])


class Errors(unittest.TestCase):
    """The fields stay as they were, and `do` has the next step."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()

    def fails(self, *argv, script=False):
        (status, new), (_, old) = (run(argv, script=script, on=on) for on in (ONE, Plain(ONE)))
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
        for body, near in (("s.lampp((0, 0, 1))", "Closest is s.lamp("), ("s.sphere((0, 0, 1))", 's.add("sphere"'), ("s.sun(power=3)", "s.light("), ("s.zzzz()", "It has camera")):
            said = self.shot(body)
            self.assertIn(near, said["message"])
            self.assertIn(f"mine.py, line 2: {body}", said["where"])
        self.assertIn('s.add("sphere"', asked("s.sphere")[1]["message"])

    def test_mistakes_in_a_shot(self):
        for body, said in (('s.add("spher")', "Did you mean sphere?"), ('s.add("person")', "Use s.person("), ("import no_such_module", "beside it"),
                           ('s.add("box", name="a"); s.add("box", name="a")', "name of its own")):
            self.assertIn(said, self.shot(body)["do"])
        self.assertIn("line 1", self.shot("pass", "def broken(:\n")["where"])
        said = self.shot("look(s)", "def look(s):\n    s.person(height=9)\n\n\n")
        self.assertIn("mine.py, line 2: s.person(height=9)", said["where"], "also inside a helper")
        self.assertIn("height was 9. It takes a number from 1.35 to 2.25", said["do"])
        self.assertNotIn("do", self.shot("x = 1/0"), "a mistake in their own code keeps its reason")
        (self.folder/"none.py").write_text("x = 1\n")
        self.assertIn("def build(s, t)", self.fails(self.folder/"none.py", script=True)["do"])

    def test_an_option_at_the_wrong_command(self):
        for argv, said in ((["preview", "start", "--codec", "hevc"], "belongs to render"), (["preview", "start", "--codec", "hevc"], "./run.sh agent render start --codec hevc"),
                           (["render", "start", "--encoder", "auto"], "ASHEN_ENCODER=auto"), (["render", "start", "--png-level", "1"], "Bridge"),
                           (["render", "start", "--sampels", "1"], "--samples"), (["preview", "start", "--scale", "native"], "MetalFX"),
                           (["preview", "start", "--focus", "auto"], '"focus":"auto"'), (["render", "start", "--fps", "25"], '"fps": 25'), (["frame", "start"], "--subject orb")):
            self.assertIn(said, self.fails(*argv)["do"])
        self.assertNotIn("Did you mean", self.fails("render", "start", "--frames", "10")["do"])

    def test_the_bridge_options_are_real(self):
        from studio import advice
        code = (ROOT/"linux/bridge.py").read_text()
        for option in advice.BRIDGE:
            self.assertIn(f'"--{option}"', code)

    def test_names_that_are_not_there(self):
        for argv, said in ((["preview", "hallo"], "Did you mean halo"), (["preview", "examples/observatory.py"], "./run.sh shot"), (["frame", "start", "--subject", "orbb"], "Did you mean orb?"),
                           (["frame", "person", "--subject", "hero.heaad"], "Did you mean hero.head"), (["watch", "lightkeper"], "Did you mean lightkeeper"),
                           (["describe", "camera", "focuss"], "Did you mean focus"), (["preveiw", "start"], "Did you mean preview")):
            self.assertIn(said, self.fails(*argv)["do"])
        said = self.fails("validate", "reverse", "--patch", '{"cuts":[{"at":1,"view":"detial"}]}')["do"]
        self.assertIn("Did you mean detail?", said)
        self.assertIn("camera, detail", said)

    def test_a_value_out_of_range(self):
        for argv, *said in ((["validate", "start", "--patch", '{"camera":{"fov":400}}'], "400", "3 to 140"), (["preview", "start", "--size", "3k"], "1080x1350"),
                            (["validate", "start", "--patch", '{"objects":{"orb":{"colour":"#ffffff"}}}'], "setting of the material"), (["preview", "start", "--subframes", "500"], "128"),
                            (["preview", "start", "--at", "99", "--dry-run"], "at was 99", "duration")):
            for one in said:
                self.assertIn(one, self.fails(*argv)["do"])

    def test_missing_and_unreadable_files(self):
        (self.folder/"scene.json").write_text('{"token": "hunter2-hunter2",\n "duration": 2,,}')
        said = self.fails("preview", self.folder/"scen.json")["do"]
        self.assertIn(f"Did you mean {self.folder/'scene.json'}", said)
        self.assertIn("relative path starts at", self.fails("preview", "not-here.json")["do"])
        self.assertIn(".py file", self.fails(self.folder/"gone.py", script=True)["do"])
        said = self.fails("preview", self.folder/"scene.json")
        self.assertIn("line 2, column", said["do"])
        self.assertNotIn("hunter2", json.dumps(said), "a broken file may hold secrets")
        self.assertIn("--patch @FILE", self.fails("validate", "start", "--patch", '{"a":')["do"])
        self.assertIn(f"{self.folder}/no.png", self.shot(f's.picture("{self.folder}/no.png")')["do"])
        self.assertIn("A model is a .glb", self.fails("bring", self.folder/"no.glb")["do"])
        self.assertIn("is a folder", self.fails("validate", "start", "--patch", f"@{self.folder}")["do"])

    def test_only_on_a_mac(self):
        for quality in ("cinema", "master"):
            self.assertIn("Use --quality high here", self.fails("preview", "start", "--quality", quality)["do"])
        self.assertIn("Use --codec hevc here", self.fails("render", "start", "--codec", "hdr")["do"])

    def test_advice_that_fails_leaves_the_error(self):
        advice = import_module("studio.advice")
        with patch.object(advice.Case, "advice", side_effect=RuntimeError):
            self.assertEqual(run(["preview", "hallo"], on=ONE), run(["preview", "hallo"], on=Plain(ONE)))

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
            done = launch("preview", "start", "--at", "2")          # Bridge has a preview of its own
            self.assertEqual(done.returncode, 2)
            self.assertIn("./run.sh agent preview start --at 2", done.stderr)
            for mistake in (("preview", "--fps", "7"), ("still", "start")):
                done = launch(*mistake)
                self.assertEqual((done.returncode, "run.sh agent" in done.stderr), (2, False), mistake)


if __name__ == "__main__":
    unittest.main()
