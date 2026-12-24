"""What only the Mac draws stops with a message on Linux. It must not go missing unseen."""
import json
from pathlib import Path
import re
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SHOT = '''
{hooks}
def build(s, t):
    s.camera((0, -5, 2), (0, 0, .5), 45)
    s.add("sphere", "#c08040", (0, 0, .5), .5, tag=1)
    {more}
'''


class OnlyMac(unittest.TestCase):
    def ask(self, source, script=False, action="preview", **options):
        """Returns the error of a plan, or the plan."""
        from studio import agent
        from studio.opengl import OpenGLStudio
        try:
            return agent.run(action, {"dry_run": True, **options, **({} if script else {"scene": source})},
                             source if script else None, backend=OpenGLStudio())["plan"]
        except Exception as error:
            return agent.failure(error)

    def shot(self, hooks="", more="pass", text=None):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "shot.py"
        path.write_text(text or SHOT.format(hooks=hooks, more=more))
        return path

    def test_a_scene_with_lamps_names_the_field(self):
        scene = json.loads((ROOT / "examples/start.json").read_text())
        lamps = {"bulb": {"position": [0, -1, 2]}}
        for action in ("preview", "board", "render"):
            for options in ({}, {"quality": "film"}, {"area_light": "disk"}):
                error = self.ask({**scene, "lamps": lamps}, action=action, **options)
                self.assertEqual(error["path"], "lamps")
                self.assertRegex(error["message"], "only the Mac.*Take the lamps out")
        for plain in (scene, {**scene, "lamps": {}}):
            self.assertIn("quality", self.ask(plain))

    def test_lamps_of_a_shot_stop_the_drawing(self):
        """s.lamp() is only known once build() has run. Both renderers ask flatten() for every new pose."""
        from studio.direct import Script
        from studio.flatten import LAMPS, flatten
        for more, stops in (("s.lamp((0, -1, 2))", True), ("pass", False)):
            scene, _ = Script(self.shot(more=more)).frame(0)
            if stops:
                with self.assertRaises(ValueError) as refused:
                    flatten(scene)
                self.assertEqual(str(refused.exception), LAMPS)
            else:
                self.assertGreater(len(flatten(scene)[0]), 0)

    def test_a_shot_names_its_hook(self):
        for hooks, path, words in (
                ('MATERIAL = "base *= .5f;"', "MATERIAL", "has a MATERIAL hook"),
                ('GLSL_MATERIAL = "base *= .5;"', "GLSL_MATERIAL", "has a MATERIAL hook"),
                ('SURFACE = "if (tag == 1.f) mark = 1.f;"', "SURFACE", "sets mark"),
                ('SURFACE = "clear += .5f;"', "SURFACE", "sets clear"),
                ('GLSL_SURFACE = "clear = .5;"', "GLSL_SURFACE", "sets clear")):
            with self.subTest(hooks):
                error = self.ask(self.shot(hooks), script=True)
                self.assertEqual(error["path"], path)
                self.assertRegex(error["message"], f"{words}.*only the Mac.*GLSL_")

    def test_other_hooks_draw_as_before(self):
        for hooks in ("", 'SURFACE = "rgb *= .5f; // mark = 1.f"', 'SURFACE = "if (clear == 0.f) rgb *= .5f;"',
                      'SURFACE = "float mark = .5f; rgb *= mark;"', 'SURFACE = "glass.clear = 1.f;"',
                      'MATERIAL = "/* nothing yet */"',
                      'POST = "color += mark;"',  # nothing sets it here, so it is 0 on the Mac too
                      'MATERIAL = "clear = .5f;"\nGLSL_MATERIAL = ""',  # the author wants it without, on Linux
                      'SURFACE = "clear = .5f;"\nGLSL_SURFACE = "rgb *= .5;"'):
            with self.subTest(hooks):
                self.assertIn("quality", self.ask(self.shot(hooks), script=True))

    def test_no_example_stops_here(self):
        """Every scene and shot of the repository that made a plan on Linux still does."""
        from studio import agent
        from studio.direct import Script
        for name in agent.BUILTINS:
            self.assertNotIn("lamps", json.loads((ROOT / f"examples/{name}.json").read_text()), name)
        for path in sorted((ROOT / "examples").glob("*.py")):
            if "def build(" in path.read_text():
                self.assertIsNone(Script(path).only_mac, path.name)

    def test_the_veil_of_the_guide_stops(self):
        """The example for MATERIAL in STUDIO.md was drawn as a solid ball in a dark room."""
        guide = (ROOT / "STUDIO.md").read_text()
        text = next(block for block in re.findall(r"```python\n(.*?)```", guide, re.S) if "MATERIAL =" in block)
        self.assertEqual(self.ask(self.shot(text=text), script=True)["path"], "MATERIAL")


if __name__ == "__main__":
    unittest.main()
