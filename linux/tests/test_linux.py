"""Checks for the headless Linux backend. Run with ./run.sh test."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

LINUX = Path(__file__).resolve().parents[1]
ROOT = LINUX.parent
ORIGINAL = ROOT / "Ashen Core" / "src" / "ashen_core"


REFERENCE = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import gl
gl.install()
import numpy as np
from ashen_core import Renderer
from ashen_core.examples import SCENES
with Renderer(320, 180) as r:
    np.save(sys.argv[3], r.render(*SCENES["meridian"](2.5)))
"""


def original_render(path):
    """Render with the untouched rc6 Core package in a separate interpreter."""
    import subprocess
    subprocess.run([sys.executable, "-I", "-B", "-c", REFERENCE, str(LINUX), str(ORIGINAL.parent), str(path)],
                   check=True)
    return np.load(path)


class Launcher(unittest.TestCase):
    def test_starts_without_execute_permission(self):
        """A ZIP extracted on Windows loses it. bash run.sh still has to reach linux/run.sh."""
        import shutil
        import subprocess
        with tempfile.TemporaryDirectory() as folder:
            for name in ("run.sh", "linux/run.sh"):
                copy = Path(folder) / name
                copy.parent.mkdir(exist_ok=True)
                shutil.copyfile(ROOT / name, copy)
                copy.chmod(0o644)
            done = subprocess.run(["bash", "run.sh", "help"], cwd=folder, capture_output=True, text=True, timeout=20)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertIn("Ashen for Linux", done.stdout)


class Translation(unittest.TestCase):
    def test_metal_snippets(self):
        from studio.direct import metal_to_glsl
        text = metal_to_glsl("float3 bloom = 0; float2 q = in.position.xy; "
                             "float3 c = image.read(uint2(1,2)).rgb; half h = .5h; float4x4 m;")
        self.assertIn("vec3 bloom = vec3(0);", text)
        self.assertIn("vec2 q = fragIn.position.xy;", text)
        self.assertIn("imageRead(uvec2(1,2))", text)
        self.assertIn("float h = .5;", text)
        self.assertIn("mat4 m;", text)

    def test_glsl_hooks_win(self):
        from studio.direct import shader
        source = shader({"SKY": "sky = float3(1);", "GLSL_SKY": "sky = vec3(0.5);"})
        self.assertIn("sky = vec3(0.5);", source)
        self.assertNotIn("float3(1)", source)


class CoreRenderer(unittest.TestCase):
    def test_doctor(self):
        from ashen_core.cli import main
        self.assertEqual(main(["doctor"]), 0)

    def test_matches_original_renderer(self):
        """The Metal port and the original rc6 GLSL renderer agree on Meridian House."""
        from ashen_core import Renderer
        from ashen_core.examples import SCENES
        with Renderer(320, 180) as linux:
            ours = linux.render(*SCENES["meridian"](2.5)).astype(float)
        with tempfile.TemporaryDirectory() as folder:
            theirs = original_render(Path(folder) / "rc6.npy").astype(float)
        self.assertEqual(ours.shape, (180, 320, 3))
        self.assertLess(np.abs(ours - theirs).mean(), .5)

    def test_reflection_and_samples(self):
        from ashen_core import Renderer
        from ashen_core.examples import SCENES
        scene, camera = SCENES["meridian"](1.0)
        with Renderer(64, 36, 256, samples=1) as r:
            single = r.render(scene, camera)
        with Renderer(64, 36, 256, samples=4) as r:
            multi = r.render(scene, camera)
            self.assertEqual(r.device["backend"], "OpenGL")
        self.assertGreater(np.ptp(single), 32)
        self.assertLess(np.abs(single.astype(float) - multi).mean(), 12)


class Shots(unittest.TestCase):
    def test_observatory_hooks_compile_and_draw(self):
        from ashen_core import Renderer
        from studio.direct import Script
        shot = Script(str(ROOT / "examples" / "observatory.py"))
        scene, camera = shot.frame(3.0)
        with Renderer(160, 90, 256, 1, source=shot.source) as r:
            rgb = r.render(scene, camera)
        luma = rgb @ [.2126, .7152, .0722]
        self.assertGreater(luma.std(), 10)
        self.assertGreater(np.percentile(luma, 95), 80)

    def test_swarm_matches_single_objects(self):
        """A swarm draws like the same copies added one by one, and hooks can read in.local."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        from studio.swarm import turns
        places = np.array([(-1.2, 0, .6), (0, .5, .9), (1.3, -.2, .5)])
        sizes, angles = np.array([(.5, .4, .6), (.7, .7, .3), (.3, .6, .5)]), np.radians([10, 75, 200])
        spin = turns(np.tile([0, 0, 1.], (3, 1)), angles)
        crowd, single = Stage(0, 1), Stage(0, 1)
        crowd.swarm("box", places, spin, sizes, "#cc7722", name="crowd", metallic=.3, emission=.1)
        for place, size, angle in zip(places, sizes, np.degrees(angles)):
            single.add("box", "#cc7722", place, size, (0, 0, angle), metallic=.3, emission=.1)
        for stage in (crowd, single):
            stage.camera((0, -5, 2), (0, 0, .5), 45)
            stage.water(0, 20)
        source = shader({"SURFACE": "rgb *= .5+.5*abs(in.local);"})
        for options in ({}, {"source": source}):
            with Renderer(160, 90, 256, 1, **options) as r:
                a, b = (r.render(s.scene, s.view).astype(int) for s in (crowd, single))
            self.assertGreater(a.std(), 10)
            self.assertLess(np.abs(a-b).mean(), .05)

    def test_move_hook_moves_only_its_tag(self):
        """Lifting tag 1 in the vertex shader matches lifting the object itself."""
        from ashen_core import Renderer
        from studio.direct import Stage, shader
        def stage(height):
            s = Stage(0, 1)
            s.camera((0, -5, 2), (0, 0, .5), 45)
            s.add("box", "#cc7722", (-.8, 0, height), .5, tag=1, shadow=False)
            s.add("box", "#2277cc", (.8, 0, .2), .5, tag=2, shadow=False)
            return s.scene, s.view
        source = shader({"MOVE": "if (tag == 1.f) at += float3(0, 0, .6f);"})
        with Renderer(160, 90, 256, 1) as r:
            low, high = (r.render(*stage(z)).astype(int) for z in (.2, .8))
        with Renderer(160, 90, 256, 1, source=source) as r:
            moved = r.render(*stage(.2)).astype(int)
        self.assertGreater(np.abs(high-low).mean(), 1)
        self.assertLess(np.abs(moved-high).mean(), .05)

    def test_hook_errors_point_at_the_line(self):
        from ashen_core import Renderer
        from studio.direct import shader
        source = shader({"GLSL_SKY": "sky = undefinedThing;"})
        with self.assertRaises(RuntimeError) as caught:
            Renderer(8, 8, 8, 1, source=source)
        self.assertIn("undefinedThing", str(caught.exception))


class Studio(unittest.TestCase):
    def test_render_plan_does_not_write_a_take_or_revision(self):
        from unittest.mock import patch
        from studio import agent, render
        from studio.opengl import OpenGLStudio
        args = {"scene": "start", "size": "4k", "fps": 60, "dry_run": True}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(render, "TAKES", root), patch.object(agent, "STORE", root / "scenes"):
                result = agent.run("render", args, backend=OpenGLStudio())
            self.assertEqual(list(root.iterdir()), [])
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["plan"]["internal"], [3840, 2160])
        self.assertEqual(result["plan"]["fps"], 60)
        self.assertEqual(result["plan"]["codec"], "h264")

    def test_soundtrack_plan_and_local_only_clip_paths(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        args = {"scene": "start", "dry_run": True, "soundtrack": "ambient"}
        plan = agent.run("render", args, backend=backend)["plan"]
        self.assertIn("sound", plan)
        for action in ("render", "score", "sound"):
            self.assertNotIn("clips", agent.inputs(action, backend=backend)["properties"])
            self.assertIn("clips", agent.inputs(action, local=True, backend=backend)["properties"])
        args["clips"] = [{"file": "local.wav", "at": 0}]
        self.assertTrue(agent.tool_result("ashen_render", args, backend=backend)["isError"])

    def test_opengl_capabilities_and_mcp_options(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        backend = OpenGLStudio()
        caps = agent.run("capabilities", {}, backend=backend)
        self.assertEqual(caps["backend"], "OpenGL")
        self.assertEqual(caps["presets"], ["standard", "film"])
        options = agent.inputs("render", backend=backend)["properties"]
        self.assertEqual(options["codec"]["enum"], ["h264", "prores", "hevc10", "hdr"])
        self.assertNotIn("scale", options)
        for option in ({"quality": "cinema"}, {"codec": "hdr"}, {"scale": "performance"}):
            args = {"scene": "start", "dry_run": True, **option}
            self.assertTrue(agent.tool_result("ashen_render", args, backend=backend)["isError"])


class Export(unittest.TestCase):
    def test_h264(self):
        import encode
        with tempfile.TemporaryDirectory() as folder:
            frames = (np.full((36, 64, 3), i * 40, np.uint8) for i in range(6))
            path = encode.write(Path(folder) / "film.mp4", frames, 30, 64, 36)
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
