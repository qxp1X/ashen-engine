"""Models that come without bones get limbs on Linux, so they walk, wave and dance, and others stay as they are.

Added 2026-12-30 by qxp1X, unofficial Linux work. Modified 2026-12-31: surfaces in layers, limbs of one stretch, joints that make no sense, one hand up with the back to us.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from test_models import panel, repeated


def tube(a, b, ra, rb, sides=14, rings=7):
    """A closed tube with round ends from a to b, as points and triangles."""
    a, b = np.array(a, float), np.array(b, float)
    way = (b-a)/np.linalg.norm(b-a)
    u = np.cross(way, [0, 1, 0] if abs(way[1]) < .8 else [1, 0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(way, u)
    turns = np.linspace(0, 2*np.pi, sides, endpoint=False)
    lines = [(a-way*ra*np.cos(q), ra*np.sin(q)) for q in np.linspace(.12, np.pi/2, 4)]
    lines += [(a+(b-a)*s, ra+(rb-ra)*s) for s in np.linspace(0, 1, rings)[1:-1]]
    lines += [(b+way*rb*np.sin(q), rb*np.cos(q)) for q in np.linspace(0, np.pi/2-.12, 4)]
    p = [c+r*(np.cos(t)*u+np.sin(t)*v) for c, r in lines for t in turns]
    f = [[i*sides+j, (i+1)*sides+(j+1) % sides, i*sides+(j+1) % sides] for i in range(len(lines)-1) for j in range(sides)]
    f += [[i*sides+j, (i+1)*sides+j, (i+1)*sides+(j+1) % sides] for i in range(len(lines)-1) for j in range(sides)]
    k = len(p)
    p += [lines[0][0], lines[-1][0]]
    f += [[k, j, (j+1) % sides] for j in range(sides)]+[[k+1, k-sides+(j+1) % sides, k-sides+j] for j in range(sides)]
    return np.array(p), np.array(f)


def somebody(right="down", left="down", shape=None):
    """The usual figure 1.7 m tall made of tubes, and its joints."""
    from studio.limbs import SHAPES, usual
    limbs = {n: q*1.7 for n, q in usual(right, left, shape or SHAPES[0]).items()}
    parts = [tube(c[k, :3], c[k+1, :3], c[k, 3], c[k+1, 3]) for c in limbs.values() for k in range(len(c)-1)]
    return parts, {n: c[:, :3] for n, c in limbs.items()}


def beast():
    """An animal on four legs that looks at the viewer, 0.8 m tall."""
    lines = [((0, .4, .5), (0, -.3, .5), .12, .13), ((0, -.33, .55), (0, -.5, .72), .06, .06), ((0, -.5, .72), (0, -.66, .7), .08, .05), ((0, .45, .52), (0, .85, .6), .035, .015)]
    lines += [((x, y, .42), (x, y, .03), .055, .03) for x in (-.11, .11) for y in (-.27, .36)]
    return [tube(*line) for line in lines]


def saved(path, parts, turn=np.eye(3), size=1., without=0.):
    """A .obj file with every tube as an object of its own. It says neither its unit nor which way is up."""
    rows, k, rng = [], 1, np.random.default_rng(3)
    for i, (p, f) in enumerate(parts):
        rows.append(f"o part{i}")
        rows += ["v {:.6f} {:.6f} {:.6f}".format(*q) for q in p @ turn.T*size]
        keep = np.linalg.norm(p[f].mean(1)-p[rng.integers(len(p))], axis=1) > without
        rows += ["f {} {} {}".format(*(q+k)) for q in f[keep]]
        k += len(p)
    path.write_text("\n".join(rows)+"\n")
    return path


UPRIGHT = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])        # from z up to y up, as most files have it


class Limbs(unittest.TestCase):
    def setUp(self):
        from studio import agent, models, render
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for module, name, value in ((models, "HOME", self.folder/"models"), (models, "_open", {}), (render, "TAKES", self.folder/"takes"), (agent, "TAKES", self.folder/"takes"), (agent, "STORE", self.folder/"scenes")):
            stub = patch.object(module, name, value)
            stub.start()
            self.addCleanup(stub.stop)

    tall = 0.

    def taken(self, parts, own=None, name="hero", **how):
        from studio import models
        self.tall = float(np.ptp(np.concatenate([p for p, _ in parts])[:, 2]))
        path = saved(self.folder/f"{name}.obj", parts, **{"turn": UPRIGHT, **how})
        name, kept = models.take_in(path, own or {"kind": "person"})
        return models.load(name), kept

    def close(self, made, kept, truth, most=.045):
        """Every main joint within a share of the height, by the model's own middle."""
        found = {l.name: l.joints for l in made.frame.limbs}
        pairs = [(n, k) for n in truth for k in range(3) if "arm" in n or "leg" in n]
        a, b = (np.array([q[n][k] for n, k in pairs]) for q in (found, truth))
        b = b*kept["report"]["size_m"][2]/self.tall
        shift = (a-b).mean(0)*[1, 1, 0]
        far = np.linalg.norm(a-b-shift, axis=1)/made.frame.height
        self.assertLess(far.max(), most, {f"{n}.{k}": round(float(v), 3) for (n, k), v in zip(pairs, far)})

    def test_joints_are_found_whichever_way_the_arms_are_held(self):
        for right, left in (("down", "down"), ("out", "out"), ("level", "level"), ("up", "down")):
            with self.subTest(right=right, left=left):
                parts, truth = somebody(right, left)
                made, kept = self.taken(parts, name=f"{right}-{left}")
                self.close(made, kept, truth)
                self.assertEqual(kept["meta"]["rig"]["unsure"], [])

    def test_a_file_that_lies_down_in_centimetres_with_its_back_to_us_stands_up(self):
        parts, truth = somebody("out", "out")
        back = np.diag([-1., -1, 1])
        made, kept = self.taken(parts, turn=back, size=100)      # z is up in it, which .obj files do not say
        self.assertAlmostEqual(kept["report"]["size_m"][2], 1.7, places=2)
        self.close(made, kept, truth)

    def test_with_one_hand_up_and_the_back_to_us_left_stays_left_and_the_head_says_how_tall(self):
        parts, truth = somebody("up", "down")
        back = np.diag([-1., -1, 1])
        for name, turn, size in (("lying", back, 100), ("standing", UPRIGHT @ back, .01)):
            with self.subTest(name):
                made, kept = self.taken(parts, turn=turn, size=size, name=name)
                self.assertGreater(self.tall, 1.8)
                self.assertAlmostEqual(kept["report"]["size_m"][2], self.tall, delta=.06)      # 1.7 m to the top of the head, not to the hand
                self.close(made, kept, truth)
                hand = {l.name: l.joints[-1] for l in made.frame.limbs}
                self.assertGreater(hand["right_arm"][2], hand["left_arm"][2]+.8)
                self.assertGreater(hand["left_arm"][0], hand["right_arm"][0])

    def test_holes_and_loose_pieces_do_no_harm(self):
        parts, truth = somebody("out", "out")
        made, kept = self.taken(parts, without=.04)
        self.close(made, kept, truth)

    def test_somebody_small_with_a_big_head_is_found_too(self):
        from studio.limbs import SHAPES
        parts, truth = somebody("level", "level", SHAPES[3])
        made, kept = self.taken(parts)
        self.close(made, kept, truth, .07)

    def test_it_stands_as_it_came_and_moves_when_asked(self):
        parts, _ = somebody("level", "level")
        made, _ = self.taken(parts)
        flat, _ = self.taken(parts, {"vertex_colors": False}, name="flat")
        self.assertIsNone(flat.frame)
        self.assertEqual(flat.meta["bones"], [])
        a, b = made.points(0, "none"), flat.points(0)
        self.assertEqual(len(a), len(b))
        self.assertLess(np.abs(np.sort(a, 0)-np.sort(b, 0)).max(), .002)
        self.assertEqual({"walk", "wave", "dance", "cheer"}-set(made.frame.mover.can()), set())
        spread = lambda t, **q: np.ptp(np.concatenate([m.positions for _, m, _ in made.at(t, **q)[0]]), axis=0)
        self.assertGreater(spread(0, clip="none")[0], 1.2)
        self.assertLess(spread(0, life=0)[0], .8)                # left to itself it lets its arms hang
        self.assertGreater(max(spread(t, do="cheer")[2] for t in (0, .4, .8)), spread(0, life=0)[2]+.08)      # hands over the head, up and down with the beat
        self.assertGreater(np.ptp([made.at(t, do="walk")[1][1, 1, 3] for t in (0, 2)]), 1.5)

    def test_feet_that_stand_do_not_slide(self):
        parts, _ = somebody()
        made, _ = self.taken(parts)
        foot = made.nodes.index("left_leg.2")
        at = np.array([made.at(t, do="walk", life=0)[1][foot, :3, 3] for t in np.arange(1, 3, .02)])
        low = at[:, 2] < at[:, 2].min()+.004
        steps = np.linalg.norm(np.diff(at[:, :2], axis=0), axis=1)[low[1:] & low[:-1]]
        self.assertGreater(len(steps), 10)
        self.assertLess(np.median(steps), .004)

    def test_a_hand_on_the_hip_does_not_take_the_hip_along(self):
        from studio.model import bent
        parts, truth = somebody()
        made, _ = self.taken(parts)
        rest = np.concatenate([m.rest.positions for _, m, _ in made.at(0, "none")[0]])
        now = np.concatenate([bent(m.rest.positions, m.skin, m.bones) for _, m, _ in made.at(.4, do="cheer", life=0)[0]])
        hip = np.abs(rest[:, 0]) < .1
        hip &= (rest[:, 2] > .8) & (rest[:, 2] < 1)
        self.assertGreater(hip.sum(), 20)
        self.assertLess(np.linalg.norm((now-rest)[hip], axis=1).max(), .12)

    def test_a_model_with_bones_of_its_own_is_left_alone(self):
        from studio import models
        from studio.schema import Problem
        path = panel(self.folder)
        name, before = models.take_in(path)
        with self.assertRaisesRegex(Problem, "bones of its own"):
            models.take_in(path, {"kind": "person"})
        after = models.kept(name)
        self.assertEqual(json.loads(json.dumps(before["meta"])), after["meta"])
        self.assertNotIn("rig", after["meta"])
        self.assertNotIn("kind", after["own"])
        with self.assertRaisesRegex(ValueError, "bones of its own"):
            models.load(name).at(0, do="walk")

    def test_four_legs_a_head_and_a_tail(self):
        made, kept = self.taken(beast(), {"kind": "animal"}, "beast")
        names = {l.name for l in made.frame.limbs}
        self.assertEqual(names, {"body", "head", "tail", "left_foreleg", "right_foreleg", "left_hindleg", "right_hindleg"})
        at = {l.name: l.joints for l in made.frame.limbs}
        self.assertLess(at["head"][-1][1], at["body"][0][1])
        self.assertGreater(at["left_foreleg"][-1][0], at["right_foreleg"][-1][0])
        self.assertLess(at["left_foreleg"][-1][1], at["left_hindleg"][-1][1])
        self.assertIn("walk", made.frame.mover.can())
        y = [made.at(t, do="walk")[1][1, 1, 3] for t in (0, 2)]
        self.assertLess(y[1], y[0]-.4)                         # it goes the way it looks

    def test_a_thing_is_nobody_until_somebody_says_where_its_joints_are(self):
        from studio import models
        p, f = tube((0, 0, .2), (0, 0, .8), .2, .2)
        path = saved(self.folder/"post.obj", [(p, f)], turn=UPRIGHT)
        told = models.advance(str(path), kind="person")
        self.assertFalse(told["ready"])
        self.assertIn("nobody", told["do"])
        self.assertIn("joints", told["change"])
        self.assertTrue(Path(told["look"]).is_file())
        self.assertIsNone(models.load("post").frame)
        told = models.advance("post", {"joints": {"body": [[0, 0, .1], [0, 0, .5], [0, 0, .9]]}})
        self.assertTrue(told["ready"])
        self.assertEqual(told["joints"]["body"][1], [0, 0, .5])
        self.assertIn("sway", told["can"])

    def test_one_command_and_what_it_says(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        execute = lambda q, local: agent.run(q.pop("action"), q, backend=OpenGLStudio(), local=local)
        parts, _ = somebody("out", "out")
        path = saved(self.folder/"hero.obj", parts, turn=UPRIGHT)
        plain = execute({"action": "bring", "model": str(path)}, local=True)
        self.assertIn("--kind person", plain["alive"])
        told = execute({"action": "bring", "model": str(path), "kind": "person"}, local=True)
        self.assertTrue(told["ready"])
        self.assertEqual(told["use"]["json"]["do"], "walk")
        self.assertEqual(set(told["joints"]), {"body", "head", "left_arm", "right_arm", "left_leg", "right_leg"})
        told = execute({"action": "bring", "model": "hero", "set": {"joints": {"left_arm": [[.2, 0, 1.35], [.4, 0, 1.15], [.55, 0, 1.0], [.6, 0, .95]]}}}, local=True)
        self.assertEqual(told["joints"]["left_arm"][1], [.4, 0, 1.15])

    def test_a_scene_moves_it_and_an_export_takes_its_bones_along(self):
        from studio import models
        from studio.export import export
        from studio.scene import Shot
        from studio.schema import Problem
        parts, _ = somebody("out", "out")
        self.taken(parts)
        self.taken(parts, {"vertex_colors": False}, name="flat")
        scene = lambda name, **q: {"version": "1", "duration": 2, "materials": {"m": {"color": "#ffffff"}}, "camera": {"eye": [0, -5, 1], "target": [0, 0, 1], "fov": 40}, "light": {"direction": [-0.5, -0.7, 0.8], "power": 1.5, "ambient": 0.5}, "objects": {"one": {"shape": "model", "model": name, "material": "m", **q}}}
        shot = Shot(scene("hero", do="walk"))
        self.assertFalse(shot.static)
        a, b = (shot.frame(t)[0].objects[0].joints["body"] for t in (0, 1.5))
        self.assertGreater(np.linalg.norm(a-b), 1)
        told = export("hero")
        self.assertGreaterEqual(told["bones"], 12)
        self.assertLessEqual({"walk", "wave", "dance"}, {c["name"] for c in told["clips"]})
        name, _ = models.take_in(told["file"], name="again")     # what came out plays like what went in
        again, hero = models.load(name), models.load("hero")
        pace = next(c["metres_per_second"] for c in told["clips"] if c["name"] == "walk")
        self.assertGreater(pace, .5)
        a, b = again.points(1.0, "wave"), np.concatenate([m.positions for _, m, _ in hero.at(1., do=[{"move": "wave", "from": .1, "to": 3.}], life=0)[0]])
        self.assertLess(np.abs(a.max(0)-b.max(0)).max(), .05)
        with self.assertRaisesRegex(Problem, "--kind person"):
            Shot(scene("flat", do="walk"))

    def test_a_small_file_with_many_copies_is_refused_before_it_takes_the_memory(self):
        from studio import limbs, models
        from studio.schema import Problem
        path = repeated(self.folder/"copies.gltf", 500, 200)
        with patch.object(limbs, "LIMIT", 99_999), self.assertRaisesRegex(Problem, "100,000 triangles"):
            models.take_in(path, {"kind": "person"})
        with patch.object(limbs, "HEAVY", 1e6), self.assertRaisesRegex(Problem, "GB"):
            models.take_in(path, {"kind": "person"})
        p, f = np.array([[0., 0, 0], [1, 0, 0], [0, 0, 1]]), np.tile([[0, 1, 2]], (3000, 1))
        self.assertLess(len(limbs.spots(p, f, .01)), 12_000)     # the same triangle again and again adds nothing
        with patch.object(limbs, "DOTS", 1e6), self.assertRaisesRegex(Problem, "too much surface"):
            limbs.spots(p, f, .01)

    def test_a_small_file_with_surface_in_layers_is_refused_before_it_takes_the_memory(self):
        """Every layer lies in cells of its own, so thinning them out leaves nearly all."""
        from studio import limbs, models
        from studio.schema import Problem
        square, f = np.array([[-1.2, -1.2, 0], [1.2, -1.2, 0], [1.2, 1.2, 0], [-1.2, 1.2, 0]]), np.array([[0, 1, 2], [0, 2, 3]])
        layers = [(square+[0, 0, z], f) for z in np.linspace(0, 1.7, 40)]
        p, f = np.concatenate([p for p, _ in layers]), np.concatenate([f+4*k for k in range(40)])
        self.assertGreater(len(limbs.spots(p, f, .04)), 100_000)
        seen, unique = [], np.unique
        def watched(q, **how):
            seen.append(len(q))
            return unique(q, **how)
        with patch.object(limbs, "KEPT", 20_000), patch.object(limbs.np, "unique", watched), self.assertRaisesRegex(Problem, "too much surface"):
            limbs.spots(p, f, .04)
        self.assertLess(max(seen), 70_000)
        path = saved(self.folder/"layers.obj", layers, turn=UPRIGHT)
        with patch.object(limbs, "KEPT", 20_000), self.assertRaisesRegex(Problem, "too much surface"):
            models.take_in(path, {"kind": "person"})

    def test_limbs_of_one_stretch_move_too(self):
        """Two points are enough for a limb, as the answer says."""
        parts, _ = somebody("out", "out")
        line = {"left_arm": [[.2, 0, 1.4], [.5, 0, 1.0]], "right_arm": [[-.2, 0, 1.4], [-.35, 0, 1.2], [-.5, 0, 1.0]], "left_leg": [[.09, 0, .85], [.1, 0, .05]], "head": [[0, 0, 1.4], [0, 0, 1.6]]}
        made, kept = self.taken(parts, {"kind": "person", "joints": line})
        self.assertEqual({l.name: len(l.joints) for l in made.frame.limbs if l.name in line}, {n: len(q) for n, q in line.items()})
        for move in sorted(made.frame.mover.can()):
            for t in (.4, 1.3):
                for _, m, _ in made.at(t, do=[{"move": move, "from": 0, "to": 2}])[0]:
                    self.assertTrue(np.isfinite(m.positions).all(), move)

    def test_joints_are_looked_over(self):
        from studio import models
        from studio.schema import Problem
        parts, _ = somebody()
        path = saved(self.folder/"hero.obj", parts, turn=UPRIGHT)
        for own, word in (({"kind": "robot"}, "person or animal"), ({"joints": {"body": [[0, 0, 0], [0, 0, 1]]}}, "kind"), ({"kind": "person", "joints": {"left_arm": [[0, 0]]}}, "metres"),
                          ({"kind": "person", "joints": {"hat": {"points": [[0, 0, 1.6], [0, 0, 1.7]], "on": "nothing"}}}, "Choose"),
                          *(({"kind": "person", "joints": {"left_arm": q}}, word) for q, word in (
                              ([[.2, 0, 1.4], [1e30, 0, 1]], "metres"), ([[.2, 0, 1.4], [40, 0, 1]], "does not fit the model, which reaches from"), ([[.2, 0, 1.4, 9], [.5, 0, 1, .03]], "does not fit"),
                              ([[.2, 0, 1.4, -1], [.5, 0, 1, .03]], "metres"), ([[.2, 0, True], [.5, 0, 1]], "metres"), ([[.2, 0, 1.4], [.2, 0, 1.4]], "same"),
                              ({"points": [[.2, 0, 1.4], [.5, 0, 1]], "on": []}, "grows on")))):
            with self.subTest(own=own), self.assertRaisesRegex(Problem, word):
                models.take_in(path, own)
        self.assertFalse((self.folder/"models/hero/model.json").is_file())       # nothing of it is kept


if __name__ == "__main__":
    unittest.main()
