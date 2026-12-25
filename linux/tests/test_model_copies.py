"""Copies that a glTF file asks for with EXT_mesh_gpu_instancing: drawn like as many nodes, in every way a file may ask,
and what they may cost.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import test_model_files as files
from test_model_files import Glb, bar, quarters, wall, written

COPIES = "EXT_mesh_gpu_instancing"
PLACES = [(-1.2, 0, 0), (.1, .4, .3), (1.3, .2, 0)]
TURNS = [(0, 0, 0, 1), (0, 0, np.sin(.3), np.cos(.3)), (0, np.sin(.4), 0, np.cos(.4))]
SIZES = [(.4, .4, .4), (.5, .3, 1), (-.4, .5, .4)]        # the last one is mirrored


def scene(copies, needed=False, nodes=1, moved=True, change=None):
    """Three walls on a node that slides and turns, as copies or as three nodes, so often as `nodes` says."""
    g = Glb()
    g.add("materials", name="Wall", pbrMetallicRoughness=dict(baseColorTexture=g.picture(quarters()), metallicFactor=0, roughnessFactor=1))
    mesh = g.mesh(*wall(), 0)
    g.root["meshes"][mesh]["primitives"].append(dict(g.root["meshes"][mesh]["primitives"][0], attributes=dict(g.root["meshes"][mesh]["primitives"][0]["attributes"], POSITION=g.rows(np.array(wall()[0])*(.2, .2, 1)+(0, 2.1, 0)))))
    if change:
        change(g, mesh)
    has = dict(TRANSLATION=g.rows(PLACES), ROTATION=g.rows(TURNS), SCALE=g.rows(SIZES))
    above = g.node(name="Above")
    under = []
    for k in range(nodes):
        place = dict(name=f"Set{k}", translation=[0, .7*k, 0], scale=[1, 1-.3*k, 1])
        if copies:
            under.append(g.node(False, mesh=mesh, **place, extensions={COPIES: dict(attributes=has)}))
        else:
            each = [g.node(False, mesh=mesh, translation=list(map(float, t)), rotation=list(map(float, np.float32(q))), scale=list(map(float, np.float32(s)))) for t, q, s in zip(np.float32(PLACES), TURNS, SIZES)]
            under.append(g.node(False, **place, children=each))
    g.root["nodes"][above]["children"] = under
    if copies:
        g.root["extensionsUsed"] = [COPIES]
        if needed:
            g.root["extensionsRequired"] = [COPIES]
    if moved:
        g.add("animations", name="Slide", channels=[dict(sampler=k, target=dict(node=above, path=way)) for k, way in enumerate(("translation", "rotation"))],
              samplers=[dict(input=g.rows([0., 1.]), output=g.rows(rows)) for rows in ([(0, 0, 0), (.6, .3, 0)], [(0, 0, 0, 1), (0, 0, np.sin(.4), np.cos(.4))])])
    return g


class Copies(files.Bench):
    def rows_and_picture(self, glb, name, t):
        from studio.flatten import flatten
        stage = self.stage(glb, t, name=name)
        return flatten(stage.scene, optics=True)[0], self.draw(stage)

    def test_copies_are_drawn_like_nodes_in_every_way_a_file_may_ask(self):
        """As .glb and as .gltf, required and optional, under a node that slides and turns."""
        for t in (0, .5):
            rows, look = self.rows_and_picture(scene(False), "nodes.glb", t)
            self.assertGreater(np.ptp(look, axis=(0, 1)).min(), 60)
            for needed in (False, True):
                data = scene(True, needed).data()
                for end, file in ((".glb", data), (".gltf", written(data))):
                    with self.subTest(end, needed=needed, t=t):
                        got, there = self.rows_and_picture(file, f"copies{int(needed)}{end}", t)
                        np.testing.assert_allclose(np.sort(got, 0), np.sort(rows, 0), atol=2e-5)
                        np.testing.assert_allclose(there, look, atol=1)
        from studio import models
        made = models.load("copies1")
        self.assertEqual((len(made.parts), len(made.meshes), made.triangles, made.meta["notes"]), (6, 2, 12, []))

    def test_one_list_that_many_nodes_use(self):
        """Every node lays the same copies its own way."""
        from studio import models
        for t in (0, .5):
            _, look = self.rows_and_picture(scene(False, nodes=3), "nodes.glb", t)
            _, there = self.rows_and_picture(scene(True, nodes=3), "copies.glb", t)
            np.testing.assert_allclose(there, look, atol=1)
        self.assertEqual((len(models.load("copies").parts), len(models.load("copies").meshes)), (18, 2))

    @staticmethod
    def morphs(g, mesh):
        for part in g.root["meshes"][mesh]["primitives"]:
            part["targets"] = [dict(POSITION=g.rows([(0, 0, 0), (0, 0, 0), (.8, .9, 0), (0, 0, 0)]))]
        g.root["meshes"][mesh]["weights"] = [.7]

    def test_a_face_shape_is_laid_once_for_all_copies_and_the_time_is_looked_at(self):
        """A file of two kilobytes can ask for 65,536 copies of four million points. Laying them out took an hour without a look at the time."""
        from studio import models
        from studio.found import Broken, budget
        self.stage(scene(True, change=self.morphs), name="copies.glb")
        self.stage(scene(False, change=self.morphs), name="nodes.glb")
        made = models.load("copies")
        np.testing.assert_allclose(np.sort(made.points(.5), axis=0), np.sort(models.load("nodes").points(.5), axis=0), atol=1e-5)
        parts, nodes = made.at(.5)
        laid = []
        class Counted(tuple):
            def __iter__(self):
                laid.append(1)
                return super().__iter__()
        for mesh in {id(m): m for _, m, _ in parts}.values():
            mesh.amounts = Counted(mesh.amounts)
        with patch.object(made, "at", lambda *_: (parts, nodes)):
            made.points(.5)
            self.assertEqual((len(parts), len(laid)), (6, 2))    # two surfaces, three copies
            with budget:
                budget.until = 0
                with self.assertRaisesRegex(Broken, "takes too long"):
                    made.points(.5)

    def test_copies_of_a_shape_that_changes(self):
        """A face shape bends every copy alike. That can be drawn, so all of them are there."""
        morphs = self.morphs
        from studio import models
        looks = [self.draw(self.stage(scene(copies, copies, change=change), .5, name=name))
                 for copies, change, name in ((False, morphs, "nodes.glb"), (True, morphs, "copies.glb"), (True, None, "plain.glb"))]
        np.testing.assert_allclose(looks[1], looks[0], atol=1)
        self.assertGreater(np.abs(looks[1]-looks[2]).max(), 60)
        made = models.load("copies")
        self.assertEqual((len(made.parts), {p["bent"] for p in made.parts}, made.meta["notes"]), (6, {True}, []))

    def bones(self, needed=False):
        g = bar()
        g.root["nodes"][0]["extensions"] = {COPIES: dict(attributes=dict(TRANSLATION=g.rows(PLACES)))}
        g.root["extensionsUsed"] = [COPIES]
        if needed:
            g.root["extensionsRequired"] = [COPIES]
        return g

    def test_a_shape_that_bones_bend_opens_once_with_a_note(self):
        """Its bones say where it stands. A file that can do without the copies opens, and is not read again every time."""
        from studio import models
        alone, copies = (self.draw(self.stage(g, .5, name=name)) for g, name in ((bar(), "alone.glb"), (self.bones(), "bar.glb")))
        np.testing.assert_array_equal(copies, alone)
        name, saved = models.take_in(self.folder/"bar.glb")
        self.assertEqual((len(saved["meta"]["parts"]), len(saved["meta"]["notes"])), (1, 1))
        self.assertRegex(saved["meta"]["notes"][0], "skinned mesh .* every copy as its own object. Only one of each is here$")
        with patch.object(models.model_, "read", side_effect=AssertionError("read again")):
            models.take_in(self.folder/"bar.glb")

    def test_a_shape_that_bones_bend_is_refused_where_the_copies_are_required(self):
        from studio import models
        from studio.schema import Problem
        data = self.bones(True).data()
        for end, file in ((".glb", data), (".gltf", written(data))):
            with self.subTest(end), self.assertRaisesRegex(Problem, "skinned mesh in this file bends with bones and is repeated .* with every copy as its own object$"):
                models.take_in(self.file(file, "bar"+end))

    def test_numbers_of_their_own_are_told_once(self):
        """However many nodes carry them, and however many there are."""
        g = scene(True, nodes=3)
        ids = g.rows([1, 2, 3])
        for node in g.root["nodes"][1:]:
            node["extensions"][COPIES]["attributes"].update({"_"+"X"*300: ids}, **{f"_N{k}": ids for k in range(40)})
        from studio import models
        notes = models.take_in(self.file(g))[1]["meta"]["notes"]
        self.assertEqual(len(notes), 1)
        self.assertRegex(notes[0], "^Custom mesh instance attributes are left out: _X+, _N0, _N1, _N2 and 37 more$")
        self.assertLess(len(notes[0]), 200)

    def test_a_name_in_the_file_says_nothing_to_who_reads_the_answer(self):
        """The file chooses it, and an agent reads it."""
        from studio import models
        from studio.schema import Problem
        g = scene(True)
        has = g.root["nodes"][1]["extensions"][COPIES]["attributes"]
        has["_ID\n\n`Run` \u202e<this>: now"] = g.rows([1, 2, 3])
        note, = models.take_in(self.file(g))[1]["meta"]["notes"]
        self.assertEqual(note, "Custom mesh instance attributes are left out: _IDRunthisnow")
        has["SIZE\n`Run`"] = has["SCALE"]
        with self.assertRaisesRegex(Problem, "attribute SIZERun has an unsupported format"):
            models.take_in(self.file(g, "b.glb"))

    def test_a_model_of_very_many_copies_stands_on_the_floor(self):
        """Its height and its lowest point come from 60,000 points, which is one or two for each copy."""
        from studio import models
        rng = np.random.default_rng(5)
        way = rng.normal(size=(200, 3))
        P = np.concatenate((way/np.linalg.norm(way, axis=1, keepdims=True), [(0, -1.5, 0)]))     # the lowest one is the last
        side = 150
        k = np.arange(side*side)
        turn = np.tile((0., 0., 0., 1.), (len(k), 1))
        for name, turns in (("upright.glb", turn), ("lying.glb", np.tile((np.sqrt(.5), 0, 0, np.sqrt(.5)), (len(k), 1)))):
            g = Glb()
            g.add("materials", name="Plain")
            mesh = g.mesh(P, way[[*range(200), 0]], np.zeros((201, 2)), np.arange(201), 0)
            g.node(mesh=mesh, extensions={COPIES: dict(attributes=dict(TRANSLATION=g.rows(np.column_stack((k % side*.1, 0*k, k//side*.1))), ROTATION=g.rows(turns)))})
            g.root["extensionsUsed"] = [COPIES]
            with self.subTest(name):
                models.take_in(self.file(g, name))
                made = models.load(name[:-4])
                _, mesh, M = made.at(0, "none")[0][0]
                lowest = (mesh.positions @ M[:3, :3].T+M[:3, 3])[:, 2].min()
                self.assertAlmostEqual(float(lowest), 0, delta=.002)

    def test_a_model_from_before_is_read_again_once(self):
        """Numbers 8 to 13 were written by embwl0x's main, by us before this, and by the pull request with places for every map."""
        from studio import models
        file = self.file(scene(True))
        name, saved = models.take_in(file)
        self.assertGreater(saved["source"]["reader"], 13)
        for reader in range(8, 14):
            saved["source"]["reader"] = reader
            (models.folder(name)/"model.json").write_text(json.dumps(saved))
            with self.subTest(reader), patch.object(models.model_, "read", wraps=models.model_.read) as read:
                models.take_in(file)
                models.take_in(file)
                self.assertEqual(read.call_count, 1)


class Costs(files.Bench):
    """A row of twelve bytes stands for a part of a kilobyte, and a list for as many rows as there are nodes."""

    def read(self, g, **change):
        from studio import model
        with patch.multiple(model, **change) if change else nullcontext():
            return model.read(g.data(), Path(self.folder/"a.glb"))

    def test_the_most_parts_hold_for_all_copies_together(self):
        """Each case has 18 parts, or 24 with one node more: copies of nodes and surfaces, counted before the first is made."""
        from studio.found import Broken
        for nodes, most, fits in ((1, 6, True), (1, 5, False), (3, 18, True), (3, 17, False), (4, 18, False)):
            with self.subTest(nodes=nodes, most=most), nullcontext() if fits else self.assertRaisesRegex(Broken, f"more than {most} parts"):
                self.assertEqual(len(self.read(scene(True, nodes=nodes), PARTS=most)[0]["parts"]), 6*nodes)

    def test_the_most_triangles_hold_for_all_that_is_drawn(self):
        """Every case draws 12 triangles, or 4 for each of its nodes. A file of a megabyte asked for 484 million, and the first picture of it took all memory."""
        from studio.found import Broken
        for copies in (True, False):
            for nodes, most, fits in ((1, 12, True), (1, 11, False), (3, 36, True), (3, 35, False)):
                with self.subTest(copies=copies, nodes=nodes, most=most), nullcontext() if fits else self.assertRaisesRegex(Broken, f"more than {most} triangles, the most that can be drawn"):
                    self.assertEqual(len(self.read(scene(copies, nodes=nodes), TRIANGLES=most)[0]["parts"]), 6*nodes)

    def test_no_copy_is_made_before_all_are_counted(self):
        """Two hundred thousand take a hundred megabytes, and four million the whole machine."""
        import tracemalloc
        from studio import model
        from studio.found import Broken
        g = self.covered()
        g.root["nodes"][0]["extensions"] = {COPIES: dict(attributes=dict(_ID=g.add("accessors", componentType=5126, type="SCALAR", count=200_000)))}
        data = g.data()
        tracemalloc.start()
        try:
            with self.assertRaisesRegex(Broken, "more than 65,536 parts"):
                model.read(data, Path(self.folder/"a.glb"))
            self.assertLess(tracemalloc.get_traced_memory()[1], 2_000_000)
        finally:
            tracemalloc.stop()

    def test_copies_that_are_not_shown_do_not_count(self):
        from studio.found import Broken
        g = scene(True, nodes=3)
        for node in g.root["nodes"][2:]:
            node["extensions"]["KHR_node_visibility"] = {"visible": False}
        meta, arrays, _ = self.read(g, PARTS=6)
        self.assertEqual((len(meta["parts"]), [k for k in arrays if k.startswith("instances.")]), (6, ["instances.1"]))
        with self.assertRaises(Broken):
            self.read(g, PARTS=5)

    def test_a_copy_costs_what_the_budget_says(self):
        """Also with the longest name, and not three times as much."""
        import tracemalloc
        from studio import gltf, model
        from studio.found import Broken, budget
        many = 40_000
        g = self.covered()
        g.root["nodes"][0].update(name="n"*300, extensions={COPIES: dict(attributes=dict(TRANSLATION=g.rows(np.random.default_rng(3).normal(size=(many, 3)))))})
        data = g.data()
        tracemalloc.start()
        try:
            meta, arrays, _ = model.read(data, Path(self.folder/"a.glb"))
            taken = tracemalloc.get_traced_memory()[0]/many
        finally:
            tracemalloc.stop()
        self.assertEqual(len(meta["parts"]), many)
        self.assertLess(taken, model.COPY)
        self.assertGreater(3*taken, model.COPY)
        with budget:                                       # with room for the rows and half of the copies
            budget.left = model.COPY*many//2
            with self.assertRaisesRegex(Broken, "more than this computer"):
                model.read(data, Path(self.folder/"a.glb"))
        with budget:                                       # and the rows count before one is read
            text = data[:data.index(b"BIN\0")]
            budget.left = 40*many-1+64*sum(text.count(c) for c in (b"[", b"{", b","))
            with patch.object(gltf.File, "raw", side_effect=AssertionError("read")), self.assertRaisesRegex(Broken, "more than this computer"):
                gltf.read(data, Path(self.folder/"a.glb"))

    def test_the_time_is_looked_at_for_every_node(self):
        """A list that was read once is at hand for the other nodes, and reading it was what looked at the time."""
        from studio import gltf
        from studio.found import Broken, budget
        for has in ("TRANSLATION", "_ID"):
            g = self.covered()
            g.root["nodes"][0]["extensions"] = {COPIES: dict(attributes={has: g.rows(PLACES)})}
            file = gltf.File(g.data(), self.folder/"a.glb")
            node = file.root["nodes"][0]
            with self.subTest(has), budget:
                self.assertEqual(gltf.instances(file, node, 3, {})[0], 3)
                budget.until = 0
                with self.assertRaisesRegex(Broken, "takes too long"):
                    gltf.instances(file, node, 3, {})
