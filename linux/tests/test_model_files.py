"""The files models come in: every way to write one, what a crooked or hostile one is told and may cost, and what is said
about a material that cannot be drawn as the file asks. Every model here is made by the test itself.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import base64
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
KINDS = {"i1": 5120, "u1": 5121, "<i2": 5122, "<u2": 5123, "<u4": 5125, "<f4": 5126}
WIDE = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}


def png(a):
    out = BytesIO()
    Image.fromarray(np.asarray(a, "u1")).save(out, "PNG")
    return out.getvalue()


def flat(*color, size=8):
    return np.tile(np.array(color, "u1"), (size, size, 1))


class Glb:
    """The least that writes a glTF 2.0 file."""

    def __init__(self):
        self.root = {"asset": {"version": "2.0", "generator": "test_model_files.py"}, "scene": 0, "scenes": [{"nodes": []}]}
        self.bin = bytearray()

    def add(self, where, /, **one):
        self.root.setdefault(where, []).append(one)
        return len(self.root[where])-1

    def view(self, data, **more):
        self.bin += bytes(-len(self.bin) % 4)
        k = self.add("bufferViews", buffer=0, byteOffset=len(self.bin), byteLength=len(data), **more)
        self.bin += data
        return k

    def rows(self, a, kind="<f4", **more):
        a = np.asarray(a, kind)
        a = a[:, None] if a.ndim == 1 else a
        return self.add("accessors", bufferView=self.view(a.tobytes()), componentType=KINDS[kind], count=len(a), type=WIDE[a.shape[1]], **more)

    def picture(self, a):
        return {"index": self.add("textures", source=self.add("images", bufferView=self.view(png(a)), mimeType="image/png"))}

    def mesh(self, p, n, uv, tri, material=None, kind="<u4", **more):
        has = {"POSITION": self.rows(p), "NORMAL": self.rows(n), "TEXCOORD_0": self.rows(uv)}
        has.update(more.pop("has", {}))
        part = {"attributes": has, "indices": self.rows(np.ravel(tri), kind), **more}
        if material is not None:
            part["material"] = material
        return self.add("meshes", primitives=[part])

    def node(self, shown=True, **one):
        k = self.add("nodes", **one)
        if shown:
            self.root["scenes"][0]["nodes"].append(k)
        return k

    def data(self):
        body = bytes(self.bin)+bytes(-len(self.bin) % 4)
        self.root["buffers"] = [{"byteLength": len(body)}]
        text = json.dumps(self.root).encode()
        return pack(text, body)


def pack(text, body):
    text += b" "*(-len(text) % 4)
    return struct.pack("<4sII", b"glTF", 2, 28+len(text)+len(body))+struct.pack("<I4s", len(text), b"JSON")+text+struct.pack("<I4s", len(body), b"BIN\0")+body


def written(data):
    """A .glb file as a .gltf one that carries its numbers as text."""
    size = struct.unpack_from("<I", data, 12)[0]
    root = json.loads(data[20:20+size])
    root["buffers"][0]["uri"] = "data:application/octet-stream;base64,"+base64.b64encode(data[28+size:]).decode()
    return json.dumps(root).encode()


def wall(wide=2., tall=2.):
    """A square that stands up and faces the front, with the picture upright on it. glTF has Y up and Z to the front."""
    p = np.array([(-1, 0, 0), (1, 0, 0), (1, 1, 0), (-1, 1, 0)], "f4")*(wide/2, tall, 1)
    return p, np.tile([0., 0, 1], (4, 1)), [(0, 1), (1, 1), (1, 0), (0, 0)], [(0, 1, 2), (0, 2, 3)]


def ball(rows=32, radius=1.):
    v, u = np.meshgrid(np.linspace(0, 1, rows+1), np.linspace(0, 1, 2*rows+1), indexing="ij")
    a, b = np.pi*v.ravel(), 2*np.pi*u.ravel()
    n = np.column_stack((-np.sin(a)*np.sin(b), np.cos(a), -np.sin(a)*np.cos(b)))
    k = (np.arange(rows)[:, None]*(2*rows+1)+np.arange(2*rows)).ravel()
    w = 2*rows+1
    tri = np.concatenate((np.column_stack((k, k+w, k+w+1)), np.column_stack((k, k+w+1, k+1))))
    return n*radius+(0, radius, 0), n, np.column_stack((u.ravel(), v.ravel())), tri


class Bench(unittest.TestCase):
    """A place for models of its own, and a small picture of one straight from the front."""

    def setUp(self):
        from studio import models
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for name, value in (("HOME", self.folder/"models"), ("_open", {})):
            change = patch.object(models, name, value)
            change.start()
            self.addCleanup(change.stop)

    def file(self, glb, name="thing.glb"):
        path = self.folder/name
        path.write_bytes(glb if isinstance(glb, bytes) else glb.data())
        return str(path)

    def stage(self, glb=None, t=0, sun=(0, -1, .3), eye=(0, -6, 1), name="thing.glb", **options):
        from studio.direct import Stage
        s = Stage(t, 4)
        s.camera(eye, (0, 0, 1), 24)
        s.light(sun, 1.6, ambient=.4, fog=0, horizon=(.5, .5, .5), zenith=(.5, .5, .5))
        if glb is not None:
            s.model(self.file(glb, name), **options)
        return s

    def draw(self, stage, size=(96, 96), surface=None, samples=1, **options):
        from ashen_core import Renderer
        from studio.direct import shader
        with Renderer(*size, 256, samples, source=shader({"GLSL_SURFACE": surface} if surface else {}), **options) as r:
            picture = r.render(stage.scene, stage.view).astype(int)
            self.assertEqual(r.ctx.error, "GL_NO_ERROR")
        return picture

    def covered(self, **material):
        """A wall two metres wide and tall in one material. It fills the picture from about 18 to 78."""
        g = Glb()
        pictures = {k: g.picture(v) for k, v in material.pop("pictures", {}).items()}
        rough = {k: pictures[k] for k in ("baseColorTexture", "metallicRoughnessTexture") if k in pictures}
        g.add("materials", name="Wall", pbrMetallicRoughness={"metallicFactor": 0, "roughnessFactor": 1, **material.pop("pbr", {}), **rough},
              **{k: v for k, v in pictures.items() if k not in rough}, **material)
        g.node(mesh=g.mesh(*wall(), 0))
        return g


def quarters():
    """Red and green above, blue and white below."""
    a = np.zeros((64, 64, 3), "u1")
    a[:32, :32], a[:32, 32:], a[32:, :32], a[32:, 32:] = (200, 20, 20), (20, 200, 20), (20, 20, 200), (200, 200, 200)
    return a


UPPER_LEFT, UPPER_RIGHT, LOWER_LEFT, LOWER_RIGHT = (30, 32), (30, 64), (66, 32), (66, 64)


def bar(turned=90, rings=9):
    """An upright bar two metres tall on two bones. The upper one leans it to the right over a clip of one second."""
    g = Glb()
    y = np.linspace(0, 2, rings)
    p, n, tri = [], [], []
    for out, along in (((0, 0, 1), (1, 0, 0)), ((1, 0, 0), (0, 0, -1)), ((0, 0, -1), (-1, 0, 0)), ((-1, 0, 0), (0, 0, 1))):
        at = 2*len(p)
        for v in y:
            p.append([np.array(out)*.15+np.array(along)*.15*s+(0, v, 0) for s in (-1, 1)])
            n.append([out, out])
        tri += [t for k in range(rings-1) for t in ((at+2*k, at+2*k+1, at+2*k+3), (at+2*k, at+2*k+3, at+2*k+2))]
    p, n = np.concatenate(p), np.concatenate(n)
    share = np.clip((p[:, 1]-.75)/.5, 0, 1)
    joints, weights = np.zeros((len(p), 4)), np.zeros((len(p), 4))
    joints[:, 1], weights[:, 0], weights[:, 1] = 1, 1-share, share
    g.add("materials", name="Bar", pbrMetallicRoughness=dict(baseColorFactor=[.9, .9, .9, 1], metallicFactor=0, roughnessFactor=1))
    g.node(mesh=g.mesh(p, n, p[:, :2], tri, 0, "<u2", has={"JOINTS_0": g.rows(joints, "u1"), "WEIGHTS_0": g.rows(weights)}), skin=0)
    low, high = g.node(name="Low"), g.node(False, name="High", translation=[0, 1, 0])
    g.root["nodes"][low]["children"] = [high]
    bind = np.tile(np.eye(4), (2, 1, 1))
    bind[1, 3, 1] = -1                                   # column by column, as the file has it
    g.add("skins", joints=[low, high], inverseBindMatrices=g.rows(bind.reshape(2, 16)))
    a = np.radians(turned)/2
    g.add("animations", name="Lean", channels=[dict(sampler=0, target=dict(node=high, path="rotation"))],
          samplers=[dict(input=g.rows([0., 1.]), output=g.rows([(0, 0, 0, 1), (0, 0, -np.sin(a), np.cos(a))]), interpolation="LINEAR")])
    return g


class Files(Bench):
    """The ways a glTF file may write the same thing."""

    def rows_of(self, glb, name="thing.glb"):
        from studio.flatten import flatten
        from studio import models
        return flatten(self.stage(glb, name=name).scene, optics=True)[0], models.load(Path(name).stem)

    def test_sparse_numbers_interleaved_rows_and_short_indices(self):
        plain, _ = self.rows_of(self.covered())
        p, n, uv, tri = (np.array(a, "f4") for a in wall())
        for kind in ("u1", "<u2", "<u4"):
            g = Glb()
            row = np.concatenate((p, n, uv), 1).astype("<f4")
            view = g.view(row.tobytes(), byteStride=32)
            at = lambda k, wide: g.add("accessors", bufferView=view, byteOffset=4*k, componentType=5126, count=4, type=WIDE[wide])
            has = dict(POSITION=at(0, 3), NORMAL=at(3, 3), TEXCOORD_0=at(6, 2))
            g.add("materials", name="Wall", pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=1))
            g.node(mesh=g.add("meshes", primitives=[dict(attributes=has, indices=g.rows(np.ravel(tri), kind), material=0)]))
            np.testing.assert_array_equal(self.rows_of(g, f"mixed{kind.strip('<')}.glb")[0], plain)
        g = self.covered()                              # all points at the origin but for two that the changes name
        g.root["accessors"][0] = dict(componentType=5126, type="VEC3", count=4, sparse=dict(count=4, indices=dict(bufferView=g.view(np.arange(4, dtype="<u2").tobytes()), componentType=5123),
                                      values=dict(bufferView=g.view(p.astype("<f4").tobytes()))))
        np.testing.assert_array_equal(self.rows_of(g, "sparse.glb")[0], plain)

    def test_a_gltf_file_with_its_parts_beside_it(self):
        g = self.covered(pictures={"baseColorTexture": quarters()})
        g.data()
        plain, made = self.rows_of(g)
        inside = json.loads(json.dumps(g.root))
        inside["buffers"][0]["uri"] = "data:application/octet-stream;base64,"+base64.b64encode(bytes(g.bin)).decode()
        rows, there = self.rows_of(json.dumps(inside).encode(), "inside.gltf")
        np.testing.assert_array_equal(rows, plain)
        np.testing.assert_array_equal(there.parts and next(iter(there.meshes.values())).paint.pictures[0], next(iter(made.meshes.values())).paint.pictures[0])
        (self.folder/"parts").mkdir()
        (self.folder/"parts/all of it.bin").write_bytes(bytes(g.bin))
        (self.folder/"parts/wall.png").write_bytes(png(quarters()))
        beside = json.loads(json.dumps(g.root))
        beside["buffers"][0]["uri"], beside["images"] = "parts/all%20of%20it.bin", [{"uri": "parts/wall.png"}]
        rows, there = self.rows_of(json.dumps(beside).encode(), "beside.gltf")
        np.testing.assert_array_equal(rows, plain)
        self.assertEqual(there.report["pictures"], {"Wall": {"base": "wall.png"}})

    def test_the_other_kinds_of_file(self):
        """The same wall as .obj with its .mtl and picture, .ply and .stl."""
        (self.folder/"wall.png").write_bytes(png(quarters()))
        (self.folder/"wall.mtl").write_text("newmtl Wall\nKd 1 1 1\nmap_Kd wall.png\n")
        obj = "mtllib wall.mtl\nv -1 0 0\nv 1 0 0\nv 1 2 0\nv -1 2 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl Wall\nf 1/1 2/2 3/3 4/4\n"
        look = self.draw(self.stage(obj.encode(), name="wall.obj"), surface="rgb = coreGamma(base);")
        for at, color in zip((UPPER_LEFT, UPPER_RIGHT, LOWER_LEFT, LOWER_RIGHT), quarters()[::63, ::63].reshape(-1, 3)):
            np.testing.assert_allclose(look[at], color, atol=8)
        ply = "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n" \
              "element face 1\nproperty list uchar int vertex_indices\nend_header\n-1 0 0 250 10 10\n1 0 0 250 10 10\n1 0 2 250 10 10\n-1 0 2 250 10 10\n4 0 1 2 3\n"
        middle = self.draw(self.stage(ply.encode(), name="wall.ply"))[48, 48]
        self.assertGreater(middle[0], middle[1]+80)
        p, *_, tri = wall()
        p = p[:, [0, 2, 1]]*1000                         # millimetres with Z up
        stl = b"made by a test".ljust(80)+struct.pack("<I", 2)+b"".join(struct.pack("<12fH", 0, -1, 0, *p[list(t)].ravel(), 0) for t in tri)
        rows, made = self.rows_of(stl, "wall.stl")
        self.assertEqual(made.report["size_m"], [2.0, 0.0, 2.0])
        self.assertGreater(self.draw(self.stage(stl, name="wall.stl"))[48, 48].min(), 100)


class Materials(Bench):
    """What a material asks for beyond colours: done where it can be, and said where it is left out."""

    def notes(self, glb, name="thing.glb"):
        from studio import models
        return models.take_in(self.file(glb, name))[1]["meta"]["notes"]

    def pane(self, name, glass=None, picture=None, base=None, **material):
        """A red wall in front of a blue one, as pictures of its left and its right half."""
        pictures = {} if base is None else {"baseColorTexture": base}
        g = self.covered(pbr={"baseColorFactor": [.9, .1, .1, 1]}, pictures=pictures, **material)
        if glass is not None:
            clear = {"transmissionFactor": glass}
            if picture is not None:
                clear["transmissionTexture"] = g.picture(picture)
            g.root["materials"][0]["extensions"] = {"KHR_materials_transmission": clear}
        s = self.stage(g, name=name+".glb")
        s.add("box", "#0808e8", (0, 1.4, -1), (3, .1, 3), roughness=1, shadow=False)
        look = self.draw(s, samples=4, subframes=4)[36:60]
        return look[:, 26:40].mean((0, 1)), look[:, 56:70].mean((0, 1))

    def test_only_what_its_picture_marks_is_glass(self):
        half = np.zeros((64, 64, 3), "u1")
        half[:, :32] = 255, 0, 90                         # red counts, and nothing else
        solid, glass = self.pane("solid"), self.pane("glass", 1)
        left, right = self.pane("half", 1, half)
        self.assertGreater(np.abs(solid[0]-glass[0]).max(), 60)
        np.testing.assert_allclose(left, glass[0], atol=6)
        np.testing.assert_allclose(right, solid[1], atol=3)
        half[:, :32, 0] = 128                             # half as much of it as the factor says
        some, _ = self.pane("some", 1, half)
        np.testing.assert_allclose(some, self.pane("evenly", 128/255)[0], atol=6)

    def test_glass_and_the_opacity_of_a_colour(self):
        """OPAQUE leaves out what the picture of the colours says of opacity, BLEND takes both, and a cut-out stays solid with a note."""
        half = np.zeros((64, 64, 3), "u1")
        half[:, :32] = 255
        clear = np.dstack((flat(255, 255, 255, size=64), np.zeros((64, 64), "u1")))
        glass, solid = self.pane("glass", 1, half)
        for name, more in (("opaque", dict(alphaMode="OPAQUE")), ("holes", dict(alphaMode="MASK"))):
            left, right = self.pane(name, 1, half, clear if name == "opaque" else None, **more)
            np.testing.assert_allclose(right, solid, atol=3)
            np.testing.assert_allclose(left, glass if name == "opaque" else self.pane("solid")[0], atol=6)
        _, right = self.pane("blend", 1, half, clear, alphaMode="BLEND")
        self.assertGreater(right[2], right[0]+60)         # nothing of the wall is there
        g = self.covered(alphaMode="MASK", extensions={"KHR_materials_transmission": {"transmissionFactor": 1}})
        self.assertIn("cut out and glass at once", self.notes(g, "both.glb")[0])

    def places(self, base, glow, turned=False, second=False):
        """A wall with two pictures. The first can be turned by its own KHR_texture_transform, the second can lie on a second
        set of places. Both ways take a point at u, v to other places of the picture."""
        g = self.covered(pbr={"baseColorFactor": [1, 1, 1, 1]}, pictures={"baseColorTexture": base, "emissiveTexture": glow}, emissiveFactor=[1, 1, 1])
        look = g.root["materials"][0]
        if turned:                                        # 1-v, u
            look["pbrMetallicRoughness"]["baseColorTexture"]["extensions"] = {"KHR_texture_transform": {"rotation": -np.pi/2, "offset": [1, 0]}}
        if second:                                        # v, 1-u
            u, v = np.array(wall()[2]).T
            g.root["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"] = g.rows(np.stack((v, 1-u), 1))
            look["emissiveTexture"]["texCoord"] = 1
        return g

    def maps_against_baked(self, turned, second):
        """How far such a wall is from one whose pictures are turned themselves, and what is said about it."""
        base, glow = quarters(), np.zeros((64, 64, 3), "u1")
        glow[:32, :32], glow[32:, 32:] = (0, 0, 250), (0, 120, 0)
        baked = self.places(np.rot90(base) if turned else base, np.rot90(glow, 3) if second else glow)
        with_places = self.places(base, glow, turned, second)
        return self.apart(with_places, baked), self.notes(with_places, "places.glb")

    def apart(self, *models):
        """The largest difference on any channel within the four quarters of the picture on a wall, away from where they meet."""
        first, second = (self.draw(self.stage(g, name=name)) for g, name in zip(models, ("places.glb", "baked.glb")))
        return max(np.abs(first-second)[y-6:y+7, x-6:x+7].max() for y, x in (UPPER_LEFT, UPPER_RIGHT, LOWER_LEFT, LOWER_RIGHT))

    def test_a_map_alone_lies_its_own_way(self):
        """What the next test needs to fail for the right reason: the pictures it compares with are turned the right way."""
        base = quarters()
        for name, want in (("turned", np.rot90(base)), ("second", np.rot90(base, 3))):
            g = self.places(base, base, **{name: True})
            look = g.root["materials"][0]
            glow = look.pop("emissiveTexture")
            del look["emissiveFactor"]
            if name == "second":
                look["pbrMetallicRoughness"]["baseColorTexture"] = glow
            baked = self.covered(pbr={"baseColorFactor": [1, 1, 1, 1]}, pictures={"baseColorTexture": want})
            with self.subTest(name):
                self.assertLessEqual(self.apart(g, baked), 2)

        # Whatever breaks in the comparison itself shows here and not as the failure that is expected below.
        self.assertEqual(self.maps_against_baked(False, False)[1], [])
        self.assertLessEqual(self.maps_against_baked(False, False)[0], 2)

    @unittest.expectedFailure                             # a map that lies another way than the first is left out until pull request 45 of embwl0x/ashen-engine is in
    def test_every_map_lies_its_own_way(self):
        """One map turned by its own KHR_texture_transform and one on the second set of places."""
        self.assertLessEqual(self.maps_against_baked(True, True)[0], 2)

    def test_a_glass_picture_and_what_the_user_sets(self):
        from studio import models
        g = self.covered()
        g.root["materials"][0]["extensions"] = {"KHR_materials_transmission": {"transmissionFactor": 1, "transmissionTexture": g.picture(quarters())}}
        g.root["textures"][0]["sampler"] = g.add("samplers", wrapS=33071, wrapT=33648, magFilter=9728)
        file = self.file(g)
        name, saved = models.take_in(file)
        self.assertEqual(saved["paints"][0]["samplers"][0], (33071, 33648, 0, 9728))
        paint = next(iter(models.load(name).meshes.values())).paint
        self.assertEqual((paint.veil, paint.pictures[0].shape), (2, (64, 64, 4)))
        self.assertEqual(saved["report"]["pictures"], {"Wall": {"glass": "picture 1"}})
        _, saved = models.take_in(file, {"materials": {"Wall": {"see_through": 0}}})
        self.assertEqual((saved["paints"][0]["pictures"][0], saved["paints"][0]["numbers"][3], saved["paints"][0]["numbers"][11]), (None, 1, 0))

    def test_every_extension_without_effect_is_named(self):
        names = "clearcoat", "sheen", "iridescence", "anisotropy", "specular", "ior", "volume", "diffuse_transmission", "dispersion", "made_up"
        for k, name in enumerate(names):
            name = "KHR_materials_"+name
            for needed in (False, True):
                g = self.covered(extensions={name: {"x": 1}})
                if needed:
                    g.root["extensionsRequired"] = [name]
                notes = self.notes(g, f"e{k}{int(needed)}.glb")
                with self.subTest(name, needed=needed):
                    self.assertEqual(len(notes), 1+needed, notes)
                    self.assertRegex(notes[0], "^Wall: (drawn without its |Ashen does not know its "+name+")")
                    if needed:
                        self.assertIn("must not be shown without "+name, notes[1])
        g = self.covered(extensions={"KHR_materials_emissive_strength": {"emissiveStrength": 2}, "KHR_materials_unlit": {}})
        g.root["extensionsRequired"] = ["KHR_materials_emissive_strength", "KHR_materials_unlit", "KHR_texture_transform"]
        self.assertEqual(self.notes(g, "shown.glb"), [])
        g = self.covered(extensions={"MAKER_"+"x"*500+str(k): {} for k in range(5000)})
        self.assertLess(len(" ".join(self.notes(g, "many.glb"))), 500)

    def test_bumps_lie_the_way_the_tangents_say(self):
        """The fourth number of a tangent says whether up in the picture is up on the shape. Agreeing with the places of the
        picture changes nothing, also where those are mirrored."""
        def light(name, tangent=None, mirror=False, some=False, **own):
            from studio import models
            g = self.covered(pictures={"normalTexture": flat(128, 215, 205, size=16)})
            has = g.root["meshes"][0]["primitives"][0]["attributes"]
            if mirror:
                has["TEXCOORD_0"] = g.rows(np.array(wall()[2])*(-1, 1))
            if tangent is not None:
                rows = np.tile(np.array(tangent, "f4"), (4, 1))
                if some:                                   # one of its two triangles
                    has["TANGENT"] = g.rows(rows)
                    p, n, uv, _ = wall()
                    g.root["meshes"][0]["primitives"].append(dict(g.root["meshes"][0]["primitives"][0], attributes=dict(has, TANGENT=g.rows(rows*(1, 1, 1, -1)))))
                else:
                    has["TANGENT"] = g.rows(rows)
            name, saved = models.take_in(self.file(g, name+".glb"), {"materials": {"Wall": own}} if own else None)
            s = self.stage(sun=(0, -1, 1))
            s.model(name)
            return self.draw(s)[40:60, 40:60].mean(), saved["meta"]["notes"]
        plain, _ = light("none")
        turned, _ = light("directx", normals="directx")
        self.assertGreater(plain, turned+40)
        for name, tangent, mirror, want in (("agrees", (1, 0, 0, 1), False, plain), ("over", (1, 0, 0, -1), False, turned), ("mirrored", (-1, 0, 0, -1), True, plain),
                                            ("mirrored_over", (-1, 0, 0, 1), True, turned), ("none_at_all", (0, 0, 0, 0), False, plain), ("nowhere", (float("nan"),)*4, False, plain)):
            with self.subTest(name):
                got, notes = light(name, tangent, mirror)
                self.assertAlmostEqual(got, want, delta=1)
                self.assertEqual(notes, [])
        self.assertAlmostEqual(light("own", (1, 0, 0, -1), normals="opengl")[0], plain, delta=1)
        for name, more in (("across", dict(tangent=(-1, 0, 0, 1))), ("mixed", dict(tangent=(1, 0, 0, 1), some=True))):
            with self.subTest(name):
                self.assertRegex(light(name, **more)[1][0], "bumps were made for other directions")

    def test_a_shell_turned_inside_out_is_told_and_can_go(self):
        """The outline of a drawn figure: a black ball turned inside out round a white one."""
        from studio import models
        def figure(shell, **black):
            g = self.covered(pbr={"baseColorFactor": [.8, .8, .8, 1]})
            p, n, uv, tri = ball(24, .9)
            g.root["nodes"][0]["mesh"] = g.mesh(p, n, uv, tri, 0)
            if shell:
                g.add("materials", name="Outline", pbrMetallicRoughness=dict(baseColorFactor=[0, 0, 0, 1], metallicFactor=0), **black)
                p, n, uv, tri = ball(24, .95)
                g.node(mesh=g.mesh(p, -n, uv, tri[:, ::-1], 1))
            return g
        middle = lambda name: self.draw(self.named(name))[44:52, 44:52].mean()
        alone, _ = models.take_in(self.file(figure(False), "alone.glb"))
        file = self.file(figure(True), "outlined.glb")
        name, saved = models.take_in(file)
        self.assertRegex(" ".join(saved["meta"]["notes"]), "^Outline: a closed shape turned inside out")
        self.assertLess(middle(name), middle(alone)-60)
        name, _ = models.take_in(file, {"materials": {"Outline": {"see_through": 1}}})
        self.assertAlmostEqual(middle(name), middle(alone), delta=3)
        self.assertEqual(self.notes(figure(True, doubleSided=True), "both.glb"), [])

    def named(self, name):
        s = self.stage()
        s.model(name)
        return s


CORNERS, POINTS = [0, 1, 2, -4], [-1, 0, 0, 1, 0, 0, 1, 2, 0, -1, 2, 0]


def entry(at, name, values=b"", count=0, inside=()):
    body, start = b"", at+13+len(name)+len(values)
    for make in inside:
        body += make(start+len(body))
    body += bytes(13) if inside else b""
    return struct.pack("<IIIB", start+len(body), count, len(values), len(name))+name+values+body


node = lambda name, values=(), inside=(): lambda at: entry(at, name, b"".join(values), len(values), inside)
long, text = lambda v: b"L"+struct.pack("<q", v), lambda v: b"S"+struct.pack("<I", len(v))+v


def array(code, kind, a, packed=False, count=None):
    raw = np.array(a, kind).tobytes()
    raw = zlib.compress(raw) if packed else raw
    return code+struct.pack("<III", len(a) if count is None else count, packed, len(raw))+raw


def fbx(P=None, I=None, links=None, layers=0, copies=1):
    """A wall, or some walls. Each layer lays one place of a picture on all of its corners."""
    out = b"Kaydara FBX Binary  \0\x1a\0"+struct.pack("<I", 7400)
    whole = lambda k: b"I"+struct.pack("<i", k)
    sheets = [node(b"LayerElementUV", (whole(k),), (node(b"Name", (text(b"sheet%d" % k),)), node(b"MappingInformationType", (text(b"AllSame"),)),
                                                    node(b"ReferenceInformationType", (text(b"Direct"),)), node(b"UV", (array(b"d", "<f8", [.5, .5]),)))) for k in range(layers)]
    walls = [make for k in range(1, 2*copies, 2) for make in (
        node(b"Geometry", (long(k), text(b"wall\0\1Geometry"), text(b"Mesh")), (
            node(b"Vertices", (P or array(b"d", "<f8", POINTS, True),)), node(b"PolygonVertexIndex", (I or array(b"i", "<i4", CORNERS),)), *sheets)),
        node(b"Model", (long(k+1), text(b"wall\0\1Model"), text(b"Mesh"))))]
    links = [pair for k in range(1, 2*copies, 2) for pair in ((k, k+1), (k+1, 0))] if links is None else links
    for make in (node(b"FBXHeaderExtension", (), (node(b"FBXVersion", (whole(7400),)),)), node(b"Objects", (), walls),
                 node(b"Connections", (), tuple(node(b"C", (text(b"OO"), long(a), long(b))) for a, b in links))):
        out += make(len(out))
    return out+bytes(13)


CHILD = """
import resource
resource.setrlimit(resource.RLIMIT_AS, (2_500_000_000,)*2)              # whatever goes wrong, the machine stays well
import json, os, re, resource, signal, sys, time
sys.path[:0] = json.loads(sys.argv[1])
import numpy as np
from pathlib import Path
from studio import found, models
from studio.schema import Problem

found.budget.room = 1 << 29                                             # the same on every machine
def late(*_):
    raise SystemExit("too late")
signal.signal(signal.SIGALRM, late)
models.HOME = Path(sys.argv[2])/"models"
peak = lambda: int(re.search(r"VmHWM:\\s+(\\d+)", Path("/proc/self/status").read_text())[1]) >> 10   # ru_maxrss starts at what the parent had
for path in sorted(Path(sys.argv[2]).glob(sys.argv[3])):
    before, start = peak(), time.monotonic()
    signal.alarm(60)
    try:
        name, _ = models.take_in(path)
        made = models.load(name)
        said = "drawn "+str(all(np.isfinite(made.points(t)).all() for t in (0, .5)))
    except Problem as e:
        said = "told "+str(e)
    except BaseException as e:
        said = "BROKE "+repr(e)[:300]
    signal.alarm(0)
    path.unlink()
    print(json.dumps([path.name, said, round(time.monotonic()-start, 2), peak()-before]), flush=True)
"""


def changed(data, *path, to=None, drop=False):
    """A .glb file with one place of its text changed."""
    size = struct.unpack_from("<I", data, 12)[0]
    root = json.loads(data[20:20+size])
    *way, last = path
    one = root
    for k in way:
        one = one[k]
    if drop:
        del one[last]
    else:
        one[last] = to
    return pack(json.dumps(root).encode(), data[28+size:])


class Hostile(Bench):
    """Files made to do harm. Each ends in words or in a model, soon and without much memory."""

    SECONDS, MEGABYTES = 20, 700

    def file(self, glb, name="thing.glb"):
        path = super().file(glb, name)
        self.assertLess(Path(path).stat().st_size, 20_000_000)   # it only has to ask for much
        return path

    def told(self, pattern="*.gl*"):
        """What becomes of the files in the folder, one after another in a process of its own."""
        import subprocess
        import sys
        ways = [p for p in sys.path if p.startswith(str(ROOT))]
        done = subprocess.run([sys.executable, "-I", "-B", "-c", CHILD, json.dumps(ways), str(self.folder), pattern], capture_output=True, text=True, timeout=600)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        out = {}
        for name, said, seconds, megabytes in map(json.loads, done.stdout.splitlines()):
            with self.subTest(name):
                self.assertNotIn("BROKE", said)
                self.assertNotIn("False", said)
                self.assertLess(seconds, self.SECONDS)
                self.assertLess(megabytes, self.MEGABYTES)
            out[name] = said
        return out

    def test_a_table_of_crooked_files(self):
        good, lean = self.covered(pictures={"baseColorTexture": quarters()}).data(), bar().data()
        head = 20+struct.unpack_from("<I", good, 12)[0]
        many = 1 << 40
        view, accessor, node = ("bufferViews", 0), ("accessors", 0), ("nodes", 0)
        key, look = ("animations", 0, "channels", 0), ("materials", 0)
        base = *look, "pbrMetallicRoughness", "baseColorTexture"
        cases = {
            "empty": (b"", "not a glTF file"), "only_a_name": (b"glTF", "damaged"), "cut_in_the_header": (good[:15], "not a glTF file|damaged"),
            "cut_in_the_text": (good[:head//2], "not complete"), "cut_before_the_numbers": (good[:head], "not complete"), "cut_in_the_numbers": (good[:-900], "not complete"),
            "short_but_says_so": (struct.pack("<4sII", b"glTF", 2, head)+good[12:head], "numbers are missing"),
            "a_block_past_the_end": (good[:12]+struct.pack("<I", 1 << 31)+good[16:], "past its end"), "text_that_is_none": (pack(b"{]", b""), "not a glTF file"),
            "a_list_instead": (pack(b"[1]", b""), "not a glTF file"), "deep_text": (pack(b"["*200000, b""), "not a glTF file"),
            "a_million_brackets": (pack(b'{"asset":{"version":"2.0"},"x":['+b"[],"*4_500_000+b"[]]}", b""), "more than this computer"),
            "a_view_past_the_end": (changed(good, *view, "byteOffset", to=many), "end too early"), "a_view_of_terabytes": (changed(good, *view, "byteLength", to=many), "end too early"),
            "a_place_before_the_start": (changed(good, *view, "byteOffset", to=-4), "no whole number"), "a_place_in_halves": (changed(good, *view, "byteOffset", to=1.5), "no whole number"),
            "a_narrow_stride": (changed(good, "bufferViews", 1, "byteStride", to=1), "past its end"), "a_wide_stride": (changed(good, "bufferViews", 1, "byteStride", to=many), "past its end"),
            "too_many_rows": (changed(good, *accessor, "count", to=many), "past its end"), "rows_out_of_nothing": (changed(changed(good, *accessor, "bufferView", drop=True), *accessor, "count", to=many), "cannot be"),
            "fewer_rows_than_none": (changed(good, *accessor, "count", to=-1), "no whole number"), "an_unknown_kind": (changed(good, *accessor, "componentType", to=7), "unknown kind"),
            "corners_of_other_points": (changed(good, "accessors", 3, "bufferView", to=0), "damaged"),
            "a_sparse_change_past_the_end": (changed(good, *accessor, "sparse", to=dict(count=1, indices=dict(bufferView=0, componentType=5125, byteOffset=8), values=dict(bufferView=0))), "past its end"),
            "sparse_changes_without_end": (changed(good, *accessor, "sparse", to=dict(count=many, indices=dict(bufferView=0, componentType=5123), values=dict(bufferView=0))), "past its end"),
            "a_node_under_itself": (changed(good, *node, "children", to=[0]), "stands? on itself"), "a_node_that_is_not_there": (changed(good, *node, "children", to=[99]), "not there"),
            "a_mesh_that_is_not_there": (changed(good, *node, "mesh", to=5), "damaged"), "a_material_that_is_not_there": (changed(good, "meshes", 0, "primitives", 0, "material", to=9), "not there"),
            "a_material_that_is_a_list": (changed(good, "meshes", 0, "primitives", 0, "material", to=[1]), "damaged"),
            "not_a_number": (changed(good, *node, "translation", to=[float("nan"), 0, 0]), "not made of numbers"), "no_end": (changed(good, *node, "scale", to=[float("inf"), 1, 1]), "not made of numbers"),
            "out_of_the_world": (changed(good, *node, "translation", to=[1e300, 0, 0]), "nowhere"), "no_turn_at_all": (changed(good, *node, "rotation", to=[0, 0, 0, 0]), "drawn"),
            "a_bone_that_is_not_there": (changed(lean, "skins", 0, "joints", to=[1, 77]), "not there"), "too_few_bones": (changed(lean, "skins", 0, "joints", to=[1]), "not there"),
            "a_clip_of_nothing": (changed(lean, *key, "target", "node", to=77), "not there"), "a_clip_without_keys": (changed(lean, *key, "sampler", to=3), "damaged"),
            "a_picture_of_a_picture": (changed(good, "images", 0, "bufferView", to=0), "drawn"),
            "a_note_instead_of_text": (changed(good, "images", 0, to={"uri": 7}), "damaged"),
            "two_blocks_of_text": (good[:8]+struct.pack("<I", len(good)+head-12)+good[12:head]+good[12:], "drawn"), "a_flat_scale": (changed(good, *node, "scale", to=[0, 1, 1]), "drawn"),
            "no_scale_at_all": (changed(good, *node, "scale", to=[0, 0, 0]), "no size"), "a_matrix_of_15": (changed(good, *node, "matrix", to=[1.]*15), "not made of numbers"),
            "a_matrix_of_nothing": (changed(good, *node, "matrix", to=[0.]*16), "no size"), "a_second_scene_before_the_first": (changed(good, "scene", to=-1), "no whole number"),
            "a_mode_that_is_a_list": (changed(good, *look, "alphaMode", to=["MASK"]), "damaged"), "a_mode_nobody_knows": (changed(good, *look, "alphaMode", to="MULTIPLY"), "drawn"),
            "a_colour_of_three": (changed(good, *look, "pbrMetallicRoughness", "baseColorFactor", to=[1, 1, 1]), "not made of numbers"),
            "a_colour_past_all_light": (changed(good, *look, "pbrMetallicRoughness", "baseColorFactor", to=[1e39, -5, 1, 1]), "drawn"),
            "roughness_that_is_none": (changed(good, *look, "pbrMetallicRoughness", "roughnessFactor", to=float("nan")), "not made of numbers"),
            "places_that_are_not_there": (changed(good, *base, "texCoord", to=7), "drawn"), "places_before_the_first": (changed(good, *base, "texCoord", to=-1), "no whole number"),
            "a_transform_that_is_a_word": (changed(good, *base, "extensions", to={"KHR_texture_transform": {"scale": "x"}}), "damaged"),
            "a_transform_without_end": (changed(good, *base, "extensions", to={"KHR_texture_transform": {"offset": [float("inf"), 0]}}), "not made of numbers"),
            "extensions_that_are_a_list": (changed(good, *look, "extensions", to=[1]), "damaged"), "an_extension_that_is_nothing": (changed(good, *look, "extensions", to={"KHR_materials_emissive_strength": None}), "damaged"),
            "glass_that_is_a_list": (changed(good, *look, "extensions", to={"KHR_materials_transmission": {"transmissionFactor": [1]}}), "not made of numbers"),
            "a_coat_that_is_a_list": (changed(good, *look, "extensions", to={"KHR_materials_clearcoat": [1]}), "drawn"),
            "what_it_needs_as_numbers": (changed(good, "extensionsRequired", to=[1, None]), "cannot be shown without 1"),
            "lights_that_are_a_word": (changed(good, "extensions", to={"KHR_lights_punctual": "x"}), "drawn"),
        }
        wide = lambda n: b"\x89PNG\r\n\x1a\n"+self.chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0))+self.chunk(b"IDAT", zlib.compress(bytes(1000)))+self.chunk(b"IEND", b"")
        for n in (30000, 1 << 30):                       # a gigabyte or an exabyte from a hundred bytes
            cases[f"a_picture_{n}_wide"] = changed(good, "images", 0, to={"uri": "data:image/png;base64,"+base64.b64encode(wide(n)).decode()}), "drawn"
        # One million points that ten thousand shapes use, one after another.
        g = Glb()
        p = np.zeros((100_000, 3), "f4")
        p[:, 0], p[::3, 1], p[1::3, 2] = np.arange(100_000), 1, 1
        at, tri = g.rows(p), g.rows(np.arange(99_999), "<u4")
        for k in range(3000):
            g.node(mesh=g.add("meshes", primitives=[dict(attributes=dict(POSITION=at, NORMAL=at), indices=tri)]))
        cases["one_list_for_all"] = g.data(), "triangles|more than this computer"
        g = self.covered()
        g.root["nodes"] = [dict(mesh=0, children=[k+1]) for k in range(30_000)]+[dict(mesh=0)]
        cases["a_tower_of_nodes"] = g.data(), "too many others"
        g = self.covered()
        g.root["nodes"] += [dict(children=[k+2]) for k in range(150_000)]
        g.root["nodes"][-1]["children"] = [1]
        cases["a_ring_beside_the_scene"] = g.data(), "stands? on itself"
        g = self.covered()
        g.root["meshes"][0]["primitives"] *= 300
        g.root["nodes"] = [dict(mesh=0)]*2000
        g.root["scenes"][0]["nodes"] = list(range(2000))
        cases["parts_without_end"] = g.data(), "more than 65,536 parts"
        g = bar()                                        # keys that are nowhere in the file, for one bone again and again
        g.root["accessors"] += [dict(componentType=5126, type=kind, count=1 << 20) for kind in ("SCALAR", "VEC4")]
        n = len(g.root["accessors"])
        g.root["animations"][0]["samplers"][0].update(input=n-2, output=n-1)
        g.root["animations"][0]["channels"] *= 1000
        cases["keys_without_end"] = g.data(), "more than this computer"
        g = bar()
        g.root["animations"] *= 5000
        cases["clips_without_end"] = g.data(), "more than 4,096 clips"
        g = self.covered()
        g.root["meshes"][0]["primitives"][0]["targets"] = [{"POSITION": 0}]*1000
        g.root["nodes"] = [dict(mesh=0)]*1000
        cases["face_shapes_without_end"] = g.data(), "face shapes"
        cases.update(self.crowds())
        self.assertGreater(len(cases), 40)
        self.table(cases)

    def table(self, cases, end=".glb"):
        for name, (data, _) in cases.items():
            self.file(data, name+end)
        said = self.told()
        self.assertEqual(set(said), {name+end for name in cases})
        for name, (_, words) in cases.items():
            with self.subTest(name):
                self.assertRegex(said[name+end], words)

    def crowds(self):
        """Copies that EXT_mesh_gpu_instancing asks for, wrongly or without end."""
        name, many = "EXT_mesh_gpu_instancing", 1 << 22

        def crowd(nodes=1, glb=None, **rows):
            """A wall whose copies stand as `rows` say: a list, how many rows of nothing, or an accessor as it is."""
            g = glb or self.covered()
            has = {}
            for word, one in rows.items():
                if isinstance(one, int):
                    one = dict(componentType=5126, type="VEC4" if word == "ROTATION" else "VEC3", count=one)
                has[word] = g.add("accessors", **one) if isinstance(one, dict) else g.rows(one)
            g.root["nodes"][0]["extensions"] = {name: dict(attributes=has)}
            g.root["scenes"][0]["nodes"] += range(len(g.root["nodes"]), len(g.root["nodes"])+nodes-1)
            g.root["nodes"] += [dict(g.root["nodes"][0])]*(nodes-1)
            return g
        two, turns = [(0, 0, 0), (3, 0, 0)], [(0, 0, 0, 1), (0, 1, 0, 0)]
        nan, inf = float("nan"), float("inf")
        cases = {
            "copies_without_end": (crowd(TRANSLATION=many), "more than 65,536 parts"), "one_copy_too_many": (crowd(TRANSLATION=65_537), "more than 65,536 parts"),
            "copies_past_all_numbers": (crowd(TRANSLATION=1 << 40), "same positive number"), "copies_of_nodes_without_end": (crowd(3000, TRANSLATION=1000), "more than 65,536 parts"),
            "one_list_of_copies_for_all": (crowd(60_000, TRANSLATION=100), "Too many mesh instances"), "copies_that_only_have_numbers_of_their_own": (crowd(60_000, _ID=70), "Too many|65,536 parts"),
            "fewer_copies_than_none": (crowd(TRANSLATION=-2), "no whole number"), "no_copies": (crowd(TRANSLATION=0), "same positive number"),
            "copies_in_halves": (crowd(TRANSLATION=dict(componentType=5126, type="VEC3", count=1.5)), "no whole number"), "copies_that_are_true": (crowd(TRANSLATION=dict(componentType=5126, type="VEC3", count=True)), "no whole number"),
            "copies_past_the_end": (crowd(TRANSLATION=dict(bufferView=0, componentType=5126, type="VEC3", count=500)), "past its end"),
            "more_places_than_sizes": (crowd(TRANSLATION=two, SCALE=[(1, 1, 1)]), "same positive number"), "more_places_than_numbers_of_their_own": (crowd(TRANSLATION=two, _ID=5), "same positive number"),
            "a_copy_nowhere": (crowd(TRANSLATION=[(0, 0, 0), (nan, 0, 0)]), "invalid transform"), "a_copy_without_end": (crowd(SCALE=[(1, 1, 1), (1, inf, 1)]), "invalid transform"),
            "a_copy_turned_by_nothing": (crowd(ROTATION=[(0, 0, 0, 1), (0, 0, nan, 1)]), "invalid transform"), "a_copy_without_a_turn": (crowd(ROTATION=[(0, 0, 0, 1), (0, 0, 0, 0)]), "invalid transform"),
            "a_copy_out_of_the_world": (crowd(TRANSLATION=[(0, 0, 0), (3e38, 0, 0)]), "nowhere"), "a_copy_larger_than_the_world": (crowd(SCALE=[(1, 1, 1), (3e38, 3e38, 3e38)]), "nowhere"),
            "copies_without_a_size": (crowd(SCALE=[(0, 0, 0)]*2), "drawn"), "copies_that_are_mirrored": (crowd(TRANSLATION=two, SCALE=[(1, 1, 1), (-1, -2, 1)], ROTATION=turns), "drawn"),
            "copies_that_say_nothing": (crowd(), "no attributes"), "copies_of_another_kind": (crowd(TRANSLATION=dict(componentType=5123, type="VEC3", count=2)), "unsupported format"),
            "copies_in_a_word": (crowd(LIKE=two), "unsupported format"), "turns_of_three": (crowd(ROTATION=two), "unsupported format"),
            "skins_that_can_do_without": (crowd(glb=bar(), TRANSLATION=many), "drawn")}
        for word, has in (("a_list", []), ("nothing", None), ("a_list_that_is_not_there", {"TRANSLATION": 99}), ("a_list_before_the_first", {"TRANSLATION": -1}), ("a_word", {"TRANSLATION": "x"})):
            g = crowd()
            g.root["nodes"][0]["extensions"][name]["attributes"] = has
            cases["copies_as_"+word] = g, "no attributes|not there|no whole number"
        g = crowd(TRANSLATION=two)
        g.root["nodes"][0]["extensions"][name] = 7
        cases["copies_as_a_number"] = g, "damaged"
        g = crowd(glb=bar(), TRANSLATION=two)
        g.root["extensionsRequired"] = [name]
        cases["skins_that_cannot_do_without"] = g, "skinned mesh in this file bends with bones"
        g = crowd(3, TRANSLATION=many)                   # nothing to show, so nothing to count but the copies
        g.root["meshes"].append(dict(primitives=[]))
        for node in g.root["nodes"]:
            node["mesh"] = 1
        cases["copies_of_nothing"] = g, "Too many mesh instances"
        g = crowd(TRANSLATION=many, SCALE=many)          # only points, which are left out with all of their copies
        g.root["meshes"].append(dict(primitives=[dict(g.root["meshes"][0]["primitives"][0], mode=0)]))
        g.root["nodes"] = [dict(g.root["nodes"][0], mesh=1), dict(mesh=0)]
        g.root["scenes"][0]["nodes"] = [0, 1]
        cases["copies_of_what_is_left_out"] = g, "drawn"
        return {k: (g.data(), words) for k, (g, words) in cases.items()}

    def test_a_table_of_crooked_copies_as_text(self):
        """The copies of the table above, from .gltf files that carry their numbers as text."""
        self.table({k: (written(data), words) for k, (data, words) in self.crowds().items()}, ".gltf")

    @staticmethod
    def chunk(kind, data):
        from zlib import crc32
        return struct.pack(">I", len(data))+kind+data+struct.pack(">I", crc32(kind+data))

    def test_hundreds_of_files_with_wrong_bytes(self):
        """Any byte of a file with bones, a clip and a picture, and the end of it at any place."""
        g = bar()
        g.root["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] = g.picture(quarters())
        good, rng = g.data(), np.random.default_rng(12)
        text = 20+struct.unpack_from("<I", good, 12)[0]
        for k in range(400):
            bad = bytearray(good)
            for at in rng.integers(0, text if k % 2 else len(good), rng.integers(1, 5)):
                bad[at] = rng.integers(0, 256)
            self.file(bytes(bad), f"flip{k:03}.glb")
        for k, at in enumerate(rng.integers(0, len(good), 60)):
            self.file(good[:at], f"stop{k:03}.glb")
        said = self.told()
        self.assertEqual(len(said), 460)
        self.assertFalse([name for name, words in said.items() if name.startswith("stop") and not words.startswith("told")])
        self.assertGreater(sum(words.startswith("told") for words in said.values()), 150)

    def test_it_reads_nothing_outside_its_own_folder(self):
        """Not by dots, not by a whole path, a link or an address."""
        g = self.covered(pictures={"baseColorTexture": quarters()})
        g.data()
        inner = self.folder/"inner"
        inner.mkdir()
        (self.folder/"secret.bin").write_bytes(bytes(g.bin))
        (self.folder/"secret.png").write_bytes(png(quarters()))
        (inner/"link.bin").symlink_to(self.folder/"secret.bin")
        (inner/"link.png").symlink_to(self.folder/"secret.png")
        (inner/"textures").symlink_to(self.folder)
        from studio import models
        from studio.schema import Problem
        real, opened = Path.read_bytes, []
        ways = "../secret", "%2e%2e/secret", "..\\secret", str(self.folder/"secret"), "file://"+str(self.folder/"secret"), "http://127.0.0.1:9/secret", "//127.0.0.1/secret", "link", "textures/secret", "a/../../secret", "secret"
        with patch.object(Path, "read_bytes", lambda p: (opened.append(p.resolve()), real(p))[1]):
            for k, way in enumerate(ways):
                root = json.loads(json.dumps(g.root))
                root["buffers"][0]["uri"] = way+".bin"
                (inner/f"numbers{k}.gltf").write_text(json.dumps(root))
                with self.subTest(way), self.assertRaisesRegex(Problem, "outside its own folder|not beside it"):
                    models.take_in(inner/f"numbers{k}.gltf")
                root["buffers"][0]["uri"], root["images"] = "own.bin", [{"uri": way+".png"}]
                (inner/"own.bin").write_bytes(bytes(g.bin))
                (inner/f"picture{k}.gltf").write_text(json.dumps(root))
                with self.subTest(way):
                    meta = models.take_in(inner/f"picture{k}.gltf")[1]["meta"]
                    self.assertEqual([use for _, use, _ in meta["lost"]], ["base"])
        self.assertFalse([p for p in opened if p.name.startswith("secret")])

    def test_a_picture_past_the_limit_of_pillow_is_called_too_large(self):
        from studio import paint
        for kind in ("JPEG", "PNG"):
            out, notes = BytesIO(), []
            Image.new("L", (110, 110), 90).save(out, kind)
            with self.subTest(kind), patch.object(Image, "MAX_IMAGE_PIXELS", 5000):
                self.assertIsNone(paint.pixels(out.getvalue(), notes, "wide"))
                self.assertEqual(notes, ["wide has more than 10,000 pixels, too many to open. Save it smaller"])

    def test_a_clip_that_throws_it_out_of_the_world_is_told(self):
        """Its own pose is fine, and every key is a number."""
        from studio import models
        from studio.schema import Problem
        for far in (5., 1e13):
            g = self.covered()
            g.add("animations", name="Jump", channels=[dict(sampler=0, target=dict(node=0, path="translation"))],
                  samplers=[dict(input=g.rows([0., 1.]), output=g.rows([(0, 0, 0), (far, 0, 0)]), interpolation="LINEAR")])
            file = self.file(g, f"jump{far:.0f}.glb")
            with self.subTest(far=far):
                if far == 5:
                    self.assertEqual([c["name"] for c in models.take_in(file)[1]["meta"]["clips"]], ["Jump"])
                else:
                    with self.assertRaisesRegex(Problem, "clip Jump throws it out of the world"):
                        models.take_in(file)

    def test_pipes_and_long_lines_are_not_waited_for(self):
        """Opening a pipe stops until somebody writes to it. A line of settings before a picture was copied for each of them."""
        import os
        g = self.covered(pictures={"baseColorTexture": quarters()})
        g.data()
        for name in ("pipe.bin", "pipe.png", "pipe.mtl"):
            os.mkfifo(self.folder/name)
        root = json.loads(json.dumps(g.root))
        root["buffers"][0]["uri"] = "pipe.bin"
        self.file(json.dumps(root).encode(), "numbers.gltf")
        (self.folder/"own.bin").write_bytes(bytes(g.bin))
        root["buffers"][0]["uri"], root["images"] = "own.bin", [{"uri": "pipe.png"}]
        self.file(json.dumps(root).encode(), "picture.gltf")
        self.file(b"mtllib pipe.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl a\nf 1 2 3\n", "wall.obj")
        self.file(b"mtllib long.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl a\nf 1 2 3\n", "wall_long.obj")
        self.file(b"newmtl a\nmap_Kd "+b"-s 1 "*2_000_000+b"a.png\n", "long.mtl")
        said = {**self.told("*.gltf"), **self.told("*.obj")}
        self.assertRegex(said.pop("numbers.gltf"), "not beside it")
        self.assertEqual(set(said.values()), {"drawn True"})

    def test_a_large_picture_is_measured_before_it_is_opened(self):
        """A JPEG opens at a part of its size. Any other kind is left out with a note."""
        from studio import paint
        with patch.object(paint, "WHOLE", 100*100):
            for side, opened in ((100, 100), (110, 55), (390, 98), (3000, None)):
                for kind in ("JPEG", "PNG"):
                    out, notes = BytesIO(), []
                    Image.new("L", (side, side), 90).save(out, kind)
                    got = paint.pixels(out.getvalue(), notes, "wide")
                    want = opened if kind == "JPEG" or side <= 100 else None
                    with self.subTest(side=side, kind=kind):
                        self.assertEqual(got is None, want is None, notes)
                        if want is None:
                            self.assertIn("too many to open", notes[0])
                        else:
                            self.assertEqual((got.shape[:2], notes), ((want, want), []))

    def test_an_fbx_or_obj_file_gets_no_picture_from_elsewhere(self):
        (self.folder/"private").mkdir()
        (self.folder/"private/me.png").write_bytes(png(quarters()))
        (self.folder/"textures").mkdir()
        (self.folder/"textures/skin.png").write_bytes(png(quarters()))
        (self.folder/"source").mkdir()
        from studio.paint import Shelf
        for closed in (True, False):
            shelf = Shelf(self.folder/"source/thing.fbx", closed=closed)
            for way in ("../private/me.png", str(self.folder/"private/me.png"), "..\\private\\me.png"):
                self.assertIsNone(shelf.find([way]))
            self.assertEqual(shelf.find(["C:\\work\\skin.png"]) is None, closed)     # beside its folder, where stores put them
            self.assertIsNotNone(shelf.find([str(self.folder/"private/me.png")], chosen=True))

    def test_fbx_files_with_wrong_numbers(self):
        """A small one as text and in binary, cut and changed, and arrays that unpack to far more than they are."""
        good = fbx()
        zeros = zlib.compress(bytes(1 << 26))
        bomb = lambda count: b"d"+struct.pack("<III", count, 1, len(zeros))+zeros
        files = {"good": good, "bomb": fbx(P=bomb(1 << 27)), "larger_bomb": fbx(P=bomb((1 << 32)-1)), "short_array": fbx(P=array(b"d", "<f8", POINTS, True, 13)), "outside": fbx(I=array(b"i", "<i4", [0, 1, 9, -4])),
                 "before": fbx(I=array(b"i", "<i4", [0, 1, 2, -(1 << 31)])), "itself": fbx(links=((1, 2), (2, 2))), "no_links": fbx(links=()), "not_packed": fbx(P=b"d"+struct.pack("<III", 12, 1, 9)+b"nonsense!"),
                 "deep": b"; FBX 7.4.0 project file\nFBXHeaderExtension: {\nFBXVersion: 7400\n}\n"+b"a: {"*100000, "text": b"; FBX 7.4.0 project file\nFBXHeaderExtension: {\nFBXVersion: 7400\n}\nObjects: { Geometry: 1, \"a\", \"Mesh\" { Vertices: *99999999999 { a: 1,2",
                 "numbers": b"; FBX 7.4.0 project file\nFBXHeaderExtension: {\nFBXVersion: 7400\n}\nObjects: {\nx: "+b"1,"*3_000_000+b"1\n}\n",
                 # One polygon that winds through itself. It has no ears to cut and took hours.
                 "tangle": fbx(P=array(b"d", "<f8", np.column_stack((np.random.default_rng(1).normal(size=(6000, 2)), np.zeros(6000))).ravel(), True), I=array(b"i", "<i4", [*range(5999), -6000], True))}
        rng = np.random.default_rng(5)
        for k in range(120):
            bad = bytearray(good)
            for at in rng.integers(27, len(good), rng.integers(1, 4)):
                bad[at] = rng.integers(0, 256)
            files[f"flip{k:03}"] = bytes(bad)
        for name, data in files.items():
            self.file(data, name+".fbx")
        said = self.told("*.fbx")
        self.assertEqual(len(said), len(files))
        for name, words in dict(good="drawn", bomb="unpacked", larger_bomb="larger than 8 GB", short_array="too early", outside="not there", before="not there", itself="stand on each other",
                                no_links="no surface", not_packed="unpacked", deep="bracket", text="does not end|damaged", tangle="drawn").items():
            with self.subTest(name):
                self.assertRegex(said[name+".fbx"], words)


HEAVY = """
import json, re, resource, sys
sys.path[:0] = json.loads(sys.argv[1])
from pathlib import Path
from studio import found, models
found.budget.room = 3 << 28                                             # what the smallest machine gives
resource.setrlimit(resource.RLIMIT_AS, (3_000_000_000,)*2)
models.HOME = Path(sys.argv[2]).parent/"models"
peak = lambda: int(re.search(r"VmHWM:\\s+(\\d+)", Path("/proc/self/status").read_text())[1]) >> 10   # ru_maxrss starts at what the parent had
before = peak()
name, _ = models.take_in(Path(sys.argv[2]))
read = peak()-before
made = models.load(name)
shapes = [a if a is None else a.shape for a in next(iter(made.meshes.values())).paint.pictures]
print(json.dumps([read, peak()-before, shapes, made.meta["notes"]]))
"""


class Costs(Bench):
    """What a model may take that is let in, and what is said when there is not enough."""

    def test_large_pictures_come_in_whole_within_the_limit(self):
        """A cut-out and a normal map 8192 dots wide, whose work in floats once took gigabytes. Measured in a process of its own."""
        import subprocess
        import sys
        from PIL import ImageDraw
        g = Glb()
        def large(mode, ground, ink):
            im = Image.new(mode, (8192, 8192), ground)
            draw_ = ImageDraw.Draw(im)
            for k in range(12):
                draw_.ellipse([k*600, k*500, k*600+900, k*500+900], fill=(*ink, 255)[:len(mode)])
            out = BytesIO()
            im.save(out, "PNG", compress_level=1)
            return {"index": g.add("textures", source=g.add("images", bufferView=g.view(out.getvalue())))}
        g.add("materials", name="Wall", alphaMode="MASK", pbrMetallicRoughness=dict(baseColorTexture=large("RGBA", (90, 160, 60, 0), (200, 100, 90))),
              normalTexture={**large("RGB", (128, 128, 255), (160, 100, 230)), "scale": .5})
        g.node(mesh=g.mesh(*wall(), 0))
        ways = [p for p in sys.path if p.startswith(str(ROOT))]
        done = subprocess.run([sys.executable, "-I", "-B", "-c", HEAVY, json.dumps(ways), self.file(g)], capture_output=True, text=True, timeout=300)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        read, whole, shapes, notes = json.loads(done.stdout)
        self.assertEqual((shapes, notes), ([[8192, 8192, 4], None, [8192, 8192, 4], None], []))
        self.assertLess(read, 768)
        self.assertLess(whole, 1024)                      # both are 256 MB in the end

    def test_what_a_text_takes_is_known_before(self):
        """Short words cost most: a face such as f 1 2 3 takes seventy bytes for each of its characters while it is worked out."""
        import tracemalloc
        from studio import plain
        from studio.found import budget
        lines = {b"f 1 2 3": 1.6, b"f 1 2 3 4 5 6 7 8 9": 1.6, b"f 1234567 1234568 1234569": 1.6, b"f 123456/123456/123456 123457/123457/123457 123458/123458/123458": 1.6, b"f -1/-1/-1 -1/-1/-1 -1/-1/-1": 1.6,
                 b"v 0.123456 0.123456 0.123456": 2.2, b"v 1e1 1e1 1e1": 1.6, b"v 0 0 0 1 1 1": 9, b"vt 0 0": 9, b"g x": 9, b"a "*2000: 9, b"x"*4000: 9, b"": 9}
        for line, most in lines.items():
            data, asked = b"v 0 0 0\nv 0 0 0\nv 0 0 0\n"+(line+b"\n")*(300_000//(len(line)+1)), []
            tracemalloc.start()
            try:
                with patch.object(type(budget), "need", lambda _, size, counted=False: asked.append(size)):
                    plain.words(data, 0, len(data))
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            with self.subTest(line[:30]):
                self.assertLess(peak, max(asked))
                self.assertLess(max(asked), most*peak)   # nor much more, or large models would not open
        self.assertLess(plain.HANDS*85*plain.PIECE, 3 << 26)         # a quarter of what the smallest computer gives

    def test_a_text_is_counted_for_the_pieces_that_are_read_at_once(self):
        """Eight hands cost nothing where there is one piece. A Mac with 8 GB refused an ordinary file for that."""
        from studio import plain
        from studio.found import budget
        text = b"v 0 0 0\nv 1 0 0\nv 0 1 0\n"+b"f 1 2 3\n"*300
        ply = b"ply\nformat ascii 1.0\nelement vertex 300\nproperty float x\nproperty float y\nproperty float z\nelement face 100\nproperty list uchar int vertex_indices\nend_header\n"
        ply += b"".join(b"%d %d 0\n" % (k, k*k % 7) for k in range(300))+b"".join(b"3 %d %d %d\n" % (3*k, 3*k+1, 3*k+2) for k in range(100))
        stl = b"solid a\n"+b"facet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n"*50+b"endsolid a\n"

        def most(read, data, hands, piece, cpus=16):
            asked = []
            with patch.object(plain, "HANDS", hands), patch.object(plain, "PIECE", piece), patch("os.cpu_count", return_value=cpus), \
                    patch.object(type(budget), "need", lambda _, size, counted=False: asked.append(size)):
                read(data, self.folder/"a.txt")
            return max(asked)
        for read, data in ((plain.obj, text), (plain.ply, ply), (plain.stl, stl)):
            with self.subTest(read.__name__):
                self.assertEqual(most(read, data, 8, 1 << 24), most(read, data, 1, 1 << 24))
                self.assertEqual(most(read, data, 8, 200), 8*most(read, data, 1, 200))
                self.assertEqual(most(read, data, 8, 200, cpus=2), 2*most(read, data, 1, 200))

    def test_a_long_text_is_the_same_in_pieces_and_stops_at_the_most_triangles(self):
        from studio import model, plain
        from studio.found import Broken
        grid = 60
        at = np.arange(grid*grid).reshape(grid, grid)
        text = "".join(f"v {i%grid} {i//grid} {i%7}\nvt {i%grid/9} 0\n" for i in range(grid*grid))
        text += "".join(f"g part{r//20}\n"+"".join(f"f {a+1}/{a+1} {a+2}/{a+2} -{grid*grid-a-grid}/-{grid*grid-a-grid}\n" for a in at[r, :-1]) for r in range(grid-1))
        read = lambda: model.read(text.encode(), self.folder/"long.obj")
        meta, arrays, _ = read()
        self.assertEqual(sum(len(v) for k, v in arrays.items() if k.endswith(".c") and not k.startswith("clip")), 3*(grid-1)**2)
        with patch.object(plain, "PIECE", 1000):
            again = read()[1]
            self.assertEqual(again.keys(), arrays.keys())
            for k, same in arrays.items():
                np.testing.assert_array_equal(again[k], same)
            with patch.object(plain, "TRIANGLES", 1000), self.assertRaisesRegex(Broken, "more than 1,000 triangles"):
                plain.obj(text.encode(), self.folder/"long.obj")

    def test_every_list_of_bones_counts(self):
        """Thirty lists can be one short list again and again. None is large, and together they are."""
        from studio import gltf
        from studio.found import Broken, budget
        g = bar(rings=2000)
        has = g.root["meshes"][0]["primitives"][0]["attributes"]
        for k in range(1, 30):
            has[f"JOINTS_{k}"], has[f"WEIGHTS_{k}"] = has["JOINTS_0"], has["WEIGHTS_0"]
        file = gltf.File(g.data(), self.folder/"bar.glb")
        skin = np.array([0, 1]), np.tile(np.eye(4), (2, 1, 1))
        for left, fits in ((24*16000*40, True), (24*16000*20, False)):
            with self.subTest(fits=fits), budget:
                budget.left = left
                if fits:
                    self.assertEqual(len(gltf.form(file, g.root["meshes"][0]["primitives"][0], skin, ()).skin[0]), 16000)
                else:
                    with self.assertRaisesRegex(Broken, "more than this computer"):
                        gltf.form(file, g.root["meshes"][0]["primitives"][0], skin, ())

    def test_a_system_that_does_not_tell_its_memory_lets_nothing_more_through(self):
        """From the start or from one moment to the next. Then what was spent is all there is to go by."""
        from studio.found import Broken, Budget
        for told in ([None]*9, [1 << 20]+[None]*9):
            budget = Budget()
            budget.room = 1000
            with self.subTest(told=told[0]), patch.object(Budget, "taken", side_effect=told), budget:
                budget.spend(600)
                budget.need(400)
                with self.assertRaisesRegex(Broken, "more than this computer"):
                    budget.need(401)
            budget.need(1 << 50)                          # no file is being read

    def test_long_rows_and_deep_greys_keep_to_the_size(self):
        """A picture in 16 bits becomes as small as any other, and a row as long as the whole picture goes by alone."""
        from studio import paint
        for wide in (1, 512, 8192, 100_000, 1 << 26):
            some = paint.strips(1000, wide)
            self.assertEqual([s.start for s in some[1:]]+[1000], [s.stop for s in some])
            self.assertTrue(all((s.stop-s.start)*wide <= max(wide, 1 << 19) for s in some))
        for size in ((20_000, 6), (6, 20_000)):
            grey = np.full(size[::-1], 30_000, "<u2")
            for im, kind, value in ((Image.fromarray(grey), "PNG", 117), (Image.fromarray(grey.astype("i4")), "TIFF", 117), (Image.new("RGB", size, (117,)*3), "PNG", 117)):
                out, notes = BytesIO(), []
                im.save(out, kind)
                got = paint.pixels(out.getvalue(), notes, "long")
                with self.subTest(size=size, mode=im.mode):
                    self.assertEqual((max(got.shape), notes), (8192, []))
                    self.assertLessEqual(np.abs(got.astype(int)-value).max(), 1)

    def test_every_kind_of_picture_opens_in_a_fresh_process(self):
        """Pillow has no reader called MPO and stopped there, so every kind but PNG and JPEG was left out."""
        import subprocess
        import sys
        for kind in ("tga", "tiff", "webp", "bmp"):
            Image.fromarray(quarters()).save(self.folder/f"a.{kind}")
        code = "import json, sys; sys.path[:0] = json.loads(sys.argv[1]); from pathlib import Path; from studio import paint\n" \
               "for p in map(Path, sys.argv[2:]): notes = []; print(p.suffix, getattr(paint.pixels(p, notes, p.name), 'shape', None), notes)"
        ways = [p for p in sys.path if p.startswith(str(ROOT))]
        for kind in ("tga", "tiff", "webp", "bmp"):
            done = subprocess.run([sys.executable, "-I", "-B", "-c", code, json.dumps(ways), str(self.folder/f"a.{kind}")], capture_output=True, text=True, timeout=60)
            self.assertEqual((done.returncode, done.stdout.strip()), (0, f".{kind} (64, 64, 3) []"), done.stderr)

    def test_arrays_of_an_fbx_file_are_there_once(self):
        """Four hundred megabytes of zeros in less than one, as points and as corners. A second copy, or the lists made for every
        corner, would go past the 512 this process may take."""
        import subprocess
        import sys
        def zeros(code, first, kind, count):
            raw, work = np.array(first, kind).tobytes(), zlib.compressobj()
            out = work.compress(raw)+b"".join(work.compress(bytes(1 << 20)) for _ in range(400))+work.compress(bytes(1 << 20))+work.flush()
            return code+struct.pack("<III", count, 1, len(out))+out
        many = 400 << 20
        for name, data in (("points", fbx(P=zeros(b"d", POINTS, "<f8", many//24*3))), ("corners", fbx(I=zeros(b"i", CORNERS, "<i4", many//4)))):
            ways = [p for p in sys.path if p.startswith(str(ROOT))]
            done = subprocess.run([sys.executable, "-I", "-B", "-c", CHILD, json.dumps(ways), str(self.folder), Path(self.file(data, name+".fbx")).name],
                                  capture_output=True, text=True, timeout=100)
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            _, said, _, megabytes = json.loads(done.stdout)
            with self.subTest(name):
                self.assertIn("more than this computer", said)
                self.assertGreater(megabytes, 380)            # it was unpacked, so there was something to measure
                self.assertLess(megabytes, 540)

    def test_every_layer_of_a_surface_counts_until_the_next_surface(self):
        """Also where the system does not tell how much memory is taken. Forty layers of a few bytes are as large as the
        limit here. Ten surfaces with four each are too, and never there together."""
        from studio import models
        from studio.found import Budget, budget
        from studio.schema import Problem
        corners = array(b"i", "<i4", np.tile(CORNERS, 10_000), True)
        with patch.object(Budget, "taken", staticmethod(lambda: None)), patch.object(budget, "room", 12_000_000):
            for name, more, fits in (("few", dict(layers=4), True), ("many", dict(layers=40), False), ("surfaces", dict(layers=4, copies=10), True)):
                file = Path(self.file(fbx(I=corners, **more), name+".fbx"))
                with self.subTest(name):
                    if fits:
                        self.assertEqual(models.take_in(file)[1]["report"]["triangles"], 20_000*more.get("copies", 1))
                    else:
                        with self.assertRaisesRegex(Problem, "more than this computer"):
                            models.take_in(file)

    def test_large_pictures_open_one_by_one_also_when_they_end_small(self):
        """They are whole before they are halved."""
        from studio import paint
        Image.new("RGB", (4200, 4200), (9, 99, 199)).save(self.folder/"large.png", compress_level=1)
        Image.new("RGB", (300, 300), (9, 99, 199)).save(self.folder/"small.png")
        real, asked = paint.ThreadPoolExecutor, []
        with patch.object(paint, "ROOM", 40_000_000), patch.object(paint, "ThreadPoolExecutor", lambda n: (asked.append(n), real(n))[1]):
            large, small = (paint.restore(self.folder, [dict(pictures=[name, name, None, None], numbers=[0.]*16)])[0].pictures[0] for name in ("large.png", "small.png"))
        self.assertEqual((large.shape, small.shape), ((2100, 2100, 4), (300, 300, 4)))
        self.assertEqual((large[5, 5].tolist(), asked), ([9, 99, 199, 255], [1, paint.HANDS]))
        with patch.object(paint, "ROOM", 1 << 32), patch.object(paint, "ThreadPoolExecutor", side_effect=lambda n: (asked.append(n), real(n))[1]):
            paint.restore(self.folder, [dict(pictures=["large.png", "small.png", None, None], numbers=[0.]*16)])
        self.assertEqual(asked[2], 1)                      # not because the room is small

    def test_many_corners_at_one_point_keep_to_the_time(self):
        """Every round over them takes long, and there are sixty."""
        from time import monotonic
        from studio import model
        from studio.found import Broken, budget
        P = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], "f4")
        faces = 300_000
        points, sizes = np.tile(np.arange(4, dtype="i4"), faces), np.full(faces, 4, "i4")
        tri, whose = model.triangles(P, points, 4*np.arange(faces, dtype="i4"), sizes)
        start = monotonic()
        with budget, self.assertRaisesRegex(Broken, "too long"):
            budget.until = start+.8
            model.soften(P, points, tri, whose, sizes, 40)
        self.assertLess(monotonic()-start, 3)

    def test_going_by_in_strips_changes_no_dot(self):
        """Colour that spreads into the clear parts, against the same sum over the whole picture at once."""
        from studio.paint import bleed
        def plain(a):
            w = a[..., 3:].astype("f4")/255
            stack = [(a[..., :3].astype("f4")*w, w)]
            while min(stack[-1][0].shape[:2]) > 1:
                small = []
                for x in stack[-1]:
                    x = x[:len(x)//2*2, :x.shape[1]//2*2]
                    small.append((x[::2, ::2]+x[1::2, ::2]+x[::2, 1::2]+x[1::2, 1::2])/4)
                stack.append(tuple(small))
            fill = stack[-1][0]/np.maximum(stack[-1][1], 1e-6)
            for c, k in stack[-2::-1]:
                up = np.repeat(np.repeat(fill, 2, 0), 2, 1)
                up = np.pad(up, ((0, max(0, len(c)-len(up))), (0, max(0, c.shape[1]-up.shape[1])), (0, 0)), "edge")[:len(c), :c.shape[1]]
                near = np.clip(k*8, 0, 1)
                fill = np.where(k > 1e-4, c/np.maximum(k, 1e-4), up)*near+up*(1-near)
            out, clear = a.copy(), w[..., 0] < .98
            out[clear, :3] = np.clip(fill[clear]+.5, 0, 255).astype("u1")
            return out
        rng = np.random.default_rng(8)
        for h, w in ((1, 9), (6, 5), (65, 130), (300, 211)):
            a = rng.integers(0, 256, (h, w, 4), dtype="u1")
            a[..., 3] = np.where(a[..., 3] > 150, 255, a[..., 3]//3*(np.arange(w) % 5 > 2))
            kept = a.copy()
            np.testing.assert_array_equal(bleed(a), plain(a))
            np.testing.assert_array_equal(a, kept)
            np.testing.assert_array_equal(bleed(a.copy(), True), plain(a))

    def test_a_picture_one_dot_wide_or_high_is_flat_that_way(self):
        """As heights and as a normal map, also when only every fourth dot of a long one is looked at."""
        from studio import paint
        def normal(a):
            return paint._normal(dict(heights=True, flip=None, bumps=1., pictures={}), lambda use: a)[0]
        rng = np.random.default_rng(4)
        for size in ((1, 40), (40, 1), (1, 1), (130, 1)):
            made = normal(rng.integers(0, 256, (*size, 1), dtype="u1"))
            with self.subTest(size=size):
                self.assertEqual(made.shape, (*size, 3))
                for k, along in ((0, size[1]), (1, size[0])):           # red leans along a row, green along a column
                    self.assertEqual((made[..., k] == 128).all(), along == 1)
        for size in ((1, 40), (40, 1), (5000, 2)):
            colours = np.tile(np.array([128, 128, 255], "u1"), (*size, 1))
            np.testing.assert_array_equal(normal(colours.copy()), colours)

    def test_heights_have_no_seams_between_strips(self):
        from studio import paint
        rng = np.random.default_rng(3)
        for size in ((64, 50), (65, 50), (129, 40), (200, 30)):
            a = rng.integers(0, 256, size, dtype="u1")
            h = a.astype("f4")/255
            n = np.dstack((-np.gradient(h, axis=1)*size[1]*.01, np.gradient(h, axis=0)*size[0]*.01, np.ones_like(h)))
            whole = (n/np.linalg.norm(n, axis=-1, keepdims=True)*.5+.5)*255
            made = paint._normal(dict(heights=True, flip=None, bumps=1., pictures={}), lambda use: a[..., None])[0]
            with self.subTest(size=size):
                self.assertLess(np.abs(made-whole).max(), 1)

    def test_the_dots_of_all_pictures_count_together(self):
        """Also those of one picture that many materials use, as each of them works it out anew."""
        from studio import models
        from studio.found import budget
        from studio.schema import Problem
        with patch.object(budget, "dots", 3*64*64):
            for many in (3, 4):
                g = Glb()
                picture = g.picture(quarters())
                for k in range(many):
                    g.add("materials", name=f"Wall {k}", pbrMetallicRoughness=dict(baseColorTexture=picture))
                    g.node(mesh=g.mesh(*wall(), k))
                file = self.file(g, f"walls{many}.glb")
                with self.subTest(many=many):
                    if many == 3:
                        self.assertEqual(len(models.take_in(file)[1]["paints"]), 3)
                    else:
                        with self.assertRaisesRegex(Problem, "more than this computer"):
                            models.take_in(file)

    def test_the_bumps_of_a_gltf_file_are_never_heights(self):
        """glTF links normal maps and nothing else, also one that leans so far that it looks grey. A picture the user names may hold heights."""
        from studio import models
        lean = flat(200, 128, 200, size=16)
        file = self.file(self.covered(pictures={"normalTexture": lean}))
        bumps = lambda **own: next(iter(models.load(models.take_in(file, {"materials": {"Wall": own}} if own else None)[0]).meshes.values())).paint.pictures[2][..., :3]
        np.testing.assert_array_equal(bumps(), lean)
        (self.folder/"heights.png").write_bytes(png(np.tile((np.arange(128, dtype="u1") % 16*15)[None, :, None], (128, 1, 3))))
        made = bumps(normal="heights.png")
        self.assertGreater(made[8, 8, 2], 240)
        self.assertLess(made[8, 8, 0], 125)               # it climbs to the right, so it faces left

    def test_a_polygon_without_ears_keeps_to_the_time(self):
        """Twice round a circle no corner is an ear, and every look at one goes over all of them."""
        from time import monotonic
        from studio import model
        from studio.found import Broken, budget
        def round_(n):
            a = np.linspace(0, 2*np.pi, n//2, endpoint=False)
            return np.tile(np.column_stack((np.cos(a), np.sin(a), 0*a)), (2, 1))
        start = monotonic()
        with budget, self.assertRaisesRegex(Broken, "too long"):
            budget.until = start+.5
            model.clip_ears(round_(8000))
        self.assertLess(monotonic()-start, 3)
        self.assertEqual(len(model.clip_ears(round_(1000))), 998)

    def test_ears_fill_a_large_polygon_just_as_a_small_one(self):
        from studio import model
        for n in (10, 38, 60, 400):                       # a star, whose every second corner points inward
            a = np.linspace(0, 2*np.pi, n, endpoint=False)
            q = np.column_stack((np.cos(a), np.sin(a), 0*a))*np.where(np.arange(n) % 2, .6, 1)[:, None]
            tri = q[np.array(model.clip_ears(q))]
            each = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])[:, 2]/2
            self.assertEqual(len(tri), n-2)
            self.assertGreater(each.min(), 0)
            np.testing.assert_allclose(each.sum(), np.cross(q, np.roll(q, -1, 0))[:, 2].sum()/2)

    def test_too_little_memory_is_told_in_words(self):
        from studio import models, paint
        from studio.schema import Problem
        file = self.file(self.covered())
        for where, name in ((models.model_, "read"), (paint, "store"), (paint, "restore")):
            with self.subTest(name), patch.object(where, name, side_effect=MemoryError), self.assertRaisesRegex(Problem, "memory"):
                models._open.clear()
                models.load(file)

    def test_whatever_stops_it_leaves_only_what_others_began(self):
        from studio import models, paint
        from studio.found import Broken
        from studio.schema import Problem
        file = self.file(self.covered())
        theirs = models.HOME/".new-theirs"
        theirs.mkdir(parents=True)
        (theirs/"model.json").write_text("{}")
        for where, name, error, told in ((paint, "store", Broken("no"), Problem), (paint, "store", KeyboardInterrupt(), KeyboardInterrupt), (paint, "store", RuntimeError("no"), RuntimeError),
                                         (models.np, "savez", OSError("the disk is full"), OSError), (models.os, "replace", KeyboardInterrupt(), KeyboardInterrupt)):
            with self.subTest(name, error=repr(error)), patch.object(where, name, side_effect=error) as asked:
                with self.assertRaises(told):
                    models.take_in(file)
                asked.assert_called()
                self.assertEqual([p.name for p in models.HOME.iterdir()], [".new-theirs"])
        name, _ = models.take_in(file)
        self.assertEqual(sorted(p.name for p in models.HOME.iterdir()), [".new-theirs", name])
        self.assertEqual((theirs/"model.json").read_text(), "{}")

    def test_bones_read_in_stretches_are_the_same(self):
        """One point that eight bones hold makes room for eight at every other, wherever it lies."""
        from studio import gltf, models
        def table(size, many):
            g = bar(rings=60)
            part = g.root["meshes"][0]["primitives"][0]["attributes"]
            n = 8*60
            if many:
                w = np.zeros((n, 4))
                w[300] = .2
                part.update(JOINTS_1=g.rows(np.tile([0, 1, 0, 1], (n, 1)), "u1"), WEIGHTS_1=g.rows(w))
            with patch.object(gltf, "BATCH", size):
                name, _ = models.take_in(self.file(g, f"bar{size}{many}.glb"))
            return models.load(name).arrays["0.skin"]
        for many, ways in ((False, 8), (True, 16)):
            whole = table(1 << 20, many)
            self.assertEqual(whole.shape[1], ways)
            np.testing.assert_array_equal(table(400, many), whole)


if __name__ == "__main__":
    unittest.main()
