"""Models from files on Linux: what the pictures of a material do, how bones and shapes bend, and what a crooked
file is told. Every model here is made by the test itself.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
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
        self.root = {"asset": {"version": "2.0", "generator": "test_models.py"}, "scene": 0, "scenes": [{"nodes": []}]}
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


class Pictures(Bench):
    def test_a_picture_lies_upright_and_in_its_own_colours(self):
        """Its first row is on top and its left side on the left, and the light it stands for is the light that is drawn."""
        look = self.draw(self.stage(self.covered(pictures={"baseColorTexture": quarters()})), surface="rgb = coreGamma(base);")
        for at, color in zip((UPPER_LEFT, UPPER_RIGHT, LOWER_LEFT, LOWER_RIGHT), quarters()[::63, ::63].reshape(-1, 3)):
            np.testing.assert_allclose(look[at], color, atol=8)   # the file's curve is not quite the one of the picture

    def test_it_repeats_past_its_edge(self):
        g = self.covered(pictures={"baseColorTexture": quarters()})
        p, n, uv, tri = wall()
        g.root["nodes"][0]["mesh"] = g.mesh(p, n, np.array(uv)*1+(.5, 0), tri, 0)
        look = self.draw(self.stage(g))
        self.assertGreater(look[UPPER_LEFT][1], look[UPPER_LEFT][0]+60)   # what was on the right
        self.assertGreater(look[UPPER_RIGHT][0], look[UPPER_RIGHT][1]+60)

    def test_bumps_catch_the_light_from_the_side_they_face(self):
        """Red says how far a bump leans to the right and green how far up. The left half of this one faces left and the
        right half right. `directx` turns only up and down."""
        across, along = np.full((64, 64, 3), (38, 128, 218), "u1"), np.full((64, 64, 3), (128, 218, 218), "u1")
        across[:, 32:, 0], along[32:, :, 1] = 218, 38
        shine = lambda bumps, sun, **own: self.lit(bumps, sun, **own)
        left, right = shine(across, (-1, -1, 0))
        self.assertGreater(left, right+40)
        left, right = shine(across, (1, -1, 0))
        self.assertGreater(right, left+40)
        above, below = shine(along, (0, -1, 1), rows=True)
        self.assertGreater(above, below+40)
        above, below = shine(along, (0, -1, 1), rows=True, normals="directx")
        self.assertGreater(below, above+40)

    def lit(self, bumps, sun, rows=False, **own):
        from studio import models
        file = self.file(self.covered(pictures={"normalTexture": bumps}))
        name, _ = models.take_in(file, {"materials": {"Wall": own}} if own else None)
        s = self.stage(sun=sun)
        s.model(name)
        look = self.draw(s).sum(2)/3
        return (look[30, 48], look[66, 48]) if rows else (look[48, 32], look[48, 64])

    def test_every_picture_of_the_finish_does_its_part(self):
        """Green is roughness, blue is metal, and red of the shading picture is how much light creases let in."""
        finish, shade = np.zeros((64, 64, 3), "u1"), np.full((64, 64, 3), 255, "u1")
        finish[:, :32], finish[:, 32:], shade[32:, :, 0] = (0, 51, 255), (0, 204, 0), 51
        g = self.covered(pbr={"metallicFactor": 1, "roughnessFactor": 1, "baseColorFactor": [.8, .3, .1, 1]}, pictures={"metallicRoughnessTexture": finish, "occlusionTexture": shade})
        look = self.draw(self.stage(g), surface="rgb = vec3(roughness, metalness, crease);")/255
        for at, want in ((UPPER_LEFT, (.2, 1, 1)), (UPPER_RIGHT, (.8, 0, 1)), (LOWER_LEFT, (.2, 1, .2)), (LOWER_RIGHT, (.8, 0, .2))):
            np.testing.assert_allclose(look[at], want, atol=.02)
        plain = self.draw(self.stage(g))
        self.assertGreater(np.abs(plain[UPPER_LEFT]-plain[UPPER_RIGHT]).max(), 20)
        g.root["materials"][0].pop("occlusionTexture")
        open_ = self.draw(self.stage(g, name="open.glb"))
        self.assertGreater(open_[LOWER_RIGHT].sum(), plain[LOWER_RIGHT].sum()+20)
        np.testing.assert_allclose(open_[UPPER_RIGHT], plain[UPPER_RIGHT], atol=2)

    def test_it_glows_where_its_picture_says(self):
        glow = np.zeros((64, 64, 3), "u1")
        glow[:, :32] = 255, 120, 0
        g = self.covered(pbr={"baseColorFactor": [0, 0, 0, 1]}, emissiveFactor=[1, 1, 1], pictures={"emissiveTexture": glow})
        s = self.stage(g)
        s.light((0, 1, .3), 0, ambient=0, fog=0)
        look = self.draw(s)
        self.assertGreater(look[48, 32, 0], 150)
        self.assertGreater(look[48, 32, 0], look[48, 32, 2]+100)
        self.assertLess(look[48, 64].max(), 40)

    def test_holes_show_what_is_behind_and_let_the_sun_through(self):
        a = np.dstack((flat(200, 200, 200, size=64), np.full((64, 64), 255, "u1")))
        a[:, 32:, 3] = 0
        look = {}
        for mode in ("OPAQUE", "MASK"):
            s = self.stage(self.covered(alphaMode=mode, pictures={"baseColorTexture": a}), sun=(0, -1, .5), name=mode.lower()+".glb")
            s.add("box", "#3366cc", (0, 1.4, -1), (3, .1, 3), roughness=1)
            look[mode] = self.draw(s, samples=4)
        blue = lambda p: p[2]-p[0]
        self.assertLess(blue(look["OPAQUE"][48, 64]), 30)
        self.assertGreater(blue(look["MASK"][48, 64]), 60)         # through the hole, in the sun
        self.assertLess(blue(look["MASK"][48, 32]), 30)

    def test_glass_shows_a_share_of_what_is_behind(self):
        s = self.stage(self.covered(alphaMode="BLEND", pbr={"baseColorFactor": [.8, .1, .1, .5]}))
        s.add("box", "#3366cc", (0, 1.4, -1), (3, .1, 3), roughness=1, shadow=False)
        through = self.draw(s, samples=1, subframes=16)[30:66, 30:66].mean((0, 1))
        solid = self.draw(self.stage(self.covered(pbr={"baseColorFactor": [.8, .1, .1, 1]}), name="solid.glb"), samples=1, subframes=16)[30:66, 30:66].mean((0, 1))
        self.assertGreater(through[2], solid[2]+15)
        self.assertGreater(through[0], through[1]+15)

    def test_a_thin_wall_is_lit_from_its_back_too(self):
        s = self.stage(self.covered(pbr={"baseColorFactor": [.8, .8, .8, 1]}, doubleSided=True), sun=(0, 1, .3), eye=(0, 6, 1))
        self.assertGreater(self.draw(s)[48, 48].min(), 120)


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


class Poses(Bench):
    """What the Mac's GPU does to a mesh, done by the processor."""

    def test_bones_carry_points_and_normals(self):
        """Against the plain sum, one point at a time, with bones that turn, stretch and mirror. A normal stays upright on
        its triangle: it is the cofactors of the sum that turn it."""
        from studio.skinning import bend
        rng = np.random.default_rng(3)
        n = 40000                                        # more than one block
        p, normal = rng.normal(size=(n, 3)).astype("f4"), rng.normal(size=(n, 3)).astype("f4")
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        for ways, mirror in ((4, 1), (8, 1), (4, -1)):
            bones = np.concatenate((np.eye(3)*(mirror, 1, 1)+rng.normal(size=(20, 3, 3))*.2, rng.normal(size=(20, 3, 1))), 2).astype("f4")
            share = rng.integers(0, 3, (n, ways))*rng.integers(1, 9, (n, ways))
            share[:, 0] += 1
            share = np.floor(share/share.sum(1, keepdims=True)*65535).astype(int)
            share[:, 0] += 65535-share.sum(1)
            skin = np.concatenate((rng.integers(0, 20, (n, ways)), share), 1).astype("<u2")
            P, N = bend(p, normal, skin, bones)
            for i in (0, 1, 16383, 16384, n-1):
                M = sum(skin[i, ways+k]/65535*bones[skin[i, k]].astype(float) for k in range(ways))
                np.testing.assert_allclose(P[i], M[:, :3] @ p[i]+M[:, 3], atol=2e-5)
                want = np.linalg.inv(M[:, :3]).T @ normal[i]
                np.testing.assert_allclose(N[i], want/np.linalg.norm(want), atol=1e-3)

    def test_a_clip_bends_the_bar_the_picture_and_its_shadow(self):
        file = self.file(bar())
        def look(t, **clip):
            s = self.stage(sun=(0, -1, .45), eye=(0, -9, 1.2), t=t)
            s.add("box", "#cccccc", (0, 1, -1), (4, .1, 4), roughness=1, shadow=False)     # a wall that shows the shadow
            s.model(file, **clip)
            return self.draw(s, size=(96, 96)), s
        still, s = look(0)
        bent, t = look(.999)
        moved = np.abs(still-bent).max(2) > 25
        self.assertGreater(moved.sum(), 150)
        self.assertGreater(moved[:, 56:].sum(), 60)                                         # it leans to the right
        at = t.scene.objects[-1]
        np.testing.assert_allclose(at.joints["High"], (0, 0, 1), atol=1e-6)
        top = at.mesh.whole()
        np.testing.assert_allclose(top.positions[:, 0].max(), 1, atol=.02)                  # what was the top is a metre away
        self.assertGreater(top.normals[top.positions[:, 0] > .9, 2].max(), .99)             # and the left side looks up
        dark = lambda a: (a.max(2) < 135)
        self.assertGreater((dark(bent) & ~dark(still)).sum(), 30)                           # the shadow went with it
        np.testing.assert_array_equal(look(.999, clip="none")[0], look(0, clip="none")[0])

    def test_the_shutter_sees_it_move(self):
        file = self.file(bar())
        def poses(*times):
            for t in times:
                s = self.stage(sun=(0, -1, .45), eye=(0, -9, 1.2), t=t)
                s.model(file)
                yield s.scene, s.view
        from ashen_core import Renderer
        with Renderer(96, 96, 256, 1, subframes=4, bloom=0) as r:
            stills = [r.submit(poses(t, t, t, t), 0)().astype(int) for t in (.1, .9)]
            both = r.submit(poses(.1, .1, .9, .9), 0)().astype(int)
        for one in stills:
            self.assertGreater((np.abs(one-both).max(2) > 15).sum(), 60)                    # half of each is there

    def test_water_and_screen_space_light_show_the_bent_mesh(self):
        file = self.file(bar(turned=60))
        def look(t, **options):
            s = self.stage(sun=(0, -1, .45), eye=(0, -16, 1.8), t=t)
            s.water(-.02, 20)
            s.model(file)
            return self.draw(s, size=(96, 96), **options)
        for options in ({}, dict(lighting="gi", gi_samples=1, subframes=2)):
            with self.subTest(**options):
                moved = np.abs(look(0, **options)-look(.9, **options)).max(2) > 12
                self.assertGreater(moved[:55].sum(), 30)
                self.assertGreater(moved[62:].sum(), 12)                                    # upside down in the water

    def test_a_face_shape_moves_what_it_names(self):
        g = self.covered()
        part = g.root["meshes"][0]["primitives"][0]
        part["targets"] = [{"POSITION": g.rows([(0, 0, 0), (0, 0, 0), (.6, 0, 0), (.6, 0, 0)])},
                           {"POSITION": g.rows(np.zeros((4, 3))), "NORMAL": g.rows([(3, 0, 0)]*4)}]
        g.root["meshes"][0]["extras"] = {"targetNames": ["Lean", "Turn"]}
        file = self.file(g)
        def solid(**amounts):
            s = self.stage()
            s.model(file, shapes=amounts)
            return s.scene.objects[-1].mesh.whole()
        rest = solid()
        np.testing.assert_allclose(solid(Lean=.5).positions-rest.positions, [(0, 0, 0), (0, 0, 0), (.3, 0, 0), (.3, 0, 0)], atol=1e-6)
        np.testing.assert_allclose(solid(Turn=1).normals[0], np.array([3, 0, 1])/1, atol=1e-5)
        s = self.stage()
        s.model(file, shapes={"Lean": 1})
        self.assertGreater((np.abs(self.draw(s)-self.draw(self.stage(g))).max(2) > 25).sum(), 150)

    def test_a_crowd_and_a_pose_by_hand(self):
        from studio.flatten import flatten
        file = self.file(bar())
        s = self.stage()
        s.model(file, [(-1, 0, 0), (1, 0, 0)], clip="none", pose={"High": (0, 90, 0)})
        rows = flatten(s.scene, optics=True)[0]
        self.assertEqual(len(rows), 2*3*64)
        for half, x in zip(np.split(rows[:, :3], 2), (-1, 1)):
            np.testing.assert_allclose(half[:, 0].max(), x+1, atol=.02)
        self.assertGreater(self.draw(s)[40:60].std(), 5)

    def test_what_stands_still_goes_up_once(self):
        """Its pictures too. A frame that differs in nothing but the camera uses the same rows, one in which it moves does not."""
        from ashen_core import Renderer
        file = self.file(bar())
        def pose(t, x=0, clip="none"):
            s = self.stage(t=t, eye=(x, -6, 1))
            s.model(file, clip=clip)
            return s.scene, s.view
        with Renderer(48, 48, 128, 1) as r:
            r.render(*pose(0))
            first, textures = r._loaded, list(r._paints.values())
            one = r.render(*pose(.5, 1))
            self.assertTrue(r._loaded is first)
            r.render(*pose(.5, 1, "Lean"))
            self.assertFalse(r._loaded is first)
            self.assertEqual([id(t) for q in r._paints.values() for t in q], [id(t) for q in textures for t in q])
        with Renderer(48, 48, 128, 1) as r:
            np.testing.assert_array_equal(r.render(*pose(.5, 1)), one)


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
        import base64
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
        key = ("animations", 0, "channels", 0)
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
        }
        wide = lambda n: b"\x89PNG\r\n\x1a\n"+self.chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0))+self.chunk(b"IDAT", zlib.compress(bytes(1000)))+self.chunk(b"IEND", b"")
        import base64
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
        self.assertGreater(len(cases), 40)
        for name, (data, _) in cases.items():
            self.file(data, name+".glb")
        said = self.told()
        self.assertEqual(set(said), {name+".glb" for name in cases})
        for name, (_, words) in cases.items():
            with self.subTest(name):
                self.assertRegex(said[name+".glb"], words)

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


class Bring(Bench):
    """The whole way of `agent bring`, from a file to a sheet, a scene and a film of it."""

    def setUp(self):
        super().setUp()
        from studio import agent, render
        for module, name, value in ((render, "TAKES", self.folder), (agent, "TAKES", self.folder), (agent, "STORE", self.folder/"scenes")):
            change = patch.object(module, name, value)
            change.start()
            self.addCleanup(change.stop)

    def run_(self, action, way="cli", **params):
        from studio import agent
        from studio.opengl import OpenGLStudio
        return agent.run(action, params, backend=OpenGLStudio(), way=way)

    def test_from_the_file_to_a_film_of_it(self):
        file = self.file(self.covered(pictures={"baseColorTexture": quarters()}), "Red Wall.glb")
        found = self.run_("bring", model=file)
        self.assertTrue(found["ready"], found)
        self.assertEqual((found["model"], found["size_m"], found["polygons"], found["materials"]), ("red-wall", [2.0, 0.0, 2.0], 2, {"Wall": {"base": "picture 1"}}))
        with Image.open(found["look"]) as im:
            sheet = np.asarray(im.convert("RGB")).astype(int)
        self.assertEqual(sheet.shape, (640, 2560, 3))
        self.assertGreater(sheet[200, 200, 0], sheet[200, 200, 1]+60)                    # the front, and red is upper left
        self.assertGreater(sheet[200, 440, 1], sheet[200, 440, 0]+60)
        self.assertGreater(sheet[200, 1920+440, 0], sheet[200, 1920+440, 1]+60)          # from the back it is on the right
        self.assertIn(f"agent render {found['scene']}", found["next"])
        plan = self.run_("render", scene=found["scene"], dry_run=True)["plan"]
        self.assertEqual(plan["frames"], 360)
        still = self.run_("preview", scene=found["scene"], size="160x90", at=0)
        with Image.open(still["file"]) as im:
            self.assertGreater(np.asarray(im.convert("RGB")).std(), 15)
        again = self.run_("bring", model="red-wall", set={"turn": [0, 0, 90]}, height=3, way="call")
        self.assertEqual((again["size_m"], again["next"]["action"]), ([0.0, 3.0, 3.0], "render"))

    def test_an_mcp_client_gets_the_sheet_too(self):
        from studio import agent
        from studio.opengl import OpenGLStudio
        reply = agent.tool_result("ashen_bring", {"model": self.file(self.covered())}, backend=OpenGLStudio())
        self.assertFalse(reply["isError"], reply["content"][0])
        self.assertEqual([c["type"] for c in reply["content"]], ["text", "image"])
        self.assertEqual(json.loads(reply["content"][0]["text"])["next"]["tool"], "ashen_render")

    def test_what_cannot_come_in_is_told_in_words(self):
        from studio.schema import Problem
        png_ = self.folder/"fox.png"
        png_.write_bytes(png(flat(200, 100, 50)))
        for what, words in ((str(png_), "too small to read"), (str(self.folder/"none.glb"), "No file at"), ("nobody", "No figure called nobody"),
                            (str(self.folder/"chair.blend"), "export it as .glb")):
            with self.subTest(what), self.assertRaises(Problem) as caught:
                self.run_("bring", picture=what)
            self.assertIn(words, str(caught.exception))
        with self.assertRaises(Problem) as caught:
            self.run_("bring", model="nobody")
        self.assertIn("No model called nobody", str(caught.exception))

    def test_a_renderer_without_pictures_says_so(self):
        """Warp takes triangles in plain colours. It stops before it draws a model in grey."""
        from studio import agent
        from studio.flatten import flatten
        from studio.headless import HeadlessStudio
        from studio.schema import Problem
        self.assertFalse(HeadlessStudio.models)

        class Plain(HeadlessStudio):
            def __init__(self):
                pass
        with self.assertRaises(Problem) as caught:
            agent.run("bring", {"model": "robot.glb"}, backend=Plain())
        self.assertIn("Linux OpenGL launcher", str(caught.exception))
        with self.assertRaisesRegex(RuntimeError, "need the Metal or the OpenGL renderer"):
            flatten(self.stage(self.covered()).scene)


class Sources(Bench):
    """What is new is only in the programs of a model, and one number in those of a panel with a picture."""

    WORDS = "paintFinish", "paintNormal", "paintGlow", "//// +"

    def texts(self, stage, **options):
        """Every program a picture of a stage asks OpenGL for."""
        from ashen_core import renderer
        seen, plain = {}, renderer.Renderer._program

        def program(r, name, vertex=None, fragment=None):
            if name not in r.programs:
                real = r.ctx.program
                with patch.object(r, "ctx", wraps=r.ctx) as ctx:
                    ctx.program.side_effect = lambda **q: (seen.__setitem__(name, q), real(**q))[1]
                    return plain(r, name, vertex, fragment)
            return plain(r, name, vertex, fragment)
        with patch.object(renderer.Renderer, "_program", program):
            self.draw(stage, size=(32, 32), **options)
        return {name: "".join(q.values()) for name, q in seen.items()}

    def test_a_scene_without_pictures_is_drawn_by_the_programs_it_always_had(self):
        """Taking the new sections and the lines that stand for them out of core.glsl changes no program but those with pictures. The one of a panel gets its triangles counted and nothing else."""
        from ashen_core import renderer
        text = renderer.SOURCE.read_text()
        cut = re.sub(r"(?ms)^//// (facet|facets|face|kept|maps|look)\n.*?(?=^//// (?!\+))", "", text)
        cut = re.sub(r"(?m)^//// \+ \S+\n", "", cut)
        self.assertLess(len(cut), len(text)-1000)
        for word in (*self.WORDS, "vFacet"):
            self.assertNotIn(word, cut)
        now, before = (renderer.sections(t, ("film", "screen")) for t in (text, cut))
        for stage in {s for part in (renderer.PROGRAMS, renderer.EXTRA, renderer.FILM, renderer.SCREEN) for pair in part.values() for s in pair}:
            for k in range(32):
                defines = {f"ASHEN_{word}": k >> i & 1 for i, word in enumerate(("LINEAR", "FILM", "SCREEN", "PAINT", "MANY"))}
                text = renderer.stage_source(now, stage, defines)
                if defines["ASHEN_PAINT"] and stage.startswith("surface"):
                    for name in renderer.PAINTED:
                        text = text.replace(now[name], "", 1)
                    text = text.replace("vFacet", "gl_PrimitiveID")
                    old = re.sub(r"(?m)^//// \+ \S+\n", "", before["surface" + stage[7:]])
                    self.assertTrue(text.endswith(old), stage)
                else:
                    self.assertEqual(text, renderer.stage_source(before, stage, defines))

    def test_only_a_model_brings_its_program(self):
        s = self.stage()
        s.add("sphere", "#cc8844", (0, 0, 1), .5, transmission=.5)
        s.picture(flat(200, 100, 50), (1, 0, 0), width=1)
        for options in ({}, dict(lighting="gi", gi_samples=1, subframes=2)):
            texts = self.texts(s, **options)
            self.assertEqual({"surface paint", "caster paint"} & set(texts), {"surface paint", "caster paint"})
            self.assertNotIn("surface model", texts)
            for name, text in texts.items():
                self.assertFalse([w for w in self.WORDS if w in text])
                self.assertEqual("vFacet" in text, name == "surface paint", name)
        s.model(self.file(self.covered(pictures={"baseColorTexture": quarters()})))
        texts = self.texts(s)
        self.assertIn("paintFinish", texts["surface model"])
        self.assertNotIn("gl_PrimitiveID", texts["surface model"])
        self.assertFalse([name for name, text in texts.items() if "paintFinish" in text and name != "surface model"])


if __name__ == "__main__":
    unittest.main()
