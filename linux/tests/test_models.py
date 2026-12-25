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
        for what, words in ((str(png_), "Bring pictures in on a Mac"), (str(self.folder/"none.glb"), "No file at"), ("nobody", "Bring pictures in on a Mac"),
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
    """What is new is only in the programs of a model."""

    WORDS = "vFacet", "paintFinish", "paintNormal", "paintGlow", "//// +"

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

    def test_a_scene_without_a_model_is_drawn_by_the_programs_it_always_had(self):
        """Taking the new sections and the lines that stand for them out of core.glsl changes no program but a model's."""
        from ashen_core import renderer
        text = renderer.SOURCE.read_text()
        cut = re.sub(r"(?ms)^//// (facet|facets|maps|look)\n.*?(?=^//// (?!\+))", "", text)
        cut = re.sub(r"(?m)^//// \+ \S+\n", "", cut)
        self.assertLess(len(cut), len(text)-1000)
        for word in self.WORDS:
            self.assertNotIn(word, cut)
        now, before = (renderer.sections(t, ("film", "screen")) for t in (text, cut))
        for stage in {s for part in (renderer.PROGRAMS, renderer.EXTRA, renderer.FILM, renderer.SCREEN) for pair in part.values() for s in pair}:
            for k in range(32):
                defines = {f"ASHEN_{word}": k >> i & 1 for i, word in enumerate(("LINEAR", "FILM", "SCREEN", "PAINT", "MANY"))}
                self.assertEqual(renderer.stage_source(now, stage, defines), renderer.stage_source(before, stage, defines))

    def test_only_a_model_brings_its_program(self):
        s = self.stage()
        s.add("sphere", "#cc8844", (0, 0, 1), .5, transmission=.5)
        s.picture(flat(200, 100, 50), (1, 0, 0), width=1)
        for options in ({}, dict(lighting="gi", gi_samples=1, subframes=2)):
            texts = self.texts(s, **options)
            self.assertEqual({"surface paint", "caster paint"} & set(texts), {"surface paint", "caster paint"})
            self.assertNotIn("surface model", texts)
            for text in texts.values():
                self.assertFalse([w for w in self.WORDS if w in text])
        s.model(self.file(self.covered(pictures={"baseColorTexture": quarters()})))
        texts = self.texts(s)
        self.assertIn("paintFinish", texts["surface model"])
        self.assertNotIn("gl_PrimitiveID", texts["surface model"])
        self.assertFalse([name for name, text in texts.items() if "paintFinish" in text and name != "surface model"])


if __name__ == "__main__":
    unittest.main()
