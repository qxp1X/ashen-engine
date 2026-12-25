"""Read a .glb or .gltf file, glTF 2.0: its nodes, meshes, skins, face shapes, clips and materials.

The file is data. Every place and size it states is checked against what is really
there, and the files it names are only read from its own folder.

Modified 2026-12-25 by qxp1X, unofficial Linux work: files made to do harm end in words sooner, glass can have
a picture, what a material asks for in vain is told, and what copies cost is known before they are made.
"""
import base64
from functools import cached_property, lru_cache
from hashlib import sha256
import json
import re
import struct
from urllib.parse import unquote_to_bytes

import numpy as np

from .found import BATCH, DEEP, MANY, Broken, Drawn, Form, Found, batches, beside, budget, careful, clip, held, upright

KINDS = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
DRAWN = {4: "triangles", 5: "strip", 6: "fan"}
MOST = 1 << 22, 1 << 28                             # rows of a list that states nothing but its length, and numbers in all such lists
AGAIN = "Export it again where it was made, or in Blender, "
INSTANCES = "EXT_mesh_gpu_instancing"
BENDS = "bends with bones and is repeated with GPU instancing. "+AGAIN+"with every copy as its own object"
CLOSED = {                                          # what a file may need that Ashen does not open, and what to do
    "KHR_draco_mesh_compression": "Its shapes are packed with Draco. "+AGAIN+"with Compression turned off",
    "EXT_meshopt_compression": "Its shapes are packed with meshopt. "+AGAIN+"without compression",
    "KHR_meshopt_compression": "Its shapes are packed with meshopt. "+AGAIN+"without compression",
    "KHR_texture_basisu": "Its pictures are KTX2. "+AGAIN+"with PNG or JPEG pictures"}
OPEN = {INSTANCES, "KHR_mesh_quantization", "KHR_texture_transform", "KHR_lights_punctual", "KHR_node_visibility", "KHR_animation_pointer", "KHR_xmp_json_ld",
        "MSFT_lod", "EXT_texture_webp", "EXT_texture_avif", "MSFT_texture_dds"}
PLAIN = {"KHR_materials_clearcoat": "clear coat", "KHR_materials_sheen": "sheen", "KHR_materials_iridescence": "rainbow shine", "KHR_materials_anisotropy": "brushed shine",
         "KHR_materials_variants": "other choices of color", "KHR_materials_specular": "strength of highlights", "KHR_materials_ior": "bending of light",
         "KHR_materials_volume": "thickness of glass", "KHR_materials_diffuse_transmission": "light from behind", "KHR_materials_dispersion": "rainbow edges"}
SHOWN = {"KHR_materials_unlit", "KHR_materials_emissive_strength", "KHR_materials_transmission", "KHR_materials_pbrSpecularGlossiness"}
USES = {"glass": "glass", "base": "color", "packed": "roughness", "normal": "bump", "ao": "shading", "glow": "glow"}


def whole(v, other=None):
    """A count or a place in the file."""
    if v is None and other is not None:
        return other
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise Broken("The file is damaged: it has a place or a size that is no whole number")
    return v


def numbers(v, other, count):
    """Some plain numbers of the file, or what holds when it leaves them out."""
    v = np.array(other if v is None else v, float)
    if v.shape != ((count,) if count else ()) or not np.isfinite(v).all():
        raise Broken("The file is damaged: a setting is not made of numbers")
    return v


class File:
    def __init__(self, data, path):
        self.here, self.packed, self.empty = path.parent, None, 0
        text = data
        self.form = "gltf"
        if data[:4] == b"glTF":
            self.form = "glb"
            version, size = struct.unpack_from("<II", data, 4) if len(data) >= 12 else (0, 0)
            if version == 1:
                raise Broken("This is a glTF 1.0 file. Open it where it was made and save it as glTF 2.0")
            if version != 2 or size > len(data):
                raise Broken("The file is damaged or not complete")
            at, text = 12, None
            while at+8 <= size:
                long, kind = struct.unpack_from("<I4s", data, at)
                at += 8
                if at+long > size:
                    raise Broken("The file is damaged: a block runs past its end")
                if kind == b"JSON" and text is None:
                    text = data[at:at+long]
                elif kind == b"BIN\0" and self.packed is None:
                    self.packed = memoryview(data)[at:at+long]
                at += long
        text = bytes(text or b"")
        budget.spend(64*sum(text.count(c) for c in (b"[", b"{", b",")))      # "[]," is three letters here and sixty bytes once read
        try:
            self.root = json.loads(text.decode("utf-8-sig"))
        except (ValueError, RecursionError):
            raise Broken("This is not a glTF file, or it is damaged") from None
        if not isinstance(self.root, dict) or "asset" not in self.root:
            raise Broken("This is not a glTF file")
        if str(self.root["asset"].get("version", "")).startswith("1"):
            raise Broken("This is a glTF 1.0 file. Open it where it was made and save it as glTF 2.0")
        for name in self.root.get("extensionsRequired", ()):
            if name not in OPEN and not str(name).startswith("KHR_materials_"):
                raise Broken(CLOSED.get(name) or f"The file cannot be shown without {str(name)[:60]}, which Ashen does not know. "+AGAIN+"without it")
        # Each lookup checks the index. Validate the entire read-only table
        # just once per file, even for clips with thousands of accessors.
        self.all = lru_cache(None)(self.all)
        self.hollow = set()                          # materials of shapes that are turned inside out
        self.buffer = lru_cache(None)(self.buffer)
        self.rows = lru_cache(8)(self.rows)          # parts of a mesh often share their points

    def all(self, name):
        found = self.root.get(name, [])
        if not isinstance(found, list) or not all(isinstance(v, dict) for v in found):
            raise Broken(f"The file is damaged: its {name} are not a list")
        return found

    def one(self, name, k):
        found = self.all(name)
        if whole(k) >= len(found):
            raise Broken(f"The file is damaged: it uses one of its {name} that is not there")
        return found[k]

    @cached_property
    def color_sets(self):
        """Group vertex color accessors by material, including the default material."""
        groups = {}
        for mesh in self.all("meshes"):
            for part in mesh.get("primitives", ()):
                attributes = part.get("attributes", {})
                if "COLOR_0" in attributes:
                    groups.setdefault(part.get("material"), []).append(attributes["COLOR_0"])
        return groups

    @cached_property
    def tangent_sets(self):
        """The parts that say themselves which way their bumps lie, by material."""
        groups = {}
        for mesh in self.all("meshes"):
            for part in mesh.get("primitives", ()):
                if {"TANGENT", "NORMAL", "POSITION"} <= {*part.get("attributes", ())} and part.get("mode", 4) in DRAWN:
                    groups.setdefault(part.get("material"), []).append(part)
        return groups

    def link(self, uri, what):
        """The bytes a file carries as text, or where they lie beside it."""
        if uri[:5].lower() == "data:":
            head, _, body = uri.partition(",")
            return base64.b64decode(unquote_to_bytes(body)) if head.lower().endswith(";base64") else unquote_to_bytes(body)
        where = beside(self.here, uri)
        if not where.is_file():
            raise Broken(f"Its {what} {uri[:80]} is not beside it. Keep all files of a model together, or export it as one .glb file")
        return where

    def buffer(self, k):
        one = self.one("buffers", k)
        if "uri" not in one:
            if k or self.packed is None:
                raise Broken(CLOSED["EXT_meshopt_compression"] if "meshopt" in str(self.root.get("extensionsUsed")) else "The file is damaged: some of its numbers are missing")
            return self.packed
        data = self.link(one["uri"], "file")
        budget.spend(len(data) if isinstance(data, bytes) else data.stat().st_size)
        return memoryview(data if isinstance(data, bytes) else data.read_bytes())

    def view(self, k):
        """A stretch of bytes, and how far apart its rows are."""
        one = self.one("bufferViews", k)
        data, at, size = self.buffer(whole(one["buffer"])), whole(one.get("byteOffset"), 0), whole(one["byteLength"])
        if at+size > len(data):
            raise Broken("The file is damaged or not complete: its numbers end too early")
        return data[at:at+size], whole(one.get("byteStride"), 0)

    def table(self, view, at, kind, count, width):
        data, stride = self.view(view)
        size = np.dtype(kind).itemsize*width
        stride = stride or size
        if stride < size or count and at+(count-1)*stride+size > len(data):
            raise Broken("The file is damaged: a list of numbers runs past its end")
        return np.ndarray((count, width), kind, data, at, (stride, np.dtype(kind).itemsize))

    def raw(self, k):
        """The rows of an accessor as they are written, and whether they stand for 0 to 1."""
        one = self.one("accessors", k)
        if one.get("componentType") not in KINDS or one.get("type") not in WIDE:
            raise Broken("The file is damaged: a list of numbers has an unknown kind")
        kind, width, count = KINDS[one["componentType"]], WIDE[one["type"]], whole(one["count"])
        if one["type"][0] == "M" and kind != "<f4":
            raise Broken("The file is damaged: a list of matrices has an unknown kind")
        if "bufferView" in one:
            found = self.table(one["bufferView"], whole(one.get("byteOffset"), 0), kind, count, width)
        else:
            self.empty += count*width
            if count > MOST[0] or self.empty > MOST[1]:
                raise Broken("The file is damaged: a list of numbers has a size that cannot be")
            found = np.zeros((count, width), kind)
        if few := one.get("sparse"):
            n, at, to = whole(few["count"]), few["indices"], few["values"]
            index = self.table(at["bufferView"], whole(at.get("byteOffset"), 0), KINDS[at["componentType"]], n, 1)[:, 0]
            if at["componentType"] not in (5121, 5123, 5125) or n and index.max() >= count:
                raise Broken("The file is damaged: a list of changes points past its end")
            found = found.copy()
            found[index] = self.table(to["bufferView"], whole(to.get("byteOffset"), 0), kind, n, width)
        return found, bool(one.get("normalized"))

    def rows(self, k, width, count=None):
        """An accessor as rows of 32-bit numbers."""
        found, share = self.raw(k)
        budget.spend()
        if found.shape[1] not in (width if isinstance(width, tuple) else (width,)) or count is not None and len(found) != count:
            raise Broken("The file is damaged: a list of numbers has the wrong size")
        out = np.ascontiguousarray(found, "f4")
        if share and found.dtype.kind in "iu":
            out = np.maximum(out/np.float32(np.iinfo(found.dtype).max), np.float32(-1))
        return out


# ---- shapes -------------------------------------------------------------------------------
def corners(file, part, count):
    """The triangles of a part of a mesh, as rows of three of its points."""
    if "indices" in part:
        found, _ = file.raw(part["indices"])
        if found.dtype.kind != "u" or found.shape[1] != 1:
            raise Broken("The file is damaged: its corners are no whole numbers")
        at = found[:, 0]
        if len(at) and at.max() >= count:
            raise Broken("The file is damaged: a face uses a point that is not there")
    else:
        at = np.arange(count, dtype="u4")
    way = DRAWN[part.get("mode", 4)]
    if way == "triangles":
        return np.ascontiguousarray(at[:len(at)//3*3], "u4").reshape(-1, 3)
    at = at.astype("u4")
    if len(at) < 3:
        return np.empty((0, 3), "u4")
    if way == "fan":
        tri = np.stack((at[1:-1], at[2:], np.full(len(at)-2, at[0])), 1)
    else:                                               # every other triangle of a strip runs the other way
        tri = np.stack((at[:-2], at[1:-1], at[2:]), 1)
        tri[1::2, 1:] = tri[1::2, :0:-1].copy()
    return tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 2] != tri[:, 0])]


def hollow(P, tri):
    """Whether a closed surface shows its faces to the inside."""
    room, open_, area = 0., np.zeros(3), 0.
    for some in batches(len(tri)):
        a, b, c = (P[tri[some, k]].astype("f8")-P[0] for k in range(3))
        up = np.cross(b-a, c-a)
        room, open_, area = room+float(np.einsum("ij,ij->", a, up)), open_+up.sum(0), area+float(np.linalg.norm(up, axis=1).sum())
    return room < -1e-3*area**1.5/6 and np.linalg.norm(open_) < 1e-3*area


def leaning(file, key, sheet, turn):
    """How the tangents of a file go with the way its pictures lie, by the share of the surface: 0 where they agree, or how
    much has the bumps turned over up and down, and how much is otherwise."""
    whole_ = over = other = 0.
    for part in file.tangent_sets.get(key, ()):
        has = part["attributes"]
        if f"TEXCOORD_{sheet}" not in has:
            continue
        P, T = file.rows(has["POSITION"], 3), file.rows(has["TANGENT"], 4)
        n = len(P)
        N, uv, tri = file.rows(has["NORMAL"], 3, n), file.rows(has[f"TEXCOORD_{sheet}"], 2, n) @ turn.T, corners(file, part, n)
        if len(T) != n:
            raise Broken("The file is damaged: a list of numbers has the wrong size")
        tri = tri[::len(tri)//200_000+1]                # enough to tell
        a, b, c = (P[tri[:, k]].astype("f8") for k in range(3))
        u, v = ((uv[tri[:, k]]-uv[tri[:, 0]]).astype("f8") for k in (1, 2))
        flat = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
        along = (b-a)*v[:, 1:]-(c-a)*u[:, 1:]            # to the right in the picture, for a place that is not mirrored
        down = (c-a)*u[:, :1]-(b-a)*v[:, :1]
        n_, t = N[tri].sum(1), T[tri, :3].sum(1)
        size = np.linalg.norm(np.cross(b-a, c-a), axis=1)
        right = np.einsum("ij,ij->i", along, t)*flat
        up = np.einsum("ij,ij->i", np.cross(n_, t)*np.sign(T[tri[:, 0], 3:]), down)*-flat
        good = np.isfinite(right) & np.isfinite(up) & (right != 0) & (up != 0)
        whole_ += size[good].sum()
        over += size[good & (right > 0) & (up < 0)].sum()
        other += size[good & (right < 0)].sum()
    return (over/whole_, other/whole_) if whole_ > 0 else (0., 0.)


@careful
def form(file, part, skin, channels):
    has = part["attributes"]
    P = file.rows(has["POSITION"], 3)
    n = len(P)
    if not np.isfinite(P).all():
        raise Broken("The file is damaged: a point is nowhere")
    tri = corners(file, part, n)
    if part.get("material") is not None and not file.one("materials", part["material"]).get("doubleSided") and hollow(P, tri):
        file.hollow.add(part["material"])
    sheets, colors, looks = {}, None, []
    for k in range(8):
        if f"TEXCOORD_{k}" in has:
            uv = file.rows(has[f"TEXCOORD_{k}"], 2, n)
            sheets[str(k)] = np.stack((uv[:, 0], 1-uv[:, 1]), 1)
    if "COLOR_0" in has:
        ink = file.rows(has["COLOR_0"], (3, 4), n)
        colors = np.column_stack((ink, np.ones((n, 4-ink.shape[1]), "f4")))
        colors = np.clip(np.nan_to_num(colors), 0, 1)
        colors[:, :3] **= np.float32(1/2.2)             # the file gives light, and paint is kept as it looks
    N = file.rows(has["NORMAL"], 3, n) if "NORMAL" in has else None
    if N is not None and not np.isfinite(N).all():
        N = np.nan_to_num(N, posinf=0, neginf=0)
    if skin is not None:
        joints, binds = skin
        who, share = [], []
        for k in range(32):
            if f"JOINTS_{k}" not in has:
                break
            budget.spend(24*n)                       # one short list can stand for all of them, so each counts
            who.append(file.raw(has[f"JOINTS_{k}"])[0])
            share.append(np.nan_to_num(file.rows(has[f"WEIGHTS_{k}"], 4, n)))
            if who[-1].shape != share[-1].shape or who[-1].min(initial=0) < 0:
                raise Broken("The file is damaged: its bones and weights do not match")
        skin = None
        if who:
            def some(k, ways):                      # a stretch of the points, as their lists are ten times as large
                b, w = (np.concatenate([a[k:k+BATCH//4] for a in q], 1).astype(kind) for q, kind in ((who, "i8"), (share, "f8")))
                p, at = np.nonzero(w > 1e-6)
                if len(p) and b[p, at].max() >= len(joints):
                    raise Broken("The file is damaged: a point hangs from a bone that is not there")
                return held(p, w[p, at], b[p, at], len(w), len(joints), ways)

            starts = range(0, max(n, 1), BATCH//4)
            tables = [some(k, 4) for k in starts]
            if len({t.shape[1] for t in tables}) > 1:   # one point that eight bones hold makes room for eight at all
                tables = [some(k, 8) for k in starts]
            skin = np.concatenate(tables), joints, binds
    for channel, to in zip(channels, part.get("targets", ())):
        move, tilt = (np.nan_to_num(file.rows(to[k], 3, n)) if k in to else np.zeros((n, 3), "f4") for k in ("POSITION", "NORMAL"))
        index = np.flatnonzero(move.any(1) | tilt.any(1))
        budget.spend(60*len(index))
        looks.append((channel, [(100., index, move[index], tilt[index])]))
    if N is not None:
        return Form(P, tri=tri, normals=N, sheets=sheets, colors=colors, skin=skin, looks=looks)
    at = tri.reshape(-1)                                # without normals every face is flat, says glTF
    return Form(P, at, np.full(len(tri), 3, "i4"), soft=0, sheets={k: uv[at] for k, uv in sheets.items()}, colors=None if colors is None else colors[at], skin=skin, looks=looks)


# ---- nodes and clips ----------------------------------------------------------------------
def apart(M):
    """Place, turn and size of a matrix, and whether it also leans, which no turn and size can say."""
    A = M[:3, :3]
    S = np.linalg.norm(A, axis=0)
    if np.linalg.det(A) < 0:
        S[0] = -S[0]
    U, _, V = np.linalg.svd(A/np.where(np.abs(S) < 1e-12, 1, S))
    R = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V
    w = np.sqrt(max(0, 1+np.trace(R)))/2
    if w > .1:
        q = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1], 4*w*w])/(4*w)
    else:
        k = int(np.diag(R).argmax())
        i, j = (k+1) % 3, (k+2) % 3
        q = np.zeros(4)
        q[k] = 1+R[k, k]-R[i, i]-R[j, j]
        q[i], q[j], q[3] = R[i, k]+R[k, i], R[j, k]+R[k, j], R[j, i]-R[i, j]
    return M[:3, 3], q/np.linalg.norm(q), S, np.abs(R*S-A).max() > 1e-3*max(np.abs(A).max(), 1e-12)


def curves(file, sampler, width):
    """The keys of a sampler: times, one column of values for each number, how each goes on, and its slopes."""
    t = file.rows(sampler["input"], 1)[:, 0].astype("f8")
    budget.spend((56*len(t)+600)*width)                 # all that is kept of a curve
    how = sampler.get("interpolation", "LINEAR")
    if how not in ("LINEAR", "STEP", "CUBICSPLINE"):
        raise Broken("The file is damaged: a clip moves in an unknown way")
    three = 3 if how == "CUBICSPLINE" else 1
    v = np.nan_to_num(file.rows(sampler["output"], (1, 3, 4)).astype("f8"), posinf=0, neginf=0)
    if not len(t) or v.size != len(t)*three*width or not np.isfinite(t).all():
        raise Broken("The file is damaged: a clip has more times than places, or fewer")
    v = v.reshape(len(t), three, width)
    order = np.argsort(t, kind="stable")
    t, v, slopes = t[order], v[order], np.zeros((len(t), 2, width))
    if three == 3:
        slopes[:, 0], slopes[:-1, 1], v = v[:, 2], v[1:, 0], v[:, 1]
    else:
        v = v[:, 0]
    return t, v, {"STEP": 0, "LINEAR": 1, "CUBICSPLINE": 2}[how], slopes


def moves(file, nodes, begin, weights, stem):
    """Every clip. `begin` says where the shapes and the fourth numbers of turns start among the channels."""
    out, notes = [], []
    if len(file.all("animations")) > MANY >> 4:
        raise Broken(f"The file has more than {MANY >> 4:,} clips. Export fewer at a time")
    named = [str(a.get("name") or f"clip {i+1}") for i, a in enumerate(file.all("animations"))]
    for a, name in zip(file.all("animations"), named):
        rows = []
        for c in a["channels"]:
            node, path = c["target"].get("node"), c["target"]["path"]
            if node is None:
                notes.append("Clips that move something other than nodes and face shapes are left out")
                continue
            if whole(node) >= nodes:
                raise Broken("The file is damaged: a clip moves a node that is not there")
            if path in ("translation", "scale", "rotation"):
                first = 9*node+{"translation": 0, "rotation": 3, "scale": 6}[path]
                where = [first, first+1, first+2]+[begin[1]+node]*(path == "rotation")
            elif path == "weights" and weights.get(node):
                where = [begin[0]+k for k in weights[node]]
            else:
                continue
            t, v, mode, slopes = curves(file, a["samplers"][whole(c["sampler"])], len(where))
            if path == "weights":
                v, slopes = v*100, slopes*100
            if path == "rotation" and mode == 1:             # the short way round, at an even pace
                v = v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                v[1:] *= np.cumprod(np.where((v[1:]*v[:-1]).sum(1) < 0, -1, 1))[:, None]
                angle = np.append(np.arccos(np.clip((v[1:]*v[:-1]).sum(1), -1, 1)), 0)
                mode, slopes = np.where(angle > 1e-4, 4, 1), np.stack((angle, 0*angle), 1)[..., None].repeat(4, 2)
            mode = np.broadcast_to(mode, len(t))
            rows += [(ch, 0, (t, v[:, k], mode, slopes[:, 0, k], slopes[:, 1, k], np.full((len(t), 2), 1/3))) for k, ch in enumerate(where)]
        if rows:
            out.append(clip(name, named, stem, out, 0, 0, [(1., False)], rows))
    return out, notes


def poses(file, meshes, nodes):
    """Which channel each face shape of each node has. The same shape on the head and on its teeth is one,
    unless the file moves them apart."""
    played = {}
    for i, a in enumerate(file.all("animations")):
        for c in a["channels"]:
            if c["target"]["path"] == "weights" and "node" in c["target"]:
                played.setdefault(c["target"]["node"], []).append((i, a["samplers"][whole(c["sampler"])]))
    channels, names, amounts, known, taken, total = {}, [], [], {}, set(), 0
    for i, node in enumerate(nodes):
        mesh = meshes[node["mesh"]] if "mesh" in node else {}
        parts = mesh.get("primitives", ())
        count = max((len(p.get("targets", ())) for p in parts), default=0)
        if not count:
            continue
        total += count
        if total > MANY:
            raise Broken(f"The file has more than {MANY:,} face shapes")
        given = next((x["targetNames"] for x in (mesh.get("extras"), *(p.get("extras") for p in parts)) if isinstance(x, dict) and isinstance(x.get("targetNames"), list)), [])
        still = numbers(node.get("weights") or mesh.get("weights"), np.zeros(count), count)
        keys = [(k, *curves(file, s, count)) for k, s in played.get(i, ())]
        short = lambda a: sha256(a.tobytes()).digest()       # what is compared, not kept: a long clip has many shapes
        keys = [(k, short(t), v, mode, slopes) for k, t, v, mode, slopes in keys]
        for j in range(count):
            name = str(given[j])[:200] if j < len(given) and given[j] else f"shape {j+1}"
            way = name, float(still[j]), *((k, t, short(v[:, j]), mode, short(slopes[:, :, j])) for k, t, v, mode, slopes in keys)
            if way not in known:
                known[way] = len(names)
                names.append(name if name not in taken else f"{node.get('name') or i}.{name}")
                taken.add(names[-1])
                amounts.append(100*still[j])
            channels.setdefault(i, []).append(known[way])
    return channels, names, amounts


# ---- materials ----------------------------------------------------------------------------
@careful
def look(file, key, shelf):
    """What the file says about one material."""
    worn = file.color_sets.get(key, ())
    inked = [file.one("accessors", k) for k in worn]
    if key is None:
        return dict(pictures={}, missing=[], color=np.ones(3) if worn else np.full(3, .5), opacity=1., rough=.65, metal=0., glow=np.zeros(3), bright=np.ones(3), exact=True)
    mat = file.one("materials", key)
    more, pbr = mat.get("extensions", {}), mat.get("pbrMetallicRoughness", {})
    notes, missing, pictures, places, samplers = [], [], {}, {}, {}
    unlit = "KHR_materials_unlit" in more
    old = more.get("KHR_materials_pbrSpecularGlossiness")

    def picture(use, info, word=None):
        """Find one picture. All pictures of a material lie on the shape the same way here, the way the first one does."""
        if not info:
            return
        tex = file.one("textures", info["index"])
        inner = tex.get("extensions", {})
        k = tex.get("source", next((e["source"] for n, e in inner.items() if n in OPEN and "source" in e), None))
        if k is None:
            notes.append(f"its {USES[use]} picture is "+("a kind Ashen does not open. Export the model with PNG or JPEG pictures" if inner else "not in the file"))
            return
        lies = info.get("extensions", {}).get("KHR_texture_transform", {})
        way = (str(whole(lies.get("texCoord"), whole(info.get("texCoord"), 0))), *numbers(lies.get("offset"), (0, 0), 2), *numbers(lies.get("scale"), (1, 1), 2), float(numbers(lies.get("rotation"), 0, 0)))
        if places.setdefault("way", way) != way:
            notes.append(f"its {USES[use]} picture lies on the shape in another way than the others and is left out")
            return
        one = file.one("images", k)
        name = str(one.get("name") or f"picture {k+1}")[:200]
        if "bufferView" in one:
            source = bytes(file.view(one["bufferView"])[0])
        elif one["uri"][:5].lower() == "data:":
            source = file.link(one["uri"], "picture")
        else:
            uri = unquote_to_bytes(one["uri"]).decode("utf-8", "replace")
            source, name = shelf.find([uri]), uri.replace("\\", "/").split("/")[-1]
        if source is None:
            missing.append((use if use != "packed" else "rough", name))
        else:
            pictures[use] = (source, word or name)
            sampler = file.one("samplers", tex["sampler"]) if "sampler" in tex else {}
            samplers[use] = (whole(sampler.get("wrapS"), 10497), whole(sampler.get("wrapT"), 10497),
                             whole(sampler.get("minFilter"), 0), whole(sampler.get("magFilter"), 0))
        return k

    color = numbers(pbr.get("baseColorFactor"), (1, 1, 1, 1), 4)
    rough, metal = (float(numbers(pbr.get(k), 1, 0)) for k in ("roughnessFactor", "metallicFactor"))
    glow = numbers(mat.get("emissiveFactor"), (0, 0, 0), 3)*float(numbers(more.get("KHR_materials_emissive_strength", {}).get("emissiveStrength"), 1, 0))
    times = {"r": rough, "m": metal}
    shade = mat.get("occlusionTexture")
    if unlit:
        # Other maps are fallbacks for viewers without unlit support.
        picture("base", pbr.get("baseColorTexture"))
        rough, metal, times = 1., 0., {}
    elif old is not None:
        color, rough, metal = numbers(old.get("diffuseFactor"), (1, 1, 1, 1), 4), 1-float(numbers(old.get("glossinessFactor"), 1, 0)), 0.
        times = {}
        notes.append("made with specular and gloss, the older way. Metals may look too dark. If so, set its `metallic` and `color`")
        picture("base", old.get("diffuseTexture"))
        packed = picture("packed", old.get("specularGlossinessTexture"), "specularglossiness")
    else:
        picture("base", pbr.get("baseColorTexture"))
        packed = picture("packed", pbr.get("metallicRoughnessTexture"), "metallicroughness")
    bump = None if unlit else mat.get("normalTexture")
    picture("normal", bump)
    if shade and not unlit:
        times["a"] = float(np.clip(numbers(shade.get("strength"), 1, 0), 0, 1))
        if picture("ao", shade) == packed and "ao" in pictures and "packed" in pictures and old is None:       # one picture for all three
            pictures["packed"] = pictures.pop("ao")[0], "orm"
    if glow.any() and not unlit:
        picture("glow", mat.get("emissiveTexture"))
    way = {"MASK": "holes", "BLEND": "blend"}.get(mat.get("alphaMode"), "no")
    opacity = float(np.clip(color[3], 0, 1)) if way != "no" else 1.
    clear, opaque = more.get("KHR_materials_transmission", {}), way == "no"
    if glass := 0. if unlit else float(np.clip(numbers(clear.get("transmissionFactor"), 0, 0), 0, 1)):
        way = "holes" if way == "holes" else "soft"
        picture("glass", clear.get("transmissionTexture"))
        if "glass" in samplers and samplers.get("base", samplers["glass"]) != samplers["glass"]:
            notes.append("its glass picture uses the same filtering and edge wrapping as the color picture")
    # Shape.cut stores vertex colors as bytes. A BLEND material needs
    # coverage even if its only transparent vertex packs to 254.
    threshold = 254.5/255 if way == "blend" else .99
    faint = way != "no" and any(a.get("type") == "VEC4" and (file.rows(k, 4)[:, 3] < threshold).any() for a, k in zip(inked, worn))
    if plain := [word for name, word in PLAIN.items() if name in more]:
        notes.append("drawn without its "+", ".join(plain))
    if odd := [str(name)[:60] for name in more if name not in PLAIN and name not in SHOWN]:
        notes.append("Ashen does not know its "+", ".join(odd[:4])+(f" and {len(odd)-4} more" if len(odd) > 4 else "")+" and draws it without")
    if key in file.hollow:
        notes.append("a closed shape turned inside out and meant to show from one side only, as the outlines of drawn figures are. Here both sides show, so it can hide what is in it. If it does, set its `see_through` to 1")
    sheet, ox, oy, sx, sy, a = places.get("way", ("0", 0, 0, 1, 1, 0))
    c, s = np.cos(a), np.sin(a)                         # the file counts pictures down from their top and we count up
    turn, over = np.array([[c*sx, s*sy], [-s*sx, c*sy]]), False
    if "normal" in pictures:
        over, other = leaning(file, key, sheet, turn)
        if max(over, other) > .1 and over < .99:
            notes.append("its bumps were made for other directions (TANGENT) than its pictures lie in. Where light falls on them from the wrong side, export the model without tangents")
        over = over >= .99
    # Roughness, metal and occlusion share a single finish map.
    if "packed" in samplers and "ao" in samplers and samplers["packed"] != samplers["ao"]:
        notes.append("its shading picture uses the same filtering and edge wrapping as the metallic and roughness picture")
    return dict(unlit=unlit, samplers=samplers, pictures=pictures, missing=missing, color=color[:3], tint=color[:3], opacity=opacity, rough=rough, metal=metal, times=times, glow=glow, bright=glow if glow.any() else np.ones(3),
                sheet=sheet, scale=(np.array([[c*sx, -s*sy], [s*sx, c*sy]]), np.array([ox+s*sy, 1-oy-c*sy])), clear=way, cutoff=float(numbers(mat.get("alphaCutoff"), .5, 0)),
                least=0 if not faint else 1 if way == "holes" else 2, bumps=float(numbers((bump or {}).get("scale"), 1, 0)), green="opengl", exact=True, notes=notes, glass=glass, opaque=opaque, over=over)


def instances(file, node, left, custom):
    """Read mesh-local transforms. Children of the node are not instanced.
    `left` is how many copies the file may still have, and `custom` gathers what is left out."""
    attributes = node["extensions"][INSTANCES]["attributes"]
    if not isinstance(attributes, dict) or not attributes:
        raise Broken("A set of mesh instances has no attributes")
    sizes = {whole(file.one("accessors", index)["count"]) for index in attributes.values()}
    if len(sizes) > 1 or not 0 < (count := sizes.pop()) <= MOST[0]:
        raise Broken("Mesh instance attributes need the same positive number of rows within the model limit")
    if count > left:
        raise Broken("Too many mesh instances to draw. Split this model into smaller files")
    budget.spend(40*count)                              # before a row is read, and also for a list that other nodes use too
    rows = {}
    for name, index in attributes.items():
        accessor = file.one("accessors", index)
        told = re.sub(r"\W", "", name[:60])              # the file chose it, and an agent reads it: letters, digits and _
        if name.startswith("_"):
            custom[told] = True
            continue
        rotation = name == "ROTATION"
        kind = accessor["componentType"]
        valid = kind == 5126 and not accessor.get("normalized")
        if rotation and kind in (5120, 5122) and accessor.get("normalized") is True:
            valid = True
        if (name not in ("TRANSLATION", "ROTATION", "SCALE") or not valid or
                accessor["type"] != ("VEC4" if rotation else "VEC3")):
            raise Broken(f"Mesh instance attribute {told} has an unsupported format")
        values = file.rows(index, 4 if rotation else 3)
        if not np.isfinite(values).all() or rotation and not values.any(axis=1).all():
            raise Broken(f"Mesh instance attribute {name} has an invalid transform")
        rows[name] = values
    return count, rows


@careful
def read(data, path):
    file = File(data, path)
    nodes, meshes, scenes = file.all("nodes"), file.all("meshes"), file.all("scenes")
    n, notes = len(nodes), []
    if vain := [str(name)[:60] for name in file.root.get("extensionsRequired", ()) if name not in OPEN and name not in SHOWN]:
        notes.append("The file says it must not be shown without "+", ".join(vain[:4])+". Ashen leaves that out, so it can look different from what was meant")
    if not n or not meshes:
        raise Broken("There is nothing to see in this file: it has no shapes")
    if n > 4*MANY:
        raise Broken(f"The file has more than {4*MANY:,} nodes. Join some of its parts where it was made")
    above = np.full(n, -1)
    for i, node in enumerate(nodes):
        for k in node.get("children", ()):
            if whole(k) >= n or above[k] >= 0:
                raise Broken("The file is damaged: a node hangs from two others or is not there")
            above[k] = i
    top = np.flatnonzero(above < 0).tolist()
    if scenes:
        shown = whole(file.root.get("scene"), 0)
        top = [whole(k) for k in file.one("scenes", shown).get("nodes", ())]
        if len(scenes) > 1:
            notes.append(f"The file has {len(scenes)} scenes. This is {scenes[shown].get('name') or 'the one it opens with'}")
    seen, under = set(), list(top)
    while under:
        k = under.pop()
        if k in seen or k >= n:
            raise Broken("The file is damaged: a node stands on itself or is not there")
        seen.add(k)
        under += nodes[k].get("children", ())
    up, k = above, 0                                    # nodes outside the scene can stand on each other too
    while (up >= 0).any():
        up, k = np.where(up >= 0, above[up], -1), k+1
        if k > min(n, DEEP):
            raise Broken("The file is damaged: a node stands on itself, or on too many others")
    T = upright(above, 6)
    T["T"], T["R"], T["S"], fourth, leans = np.zeros((n, 3)), np.zeros((n, 3)), np.ones((n, 3)), np.ones(n), 0
    for i, node in enumerate(nodes):
        if "matrix" in node:
            t, q, s, lean = apart(numbers(node["matrix"], 0, 16).reshape(4, 4).T)
            leans += lean
        else:
            t, q, s = numbers(node.get("translation"), (0, 0, 0), 3), numbers(node.get("rotation"), (0, 0, 0, 1), 4), numbers(node.get("scale"), (1, 1, 1), 3)
        q = q if np.linalg.norm(q) > 1e-9 else np.array([0, 0, 0, 1.])
        T["T"][i], T["R"][i], T["S"][i], fourth[i] = t, q[:3], s, q[3]
    if leans:
        notes.append(f"{leans} nodes lean to one side, which is left out. Apply their transforms before you export if the shape looks wrong")

    channels, names, amounts = poses(file, meshes, nodes)
    clips, more = moves(file, n, (9*n, 9*n+len(names)+n), channels, path.stem)
    skins = {}
    for k in {node["skin"] for node in nodes if "skin" in node and "mesh" in node}:
        one = file.one("skins", k)
        joints = np.array([whole(j) for j in one["joints"]], int)
        if not len(joints) or joints.max() >= n:
            raise Broken("The file is damaged: a skin has a bone that is not there")
        binds = file.rows(one["inverseBindMatrices"], 16)[:len(joints)].reshape(-1, 4, 4).transpose(0, 2, 1).astype("f8") if "inverseBindMatrices" in one else np.tile(np.eye(4), (len(joints), 1, 1))
        if len(binds) != len(joints) or not np.isfinite(binds).all():
            raise Broken("The file is damaged: a skin has too few numbers")
        skins[k] = joints, binds
    holders, skipped, copies, custom = {}, {}, {}, {}
    total, bends = 0, False
    for i, node in enumerate(nodes):
        if "mesh" in node and i in seen:
            if INSTANCES in node.get("extensions", {}) and "skin" in node:
                if INSTANCES in file.root.get("extensionsRequired", ()):
                    raise Broken("A skinned mesh in this file "+BENDS)
                bends = True                            # it stands where its bones are, so one is shown
            elif INSTANCES in node.get("extensions", {}):
                # Reusing one accessor across nodes must not bypass the row budget.
                many = max(1, len(file.one("meshes", node["mesh"])["primitives"]))
                copies[i] = instances(file, node, (MOST[0]-total)//many, custom)
                total += copies[i][0]*many
            holders.setdefault((whole(node["mesh"]), node.get("skin"), tuple(channels.get(i, ()))), []).append(i)
    if bends:
        notes.append("A skinned mesh in this file "+BENDS+". Only one of each is here")
    if custom:
        named = list(custom)
        notes.append("Custom mesh instance attributes are left out: "+", ".join(named[:4])+(f" and {len(named)-4} more" if len(named) > 4 else ""))
    drawn = []
    for (k, skin, own), where in holders.items():
        mesh = file.one("meshes", k)
        parts = mesh["primitives"]
        shapes = [p for p in parts if p.get("mode", 4) in DRAWN and "POSITION" in p["attributes"]]
        if len(shapes) < len(parts):
            skipped["points and lines"] = skipped.get("points and lines", 0)+len(parts)-len(shapes)
        for p in shapes:
            if "KHR_draco_mesh_compression" in p.get("extensions", {}) and "bufferView" not in file.one("accessors", p["attributes"]["POSITION"]):
                raise Broken(CLOSED["KHR_draco_mesh_compression"])
            drawn.append(Drawn(str(mesh.get("name") or ""), where, lambda p=p, skin=skin, own=own: form(file, p, skins.get(skin), own), lambda _, m=p.get("material"): [m], split=len(shapes) > 1))
    dim = {i for i, node in enumerate(nodes) if node.get("extensions", {}).get("KHR_node_visibility", {}).get("visible", True) is False}
    under = list(dim)
    while under:                                        # what hangs from something hidden is hidden too
        under = [k for i in under for k in nodes[i].get("children", ()) if k not in dim]
        dim.update(under)
    levels = {i: [k for k in node["extensions"]["MSFT_lod"]["ids"] if whole(k) < n] for i, node in enumerate(nodes) if "MSFT_lod" in node.get("extensions", {})}
    axes = np.array([[1., 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    called = lambda i, node: str(node.get("name") or f"node {i+1}")[:200]
    return Found(2, file.form, str(file.root["asset"].get("generator") or "")[:200], axes, [called(i, node) for i, node in enumerate(nodes)], T, np.tile(np.eye(4), (n, 1, 1)),
                 np.concatenate((np.concatenate((T["T"], T["R"], T["S"]), 1).reshape(-1), np.array(amounts, float), np.ones(n), fourth)), drawn,
                 {k: str(m.get("name") or f"material {k+1}")[:200] for k, m in enumerate(file.all("materials"))}, lambda key, shelf: look(file, key, shelf),
                 instances=copies, shapes=names, clips=clips, dim=dim, levels=levels, skipped=skipped, notes=notes+list(dict.fromkeys(more)),
                 cameras=[called(i, node) for i, node in enumerate(nodes) if "camera" in node and i in seen],
                 lights=[called(i, node) for i, node in enumerate(nodes) if "KHR_lights_punctual" in node.get("extensions", {}) and i in seen])
