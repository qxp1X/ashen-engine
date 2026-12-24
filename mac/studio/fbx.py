"""Read an .fbx file: its objects, how they are linked, and their numbers.

Binary and text files from FBX 6.0 (2004) to 7.7. The file is data. Nothing in
it is run, and every length it states is checked against what is really there.
"""
import base64
import re
import struct
import zlib

import numpy as np

MAGIC = b"Kaydara FBX Binary  \x00"
SCALARS = {b"Y": "<h", b"C": "<B", b"B": "<B", b"I": "<i", b"F": "<f", b"D": "<d", b"L": "<q"}
ARRAYS = {b"f": "<f4", b"d": "<f8", b"l": "<i8", b"i": "<i4", b"b": "u1", b"c": "u1"}
DEEP, LARGE = 48, 1 << 33


class Broken(ValueError):
    pass


class Array:
    """Numbers of a node, unpacked the first time somebody asks for them."""
    __slots__ = ("kind", "count", "packed", "raw", "made")

    def __init__(self, kind, count, packed, raw):
        self.kind, self.count, self.packed, self.raw, self.made = kind, count, packed, raw, None

    def numbers(self):
        if self.made is None:
            size = self.count*np.dtype(self.kind).itemsize
            if size > LARGE:
                raise Broken("An array in this file is larger than 8 GB")
            raw = self.raw
            if self.packed:
                try:
                    raw = zlib.decompressobj().decompress(raw, size) if size else b""
                except zlib.error:
                    raise Broken("The file is damaged: an array cannot be unpacked") from None
            if len(raw) < size:
                raise Broken("The file is damaged: an array ends too early")
            self.made = np.frombuffer(raw, self.kind, self.count)
        return self.made


class Node:
    """One entry of the file: a name, some values and the entries inside it."""
    __slots__ = ("name", "values", "inside")

    def __init__(self, name, values=None, inside=None):
        self.name, self.values, self.inside = name, values or [], inside or []

    def get(self, name):
        return next((n for n in self.inside if n.name == name), None)

    def all(self, name):
        return [n for n in self.inside if n.name == name]

    def value(self, name, other=None):
        node = self.get(name)
        return node.values[0] if node is not None and node.values else other

    def numbers(self, name, kind=None):
        """The array called `name`. Files before 7.0 and some exporters write it as loose values."""
        node = self.get(name)
        if node is None or not node.values:
            return None
        first = node.values[0]
        if isinstance(first, Array):
            found = first.numbers()
        elif isinstance(first, (int, float)):
            found = np.array([v for v in node.values if isinstance(v, (int, float))])
        else:
            return None
        return found if kind is None else found.astype(kind)


def binary(data):
    version = struct.unpack_from("<I", data, 23)[0]
    head, wide = ("<QQQB", 25) if version >= 7500 else ("<IIIB", 13)
    total = len(data)

    def values(at, count, end):
        found = []
        for _ in range(count):
            if at >= end:
                raise Broken("The file is damaged: an entry has fewer values than it says")
            code = data[at:at+1]
            at += 1
            if code in SCALARS:
                one = struct.unpack_from(SCALARS[code], data, at)[0]
                found.append(chr(one) if code == b"C" and one > 32 else one)      # a letter, or yes and no
                at += struct.calcsize(SCALARS[code])
            elif code in ARRAYS:
                count_, packed, size = struct.unpack_from("<III", data, at)
                at += 12
                size = size if packed else count_*np.dtype(ARRAYS[code]).itemsize
                if at+size > end:
                    raise Broken("The file is damaged: an array runs past its entry")
                found.append(Array(ARRAYS[code], count_, packed, data[at:at+size]))
                at += size
            elif code in (b"S", b"R"):
                size = struct.unpack_from("<I", data, at)[0]
                at += 4
                if at+size > end:
                    raise Broken("The file is damaged: a text runs past its entry")
                raw = bytes(data[at:at+size])
                found.append(raw.decode("utf-8", "replace") if code == b"S" else raw)
                at += size
            else:
                raise Broken(f"The file is damaged: unknown value type {code!r}")
        return found

    def entry(at, deep):
        if at+wide > total or deep > DEEP:
            raise Broken("The file is damaged or not complete")
        end, count, size, letters = struct.unpack_from(head, data, at)
        if end == 0:
            return None, at+wide
        first = at+wide+letters
        if not first+size <= end <= total:
            raise Broken("The file is damaged or not complete")
        node = Node(bytes(data[at+wide:first]).decode("utf-8", "replace"), values(first, count, first+size))
        at = first+size
        while at < end:
            child, at = entry(at, deep+1)
            if child is None:
                break
            node.inside.append(child)
        return node, end

    root, at = Node(""), 27
    while at+wide <= total:
        node, at = entry(at, 0)
        if node is None:
            break
        root.inside.append(node)
    return version, root


TOKEN = re.compile(rb'(?:\s|;[^\n]*\n)*(?:"([^"]*)"|([A-Za-z_][\w|]*):|\*(\d+)|([-+.\d][^\s,{}]*)|([A-Za-z_]\w*)|([,{}]))')


def text(data):
    """The same tree from a file saved as text."""
    root = Node("")
    open_, last, at, expect = [root], None, 0, None
    size = len(data)
    while True:
        m = TOKEN.match(data, at)
        if not m:
            if data[at:].strip():
                line = data.count(b"\n", 0, at)+1
                raise Broken(f"The file is damaged near line {line}")
            break
        at = m.end()
        words, name, count, number, bare, sign = m.groups()
        if name is not None:
            if name == b"a" and expect is not None:
                # `Vertices: *24 { a: 1,2,3 }` holds the numbers of the entry around it.
                close = data.find(b"}", at)
                if close < 0:
                    raise Broken("The file is damaged: an array does not end")
                raw = data[at:close]
                real = re.search(rb"[.eEnN]", raw)
                try:
                    found = np.array(raw.split(b","), "f8") if raw.strip() else np.empty(0)
                except ValueError:
                    raise Broken("The file is damaged: an array holds something that is not a number") from None
                if len(found) != expect:
                    raise Broken("The file is damaged: an array ends too early")
                whole = Array("<f8" if real else "<i8", len(found), 0, b"")
                whole.made = found if real else np.array(raw.split(b","), "i8") if raw.strip() else np.empty(0, "i8")
                open_[-1].values = [whole]
                at, expect = close, None
                continue
            last = Node(name.decode())
            open_[-1].inside.append(last)
        elif words is not None:
            if last is not None:
                last.values.append(words.decode("utf-8", "replace").replace("&quot;", '"'))
        elif number is not None:
            if last is not None:
                try:
                    last.values.append(int(number) if re.fullmatch(rb"[-+]?\d+", number) else float(number))
                except ValueError:
                    raise Broken(f"The file is damaged: {number[:20]!r} is not a number") from None
        elif bare is not None:
            if last is not None:
                last.values.append(bare.decode())
        elif count is not None:
            expect = int(count)
        elif sign == b"{":
            if last is None or len(open_) > DEEP:
                raise Broken("The file is damaged: a bracket opens nothing")
            open_.append(last)
            last = None
        elif sign == b"}":
            if len(open_) == 1:
                raise Broken("The file is damaged: a bracket closes nothing")
            open_.pop()
            last = expect = None
        if at >= size:
            break
    header = root.get("FBXHeaderExtension")
    return int(header.value("FBXVersion", 0)) if header else 0, root


def lift(root):
    """A file from before 2011 told the way later ones are. They linked things by name, kept a mesh inside its
    node and wrote a whole animation curve as one long line."""
    objects, links, ids = Node("Objects"), Node("Connections"), {}
    count = [1 << 40]

    def fresh():
        count[0] += 1
        return count[0]

    def add(kind, name, sort, inside=()):
        objects.inside.append(Node(kind, [fresh(), name, sort], list(inside)))
        return objects.inside[-1]

    def link(child, parent, where=None):
        links.inside.append(Node("C", ["OO" if where is None else "OP", child, parent]+([] if where is None else [where])))

    def renamed(node):
        table = Node("Properties70", [], [Node("P", [p.values[0], p.values[1] if len(p.values) > 1 else "", ""]+p.values[2:])
                                          for p in node.inside if p.name == "Property" and p.values and isinstance(p.values[0], str)])
        return table

    world, meshes, shapes, wears, pictures = root.get("GlobalSettings"), {}, {}, {}, []
    for node in (root.get("Objects") or Node("")).inside:
        node.inside = [renamed(n) if n.name == "Properties60" else n for n in node.inside]
        if node.name == "GlobalSettings":
            world = node
        words = [v for v in node.values if isinstance(v, str)]
        if node.name not in ("Model", "Material", "Texture", "Video", "Deformer") or not words:
            continue
        name, sort = words[0], words[1] if len(words) > 1 else ""
        made = add(node.name, name, sort, node.inside)
        ids[name] = made.values[0]
        if node.name == "Texture":
            pictures.append(name)
        if node.name == "Model" and node.get("Vertices") is not None:
            geo = add("Geometry", name, "Mesh", node.inside)
            meshes[name] = geo.values[0]
            made.values[2], made.inside = "Mesh", [n for n in node.inside if n.name == "Properties70"]
            link(geo.values[0], made.values[0])
            usual = settings(made)
            for q in node.all("Shape"):
                if not q.values or not isinstance(q.values[0], str):
                    continue
                if name not in shapes:
                    shapes[name] = {"": add("Deformer", name, "BlendShape").values[0]}
                    link(shapes[name][""], geo.values[0])
                amount = next((v for v in usual.get(q.values[0], [])[:1] if isinstance(v, (int, float))), 0)
                channel = add("Deformer", q.values[0], "BlendShapeChannel", [Node("Properties70", [], [Node("P", ["DeformPercent", "Number", "", "A", amount])])])
                shape = add("Geometry", q.values[0], "Shape", q.inside)
                link(channel.values[0], shapes[name][""])
                link(shape.values[0], channel.values[0])
                shapes[name][q.values[0]] = channel.values[0]

    pairs = []
    for c in (root.get("Connections") or Node("")).inside:
        words = [v for v in c.values if isinstance(v, str)]
        if len(words) < 3:
            continue
        child, parent, where = words[1], words[2], words[3] if len(words) > 3 else None
        if child not in ids:
            continue
        if parent in meshes and ids[child] in {o.values[0] for o in objects.inside if o.name == "Deformer"}:
            link(ids[child], meshes[parent])
        elif child in pictures and parent in meshes and where is None:
            pairs.append((child, parent))                        # told below, once every material is known
        else:
            if parent in meshes:
                wears.setdefault(parent, []).append(child)
            link(ids[child], ids.get(parent, 0), where)
    kinds = {o.values[0]: o.name for o in objects.inside}
    spoken = {c.values[2] for c in links.inside if kinds.get(c.values[1]) == "Texture"}
    for mesh in dict.fromkeys(m for _, m in pairs):
        worn = [ids[m] for m in wears.get(mesh, []) if kinds[ids[m]] == "Material"]
        given = list(dict.fromkeys(t for t, m in pairs if m == mesh))
        if not worn:
            worn = [add("Material", mesh, "").values[0]]
            link(worn[0], ids[mesh])
        for k, m in enumerate(worn):
            if m not in spoken:
                spoken.add(m)
                link(ids[given[k] if len(given) == len(worn) else given[0]], m, "DiffuseColor")

    def curve(channel):
        """One curve. A key is a time, a value and letters that tell how it goes on."""
        keys = channel.get("Key")
        row = keys.values if keys is not None else []
        t, v, flags, data, i = [], [], [], [], 0
        number = lambda k: k < len(row) and not isinstance(row[k], str)
        while number(i) and number(i+1):
            t.append(int(row[i]))
            v.append(float(row[i+1]))
            i += 2
            how, slopes, heavy = 4, [0., 0.], [1/3, 1/3]
            if i < len(row) and isinstance(row[i], str):
                letter = row[i]
                i += 1
                if letter == "C":
                    how = 2
                    if i < len(row) and isinstance(row[i], str):
                        how |= 0x100 if row[i] == "n" else 0
                        i += 1
                elif letter == "U":
                    how, mode = 8, row[i] if i < len(row) and isinstance(row[i], str) else "a"
                    i += isinstance(row[i], str) if i < len(row) else 0
                    given = []
                    while number(i) and len(given) < 2 and not (len(given) == 0 and mode in "ad"):
                        given.append(float(row[i]))
                        i += 1
                    how |= 0x400 if len(given) == 2 else 0x100
                    slopes = given if len(given) == 2 else slopes
                    if i < len(row) and isinstance(row[i], str):
                        weigh = {"r": (0,), "l": (1,), "a": (0, 1), "b": (0, 1)}.get(row[i], ())
                        i += 1
                        for side in weigh:
                            if number(i):
                                heavy[side], how = float(row[i]), how | (0x1000000 << side)
                                i += 1
                    if i < len(row) and isinstance(row[i], str):  # how fast it goes, which nothing here needs
                        i += 1
            flags.append(how)
            packed = np.round(np.clip(heavy, 0, 1)*np.float64(9999)).astype("<i2").view("<f4")[0]
            data.append([slopes[0], slopes[1], packed, 0])
        if not t:
            return None
        whole = lambda name, a: Node(name, [_array(a)])
        return add("AnimationCurve", "", "", [whole("KeyTime", np.array(t, "<i8")), whole("KeyValueFloat", np.array(v, "<f4")), whole("KeyAttrFlags", np.array(flags, "<i4")),
                                              whole("KeyAttrDataFloat", np.array(data, "<f4").reshape(-1)), whole("KeyAttrRefCount", np.ones(len(t), "<i4"))])

    def moved(channel, layer, target, where, axes):
        table, curves = [], []
        for slot, inner in axes:
            if inner is None:
                continue
            table.append(Node("P", [slot, "Number", "", "A", inner.value("Default", 0)]))
            if (made := curve(inner)) is not None:
                curves.append((made, slot))
        if curves:
            node = add("AnimationCurveNode", where, "", [Node("Properties70", [], table)])
            link(node.values[0], layer)
            link(node.values[0], target, where)
            for made, slot in curves:
                link(made.values[0], node.values[0], slot)

    for take in (root.get("Takes") or Node("")).all("Take"):
        span = take.get("LocalTime") or take.get("ReferenceTime")
        begin, end = (span.values+[0, 0])[:2] if span is not None else (0, 0)
        stack = add("AnimationStack", take.values[0] if take.values else "Take", "", [Node("Properties70", [], [
            Node("P", ["LocalStart", "KTime", "Time", "", begin]), Node("P", ["LocalStop", "KTime", "Time", "", end])])])
        layer = add("AnimationLayer", "BaseLayer", "")
        link(layer.values[0], stack.values[0])
        for model in take.all("Model"):
            if not model.values or model.values[0] not in ids:
                continue
            target = ids[model.values[0]]
            for channel in model.all("Channel"):
                called = channel.values[0] if channel.values else ""
                inner = {c.values[0]: c for c in channel.all("Channel") if c.values}
                if called == "Transform":
                    for letter, where in (("T", "Lcl Translation"), ("R", "Lcl Rotation"), ("S", "Lcl Scaling")):
                        if letter in inner:
                            each = {c.values[0]: c for c in inner[letter].all("Channel") if c.values}
                            moved(channel, layer.values[0], target, where, [("d|"+a, each.get(a)) for a in "XYZ"])
                elif called == "Visibility":
                    moved(channel, layer.values[0], target, "Visibility", [("d|Visibility", channel)])
                elif called in shapes.get(model.values[0], {}):
                    moved(channel, layer.values[0], shapes[model.values[0]][called], "DeformPercent", [("d|DeformPercent", channel)])
    out = Node("", [], [n for n in root.inside if n.name not in ("Objects", "Connections", "Definitions", "GlobalSettings", "Takes")]+[objects, links])
    if world is not None:
        world.inside = [renamed(n) if n.name == "Properties60" else n for n in world.inside]
        out.inside.append(world)
    return out


def _array(a):
    whole = Array(a.dtype.str, len(a), 0, b"")
    whole.made = a
    return whole


class Thing:
    """An object of the file with its settings. `kind` is what it is and `sort` which one of those."""
    __slots__ = ("id", "kind", "name", "sort", "node", "own", "usual")

    def __init__(self, node, usual):
        self.kind, self.node, self.usual = node.name, node, usual
        self.id = node.values[0]
        name = node.values[1] if len(node.values) > 1 and isinstance(node.values[1], str) else ""
        # Binary files write "Hips\0\1Model" and text files "Model::Hips".
        self.name = name.split("\0")[0] if "\0" in name else name.split("::", 1)[-1]
        self.sort = node.values[2] if len(node.values) > 2 and isinstance(node.values[2], str) else ""
        self.own = settings(node)

    def get(self, name, other=None):
        found = self.own.get(name)
        found = self.usual.get(name) if found is None else found
        return other if found is None else found

    def real(self, name, other=0.):
        found = self.get(name)
        return float(found[0]) if found and isinstance(found[0], (int, float)) else other

    def three(self, name, other=(0., 0., 0.)):
        found = self.get(name)
        ok = found and len(found) >= 3 and all(isinstance(v, (int, float)) for v in found[:3])
        return np.array(found[:3] if ok else other, float)


def settings(node):
    table = node.get("Properties70")
    if table is None:
        return {}
    return {p.values[0]: p.values[4:] for p in table.inside if p.name == "P" and p.values and isinstance(p.values[0], str)}


class File:
    def __init__(self, data):
        if data[:21] == MAGIC:
            if len(data) < 40:
                raise Broken("The file is damaged or not complete")
            self.version, root = binary(memoryview(data))
            self.form = "binary"
        elif b"FBXHeaderExtension" in data[:4096] or data[:200].lstrip().startswith(b"; FBX"):
            self.version, root = text(data)
            self.form = "text"
        else:
            raise Broken("This is not an .fbx file")
        if self.version < 6000:
            raise Broken(f"This is an FBX {self.version/1000:.1f} file from before 2004. Open it in Autodesk's free FBX Converter and save it as FBX 2013 or later")
        if self.version < 7000:
            root = lift(root)
        self.root = root
        header = root.get("FBXHeaderExtension")
        self.maker = str(root.value("Creator") or (header.value("Creator") if header else "") or "")
        usual = {}
        for kind in (root.get("Definitions") or Node("")).all("ObjectType"):
            table = kind.get("PropertyTemplate")
            if table is not None and kind.values:
                usual[kind.values[0]] = settings(table)
        self.things = {}
        for node in (root.get("Objects") or Node("")).inside:
            if node.values and isinstance(node.values[0], int):
                self.things[node.values[0]] = Thing(node, usual.get(node.name, {}))
        self.above, self.below = {}, {}
        for c in (root.get("Connections") or Node("")).inside:
            if len(c.values) < 3 or not all(isinstance(v, int) for v in c.values[1:3]):
                continue
            child, parent, where = c.values[1], c.values[2], c.values[3] if len(c.values) > 3 else ""
            self.above.setdefault(child, []).append((parent, where))
            self.below.setdefault(parent, []).append((child, where))
        world = root.get("GlobalSettings")
        self.world = settings(world) if world is not None else {}

    def of(self, kind):
        return [t for t in self.things.values() if t.kind == kind]

    def under(self, thing, kind=None):
        """What is linked to a thing, with the setting it is linked to."""
        id_ = thing if isinstance(thing, int) else thing.id
        return [(self.things[c], where) for c, where in self.below.get(id_, ())
                if c in self.things and (kind is None or self.things[c].kind == kind)]

    def over(self, thing, kind=None):
        return [(self.things[p], where) for p, where in self.above.get(thing.id, ())
                if p in self.things and (kind is None or self.things[p].kind == kind)]

    def setting(self, name, other):
        found = self.world.get(name)
        return found[0] if found and isinstance(found[0], (int, float)) else other


def content(video):
    """The picture packed into the file, or None."""
    node = video.node.get("Content")
    if node is None or not node.values:
        return None
    raw = node.values[0]
    if isinstance(raw, str):
        try:
            raw = base64.b64decode("".join(v for v in node.values if isinstance(v, str)), validate=False)
        except ValueError:
            return None
    return raw if isinstance(raw, bytes) and len(raw) > 16 else None
