"""The outlines of letters, read from the font file itself: TrueType, CFF, collections and named styles of variable fonts.

A font is a file somebody may have downloaded, so nothing in it is believed. Every offset and count is checked
against the bytes that are there, and points, parts of a letter and steps of its program are limited. Whatever
does not add up is a ValueError that says so. Coordinates are the font's own units, y up.

A letter is a list of contours. A contour is its first point and its pieces: 2 numbers end a line, 4 a quadratic
curve and 6 a cubic one.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
import struct

MOST = 20000             # points of one letter
PARTS = 256              # pieces one letter is put together from
DEEP = 8                 # letters within letters
STEPS = 200000           # steps of the program that draws a CFF letter
LARGEST = 32768          # numbers in such a program, and how far it may go
FONTS = 256              # fonts within a CFF font


class Broken(ValueError):
    """The file does not hold what it says."""


def _read(form, data, at):
    size = struct.calcsize(form)
    if at < 0 or at+size > len(data):
        raise Broken("it ends too early")
    return struct.unpack_from(form, data, at)


def _part(data, at, size):
    if at < 0 or size < 0 or at+size > len(data):
        raise Broken("it points past its end")
    return data[at:at+size]


class Outlines:
    """One font of a file. `style` is the number of a named style of a variable font, from 0."""

    def __init__(self, data, index=0, style=None):
        data = memoryview(data)
        start = 0
        if bytes(data[:4]) == b"ttcf":
            count = _read(">I", data, 8)[0]
            if index >= count:
                raise Broken("the collection has fewer fonts than that")
            start = _read(">I", data, 12+4*index)[0]
        self.tables = {}
        for k in range(_read(">H", data, start+4)[0]):
            tag, _, at, size = _read(">4sIII", data, start+12+16*k)
            self.tables.setdefault(tag.decode("latin-1"), (at, size))
        self.data = data
        head = self.table("head")
        self.em, self.count = _read(">H", head, 18)[0], _read(">H", self.table("maxp"), 4)[0]
        if not 16 <= self.em <= 16384 or not self.count:
            raise Broken("its measures make no sense")
        self.at = ()                                                     # where the style lies on every axis, from -1 to 1
        if style is not None:
            self.at = self._style(style)
        if "glyf" in self.tables:
            wide = _read(">h", head, 50)[0]
            self.loca, self.long = self.table("loca"), bool(wide)
            self.glyf = self.table("glyf")
            self.gvar = self._gvar() if any(self.at) and "gvar" in self.tables else None
            self._sides()
            self._draw = self._truetype
        elif "CFF " in self.tables:
            self.cff = _Cff(self.table("CFF "), self.em)
            self._draw = self.cff.draw
        elif "CFF2" in self.tables:
            raise ValueError("it is a variable CFF2 font, which is not read here")
        else:
            raise ValueError("it holds pictures of letters and no outlines")

    def table(self, name):
        if name not in self.tables:
            raise Broken(f"its table {name.strip()} is missing")
        return _part(self.data, *self.tables[name])

    def __call__(self, glyph):
        """The contours of a letter by its number in the font."""
        if not 0 <= glyph < self.count:
            raise Broken("it has no letter of that number")
        contours = self._draw(glyph)
        far = 64*self.em
        if not all(-far < v < far for start, pieces in contours for piece in (start, *pieces) for v in piece):
            raise Broken("a letter reaches too far")
        return contours

    def letters(self):
        """The numbers of the letters by their Unicode codes."""
        cmap = self.table("cmap")
        found = {}
        for k in range(_read(">H", cmap, 2)[0]):
            system, kind, at = _read(">HHI", cmap, 4+8*k)
            if system in (0, 3) and not (system == 3 and kind not in (1, 10)):
                found.setdefault(_read(">H", cmap, at)[0], at)
        if 12 in found:
            at, out, told = found[12], {}, 0
            for k in range(_read(">I", cmap, at+12)[0]):
                first, last, glyph = _read(">III", cmap, at+16+12*k)
                told += last-first+1
                if last < first or last > 0x10ffff or told > 0x110000:
                    raise Broken("its list of letters makes no sense")
                out.update(zip(range(first, last+1), range(glyph, glyph+last-first+1)))
            return out
        if 4 not in found:
            raise ValueError("it does not list its letters by Unicode")
        at, out = found[4], {}
        n = _read(">H", cmap, at+6)[0]//2
        ends, starts, steps, offs = (_read(f">{n}H", cmap, at+a) for a in (14, 16+2*n, 16+4*n, 16+6*n))
        if sum(max(0, end-first) for first, end in zip(starts, ends)) > 0x20000:
            raise Broken("its list of letters makes no sense")
        for k, (end, first, step, off) in enumerate(zip(ends, starts, steps, offs)):
            for code in range(first, min(end, 0xfffe)+1):
                glyph = code
                if off:
                    glyph = _read(">H", cmap, at+16+6*n+2*k+off+2*(code-first))[0]
                if glyph or not off:
                    glyph = (glyph+step) & 0xffff
                if glyph:
                    out[code] = glyph
        return out

    # ---- TrueType -------------------------------------------------------------------------------

    def _sides(self):
        """The room before each letter. A letter begins there, wherever the file has drawn it."""
        self.metrics = self.table("hmtx")
        self.wide = _read(">H", self.table("hhea"), 34)[0]
        if not self.wide:
            raise Broken("no letter has a width")

    def _side(self, glyph):
        at = 4*glyph+2 if glyph < self.wide else 4*self.wide+2*(glyph-self.wide)
        return _read(">h", self.metrics, at)[0] if at+2 <= len(self.metrics) else 0

    def _bytes(self, glyph):
        if not 0 <= glyph < self.count:
            raise Broken("a letter is made of one that is not there")
        a, b = _read(">II", self.loca, 4*glyph) if self.long else (2*v for v in _read(">HH", self.loca, 2*glyph))
        if b <= a:
            return b""
        return _part(self.glyf, a, b-a)

    def _truetype(self, glyph):
        self.parts = 0
        points, on, ends, origin = self._glyph(glyph, 0)
        contours, first = [], 0
        for end in ends:
            some = [(points[k][0]-origin, points[k][1], on[k]) for k in range(first, end+1)]
            first = end+1
            if len(some) < 3:
                continue
            k = next((k for k, p in enumerate(some) if p[2]), None)
            if k is None:                                                # only pulls: begin between two of them
                (a, b, _), (c, d, _) = some[-1], some[0]
                some = [((a+c)/2, (b+d)/2, True)]+some
                k = 0
            some = some[k:]+some[:k+1]
            pieces, pull = [], None
            for x, y, sits in some[1:]:
                if sits:
                    pieces.append((*pull, x, y) if pull else (x, y))
                    pull = None
                else:
                    if pull:
                        pieces.append((*pull, (pull[0]+x)/2, (pull[1]+y)/2))
                    pull = x, y
            contours.append((some[0][:2], pieces))
        return contours

    def _glyph(self, glyph, depth):
        """The points of a letter, which of them lie on it, where its contours end, and where it begins."""
        self.parts += 1
        if depth > DEEP or self.parts > PARTS:
            raise Broken("a letter is made of too many others")
        data = self._bytes(glyph)
        if not data:
            return [], [], [], 0
        count, low = _read(">hh", data, 0)
        side = low-self._side(glyph)
        if count >= 0:
            ends = list(_read(f">{count}H", data, 10))
            if any(b <= a for a, b in zip(ends, ends[1:])):
                raise Broken("the contours of a letter are out of order")
            n = ends[-1]+1 if ends else 0
            if n > MOST:
                raise Broken("a letter has too many points")
            at = 10+2*count
            at += 2+(_read(">H", data, at)[0] if n else 0)
            flags = []
            while len(flags) < n:
                flag = _read("B", data, at)[0]
                at += 1
                again = 0
                if flag & 8:
                    again = _read("B", data, at)[0]
                    at += 1
                flags += [flag]*(again+1)
            del flags[n:]
            axes = []
            for short, same in ((2, 16), (4, 32)):
                here, line = 0, []
                for flag in flags:
                    if flag & short:
                        step = _read("B", data, at)[0]
                        at += 1
                        here += step if flag & same else -step
                    elif not flag & same:
                        here += _read(">h", data, at)[0]
                        at += 2
                    line.append(here)
                axes.append(line)
            points = list(zip(*axes))
            if self.gvar:
                moves = self._moves(glyph, points+[(side, 0)]+[(0, 0)]*3, ends)
                side += moves[n][0]
                points = [(x+a, y+b) for (x, y), (a, b) in zip(points, moves)]
            return points, [bool(f & 1) for f in flags], ends, side
        at, parts, more = 10, [], True
        while more:
            if len(parts) >= PARTS:
                raise Broken("a letter is made of too many others")
            flag, which = _read(">HH", data, at)
            at += 4
            form = (">hh" if flag & 2 else ">HH") if flag & 1 else ("bb" if flag & 2 else "BB")
            place = _read(form, data, at)
            at += struct.calcsize(form)
            form = ">h" if flag & 8 else ">hh" if flag & 64 else ">hhhh" if flag & 128 else ""
            turn = [v/16384 for v in _read(form, data, at)] if form else [1]
            at += struct.calcsize(form)
            turn = [turn[0], 0, 0, turn[0]] if len(turn) == 1 else [turn[0], 0, 0, turn[1]] if len(turn) == 2 else turn
            parts.append((flag, which, place, turn))
            more = flag & 32
        moves = [(0, 0)]*(len(parts)+4)
        if self.gvar:
            moves = self._moves(glyph, [(0, 0)]*(len(parts)+4), None)
            side += moves[len(parts)][0]
        points, on, ends = [], [], []
        for (flag, which, place, (a, b, c, d)), (mx, my) in zip(parts, moves):
            some, sits, stops, own = self._glyph(which, depth+1)
            if flag & 512:                                               # it takes its widths from this one
                side = own
            some = [(a*x+c*y, b*x+d*y) for x, y in some]
            if flag & 2:
                x, y = place
                if flag & 0x800 and not flag & 0x1000:
                    x, y = x*(a*a+b*b)**.5, y*(c*c+d*d)**.5
                x, y = x+mx, y+my
            else:
                if place[0] >= len(points) or place[1] >= len(some):
                    raise Broken("a letter hangs on a point that is not there")
                x, y = (p-q for p, q in zip(points[place[0]], some[place[1]]))
            ends += [e+len(points) for e in stops]
            points += [(p+x, q+y) for p, q in some]
            on += sits
            if len(points) > MOST:
                raise Broken("a letter has too many points")
        return points, on, ends, side

    # ---- variable fonts -------------------------------------------------------------------------

    def _style(self, style):
        fvar = self.table("fvar")
        first, _, axes, wide, count, size = _read(">6H", fvar, 4)
        if style >= count or not 0 < axes <= 64 or wide < 20 or size < 4+4*axes:
            raise Broken("it does not have the style it names")
        place = _read(f">{axes}i", fvar, first+axes*wide+style*size+4)
        out = []
        for k, v in enumerate(place):
            low, usual, high = _read(">iii", fvar, first+k*wide+4)
            v = min(max(v, low), high)
            out.append((v-usual)/((usual-low if v < usual else high-usual) or 1))
        if "avar" in self.tables:
            avar = self.table("avar")
            major, _, _, n = _read(">4H", avar, 0)
            if major != 1 or n != axes:
                raise ValueError("its axes are bent in a way that is not read here")
            at = 8
            for k in range(axes):
                n = _read(">H", avar, at)[0]
                bends = [(a/16384, b/16384) for a, b in (_read(">hh", avar, at+2+4*q) for q in range(n))]
                at += 2+4*n
                for (a, b), (c, d) in zip(bends, bends[1:]):
                    if a <= out[k] <= c and a < c:
                        out[k] = b+(out[k]-a)/(c-a)*(d-b)
                        break
        return tuple(round(v*16384)/16384 for v in out)

    def _gvar(self):
        gvar = self.table("gvar")
        _, _, axes, shared, peaks, count, flags, start = _read(">HHHHIHHI", gvar, 0)
        if axes != len(self.at) or count > self.count:
            raise Broken("its styles do not fit its letters")
        return gvar, [[v/16384 for v in _read(f">{axes}h", gvar, peaks+2*axes*k)] for k in range(shared)], count, flags & 1, start

    def _moves(self, glyph, points, ends):
        """How far the style moves each point of a letter. Between points it names, the others go along."""
        gvar, shared, count, long, start = self.gvar
        n, axes = len(points), len(self.at)
        total = [[0., 0.] for _ in points]
        if glyph >= count:
            return total
        a, b = _read(">II", gvar, 20+4*glyph) if long else (2*v for v in _read(">HH", gvar, 20+2*glyph))
        if b <= a:
            return total
        data = _part(gvar, start+a, b-a)
        many, body = _read(">HH", data, 0)
        if (many & 0xfff)*n > 4000000:
            raise Broken("a letter has too many styles")
        at, common = 4, None
        if many & 0x8000:
            common, body = self._named(data, body, n)
        for _ in range(many & 0xfff):
            size, kind = _read(">HH", data, at)
            at += 4
            if kind & 0x8000:
                peak = [v/16384 for v in _read(f">{axes}h", data, at)]
                at += 2*axes
            else:
                if kind & 0xfff >= len(shared):
                    raise Broken("a style is missing")
                peak = shared[kind & 0xfff]
            ends_at = None
            if kind & 0x4000:
                both = [v/16384 for v in _read(f">{2*axes}h", data, at)]
                ends_at = both[:axes], both[axes:]
                at += 4*axes
            here, body = body, body+size
            share = 1.
            for k, (v, p) in enumerate(zip(self.at, peak)):
                if not p or v == p:
                    continue
                low, high = (ends_at[0][k], ends_at[1][k]) if ends_at else (min(p, 0), max(p, 0))
                if not low < v < high:
                    share = 0
                    break
                share *= (v-low)/(p-low) if v < p else (high-v)/(high-p)
            if not share:
                continue
            some = common
            if kind & 0x2000:
                some, here = self._named(data, here, n)
            many_here = n if some is None else len(some)
            xs, here = self._deltas(data, here, many_here)
            ys, here = self._deltas(data, here, many_here)
            if some is None:
                moves = list(zip(xs, ys))
            else:
                known = {k: move for k, *move in zip(some, xs, ys) if k < n}
                moves = [known.get(k, (0, 0)) for k in range(n)]
                if ends is not None:
                    self._between(points, known, moves, ends)
            for t, (x, y) in zip(total, moves):
                t[0] += share*x
                t[1] += share*y
        return total

    @staticmethod
    def _named(data, at, n):
        count = _read("B", data, at)[0]
        at += 1
        if count & 128:
            count = (count & 127) << 8 | _read("B", data, at)[0]
            at += 1
        if not count:
            return None, at
        out, here = [], 0
        while len(out) < count:
            run = _read("B", data, at)[0]
            form = f">{(run & 127)+1}{'H' if run & 128 else 'B'}"
            for step in _read(form, data, at+1):
                here += step
                out.append(here)
            at += 1+struct.calcsize(form)
        return out[:count], at

    @staticmethod
    def _deltas(data, at, n):
        out = []
        while len(out) < n:
            run = _read("B", data, at)[0]
            at += 1
            many = (run & 63)+1
            if run & 128:
                out += [0]*many
                continue
            form = f">{many}{'h' if run & 64 else 'b'}"
            out += _read(form, data, at)
            at += struct.calcsize(form)
        return out[:n], at

    @staticmethod
    def _between(points, known, moves, ends):
        first = 0
        for end in ends:
            some = [k for k in range(first, end+1) if k in known]
            for a, b in zip(some, some[1:]+some[:1]):
                k = a+1 if a < end else first
                while k != b and k not in known:
                    move = []
                    for axis in (0, 1):
                        p, q, v = points[a][axis], points[b][axis], points[k][axis]
                        s, t = known[a][axis], known[b][axis]
                        if p > q:
                            p, q, s, t = q, p, t, s
                        if p == q:
                            move.append(s if s == t else 0)
                        else:
                            move.append(s if v <= p else t if v >= q else s+(v-p)/(q-p)*(t-s))
                    moves[k] = move
                    k = k+1 if k < end else first
            first = end+1


# ---- CFF ----------------------------------------------------------------------------------------

class _Cff:
    """Letters as short programs, in the compact format of OpenType fonts with cubic curves."""

    def __init__(self, data, em):
        self.data = data
        _, at = self._index(_read("B", data, 2)[0])
        tops, at = self._index(at)
        _, at = self._index(at)
        self.common, _ = self._index(at)
        if len(tops) != 1:
            raise Broken("it does not hold one font")
        top = self._dict(tops[0])
        if top.get(1206, [2])[0] != 2:
            raise ValueError("its letters are programs of the first type, which are not read here")
        if 17 not in top:
            raise Broken("its letters are missing")
        self.programs, _ = self._index(int(top[17][0]))
        self.which = None
        if 1230 in top:                                                  # one of many, for the scripts of East Asia
            some = self._index(int(top.get(1236, [0])[0]))[0]
            if not 0 < len(some) <= FONTS:
                raise Broken("it has too many fonts within")
            fonts = [self._dict(d) for d in some]
            self.which = self._select(int(top.get(1237, [0])[0]), len(fonts))
        else:
            fonts = [top]
        self.fonts, self.shared = fonts, {}
        whole = self._matrix(top) if 1230 in top else None
        self.scale = [em*(own*whole if own and whole else own or whole or .001) for own in map(self._matrix, fonts)]

    @staticmethod
    def _matrix(font):
        """How large a unit is, or None if the font leaves it out."""
        if 1207 not in font:
            return None
        m = font[1207]
        if len(m) != 6 or not 1e-6 < m[0] <= 2 or abs(m[3]-m[0]) > 1e-9 or any(m[k] for k in (1, 2, 4, 5)):
            raise ValueError("its letters are slanted or stretched in a way that is not read here")
        return m[0]

    def _index(self, at):
        count = _read(">H", self.data, at)[0]
        if not count:
            return [], at+2
        size = _read("B", self.data, at+2)[0]
        if not 1 <= size <= 4:
            raise Broken("a list in it makes no sense")
        raw = bytes(_part(self.data, at+3, (count+1)*size))
        offs = [int.from_bytes(raw[k:k+size]) for k in range(0, len(raw), size)]
        base = at+2+len(raw)
        if offs[0] != 1 or any(b < a for a, b in zip(offs, offs[1:])) or base+offs[-1] > len(self.data):
            raise Broken("a list in it points past its end")
        return [self.data[base+a:base+b] for a, b in zip(offs, offs[1:])], base+offs[-1]

    @staticmethod
    def _dict(data):
        out, stack, at = {}, [], 0
        while at < len(data):
            b = data[at]
            at += 1
            if b <= 21:
                if b == 12:
                    b = 1200+_read("B", data, at)[0]
                    at += 1
                out[b], stack = stack, []
            elif b == 28:
                stack.append(_read(">h", data, at)[0])
                at += 2
            elif b == 29:
                stack.append(_read(">i", data, at)[0])
                at += 4
            elif b == 30:
                word, more = "", True
                while more:
                    two = _read("B", data, at)[0]
                    at += 1
                    for half in (two >> 4, two & 15):
                        if half == 15:
                            more = False
                            break
                        word += "0123456789.EE?-"[half]+("-" if half == 12 else "")
                try:
                    stack.append(float(word))
                except ValueError:
                    raise Broken("a number in it cannot be read") from None
                if not abs(stack[-1]) < 2**31:
                    raise Broken("a number in it is too large")
            elif 32 <= b <= 246:
                stack.append(b-139)
            elif 247 <= b <= 254:
                stack.append((b-247)*256+_read("B", data, at)[0]+108 if b < 251 else -(b-251)*256-_read("B", data, at)[0]-108)
                at += 1
            else:
                raise Broken("a number in it cannot be read")
        return {k: v for k, v in out.items() if v}

    def _own(self, font):
        """The pieces of programs that the letters of one font share."""
        if len(font.get(18, ())) != 2:
            return []
        size, at = place = tuple(int(v) for v in font[18])
        if place not in self.shared:                                     # read once, and when a letter asks
            own = self._dict(_part(self.data, at, size))
            self.shared[place] = self._index(at+int(own[19][0]))[0] if 19 in own else []
        return self.shared[place]

    def _select(self, at, fonts):
        n, kind = len(self.programs), _read("B", self.data, at)[0]
        if kind == 0:
            out = list(_part(self.data, at+1, n))
        elif kind == 3:
            ranges, out = _read(">H", self.data, at+1)[0], []
            for k in range(ranges):
                first, font, last = _read(">HBH", self.data, at+3+3*k)
                if first != len(out) or not first < last <= n:
                    raise Broken("its fonts within are out of order")
                out += [font]*(last-first)
        else:
            raise Broken("its fonts within cannot be told apart")
        if len(out) != n or max(out) >= fonts:
            raise Broken("a font within it is missing")
        return out

    def draw(self, glyph):
        if glyph >= len(self.programs):
            raise Broken("it has no letter of that number")
        font = self.which[glyph] if self.which else 0
        scale = self.scale[font]
        contours, points, x, y = [], 0, 0., 0.
        stack, hints, steps, kept = [], 0, 0, {}
        calls, first, done = [(self.programs[glyph], 0)], True, False

        def step(dx, dy):
            nonlocal x, y
            x, y = x+dx, y+dy
            if not (abs(x) <= LARGEST and abs(y) <= LARGEST):
                raise Broken("a letter reaches too far")

        def move(dx, dy):
            step(dx, dy)
            contours.append(((x*scale, y*scale), []))

        def draw(*d):
            nonlocal points
            points += 1
            if not contours or points > MOST:
                raise Broken("a letter begins nowhere or has too many points")
            out = []
            for dx, dy in zip(d[::2], d[1::2]):
                step(dx, dy)
                out += x*scale, y*scale
            contours[-1][1].append(tuple(out))

        def width(odd):
            """The first command may bring the width of the letter along."""
            nonlocal first
            if first and odd:
                del stack[0]
            first = False

        while calls and not done:
            code, at = calls.pop()
            while at < len(code):
                steps += 1
                if steps > STEPS or len(stack) > 512:
                    raise Broken("the program of a letter does not end")
                b = code[at]
                at += 1
                if b >= 32 or b == 28:
                    if b == 28:
                        stack.append(_read(">h", code, at)[0])
                        at += 2
                    elif b <= 246:
                        stack.append(b-139)
                    elif b < 255:
                        low = _read("B", code, at)[0]
                        stack.append((b-247)*256+low+108 if b < 251 else -(b-251)*256-low-108)
                        at += 1
                    else:
                        stack.append(_read(">i", code, at)[0]/65536)
                        at += 4
                    continue
                s = stack
                if b in (1, 3, 18, 23, 19, 20):                          # lines to hint by, which have no say here
                    width(len(s) % 2)
                    hints += len(s)//2
                    if b in (19, 20):
                        at += (hints+7)//8
                    s.clear()
                elif b in (21, 22, 4):
                    need = 2 if b == 21 else 1
                    width(len(s) > need)
                    if len(s) < need:
                        raise Broken("the program of a letter lacks a number")
                    move(*(s[-2:] if b == 21 else (s[-1], 0) if b == 22 else (0, s[-1])))
                    s.clear()
                elif b == 5:
                    for k in range(0, len(s)-1, 2):
                        draw(s[k], s[k+1])
                    s.clear()
                elif b in (6, 7):
                    for k, v in enumerate(s):
                        draw(*((v, 0) if (k % 2 == 0) == (b == 6) else (0, v)))
                    s.clear()
                elif b in (8, 24):
                    k = 0
                    while k+6 <= len(s):
                        draw(*s[k:k+6])
                        k += 6
                    if b == 24 and k+2 <= len(s):
                        draw(*s[k:k+2])
                    s.clear()
                elif b == 25:
                    k = 0
                    while k+8 <= len(s):
                        draw(*s[k:k+2])
                        k += 2
                    if k+6 <= len(s):
                        draw(*s[k:k+6])
                    s.clear()
                elif b in (26, 27):
                    odd = s.pop(0) if len(s) % 4 else 0
                    for k in range(0, len(s)-3, 4):
                        p, q, r, t = s[k:k+4]
                        draw(*((odd, p, q, r, 0, t) if b == 26 else (p, odd, q, r, t, 0)))
                        odd = 0
                    s.clear()
                elif b in (30, 31):
                    flat, k = b == 31, 0
                    while k+4 <= len(s):
                        p, q, r, t = s[k:k+4]
                        k += 4
                        last = s[k] if len(s)-k == 1 else 0
                        draw(*((p, 0, q, r, last, t) if flat else (0, p, q, r, t, last)))
                        flat = not flat
                    s.clear()
                elif b in (10, 29):
                    some = self._own(self.fonts[font]) if b == 10 else self.common
                    if not s or len(calls) >= 10:
                        raise Broken("the program of a letter runs in circles")
                    k = int(s.pop())+(107 if len(some) < 1240 else 1131 if len(some) < 33900 else 32768)
                    if not 0 <= k < len(some):
                        raise Broken("a piece of a letter is missing")
                    calls.append((code, at))
                    code, at = some[k], 0
                elif b == 11:
                    break
                elif b == 14:
                    width(len(s) in (1, 5))
                    if len(s) >= 4:
                        raise ValueError("a letter is put together in an old way that is not read here")
                    done = True
                    break
                elif b == 12:
                    b = _read("B", code, at)[0]
                    at += 1
                    if b in (34, 35, 36, 37):
                        need = {34: 7, 35: 12, 36: 9, 37: 11}[b]
                        if len(s) < need:
                            raise Broken("the program of a letter lacks a number")
                        if b == 34:
                            c = [s[0], 0, s[1], s[2], s[3], 0, s[4], 0, s[5], -s[2], s[6], 0]
                        elif b == 35:
                            c = s[:12]
                        elif b == 36:
                            c = [*s[:5], 0, s[5], 0, *s[6:9], -(s[1]+s[3]+s[7])]
                        else:
                            dx, dy = sum(s[0:10:2]), sum(s[1:10:2])
                            c = [*s[:10], *((s[10], -dy) if abs(dx) > abs(dy) else (-dx, s[10]))]
                        draw(*c[:6])
                        draw(*c[6:])
                        s.clear()
                    else:
                        self._sum(b, s, kept)
                        if s and not abs(s[-1]) <= LARGEST:
                            raise Broken("a number in it is too large")
                else:
                    raise Broken("the program of a letter has a step nobody knows")
        return [c for c in contours if c[1]]

    @staticmethod
    def _sum(b, s, kept):
        """Arithmetic, which few fonts use."""
        two = {10: lambda a, c: a+c, 11: lambda a, c: a-c, 12: lambda a, c: a/c if c else 0, 24: lambda a, c: a*c,
               3: lambda a, c: int(bool(a and c)), 4: lambda a, c: int(bool(a or c)), 15: lambda a, c: int(a == c)}
        one = {5: lambda a: int(not a), 9: abs, 14: lambda a: -a, 26: lambda a: max(a, 0)**.5}
        need = 2 if b in two or b in (20, 28, 30) else 4 if b == 22 else 1
        if len(s) < need:
            raise Broken("the program of a letter lacks a number")
        if b in two:
            c = s.pop()
            s[-1] = two[b](s[-1], c)
        elif b in one:
            s[-1] = one[b](s[-1])
        elif b == 18:
            s.pop()
        elif b == 27:
            s.append(s[-1])
        elif b == 28:
            s[-1], s[-2] = s[-2], s[-1]
        elif b == 20:
            k, v = int(s.pop()), s.pop()
            if not 0 <= k < 32:
                raise Broken("the program of a letter keeps a number nowhere")
            kept[k] = v
        elif b == 21:
            s[-1] = kept.get(int(s[-1]), 0)
        elif b == 22:
            a, c, d, e = s[-4:]
            s[-4:] = [a if d <= e else c]
        else:
            raise ValueError("a letter is drawn with a step that is not read here")
