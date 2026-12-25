"""Focus that follows who speaks, and a lens opening that fits the picture.

A camera names its subject: auto, an object or a part of one, or everything. For auto the whole shot is worked out before
its first frame, one camera view at a time, so a frame looks the same whatever was drawn before it. The first of these
that somebody in the picture fits decides:

    speech      whoever moves their lips. Breaths, and a word or two between the lines of others, change nothing
    action      whoever walks, reaches or turns
    the camera  whoever it favours: near the middle and facing it. The present person keeps the focus in a close call

The result is a list of rests. The lens moves from one to the next in about half a second and is there with the first
words. A view begins and ends with its cut, so no move runs across one.

The opening follows from how much of the scene the picture shows at the subject. So the background gets equally soft in
a close-up and in a wide shot, and a face stays sharp from the nose to the ears.

Whether something stands in front of a person is not checked.

Added 2026-12-25 by qxp1X, unofficial Linux work.
"""
from copy import copy
from dataclasses import dataclass, replace
import math

import numpy as np

from .scene import reached, sample
from .schema import Problem

AUTO, EVERYTHING = "auto", "everything"
PARTS = {"head": "head", "chest": "chest", "left_hand": "left_palm", "right_hand": "right_palm"}  # as in agent frame
# Seconds.
BREATH = .45      # a shorter pause belongs to the speech around it
WORD = .7         # shorter speech between the lines of somebody else is not worth a move
AROUND = 1.       # how close those lines have to be
MOVE = .55        # from one person to the next
LATE = .08        # how far into the first word the lens arrives
REST = 1.         # the least time on one person
PATIENCE = 1.2    # silence before anybody but the last speaker is looked at
AHEAD = .9        # whoever speaks this soon is waited for
TICK = 1/60       # steps in which a shot is decided
LOOK = .25        # steps in which people are looked at. Longer in shots with more than LOOKS of them
LOOKS = 120
# Shares of the picture, and sizes.
SOFT = .016       # width of a blurred point far behind the subject, as a share of the picture height
CRISP = .0016     # the same at the ears and the nose
NEARER = 3.       # how much wider the lens may open for a background close behind the subject
WIDEST = 100000.  # mm
BUSY = .35        # m/s of a head or a hand that count as doing something, for an adult of common height
FAVOUR = .35      # how much better another person has to be placed to be looked at instead
LEAST, MOST = 8, 48  # scene samples for one frame with an open lens
RAYS = 16, 9


def ease(x):
    x = min(1., max(0., x))
    return x*x*x*(x*(6*x-15)+10)


def views(data):
    yield "camera", data["camera"]
    yield from data.get("views", {}).items()


def _path(view):
    return "camera" if view == "camera" else f"views.{view}"


def _keyed(data, view):
    return f"{_path(view)}.focus" in data.get("tracks", {})


def asked(data, subject, gently=False):
    """The scene with this subject in every view. What the scene says about its focus gives way, except keys to auto.

    `gently` leaves a scene alone that says anything about its focus."""
    if gently and any({"focus", "subject"} & {*view} or _keyed(data, name) for name, view in views(data)):
        return data
    def turned(name, view):
        kept = {k: v for k, v in view.items() if k != "focus" or subject == AUTO and _keyed(data, name)}
        return {**kept, "subject": subject}
    out = dict(data, camera=turned("camera", data["camera"]))
    if data.get("views"):
        out["views"] = {name: turned(name, view) for name, view in data["views"].items()}
    if subject != AUTO and data.get("tracks"):
        out["tracks"] = {k: v for k, v in data["tracks"].items() if k not in {f"{_path(name)}.focus" for name, _ in views(data)}}
    return out


def check(data, path="$"):
    """Stop at a name that is not there. The parts of anything but a person are known once it is loaded."""
    for view, camera in views(data):
        subject = camera.get("subject", AUTO)
        if subject in (AUTO, EVERYTHING):
            continue
        name, _, part = subject.partition(".")
        where = f"{path}.{_path(view)}.subject"
        if name not in data["objects"]:
            raise Problem(where, f"There is no {name} to focus on. Choose "+", ".join((AUTO, EVERYTHING, *data["objects"])))
        if part and data["objects"][name]["shape"] == "person" and part not in PARTS:
            raise Problem(where, f"Choose {name} or a part of it: "+", ".join(f"{name}.{p}" for p in PARTS))


@dataclass
class Rest:
    """The lens leaves the subject before at `start` and is on this one from `there` on. No subject means all is sharp."""
    start: float
    there: float
    who: str | None


@dataclass
class Mark:
    """Where a subject is along the view, and how far it reaches to either side of that."""
    depth: float
    reach: float


def _axis(camera):
    eye = np.asarray(camera.eye, float)
    way = np.asarray(camera.target, float)-eye
    return eye, way/np.linalg.norm(way)


def _slope(camera):
    return math.tan(math.radians(camera.fov)/2)


def _person(item):
    joints = getattr(item, "joints", {})
    return "head" in joints and "chest" in joints


def _face(item):
    """The middle of a face and the length from head to chest, which is .22 m for an adult."""
    joints = item.joints
    head = np.asarray(joints["head"], float)
    return (head+joints.get("eyes", head))/2, max(1e-6, float(np.linalg.norm(head-joints["chest"])))


def mark(item, camera, part=""):
    eye, way = _axis(camera)
    if part or _person(item):
        if part in ("", "head") and _person(item):
            point, size = _face(item)
            reach = .4*size
        else:
            point = np.asarray(item.joints[part if part in item.joints else PARTS[part]], float)
            reach = .4*_face(item)[1] if _person(item) else .05*float(np.ptp(reached(item), axis=0).max())
        return Mark(float((point-eye) @ way), reach)
    points = reached(item)
    if not len(points):
        return Mark(float((np.asarray(item.position, float)-eye) @ way), 0)
    depths = (points-eye) @ way
    front, back = float(depths.min()), float(depths.max())
    front = min(max(front, 2*camera.near), back)
    return Mark(front+(back-front)/3, min((back-front)/3, .15*max(back, 0)))


def speech(person):
    """When somebody speaks, from the keys of the mouth: a list of (from, to) with the breaths left in."""
    keys = [(k["at"], k["sound"] != "rest") for k in person.get("speech", ())]
    return _runs(keys)


def _runs(keys):
    runs = []
    for k, (at, on) in enumerate(keys):
        if not on:
            continue
        before = keys[k-1][0] if k else at
        after = keys[k+1][0] if k+1 < len(keys) else at+.2
        # The mouth is on its way before the key, for long keys not longer than it takes to open it.
        start, end = max(before, at-.08), min(after, at+.6)
        if runs and start-runs[-1][1] < BREATH:
            runs[-1][1] = end
        else:
            runs.append([start, end])
    return [tuple(run) for run in runs]


def lines(data):
    """Everybody's speech in order, without the words that are too short to look up for."""
    said = []
    for name, item in data["objects"].items():
        if item["shape"] != "person":
            continue
        mouth = data.get("tracks", {}).get(f"objects.{name}.person.mouth")  # it overrides the speech keys
        runs = _runs([(at, value[0]+value[1] > .12) for at, value in mouth]) if mouth else speech(item.get("person", {}))
        said += [(a, b, name) for a, b in runs]
    def matters(line):
        a, b, name = line
        return b-a >= WORD or not any(other != name and d-c >= WORD and c < b+AROUND and d > a-AROUND for c, d, other in said)
    return sorted(filter(matters, said))


class Seen:
    """The people in one view, looked at every now and then: who is in the picture, who is busy, whom the camera favours."""

    def __init__(self, shot, people, lo, hi, aspect):
        self.lo, self.step = lo, max(LOOK, (hi-lo)/LOOKS)
        count = max(1, math.ceil((hi-lo)/self.step-1e-9)+1)
        self.inside, self.busy, self.favour = ({p: [] for p in people} for _ in range(3))
        shot, before = _only(shot, people), {}
        for k in range(count):
            time = min(hi, lo+k*self.step)
            scene, camera = shot.plain(time)
            eye, _ = _axis(camera)
            matrix = camera.matrix(aspect)
            for name, item in zip(shot.meshes, scene.objects):
                if name not in self.inside:
                    continue
                point, size = _face(item)
                x, y, _, w = matrix[:, :3] @ point+matrix[:, 3]
                # A head on the edge stays until it is well outside.
                edge = 1.06 if self.inside[name] and self.inside[name][-1] else .97
                self.inside[name].append(bool(w > camera.near and max(abs(x), abs(y)) < edge*w))
                ahead = np.asarray(item.joints.get("eyes", item.joints["head"]))-item.joints["head"]
                facing = float(ahead @ (eye-point))/max(1e-9, float(np.linalg.norm(ahead)*np.linalg.norm(eye-point)))
                self.favour[name].append(.35*facing-math.hypot(x/w, .5*y/w) if w > camera.near else -9.)
                limbs = np.array([item.joints[j] for j in ("head", "left_wrist", "right_wrist") if j in item.joints])
                speed = 0.
                if name in before and time > before[name][0]:
                    speed = float(np.linalg.norm(limbs-before[name][1], axis=1).max())/(time-before[name][0])*.22/size
                before[name] = time, limbs
                self.busy[name].append(speed > BUSY)
        for name, busy in self.busy.items():
            if len(busy) > 1:
                busy[0] = busy[1]
            # One look alone is a twitch.
            self.busy[name] = [b and (len(busy) < 3 or any(busy[max(0, k-1):k] + busy[k+1:k+2])) for k, b in enumerate(busy)]

    def at(self, time):
        k = round((time-self.lo)/self.step)
        return lambda table, name: table[name][min(max(k, 0), len(table[name])-1)]


def _only(shot, people):
    """The same shot with nothing but the people and what they hold or stand on, which is quick to pose."""
    data, keep = shot.data, set(people)
    for name in people:
        person = data["objects"][name].get("person", {})
        keep |= {hold["prop"] for hold in person.get("grasp", ())} | ({person["ground"]} if "ground" in person else set())
    light = copy(shot)
    light.data = dict(data, objects={k: v for k, v in data["objects"].items() if k in keep}, lamps={},
                      tracks={k: v for k, v in data.get("tracks", {}).items()
                              if k.split(".")[0] not in ("objects", "lamps") or k.split(".")[1] in keep and k.startswith("objects.")})
    for table in ("meshes", "sculptures", "models", "places", "drops"):
        setattr(light, table, {k: v for k, v in getattr(shot, table).items() if k in keep})
    return light


def rests(said, seen, people, lo, hi):
    """Whom the lens rests on in one view, from `lo` to `hi`."""
    said = [(max(a, lo), min(b, hi), who) for a, b, who in said if a < hi and b > lo]
    out, who, since, quiet, heard = [], None, lo, None, False

    def best(names, look):
        return max(names, key=lambda name: (look(seen.favour, name), -people.index(name)))

    for k in range(math.floor((hi-lo)/TICK+1e-6)+1):
        t = lo+k*TICK
        look = seen.at(t)
        here = [name for name in people if look(seen.inside, name)]
        quiet = quiet if quiet is not None else t
        talking = {name: b for a, b, name in said if a <= t+1e-9 < b and name in here}
        soon = [name for a, b, name in said if t < a <= t+AHEAD and name in here]
        present = who in here
        if talking:
            quiet = None
            wanted = who if who in talking else best(talking, look)
        elif not here:
            wanted = None
        elif soon:
            wanted = who if present else soon[0]
        elif present and t-quiet < PATIENCE:
            wanted = who
        else:
            acting = [name for name in here if look(seen.busy, name)]
            if acting:
                wanted = who if who in acting else best(acting, look)
            else:
                wanted = best(here, look)
                if present and look(seen.favour, wanted)-look(seen.favour, who) < FAVOUR:
                    wanted = who
        if wanted == who and out:
            heard |= who in talking
            continue
        if present and wanted is not None and out:
            # Rest a while, unless somebody speaks up after a rest in silence. By then a short line may not be worth it,
            # and nothing is so close to a cut.
            least = 0 if talking and not heard else REST if len(out) > 1 else REST/2  # a view opens on somebody at rest
            if t-since < least+MOVE or hi-t < WORD or wanted in talking and talking[wanted]-t < WORD and t-since < 2*(REST+MOVE):
                continue
        if not out:
            out.append(Rest(lo, lo, wanted))
        else:
            start = max(t-MOVE+LATE, out[-1].there)
            out.append(Rest(start, max(t+LATE, start+MOVE/2), wanted))
        who, since, heard = wanted, t, wanted in talking
    return out


class Follow:
    """What the lens of one scene does. Made with the scene, and set up for a picture size before it is drawn."""

    def __init__(self, shot):
        self.shot, data = shot, shot.data
        check(data)
        self.notes, self.subjects = [], {}
        for view, camera in views(data):
            if "subject" not in camera:
                continue
            if _keyed(data, view) or "focus" in camera:
                has = "keys" if _keyed(data, view) else "a distance"
                self.notes.append(f"{_path(view)}.focus has {has}, which wins over its subject {camera['subject']}")
            else:
                self.subjects[view] = camera["subject"]
        self.people, self.said = [], []
        if any(subject != EVERYTHING for subject in self.subjects.values()):
            first = dict(zip(shot.meshes, shot.plain(0)[0].objects))
            self.people = [name for name, item in first.items() if _person(item)]
            self.said = lines(data)
            for view, subject in self.subjects.items():
                name, _, part = subject.partition(".")
                joints = getattr(first.get(name), "joints", {})
                if part and part not in joints and PARTS.get(part) not in joints:
                    raise Problem(f"$.{_path(view)}.subject", f"{name} has no part called {part}. "
                                  + ("Here: "+", ".join(list(joints)[:40]) if joints else "Focus on the whole object"))
        if not self.people:  # nobody to follow, so auto changes nothing
            self.subjects = {view: subject for view, subject in self.subjects.items() if subject != AUTO}
        self.window = 0., data["duration"]
        self.set(None)

    def set(self, size=None, *, opening=None, distance=None, window=None):
        """Settle what the picture needs to know. A given opening (mm) or distance (m) wins over what is found here."""
        w, h = size or {"portrait": (9, 16), "square": (1, 1)}.get(self.shot.data.get("aspect"), (16, 9))
        self.aspect, self.opening, self.distance = w/h, opening, distance
        self.window = window or self.window
        self._rests, self._gain = {}, {}
        return self

    def span(self, time):
        """The view at a time, and the part of it that belongs to the film."""
        view, lo, hi = self.shot.interval(time)
        a, b = self.window
        return (view, max(lo, a), min(hi, b)) if lo <= b and hi >= a else (view, lo, hi)

    def plan(self, time):
        view, lo, hi = self.span(time)
        if (view, lo) not in self._rests:
            subject = self.subjects[view]
            if subject == AUTO:
                seen = Seen(self.shot, self.people, lo, hi, self.aspect)
                found = rests(self.said, seen, self.people, lo, hi)
            else:
                found = [Rest(lo, lo, None if subject == EVERYTHING else subject)]
            self._rests[view, lo] = found
        return self._rests[view, lo]

    def state(self, scene, camera, time):
        """Distance in metres, how far the lens is open from 0 to 1, how far the subject reaches, and who has which share."""
        plan = self.plan(time)
        k = max(k for k, rest in enumerate(plan) if k == 0 or rest.start <= time)
        now, before = plan[k], plan[k-1] if k else None
        share = ease((time-now.start)/(now.there-now.start)) if before and now.there > now.start else 1.
        items = dict(zip(self.shot.meshes, scene.objects))
        def find(rest):
            if not rest or rest.who is None:
                return None
            name, _, part = rest.who.partition(".")
            found = mark(items[name], camera, part)
            return found if found.depth > camera.near else None
        new, old = find(now), find(before) if share < 1 else None
        shares = {rest.who: s for rest, s in ((before, 1-share), (now, share)) if rest and rest.who and s > 0}
        if new and old:
            depth = 1/((1-share)/old.depth+share/new.depth)
            return depth, 1., (1-share)*old.reach+share*new.reach, shares
        one = new or old
        if not one:
            return None, 0., 0., {}
        return one.depth, share if new and before else 1-share if old else 1., one.reach, shares

    def gain(self, time):
        """How much wider the lens opens in this view, because of a background that is close behind the subject."""
        view, lo, hi = self.span(time)
        if (view, lo) not in self._gain:
            found = []
            for t in self.moments(lo, hi):
                scene, camera = self.shot.plain(t)
                depth, opened, _, _ = self.state(scene, camera, t)
                if opened:
                    depths = self.behind(scene, camera)
                    far = 1-depth/depths[depths > 1.1*depth]
                    if len(far):
                        found.append(1/float(np.clip(np.median(far), 1/NEARER, 1)))
            self._gain[view, lo] = round(float(np.median(found)), 3) if found else 1.
        return self._gain[view, lo]

    def moments(self, lo, hi):
        """A few times that stand for a view: the middle of its longest rests."""
        plan = self.plan(lo)
        ends = [rest.start for rest in plan[1:]]+[hi]
        spans = sorted(((rest.there, max(rest.there, end)) for rest, end in zip(plan, ends)), key=lambda s: s[0]-s[1])[:4]
        return sorted((a+b)/2 for a, b in spans)

    def behind(self, scene, camera):
        """Depths of what the picture shows, from a grid of rays and the box around each object. The sky is infinite."""
        eye, way = _axis(camera)
        inverse = np.linalg.inv(camera.matrix(self.aspect))
        x, y = np.meshgrid(*((np.arange(n)+.5)/n*2-1 for n in RAYS))
        far = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .5), np.ones(x.size))) @ inverse.T
        rays = far[:, :3]/far[:, 3:]-eye
        rays /= (rays @ way)[:, None]
        nearest = np.full(len(rays), np.inf)
        for item in scene.objects:
            points = item.mesh.positions
            if hasattr(item, "records") or not len(points):
                continue
            try:
                turn = np.linalg.inv(item.transform)
            except np.linalg.LinAlgError:
                continue
            start, aim = turn @ (eye-item.position), rays @ turn.T
            aim = np.where(np.abs(aim) < 1e-12, 1e-12, aim)
            a, b = ((edge-start)/aim for edge in (points.min(axis=0), points.max(axis=0)))
            enter, leave = np.minimum(a, b).max(axis=1), np.maximum(a, b).min(axis=1)
            hit = np.where(enter > camera.near, enter, leave)  # from inside a room its walls are where the ray leaves
            nearest = np.where((leave >= enter) & (hit > camera.near) & (hit < nearest), hit, nearest)
        return nearest

    def lens(self, scene, camera, time):
        """Distance in metres and opening in mm. Both are rounded, so that the same numbers by hand give the same picture."""
        depth, opened, reach, shares = self.state(scene, camera, time)
        if self.distance:
            depth, opened, reach, shares = self.distance, 1., 0., {}
        if not opened:
            return None, 0., {}
        depth = round(min(10000., max(.001, depth)), 5)
        slope = _slope(camera)
        wide = 2*depth*slope*SOFT*self.gain(time)
        if reach:
            wide = min(wide, 2*slope*CRISP*depth*max(depth-reach, .1*depth)/reach)
        return depth, round(min(WIDEST, 1000*wide*opened), 3), shares

    def aim(self, scene, camera, time):
        """Set the lens for one pose of the scene. Returns the camera, whose field of view may breathe with the distance."""
        view = self.shot.interval(time)[0]
        if view not in self.subjects:
            if self.subjects and not self.shot.has_focus and self.opening is None:
                scene.aperture_mm = 0.  # only the views that ask for it are blurred
            return camera
        depth, opening, shares = self.lens(scene, camera, time)
        scene.focus_m = depth
        if self.opening is None:
            scene.aperture_mm = opening
        for who, share in shares.items():
            name, _, part = who.partition(".")
            shape = getattr(dict(zip(self.shot.meshes, scene.objects))[name], "joints", {})
            scene.in_focus = {**getattr(scene, "in_focus", {}),
                              name: dict(part=part or ("head" if "head" in shape else "whole"), share=round(share, 3), subject=self.subjects[view],
                                         opening_mm=opening if self.opening is None else self.opening)}
        return self.breathe(camera, view, depth, time) if depth else camera

    def breathe(self, camera, view, depth, time):
        """The scene took the distance to the target for this."""
        data = self.shot.data
        keys = data.get("tracks", {}).get(f"{_path(view)}.breathing")
        amount = sample(keys, time, data.get("ease") == "smooth") if keys else dict(views(data))[view].get("breathing", 0)
        if not amount:
            return camera
        zoom = lambda distance: 1+amount/max(.5, distance)
        away = float(np.linalg.norm(np.subtract(camera.eye, camera.target)))
        return replace(camera, fov=math.degrees(2*math.atan(_slope(camera)*zoom(away)/zoom(depth))))

    def prepare(self, options, size, *, aperture=None, focus=None, counted=False, window=None):
        """Fill in the opening and the scene samples that a whole shot needs. `counted` keeps the user's number of them."""
        self.set(size, opening=aperture, distance=focus, window=window)
        self.found = None
        if not self.subjects:
            return options
        a, b = self.window
        spots, t = [], a
        while t <= b:
            view, lo, hi = self.span(t)
            if view in self.subjects:
                spots += [(moment, view) for moment in self.moments(lo, hi)]
            t = math.nextafter(hi, math.inf)
            if hi >= b:
                break
        openings, blurs = [], []
        for t, view in spots:
            scene, camera = self.shot.plain(t)
            depth, opening, _ = self.lens(scene, camera, t)
            opening = opening if aperture is None else aperture
            openings.append(opening)
            if opening and depth:
                blur = opening/1000*np.abs(1/depth-1/self.behind(scene, camera))/(2*_slope(camera))*size[1]
                blurs.append(float(np.percentile(blur, 90)))
        largest, need = max(openings, default=0.), None
        if aperture is not None or largest or self.shot.has_focus:
            options["aperture"] = aperture if aperture is not None else 6 if self.shot.has_focus else min(150., largest)
        if options.get("aperture"):
            need = min(MOST, max(LEAST, 2*math.ceil(.625*max(blurs, default=0))))  # a sample for .8 pixels of the widest edge
            if not counted:
                options["subframes"] = max(options.get("subframes", 0), need)
        self.found = dict(opening_mm=[min(openings, default=0.), largest], needed=need, counted=counted)
        return options

    def report(self, preset=None, used=None):
        """For the plan and the receipt."""
        words = {}
        if self.subjects:
            words["subject"] = next(iter(self.subjects.values())) if len({*self.subjects.values()}) == 1 else dict(self.subjects)
        if self.subjects and self.found:
            words["opening_mm"] = self.found["opening_mm"]
            need = self.found["needed"]
            if need and used and self.found["counted"]:
                words["subframes"] = f"{used} as asked"+(f". Soft edges may show copies of themselves below {need}" if used < need else "")
            elif need and used and used > preset:
                words["subframes"] = f"{used} instead of {preset}, so that soft edges look smooth. This takes about {used/preset:.2g} times as long"
            if self.distance:
                words["focus"] = f"{self.distance:g} m as asked"
            else:
                words["rests"] = [dict(at=round(rest.there, 3), on=rest.who or EVERYTHING) for _, plan in sorted(self._rests.items(), key=lambda p: p[0][1]) for rest in plan][:64]
        if self.notes:
            words["note"] = ". ".join(self.notes)
        elif not self.subjects:
            words["note"] = "Nobody to follow in this scene, so auto changes nothing"
        return words
