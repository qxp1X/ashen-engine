"""Small, trusted Python shot interface. Only the local CLI loads scripts."""
import ast
from contextlib import contextmanager, redirect_stdout, suppress
from copy import deepcopy
from functools import lru_cache, partial, partialmethod
from hashlib import sha256
from inspect import signature
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np

from ashen_core import Mesh, Scene, Sun, triangles
from .act import ALONE, Shown
from .later import Later, Posed, finish
from .hand import Door, among, laid_out, part_of, unknown
from . import live
from .scene import Shot, Surface, bulb, illuminate, outdoors, world, glow, whole_view, one_piece
from .world import geometry, settle, Sparks
from . import dynamics
from .crew import each
from .sculpt import rotate, triangle_count
from .swarm import Swarm
from .view import Camera

OWN = {"land":"land","measured":"measured","plant":"plant", "crowd":"crowd", "person": "person", "figure": "bring", "sculpture": "sculpt", "model": "model", "place": "place", "text": "text", "picture": "picture", "city": "city", "building":"building", "car":"car"}      # shapes with a call of their own
CORE = Path(__file__).resolve().parents[1] / "metal/Core.metal"
LOOKS = 24                                   # moments of a shot that are looked at for a name in its HAND


@lru_cache(maxsize=24)
def primitive(shape, seed, count, tube):
    from .schema import SHAPES, Problem
    own = [k for k in SHAPES if k not in OWN or k == "city"]        # the small tile of towers is a shape too
    if shape not in own:
        from .ask import nearest, recipe
        near = nearest(str(shape))
        hint = "Try "+recipe(near)["example"] if near else "Choose "+", ".join(own)
        raise Problem("shape", f"s.add takes no shape called {shape}. "+hint)
    item = dict(shape=shape, seed=seed, tube=tube)
    if count is not None:
        item["count"] = count
    return settle(geometry(item))


class Placed(Posed):
    """An object of a shot. It says so when a setting has another name, instead of taking it in silence."""
    called = {"shadow": "casts_shadow", "pos": "position", "rot": "transform", "rotation": "transform", "scale": "transform",
              **dict.fromkeys(("color", "emission", "roughness", "metallic", "tag", "reflection", "grain"), "material")}

    def __setattr__(self, name, value):
        if name in self.called:
            instead = self.called[name]
            raise AttributeError(f"Give {name} to s.add, or set {instead}"+(" with dataclasses.replace(o.material, ...)" if instead == "material" else ", a 3x3 matrix," if instead == "transform" else ""))
        super().__setattr__(name, value)


def called(how):
    """What a thing is called that was given no name: a word, or a function of the stage and the arguments. See hand.py."""
    def mark(method):
        method.called = how
        return method
    return mark


class Felt(BaseException):
    """Ends a look at a shot that only asks what wind a figure feels."""


class Stage:
    def __init__(self, t, duration):
        self.t = t
        self.duration = duration
        self.u = t / duration
        self.scene = Scene(surface_time=t)
        self.scene.actions = {}
        self.sky, self.climate, self.local = {}, None, {}
        self.town = self.foretold = None                # the hour a town was built for, and the sky of the whole shot where that came later
        self.unsaid = None                              # what only a hand has said about the sky
        self.first_sun = self.scene.sun = Sun()
        self.meshes = {}
        self.covers = []
        self.unaimed = []                               # animals named before the camera
        self.bare = []                                  # buildings whose signs are not up yet
        self.ahead = None                               # makes all the buildings the shot has yet to name, too
        self.counted = True                             # whether anybody asks for the names of what is here
        self._seats = 0                                 # how many things so far are cut for the lens
        self.aimed = None                               # the camera the first town or crowd was cut for
        self.recording = False
        self.past = lambda name: ALONE                  # where somebody of this name is found at other moments. None: nobody looks at clothes
        self.airs = self.sought = None                  # what tells the wind a figure of some name feels at any time, and the one a look at the shot is for
        self.sharp = None                               # who the camera keeps sharp, by name
        self.camera((0, -6, 2))
        self.opening = self.view

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        from .ask import missing
        raise AttributeError(missing(name))

    def unnamed(self, kind="item"):
        """The name of a thing that was given none, by how many are here before it, the signs of a building among them.
        Where nobody counts it is one that no shot gives or asks for."""
        if not self.counted: return f"{kind} without a name {len(self.meshes)}"
        self.hang()
        return f"{kind}{len(self.meshes)}"

    def _seat(self, name):
        """What the lens of a thing goes by. It is the same whether or not anything hangs on a building yet."""
        self._seats += 1
        return name or self._seats

    def camera(self, eye, target=(0, 0, 0), fov=45, near=.08, far=250, *, focus=None, roll=0):
        """Look from eye to target in metres, Z up. Vertical fov in degrees. `focus` keeps something sharp while the rest falls soft: what s.add, s.bring or s.person returned, a name
        such as "hero" or "hero.left_hand", "auto" for the target, a point, or metres. A name also tells inspect who matters. False keeps everything sharp.
        `roll` leans the camera in degrees, to the right above zero, as in a right turn."""
        self.flight = None
        if focus is False: focus = None
        self.sharp = focus if isinstance(focus, str) else None
        self.scene.focus_m, self.scene.aperture_mm = None if self.sharp else focus, 0
        if focus is None or self.sharp:
            pass
        elif not isinstance(focus, (int, float)):
            from .focus import keen
            if isinstance(focus, dict): focus = next(iter(focus.values()), None)
            point = keen(getattr(focus, "joints", None) or {}, np.asarray(eye, float)) if hasattr(focus, "position") else focus
            point = np.asarray(focus.position, float) if point is None and focus is not None else point
            if np.shape(point) != (3,):
                raise ValueError('Focus on what s.add, s.bring or s.person returned, on a name such as "hero.left_hand", on a point (x, y, z) or give metres')
            ahead = np.subtract(target, eye)/np.linalg.norm(np.subtract(target, eye))
            self.scene.focus_m = max(.02, float((point-np.asarray(eye, float)) @ ahead))
        elif not .001<=focus<=10000:
            raise ValueError("Choose a positive focus distance in metres")
        self.view = Camera(tuple(eye), tuple(target), fov, near, far, roll)
        if self.scene.focus_m:
            from .focus import opened
            self.scene.aperture_mm = opened(self.view, self.scene.focus_m)

    @called("camera")
    def fly(self, eye, to, subject, *, via=(), at=None, clearance=None, bank=1, fov=45, focus=None):
        """Fly from `eye` to the point `to`, keeping a name like "hero.head" or a point in view. Pass through the points in
        via at steady speed or give their seconds in at. Clearance in metres grows with speed unless set.
        Bank into turns, or use bank=0 to stay level. The camera finds a way along streets or over roofs once per cut.
        The camera dodges arriving parts and fragments. Use focus="auto" for the target or a name for a single part.
        If a place is blocked, copy the suggested coordinates. Inspect gives min_clearance_m for the flight."""
        self.camera(eye, fov=fov)
        self.flight = dict(eye=eye, to=to, subject=subject, via=via, at=at, clearance=clearance, bank=bank), focus

    def focused(self):
        """Set the lens on a name, once everything stands."""
        if not self.sharp: return
        from .focus import lacks, part, point
        from .scene import Several, bounds
        from .schema import Problem
        words, near = self.sharp.split("."), None
        view = self.view
        if self.sharp=="auto" and "auto" not in self.meshes:
            return self.camera(view.eye,view.target,view.fov,view.near,view.far,roll=view.roll,focus=view.target)
        for n in range(1, len(words)+1):
            name, detail = ".".join(words[:n]), ".".join(words[n:])
            mine = [o for k,o in zip(self.meshes,self.scene.objects) if k==name or k.startswith(name+".")]
            one = mine[0] if mine else None
            joints = getattr(one, "joints", None) or {}
            if one is not None and (not detail or part(joints, detail)):
                if not detail and not joints and (len(mine)>1 or hasattr(one,"records") or hasattr(one,"whole")):
                    if not any(getattr(o,"count",1) for o in mine): return
                    one = np.mean(bounds(Several(mine)),0)
                self.scene.focused_on = self.sharp
                return self.camera(view.eye, view.target, view.fov, view.near, view.far, roll=getattr(view, "roll", 0), focus=point(joints, detail) if detail else one)
            near = (name, joints, detail) if one is not None else near
        raise Problem("s.camera.focus", lacks(*near) if near else f"Nothing here is called {self.sharp}. Give what it looks at a name, as in s.person(name=\"hero\"). There is "+", ".join(dict.fromkeys(k.split(".")[0] for k in self.meshes)))

    @called("camera")
    def orbit(self, radius, azimuth, elevation=15, target=(0, 0, 0), fov=45):
        """Look at target from radius metres away, with everything sharp. Azimuth starts at +X and turns toward +Y. Elevation rises from horizontal. All angles in degrees."""
        self.camera(Camera.orbit(target, radius, azimuth, elevation, fov).eye, target, fov)

    def light(self, direction=None, power=None, color=None, ambient=None, fog=None, horizon=None, zenith=None,
              clouds=None, stars=None, wind=None, area_position=(0,0,0), area_radius=0, air=0, softness=None,
              *, time=None, sun=None, real=False, haze=None, like=None, bodies=None, layers=None, ground=None,
              aurora=None, water=None, exposure=None, panels=None):
        """Try time=17.5 for late sun, sun=(135,12) for azimuth from +X toward +Y and height in degrees, or real=True with direction.
        Start with s.light("storm") or like="moonlit". Change bodies=[dict(sun=(85,16),radius=8,ring=2,power=.1)].
        Each body casts a shadow in Film on a ray tracing Mac. With time, movies gather looks up to four frames each way.
        Add layers=[dict(level=0,height=2,density=.04)], water=10, ground or aurora in linear RGB. See describe sky.
        Sunrise at 6, noon at 12, sunset at 18. Higher peaks see it longer. See about 70 km by day, 200 with haze=0 or 5 with haze=1.
        Try clouds=.4, clouds="cirrus" or clouds=dict(like="cumulus",base=350). See describe cloud.
        On Linux give shiny things something to mirror: panels=[dict(toward=(-1,-2,1),size=(40,30),power=6)].
        Exposure adapts. Lock with exposure=0 or try exposure="keep it dark". Explicit power, linear color, ambient, fog and sky colors win.
        Wind is XY m/s. Air shows beams, about 1 in a hazy room. Softness is the sun radius in degrees."""
        if not 0 <= air <= 50 or softness is not None and not 0 <= softness <= 20:
            raise ValueError("Use air from 0 to 50 and softness from 0 to 20 degrees")
        if isinstance(direction,str): like,direction = direction,None
        light = dict(ambient=ambient,fog=fog,horizon=horizon,zenith=zenith,stars=stars,wind=wind,
                     area_position=area_position,area_radius=area_radius,air=air,time=time,sun=sun,real=real,
                     haze=haze,clouds=clouds,direction=direction,color=color,power=power,exposure=exposure,
                     like=like,bodies=bodies,layers=layers,ground=ground,aurora=aurora,water=water,softness=softness,panels=panels)
        light = {k:v for k,v in light.items() if v is not None}
        for k in ("color","ground","aurora"):                            # written like any other color
            if isinstance(light.get(k),str): light[k] = Surface(light[k]).linear_rgb()
        for k in ("horizon","zenith"):
            if isinstance(light.get(k),str): light[k] = tuple(int(light[k].lstrip("#")[i:i+2],16)/255 for i in (0,2,4))
        from .schema import LIGHT, validate
        for key in ("bodies","layers","ground","aurora","water","exposure","clouds","panels"):
            if key in light: validate(light[key],LIGHT[key],"s.light."+key)
        self.sky = light
        self._resolve()
        if hasattr(self.meshes,"record"):
            self.meshes.record(None)

    @called(lambda s,a: f"lamp{len(getattr(s.scene,'lamps',()))}")
    def lamp(self, pos, color="#ffd2a0", power=1, radius=.03, to=None, aim=None, spread=60, air=1, show=False):
        """Light the scene from a glowing ball, or from a tube that ends at `to`.
        Try radius=.05 for a sharp shadow or .2 for a soft pool. In Metal Film use samples=4 for fine edges.
        For more than 64 lamps add daylight.

        `aim` is a place to point a spotlight at and `spread` how wide it opens, in degrees.
        `show` adds the bulb or tube itself. `air` is how much this lamp shows in dusty air."""
        ends = np.array([pos, pos if to is None else to], float)
        if ends.shape != (2, 3) or not np.isfinite(ends).all() or not 0 < radius <= 10 or not 0 <= power <= 1e6:
            raise ValueError("A lamp needs finite positions, a radius up to 10 metres and a positive power")
        if aim is not None and (np.shape(aim) != (3,) or not np.isfinite(np.asarray(aim, float)).all() or not 1 <= spread <= 175):
            raise ValueError("Aim a lamp at a point (x, y, z) and open it from 1 to 175 degrees")
        if not 0 <= air <= 100:
            raise ValueError("Use air from 0 to 100 for a lamp")
        if not hasattr(self.scene,"lamps"): self.scene.lamps = []
        lamps = self.scene.lamps
        lamps.append(glow(ends[0], color, power, radius, ends[1], aim, spread, air))
        if show:
            mesh, look, at, turn = bulb(ends[0], color, power, radius, ends[1])
            one = self.add(mesh, color, at, name=f"lamp{len(lamps)-1}", emission=look.emission, shadow=False, traced=False)
            one.transform = turn

    def _pieces(self, name, start, build, breaks):
        if build is not None or breaks is not None:
            from .pieces import times
            if any(parts.start>=start for parts,_ in self.scene.actions.values()):
                raise ValueError("The outer group builds or breaks everything inside, so leave build and breaks off its parts")
            schedule = times(build,breaks,name)
            self.scene.actions[name] = (range(start,len(self.scene.objects)),schedule)
            if self.recording and self.drops and schedule[2] is not None:
                for key in self.drops.keys() & list(self.meshes)[start:]:
                    self.drops[key].fracture(schedule[2])

    @contextmanager
    def group(self, *, build=None, breaks=None):
        """Build or break everything added inside the block together. Takes the same seconds or settings as s.add."""
        if self.counted: self.hang()                                   # the signs of a building before it are no part of it
        start = len(self.scene.objects)
        yield
        if start<len(self.scene.objects):
            self._pieces(f"group {start}",start,build,breaks)

    def add(self, shape, color="#ffffff", pos=(0, 0, 0), scale=1, rot=(0, 0, 0),
            *, name=None, made=None, top=None, wear=0, tag=0, emission=0, roughness=.55, metallic=0, grain=0,
            reflection=0, shadow=True, seed=0, count=None, tube=.035,
            transmission=0, thickness=0, brush=0, splashes=None, traced=True, light=False, drop=None, build=None, breaks=None, sites=None, drinks=None):
        """Place a shape or a Core mesh. Scale by one number or XYZ, rotate in XYZ degrees. Returns the instance.
        A box or cylinder stands on pos and scale is its full size in metres. A sphere or ring is centred at pos and scale is its radius.
        A solid that stays in its place clears the plants of the land under it.
        With daylight in Metal Film, emission=4 lights nearby surfaces in the solid’s color.
        Try made="copper", made={"like":"granite","wish":"darker and polished"} or made={"piece":"photo.jpg","across":1.2}.
        Set crystal in metres. Use stain, patina, peel, frost and moss from 0 to 1. Try wish="less rough, more moss".
        Color tints it. Try top="snow", wear=.3. See describe made granite for its whole row.
        In rain a solid sheds its water. Give drinks=0 to a flat roof with no drain and pools stand on it.
        Give sites=dict(hold=[0,0,.08],kg=3) to guide a deed in local units. A name keeps it in focus. When something replaces it, give that a different name.
        To drop a prop, first add s.floor(), then give drop={"support":"floor"} and a fixed starting pos above it.
        On solids, build=2 lands the last piece at 2 seconds. Or give {"from":0, "to":2, "beat":120} in beats per minute,
        or {"cues":[.5, 1, 2]}. breaks=3 breaks it at 3 seconds, or give {"at":3, "hit":(0, 0, 1)} with the hit in world
        metres. These work on text, swarms, groups and closed models too."""
        if isinstance(shape, str):
            from .ask import LIKE
            if LIKE.get(shape) in dynamics.SHAPES+dynamics.RIGID: shape = LIKE[shape]        # a cube is a box
        if not isinstance(color,str):                        # numbers in the color's place are where it stands
            color,pos,scale = "#ffffff",color,pos if np.any(pos) else scale
        key = name or self.unnamed()
        if key in self.meshes:
            raise ValueError(f"Duplicate object name {key}")
        if splashes is not None:
            item = dict(shape=shape,seed=seed,splashes=splashes)
            if count is not None:
                item["count"] = count
            mesh = dynamics.geometry(item)
        else:
            mesh = shape if isinstance(shape, Mesh) else primitive(shape, seed, count, tube)
        if isinstance(shape,str) and shape in dynamics.SHAPES:
            mesh = dynamics.animate(mesh,dict(shape=shape,scale=scale),self.t,getattr(self.scene,"wind",(0,0)))
        if isinstance(mesh, Sparks):
            mesh = mesh.at(self.t)
        if drop is not None:
            from .schema import OBJECT, Problem, validate
            validate(drop, OBJECT["drop"], "drop")
            if drop.get("at",0) >= self.duration:
                raise Problem("drop.at", "Release before the end of the shot")
            support = dict(zip(self.meshes, self.scene.objects)).get(drop["support"])
            if not isinstance(shape, str) or shape not in dynamics.RIGID:
                raise Problem("drop", "Drop a "+", ".join(dynamics.RIGID))
            if not hasattr(support, "top_box"):
                raise Problem("drop.support", 'First add s.floor() or a named, level box')
            item = dict(shape=shape, position=pos, rotation=rot, scale=scale, drop=drop)
            path = dynamics.Drop(item, mesh, support.top_box, until=self.duration)
            pos = path.state(self.t)[0]
            if self.recording:
                self.data["objects"][key] = item
                self.drops[key] = path
        mat = Surface(color, roughness, metallic, grain, reflection, emission, tag,transmission,brush,thickness,made,top,wear,drinks)
        self.meshes[key] = mesh
        if shape in ("box","sphere","cylinder","ring"): mat = one_piece(mat, mesh, scale)
        instance = self.scene.add(mesh, mat, pos, rot, scale, shadow)
        instance.__class__ = Placed
        instance.moving = drop is not None or isinstance(shape,str) and (shape in dynamics.SHAPES[1:] or shape=="sparks")
        instance.traced, instance.light = traced and not light, light
        if light:
            instance.casts_shadow = False
        if sites is not None:
            from .schema import SITES, validate
            validate(sites,SITES,"sites")
            instance.sites = sites
        instance.known_as = name
        if hasattr(mesh, "smoke"):
            instance.casts_shadow = instance.traced = False
        if isinstance(shape, str):
            instance.studio_primitive = (shape, tube)
            if shape == "box" and name and drop is None and not any(rot):
                instance.top_box = dict(position=instance.position, scale=instance.transform.diagonal())
            if self.recording and shape == "terrain":
                self.data["objects"][key] = dict(shape=shape, position=pos, scale=scale, rotation=rot)
        self._pieces(key,len(self.scene.objects)-1,build,breaks)
        return instance

    sphere = partialmethod(add, "sphere")
    box = partialmethod(add, "box")
    cylinder = partialmethod(add, "cylinder")
    ring = partialmethod(add, "ring")

    def land(self, kind="alps", *, name="land", **fields):
        """Raise a range. Try hills, plain, valley, desert, canyon, island, alps, coast, brook or falls. Describe one for its row.
        Try {"like":"alps","snow":950} or scale=3600, relief=1800, angle=30 in metres and degrees.
        The survey reaches out from center=[0,0] in metres. Detail sets its fineness for every view.
        Your forms=[dict(at=[0,3500],height=1700,radius=2500)] join the row's own, such as the valley of alps. Give a form at or a path of XY points.
        forms=[] clears the row's and forms={"only":[...]} uses yours alone. The same goes for underfoot and for pieces of ground.
        Bend roughens the sides and defaults to zero.
        height adds to the ground. level=12 brings it to 12 m instead, for a shelf, a pass or a bed.
        A lake is a form with level=-4, water=-.6: its bed and its surface, both heights in metres.
        Profile pairs give distance in radii and how much of the form is there, 1 all of it and 0 none.
        Try made="sandstone", step=50 for ledges, spacing=140 for dunes, sea=14 for water or rivers=1250 for streams.
        In a form cut a brook with height=-.6, water=-.15 in metres from the old slope. A sudden drop makes a waterfall.
        Set base in metres for a solid. A form with below=True raises its underside. Describe arch.
        For a path use trail=dict(points=[[0,-5],[1,4]],width=1). Give underfoot plants or dict(plant="grass",density=12).
        Give route as XYZ points to choose where to plant along a move.
        Solids that stay in their place clear the plants under them.
        Give fn(x,y) on arrays or picture for height. Ask land.at(x,y) for height, top (the water where there is any), slope, normal, soil, dampness and flow."""
        from .land import land
        if (not self.sky or self.sky is self.unsaid) and not self.climate: self.light(**{"time":10,**self.sky})
        made = fields.pop("made",None)
        mesh = land(kind,**fields)
        if self.view is self.opening and not self.scene.objects:
            self.camera(*mesh.outlook)
            self.outlook = self.view
        self.add(mesh,name=name,made=made or mesh.made,roughness=.7)
        if mesh.sea is not None: self.scene.reflection_z = mesh.sea
        for one in mesh.falls: self.volume("falls",**one)
        return mesh

    def plant(self, kind="oak", pos=(0,0,0), *, height=None, trunk=None, branching=None, spread=None, droop=None,
              leaf=None, leaf_size=None, whorl=None, divergence=None, color=None, glow=0, age=1, seed=0, season=None, made=None, name=None, **look):
        """Grow a named plant or solid. Describe fir to copy its row. Try {"like":"fir","height":5}
        or {"levels":[{},{"angle":55,"organ":"leaf","sprays":9}]}. Height in metres. Trunk, spread,
        droop and leaf_size in heights. Branching counts limbs. Draw a leaf with outline pairs of
        [along,half width] or use lobed, round, heart, blade, needle or none. Made paints bark or stone.
        Change seed for another individual, age from 0 to 1 to grow it, season from 0 to 1 through hex colors.
        Set whorl and divergence on a row or level. Try whorl=2 for opposite leaves or whorl=1, divergence=180 for two rows.
        Sprays count buds, heads is the share of grass with seed heads. Try flare=1, loss=.1 or hang=.3.
        For a clear trunk try avenue. On a level use crown=True to count length from the lowest branch, blade=.28 for short needles.
        Try {"height":.6,"spread":1.3,"body":{"fractures":9,"wear":.4}} for a broken stone. Wear rounds it from 0 to 1.
        Use s.light(wind=(2,1)) to stir the branches, leaves and shadows.
        Takes scale, rot, tag and shadow like s.add."""
        from .grow import planted
        mesh = planted(kind,height=height,trunk=trunk,branching=branching,spread=spread,droop=droop,leaf=leaf,
                     leaf_size=leaf_size,whorl=whorl,divergence=divergence,color=color,seed=seed,age=age,season=season,made=made)
        return self.add(mesh,pos=pos,name=name,emission=glow,**look)

    def world(self, value=None, **fields):
        """Set one time and place before building. Try "a rainy night in November" or {"like":"storm","years":-40}.
        Set hour, day, latitude, longitude, sky, wind, temperature (C), rain, since (dry hours), wet, snow, people or your own fields.
        Give numbers, keys [[0,12],[3,18]] or functions of seconds. Read s.world()["wind"]. Describe world storm for the row."""
        if value is not None or fields:
            self.climate = {**(dict(like=value) if isinstance(value,str) else value or {}),**fields}
            if hasattr(self.meshes,"record"): self.meshes.record(None)
            return self._resolve()
        return self.scene.world if hasattr(self.scene,"world") else world(None)
    world.reads = True                                  # called with nothing it only tells

    def _resolve(self):
        self.scene.outdoors = self.climate is not None
        if self.town is not None and self.climate is None: self.sky = outdoors(self.sky)
        state = world(self.climate,self.sky,t=self.t,local=self.local)
        illuminate(self.scene,self.sky,state)
        return state

    def season(self, value=None):
        """Set the year and weather for plants and soil. Try autumn or {"like":"spring","wet":1}.
        Read s.season() for bud, turn, fall, snow and wet, each from 0 to 1."""
        from .grow import season
        if value is not None:
            change = season(value)
            self.local.update(change if isinstance(value,str) or "like" in value else value)
            self._resolve()
        return getattr(self.scene,"season",season("summer"))
    season.reads = True

    def ground(self, kind="forest floor", *, on=None, detail=None, size=120, seed=None, name="floor"):
        """Lay ground on a named solid or a new floor. Describe shore to copy its row. Layers go from below up.
        Each takes made, relief and pieces like {"plant":"fern","density":2,"shore":[0.1,0.6]}. Density is per square metre. Shore is metres above s.water().
        Pieces join the row's own. pieces=[] leaves bare soil and pieces={"only":[...]} uses yours alone.
        Try farmland after s.city(town="hill") or {"fields":60,"crops":["#997938","#647432"]}.
        Fields and furrow are metres. Pieces take plot and wild ranges in 0 to 1, edge in metres and rows=True for furrows.
        Try scree for broken stone. A path with points in XY and width in metres wears a trail. Raise detail for finer relief and more distant pieces."""
        from .grow import row,GROUNDS
        spec = row(kind,GROUNDS)
        if detail is not None: spec["detail"] = detail
        if seed is not None: spec["seed"] = seed
        if on is None and "fields" in spec:
            on = next((k for k,m in self.meshes.items() if hasattr(m,"country")),None)
        if on is None:
            self.floor(size=size,name=name)
        self.covers.append(([],dict(on=on or name,ground=spec,floor=on is None)))

    def cover(self, thing, *, on=None, count=500, slope=(0,60), height=(-1e9,1e9), clumps=.25, near=(), away=(),
              size=(.8,1.25), seed=0, lean=0):
        """Try s.cover("meadow") for a new floor or add on="land" to lay it on a solid.
        Scatter a placed thing, group of parts or named object on a named surface. Count tries that many sites.
        Plants mix eight forms. Trees favour gullies and thin out high on a mountain. Set shelter=False in the row to stop this.
        Slope is degrees from level, height world Z metres, size a scale range. Lean 0 stands upright, 1 follows
        the slope. Clumps 0 to 1 leaves larger clearings. Near and away take names or a dict of names to metres."""
        from .schema import COVER,validate
        self.hang()
        things = list(thing.values()) if isinstance(thing,dict) else list(thing) if isinstance(thing,(list,tuple)) else [thing]
        keys = [k for k,o in zip(self.meshes,self.scene.objects) if any(o is x or isinstance(x,str) and (k==x or k.startswith(x+".")) for x in things)]
        if not keys: return self.ground(thing,on=on,seed=seed)
        if on is None: raise ValueError("Name the ground for the copies, such as on='land'")
        opts = dict(on=on,count=count,slope=list(slope),height=list(height),clumps=clumps,size=list(size),seed=seed,lean=lean)
        for k,q in (("near",near),("away",away)):
            if q: opts[k] = list(q) if isinstance(q,tuple) else q
        validate(opts,COVER,"s.cover")
        self.covers.append((keys,opts))

    def swarm(self, shape, positions, rotation=None, scale=1, color="#ffffff", *, name=None,
              seed=0, count=None, tube=.035, build=None, breaks=None, **material):
        """Draw one static mesh at N XYZ positions in metres. Use N×3×3 rotations (studio.swarm.turns takes radians),
        scalar or XYZ scales, hex or N×3 linear RGB. Color and emission can vary per copy. Pass made="bark" as in s.add.
        `data` hands up to four numbers of your own for each copy to the hooks, as data.x to data.w, and lights nothing.
        When copies come and go, `ids` with a whole number for each tells which is which, and keeps fast motion fast."""
        key = name or self.unnamed()
        if key in self.meshes:
            raise ValueError(f"Duplicate object name {key}")
        mesh = shape if isinstance(shape, Mesh) else primitive(shape, seed, count, tube)
        crowd = Swarm(mesh, positions, rotation, scale, color, **material)
        if isinstance(shape, str) and shape in ("sphere", "ring", "box", "cylinder"):
            crowd.studio_primitive = (shape, tube)
        self.meshes[key] = mesh
        crowd.known_as,crowd.moving = name,False
        self.scene.objects.append(crowd)
        self._pieces(key,len(self.scene.objects)-1,build,breaks)
        return crowd

    def mesh(self, vertices, faces, *args, **kwargs):
        """Triangles from XYZ vertices in metres and zero-based index triples, front counterclockwise. Then the arguments of s.add after shape."""
        return self.add(triangles(vertices, faces), *args, **kwargs)

    # What is printed for it says each of those arguments, as s.add has them.
    mesh.__signature__ = signature(add).replace(parameters=[*list(signature(mesh).parameters.values())[:3], *list(signature(add).parameters.values())[2:]])

    def _wares(self):
        """What a shop could sell or a wall carry: every object so far with its colour."""
        return tuple((k,m,o.material.color) for (k,m),o in zip(self.meshes.items(),self.scene.objects))

    def fresh(self, thing, parts=None):
        """What is brought in has the name it was made under, unless one of these parts, or any, has that already. The second is robot-2."""
        name = plain = re.sub(r"[^\w-]+", "-", Path(thing).stem) if isinstance(thing, (str, Path)) else "sculpture"
        k = 1
        while any(f"{name}.{part}" in self.meshes for part in parts) if parts else any(key.startswith(name+".") for key in self.meshes):
            k += 1; name = f"{plain}-{k}"
        return name

    def measured(self,goal=None,physique="athlete",*,color="#355064",skin="#b67953",pos=(0,0,0),heading=0,name=None,ground=None):
        """A dressed actor with measured joints. Try wave, folded or a row like dict(hand_l=[.35,-.4,1.3]).
        Give a list of rows with at in seconds. Point a bent knee with knee_l=[1,-1,0].
        See describe goal and describe body. Ground takes x,y in local metres."""
        from .person import later, measured
        mesh = later(self.past(name or self.unnamed()),(measured,None,self.t,physique,goal,color,skin,ground,getattr(self.scene,"wind",(0,0))))
        one = self.add(mesh,pos=pos,rot=(0,0,heading),name=name)
        one.joints = {k:one.transform@v+one.position for k,v in mesh.joints.items()}
        return one

    def person(self, pos=(0,0,0), *, color="#286776", heading=0, name=None,
               seed=0, shadow=True, tag=0, **settings):
        """Dress one measured person. 1.75 m tall, feet at pos, facing -Y. Heading 90 faces +X. Walk and run travel unless in_place=True.
        Try do=["walk to the stool","sit","drink from the cup","stand up","wave"] after adding the named props.
        Try who=dict(age=60), wear="raincoat", pose=dict(head=[0,0,20]). See describe body, describe person.wear and describe verb drink.
        For animals give rig="dog", rig=dict(like="dog",kg=26) or your own segments. Try describe rig dog and do=["trot"].
        Write a deed with beats at seconds, hand_l and foot_r in world metres, feel for the face and thing for a named prop.
        Give head=45 or head=dict(like=45,wish=dict(jaw=1.5)) to use a measured head with the same speech keys."""
        from .person import acting, built, later, rig, tall
        from .schema import PERSON, SEED, validate, check_performance, Problem
        settings = {k: v.item() if isinstance(v, np.generic) else v for k,v in settings.items()}
        for key in ("gaze", "mouth", "left_wrist", "right_wrist", "left_fingers", "right_fingers",
                    "left_palm", "right_palm"):
            if isinstance(settings.get(key), (tuple, np.ndarray)):
                settings[key] = np.asarray(settings[key], float).tolist()
        if getattr(self.scene,"world",{}).get("temperature",20)<9: settings.setdefault("coat",.92)
        validate(settings, PERSON, "person")
        check_performance(settings,self.duration,"person")
        validate(seed, SEED, "seed")
        if "do" in settings or "rig" in settings:
            from .act import acted
            from .lens import hold
            key,held = ("actor",self._seat(name)),getattr(self,"lenses",{})
            seen = np.subtract(self.view.eye,pos),self.view.fov,getattr(self,"pixels",1080)
            # An animal's coat is as fine as the lens sees it. Named before the camera, it waits to be built again.
            if "rig" in settings and self.view is self.opening and key not in held:
                self.unaimed.append((key,pos))
                lens = seen[0],seen[2],seen[1]
            else: lens = hold(held,key,*seen)
            mesh = acted(self.past(name or self.unnamed()),self.t,settings,seed,color,pos,heading,dict(zip(self.meshes,self.scene.objects)),lens,getattr(self.scene,"wind",(0,0)))
            one = self.add(mesh,name=name,shadow=shadow,tag=tag)
            one.known = acting
            return one
        holds = {}
        if settings.get("grasp"):
            from .schema import check_grasps
            from .grasp import targets
            props = {k:v for k,v in zip(self.meshes,self.scene.objects)
                     if not hasattr(v,"joints") and getattr(v,"studio_primitive",(None,))[0]!="sparks"}
            check_grasps(settings["grasp"],props,self.duration,"person")
            holds = targets(settings["grasp"],self.t,lambda k:(props[k].position,props[k].transform),
                            pos,rotate(z=heading),1)
        ground = None
        if "ground" in settings:
            obj = dict(zip(self.meshes,self.scene.objects)).get(settings["ground"])
            if getattr(obj,"studio_primitive",(None,))[0]!="terrain" and not hasattr(getattr(obj,"mesh",None),"axes"):
                raise Problem("person.ground","Add a named terrain before this character")
            ground = (obj.mesh,obj.position,obj.transform)
        key = name or self.unnamed()
        if self.recording:
            self.data["objects"][key] = dict(shape="person", position=pos, rotation=(0,0,heading), person=tall(settings,seed))
        wind = getattr(self.scene,"wind",(0,0))
        model = later(self.past(key),(partial(built,ground=ground,position=pos,rotation=rotate(z=heading),wind=wind),None,self.t,seed,color,settings,holds,wind))
        one = self.add(model, "#ffffff", pos, rot=(0,0,heading), name=name, shadow=shadow, tag=tag)
        one.known = rig
        return one

    def breeze(self, heading, scale):
        """The wind in the frame of something that is turned."""
        wind = getattr(self.scene,"wind",(0,0)); return (rotate(z=heading).T @ [*wind,0.])/np.mean(scale) if any(wind) else None

    def _air(self, key, heading, scale):
        """The wind as a figure feels it, and what tells it for any time, as in `Shot.air`."""
        wind = self.breeze(heading, scale)
        if self.sought == key: raise Felt(wind)
        return (None, None) if self.sought else (wind, self.airs(key, wind) if self.airs and wind is not None else None)

    def bring(self, figure, pos=(0,0,0), do=(), *, pose=None, life=1, lit=False, heading=0, scale=1,
              coarse=False, name=None, shadow=True, tag=0):
        """Add a figure brought in with `./run.sh agent bring PICTURE`, by its name. `do` is a move such as
        "wave", or a list of moves with `from` and `to` in seconds. `pose` turns single joints in degrees
        and `life=0` holds it still. `lit=True` puts it in the light of the shot."""
        from .bring import bring
        from .figures import load
        figure = load(figure) if isinstance(figure, str) and not figure.endswith(".json") else bring(figure)
        if self.recording and do:
            key = name or self.unnamed()
            self.data["objects"][key] = dict(shape="figure", position=pos, rotation=(0,0,heading), scale=scale, do=do, pose=pose)
            self.figures[key] = figure
        wind, carry = self._air(name or self.unnamed(), heading, scale); mesh = figure.mesh(pose, self.t, life, lit, do, coarse, wind=wind, carry=carry)
        instance = self.add(mesh, "#ffffff", pos, scale, (0,0,heading), name=name, shadow=shadow, tag=tag)
        instance.joints = {k: instance.transform @ p+instance.position for k,p in mesh.joints.items()}
        return instance

    @called(lambda s,a: s.fresh(a["place"]))
    def place(self, place, pos=(0,0,0), only=None, *, without=(), life=1, blinks=None, heading=0, scale=1, name=None, tag=0):
        """Add a picture turned into a place with `./run.sh agent bring PICTURE`, by its name. The camera that took it
        stands at (0, 0, eye) and looks along +y. `only` takes a thing out of it, or a list of them. The first
        then stands on `pos` and the others round it as they were. `without` leaves some out. `blinks` lists the seconds at which eyes close. Returns its parts by name."""
        from .places import load
        made, out = load(place), {}
        if (only is None or "room" in np.atleast_1d(only)) and self.scene.sun is self.first_sun and self.scene.ambient == Scene.ambient:      # a shot that says nothing about its light gets the picture's
            told = made.sunlight
            self.scene.sun = Sun(tuple(rotate(z=heading) @ told["direction"]), told["power"])
            self.scene.ambient, self.scene.softness = told["ambient"], told["softness"]
        shown = made.at(self.t, life, only, without, blinks)
        name = name or self.fresh(place, [part for part, *_ in shown])
        for part, mesh, bright, shift in shown:
            one = out[part] = self.add(mesh, "#%02x%02x%02x" % ((round(255*bright),)*3), pos, scale, (0,0,heading), roughness=mesh.takes, metallic=min(1, life), name=f"{name}.{part}", shadow=False, tag=tag.get(part, 0) if isinstance(tag, dict) else tag)
            one.joints = {k: one.transform @ p+one.position for k,p in made.joints(only).items()}
            one.position = one.transform @ shift+one.position
        return out

    @called(lambda s,a: s.fresh(a["sculpture"]))
    def sculpt(self, sculpture, pos=(0,0,0), do=(), *, wear=None, pose=None, life=None, face=None, shapes=None, heading=0, scale=1, name=None, shadow=True, tag=0, color="#ffffff", **look):
        """Add a sculpture made with `./run.sh agent sculpt NAME`, by its name or as its dictionary. `do`, `pose` and
        `life` move its bones as in `bring`, and `face` its mouth, eyes and brows, such as {"speech": [...], "smile": .4}. `shapes` blends the shapes it was given, by name from 0 to 1. `tag` can be a dictionary with one for each part. Returns its parts by name,
        each with the places of its `joints`. Give wear="cape" or {"span":42,"length":95,"on":"body"} to hang
        a panel from a bone for the whole shot. Measurements and offset are in cm. Use made="stone" to carve all parts from stone."""
        from .sculpture import build, load
        made = load(sculpture) if isinstance(sculpture, str) else build(sculpture if "parts" in sculpture else {"parts": sculpture})
        parts, places = made.at(self.t, do, pose, life, wind=self.breeze(heading, scale), face=face, shapes=shapes); name = name or self.fresh(sculpture, parts); out = {part: self.add(mesh, color, pos, scale, (0,0,heading), name=f"{name}.{part}", shadow=shadow, tag=tag.get(part, 0) if isinstance(tag, dict) else tag, **look) for part, mesh in parts.items()}
        if wear is not None:
            from .cast.drape import worn
            air = self.breeze(heading,scale)
            panel = worn(made,wear,do,pose,life,self.duration,(0,0) if air is None else air[:2],self.t)
            out["cape"] = self.add(panel,pos=pos,scale=scale,rot=(0,0,heading),name=name+".cape",shadow=shadow)
        if self.recording and do:
            self.data["objects"][name] = dict(shape="sculpture", position=pos, rotation=(0,0,heading), scale=scale, do=do, pose=pose)
            self.sculptures[name] = made
        for one in out.values(): one.joints = {k: one.transform @ p+one.position for k,p in places.items()}
        return out

    @called(lambda s,a: s.fresh(a["model"]))
    def model(self, model, pos=(0,0,0), clip=None, *, shapes=None, pose=None, heading=0, scale=1, color="#ffffff",
              emission=0, name=None, shadow=True, tag=0, build=None, breaks=None, **look):
        """Add a model from a .glb, .gltf, .fbx, .obj, .stl or .ply file, by its path or by the name `./run.sh agent bring FILE` gave it. It
        plays its first clip unless `clip` names another, or lists some with `from` and `to` in seconds, or is
        "none". `shapes` sets its face shapes from 0 to 1 and `pose` turns bones in degrees on top of the clip.
        Give N positions, and headings if you like, for a crowd that moves as one. Returns its parts by name,
        each with the places of its `joints`."""
        from .models import load
        made, out = load(model), {}
        moving = made.moving and clip!="none"
        parts, nodes = made.at(self.t, clip, shapes, pose)
        name = name or self.fresh(str(model), [parts[0][0]])
        many = np.ndim(pos) == 2
        turn = np.array([rotate(z=float(a)) for a in np.broadcast_to(heading, len(pos))]) if many else rotate(z=heading)
        turn = turn*(np.broadcast_to(np.asarray(scale, float), len(pos))[:, None, None] if many else np.asarray(scale, float))
        for part, mesh, M in parts:
            mark = tag.get(part, 0) if isinstance(tag, dict) else tag
            if many:
                key = f"{name}.{part}"
                if key in self.meshes: raise ValueError(f"Duplicate object name {key}")
                out[part] = Swarm(mesh, pos, color=color, emission=emission, tag=mark, shadow=shadow, **look).placed(turn, M)
                self.meshes[key] = mesh; self.scene.objects.append(out[part]); continue
            one = out[part] = self.add(mesh, color, pos, name=f"{name}.{part}", shadow=shadow, tag=mark, emission=emission, **look)
            one.transform, one.position = turn @ M[:3, :3], turn @ M[:3, 3]+one.position
        for one in out.values(): one.model,one.moving = True,moving
        if not many:
            joints = {k: turn @ W[:3, 3]+np.asarray(pos, float) for k, W in zip(made.nodes, nodes)}
            for one in out.values(): one.joints = joints
        self._pieces(name,len(self.scene.objects)-len(parts),build,breaks)
        return out

    @called(lambda s,a: s.unnamed("text" if a.get("letters") else "item"))
    def text(self, text, pos=(0,0,0), size=1, font="Helvetica Neue Bold", *, depth=.12, bevel=.012, align="center",
             spacing=0, line=1.25, letters=False, heading=0, rot=(0,0,0), name=None, **look):
        """Stand solid letters in the scene, in any font on this computer by its name. `size` is the height of a capital
        in metres. Letters stand at pos facing -Y. `depth`, `bevel` and `spacing` are shares of it. Every "\\n" starts a line, `line` font sizes further
        down. `look` is what s.add takes: made, color, roughness, metallic, emission, shadow, tag. `letters=True` returns a
        list with one object for each letter, turning around its own middle, already where it belongs."""
        from .letters import singles, solid
        settings, turn = dict(font=font, depth=depth, bevel=bevel, align=align, spacing=spacing, line=line), (*rot[:2], rot[2]+heading)
        if not letters:
            return self.add(solid(text, **settings), pos=pos, scale=size, rot=turn, name=name, **look)
        name = name or self.unnamed("text")
        out = []
        for k, (mesh, middle, char) in enumerate(singles(text, **settings)):
            one = self.add(mesh, pos=pos+rotate(*turn) @ middle*size, scale=size, rot=turn, name=f"{name}.{k}", **look)
            one.letter = char
            out.append(one)
        return out

    def title(self, text, place="bottom", size=.05, color="#ffffff", opacity=1, **look):
        """Lay words on the finished picture: a title, a name or a caption. `place` is center, top, bottom left and so on,
        or (x, y) from 0 to 1 from the top left. `size` is the height of a capital as a share of the picture. Fade them
        with `opacity`. Also takes font, align, spacing, line and shade, the soft dark behind them."""
        from .titles import title
        self.scene.titles = [*getattr(self.scene, "titles", ()), title(text, place, size, color, opacity=opacity, **look)]

    def picture(self, source, pos=(0,0,0), width=1, glow=0, *, start=0, speed=1, height=None, corner=0, depth=.004, heading=0, rot=(0,0,0),
                roughness=.55, metallic=0, name=None, shadow=True, tag=0, traced=True):
        """Stand a picture in the scene, facing -Y, the middle of its lower edge at `pos`: a PNG or JPEG by its path, a Pillow
        image or a uint8 array of RGB or RGBA. A movie plays, from its second `start`, again and again. Lengths are
        metres and the height follows from the picture. The scene lights it like a print. `glow` makes it a screen, and
        1 shows it about as bright as it is."""
        from .pictures import panel, playing, shine
        source = playing(source, start+self.t*speed)
        return self.add(panel(source, width, height, corner, depth, roughness, metallic), pos=pos, rot=(*rot[:2], rot[2]+heading),
                        name=name, shadow=shadow, tag=tag, traced=traced, **shine(glow))

    def floor(self, color=None, z=0, size=120, *, name="floor", **look):
        """A level square centred on X=Y=0, size metres across, top at z. Made adds relief and scattered pieces. Use s.ground to choose them."""
        floor = self.add("box", color or ("#ffffff" if look.get("made") else "#8a8f96"), (0,0,z-.05), (size,size,.05), name=name, **look)
        floor.floor = True
        return floor

    def crowd(self, count=None, *, area=None, path=None, width=3.6, places=None, do=None,
              toward=None, cast=None, who=None, together=1, seed=0, except_=None, name="crowd", shadow=True, tag=0):
        """Space people in an XY rectangle, stream both ways along path points within width, or give places [x,y,z,heading].
        Repeat the first point to close a path. Mix walk (default on paths), run, idle (elsewhere), talk, cheer, clap,
        dance, wave and sit in do. Face a point or name with toward. Give who="winter", {"like":"street","age":[60,85]} or a list.
        Try who=45 or who={"like":45,"age":62,"face":{"jaw":"wide"}}. Get the whole row with describe who 45.
        In who try wish="boy of 7", wish={"like":"woman","jaw":1.5}, feel="tired" or feel=[[0,"rest"],[1,{"smile":.6}]] and speech keys. See describe wish and describe feel.
        A person sculpture supplies measures, shift, eyes, hair and clothes. Give look=[x,y,z] in who to turn the head.
        Try who={"wear":["jeans",{"like":"coat","length":77},"trainers"],"hair":"bob"}. See describe wear coat, describe hair bob.
        Try who={"age":42,"sex":1,"weight":92,"body":{"muscle":.8},"wear":{"like":"shirt","size":106}}.
        Height in metres, weight in kg, size in cm around. Use body for measured fields in cm. See describe body.
        Give grip={"l":"cup","r":"open"} or turn a joint with pose={"head":[0,0,24]}. Attach with on="hand_l" and offset in cm.
        Cut a dress with wear={"length":98,"flare":17,"pleats":9}. For shoes give shoe, sole and heel in cm.
        Try wear="a long raincoat, too big, soaked" or {"like":"coat","wet":1,"made":"nylon"}. See describe wear raincoat.
        Give made={"weave":1.3,"stiff":.28,"weight":1.1} or {"like":"denim","wear":.6}. See describe fabric denim.
        Folds settle from spare thread. In made, friction from 0 to 1 holds cloth against the layer below.
        Wrap a sleeve with wear={"panels":[{"around":["lowerarm_l","hand_l"],"gathers":[0.8]}]}. Use hang=1 for a straight fall.
        Hang a flat panel with wear={"panels":[{"path":[[-16,9,136],[16,9,136]],"length":80}]}. See describe wear mantle.
        Give outline rows [drop,left,right] in cm. Use sew={"right":"join"} and sew={"left":"join"} on two panels.
        A strap with press=0.5 sinks half a cm into the layer below. See describe wear pack.
        Fit a lens pair, brim or cord as in describe wear shades, cap and bag. Grip curls the hand around the prop.
        A step of .68 is 68 cm. Try rhythm=1.1, mood=.6 in who, or together=2 on the crowd.
        Give who={"moves":[{"move":"walk","to":3}]} to walk once and stop. Light wind stirs the hair and hems.
        Omit who and cast for street clothes.
        Try cast=[0,6,17] for a bag, phone and backpack. Mix 0 to 23, person settings and sculpture or model names.
        Change one with except_={2: {"do":"wave"}, 5:False} (except in JSON). Focus on crowd.2."""
        import json
        from .crowd import company
        if name=="crowd" and name in self.meshes: name += str(next(i for i in range(2,1000) if f"crowd{i}" not in self.meshes))
        if who is None and cast is None and getattr(self.scene,"world",{}).get("temperature",20)<9: who = "winter"
        options = dict(count=count,area=area,path=path,width=width,places=places,do=do,toward=toward,cast=cast,who=who,together=together,seed=seed)
        options["except"] = except_
        item = json.dumps({k:v for k,v in options.items() if v is not None},default=lambda x:x.tolist())
        crowd = company(item,name,tuple(getattr(self.scene,"wind",(0,0))))
        def target(key):
            from .schema import Problem
            for k,one in zip(self.meshes,self.scene.objects):
                if k==key: return one.position
            raise Problem("toward",f"Add {key} before the crowd")
        self.aimed = self.aimed or self.view
        parts = crowd.draw(self.t,name,self.view.eye,np.eye(3)[None],np.zeros((1,3)),target,shadow,tag,fov=self.view.fov,pixels=getattr(self,"pixels",1080),aim=self.view.target)
        if getattr(self.scene,"still",False):
            self.scene.crowds = {**getattr(self.scene,"crowds",{}),name:(crowd,parts[0].whole[:crowd.present.sum()])}
        for i,part in enumerate(parts):
            key = part.known_as if i else name
            if key in self.meshes: raise ValueError(f"Duplicate object name {key}")
            self.meshes[key] = part.mesh
            self.scene.objects.append(part)
        return parts[0]

    def building(self, pos=(0,0,0), height=None, width=None, depth=None, *, style="glass", color=None, seed=0, sign=None, stack=None, **look):
        """A building in metres. Try style="timber" or style={"like":"adobe","storeys":[4,3],"roof":"dome"}.
        A style takes footprint (XY points), court, bay, parts, wall, frame and tiles (made), age, broken, grown.
        Set reveal in metres and chimney as a chance. Lay tiles with lay=[.24,.19] or walls with courses=[.5,.22]. Try parts=["window","door","cornice"].
        A part takes cut=[width,sill,head] in bay and floor shares, profile=[[height share,out in metres],...] or boards.
        Add sign=[{"like":"blade","text":"茶"}] or stack=["shed"]. Try parts=["shop","shade","window"].
        Give rooms from the street up, such as rooms=["shop",{"like":"flat","hours":[18,2]}]. A shop is rooms=[{"name":"MASKS","goods":[["mask","wall"]]}]. Describe room flat for parts and light.
        Describe building timber, part shop, sign bulbs or stack bridge for rows. Omit dimensions to use the style's own."""
        from .lens import view
        from .urban import tower
        pixels = getattr(self,"pixels",1080)
        lens = view(getattr(self,"lenses",{}),self._seat(look.get("name")),rotate(*look.get("rot",())).T@np.subtract(self.view.eye,pos),self.view.fov,pixels)
        if hasattr(self.scene,"world"):
            style = {"hour":int(self.scene.world["hour"]),**(dict(like=style) if isinstance(style,str) else style)}
        mesh = tower(height,width,depth,style,color,seed,self._wares(),sign,stack,lens)
        host = self.add(mesh,pos=pos,**look)
        self.bare.append((next(reversed(self.meshes)),host))
        if self.scene.actions and next(reversed(self.scene.actions))==self.bare[-1][0]: self.hang()      # its own pieces are counted now
        return host

    def hang(self):
        """Put up the signs, steam and light of every building that was only written down, each right after its building."""
        from .urban import hang
        if not self.bare: return
        if self.ahead and any(type(host.mesh) is Later and type(host.mesh.ready()) is Later for _,host in self.bare):
            ahead,self.ahead = self.ahead,None
            ahead()
        bare,self.bare = self.bare,[]
        finish([host for _,host in bare],{})
        objects,names,hosts,parts = self.scene.objects,list(self.meshes),{id(host):name for name,host in bare},{}
        # Whatever stands before the first of them stays as it is. Some objects, such as snow on a roof, have no name.
        first = next(i for i in reversed(range(len(objects))) if objects[i] is bare[0][1])
        old,where = objects[first:],[first]
        del objects[first:]
        for one in old:
            objects.append(one)
            if name := hosts.get(id(one)):
                hang(self.scene,one,self.t,name)
                parts[name] = {part.known_as:part.mesh for part in objects[where[-1]+1:]}
            where.append(len(objects))
        if twice := next((k for some in parts.values() for k in some if k in self.meshes),None): raise ValueError(f"Duplicate object name {twice}")
        for name in names[names.index(bare[0][0]):]:
            dict.update(self.meshes,{name:self.meshes.pop(name),**parts.get(name,{})})         # past Calls, which knows where it was called
            if parts.get(name) and hasattr(self.meshes,"grown"): self.meshes.grown(name,list(parts[name]))
        def now(i): return i if i<first else where[i-first]
        self.scene.actions.update({k:(range(now(q.start),now(q.stop)),*more) for k,(q,*more) in self.scene.actions.items()})

    def car(self, pos=(0,0,0), color=None, *, kind="car", heading=0, along=None, curve=False, name=None, tag=0):
        """A car facing -Y. Its kind is car, taxi, hatch, sports, suv, estate, saloon, van, bus or a row of your own:
        s.car(kind={"like":"saloon","length":5.2,"height":1.3,"lamps":"round"}). Describe car sports shows every field.
        Along takes points after pos, reached over the shot. It turns into the bends with curve=True. The lane stays free. Lamps come on with the city."""
        from .traffic import motor, wheel
        from .ways import go, path, check
        road,metres = [pos],0
        if along is not None:
            way = dict(along=along,curve=curve)
            check(way,pos,"s.car")
            road,far,_,_ = path(way,pos)
            pos,heading = go(way,pos,self.u,1)
            metres = self.u*far[-1]
        color = color or ("#f0a51e" if kind=="taxi" else "#40546a")
        self.add(motor(kind,.22)[1],color,pos,rot=(0,0,heading),name=name,tag=tag)
        self.scene.pixels = getattr(self,"pixels",1080)
        key,first = next(reversed(self.meshes)),len(self.scene.objects)
        car = wheel(self.scene,first-1,kind,metres,road,self.view.eye,self.view.fov)
        for j,part in enumerate(self.scene.objects[first:]): self.meshes[f"{key}.part{j}"] = part.mesh
        car.moving = along is not None
        return car

    def city(self, pos=(0,0,0), size=None, height=None, *, town=None, ground=None, seed=0, bustle=None, traffic=None, people=None, wet=None, snow=None, square=False, blocks=None, name=None, tag=0):
        """s.land("fjord"); s.city(town="harbour")
        Try town={"like":"mine","trades":["IRON","SALT"]} or town={"reasons":{"kiln":[0,0]},"hall":"barn"}.
        Try town="neon" after s.world(hour=19,wet=1). Change density, trade, climate, wealth, above, technology, law and years.
        The streets fill by themselves with what the hour and the shops bring. bustle=2 makes them twice as full, 0 empties them.
        Set people or traffic alone to fix that share whatever the hour.
        Try rooms=[["tea","books"],"flat"] in town. For a shop of your own put {"name":"MASKS","goods":[["mask","wall"],["mask","shelf"]]} among them. Describe room masks, ware mask or laid shelf.
        Homes, closed shops and other trades live between yours. Add only=True to the town for nothing but yours.
        Grade is the rise per metre of road out of town. Try .08. Give rooms from the street up or describe room workshop.
        Ground defaults to the last land. Give its name, the mesh or a function of x and y.
        Describe town harbour to copy the row, object city for fields and flow cart for traffic.
        Use blocks={"1,1":"park"} on the grid or {"mill+0":"empty"} on streets={"mill":[[-30,0],[30,0]]}.
        Ask the result for plan(), block("1,1"), corner("1,1","sw") or lane("north",-30)."""
        from .lens import view
        from .urban import city, drive, terrain, landing, row, TOWNS
        key = terrain(town,self.meshes,ground)
        eye = self.view.eye
        ground = None
        if key is not None:
            if callable(key): ground = key
            else:
                one = dict(zip(self.meshes,self.scene.objects))[key]
                ground = one.mesh,tuple(one.position-pos),tuple(one.transform.ravel()),getattr(one,"studio_primitive",(None,))[0]=="terrain"
                if hasattr(one.mesh,"at") and hasattr(one.mesh,"positions") and self.view is getattr(self,"outlook",None):
                    centre = landing(*ground)+pos
                    extent = size or row(TOWNS,town).get("size",720 if town is None else 120)
                    a = np.arange(12)*np.pi/6
                    x,y = centre[:2,None]+extent*.69*np.array([np.sin(a),-np.cos(a)])
                    i = np.argmin(one.mesh.at(x,y)["height"])
                    self.camera((x[i],y[i],centre[2]+.36*extent),centre+[0,0,.05*extent],43,far=one.mesh.reach)
                    # A shot may still put its camera on the street after asking the land for its height.
                    eye = centre+[0,-extent*.42,2]
        if isinstance(town,dict) and "ground" in town: town = {k:v for k,v in town.items() if k!="ground"}
        pixels = getattr(self,"pixels",1080)
        seat = self._seat(name)
        lens = view(getattr(self,"lenses",{}),seat,np.subtract(eye,pos),self.view.fov,pixels)
        self.aimed = self.aimed or self.view
        change = {k:v for k,v in dict(bustle=bustle,people=people,wet=wet,snow=snow).items() if v is not None}
        if isinstance(town,dict) and "years" in town: change["years"] = town["years"]
        self.local.update(change)
        roomy = self.scene.sun is not self.first_sun and not self.sky                  # a room from a picture has its own light
        self.town = None if roomy else 12
        state = self._resolve() if change or self.town is not None and self.climate is None and outdoors(self.sky) is not self.sky else self.world()
        if self.foretold:
            state = world(*self.foretold,t=self.t,local=self.local)
            illuminate(self.scene,self.foretold[1],state)
        self.town = self.town and state["hour"]
        mesh = city(size,height,seed,traffic,wet,snow,square,blocks,town,ground,self._wares() if town or blocks else (),lens,state,
                    self.scene.passage(seat) if hasattr(self.scene,"passage") else None,bool(getattr(self.scene,"still",False)))
        if mesh.land: one.mesh = self.meshes[key] = mesh.land
        host = self.add(mesh,pos=pos,name=name,tag=tag)
        host.seat = seat
        first = len(self.scene.objects)
        self.scene.pixels = pixels
        drive(self.scene,host,self.t,next(reversed(self.meshes)),seed,self.view.eye,self.view.fov,pixels)
        # Keep names in draw order so a camera can focus on what comes after the city.
        for part in self.scene.objects[first:]:
            if part.known_as in self.meshes:
                raise ValueError(f"Duplicate object name {part.known_as}")
            self.meshes[part.known_as] = part.mesh
        return host

    from .nature import stage_volume as volume, stage_water as water, stage_weather as weather, stage_float as float


def opened(file, text, data, sites):
    """A shot as it is, in another process."""
    shot = Script(file, text=text)
    shot.data = data
    shot.sites.update(sites)
    return shot


def hops(shot, between, check=None):
    """The cuts between two moments. A move gets shorter when looked at for a shorter time, a cut does not."""
    kept, views = shot.sites.get("lenses"), {}
    shot.sites["lenses"] = {**(kept or {}), "still": True}                       # nothing is cut anew for these looks
    def view(t):
        if t not in views:
            scene, v = shot.frame(t, still=True)
            if check is not None:
                check(scene)
            way = np.subtract(v.target, v.eye)
            views[t] = np.asarray(v.eye, float), way/max(np.linalg.norm(way), 1e-9), np.linalg.norm(way), v.fov, np.radians(getattr(v, "roll", 0))
        return views[t]
    def far(a, b):
        (p, d, r, f, k), (q, e, s, g, l) = view(a), view(b)
        return np.linalg.norm(p-q)/max(min(r, s), 1e-6)+np.linalg.norm(d-e)+abs(np.log(f/g))+2*abs(np.sin((k-l)/2))
    def seek(a, b):
        whole, lo, hi = far(a, b), a, b
        if whole < .05:
            return []
        while lo < (m := (lo+hi)/2) < hi:
            lo, hi = (lo, m) if far(lo, m) > far(m, hi) else (m, hi)
            if far(lo, hi) < .7*whole:
                return []
        return [*(seek(a, lo) if lo-a > .01 else []), hi, *(seek(hi, b) if b-hi > .01 else [])]
    try:
        return seek(*between)
    finally:
        shot.sites.pop("lenses", None)
        if kept is not None: shot.sites["lenses"] = kept


class Script:
    interval = Shot.interval                     # a frame beside a cut is drawn from its own side only

    def __init__(self, path, *, sound=False, text=None):
        """The shot in a file, or in what comes through a pipe for "-". A copy in another process is given the `text` that ran here."""
        if path in ("-", "<shot.py>"):
            file, filename = None, "<shot.py>"
            self.text = text or sys.stdin.buffer.read()
            live.RAN.setdefault(sha256(self.text).digest(), None)
        else:
            file = Path(path).resolve(strict=text is None)
            if file.suffix != ".py":
                raise ValueError("Pass a trusted .py shot")
            filename, self.name = str(file), file.stem
            self.text = live.script(file) if text is None else text
            if str(file.parent) not in sys.path:
                sys.path.append(str(file.parent))       # a shot can import what lies beside it
        self.file = file
        module = {"__file__": filename, "__name__": "__shot__"}
        tree = ast.parse(self.text, filename)
        with redirect_stdout(sys.stderr):
            exec(compile(tree, filename, "exec"), module)
        self.build = module.get("build")
        # Only calls need extra samples for soft edges. A comment can say how to open the lens.
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        self.calls = {c.func.attr for c in calls if isinstance(c.func, ast.Attribute)}
        self.fields = {k.arg for c in calls for k in c.keywords}
        self.places = "place" in self.calls
        self.soft = self.has_focus = any(k.arg == "focus" and not (isinstance(k.value, ast.Constant) and k.value.value in (None, False))
                                         for c in calls for k in c.keywords)
        self.sites = {}
        self.counts = False                          # whether the shot needs the names of what has none, even for its camera
        self.known, self.plain, self.times, self.close = set(), (None, []), None, False      # the names that calls gave so far, see names() and seek()
        self.score = module.get("score")
        self.soundtrack = module.get("SOUNDTRACK")
        if sound:
            return
        if not callable(self.build):
            raise ValueError("Define build(s, t) in your shot")
        self.data = dict(duration=module.get("DURATION", 4), aspect=module.get("ASPECT", "wide"))
        if not 0 < self.data["duration"] <= 3600 or self.data["aspect"] not in ("wide", "square", "portrait"):
            raise ValueError("Use 0 < DURATION <= 3600 and wide, square or portrait ASPECT")
        if hand := module.get("HAND"):
            self.data["hand"] = laid_out(hand)
        cuts = module.get("CUTS")
        if isinstance(cuts, (list, tuple)) and cuts and all(isinstance(at, (int, float)) for at in cuts):
            self.data["cuts"] = [{"at": float(at), "view": "camera"} for at in sorted(cuts) if 0 < at < self.data["duration"]]
        self.source, self.flights, self.pieces, self.airs = self.shader(module), {}, {}, {}

    def in_film(self, focus):
        """A shot can change even a focus that the camera sets itself."""
        if focus:
            want, chosen = focus
            if chosen or "focus" not in self.fields:
                self.lent = not chosen
                self.data["focus"] = "auto" if want is True else want
                self.soft = self.has_focus = bool(want)
        return self

    hops = hops

    def find_cuts(self, check=None):
        """Find where the camera hops from one view to another, unless the shot says."""
        if "cuts" not in self.data:
            end = self.data["duration"]
            times = np.linspace(0, end, 2+int(end*4)).tolist()
            spans = list(zip(times, times[1:]))
            began = perf_counter()
            look = partial(hops, self, check=check)
            found = [look(spans[0])]                                       # whatever stands in the shot is here from now on
            ready = perf_counter()
            # Making it elsewhere too is worth that only when the looks still to come would take longer.
            while (k := len(found)) < len(spans) and (k < 3 or (perf_counter()-ready)*(len(spans)-k)/(k-1) < 2*(ready-began)+.2):
                found.append(look(spans[k]))
            from .reel import Reader
            found += each(Reader(look), spans[k:])
            self.data["cuts"] = [{"at": at, "view": "camera"} for some in found for at in some if 0 < at < end]

    def play(self, stage, t):
        """Run the shot on this stage. Only when a hand has changed something or somebody looks at it from the bench do its
        calls go through a door."""
        stage.airs = self.air
        stage.ahead = partial(self.together, stage, t, stage.view, self.data.get("hand"))
        hand, look, told = self.data.get("hand"), self.data.get("look"), getattr(stage.meshes, "told", None)
        if not hand and not look and told is None:
            self.build(stage, t)
            stage.ahead = None
            return
        door = self.door(stage, t, hand, told, look)
        self.build(door, t)
        stage.ahead = None                                             # nothing more comes
        self.known |= door._known
        if hand and "handed" not in self.sites:
            self.seek({n for n in door.left() if not among(n, self.known)}, t)
            self.sites["handed"] = True

    def door(self, stage, t, hand, told, look):
        door = Door(stage, hand or {}, told, look, partial(self.names, stage, t))
        for name in {n for n in door.left() if part_of(n)}-{part_of(name) for name in self.calls}: door.first(name)      # the shot never says anything about its light or its world
        return door

    def together(self, stage, t, view, hand=None):
        """Make all the buildings of this moment, also those the shot has yet to name on this stage. Something without a name is
        counted after the signs of every building before it. One building after another would be made alone for that."""
        other = Stage(t, self.data["duration"])
        other.view, other.foretold, other.counted, other.hang = view, stage.foretold, False, lambda: None
        other.past, other.scene.still, other.sought = lambda name: None, True, True
        other.lenses, other.pixels = deepcopy(getattr(stage, "lenses", {})), getattr(stage, "pixels", 1080)
        look = self.data.get("look")
        with suppress(Exception), redirect_stdout(sys.stderr): self.build(self.door(other, t, hand, None, look) if hand or look else other, t)
        with suppress(Exception): finish([host for _, host in other.bare], {})          # what is wrong is said where it is written

    def air(self, key, now):
        """What tells the wind a figure of the shot feels at any time. The shot is played as far as the figure for each. One that
        comes later or leaves sooner feels what it did when it was first or last there, or `now` if it is there too briefly to be found."""
        if key not in self.airs:
            end = self.data["duration"]

            @lru_cache(maxsize=None)
            def felt(t):
                stage = Stage(t, end)
                stage.sought, stage.past, stage.scene.still = key, lambda name: None, True
                stage.lenses, stage.pixels = {**self.sites.get("lenses",{}), "still": True}, getattr(self,"piece_detail",None) or 1080
                try:
                    with redirect_stdout(sys.stderr): self.play(stage, t)
                except Felt as air: return np.zeros(3) if air.args[0] is None else air.args[0]
            def carry(t): return np.eye(3), np.zeros(3)
            def wind(t):
                looks = min(t, end), *sorted(np.linspace(0, end, 2+int(end*4)).tolist(), key=lambda at: abs(at-t))
                return next((air for at in looks if (air := felt(at)) is not None), now)
            carry.moves, carry.wind = False, wind
            self.airs[key] = carry
        return self.airs[key]

    def names(self, stage, t):
        """What the calls of the shot put on the stage at this moment is called when no hand has changed anything."""
        if self.plain[0] != t:
            other = Stage(t, self.data["duration"])
            other.past, other.scene.still, other.sought = lambda name: None, True, True      # nobody asks what blows on anyone
            other.lenses, other.pixels = {**self.sites.get("lenses",{}), "still":True}, getattr(stage, "pixels", 1080)
            other.ahead = partial(self.together, other, t, other.view)
            door = Door(other)
            self.build(door, t)
            self.known |= door._known
            self.plain = t, door._names
        return self.plain[1]

    def seek(self, left, t):
        """Whether these names of a hand belong to something that comes at another moment. The shot is looked at a few times at most,
        however long it is, and what it spells out itself needs no look."""
        if not left: return
        end = self.data["duration"]
        if self.times is None: self.times, self.close = np.linspace(0, end, min(LOOKS, 2+int(2*end))).tolist(), 2+2*end <= LOOKS
        for at in sorted(self.times, key=lambda at: abs(at-t)):
            self.times.remove(at)
            with suppress(Exception): self.names(None, at)       # a shot can be fine at one moment and not at another
            if not (left := {n for n in left if not among(n, self.known)}): return
        tree = ast.parse(self.text)
        said = {n.value for one in tree.body if not (isinstance(one, (ast.Assign, ast.AnnAssign)) and "HAND" in (getattr(q, "id", "") for q in getattr(one, "targets", None) or [one.target]))
                for n in ast.walk(one) if isinstance(n, ast.Constant) and isinstance(n.value, str) and any(c.isalpha() for c in n.value)}
        for name in sorted(left):
            head = name.removeprefix("objects.").split(".")[0]
            if head in said or any(head.startswith(q) for q in said if len(q) > 1) or not self.close and re.fullmatch(r"(item|text)\d+", head): continue
            unknown(name, self.known)

    def __reduce__(self):
        # The detail, the focus of the film and the flights come from whoever draws it, so all look at the same shot and nobody plans a flight again.
        return (opened, (self.build.__globals__["__file__"], self.text, self.data, {k: v for k, v in self.sites.items() if k in ("route","legs","settled","paths","passage","handed")}),
                {k: v for k, v in vars(self).items() if k in ("piece_detail","flights","counts","lent","soft","has_focus")})

    @staticmethod
    def shader(module):
        """The shader with the shot's own hooks in it, or None for the plain one."""
        hooks = ("COMMON", "SKY", "MOVE", "MATERIAL", "SURFACE", "POST")
        if not any(module.get(name) for name in hooks):
            return None
        shader = CORE.read_text().replace("// CORE_NATURE", (CORE.parent / "Nature.metal").read_text()).replace("// CORE_FOLDS", (CORE.parent / "Folds.metal").read_text())
        for name in hooks:
            body = module.get(name, "")
            if not body:
                continue
            if name != "COMMON":
                extra = {"SURFACE": "float tag = CORE_TAG(in.tag);", "MATERIAL": "float tag = CORE_TAG(in.tag);",
                         "MOVE": "float tag = CORE_TAG(o.turn[2].w); float3 local = float3(o.points[i]);"}.get(name, "")
                if name == "POST":
                    extra = "float2 uv = (float2(xy)+.5f)/view.viewportAndFlags.xy;"
            opens, closes = (re.sub(r"//.*|/\*[\s\S]*?\*/", "", body).count(c) for c in "{}")
            # The compiler only notices a missing brace far below, so what follows then says where to look.
            after = "Core.metal" if opens == closes else f"Core.metal after {name}, which opens {opens} {{ and closes {closes}"
            body = f'\n#line 1 "{name}"\n{body}\n'
            if name != "COMMON":
                body = "\n{ float t=view.zenithAndTime.w; " + extra + body + "}"
            shader = shader.replace("// ASHEN_" + name, f'{body}\n#line 1 "{after}"')
        if (any(re.search(r"\bclear\b", module.get(name) or "") for name in ("MATERIAL", "SURFACE"))
                or any("discard_fragment" in (body or "") for body in module.values() if isinstance(body, str))):
            shader += "\n// ASHEN_VEILED\n"                      # the host draws the depth of what light can pass through with care
        return shader.encode()

    def contacts(self):
        """Read the cast, drop paths and listening position once, only for automatic sound."""
        stage = Stage(0, self.data["duration"])
        stage.recording,stage.past = True,lambda name: None
        stage.data = dict(self.data, objects={})
        stage.drops = dynamics.Drops(stage.data)
        stage.sculptures, stage.figures, stage.headings = {}, {}, {}
        with redirect_stdout(sys.stderr):
            self.play(stage, 0)
        stage.hang()
        stage.data["camera"] = vars(stage.view)
        stage.meshes.update(stage.figures)
        # Each cut may start a flight or go back to an ordinary camera.
        stage.flights = {"camera":lambda t: vars(self.frame(t)[1])}
        return stage

    def moment(self, who, time):
        """Everybody at another time, only written down, and the wind."""
        stage = Stage(time, self.data["duration"])
        stage.past = lambda name: None
        stage.lenses, stage.scene.still = {**self.sites.get("lenses",{}), "still": True}, True
        stage.pixels = getattr(self,"piece_detail",None) or 1080
        with redirect_stdout(sys.stderr):
            self.play(stage, time)
        return {k: o for k, o in zip(stage.meshes, stage.scene.objects) if o.mesh.__dict__.get("person")}, getattr(stage.scene, "wind", (0, 0))

    def look(self, time):
        """Where the camera is, and each town by its seat."""
        scene,camera = self.frame(time, still=True)
        return camera.eye,{o.seat:(o.position-o.transform@o.mesh.origin,o.transform) for o in scene.objects if hasattr(o,"seat")}

    def frame(self, time, raw=False, *, calls=None, still=False, aim=None, sky=None):
        """The scene and the camera at a time. With `still` only the camera counts, and what is only written down is not made."""
        stage = Stage(time, self.data["duration"])
        late = aim is None and "late" in self.sites
        stage.scene.still = still or late
        stage.past = lambda name: None if stage.scene.still else (Shown(self,together=True),name)
        if not stage.scene.still:
            from .lens import passage
            stage.scene.passage = partial(passage, self)
        stage.lenses = self.sites.setdefault("lenses",{})
        stage.pixels = getattr(self,"piece_detail",None) or 1080
        from .lens import hold, undo
        back = undo(stage.lenses)
        # A look at the camera alone asks for no names, unless the shot itself or a hand goes by them or a flight has yet to be planned among all there is.
        stage.counted = not still or self.counts or calls is not None or bool(self.data.get("hand")) or "fly" in self.calls and self.interval(time)[1] not in self.flights
        if aim: stage.view = aim
        stage.foretold = sky
        if calls is not None:
            stage.meshes = calls
        try:
            with redirect_stdout(sys.stderr):
                self.play(stage, time)
                if stage.unaimed:
                    back()                                   # what else was cut for the lens so far may have been cut for the opening view
                    for key,pos in stage.unaimed: hold(stage.lenses,key,np.subtract(stage.view.eye,pos),stage.view.fov,stage.pixels)
                    if calls is not None: calls.clear()
                    return self.frame(time,raw,calls=calls,still=still,aim=aim)
                if aim is None and (late or stage.aimed not in (None,stage.view) and not stage.flight
                                    or stage.town is not None and abs(stage.world()["hour"]-stage.town)>1e-6):
                    # The camera or the light came after the town. Its lamps, shops and people go by the hour, its cars go round the lens and its houses are cut for it, so build it once more,
                    # and from the next time on only look for the camera first.
                    self.sites["late"] = True
                    back()
                    if calls is not None: calls.clear()
                    return self.frame(time,raw,calls=calls,still=still,aim=stage.view,sky=(stage.climate,stage.sky))
                from .grow import automatic
                if not still:
                    finish(stage.scene.objects,stage.meshes)
                    stage.hang()
                if not still and "route" not in self.sites and (any(hasattr(m,"grove") and any(m.plants) and not m.route or not self.data.get("cuts") and hasattr(m,"rule") for m in stage.meshes.values())
                        or stage.covers or any(automatic(k,o) for k,o in zip(stage.meshes,stage.scene.objects))):
                    # Keep all feet fixed for the shot, including bends between the two ends.
                    eyes = []
                    for t in np.linspace(0,stage.duration,2+int(stage.duration*2)):
                        sample = Stage(t,stage.duration)
                        sample.past = lambda name: None
                        # Only the eye is wanted here. Keep every town and hill as this frame cut it.
                        sample.lenses,sample.pixels,sample.scene.still = {**stage.lenses,"still":True},stage.pixels,True
                        self.play(sample,t)
                        eyes.append(tuple(sample.view.eye))
                        if sample.flight:
                            eyes.extend(map(tuple,[*sample.flight[0]["via"],sample.flight[0]["to"]]))
                            break
                    starts = [cut["at"] for cut in self.data.get("cuts",())] if not sample.flight else []
                    when = np.linspace(0,stage.duration,2+int(stage.duration*2))
                    first = {int(np.searchsorted(when,at)) for at in starts}
                    keep = [i for i,p in enumerate(eyes) if not i or i in first or p!=eyes[i-1]]
                    self.sites["route"] = tuple(eyes[i] for i in keep)
                    self.sites["legs"] = tuple(k for k,i in enumerate(keep) if i and i in first)
                if not still and "settled" not in self.sites and any(hasattr(m,"grove") and any(m.plants) for m in stage.meshes.values()):
                    # What stands in one place all through the shot, whichever frame is drawn first.
                    from .grow import places
                    casts,paths = [],{name:[] for name,o in zip(stage.meshes,stage.scene.objects) if hasattr(o.mesh,"grove")}
                    for t in (0,.3*stage.duration,.62*stage.duration,stage.duration):
                        sample = Stage(t,stage.duration)
                        sample.lenses,sample.pixels,sample.scene.still = {**stage.lenses,"still":True},stage.pixels,True
                        self.play(sample,t)
                        sample.hang()
                        casts.append({(name,row.tobytes()) for name,o in zip(sample.meshes,sample.scene.objects) for row in places(o)})
                        for name,o in zip(sample.meshes,sample.scene.objects):
                            if name in paths: paths[name].append((tuple(sample.view.eye),places(o)))
                    self.sites["settled"] = set.intersection(*casts)
                    self.sites["paths"] = {name:path for name,path in paths.items() if len(path)==4 and any(not np.array_equal(path[0][1],q[1]) for q in path)}
                if not self.data.get("cuts"): stage.scene.plant_eyes = self.sites.get("route")
                if not still and hasattr(stage.scene,"drivers"):
                    from .traffic import reserve
                    reserve(stage.scene)
                if not still and (stage.covers or any(getattr(o.material,"made",None) is not None for o in stage.scene.objects)):
                    from .grow import cover
                    cover(stage.scene,stage.meshes,stage.covers,self.sites,stage.view.eye,stage.view.fov,getattr(self,"piece_detail",None))
                if stage.scene.actions:
                    for o,name in zip(stage.scene.objects,stage.meshes):
                        o.owner = name
                if raw:
                    return stage.scene,stage.view
                if stage.flight:
                    from .flight import plan
                    _, lo, hi = self.interval(time)
                    request, focus = stage.flight
                    if lo not in self.flights:
                        def sample(t):
                            other = Stage(t, self.data["duration"])
                            other.past = lambda name: None
                            self.play(other, t)
                            other.hang()
                            if not other.flight:
                                raise ValueError("Call s.fly throughout this cut")
                            return other.scene, other.meshes, other.flight[0]["subject"]
                        names = list(stage.meshes)
                        actions = {k:([names[i] for i in group],spec) for k,(group,spec) in stage.scene.actions.items()}
                        self.flights[lo] = plan(sample, lo, hi, "s.fly", self, actions, stage.view.fov, **request)
                    stage.camera(**self.flights[lo](time), fov=stage.view.fov, focus=focus)
                if still: return stage.scene,stage.view
                if stage.scene.actions:
                    from .pieces import apply
                    apply(self,stage.scene,stage.view)
                own = stage.sharp or getattr(stage.scene, "focus_m", None) is not None
                if "focus" in self.data and not self.data.get("look") and not (own and getattr(self, "lent", False)):
                    stage.camera(**vars(stage.view), focus=self.data["focus"])
                stage.focused()
        except Exception as problem:
            if not (stage.counted or self.counts):          # it may have asked for something by a name that is only counted
                self.counts = True
                back()
                return self.frame(time,raw,still=still,aim=aim,sky=sky)
            problem.second = round(float(time), 4)           # a shot can be fine at one moment and not at another
            raise
        self.meshes = stage.meshes
        self.triangles = sum(triangle_count(o.mesh)*getattr(o,"count",1) for o in stage.scene.objects)
        # A far that somebody chose stays. The usual one makes room for a large scene.
        return stage.scene, whole_view(stage.scene, stage.view, b"MOVE" in self.text) if stage.view.far == Camera.far else stage.view
