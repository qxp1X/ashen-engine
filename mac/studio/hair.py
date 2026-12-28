"""Hair in cm. Give who hair="bob", hair=dict(like="bob",part=-3,wet=.6) or hair=dict(length=18,curl=.2).
Part is X at the brow. Sweep carries hair back, volume lifts it, shaved shortens the sides.
Twist into ropes with clump, comb back in rows with rows, or tie at ponytail [x,y,z].
Wet flattens and gathers. Loose lets strands escape. Beard and moustache are lengths too. Stubble runs from 0 to 1."""
from functools import cache
import json
import math
import os
from zlib import crc32
import numpy as np
from scipy.spatial import cKDTree

from .clay import smooth_line
from .crew import hands
from .sculpt import Figure, norm, pigment, xyz
from .threads import batches, together
EYES = 156.8                                                              # how high the pupils are
# Two indexed vertices per point. Leave room for the paths, their derivatives and the packed mesh.
ROOM = min(2**31-1,os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")//1024) if hasattr(os,"sysconf") else 2**31-1


def slope(clay, part, p, e=.06):
    """Which way is out of a part, and how far out each point is."""
    T = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], "f4"); q = (p[:, None]+T*e).reshape(-1, 3)
    d = clay.distance(part, q, 2.).reshape(-1, 4); return norm((d[..., None]*T).sum(1)), d.mean(1)


BARE = "There is no place here for it to grow. Hair, brows, lashes and beards belong on a person, a part with from: body. Cover anything else with fur"


def scatter(mesh, count, rng, pick=None):
    """Points spread evenly over a mesh (vertices, normals, looks, corners), only where pick says so."""
    p, n, _, i = mesh; t = i.reshape(-1, 3)
    if pick is not None: t = t[pick(p[t].mean(1))]
    if not len(t): raise ValueError(BARE)
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]; area = np.linalg.norm(np.cross(b-a, c-a), axis=1); area = np.cumsum(area)
    dice,u,v = rng.random((count,3)).T; k = np.searchsorted(area,dice*area[-1]).clip(max=len(t)-1); u,v = u[:,None],v[:,None]; over = (u+v > 1)[:, 0]; u[over], v[over] = 1-u[over], 1-v[over]
    t = t[k]; return p[t[:, 0]]+u*(p[t[:, 1]]-p[t[:, 0]])+v*(p[t[:, 2]]-p[t[:, 0]]), norm(n[t[:,0]]*(1-u-v)+u*n[t[:,1]]+v*n[t[:,2]])


def ribbons(path, width, color, *, taper=(.75, 1, .9, .2), scale=.01, finish=-11, flat=None):
    """Strands as ribbons. Rays meet them flat and the camera sees them turned to face it.
    Give `flat` the normals under broad pieces and they lie on that surface instead."""
    path = np.asarray(path, "f4"); n, K = path.shape[:2]; u = np.linspace(0, 1, K); T = norm(np.gradient(path, axis=1)).astype("f4")
    pick = np.where(np.abs(T[..., 2:]) < .95, np.array([0, 0, 1.], "f4"), np.array([0, 1., 0], "f4")); side = norm(np.cross(T, pick if flat is None else flat if np.ndim(flat) == 3 else flat[:, None])).astype("f4")
    h = (np.broadcast_to(width, n)[:, None]*np.interp(u, np.linspace(0, 1, len(taper)), taper)[None]*.5).astype("f4"); s = np.zeros((n, K, 2, 6), "f4")
    color = np.asarray(color, "f4"); s[..., :3] = color[:, None, None] if color.ndim == 2 else color[:, :, None]; s[..., 3] = u[None, :, None]; s[..., 4] = 0 if flat is not None else np.stack((h, -h), -1)*scale; s[..., 5] = finish
    p = np.stack((path+side*h[..., None], path-side*h[..., None]), 2)*scale; i = (np.arange(n*K).reshape(n, K)*2).astype("u4"); a, b = i[:, :-1].ravel(), i[:, 1:].ravel()
    out = Figure(p.reshape(-1, 3), np.repeat(T.reshape(-1, 3), 2, 0), s.reshape(-1, 6), np.stack((a, a+1, b, b, a+1, b+1), 1).ravel()); out.alive = 11; return out


def shades(color, n, rng, spread=.16, light=.06):
    """Neighbours differ a little, and a few strands catch the light."""
    c = np.asarray(color, float)*np.exp(rng.normal(0, spread, (n, 1))+rng.normal(0, .04, (n, 3))); c[rng.random(n) < light] *= 1.7; return np.clip(c, 0, .9)


COATS = dict(fur=dict(grow="fur",on="hide",length=2), feathers=dict(grow="fur",on="wing",length=6,vane=1.2,width=.08),
             scales=dict(grow="fur",on="hide",length=1,vane=.9,fringe=0,tuft=0))


def fur(clay, mesh, part, color=None, *, length=2., lie=(0, 1, -.35), count=None, width=.02, vane=0., spread=.35, curl=0., bare=None, seed=11):
    """Grow fur or feathers in the painted colours. Give lie for direction, vane across a feather and width of each rib in cm."""
    rng = np.random.default_rng(seed); p, _, s, i = mesh; t = i.reshape(-1, 3); area = np.linalg.norm(np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]), axis=1).sum()/2
    if width<=0 or length<=0:
        raise ValueError("Give positive length and width, for instance length 2 and width .02")
    count = max(1,int(count or 2*area/(length*max(width,vane))))
    ribs = max(1,round(vane/width)) if vane else 0
    if count*(1+2*ribs)*7>ROOM:
        raise ValueError(f"The coat exceeds room for {ROOM} points. Give fewer roots or a wider strand, for example count 12000 and width .05")
    r, n = scatter(mesh, count, rng); K = 7; u = np.linspace(0, 1, K)[None, :, None]; lie = np.asarray(lie, float); way = norm(lie-(n @ lie)[:, None]*n+rng.normal(0, spread*.5, (count, 3)))
    clump = r[rng.integers(0, count, max(1, count//14))]; near = clump[cKDTree(clump).query(r, workers=hands())[1]]-r; long = length*rng.uniform(.65, 1.1, (count, 1, 1))
    if bare: long *= np.clip(bare(r)/(1.05*length), .72 if vane else .1, 1)[:,None,None]
    path = r[:, None]+long*(way[:, None]*(.80*u+.12*u*u)+n[:, None]*(.52*u-.34*u*u))+near[:, None]*(.08 if vane else .45)*u**1.5
    if curl: a = np.cross(way, n); turn = 6.283*u*curl+rng.uniform(0, 6.283, (count, 1, 1)); path = path+(a[:, None]*np.sin(turn)+n[:, None]*np.cos(turn))*u*length*.12
    path[..., 2] = np.maximum(path[..., 2], p[:, 2].min())
    ink = s[cKDTree(p).query(r)[1],:3] if color is None else np.asarray(color)
    ink = np.clip(ink*np.exp(rng.normal(0,.14,(count,1))),0,.95)
    if vane:
        # Split the vane into ribs on either side of the shaft, all carried by the same root.
        a = np.linspace(-1,1,2*ribs+1)[None,:,None,None]
        fan = vane*np.sin(np.pi*u)**.72
        across = norm(np.cross(way,n))[:,None,None]
        path = path[:,None]+fan*(.5*a*across+abs(a)*(.31*way[:,None,None]-.14*n[:,None,None]))
        ink = ink[:,None]*(.79+.48*(a[:,:,0]==0)+.21*a[:,:,0]+rng.normal(0,.07,(count,len(a[0]),1)))
        path,ink = path.reshape(-1,K,3),ink.reshape(-1,3)
    return ribbons(path,width*rng.uniform(.8,1.2,len(path)),ink[:,None]*(.62+.5*u),taper=(1,.9,.6,.12))


def dappled(p, size, share, seed=1):
    """1 on soft round spots about `size` across that cover near `share` of a surface."""
    q = p/size; low = np.floor(q-.5).astype("i8"); out = np.zeros(len(p))
    for i in range(8):
        c = low+[i & 1, i >> 1 & 1, i >> 2]; h = (c*[73856093, 19349663, 83492791]).sum(1)+seed*2654435761
        dice = np.stack([((h*k) >> 17 & 1023)/1023 for k in (2246822519, 3266489917, 668265263, 374761393)], 1)
        out = np.maximum(out, (dice[:, 3] < min(1., 1.8*share))*smooth_(.56, .34, np.linalg.norm(q-c-.5-(dice[:, :3]-.5)*.7, axis=1)))
    return out


def painted(color, marks, p, no, on):
    """Lay the marks of a coat over its colours in turn. A mark is a color and the places it keeps: `on` the parts
    named, `near` [x,y,z,radius], on skin that `face`s a way, `below` a height, in `spots` or `stripes` so many cm
    wide. Places given together must all hold. `share` of them is covered and `soft` blurs their edges."""
    for k, m in enumerate(marks):
        soft = m.get("soft", .5); w = np.ones(len(p))*m.get("cover", 1)
        if "on" in m: w *= smooth_(.5-.45*soft-.02, .5+.45*soft+.02, on[:, k])
        if "near" in m: *at, r = m["near"]; w *= smooth_(r*(1+soft), r*(1-.6*soft), np.linalg.norm(p-at, axis=1))
        if "face" in m: w *= smooth_(.45-.6*soft-.05, .45+.3*soft+.05, no @ norm(np.asarray(m["face"], float)))
        if "below" in m: z = m["below"]; w *= smooth_(z*(1+.3*soft)+.002, z*(1-.3*soft)-.002, p[:, 2])
        if "spots" in m: size = m["spots"]/100; w *= dappled(p+.22*size*np.sin(p[:, [1, 2, 0]]*9/size), size, m.get("share", .4), k+1)
        if "stripes" in m:
            size = m["stripes"]/100; along = p @ norm(np.asarray(m.get("along", (0, 1, 0)), float))
            wave = np.cos(6.283*along/size+.9*np.sin(p @ [2.3, 4.1, 6.7]/size)+.4*np.sin(p @ [7.9, -3.1, 2.2]/size))
            edge = np.cos(np.pi*m.get("share", .4)); w *= smooth_(edge-.5*soft-.02, edge+.5*soft+.02, wave)
        color = color+(np.asarray(m["color"], float)-color)*w[:, None]
    return color


def pelt(p, no, tri, field, rows, px, seed=11):
    """Grow what shows of a coat: strands, or broad pieces lying on the skin. `field` says for every skin vertex how
    long, which way, how broad, curled, spread and tufted the coat is, its colours at root and tip, and whose it is.
    `px` is what one dot of the picture covers. Each strand carries the vertex it is rooted in."""
    L, d, broad, curl, spread, tuft, ink, tip, own = field
    rng = np.random.default_rng(seed); a, b, c = (p[tri[:, k]] for k in range(3)); area = np.linalg.norm(np.cross(b-a, c-a), axis=1)/2
    Lt, bt, whose = L[tri].mean(1), broad[tri].mean(1), own[tri[:, 0]]
    flat = bt >= .3; shows = Lt > np.where(flat, np.clip(5*px, .003, .008), np.clip(8*px, .0085, .012))      # shorter than that is only its sheen
    shows &= bt < .75                                                                     # and a scale lies too tight to stand off it
    skinned, skin_ = np.unique(tri), None
    for k in np.unique(whose[Lt >= .05]):
        # Long hair rooted under another part's skin would come out through it as stray wires, so only what shows grows.
        ids, other = np.flatnonzero((whose == k) & (Lt >= .05)), skinned[own[skinned] != k]
        if not len(other): continue
        c_ = (a[ids]+b[ids]+c[ids])/3; far, i = cKDTree(p[other]).query(c_); i = other[i]
        shows[ids[(far < .09) & (((c_-p[i])*no[i]).sum(1) < -.001)]] = False
    fine = float(np.clip(1.4*px, .0004, .0018))
    groups = [(shows & (whose == k), count, width) for k, (count, width) in rows.items() if count]
    rest = shows & ~np.isin(whose, [k for k, (count, _) in rows.items() if count])
    widths = np.array([rows.get(k, (0, 0))[1] or 0 for k in range(int(own.max())+1)])
    groups += [(rest & ~flat, None, None), (rest & flat, None, None)]
    for pick, count, width in groups:
        ids = np.flatnonzero(pick)
        if not len(ids): continue
        broad_ = flat[ids].mean() > .5
        if broad_:
            wide = bt[ids]*Lt[ids]; weight = area[ids]/(Lt[ids]*wide); n = int(count or min(2.2*weight.sum(), 20000))
        else:
            weight = area[ids]/np.maximum(Lt[ids], .01)
            n = int(count or min(.7*weight.sum()/fine, 60000))
            # Near the lens a lock drawn with thick strands is drawn with more and finer ones.
            split = max(1., min(2.5, width/max(1.8*px, 1e-9))) if count and width else 1.
            n = int(n*split)
        n = max(n, 1); total = np.cumsum(weight)
        k = ids[np.searchsorted(total, rng.random(n)*total[-1]).clip(max=len(ids)-1)]
        u_, v_ = rng.random((2, n)); over = u_+v_ > 1; u_[over], v_[over] = 1-u_[over], 1-v_[over]
        w3 = np.stack((1-u_-v_, u_, v_), 1); corner = tri[k]; root = corner[np.arange(n), w3.argmax(1)]
        at = lambda x: (x[corner]*(w3 if x.ndim == 1 else w3[..., None])).sum(1)
        r, nr, way, long = at(p), norm(at(no)), norm(at(d)), at(L)*rng.uniform(.75, 1.2, n)
        way = norm(way+rng.normal(0, 1, (n, 3))*(at(spread)*(.3 if broad_ else .5))[:, None])
        if not count: way = norm(way-nr*np.minimum(0, (way*nr).sum(1))[:, None])
        most = float(np.percentile(long, 92)); K = 4 if broad_ or .035 < most <= .08 else 7 if most > .08 else 3; u = np.linspace(0, 1, K)
        lift = (.2 if broad_ else .24+.5*at(spread))[..., None] if not broad_ else np.full((n, 1), .2)
        if broad_: r = r+nr*(.0006+.04*long)[:, None]
        path = r[:, None]+long[:, None, None]*(way[:, None]*(.92*u+.08*u*u)[None, :, None]+nr[:, None]*(lift*(u-.62*u*u)[None])[:, :, None])
        fall = np.clip(long/.1, .05, .7)*(0 if broad_ else 1)
        path[..., 2] -= (long*fall)[:, None]*(u*u)*.6
        kink = at(curl)
        if kink.any() and not broad_:
            side = np.cross(way, nr); turn = 6.283*u[None]*kink[:, None]+rng.uniform(0, 6.283, (n, 1))
            path = path+(side[:, None]*np.sin(turn)[..., None]+nr[:, None]*np.cos(turn)[..., None])*(u[None, :]*long[:, None]*.12*np.minimum(1, kink)[:, None])[..., None]
        if not broad_:
            guides = rng.choice(n, max(1, n//14), replace=False); g = guides[cKDTree(r[guides]).query(r)[1]]
            path = path+(path[g]-path)*(at(tuft)[:, None]*u*u)[..., None]
        hang = np.flatnonzero(long >= .05)
        if len(hang) and not broad_:
            # Long hair lies over whatever it falls against, so a mane is a sheet on the neck and not wire through it.
            if skin_ is None: skin_ = cKDTree(p[skinned])
            far, i = skin_.query(path[hang])
            i = skinned[i]
            path[hang] += no[i]*(np.maximum(0, .004+.012*u[None]-((path[hang]-p[i])*no[i]).sum(2))*(far < .09)*np.minimum(1, 4*u[None]))[..., None]
        short = long < .05
        under = np.minimum(0, ((path-r[:, None])*nr[:, None]).sum(2)-.0004*u)*short[:, None]
        path = path-under[..., None]*nr[:, None]
        path[..., 2] = np.maximum(path[..., 2], .002)
        dice = np.exp(rng.normal(0, .12, (n, 1, 1)))
        colour = np.clip((at(ink)[:, None]*.8+(at(tip)-at(ink)*.8)[:, None]*(u**1.3)[None, :, None])*dice, 0, .95)
        if broad_:
            wide = at(broad)*long
            out = ribbons(path, wide*rng.uniform(.85, 1.15, n), colour, taper=(.55, 1, .85, .25), scale=1, finish=-19, flat=nr)
        else:
            auto = np.clip(.9*weight.sum()/n, .0003, .0028) if not count else fine
            thick = np.where(widths[own[root]] > 0, widths[own[root]]/split, auto)
            out = ribbons(path, thick*rng.uniform(.8, 1.25, n), colour, taper=(1, .9, .6, .08), scale=1, finish=-19)
        out.surface[:, 3] = np.repeat(root, 2*K)
        yield out, np.repeat(root, 2*K)


# Where the hair begins, as a height above the pupils for every direction from the face (0) round to the nape (180).
LINE = np.array([(0, 6.0), (14, 5.95), (28, 5.45), (40, 4.45), (51, 3.9), (62, 3), (68, 1.2), (73, -1.5), (82, -1.7), (86, .8), (97, 1.75), (106, .65), (111, -1.7), (119, -4.9), (138, -6.5), (160, -7.3), (180, -7.2)])


def above_line(p):
    """How far above the hairline points of the head are, in the head's own frame."""
    a = np.degrees(np.arctan2(np.abs(p[:, 0]), -p[:, 1])); return p[:, 2]-np.interp(a, LINE[:, 0], LINE[:, 1])


def smooth_(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)


def aside(p):
    """True off the ears, for points in the head's own frame. No hair grows on them."""
    return ~((np.abs(p[:, 0]) > 6.5) & (p[:, 1] > -.7) & (p[:, 1] < 2.6+.25*np.clip(p[:, 2], -4, 2)) & (p[:, 2] < 1.9))


def scalp(looks, p, color, o=(0, 0, EYES), strength=.75, hairline=0, recession=0):
    """The skin under the hair takes some of its colour, fading out at the hairline."""
    q = p-np.asarray(o, float); a = strength*np.clip((above_line(q)-retreat(q,hairline,recession))/1.6, 0, 1)*(q[:, 2] > -7)*(np.abs(q[:, 0]) < 7.8); a = (a*a*(3-2*a))[:, None]*1.; out = looks.copy(); out[:, :3] = looks[:, :3]*(1-a)+np.asarray(color)*1.4*a; return out


def stubbled(looks, p, color, o=(0, 0, EYES), strength=.26):
    """Shaved skin keeps a shadow of the beard."""
    a = strength*shaved(p-np.asarray(o, float))[:, None]; out = looks.copy(); out[:, :3] = looks[:, :3]*(1-a)+(np.asarray(color)*1.1+.012)*a; return out


CHIN = np.array([(0, -4.5), (13, -4.7), (22, -5.5), (36, -5.5), (50, -4.6), (62, -3.5), (74, -2.0), (84, -.4), (85, -30), (180, -30)])


def shaved(q):
    """How much beard a place on the face has, 0 to 1, in the head's own frame. The lips stay clear."""
    a = np.degrees(np.arctan2(np.abs(q[:, 0]), -q[:, 1]-.5)); top = np.clip((np.interp(a, CHIN[:, 0], CHIN[:, 1])-q[:, 2])/1.1, 0, 1); low = np.clip((q[:, 2]+12.6+.05*a)/1.6, 0, 1)
    lips = np.clip((np.hypot(q[:, 0]/2.55, (q[:, 2]+6.7)/1.12)-1)/.25, 0, 1); return top*low*np.where(q[:, 1] < -6, lips, 1)*np.clip((84-a)/14, 0, 1)*np.where(q[:, 2] < -9.5, np.clip((62-a)/22, 0, 1), 1)


def retreat(q,hairline,recession):
    return hairline+recession*smooth_(-1,-6,q[:,1])*(1.3+2*np.sin(q[:,0]*.39)**2)


def locked(lines, rng, *, count=2600, twist=.8, points=26):
    """Strands along drawn locks. A lock is [[x, y, z, radius], ...] from root to tip, a little twisted and thin at its end."""
    out, wide = [], []
    for line in lines:
        q = smooth_line(np.array([[*p, *([.5] if len(p) < 4 else [])] for p in line], float), 12); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1))]; u = np.linspace(0, 1, points)
        r = np.interp(u, s/s[-1], q[:, 3]); n = max(12, int(count*min(1.6, (q[:, 3].max()/.6)**1.5))); long = rng.uniform(.86, 1.03, n); at = np.clip(u[None]*long[:, None], 0, 1); mid = np.stack([np.interp(at, s/s[-1], q[:, k]) for k in range(3)], -1)
        d = np.gradient(np.stack([np.interp(u, s/s[-1], q[:, k]) for k in range(3)], -1), axis=0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9); a = np.empty_like(d); a[0] = np.cross(d[0], [.3, .5, .81]); a[0] /= np.linalg.norm(a[0])
        for k in range(1, points): a[k] = a[k-1]-d[k]*(a[k-1] @ d[k]); a[k] /= np.linalg.norm(a[k])
        b = np.cross(d, a); turn = rng.uniform(0, 6.283, (n, 1))+twist*6.283*u[None]*s[-1]/30; far = np.sqrt(rng.random((n, 1)))*(1+.22*np.sin(3*turn[:, :1]+1))*r[None]; stray = np.cumsum(rng.normal(0, .02, (n, points, 3)), 1)*np.clip(r.max(), .1, .6)*u[None, :, None]
        out.append(mid+(far*np.cos(turn))[..., None]*a[None]+(far*np.sin(turn)*.62)[..., None]*b[None]+stray); wide.append(rng.uniform(.8, 1.25, n))
    return np.concatenate(out), np.concatenate(wide)


def guided(lines, roots, rng, *, wave=.5, loose=1., points=48):
    """Strands from the skin along the nearest drawn lines, [[x, y, z], ...] from root to tip. They gather in locks of
    their own width and length, bend together and thin out towards their ends."""
    u = np.linspace(0, 1, points); drawn = []
    for l in lines:
        q = smooth_line(np.array(l, float), 12); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; drawn.append(np.stack([np.interp(u*s[-1], s, q[:, k]) for k in range(3)], -1))
    drawn = np.array(drawn); many = min(len(roots), 520); near = min(4, len(drawn)); own = roots[rng.choice(len(roots), many, replace=False)]
    far, i = cKDTree(drawn[:, 0]).query(own, near); far, i = far.reshape(many, near), i.reshape(many, near); w = 1/(far+.35)**2.2; w /= w.sum(1, keepdims=True)
    lock = (drawn[i]*w[..., None, None]).sum(1); lock += (own-lock[:, 0])[:, None]*(1-.3*smooth_(0, .45, u))[None, :, None]+rng.normal(0, .7, (many, 1, 3))*smooth_(.05, .6, u)[None, :, None]
    def frame(q):                                               # of the lock at large, else its strands flip over in a tight bend
        for _ in range(60): q = np.concatenate((q[:, :1], (q[:, :-2]+2*q[:, 1:-1]+q[:, 2:])/4, q[:, -1:]), 1)
        t = np.gradient(q, axis=1); t /= np.maximum(np.linalg.norm(t, axis=2, keepdims=True), 1e-9); a = np.empty_like(t); a[:, 0] = np.cross(t[:, 0], [.3, .5, .81])
        for k in range(1, points): a[:, k] = a[:, k-1]-t[:, k]*(a[:, k-1]*t[:, k]).sum(1, keepdims=True); a[:, k] /= np.maximum(np.linalg.norm(a[:, k], axis=1, keepdims=True), 1e-9)
        a[:, 0] = a[:, 1]; return a, np.cross(t, a)
    # Locks side by side bend nearly in step, a long one in several bows.
    long = np.linalg.norm(np.diff(lock, axis=1), axis=2).sum(1)[:, None]; a, b = frame(lock); turn = 6.283*u*long/rng.uniform(9, 15, (many, 1))+np.sin(own@[.5, .3, .4])[:, None]+rng.normal(0, .5, (many, 1)); bow = wave*rng.uniform(.7, 2, (many, 1))*smooth_(1, 12, u*long)
    lock += (bow*np.sin(turn))[..., None]*a+(.55*bow*np.cos(turn))[..., None]*b
    a, b = frame(lock); pick = cKDTree(own).query(roots+rng.normal(0, .12, roots.shape))[1]; n = len(roots); wisp = pick*9+rng.integers(0, 9, n); m = many*9; fly = rng.random((n, 1))<.06*loose
    # Each lock holds nine wisps, each wisp its strands.
    wide = np.exp(rng.normal(-.05, .6, (many, 1))).clip(.3, 2.5)[pick]; at = rng.uniform(0, 6.283, (m, 1))[wisp]+1.6*u; own_ = rng.uniform(0, 6.283, (n, 1))+2.2*u; r = np.interp(u, [0, .5, .8, 1], [.7, .62, .55, .3])*wide*rng.uniform(.35, 1, (m, 1))[wisp]; e = np.interp(u, [0, .2, .6, 1], [.35, .22, .15, .04])*wide*np.sqrt(rng.random((n, 1)))*np.where(fly, 3, 1)
    path = lock[pick]+(r*np.cos(at)+e*np.cos(own_))[..., None]*a[pick]+(.6*r*np.sin(at)+.8*e*np.sin(own_))[..., None]*b[pick]
    path += (roots-path[:, 0])[:, None]*(1-smooth_(0, .22, u))[None, :, None]
    cut = (1-.36*rng.random((m, 1))**1.5)[wisp]*(1-.42*rng.random((n, 1))**1.6); k = np.clip(cut*u*(points-1), 0, points-1.001); i = k.astype(int); f = (k-i)[..., None]; row = np.arange(n)[:, None]
    return path[row, i]*(1-f)+path[row, i+1]*f, np.where(fly[:, 0], .6, 1), np.exp(rng.normal(0, .12, many)[pick]+rng.normal(0, .12, m)[wisp])


def streaked(x, seed=0.):
    """Lighter and darker lines side by side, never quite the same: about 1, for a place `x` across the hair."""
    line = lambda f, sharp, k: np.maximum(np.sin(x*f+k*seed+1.9*np.sin(x*f*.23+seed+k)), 0)**sharp
    return 1+.20*np.sin(x*3+seed)+.07*np.sin(x*29+seed*5)+.75*line(7.3, 16, 2)+.45*line(13.1, 12, 5)-.38*line(5.7, 7, 3)


def sheet(q, rng, *, points=26):
    """Strands laid side by side between lines drawn from root to tip, one line alone being a wisp. `bulge` rounds the middle up off `out`."""
    from scipy.interpolate import CubicSpline
    u = np.linspace(0, 1, points); lines = []
    for l in q["lines"]:
        a = smooth_line(np.array(l, float), 12); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]; lines.append(np.stack([np.interp(u*s[-1], s, a[:, k]) for k in range(3)], -1))
    lines = np.array(lines); seed = float(rng.uniform(0, 6.283)); length = np.linalg.norm(np.diff(lines[0], axis=0), axis=1).sum()
    if len(lines) == 1:
        r = float(q.get("wide", .14)); n = max(24, int(900*r)); a = rng.uniform(0, 6.283, (n, 1, 1)); far = np.sqrt(rng.random((n, 1, 1)))*r*np.interp(u, [0, .3, 1], [.8, 1, .12])[None, :, None]; t = np.gradient(lines[0], axis=0); x = np.cross(t, [.3, .5, .81]); x /= np.linalg.norm(x, axis=1, keepdims=True); y = np.cross(t, x); y /= np.linalg.norm(y, axis=1, keepdims=True)
        return lines[0][None]+far*(np.cos(a)*x+np.sin(a)*y), rng.uniform(.8, 1.2, n), np.full(n, 1.35)
    across = np.linalg.norm(np.diff(lines, axis=0), axis=2).sum(0).max(); n = int(q.get("count", 620*across)); v = np.sort(rng.uniform(-1, 1, n)); at = CubicSpline(np.linspace(-1, 1, len(lines)), lines, bc_type="natural")(v) if len(lines) > 2 else lines[0]+(lines[1]-lines[0])*(v[:, None, None]*.5+.5)
    t = np.gradient(at, axis=1); wide = np.broadcast_to(lines[-1]-lines[0], at.shape); up = np.cross(t, wide); up /= np.maximum(np.linalg.norm(up, axis=2, keepdims=True), 1e-9); up *= np.sign((up*(at-np.asarray(q["middle"], float))).sum(2, keepdims=True)); full = np.sin(np.pi*np.clip(u*.9+.05, 0, 1))[None, :, None]
    lift = float(q.get("bulge", .3))*(1-v**2)[:, None, None]*full+rng.uniform(-.12, .04, (n, 1, 1))*full; rows = .10*np.sin(v*across*2.1+seed)[:, None, None]*full
    long = rng.uniform(.90, 1.02, n)[:, None]*u[None]; path = at+up*(lift+rows); path = path+(rng.normal(0, .05, (n, 1, 3))*u[None, :, None]); k = np.clip(long*(points-1), 0, points-1.001); i = k.astype(int); f = (k-i)[..., None]; row = np.arange(n)[:, None]
    return path[row, i]*(1-f)+path[row, i+1]*f, rng.uniform(.8, 1.25, n), np.clip(streaked(v*across*.5, seed)+.60*np.abs(v)**14, .35, 2)


def clear(clay, path, gap, parts=("skin",)):
    """Push strands out of the body."""
    q = path.reshape(-1, 3).copy(); K = path.shape[1]; free = np.tile(np.arange(K) > 1, len(path))
    for part in parts:
        d = clay.distance(part, q, 1.5); m = np.flatnonzero((d < gap) & free)
        if len(m): n, far = slope(clay, part, q[m].astype("f4")); q[m] += n*(gap-far)[:, None]
    return q.reshape(path.shape)


def faced(clay, part, q):
    """Points of the front view on a face, and the way out of it there."""
    hit = clay.snap(part, FRONT, q); n, far = slope(clay, part, hit)
    if len(q) and np.median(np.abs(far)) > 1: raise ValueError(BARE)
    return hit, n


def brows(clay, color, o=(0, 0, EYES), seed=5, count=2600, thick=1., volume=1., width=.0098, part="skin"):
    rng = np.random.default_rng(seed); path, tone = [], []; o = np.asarray(o, float); K = 9; u = np.linspace(0, 1, K)
    for s in (-1, 1):
        t = np.sort(rng.beta(1.05, 1.1, count)); arch = 1-min(1., (thick-1)/.45); mid = np.stack((np.interp(t, [0, .3, .62, 1], [1.4, 2.5, 3.85, 5.3]), np.interp(t, [0, .15, .3, .46, .62, .8, 1], np.array([1.12, 1.24, 1.36, 1.46, 1.50, 1.34, .96])+arch*np.array([-.02, .03, .13, .23, .33, .28, .06]))), 1); wide = thick*np.interp(t, [0, .12, .5, .8, 1], [.26, .40, .37, .23, .05])*volume; mid[:, 1] -= .1*(thick-1)*2
        v = np.clip(rng.normal(0, .5, count), -1, 1); root = mid+np.stack((-.12*v, v*wide+.10*arch), 1); a = np.radians(np.interp(t, [0, .15, .5, 1], [78, 50, 20, -16])-22*v*np.interp(t, [0, .3, 1], [.3, 1, .6])+rng.normal(0, 7, count)); long = np.interp(t, [0, .3, .8, 1], [.50, .74, .68, .48])*rng.uniform(.7, 1.1, count)
        bend = np.radians(rng.normal(-24, 8, count))[:, None]*u; ang = a[:, None]+bend; step = np.stack((np.cos(ang), np.sin(ang)), -1)*(long/(K-1))[:, None, None]; q = root[:, None]+np.cumsum(step, 1)-step[:, :1]
        hit, n = faced(clay, part, np.column_stack((q[..., 0].ravel()*s+o[0], q[..., 1].ravel()+o[2]))); rise = (.012+.085*np.sin(np.pi*np.clip(u*.8, 0, 1))[None]*rng.uniform(.5, 1.3, (count, 1))).ravel(); path.append((hit+n*rise[:, None]).reshape(count, K, 3)); tone.append(shades(color, count, rng))
    return ribbons(np.concatenate(path), width, np.concatenate(tone), taper=(.8, 1, .7, .15), finish=-11.4)


FRONT = tuple(np.array(v, float) for v in ((0, 1, 0), (1, 0, 0), (0, 0, 1)))


def lashes(clay, color, o=(0, 0, EYES), seed=7, long=1., part="skin"):
    from .human import EYE
    rng = np.random.default_rng(seed); out = []; wide = []; scale = long; o = np.asarray(o, float); K = 10; u = np.linspace(0, 1, K)[None, :, None]; E = np.array(EYE)
    for s in (-1, 1):
        for line, n, long, up, lift in ((E[1:7], 170, .50, 1, .03), (np.vstack((E[6:], E[:1]))[::-1], 70, .24, -1, -.05)):
            t = np.sort(rng.random(n)); x = np.interp(t, np.linspace(0, 1, len(line)), line[:, 0]); z = np.interp(t, np.linspace(0, 1, len(line)), line[:, 1])+lift+rng.uniform(0, .05, n)*up
            hit, _ = faced(clay, part, np.column_stack((x*s+o[0], z+o[2]))); l = long*np.interp(t, [0, .25, .75, 1], [.45, .75, 1.12, 1.2])*rng.uniform(.6, 1.1, n)*scale
            fan = (x-3.0)/1.4*.62+rng.normal(0, .10, n); fan += .72*(np.round(fan*11)/11-fan); d = norm(np.stack((s*fan, np.full(n, -1.), np.full(n, -.12 if up > 0 else -.35)), 1)); curve = np.stack((0*l, .18*l, up*np.where(up > 0, .70, .25)*l), 1)
            q = hit[:, None]+d[:, None]*l[:, None, None]*u+curve[:, None]*u**2.2; out.append(q); wide.append(np.full(n, .0105 if up > 0 else .0055))
    q = np.concatenate(out); return ribbons(q, np.concatenate(wide), shades(np.asarray(color)*.16, len(q), rng), taper=(1, .95, .6, .08), finish=-11.4)


def brow(a,m):
    return 1.46+.39*np.sin((a-1.72)*1.04)+.44*(m["arch"]-1)


@cache
def forehead():
    from scipy.spatial import Delaunay
    from .head import kit
    b = kit()[0][:9409]
    front = np.flatnonzero((b[:,1]<-4)&(b[:,2]>EYES+.42))
    return front,Delaunay(b[front][:,[0,2]])


def fringe(p,w,m,j,add):
    from scipy.sparse import csr_matrix
    from .head import detail
    rng = np.random.default_rng(w["seed"])
    front,patch = forehead()
    count,u = (410,76)[j],np.linspace(0,1,6)
    sign = rng.choice([-1,1],count)
    a = rng.uniform(1.13,4.72,count)
    along = a[:,None]+rng.uniform(.6,.99,(count,1))*u
    thick = rng.normal(0,.14,(count,1))*np.clip(m["brow"],.45,1.8)
    z = brow(along,m)+thick*(1.53-.23*along)+(.27-.07*a[:,None]+rng.normal(0,.074,(count,1)))*u
    line = np.stack((sign[:,None]*along,z+EYES),2).reshape(-1,2)
    # Carry every point of a strand on its triangle, including when the brow lifts.
    i = patch.find_simplex(line)
    i[i<0] = patch.find_simplex(np.clip(line[i<0],[-4,EYES+1],[4,EYES+3]))
    tri = patch.transform[i]
    uv = np.einsum("nij,nj->ni",tri[:,:2],line-tri[:,2])
    ids = front[patch.simplices[i]]
    weights = np.maximum(0,np.column_stack((uv,1-uv.sum(1))))
    weights /= weights.sum(1,keepdims=True)
    guide = detail("lashes")
    row = rng.integers(0,len(guide),count)
    v = (np.arange(count)+rng.random(count))*16/count+1
    a,c = guide[row,v.astype(int)],guide[row,v.astype(int)+1]
    # Let the lid steer both ends through a blink. Bow the shaft out of the eye.
    top = (row%6<3)[:,None]
    tip = u*rng.uniform(.48,.96,(count,1))*np.where(top,1,.48)
    end = np.where(v%1<.5,a[:,-1],c[:,-1])
    ids = np.vstack((ids,np.repeat(np.column_stack((a[:,0],c[:,0],end)),6,0)))
    side = (1-tip)*(v[:,None]%1)
    weights = np.vstack((weights,np.stack((1-tip-side,side,tip),2).reshape(-1,3)))
    M = csr_matrix((weights.ravel().astype("f4"),ids.ravel(),np.arange(len(ids)+1)*3),shape=(len(ids),len(p)))
    path = (M@p).reshape(-1,6,3)
    path[:count,:,1] -= .014+.026*np.sin(u*np.pi)
    path[count:] += (p[c[:,-1]]-p[a[:,-1]])[:,None]*((v%1-(v%1>=.5))[:,None]*tip)[:,:,None]
    path[count:,:,1] -= .026+.39*u*(1-u)
    path[count:,:,2] += top*u*(.34*u-.17)
    tone = np.minimum([.19,.16,.14],w["hair"]["tone"])*.76+.19*pigment(w["skin"]["color"])
    dye = tone[None]*rng.uniform(.64,1.18,(len(path),1))
    dye[count:] *= np.where(top,.24,.68)
    f = ribbons(path,np.repeat([.012,.008],count)*(1+j*.5),dye)
    f.normals = norm(f.normals+rng.normal(0,.11,(len(path),3)).repeat(12,0)).astype('f4')
    add(f.positions*100,f.corners,f.surface[:,:3],2,-11.4,f.surface[:,3:5],f.normals)
    return M


HAIR = dict(bob=dict(length=22,curl=.14,volume=.95,blunt=.94), fade=dict(length=7,curl=.28,shaved=.99),
    buzz=dict(length=.65,curl=.1), afro=dict(length=12,curl=1.24,volume=1.58), locs=dict(length=29,curl=.28,clump=1),
    cornrows=dict(length=9,rows=11,clump=.8,curl=0,volume=.5,loose=.28), braid=dict(length=33,braid=True,curl=.1),
    ponytail=dict(length=29,ponytail=[0,10,161],curl=.25), bun=dict(length=16,bun=[0,8,165,4],curl=.2),
    undercut=dict(length=13,shaved=1,sweep=1,curl=.16), bedhead=dict(length=9,curl=.56,loose=2.7,volume=1.6),
    wig=dict(length=25,grey=.98,part=0,curl=.77,clump=.83,volume=1.5), mane=dict(length=38,curl=.48,volume=1.45),
    moustache=dict(length=5,curl=.35,moustache=2.3), beard=dict(length=8,curl=.3,beard=5), stubble=dict(length=3,curl=.1,stubble=1),
    coiled=dict(length=14,curl=1.32,volume=1.15),cropped=dict(length=3,shaved=.88),shaved=dict(length=.45),
    knot=dict(length=13,bun=[0,10,161,4]),tied=dict(length=25,ponytail=[0,10,159]),braided=dict(length=32,braid=True))
HAIR.update({"judge's wig":HAIR["wig"],"full beard":HAIR["beard"]})


def line(q,h):
    x,y,z = q.T
    return above_line(q)-retreat(q,h.get("hairline",0),h.get("recession",0))+.16*np.sin(2*x+y)+.1*np.sin(5*y-4*x)


def beard(clay,mesh,color,o=(0,0,EYES),*,length=.12,count=26000,seed=9,moustache=None,grey=0,width=.015):
    rng = np.random.default_rng(seed)
    r,n = scatter(mesh,count,rng,lambda p: shaved(p-o)>.01)
    x,y,z = (r-o).T
    upper = smooth_(-6.8,-5.9,z)*smooth_(3,1.85,abs(x))
    size = length+upper*((min(length,2.3) if moustache is None else moustache)-length)
    keep = (rng.random(len(r))<shaved(r-o))&(size>.005)
    r,n,size = r[keep],n[keep],size[keep,None,None]
    u = np.linspace(0,1,6 if max(length,moustache or 0)<.6 else 12)[None,:,None]
    way = xyz(upper*np.tanh(x*3)*1.45-.24*x*(1-upper),.1,-1)[keep]
    way = norm(way-.82*n*(n*way).sum(1,keepdims=True)+rng.normal(0,.19,r.shape))
    run = size*rng.uniform(.57,1.17,size.shape)*u
    path = r[:,None]+way[:,None]*run+n[:,None]*(1-np.exp(-run))*(1.2-.56*u)
    path += np.cross(n,way)[:,None]*np.sin(run*3.7)*.11*u
    ink = np.where(rng.random((len(r),1))<grey,[.38,.36,.33],color)
    return ribbons(path,width*rng.uniform(.8,1.25,len(r)),shades(ink,len(r),rng)[:,None]*(.57+.57*u),finish=-11.4)


def skinned(F,low,step):
    """The surface where a field crosses zero: a point in every cell it runs through, and a pair of triangles over every edge."""
    inside = F<0
    n = np.array(F.shape)
    corner = np.stack(np.meshgrid([0,1],[0,1],[0,1],indexing="ij"),-1).reshape(-1,3)
    count = sum(inside[tuple(slice(c,n[k]-1+c) for k,c in enumerate(q))].astype("i1") for q in corner)
    cell = np.argwhere((count>0)&(count<8))
    ids = np.full(n-1,-1); ids[tuple(cell.T)] = np.arange(len(cell))
    total,at = np.zeros(len(cell)),np.zeros((len(cell),3))
    for i,a in enumerate(corner):
        for b in corner[i+1:]:
            if np.abs(a-b).sum()!=1: continue
            x,y = F[tuple((cell+a).T)],F[tuple((cell+b).T)]
            cut = np.flatnonzero((x<0)!=(y<0))
            t = x[cut]/(x[cut]-y[cut])
            at[cut] += a+t[:,None]*(b-a); total[cut] += 1
    tri = []
    for k in range(3):
        a,b = np.eye(3,dtype=int)[[(k+1)%3,(k+2)%3]]
        lo = inside[tuple(slice(1 if i!=k else 0,n[i]-1) for i in range(3))]
        hi = inside[tuple(slice(1,n[i]-1) if i!=k else slice(1,n[i]) for i in range(3))]
        for way in (0,1):
            e = np.argwhere(lo&~hi if way else ~lo&hi)+1-np.eye(3,dtype=int)[k]
            q = np.stack([ids[tuple((e-d).T)] for d in (0*a,a,a+b,b)],1)
            if not way: q = q[:,::-1]
            q = q[(q>=0).all(1)]
            tri.append(q[:,[0,1,2,0,2,3]].reshape(-1,3))
    return low+step*(cell+at/total[:,None]),np.concatenate(tri)


def across(p,t,g,lie,part):
    """How far across the hair each point of its body is: a number that changes from strand to strand and never along one."""
    from scipy.sparse import csr_matrix,identity
    from scipy.sparse.linalg import splu
    side = np.cross(g,lie)*np.tanh(1.5*(p[:,0:1]-part))           # both ways from the part, to meet behind
    a,b = np.concatenate((t[:,:2],t[:,1:],t[:,[2,0]])).T
    d = p[b]-p[a]; along = ((d*(lie[a]+lie[b])).sum(1)/2)**2; w = .15+2*along/np.maximum((d*d).sum(1),1e-9)
    G = csr_matrix((np.r_[-w,w],(np.tile(np.arange(len(a)),2),np.r_[a,b])),shape=(len(a),len(p)))
    return splu((G.T@G+1e-4*identity(len(p))).tocsc()).solve(G.T@(w*(d*(side[a]+side[b])).sum(1)/2))


def mass(mesh,spine,radius,thick,step):
    """All the hair on a head as one closed body: what lies within `radius` of a guide, or within `thick` of the scalp.
    Gives its points, triangles, ways out and nearest guides, and a function that lays points on it."""
    from scipy.ndimage import binary_dilation,gaussian_filter,map_coordinates
    from scipy.sparse import csr_matrix
    fine = max(1,int(np.ceil(np.linalg.norm(np.diff(spine,axis=1),axis=2).max()/.9)))
    K = spine.shape[1]; k = np.linspace(0,K-1,(K-1)*fine+1); i = np.minimum(k.astype(int),K-2); w = k-i
    line = (spine[:,i]*(1-w)[:,None]+spine[:,i+1]*w[:,None]).reshape(-1,3)
    wide = (radius[:,i]*(1-w)+radius[:,i+1]*w).ravel()
    skin,out = mesh[0],mesh[1]
    grown = skin[thick>-.9]
    low = np.minimum(line.min(0),grown.min(0))-2.5*step-1
    n = np.ceil((np.maximum(line.max(0),grown.max(0))+2.5*step+1-low)/step).astype(int)+1
    far = 1.2+1.8*step
    # Only cells near hair are asked.
    close = np.zeros(n,bool)
    close[tuple(((np.concatenate((line,grown))-low)/step+.5).astype(int).T)] = True
    close = binary_dilation(close,np.ones((3,3,3),bool),iterations=int(np.ceil((max(wide.max(),thick.max())+.3)/step))+1).ravel()
    q = low+step*np.stack(np.unravel_index(np.flatnonzero(close),n),1)
    team = hands() if step<1 else 1
    d,a = cKDTree(line).query(q,k=4,distance_upper_bound=far,workers=team)
    a = np.minimum(a,len(line)-1)
    d = np.where(np.isfinite(d),d-wide[a],far)
    tree = cKDTree(skin)
    e,b = tree.query(q,distance_upper_bound=3.2,workers=team)
    b = np.minimum(b,len(skin)-1)
    over = np.where(np.isfinite(e),((q-skin[b])*out[b]).sum(1)-thick[b],far)
    over = np.where((over<-2.4)|(thick[b]<-.9),far,over)
    soft = .28*step+.1
    F = -soft*np.log(np.exp(-np.minimum(d,far)/soft).sum(1)*.6+np.exp(-np.clip(over,-3,far)/soft))
    F,near = np.full(close.size,far),F
    F[close] = near
    F = gaussian_filter(F.reshape(n),.55,truncate=3)              # no single holes, and no crumbs
    p,t = skinned(F,low,step)
    edge = np.concatenate((t[:,:2],t[:,1:],t[:,[2,0]]))
    share = csr_matrix((np.ones(2*len(edge)),(np.r_[edge[:,0],edge[:,1]],np.r_[edge[:,1],edge[:,0]])),shape=(len(p),)*2)
    share = csr_matrix(share.multiply(1/np.maximum(1,share.sum(1))))
    p = .5*(p+share@p)
    slope_ = np.stack(np.gradient(F,step),0)
    def feel(p):
        at = ((p-low)/step).reshape(-1,3).T
        g = np.stack([map_coordinates(s,at,order=1,mode="nearest") for s in slope_],1)
        return map_coordinates(F,at,order=1,mode="nearest").reshape(p.shape[:-1]),norm(g).reshape(p.shape)
    # What lies on the skull itself is never seen.
    e,b = tree.query(p,workers=team)
    keep = (((p-skin[b])*out[b]).sum(1)>-.35)|(e>3)
    t = t[keep[t].any(1)]
    used,t = np.unique(t,return_inverse=True)
    return p[used],t.reshape(-1,3),feel,share[used][:,used],e[used],team


def clearance(w):
    return min((g["trim"] for g in w["wear"] if "trim" in g),default=None)


def under(p,trim,o=(0,0,EYES)):
    """Press hair inside the brim, in head coordinates."""
    if trim is not None:
        p[...,:2] *= 1-.21*smooth_(o[2]+trim-1,o[2]+trim+2,p[...,2:3])
        rad = np.hypot(p[...,0]/8.7,(p[...,1]-o[1]-.8)/10.6)[...,None]
        p[...,:2] *= np.maximum(1,rad)**-smooth_(o[2]+trim-6,o[2]+trim-.5,p[...,2:3])
        p[...,2] = np.minimum(p[...,2],o[2]+trim)
    return p


def comb(w,m,j):
    """Grow from the measured head after face(w,m,j,add). Return the head bone's mesh or None."""
    from .head import kit
    h,v = w["hair"],m["_vault"]
    trim = clearance(w)
    if trim==0 or h.get("density",1)<=0 or not (h.get("length",8) or h.get("bun") or h.get("locks")): return
    mesh = v,norm(v-[0,.8,EYES+1]),None,kit()[2][:22288]
    # What nobody said follows from who it is, near and far alike: where the part is, how open the forehead, and a fringe on one in eight.
    dice = np.random.default_rng(crc32(json.dumps([w["age"],round(w["height"],3),w["male"],h["length"],h.get("curl")]).encode())).random(5)
    old = float(np.clip((w["age"]-25)/45,0,1))
    fringe = dice[0]<.125 and not any(k in h for k in ("part","sweep","recession","hairline","rows","bun","ponytail")) and not h.get("braid") and h["length"]>5
    own = dict(part=.4,sweep=.1,recession=-1.1) if fringe else dict(
        part=float(np.select([dice[1]<.4,dice[1]<.75],[-3.2+dice[2],2.2+dice[2]],.8*dice[2]-.4)),sweep=.35+.6*float(dice[3]),
        hairline=.55,recession=.45+.35*float(dice[4])+(w["male"]>.5)*old*1.5*float(dice[2]))
    h = own|h
    if "ink" not in h: h = dict(h,ink=[1,1,1],tone=[1,1,1],grey=0)     # the crowd dyes it per person
    f = hair(None,mesh,h["ink"],seed=w["seed"],j=j,trim=trim,skin=pigment(w["skin"]["color"]) if "ink" in w["hair"] else None,**{k:v for k,v in h.items() if k!="color"})
    if f is not None: f.wind = w.get("wind",[0,0])
    return f


def hair(clay,mesh,color,o=(0,0,EYES),*,length=8,part=-1.9,volume=1,sweep=.45,curl=.25,clump=.55,blunt=0,
         loose=1,wet=0,shaved=None,rows=0,braid=False,bun=None,ponytail=None,locks=(),guides=(),sheets=(),streaks=0,
         count=None,width=None,seed=3,over=("skin",),j=0,trim=None,skin=None,**h):
    rng = np.random.default_rng(seed)
    curl = max(curl,0)
    coil = smooth_(.63,1.27,curl)
    gather = ponytail or ([0,10,157] if braid else None)
    many = count or round((7600,1260,108,23)[j]*(1+2*smooth_(5,0,length)/(1+j)**2))
    ribs = many
    if not clay: many = max(many,480)                            # the body needs its guides however few locks are drawn
    steps = 48 if guides else 26 if count or clay else (5,4,3,3)[j]+round((length*(.59+curl*.51+braid)+8*bool(bun))/(j+1)**2)
    if steps<2 or steps*many>ROOM:
        from .schema import Problem
        raise Problem("who.hair",f"Give positive lengths and stay within {ROOM} strand points. Reduce length or curl, for example {{length:30,curl:.6}}.")
    u = np.linspace(0,1,steps)[None,:,None]
    def scalp(v): return (above_line(v-o)>min(-.68,h.get("hairline",0)-.68))&aside(v-o)&(v[:,2]>o[2]-8)
    r,n = scatter(mesh,many,rng,scalp)
    rng = np.random.default_rng([seed,17])
    edge = line(r-o,h)
    x,y,z = (r-o).T
    split = x-part*np.clip((5-y)/12,0,1)+.09*np.sin(2*y)
    rope = smooth_(.7,1,clump)*(not (bun or gather))
    full = max(smooth_(3,16,length),coil,rope)                   # what is short lies close
    drawn = bool(bun or gather)                                  # drawn back, it starts sparse and fine at the line
    keep = rng.random(many)<smooth_(-.62,.19+1.2*drawn,edge)*(1-.8*np.exp(-(split/.13)**2)*smooth_(2,-3,y)*smooth_(2,7,length))
    if not length and not bun: keep[:] = False
    r,n,edge,split = r[keep],n[keep],edge[keep],split[keep]
    # A lock keeps its guide as the lens draws closer. Never average across the part.
    clump += (1-clump)*wet
    lead,guides = guides,0 if guides else min(len(r),round((475-388*smooth_(.68,1,clump))*(1+.7*coil)))
    if guides:
        rng = np.random.default_rng([seed,27])
        a = np.column_stack((r,2*np.sign(split)))
        pick = cKDTree(a[:guides]).query(a)[1]
        root,out = r[:guides],n[:guides]
        x,y,z = (root-o).T
        top,front = smooth_(1,9,z),smooth_(2,-6,y)
        side = np.tanh(split[:guides]*3)
        free,puff = loose*(1-.88*wet),volume*(1-.66*wet)
        if bun or gather:
            pins = np.reshape(bun or [*gather,0],(-1,4))
            at = pins[cKDTree(pins[:,:3]).query(root)[1]]
            t = np.clip(u/.57,0,1)
            centre = np.array(o)+[0,.9,1.4]
            p = root[:,None]*(1-t)+at[:,None,:3]*t-centre
            p += xyz(side*.8,0,1.5)[:,None]*np.sin(np.pi*t)
            rad = np.linalg.norm(p/[7.7,9.6,9.6],axis=2,keepdims=True)
            path = centre+p*(1+np.maximum(0,(1+.1*puff*np.sin(np.pi*t))/np.maximum(.05,rad)-1)*smooth_(0,.14,t))
            # A skull is no ball: hair drawn back lies over it from the line on and never dips under.
            tree = cKDTree(mesh[0]); i = np.concatenate(together(lambda s: tree.query(path[s])[1], batches(len(path), 1000)))
            away = mesh[1][i]
            path += away*np.maximum(0,.3*smooth_(0,.1,t)[...,0]-((path-mesh[0][i])*away).sum(2))[...,None]
            v = np.clip((u-.57)/.43,0,1)
            phase = rng.uniform(0,6.28,(guides,1,1))
            if bun:
                turn = phase+v*5
                arc = np.sin(v*np.pi)*at[:,None,3:4]
                path += np.concatenate((arc*np.cos(turn),arc*(.7+.55*np.cos(phase)),arc*np.sin(turn)),2)
            else:
                turn = (pick[:guides]%3)[:,None,None]*2.094+length*.51*v
                fan = (1.6+3.1*v)*np.sin(phase+.65*np.sin(5*v+2*phase))*smooth_(0,.37,v)
                path += np.concatenate((2.13*np.sin(turn) if braid else fan,3.7*np.sin(2*v)+(1.21*np.sin(2*turn) if braid else fan*np.cos(phase)),-length*v+0*phase),2)*smooth_(0,.09,v)
        else:
            fade = (1-coil)*smooth_(16,6,length)*smooth_(0,3,length)*.70 if shaved is None else shaved
            long = length*(1-.46*coil)*(1-.50*blunt*(1-top))*(1-.95*fade*smooth_(8,.5,z))
            if not clay: long = long*(1-.38*(1-blunt)*np.random.default_rng([seed,37]).random(guides)*smooth_(4,14,length))      # ends that were not cut in one line
            # One spiral opens into the part. Below the crown growth follows the fall of the skull.
            spin = np.exp(-((y-4)/3)**2-(x/4)**2)
            way = xyz(side*top*(1.14-.37*sweep)-(y-4)*spin,(y-4)*.13+front*2.4*sweep+x*spin,-1.25+top*(1+.8*front))
            if rows: way = xyz(0,1,-.15)+0*out
            way = norm(way-out*(way*out).sum(1,keepdims=True)+rng.normal(0,.11*free,out.shape))
            # Bend around the skull from each measured root, letting the tip fall free.
            run = long[:,None,None]*u
            bend = np.minimum(.31+1.15*top[:,None,None],run/8.8)
            lift = puff*(.48+.69*top[:,None,None])*(1-np.exp(-.54*run))*(1-.82*bool(rows))
            if not clay: lift = lift*((.3+.5*smooth_(0,5,line(root-o,h)))*(.35+.65*full)*(.6+.4*top))[:,None,None]
            path = root[:,None]+way[:,None]*8.8*np.sin(bend)+out[:,None]*(lift-8.8*(1-np.cos(bend)))
            drop = smooth_(3,15,run)
            path[:,:,2] -= (np.maximum(0,run-8.8*bend)+drop*top[:,None,None]*5)[:,:,0]
            X,Y,Z = (path-o).transpose(2,0,1)
            # Long locks slide round the brow and over the shoulders.
            X += np.sign(X)*smooth_(-1,-7,Y)*smooth_(7,2,Z)*np.maximum(0,7-abs(X))*drop[:,:,0]
            Y += np.sign(Y)*smooth_(-10,-16,Z)*np.maximum(0,10-abs(Y))
            Y -= np.exp(-((Y+1.7)/1.5)**2-((Z-1)/2.3)**2)*smooth_(0,2,run[:,:,0])*.68
            if not clay and sweep>.2:                             # off the face, unless it is a fringe
                X += np.sign(X)*smooth_(-2,-6,Y)*smooth_(7.6,5.4,Z)*np.maximum(0,7-abs(X))*smooth_(0,2.5,run[:,:,0])
            if not clay: Y += .5*np.maximum(0,1.5-Y)*smooth_(-1,-9,Z)          # what is long falls behind the jaw
            path = xyz(X,Y,Z)+o
            path += coil*(root[:,None]+out[:,None]*run-path)
            if rows:
                X,Y,Z = path.transpose(2,0,1)
                angle = np.arctan2(X,Z+1-o[2])
                spacing = np.pi/rows
                lane = spacing*np.round(angle[:,0:1]/spacing)
                turn = (lane-angle)*smooth_(0,.22,u[...,0])
                path = xyz(X*np.cos(turn)+(Z+1-o[2])*np.sin(turn),Y,Z+(Z+1-o[2])*(np.cos(turn)-1)-X*np.sin(turn))
        if not clay and not (bun or gather or rows or coil>.4):
            # On the head nothing stands higher than the cut lets it.
            tree = cKDTree(mesh[0][::3]); far,i = tree.query(path)
            away = mesh[1][::3][i]
            path -= away*(np.maximum(0,far-.5-.75*volume)*smooth_(0,3,path[...,2]-o[2]))[...,None]
        # Curl around a common spine. Only loose ends depart far from it.
        phase = rng.uniform(0,6.28,(guides,1,1))
        span = length if bun or gather else long[:,None,None]
        turn = phase+6.283*u*span/h.get("pitch",14/(1+2*curl**3))
        wave = h.get("wave",curl*1.38)*np.minimum(span/7,1)*u**.82*(1-.63*wet)
        if bun or gather: wave = wave*smooth_(.58,1,u)*(.13 if bun or braid else 1)
        path += wave*np.concatenate((np.sin(turn),np.cos(turn),.38*np.sin(turn+1)),2)
        path[:,1:-1] = .22*(path[:,:-2]+path[:,2:])+.56*path[:,1:-1]
        spine,own,grow = path.copy(),line(root-o,h),span*u
        # Transport each root offset along its guide. Short growth keeps its spacing.
        join = 1 if bun or gather else clump*smooth_(.5,5,span[pick])
        path = path[pick]+(r-r[pick])[:,None]*(1-join*smooth_(0,.55,u))
        if blunt:
            # Level only the ends that have reached the sides. The brow still sweeps away from the eyes.
            past = smooth_(-6,-1,path[:,-1:,1])+smooth_(4,7,abs(path[:,-1:,0]))
            path[:,:,2] += blunt*smooth_(.48,.96,u[:,:,0])*(o[2]+12-length-path[:,-1:,2])*np.minimum(1,past)
        if rows: path += n[:,None]*(.36+.22*np.sin(3.6*u*length+pick[:,None,None]%3*2))*smooth_(0,.2,u)
        if clump>.78 and not (gather or bun or rows):
            twist = smooth_(.78,1,clump)*smooth_(0,.35,u)
            path += twist*np.concatenate((.37*np.sin(turn[pick]*2),.34*np.cos(turn[pick]*2),0*turn[pick]),2)
        if coil:                                                  # each strand wanders off its lock in bends, never in kinks
            bends = np.linspace(.6,min(3.2,steps/5),3)[:,None,None,None]
            path += (np.sin(6.283*(u[None]*bends+rng.random((3,len(r),1,3))))*rng.normal(0,.36*coil,(3,len(r),1,3))).sum(0)*u
        fly = rng.random((len(r),1,1))<.033*free
        spread = np.minimum(1,length/5 if bun or gather else span[pick]/5)
        path += rng.normal(size=(len(r),1,3))*u*(.15*free+.66*fly+.19*clump**4+.32*bool(gather))*spread
        path += n[:,None]*np.sin(np.pi*u)*rng.normal(0,.23*free,(len(r),1,1))*spread
        taper = smooth_(-.58,1.25,edge)[:,None,None]
        # No two begin at one height, so the line is soft.
        if drawn: path[:,0] += (path[:,1]-path[:,0])*(rng.random((len(r),1))*smooth_(2.4,0,edge)[:,None])
        if not (bun or gather): path = r[:,None]+(path-r[:,None])*(1-.61*(1-taper)*smooth_(14,5,length))*rng.uniform(.83,1.03,taper.shape)
        elif gather: path[:,:,2:] += (1 if braid else 5)*rng.normal(size=taper.shape)*smooth_(.53,1,u)
        wide = (.14+.86*taper.ravel())*np.where(fly.ravel(),.36,1)
    else: path,wide = np.empty((0,steps,3)),np.empty(0)
    tone = np.ones(len(path))
    if lead:
        path,wide,tone = guided(lead,r,rng,wave=h.get("wave",.5),loose=loose,points=steps)
        wide = wide*(.3+.7*smooth_(-.58,.8,edge))
    if locks:
        p,b = locked(locks,rng,count=int(many*.07)+1,points=steps)
        path,wide,tone = np.concatenate((path,p)),np.r_[wide,b],np.r_[tone,np.ones(len(p))]
    for q in sheets:
        p,b,dye = sheet(q,rng,points=steps)
        tone = np.r_[tone,dye*q.get("tone",1)]
        path,wide = np.concatenate((path,p)),np.r_[wide,b]
    if not len(path): return
    dark = np.exp(np.random.default_rng([seed,47]).normal(0,.13 if j<2 else .2,(max(guides,1),1)))            # neighbours differ a little, lock by lock
    body = None
    if not clay and guides:
        size = np.minimum((.92+.4*coil)*(1-.4*rope)*(.5+.5*full),.12+.22*grow[...,0])*(.12+.88*smooth_(1,.4,u[...,0]))
        size = size*(.25+.75*np.maximum(smooth_(-.3,2.6,own)[:,None],smooth_(4,11,grow[...,0])))*(1-.45*drawn*smooth_(.5,.2,u[...,0]))*np.exp(rng.normal(0,.13,(guides,1)))
        if not bun: size = size-.42*(1-.7*blunt)*smooth_(.66,.97,u[...,0])          # the body ends before its locks do
        tree = cKDTree(root)
        _,near = tree.query(mesh[0],k=3)
        e = line(mesh[0]-o,h)
        if not drawn and not rows and coil<.4 and length>4 and sweep>.2:                 # the part opens a notch in the line and runs back from it
            x,y,_ = (mesh[0]-o).T
            gap = np.exp(-((x-part*np.clip((5-y)/12,0,1))/.9)**2)*smooth_(5,-1,y)
            e = e-1.5*gap*smooth_(-3,-7,y)
        else: gap = 0
        deep = np.minimum(np.broadcast_to(np.ravel(span),(guides,) if np.size(span)>1 else (1,)).repeat(1 if np.size(span)>1 else guides)[near].mean(1)*.3,(.35+.4*volume)*(.5+.5*full))
        thick = np.where(aside(mesh[0]-o)&(e>-1.2),deep*(1-.75*gap)*smooth_(-.3,2.6+1.4*(1-full),e)*(1-.6*rope)*(1-.6*drawn)-.1+(.2+.13*drawn)*(j>1)*smooth_(-.1,.6,e)-.7*smooth_(.1,-.5,e),-1)
        p,t,feel,share,off,team = mass(mesh,spine,size,thick,(.5,.72,1,1.5)[j])
        _,g = feel(p)
        along = norm(np.gradient(spine,axis=1)).reshape(-1,3)
        d,i = cKDTree(spine.reshape(-1,3)).query(p,k=3,workers=team)
        lie = (along[i]/(d+.3)[...,None]).sum(1)
        for _ in range(3): lie = norm(lie+share@lie)
        lie = norm(lie-g*(lie*g).sum(1,keepdims=True)*.9)
        low = (np.clip(feel(p+g*1.1)[0]/1.1,.25,1)*(.82+.18*g[:,2]))[:,None]
        if j>1: low = .45+.55*low            # little light gets down between two locks
        body = under(p,trim,o),t,g,lie,low,i[:,0]//steps,(i[:,0]%steps)/(steps-1)
        custom = len(path)>len(pick)
        if custom:
            pick = np.r_[pick,tree.query(path[len(pick):,0])[1]]
            fly = np.pad(fly,((0,len(path)-len(fly)),(0,0),(0,0)))
        if coil>.4 and not (bun or gather or rows) and not custom:
            # A tight coil is seen from outside as small loops, wherever on the body its end has come.
            _,g = feel(path[:,-1])
            a = norm(np.cross(g,rng.normal(size=g.shape))); b = np.cross(g,a)
            turn = 6.283*(rng.random((len(path),1,1))+u*rng.uniform(.7,1.5,(len(path),1,1)))
            loop = rng.uniform(.3,.75,(len(path),1,1))*(1-.35*u)
            path = path[:,-1:]-g[:,None]*rng.uniform(0,.5,(len(path),1,1))+loop*(np.cos(turn)*a[:,None]+np.sin(turn)*b[:,None])+a[:,None]*u*.8+g[:,None]*.25*np.sin(2*turn)
        # Every lock lies on the body, and only its ends and what has flown off stand away.
        if ribs<many:
            count = math.ceil(len(path)*ribs/many)
            few = np.linspace(0,len(path)-1,count,dtype=int) if custom else slice(count)
            path,pick,wide,tone,fly = path[few],pick[few],wide[few],tone[few],fly[few]
        if j>1: path = path[:,steps//2:]+0; path[:,0] -= .3*(path[:,1]-path[:,0]); u = u[:,steps//2:]; steps = u.shape[1]     # far away only the ends stand out
        f,g = feel(path)
        rise = (.08+.3*rng.random((len(path),1))+.15*u[...,0])*min(1,.15+length/8)
        path += g*(np.where(f<rise,rise-f,(rise-f)*(.7-.5*u[...,0]))*np.where(fly[...,0],.3,1)*smooth_(0,.2,u[...,0]))[...,None]
        path[:,1:-1] = .25*(path[:,:-2]+path[:,2:])+.5*path[:,1:-1]
    path = under(path,trim,o)
    if clay: path = clear(clay,path,.035,over)
    ink = np.where(rng.random((len(path),1))<h.get("grey",0),[.5,.47,.42],color)
    # A distant ribbon stands for many fibres of different colours.
    ink += (np.asarray(h.get("tone",color))-ink)*(.48,.64,.8,.94)[j]
    ink = shades(ink,len(path),rng,.17 if clay else .2,.06 if clay else .025)*tone[:,None]
    if streaks: ink *= 1+streaks*(streaked(path[:,0,0:1])-1)
    if body: ink *= dark[pick]
    ink = ink[:,None]*(.31+.56*smooth_(0,.68,u) if clay else .5+.1*smooth_(0,.68,u))*(1-.48*wet)
    broad = .011*(56000/ribs)**(.82 if j<2 else .68)*h.get("density",1)*h.get("thickness",1)
    if clay: broad = min(broad,.075) if width is None else width
    f = ribbons(path,broad*wide*rng.uniform(.68,1.35,len(wide)),ink,taper=(.12 if bun or gather else .52,1,.94,.64,.03+.44*blunt),
                flat=feel(path)[1] if body and j>1 else None)
    # No two strands lie quite the same way, so a glint breaks up over them.
    f.normals = norm(f.normals+rng.normal(0,.075,(len(path),3)).repeat(2*steps,0)).astype('f4')
    if not clay:
        wave = path[:,0]@[.75,.44,.17]
        sway = (.89+.16*np.sin(wave)+.09*np.sin(1.9*wave)).repeat(2*steps)
        f.surface[:,3] *= np.clip((1.59-f.positions[:,2])/.17,0,1)*(0 if bun else sway)
        f.surface[:,5] = -11.45-.35*wet
    if body:
        p,t,g,lie,low,who,at = body
        dye = np.asarray(h.get("tone",color))*dark[who]*low*(.62 if j<2 else .85)*(1-.48*wet)
        if skin is not None:                                      # it thins out over the last centimetre
            thin = (smooth_(.8,-.3,line(p-o,h))*smooth_(.5,.1,off))[:,None]*.75
            dye = dye+(np.asarray(skin)*.8-dye)*thin
        look = np.zeros((len(p),6),"f4")
        look[:,:3],look[:,5] = np.clip(dye,0,.9),-12.45-.35*wet
        look[:,3] = at*np.clip((1.59-p[:,2]*.01)/.17,0,1)*(0 if bun else .95)
        out = np.vstack((g,np.repeat(feel(path)[1].reshape(-1,3),2,0))).astype("f4")
        q = np.vstack((p,f.positions*100))
        c = across(p,t,g,lie,part)
        c = np.r_[c,c[cKDTree(p).query(path[:,len(u[0])//2])[1]].repeat(2*steps)]+0*q[:,0]
        c[len(p):] += np.tile([0,.4],len(q)//2-len(p)//2)[:len(q)-len(p)]
        f = Figure(np.vstack((p*.01,f.positions)),np.vstack((lie,f.normals)),np.vstack((look,f.surface)),np.concatenate((t.ravel(),f.corners+len(p))).astype("u4"))
        f.alive = 11
    elif not clay:
        q = f.positions*100
        out = norm(q-o).astype("f4")
        c = path[:,0,0].repeat(2*steps)+np.tile([0,.4],len(q)//2)
    if not clay:
        # Lit as a plain surface it needs its ways out, and where across the hair a point is.
        f.out,f.streak = out,np.column_stack((10*c,10*q[:,2])).astype("f4")
        if j>1: f.normals,f.surface[:,3:5] = f.out,f.streak
    return f
