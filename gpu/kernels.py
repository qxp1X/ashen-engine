"""Ashen Core lighting adapted from mac/metal/Core.metal (Nick, Apache-2.0).
Warp compiles these functions for CUDA or the explicit CPU reference device.
The mirror image, the sample pattern and painted figures follow linux/core.glsl.

Modified 2026-12-28 by qxp1X, unofficial Linux work: mirror image, sample pattern and painted figures as in
linux/core.glsl.
"""
import warp as wp


@wp.struct
class View:
    eye: wp.vec3
    forward: wp.vec3
    right: wp.vec3
    up: wp.vec3
    near: float
    far: float
    sun: wp.vec3
    sunlight: wp.vec3
    power: float
    ambient: float
    horizon: wp.vec3
    zenith: wp.vec3
    fog: float
    time: float
    clouds: float
    stars: float
    mirror: int
    plane: float


@wp.struct
class World:
    mesh: wp.uint64
    casters: wp.uint64
    normals: wp.array(dtype=wp.vec3)
    # Three vectors per triangle: albedo, finish, reflection/emission/tag.
    # A painted figure has them per corner instead.
    materials: wp.array2d(dtype=wp.vec3)
    painted: int


@wp.func
def saturate(x: float):
    return wp.clamp(x, 0.0, 1.0)


@wp.func
def cell(p: wp.vec3):
    return wp.vec3(wp.floor(p[0]), wp.floor(p[1]), wp.floor(p[2]))


@wp.func
def noise_hash(p: wp.vec3):
    h = wp.cw_mul(p, wp.vec3(0.1031, 0.11369, 0.13787))
    h = h - cell(h)
    h = h + wp.vec3(wp.dot(h, wp.vec3(h[1], h[2], h[0]) + wp.vec3(19.19)))
    value = (h[0] + h[1]) * h[2]
    return value - wp.floor(value)


@wp.func
def grain(p: wp.vec3):
    base = cell(p)
    f = p - base
    f = wp.cw_mul(wp.cw_mul(f, f), wp.vec3(3.0) - 2.0 * f)
    result = float(0.0)
    for i in range(8):
        offset = wp.vec3(float(i & 1), float((i >> 1) & 1), float(i >> 2))
        w = wp.vec3(1.0) - f + wp.cw_mul(offset, 2.0 * f - wp.vec3(1.0))
        result += w[0] * w[1] * w[2] * noise_hash(base + offset)
    return result


@wp.func
def sky(view: View, eye: wp.vec3, ray: wp.vec3):
    rgb = wp.lerp(view.horizon, view.zenith, wp.pow(wp.max(0.0, ray[2]), 0.58))
    sun = saturate(wp.dot(ray, view.sun))
    # It has the colour of its light and stays as bright, and one that gives little is a moon.
    shine = wp.vec3(0.25, 0.17, 0.08) * wp.pow(sun, 24.0) + wp.vec3(0.6, 0.51, 0.32) * wp.smoothstep(0.9994, 0.99983, sun)
    own = wp.min(wp.cw_div(view.sunlight, wp.vec3(1.0, 0.86, 0.67)), wp.vec3(1.6))
    own = own * wp.max(1.0, wp.max(view.sunlight) / wp.max(wp.dot(own, wp.vec3(0.2126, 0.7152, 0.0722)), 1.0e-4))
    rgb += wp.cw_mul(shine, own) * wp.pow(wp.min(1.0, view.power), 0.45)
    if view.stars > 0.0:
        stars = ray * 184.0
        c = cell(stars)
        d = stars - c - wp.vec3(0.5)
        sparkle = wp.exp(-wp.dot(d, d)*62.0) * wp.smoothstep(0.87, 1.0, noise_hash(c))
        rgb += view.stars * sparkle * wp.lerp(wp.vec3(0.62, 0.8, 1.0), wp.vec3(1.0, 0.82, 0.54),
                                             noise_hash(c + wp.vec3(1.0)))
    if view.clouds <= 0.0 or ray[2] < 0.005:
        return rgb

    p = eye * 0.018 + wp.vec3(0.012 * view.time, 0.0, 0.0)
    step = ray / wp.max(ray[2], 0.08)
    p += step * (1.2 - p[2])
    trans = float(1.0)
    scatter = wp.vec3(0.0)
    phase = wp.pow(sun, 9.0)
    warm = view.sunlight * wp.min(1.6, view.power * 0.52)
    jitter = noise_hash(cell(ray*8192.0))
    for i in range(20):
        z = (float(i) + jitter) / 20.0
        q = (p + z * 0.52 * step) * 3.1
        a = grain(q)
        density = 0.64*a + 0.26*grain(q*2.2) + 0.10*grain(q*5.1)
        gas = saturate((density - 0.77 + 0.47*view.clouds)*5.0 - 2.4*(z-0.5)*(z-0.5))
        opacity = 1.0 - wp.exp(-gas * 0.37 / wp.max(ray[2], 0.24))
        diffuse = saturate(0.44 + 2.7*(a-grain(q+0.36*view.sun)) + z*0.36)
        scatter += trans * opacity * (view.horizon*0.39 + warm*diffuse*(0.57+0.48*phase))
        trans *= 1.0 - opacity
        if trans < 0.01:
            break
    return wp.lerp(rgb, rgb*trans + scatter, wp.smoothstep(0.005, 0.14, ray[2]))


@wp.func
def tone(value: float):
    return wp.pow(1.0 - wp.exp(-wp.max(value, 0.0)), 1.0/2.2)


@wp.func
def material(world: World, hit: wp.MeshQueryRay, k: int):
    if world.painted == 0:
        return world.materials[hit.face, k]
    i = hit.face * 3
    return (hit.u * world.materials[i, k] + hit.v * world.materials[i+1, k]
            + (1.0-hit.u-hit.v) * world.materials[i+2, k])


@wp.func
def sunlit(world: World, view: View, p: wp.vec3, facet: wp.vec3):
    # Bias along the actual facet facing the sun, not its interpolated normal.
    bias = wp.max(0.00001, 0.000001 * wp.length(p))
    offset = facet * wp.where(wp.dot(facet, view.sun) < 0.0, -bias, bias)
    return world.casters == wp.uint64(0) or not wp.mesh_query_ray_anyhit(world.casters, p+offset, view.sun, 1.0e20)


@wp.func
def surface(world: World, view: View, hit: wp.MeshQueryRay, ray: wp.vec3, distance: float):
    # The colour, then the share of it that a mirror image replaces.
    i = hit.face * 3
    n = wp.normalize(hit.u * world.normals[i] + hit.v * world.normals[i+1]
                     + (1.0-hit.u-hit.v) * world.normals[i+2])
    p = wp.mesh_eval_position(world.mesh, hit.face, hit.u, hit.v)
    base = material(world, hit, 0)
    finish = material(world, hit, 1)
    extra = material(world, hit, 2)
    if finish[2] > 0.0:
        base *= 1.0 + finish[2] * (0.55*(grain(p*2.5)-0.5) + 0.38*(grain(p*18.0)-0.5))
    ambient = wp.lerp(wp.vec3(0.50, 0.43, 0.39), wp.vec3(0.81, 0.94, 1.13), 0.5+0.5*n[2])
    rim = wp.pow(1.0-saturate(wp.dot(n, -ray)), 3.0)
    radiance = (view.ambient + finish[1]*(0.08+0.28*rim))*wp.cw_mul(ambient, base) + extra[1]*base
    nl = wp.dot(n, view.sun)
    if nl > 0.0:
        if sunlit(world, view, p, hit.normal):
            shine = wp.pow(saturate(wp.dot(n, wp.normalize(view.sun-ray))),
                           wp.lerp(170.0, 5.0, finish[0]*finish[0]))
            spec = wp.lerp(wp.vec3(0.055), base, finish[1]) * (1.0-0.72*finish[0]) * shine
            radiance += view.power * nl * wp.cw_mul(view.sunlight, base+spec*2.8)
    rgb = wp.vec3(tone(radiance[0]), tone(radiance[1]), tone(radiance[2]))
    rgb = wp.lerp(view.horizon, rgb, wp.exp(-view.fog * distance))
    grazing = 1.0 - wp.abs(wp.dot(n, ray))
    return wp.vec4(rgb[0], rgb[1], rgb[2], extra[0] * (0.20 + 0.79*grazing*grazing))


@wp.func
def trace(world: World, view: View, sx: float, sy: float):
    # sx and sy run from -1 to 1 across the picture, as in OpenGL.
    screen = view.forward + sx*view.right + sy*view.up
    eye = view.eye
    # The camera's near/far distances are measured along its forward axis.
    extent = wp.length(screen)
    ray = screen / extent
    distance = view.near * extent
    rgb = wp.vec3(0.0)
    weight = float(1.0)
    mirrored = int(0)
    # Use one traversal site for both rays so CUDA need not inline a second
    # traversal and shading stack. A reflected ray never spawns another.
    for _ in range(32):
        if world.mesh == wp.uint64(0):
            break
        hit = wp.mesh_query_ray(world.mesh, eye + distance*ray, ray, view.far*extent - distance)
        if not hit.result:
            break
        distance += hit.t
        p = eye + distance*ray
        reflection = material(world, hit, 2)[0]
        if mirrored == 1 and (reflection > 0.0 or p[2] < view.plane + 0.002):
            # The mirror image leaves out reflective surfaces and all below the plane.
            distance += wp.max(0.0001, 0.000001*distance)
            continue
        shade = surface(world, view, hit, ray, distance)
        rgb += weight * wp.vec3(shade[0], shade[1], shade[2])
        if mirrored == 1 or view.mirror == 0 or reflection <= 0.0:
            return rgb
        weight = shade[3]
        rgb *= 1.0 - weight
        # Look up the image seen by the camera mirrored in the plane, moved by
        # ripples and held just inside the picture like OpenGL's texture read.
        w1 = wp.sin(p[1]*4.3 + p[0]*0.69 + view.time*1.4)
        w2 = wp.sin(p[1]*11.7 - p[0]*1.4 - view.time*1.85)
        fade = 1.0 + 0.025*distance
        u = wp.clamp(sx + 0.0036*(w1+w2*0.44)/fade, -0.996, 0.996)
        v = wp.clamp(sy + 0.0104*(w1+w2*0.62)/fade, -0.996, 0.996)
        screen = view.forward + u*view.right + v*view.up
        extent = wp.length(screen)
        ray = wp.vec3(screen[0], screen[1], -screen[2]) / extent
        eye = wp.vec3(eye[0], eye[1], 2.0*view.plane - eye[2])
        distance = view.near * extent
        rise = view.plane + 0.002 - eye[2]
        if ray[2] > 0.0 and rise > 0.0:
            distance = wp.max(distance, rise/ray[2])
        mirrored = 1
    return rgb + weight * sky(view, eye, ray)


@wp.func
def sample_offset(i: int, samples: int):
    if samples == 1:
        return wp.vec2(0.5, 0.5)
    if samples == 2:
        return wp.vec2(0.25 + 0.5*float(i))
    return wp.vec2((float((i*4+3) % 8) - 2.0*float(i//2)) / 8.0,
                   (float((i*2+1) % 8)) / 8.0)


@wp.kernel(enable_backward=False)
def render(world: World, view: View, samples: int, pixels: wp.array3d(dtype=wp.uint8)):
    y, x = wp.tid()
    rgb = wp.vec3(0.0)
    for i in range(samples):
        offset = sample_offset(i, samples)
        sx = 2.0*(float(x)+offset[0])/float(pixels.shape[1]) - 1.0
        # OpenGL counts rows from the bottom, and its sample pattern with them.
        sy = 1.0 - 2.0*(float(y)+1.0-offset[1])/float(pixels.shape[0])
        color = trace(world, view, sx, sy)
        rgb += wp.vec3(saturate(color[0]), saturate(color[1]), saturate(color[2]))
    for channel in range(3):
        pixels[y, x, channel] = wp.uint8(rgb[channel]*(255.0/float(samples))+0.5)


# Keep the nested noise and ray loops compact. Unrolling them produced a
# CUDA launch fault with the CUDA 12 build on an RTX 4090 (driver 570).
wp.set_module_options({"max_unroll": 1})
