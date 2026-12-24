//// prelude
// OpenGL 4.1 port of the Ashen Core Metal shaders in mac/metal/Core.metal,
// themselves a port of Ashen Core 0.1.0rc6 surface, sky and depth shaders.
// Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
// Modified 2026-12-23 by qxp1X, unofficial Linux work: ASHEN_AREA_LIGHT 2 casts soft shadows from the lamp.
// Modified 2026-12-23 by qxp1X, unofficial Linux work: ASHEN_GLASS 2 bends the view through glass.
// Modified 2026-12-23 by qxp1X, unofficial Linux work: ASHEN_FIGURES shades characters like the Mac,
// ASHEN_AREA_LIGHT lights surfaces from the lamp of a scene, and ASHEN_GLASS tints glass and
// brushes metal.
// Modified 2026-12-23 by qxp1X, unofficial Linux work: the view block has all the fields of the Mac's.
// Features sit in blocks of #if ASHEN_NAME and #endif, with 0 as the picture without them.
// Modified 2026-12-23 by qxp1X: film, which averages subframes in linear light before the Mac's film curve.
// Modified 2026-12-23 by qxp1X: smoke, which blends the puffs that the Mac dithers.
// Modified 2026-12-23 by qxp1X: ASHEN_HDR writes film as Rec.2020 PQ with the Mac's numbers.
//
// Sections start with "//// name". The prelude goes into every stage and the
// fragment section into every fragment stage. The host keeps the Metal layout:
// three column-major matrices then ten vec4 values per view.
//
// The host defines every ASHEN_NAME that an #if line tests, right below #version.
// Test the value with #if, not #ifdef. Leave "// ASHEN_" comments to the hooks.
#version 410 core

layout(std140) uniform CoreView {
    mat4 camera;
    mat4 inverseCamera;
    mat4 sunMatrix;
    vec4 eyeAndPlane;
    vec4 directionAndPower;
    vec4 sunlightAndAmbient;
    vec4 horizonAndFog;
    vec4 zenithAndTime;
    vec4 viewportAndFlags; // width, height, shadows, mirror (-1 render, 0 off, 1 sample)
    vec4 weather;          // clouds, stars, diffuse sample count, exposure multiplier
    vec4 shutter;          // NDC jitter XY, zero-based sample index, sample count
    vec4 finish;           // highlight diffusion, detail, nominal frame time, place within the shutter
    vec4 lamp;             // area light center and radius in metres, zero radius = sun
} view; // Nothing here reads weather.z or finish yet. They hold neutral values.

// Film sets ASHEN_QUALITY to 1. Scene targets then hold linear light instead of display colour,
// like ASHEN_LINEAR on the Mac. Hooks still work in display colour, and POST runs after the curve.

//// fragment
// Helpers that Python shots written for Metal may call from their hooks.
#define saturate(x) clamp((x), 0.0, 1.0)
#define rsqrt inversesqrt
#define atan2 atan
#define dfdx dFdx
#define dfdy dFdy
#define fmod(a, b) ((a) - (b) * trunc((a) / (b)))
#define M_PI_F 3.14159265358979
#define discard_fragment() discard

float studioHash(vec3 p) {
    p = fract(p * vec3(.1031, .11369, .13787));
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
}

float coreGrain(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float result = 0.0;
    for (int i = 0; i < 8; ++i) {
        vec3 offset = vec3(ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1));
        vec3 k = mix(1.0 - f, f, offset);
        vec3 h = fract((cell + offset) * vec3(.1031, .11369, .13787));
        h += dot(h, h.yzx + 19.19);
        result += k.x * k.y * k.z * fract((h.x + h.y) * h.z);
    }
    return result;
}

#if ASHEN_GLASS
// Three unsigned bytes packed as one exactly representable float: transmission,
// brush and thickness in millimetres. Objects that cast no shadow are negative.
vec3 coreOptics(float encoded) {
    uint bits = uint(encoded < 0.0 ? -1.0 - encoded : encoded);
    return vec3(float(bits & 255u) / 255.0, float((bits >> 8) & 255u) / 255.0, float(bits >> 16) * .001);
}

#endif

// ASHEN_COMMON

//// caster.vert
in vec3 point;
#if ASHEN_AREA_LIGHT == 2
out vec3 vPoint;
#endif
void main() {
#if ASHEN_AREA_LIGHT == 2
    vPoint = point;
#endif
    gl_Position = view.sunMatrix * vec4(point, 1.0);
}

//// caster.frag
// Per-texel slope of the caster that won the depth test. OpenGL window rows
// already grow with shadow-map V, so no flip is needed here.
out vec2 slope;
#if ASHEN_AREA_LIGHT == 2
in vec3 vPoint;
uniform vec4 lampBody; // the whole lamp, or zero for the sun
#endif
void main() {
#if ASHEN_AREA_LIGHT == 2
    if (distance(vPoint, lampBody.xyz) < lampBody.w) discard; // A bulb does not hide its own light.
#endif
    slope = clamp(vec2(dFdx(gl_FragCoord.z), dFdy(gl_FragCoord.z)), vec2(-1.0), vec2(1.0));
}

//// screen.vert
out vec2 ndc;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;
    ndc = p;
    gl_Position = vec4(p, 0.0, 1.0);
}

//// sky.frag
in vec2 ndc;
out vec4 fragColor;
uniform vec2 targetSize;

// The fields Metal sky hooks read as in.name. position is top-down like Metal.
struct SkyIn {
    vec4 position;
    vec2 ndc;
};

// World-anchored stars and a moving slab of participating cloud density.
vec3 studioSky(vec3 rgb, vec3 ray) {
    float t = view.zenithAndTime.w;
    if (view.weather.y > 0.0) {
        vec3 p = ray * 184.0;
        vec3 c = floor(p);
        float h = studioHash(c);
        float d = length(fract(p) - .5);
        float sparkle = exp(-d * d * 62.0) * smoothstep(.87, 1.0, h);
        rgb += view.weather.y * sparkle * mix(vec3(.62, .8, 1.0), vec3(1.0, .82, .54), studioHash(c + 1.0));
    }
    if (view.weather.x <= 0.0 || ray.z < .005) return rgb;
    vec3 light = view.directionAndPower.xyz;
    vec3 p = view.eyeAndPlane.xyz * .018 + vec3(.012 * t, 0.0, 0.0);
    vec3 stepRay = ray / max(ray.z, .08);
    p += stepRay * (1.2 - p.z);
    float trans = 1.0;
    vec3 scatter = vec3(0.0);
    float phase = pow(saturate(dot(ray, light)), 9.0);
    vec3 warm = view.sunlightAndAmbient.xyz * min(1.6, view.directionAndPower.w * .52);
    float jitter = studioHash(floor(ray * 8192.0));
    for (int i = 0; i < 20; ++i) {
        float z = (float(i) + jitter) / 20.0;
        vec3 q = (p + z * .52 * stepRay) * 3.1;
        float a = coreGrain(q);
        float n = .64 * a + .26 * coreGrain(q * 2.2) + .10 * coreGrain(q * 5.1);
        float gas = saturate((n - .77 + .47 * view.weather.x) * 5.0 - 2.4 * (z - .5) * (z - .5));
        float opacity = 1.0 - exp(-gas * .37 / max(ray.z, .24));
        float diffuse = saturate(.44 + 2.7 * (a - coreGrain(q + .36 * light)) + z * .36);
        vec3 tint = view.horizonAndFog.xyz * .39 + warm * diffuse * (.57 + .48 * phase);
        scatter += trans * opacity * tint;
        trans *= 1.0 - opacity;
        if (trans < .01) break;
    }
    return mix(rgb, rgb * trans + scatter, smoothstep(.005, .14, ray.z));
}

void main() {
    vec4 farPoint = view.inverseCamera * vec4(ndc, 1.0, 1.0);
    vec3 ray = normalize(farPoint.xyz / farPoint.w - view.eyeAndPlane.xyz);
    vec3 sky = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(max(0.0, ray.z), .58));
    float sun = max(dot(ray, view.directionAndPower.xyz), 0.0);
    sky += vec3(.25, .17, .08) * pow(sun, 24.0)
         + vec3(.6, .51, .32) * smoothstep(.9994, .99983, sun);
    sky = studioSky(sky, ray);
    SkyIn fragIn = SkyIn(vec4(gl_FragCoord.x, targetSize.y - gl_FragCoord.y, gl_FragCoord.zw), ndc);
#if ASHEN_QUALITY
    // inverseCamera already includes the jitter for world-space rays. Screen
    // shaders using in.ndc need the same subpixel sample position.
    fragIn.ndc += view.shutter.xy;
#endif
    // ASHEN_SKY
#if ASHEN_QUALITY
    sky = pow(max(sky, vec3(0.0)), vec3(2.2));
#endif
    fragColor = vec4(sky, 1.0);
}

//// surface.vert
in vec3 point;
in vec3 normal;
in vec3 albedo;
in vec3 finish;
in float reflection;
in float emission;
in float tag;
in vec3 local;
#if ASHEN_GLASS
in float optics;
flat out float vOptics;
#endif
#if ASHEN_GLASS == 3
// Shade glass once per sample. Lines seen through a curve can be thinner than a pixel.
sample out vec3 vWorldPoint;
sample out vec3 vNormal;
#else
out vec3 vWorldPoint;
out vec3 vNormal;
#endif
out vec3 vAlbedo;
out vec3 vFinish;
out float vReflection;
out float vEmission;
// Hooks compare tags with ==. Interpolation can turn 5 into 4.9999995.
flat out float vTag;
out vec3 vLocal; // the mesh's own coordinates
// Keep the receiver position on the covered triangle at multisample edges.
centroid out vec4 vLightClip;
void main() {
    vec3 at = point, facing = normal, tint = albedo;
    float glow = emission;
    {
        // Attributes are read-only. Give a hook copies under the same names.
        vec3 normal = facing, albedo = tint;
        float emission = glow;
        // ASHEN_MOVE
        facing = normal;
        tint = albedo;
        glow = emission;
    }
    vec4 p = vec4(at, 1.0);
    vWorldPoint = at;
    vNormal = facing;
    vAlbedo = tint;
    vFinish = finish;
    vReflection = reflection;
    vEmission = glow;
    vTag = tag;
    vLocal = local;
#if ASHEN_GLASS
    vOptics = optics;
#endif
#if ASHEN_AREA_LIGHT == 2
    vLightClip = p; // Shadows of the lamp start from the world position.
#else
    vLightClip = view.sunMatrix * p;
#endif
    gl_Position = view.camera * p;
}

//// surface.frag
#if ASHEN_GLASS == 3
sample in vec3 vWorldPoint;
sample in vec3 vNormal;
#else
in vec3 vWorldPoint;
in vec3 vNormal;
#endif
in vec3 vAlbedo;
in vec3 vFinish;
in float vReflection;
in float vEmission;
flat in float vTag;
in vec3 vLocal;
#if ASHEN_GLASS
flat in float vOptics;
#endif
centroid in vec4 vLightClip;
out vec4 fragColor;
uniform sampler2D shadowMap;
uniform sampler2D slopeMap;
uniform sampler2D mirrorMap;
uniform vec2 targetSize;
#if ASHEN_GLASS == 2 && ASHEN_SMOKE == 2
uniform sampler2D layerFront; // depth of the nearest glass
uniform int smokeSide; // 1 draws what is not before glass, 2 the rest, 0 all
#endif

// The fields Metal hooks read as in.name. position is top-down like Metal.
struct CoreIn {
    vec4 position;
    vec3 worldPoint;
    vec3 normal;
    vec3 albedo;
    vec3 finish;
    float reflection, emission, tag;
    vec4 lightClip;
    vec3 local;
};

#if ASHEN_AREA_LIGHT == 2
// Soft shadows of the lamp. Every subframe looks from its own point of the lamp, in six
// directions, and stands for the part of the lamp around that point. Film averages them.
uniform vec4 lampPoint; // position, and the radius of that part
uniform float lampNear; // distance of the near plane of the shadow maps

// Follow a ray from the lamp to the plane of the receiver. Return how far before that plane the
// first caster is, as a difference of inverse distances. The unit is the length of the ray.
float casterBefore(vec3 ray, vec3 plane) {
    vec3 size = abs(ray), a = ray, b = plane; // across, up and along the view of this side
    int side = 2;
    if (size.x >= max(size.y, size.z)) { a = ray.yzx; b = plane.yzx; side = 0; }
    else if (size.y >= size.z) { a = ray.zxy; b = plane.zxy; side = 1; }
    int width = textureSize(shadowMap, 0).y / 2;
    float along = abs(a.z);
    ivec2 texel = clamp(ivec2((a.xy / along * .5 + .5) * float(width)), ivec2(0), ivec2(width - 1));
    // Compare on the ray through the middle of the texel, where the map is exact.
    a.xy = ((vec2(texel) + .5) / float(width) * 2.0 - 1.0) * along;
    float depth = texelFetch(shadowMap, texel + ivec2(side, a.z < 0.0) * width, 0).r;
    return along * (1.0 - depth) / lampNear - dot(a, b);
}

// The share of this part of the lamp that a point sees. First look for casters around the ray. Their
// distance tells how wide the edge of the shadow is, and a second look averages over that width.
float lampVisibility(vec3 point, vec3 n) {
    if (view.viewportAndFlags.z <= 0.0) return 1.0;
    vec3 ray = point - lampPoint.xyz;
    float far = length(ray), part = lampPoint.w;
    vec3 axis = ray / far;
    float texel = 2.0 * max(abs(ray.x), max(abs(ray.y), abs(ray.z))) / float(textureSize(shadowMap, 0).y / 2);
    ray += n * max(.00065, .5 * texel);
    // The plane of the receiver as dot(plane, x) = 1, seen from the lamp. The smooth normal
    // hides the facets of a mesh.
    float facing = dot(n, ray);
    vec3 plane = abs(facing) > 1e-3 * far ? n / facing : axis / far;
    // Two axes across the ray. They turn suddenly only straight above the lamp.
    float t = 1.0 / max(1.0 - axis.z, 1e-6), w = axis.x * axis.y * t;
    vec3 u = vec3(1.0 - axis.x * axis.x * t, -w, axis.x), v = vec3(w, axis.y * axis.y * t - 1.0, -axis.y);
    // Casters close to the receiver count only close to the ray. That is their true reach, and it
    // keeps a curved surface from darkening itself.
    float bias = (.0003 + .3 * texel) / far, narrow = 1.5 * texel, wide = max(narrow, 3.0 * part);
    float turn = view.shutter.z * 1.7, sum = 0.0, found = 0.0;
    for (int i = 0; i < 16; ++i) {
        float angle = float(i) * 2.3999632 + turn, r = (float(i) + .5) / 16.0;
        r = wide * r * r;
        float before = casterBefore(ray + r * (cos(angle) * u + sin(angle) * v), plane);
        if (before > bias + r / far + max(0.0, r - narrow) / part) { sum += before; found += 1.0; }
    }
    if (found == 0.0) return 1.0;
    float radius = clamp(part * sum / found, narrow, wide), dark = 0.0;
    for (int i = 0; i < 16; ++i) {
        float angle = float(i) * 2.3999632 + turn + 1.0, r = radius * sqrt((float(i) + .5) / 16.0);
        float before = casterBefore(ray + r * (cos(angle) * u + sin(angle) * v), plane);
        dark += step(bias + r / far + .7 * max(0.0, r - narrow) / part, before);
    }
    return 1.0 - dark / 16.0;
}
#endif

float coreVisibility(vec4 lightClip, bool enabled) {
    vec3 uv = lightClip.xyz / lightClip.w * .5 + .5;
    vec3 plane = cross(dFdx(uv), dFdy(uv));
    if (!enabled || any(lessThan(uv, vec3(0.0))) || any(greaterThan(uv, vec3(1.0)))) return 1.0;
    ivec2 dimensions = textureSize(shadowMap, 0);
    vec2 xy = uv.xy * vec2(dimensions);
    ivec2 center = ivec2(floor(xy));
    vec2 dz = vec2(0.0);
    if (abs(plane.z) > 1e-6 * length(plane))
        dz = -plane.xy / plane.z / vec2(dimensions);
    float tolerance = .000002 + min(dot(abs(dz), vec2(1.0 / 128.0)), .00008);
    float sum = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            ivec2 pixel = center + ivec2(i, j);
            if (any(lessThan(pixel, ivec2(0))) || any(greaterThanEqual(pixel, dimensions))) {
                sum += 1.0;
                continue;
            }
            vec2 delta = vec2(pixel) + .5 - xy;
            vec2 caster = texelFetch(slopeMap, pixel, 0).rg;
            // A facet must occlude the receiver at both ends of this tap.
            float offset = min(dot(dz, delta), dot(caster, delta));
            float depth = saturate(uv.z + offset);
            sum += step(depth - tolerance, texelFetch(shadowMap, pixel, 0).r);
        }
    }
    return sum / 9.0;
}

#if ASHEN_AREA_LIGHT
// Light from the disk at view.lamp instead of the sun. Strength falls with the
// squared distance, softened by the radius. spread is the sine of the angle that
// the disk fills. Shadows still come from the sun's direction, as in Metal's
// raster light.
void coreEmitter(vec3 point, inout vec3 light, inout float strength, inout float spread) {
    float radius = view.lamp.w;
    if (radius <= 0.0) return;
    vec3 d = view.lamp.xyz - point;
    float d2 = dot(d, d);
    if (d2 > 1e-10) light = d * inversesqrt(d2);
    strength /= max(.01, d2 + radius * radius);
    spread = radius * inversesqrt(d2 + radius * radius);
}
#endif

#if ASHEN_FIGURES || ASHEN_GLASS
vec3 brushAxis(vec3 n) {
    return normalize(cross(abs(n.z) < .98 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0), n));
}

#endif

#if ASHEN_GLASS
// Gaussian approximation to the pixel integral of sin(phase). Fades waves out
// before their period falls below a pixel.
float filteredWave(float phase, vec2 gradient, float samples) {
    return sin(phase) * exp(-dot(gradient, gradient) / (24.0 * max(1.0, samples)));
}

// Nominal RGB is the transmission after travelling 10 cm in the medium.
vec3 glassFilter(vec3 tint, float metres) {
    return pow(clamp(tint, .001, 1.0), vec3(10.0 * metres));
}
#endif

#if ASHEN_GLASS >= 2 && ASHEN_SMOKE != 2
// Refraction in screen space. Metal traces a ray through the glass and into the
// scene. Here the host first draws the view without glass, and the surfaces of
// glass behind the nearest one as three more layers from front to back. That is
// enough for a solid, or for both walls of a hollow vessel.
uniform sampler2D solidImage;
uniform sampler2D solidDepth;
uniform sampler2D layerDepth[3];
uniform sampler2D layerImage[3]; // from layer.frag

vec3 toWindow(vec3 point) {
    vec4 clip = view.camera * vec4(point, 1.0);
    return clip.xyz / clip.w * .5 + .5;
}

vec3 toWorld(vec3 window) {
    vec4 point = view.inverseCamera * vec4(window * 2.0 - 1.0, 1.0);
    return point.xyz / point.w;
}

vec3 layerNormal(vec2 packed_) {
    vec3 n = vec3(packed_ * 2.0 - 1.0, 0.0);
    n.z = 1.0 - abs(n.x) - abs(n.y);
    vec2 fold = vec2(max(-n.z, 0.0));
    n.xy += mix(fold, -fold, greaterThanEqual(n.xy, vec2(0.0)));
    return normalize(n);
}

// Light that the curve at the end of main() turns back into this colour.
vec3 pictureLight(vec3 color) {
#if ASHEN_QUALITY
    return color;
#else
    return -log(1.0 - pow(clamp(color, 0.0, .998), vec3(2.2)));
#endif
}

// The plain sky, for light from places that the picture does not show.
vec3 skyLight(vec3 ray) {
    vec3 sky = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(max(0.0, ray.z), .58));
#if ASHEN_QUALITY
    return pow(max(sky, vec3(0.0)), vec3(2.2));
#else
    return pictureLight(sky);
#endif
}

float layerAt(int index, vec2 window) {
    vec2 inside = step(vec2(0.0), window) * step(window, vec2(1.0));
    return inside.x * inside.y > 0.0 ? textureLod(layerDepth[index], window, 0.0).r : 1.0;
}

// Read a layer between its pixels, but never across an edge of the glass.
bool readLayer(int index, vec2 window, out vec3 point, out vec3 normal, out vec4 matter) {
    ivec2 size = textureSize(layerDepth[index], 0);
    vec2 xy = window * vec2(size);
    ivec2 nearest = ivec2(floor(xy));
    if (any(lessThan(nearest, ivec2(0))) || any(greaterThanEqual(nearest, size))) return false;
    float depth = texelFetch(layerDepth[index], nearest, 0).r;
    if (depth >= 1.0) return false;
    vec4 texel = texelFetch(layerImage[index], nearest, 0);
    vec3 facing = layerNormal(texel.xy);
    uvec2 bytes = uvec2(texel.zw * 65535.0 + .5);
    matter = vec4(bytes.x >> 8, bytes.x & 255u, bytes.y >> 8, bytes.y & 255u) / 255.0;
    matter = vec4(matter.rgb * matter.rgb, matter.a * .255);
    vec2 f = fract(xy - .5);
    vec4 sum = vec4(0.0);
    float total = 0.0;
    for (int i = 0; i < 4; ++i) {
        ivec2 corner = ivec2(i & 1, i >> 1);
        ivec2 at = clamp(ivec2(floor(xy - .5)) + corner, ivec2(0), size - 1);
        float z = texelFetch(layerDepth[index], at, 0).r;
        vec3 n = layerNormal(texelFetch(layerImage[index], at, 0).xy);
        if (z >= 1.0 || dot(n, facing) < .9) continue;
        vec2 near = mix(1.0 - f, f, vec2(corner));
        sum += near.x * near.y * vec4(n, z);
        total += near.x * near.y;
    }
    if (total > .001) {
        facing = normalize(sum.xyz);
        depth = sum.w / total;
    }
    point = toWorld(vec3(window, depth));
    normal = facing;
    return true;
}

// Where a ray meets a layer. Longer and longer steps find the first place where the
// ray is behind the layer or past its edge, halving closes in on it, and the plane of
// the surface there gives the exact point.
bool meetLayer(int index, vec3 from, vec3 ray, bool leaving, out vec3 point, out vec3 normal, out vec4 matter) {
    vec3 window = toWindow(from);
    float pixel = distance(from, toWorld(window + vec3(1.0 / view.viewportAndFlags.x, 0.0, 0.0)));
    float low = 0.0, high = -1.0;
    for (float t = pixel * .25; t < pixel * 4096.0; t *= 1.5) {
        window = toWindow(from + ray * t);
        float depth = layerAt(index, window.xy);
        if (depth >= 1.0 || window.z >= depth) {
            high = t;
            break;
        }
        low = t;
    }
    if (high < 0.0) return false;
    for (int i = 0; i < 6; ++i) {
        float t = .5 * (low + high);
        window = toWindow(from + ray * t);
        float depth = layerAt(index, window.xy);
        if (depth >= 1.0 || window.z >= depth) high = t;
        else low = t;
    }
    bool met = false;
    window = toWindow(from + ray * high);
    for (int i = 0; i < 3; ++i) {
        vec3 place, facing;
        vec4 found;
        // The far end may be just past the edge of the glass. The near end is on it.
        if (!readLayer(index, window.xy, place, facing, found)
            && (met || !readLayer(index, toWindow(from + ray * low).xy, place, facing, found))) break;
        float slope = dot(ray, facing);
        if (leaving ? slope < .02 : slope > -.02) break;
        float t = max(0.0, dot(place - from, facing) / slope);
        if (t > 2.0 * high + pixel) break;
        point = from + ray * t;
        normal = facing;
        matter = found;
        met = true;
        window = toWindow(point);
    }
    return met;
}

// A colour of the picture without glass, between its pixels but without those that show something
// before the glass.
vec3 pictureAt(vec2 window, float front) {
    ivec2 size = textureSize(solidDepth, 0);
    vec2 xy = window * vec2(size) - .5, f = fract(xy);
    vec4 sum = vec4(0.0);
    for (int i = 0; i < 4; ++i) {
        ivec2 corner = ivec2(i & 1, i >> 1), at = clamp(ivec2(floor(xy)) + corner, ivec2(0), size - 1);
        vec2 near = mix(1.0 - f, f, vec2(corner));
        if (texelFetch(solidDepth, at, 0).r >= front)
            sum += near.x * near.y * vec4(texelFetch(solidImage, at, 0).rgb, 1.0);
    }
    return pictureLight(sum.a > .001 ? sum.rgb / sum.a : textureLod(solidImage, window, 0.0).rgb);
}

// Follow a ray over the picture without glass until it meets something. A line in
// space is a line on the screen, and window depth is linear along it. from is on
// the glass, and front is the depth of the glass where the viewer looks at it.
vec3 lookBehind(vec3 from, vec3 ray, float front) {
    vec3 start = toWindow(from);
    vec4 vanishing = view.camera * vec4(ray, 0.0);
    vec3 open = skyLight(ray);
    if (vanishing.w < .01) return open; // back toward the viewer
    vec3 way = vanishing.xyz / vanishing.w * .5 + .5 - start;
    vec2 run = mix(vec2(1e-6), way.xy, greaterThan(abs(way.xy), vec2(1e-6)));
    vec2 room = (step(0.0, run) - start.xy) / run;
    float reach = clamp(min(room.x, room.y), 0.0, 1.0);
    float pixels = max(length(way.xy * vec2(textureSize(solidDepth, 0))), 1e-3);
    int count = int(clamp(pixels * reach * .5, 8.0, 48.0));
    float low = 0.0, cover = 0.0;
    bool seen = false;
    for (int i = 0; i <= count; ++i) {
        float s = reach * float(i) / float(count);
        vec3 at = start + way * s;
        float z = textureLod(solidDepth, at.xy, 0.0).r;
        if (z < front) {
            cover = z; // something before the glass hides this place
            continue;
        }
        if (at.z < z) {
            low = s;
            seen = true;
            cover = 0.0;
            continue;
        }
        // Distances go with 1/(1-z). The ray is well behind what it went under before.
        if (cover > 0.0 && 1.0 - z > .97 * (1.0 - cover)) continue;
        if (cover == 0.0 && i > 0) {
            float near = low, far = s;
            for (int j = 0; j < 6; ++j) {
                float between = .5 * (near + far);
                at = start + way * between;
                float there = textureLod(solidDepth, at.xy, 0.0).r;
                if (there >= front && at.z >= there) {
                    far = between;
                    z = there;
                } else {
                    near = between;
                }
            }
            at = start + way * far;
            if (1.0 - at.z < .97 * (1.0 - z)) {
                // It meets nothing here. It passes behind an edge.
                cover = z;
                continue;
            }
        }
        return pictureAt(at.xy, front);
    }
    if (!seen) return open;
    // Stay clear of the edge that hides the rest, or its colour bleeds in.
    vec2 last = (start + way * (cover > 0.0 ? max(0.0, low - 1.0 / pixels) : low)).xy;
    if (reach < 1.0) {
        // The ray leaves the picture. Hold the last colour of a solid. Continue a sky by its mirror
        // image, because holding it would draw streaks. Fade to the plain sky with the distance.
        vec2 turned = (start + way * max(0.0, 2.0 * low - 1.0)).xy;
        if (min(textureLod(solidDepth, last, 0.0).r, textureLod(solidDepth, turned, 0.0).r) >= 1.0) last = turned;
        return mix(pictureAt(last, front), open,
                   smoothstep(0.0, .5, (1.0 - low) * length(way.xy)));
    }
    return pictureAt(last, front);
}

// The light that reaches the viewer through glass, with the constants of traceGlass in Metal.
vec3 seeThrough(vec3 point, vec3 incoming, vec3 normal, vec3 tint, float wall) {
    vec3 ray = refract(incoming, normal, 1.0 / 1.5), before = incoming, passed = vec3(1.0);
    vec3 light = vec3(0.0);
    float front = toWindow(point).z - 1e-5;
    bool inside = true;
    for (int i = 0; i < 3; ++i) {
        vec3 next, facing;
        vec4 matter;
        bool met = meetLayer(i, point, ray, inside, next, facing, matter);
        if (inside) {
            float path = met ? distance(point, next) : .006;
            if (wall > 0.0) path = min(wall / max(.12, abs(dot(normal, ray))), met ? path : 1e3);
            passed *= glassFilter(tint, path);
        }
        if (!met) break;
        normal = inside ? -facing : facing;
        point = next;
        vec3 bent = refract(ray, normal, inside ? 1.5 : 1.0 / 1.5);
        // The rest is reflected inside the glass. Its share grows to everything at the critical angle,
        // so the picture has no edge there. Look where it goes as if it left the glass at once.
        float share = dot(bent, bent) < .1 ? 0.0 : 1.0 - pow(1.0 - saturate(abs(dot(bent, normal))), 5.0);
        if (share < .98) light += passed * (.98 - share) / .98 * lookBehind(point, reflect(ray, normal), front);
        if (share <= 0.0) return light;
        inside = !inside;
        if (inside) {
            before = ray;
            tint = matter.rgb;
            wall = matter.a;
        }
        ray = bent;
        passed *= .96 * share;
    }
    // Light leaves a sheet without a back the way it came.
    return light + passed * lookBehind(point, inside ? before : ray, front);
}
#endif

#if ASHEN_FIGURES
// Soft contact shadows over the cheek and under the eyebrows.
float figureVisibility(vec4 lightClip, vec3 n) {
    // An offset along the sculpted normal reduces self-shadow speckle on
    // features whose thickness is close to a single shadow-map texel.
    lightClip += view.sunMatrix * vec4(n * .0013, 0.0);
    lightClip.z -= .00022 * lightClip.w;
    vec3 uvw = lightClip.xyz / lightClip.w * .5 + .5;
    int side = textureSize(shadowMap, 0).x;
    float cover = 0.0;
    for (int i = 0; i < 24; ++i) {
        float a = float(i) * 2.399963;
        vec2 d = .85 * sqrt(float(i)) * vec2(cos(a), sin(a));
        ivec2 at = clamp(ivec2(uvw.xy * float(side) + d), ivec2(0), ivec2(side - 1));
        cover += smoothstep(.00015, .0028, uvw.z - texelFetch(shadowMap, at, 0).r);
    }
    return 1.0 - cover / 24.0;
}

// Generated characters store local millimetres or iris coordinates in finish.xy
// and a negative kind from studio.sculpt in finish.z. The coordinates move with
// the surface, even during a blink or a head turn. footprint is their change per
// pixel, taken by the caller because derivatives are undefined inside a branch.
vec3 figureSurface(vec3 albedo, vec3 finish, float footprint, vec3 n, vec3 v, vec3 light,
                   float lit, vec3 sun, vec3 fill, float spread) {
    int part = int(round(-finish.z));
    vec2 uv = finish.xy;
    float rim = pow(1.0 - saturate(dot(n, v)), 3.0);
    float nl = dot(n, light);
    vec3 h = (v + light) * inversesqrt(max(1e-8, dot(v + light, v + light)));
    float nh = saturate(dot(n, h));
    vec3 base = albedo;
    vec3 diffuse = vec3(saturate(nl));
    vec3 spec = vec3(.02 * pow(nh, 22.0));
    vec3 extra = vec3(0.0);
    if (part == 1 || part == 2) {
        // Skin and lips. Wavelength-dependent wrap and a broader secondary lobe.
        vec3 wrap = vec3(.38, .22, .16);
        diffuse = saturate((nl + wrap) / (1.0 + wrap));
        float grain = coreGrain(vec3(uv * 3.8, 5.0)) - .5;
        float pore = grain * (1.0 - smoothstep(.12, .6, footprint));
        float mottling = (coreGrain(vec3(uv * .34, 11.0)) - .5) * (1.0 - smoothstep(1.0, 4.0, footprint));
        float freckles = smoothstep(.82, .94, coreGrain(vec3(uv * .49, 87.0)))
                       * (1.0 - smoothstep(.4, 1.2, footprint));
        base *= 1.0 - freckles * vec3(.11, .18, .2);
        base *= 1.0 + pore * .115 + mottling * vec3(.055, .096, .1);
        float oil = coreGrain(vec3(uv * .074, 21.0));
        float sheen = 1.0 / (1.0 + 9.0 * spread * spread);
        spec = vec3(.026 * pow(nh, 28.0) + (part == 2 ? .094 : .048) * sheen * pow(nh, 145.0 * sheen))
             * (1.0 + pore) * (.68 + .64 * oil);
        extra = base * (.14 * rim + vec3(.18, .043, .02) * pow(saturate(-nl), 3.0) * rim) * sun;
    } else if (part == 3) {
        // Hair.
        float strand = .5 + .5 * sin(uv.x * 5.0 + 4.0 * coreGrain(vec3(uv * .5, 1.0)))
                               * (1.0 - smoothstep(.32, 1.4, footprint));
        base *= .75 + .5 * strand;
        spec = (.01 + .06 * strand) * vec3(pow(nh, 38.0));
        extra = (.024 + base * .31) * rim * (.3 + .7 * strand);
    } else if (part == 4) {
        // The eye, in units of the iris radius.
        float r = length(uv), angle = r > 0.0 ? atan(uv.y, uv.x) : 0.0;
        float w = clamp(footprint, .012, .28);
        float fibre = coreGrain(vec3(uv / max(.04, r) * 46.0, r * 3.0));
        float resolved = 1.0 - smoothstep(.035, .18, w);
        vec3 iris = base * (.92 + resolved * (.82 * (fibre - .5) + .16 * sin(61.0 * angle + 5.0 * r)));
        iris = mix(iris, iris * vec3(1.22, .88, .52), 1.0 - smoothstep(.36, .74, r));
        iris *= 1.0 - .68 * smoothstep(.74, .98, r);
        iris = mix(vec3(.003, .002, .005), iris, smoothstep(.38 - w, .38 + w, r));
        float occlusion = saturate(1.0 + (finish.z + 4.0) / .45);
        vec3 sclera = mix(vec3(.54, .50, .47), vec3(.39, .21, .17), smoothstep(1.23, 2.4, r));
        base = mix(iris, sclera, smoothstep(.93 - w, 1.0 + w, r));
        base *= occlusion * (1.0 - .33 * smoothstep(.06, .86, uv.y));
        // Project the emitter onto a convex cornea in iris space. Widen its
        // reflection with the emitter and attenuate when the eye turns away.
        vec3 horizontal = brushAxis(v);
        vec3 vertical = cross(v, horizontal);
        vec2 catchlight = vec2(dot(h, horizontal), dot(h, vertical)) * .98;
        float glint = length(uv - catchlight);
        float radius = .075 + .41 * spread;
        float energy = radius * radius / (radius * radius + .48 * w * w);
        float visible = lit * occlusion * smoothstep(-.12, .3, nl) * smoothstep(-.65, -.08, dot(v, light));
        extra = visible * energy * min(sun * .6, vec3(2.0))
              * (1.0 - smoothstep(max(0.0, radius - .025 - w), radius + .025 + w, glint));
        float gloss = 1.0 / (1.0 + 45.0 * spread * spread);
        spec = occlusion * vec3(.017 * pow(nh, 32.0) + .19 * gloss * pow(nh, 720.0 * gloss));
    } else if (part == 5) {
        // Fabric.
        float weave = sin(uv.x * 4.0) * sin(uv.y * 4.0);
        base *= 1.0 + .06 * weave * (1.0 - smoothstep(.24, .8, footprint));
        extra = rim * (base * .36 + .017);
        spec *= .26;
    } else if (part == 7) {
        // Ink, for brows and lashes. Leather keeps the plain finish above.
        spec = vec3(0.0);
    }
    return base * fill + lit * sun * (base * diffuse + spec * saturate(3.0 * nl)) + extra;
}
#endif

void main() {
    CoreIn fragIn = CoreIn(vec4(gl_FragCoord.x, targetSize.y - gl_FragCoord.y, gl_FragCoord.z, gl_FragCoord.w),
                           vWorldPoint, vNormal, vAlbedo, vFinish, vReflection, vEmission, vTag, vLightClip, vLocal);
#if ASHEN_AREA_LIGHT == 2
    float lit = lampVisibility(vLightClip.xyz, normalize(vNormal));
#else
    float lit = coreVisibility(vLightClip, view.viewportAndFlags.z > 0.0);
#endif
    vec3 finish = vFinish;
#if ASHEN_FIGURES
    bool figure = finish.z < 0.0;
    float detail = max(length(dFdx(vFinish.xy)), length(dFdy(vFinish.xy)));
    if (figure) {
        finish = vec3(.57, 0.0, 0.0);
#if ASHEN_AREA_LIGHT != 2
        if (view.viewportAndFlags.z > 0.0) lit = figureVisibility(vLightClip, normalize(vNormal));
#endif
    }
#endif
    float mirrorMode = view.viewportAndFlags.w;
    vec3 p = vWorldPoint;
    if (mirrorMode < 0.0 && (p.z < view.eyeAndPlane.w + .002 || vReflection > 0.0))
        discard;
    vec3 n = normalize(vNormal);
    vec3 eyeVector = view.eyeAndPlane.xyz - p;
    vec3 v = normalize(eyeVector);
    vec3 light = view.directionAndPower.xyz;
    float strength = view.directionAndPower.w, spread = 0.0;
#if ASHEN_AREA_LIGHT
    coreEmitter(p, light, strength, spread);
#endif
    float nl = max(dot(n, light), 0.0);
#if ASHEN_AREA_LIGHT
#if ASHEN_AREA_LIGHT == 2
    nl = max(dot(n, normalize(lampPoint.xyz - p)), 0.0); // Subframes smooth the terminator.
#else
    if (spread > 0.0) {
        // Smooth the terminator over the angular diameter of the source.
        float edge = max(0.0, dot(n, light) + spread);
        if (edge < 2.0 * spread) nl = edge * edge / (4.0 * spread);
        // The shadow map looks along the sun. It calls every surface turned away
        // from the sun dark, with a stepped edge, even where the lamp shines on it.
        // Leave those surfaces to the terminator of the lamp.
        lit = mix(1.0, lit, smoothstep(0.0, .3, dot(n, view.directionAndPower.xyz)));
    }
#endif
#endif
    float variation = finish.z * (.55 * (coreGrain(p * 2.5) - .5) + .38 * (coreGrain(p * 18.0) - .5));
    vec3 base = vAlbedo * (1.0 + variation);
    vec3 sky = mix(vec3(.50, .43, .39), vec3(.81, .94, 1.13), .5 + .5 * n.z);
    float sharp = mix(170.0, 5.0, finish.x * finish.x), power = sharp;
#if ASHEN_AREA_LIGHT
    // Widen the highlight with the source and lower its peak to bound the energy.
    power /= 1.0 + power * spread * spread * .0625;
#endif
    float shine = pow(max(dot(n, normalize(light + v)), 0.0), power);
#if ASHEN_AREA_LIGHT
    shine *= (power + 2.0) / (sharp + 2.0);
#endif
#if ASHEN_GLASS
    vec3 optics = coreOptics(vOptics);
    float transmission = optics.x, brush = optics.y;
    vec3 halfDir = (light + v) * inversesqrt(max(1e-8, dot(light + v, light + v)));
    vec3 px = dFdx(p), py = dFdy(p), hx = dFdx(n - halfDir), hy = dFdy(n - halfDir);
    if (brush > 0.0) {
        // Circular brushing on upright shafts, planar strokes on caps. Broaden the
        // highlight across the grooves and narrow it along them.
        float coverage = max(1.0, view.shutter.w);
        float variance = min(.04, (dot(hx, hx) + dot(hy, hy)) / (24.0 * coverage)) + spread * spread * .0625;
        vec3 tangent = brushAxis(n);
        vec3 streak = cross(n, tangent);
        float stretch = 1.0 + 4.0 * brush;
        vec2 lobe = sharp * vec2(stretch, 1.0 / stretch);
        vec2 cone = lobe / (1.0 + lobe * variance);
        vec2 h = vec2(dot(halfDir, tangent), dot(halfDir, streak));
        shine = exp(-.5 * dot(cone, h * h)) * sqrt(cone.x * cone.y) / sharp * smoothstep(0.0, .25, dot(n, halfDir));
        vec2 width = vec2(dot(px, streak), dot(py, streak));
        base *= 1.0 + .11 * brush * filteredWave(dot(p, streak) * 2700.0, width * 2700.0, coverage);
    }
#endif
    vec3 spec = mix(vec3(.055), base, finish.y) * (1.0 - .72 * finish.x) * shine;
    float rim = pow(1.0 - saturate(dot(n, v)), 3.0);
    vec3 radiance = view.sunlightAndAmbient.w * sky * base
                  + lit * strength * view.sunlightAndAmbient.xyz
                    * (base * nl + spec * nl * 2.8);
    radiance += finish.y * (.08 + .28 * rim) * sky * base;
#if ASHEN_FIGURES
    if (figure)
        radiance = figureSurface(base, vFinish, detail, n, v, light, lit,
                                 strength * view.sunlightAndAmbient.xyz,
                                 view.sunlightAndAmbient.w * sky, spread);
#endif
#if ASHEN_GLASS
    float passing = 0.0; // the share of the view behind the glass, which has its fog already
    if (transmission > 0.0) {
        float fresnel = .04 + .96 * pow(1.0 - saturate(abs(dot(n, v))), 5.0);
#if ASHEN_GLASS >= 2 && ASHEN_SMOKE != 2
        vec3 through = seeThrough(p, -v, dot(n, v) < 0.0 ? -n : n, base, optics.z);
        passing = transmission * (1.0 - fresnel);
#else
        // Nothing behind the glass is drawn through it. Tint the sky along the
        // refracted ray instead, and keep the silhouette and the bright rim.
        vec3 dir = refract(-v, dot(n, v) < 0.0 ? -n : n, 1.0 / 1.5);
        vec3 env = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, saturate(dir.z));
        vec3 through = pow(max(env, vec3(0.0)), vec3(2.2)) * glassFilter(base, optics.z > 0.0 ? optics.z : .006);
#endif
        through = mix(through, sky, fresnel);
        radiance = mix(radiance, through + spec * nl * lit * strength * view.sunlightAndAmbient.xyz, transmission);
    }
#endif
    radiance += vEmission * base;
#if ASHEN_SMOKE == 2
#if ASHEN_GLASS == 2
    // Smoke behind glass goes into the picture that the glass bends, the rest over the glass.
    float glassAt = texelFetch(layerFront, ivec2(gl_FragCoord.xy), 0).r;
    bool before = glassAt < 1.0 && gl_FragCoord.z < glassAt;
    if (smokeSide == 1 && before || smokeSide == 2 && !before) discard;
#endif
    // The program for puffs of smoke. The Mac keeps this share of a puff's pixels at random and
    // lets film average them. Blending the puffs from back to front gives that average at once.
    float share = .065 * pow(saturate(dot(n, v)), 2.0);
    radiance = base * (.82 * view.sunlightAndAmbient.w
                       + .23 * strength * view.sunlightAndAmbient.xyz + vEmission);
#endif
#if ASHEN_QUALITY
    vec3 rgb = pow(max(radiance, vec3(0.0)), vec3(1.0 / 2.2));
#else
    vec3 rgb = pow(1.0 - exp(-max(radiance, vec3(0.0))), vec3(1.0 / 2.2));
#endif
    float air = exp(-view.horizonAndFog.w * length(eyeVector));
#if ASHEN_GLASS >= 2
    air = mix(air, 1.0, passing);
#endif
    rgb = mix(view.horizonAndFog.xyz, rgb, air);
    if (mirrorMode > 0.0 && vReflection > 0.0) {
        float t = view.zenithAndTime.w;
        float w1 = sin(p.y * 4.3 + p.x * .69 + t * 1.4);
        float w2 = sin(p.y * 11.7 - p.x * 1.4 - t * 1.85);
        vec2 uv = gl_FragCoord.xy / view.viewportAndFlags.xy;
        // OpenGL targets are bottom-up, so the vertical ripple has the opposite
        // sign to Metal's top-down version. Both move the image the same way.
        vec2 ripple = vec2(.0018 * (w1 + w2 * .44), .0052 * (w1 + w2 * .62)) / (1.0 + .025 * length(eyeVector));
        vec3 reflected = textureLod(mirrorMap, clamp(uv + ripple, vec2(.002), vec2(.998)), 0.0).rgb;
#if ASHEN_QUALITY
        reflected = pow(max(reflected, vec3(0.0)), vec3(1.0 / 2.2));
#endif
        float grazing = 1.0 - abs(dot(n, v));
        rgb = mix(rgb, reflected, vReflection * (.20 + .79 * grazing * grazing));
    }
    float clear = 0.0, mark = 0.0; // Metal only, declared so the same shot compiles
    // ASHEN_SURFACE
#if ASHEN_QUALITY
    rgb = pow(max(rgb, vec3(0.0)), vec3(2.2));
#endif
#if ASHEN_SMOKE == 2
    fragColor = vec4(rgb, share);
#else
    fragColor = vec4(rgb, 1.0);
#endif
}

//// layer.frag
// One layer of glass for refraction: the nearest surface behind the layer before.
out vec4 fragColor;
#if ASHEN_GLASS == 2
in vec3 vNormal;
in vec3 vAlbedo;
flat in float vOptics;
uniform sampler2D lastLayer;
uniform int layerIndex;
void main() {
    if (layerIndex > 0 && gl_FragCoord.z <= texelFetch(lastLayer, ivec2(gl_FragCoord.xy), 0).r) discard;
    // An octahedral normal, then the colour and thickness as four bytes.
    vec3 n = vNormal / (abs(vNormal.x) + abs(vNormal.y) + abs(vNormal.z));
    vec2 fold = (1.0 - abs(n.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(n.xy, vec2(0.0)));
    uvec4 bytes = uvec4(vec4(sqrt(saturate(vAlbedo)), coreOptics(vOptics).z / .255) * 255.0 + .5);
    fragColor = vec4((n.z >= 0.0 ? n.xy : fold) * .5 + .5, vec2(bytes.xz * 256u + bytes.yw) / 65535.0);
}
#else
void main() {
    fragColor = vec4(0.0);
}
#endif

//// integrate.frag
// Film adds each subframe to the frame's mean. The host blends the shares together.
out vec4 fragColor;
uniform sampler2D coreImage;
void main() {
    vec3 color = clamp(texelFetch(coreImage, ivec2(gl_FragCoord.xy), 0).rgb, 0.0, 65504.0);
    fragColor = vec4(color / view.shutter.w, 1.0);
}

//// post.frag
// One pass per output pixel, like corePack. xy and image reads are top-down.
in vec2 ndc;
out vec4 fragColor;
uniform sampler2D coreImage;

vec4 imageRead(uvec2 at) {
    ivec2 size = textureSize(coreImage, 0);
    return texelFetch(coreImage, ivec2(int(at.x), size.y - 1 - int(at.y)), 0);
}

#if ASHEN_QUALITY
vec3 filmFinish(vec3 c) {
    c = clamp(c * view.weather.w, 0.0, 4096.0);
#if !ASHEN_HDR
    // Keep shadow levels and compress bright colors toward white gradually.
    float peak = max(c.r, max(c.g, c.b));
    vec3 over = max(c - .34, vec3(0.0));
    vec3 shoulder = min(c, vec3(.34)) + .66 * over / (over + .66);
    float x = max(0.0, peak - .34);
    vec3 hue = c * ((.34 + .66 * x / (x + .66)) / max(peak, .34));
    c = mix(shoulder, hue, .35 * (1.0 - smoothstep(1.5, 6.0, peak)));
#endif
    return pow(c, vec3(1.0 / 2.2));
}
#endif

#if ASHEN_HDR
// Linear Rec.709 -> Rec.2020 -> ST 2084, as in corePQ on the Mac. White is 203 nits, and light
// above 400 nits rolls off toward 1000. FFmpeg makes video-range 10-bit 4:2:0 out of it.
vec3 corePQ(vec3 color) {
    vec3 rgb = pow(max(color, vec3(0.0)), vec3(2.2));
    vec3 nits = 203.0 * vec3(dot(rgb, vec3(.627404, .329283, .043313)),
                             dot(rgb, vec3(.069097, .919540, .011363)),
                             dot(rgb, vec3(.016391, .088013, .895596)));
    float peak = max(nits.r, max(nits.g, nits.b));
    if (peak > 400.0) nits *= (1000.0 - 600.0 * exp((400.0 - peak) / 600.0)) / peak;
    vec3 m = pow(nits * .0001, vec3(2610.0 / 16384.0));
    return pow((3424.0 / 4096.0 + (2413.0 / 128.0) * m) / (1.0 + (2392.0 / 128.0) * m), vec3(2523.0 / 32.0));
}
#endif

void main() {
    ivec2 size = textureSize(coreImage, 0);
    uvec2 xy = uvec2(uint(gl_FragCoord.x), uint(size.y - 1 - int(gl_FragCoord.y)));
    vec3 color = imageRead(xy).rgb;
#if ASHEN_QUALITY
    color = filmFinish(color);
#endif
    float mark = 0.0;
    // ASHEN_POST
#if ASHEN_HDR
    color = corePQ(color);
#endif
    fragColor = vec4(saturate(color), 1.0);
}
