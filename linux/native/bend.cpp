// Bones bend a sculpture and its corners are laid out before OpenGL draws it. Translated from coreBend, coreHang and
// coreFacing in mac/metal/Core.metal, which do the same on the GPU. Figures from pictures also join their arms to the
// trunk there. A sculpture never does.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <dispatch/dispatch.h>
#include <simd/simd.h>
#include <vector>

typedef simd_float3 V;

struct Bind {
    uint16_t weight[4];
    uint8_t bone[4];
    float middle[3], loose;
    uint16_t fall, own;                                                 // half precision, and a number for each lock
};
struct Q { float x, y, z, w; };
struct Bone {
    float now[3][4];
    Q turn;
    float late[3][3][4];
    float swell[4], air[4], round[2][4], shape[4];
};
static_assert(sizeof(Bind) == 32 && sizeof(Bone) == 288, "BIND and the bones of bones.py");

namespace {
inline float clamp1(float x) { return std::min(1.f, std::max(0.f, x)); }
inline float mixf(float a, float b, float t) { return a+(b-a)*t; }
inline V mixv(V a, V b, float t) { return a+(b-a)*t; }
inline V unit(V v) { return v/simd_length(v); }
inline V at(const float *p) { return {p[0], p[1], p[2]}; }
inline void put(float *p, V v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }
inline float half(uint16_t h) {
    const int e = h>>10&31, m = h&1023;
    return std::ldexp(float(e ? m+1024 : m), std::max(e, 1)-25)*(h>>15 ? -1.f : 1.f);
}
inline Q unit(Q q) { const float l = std::sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w); return {q.x/l, q.y/l, q.z/l, q.w/l}; }
inline void add(Q &q, Q t, float w) {
    if (q.x*t.x+q.y*t.y+q.z*t.z+q.w*t.w < 0.f) w = -w;
    q = {q.x+w*t.x, q.y+w*t.y, q.z+w*t.z, q.w+w*t.w};
}
inline V turned(Q q, V v) { const V a = {q.x, q.y, q.z}, t = simd_cross(a, v)*2.f; return v+t*q.w+simd_cross(a, t); }
inline V placed(const float (&m)[3][4], V p) {
    return {simd_dot(at(m[0]), p)+m[0][3], simd_dot(at(m[1]), p)+m[1][3], simd_dot(at(m[2]), p)+m[2][3]};
}

struct Out { V way; float far; };

// The way out of the body around a bone, and how far out a point is. Inside is less than nothing.
inline Out around(const Bone &o, V p) {
    const V flat = {1, o.shape[0], 1}, a = at(o.round[0])*flat, v = at(o.round[1])*flat-a, q = p*flat-a;
    const float t = clamp1(simd_dot(q, v)/std::max(simd_dot(v, v), 1e-12f));
    const V d = q-v*t;
    return {unit(d*flat+V{0, 1e-7f, 0}), (simd_length(d)-mixf(o.round[0][3], o.round[1][3], t))/o.shape[0]};
}

// The same for a point in the pose the body is in.
inline Out beside(const Bone &o, V p) {
    const V d = p-V{o.now[0][3], o.now[1][3], o.now[2][3]};
    const Out here = around(o, at(o.now[0])*d.x+at(o.now[1])*d.y+at(o.now[2])*d.z);
    return {{simd_dot(at(o.now[0]), here.way), simd_dot(at(o.now[1]), here.way), simd_dot(at(o.now[2]), here.way)}, here.far};
}

// The air is never quite still. It moves in soft waves that travel with the wind.
inline V stirred(V p, float t, float own) {
    const V a = V{1.7f, 2.3f, 1.9f}*t+V{6.28f, 3.1f, 4.7f}*own;
    return V{std::sin(a.x+3.1f*p.y+2.f*p.z)+.6f*std::sin(2.1f*a.y+5.f*p.x),
             std::sin(a.y+2.7f*p.z+3.f*p.x)+.6f*std::sin(1.7f*a.z+5.f*p.y),
             .5f*std::sin(a.z+2.9f*p.x+3.f*p.y)}/1.6f;
}

// Where something that hangs is. It is a weight on a string. The string leans as far as gravity, what carries it
// and the air have it, and stays as long as it is.
void hang(const Bind &b, const Bone *bones, int64_t count, V p, Q q, const float *air, float stir, V lag, bool faces, V &place, V &n) {
    const float own = float(b.own)/65535.f, fall = half(b.fall);
    // The end of a long one answers the air a little later.
    const V rest = turned(q, {0, 0, -1}), blown = {air[0], air[1], air[2]};
    const float t = air[3]-.35f*std::sqrt(fall), speed = simd_length(blown);
    const V waves = stirred(place-blown*(.6f*t), t*(1.f+.15f*speed), own);
    V wind = blown*(1.f+.4f*waves.y)+waves*(stir+.3f*speed);
    wind *= simd_length(wind)/10.f*fall/(fall+.07f);                    // near what holds it, it is stiff
    const V way = unit(mixv(rest, {0, 0, -1}, b.loose)+(lag/fall+wind)*b.loose+V{0, 0, -1e-4f});
    V lean = (way-rest)*fall, out = {0, 0, 0};
    // Blown against the body it lies down on it, and hardly slides.
    float room = 1e9f;
    for (int64_t k = 0; k < count; ++k) {
        const Bone &o = bones[k];
        if (o.shape[0] <= 0.f) continue;
        const Out here = beside(o, place);
        room = std::min(room, here.far-o.shape[2]);
        out += here.way*std::exp(-std::max(here.far-o.shape[2], 0.f)/.03f);
    }
    if (simd_dot(out, out) > 1e-20f) {
        out = unit(out);
        const float into = -simd_dot(lean, out)-.4f*std::max(room, 0.f);
        if (into > 0.f) lean = (lean+out*into)*(1.f-.7f*clamp1(into/simd_length(lean)));
    }
    place += lean;
    const V axis = simd_cross(rest, way);                               // it faces the way it leans
    const float cosine = simd_dot(rest, way);
    if (!faces && cosine > -.99f) n = n*cosine+simd_cross(axis, n)+axis*(simd_dot(axis, n)/(1.f+cosine));
    // What was outside the body stays outside it.
    for (int64_t k = 0; k < count; ++k) {
        const Bone &o = bones[k];
        if (o.shape[0] <= 0.f) continue;
        const Out here = beside(o, place);
        if (here.far < o.shape[2]) place += here.way*std::max(std::min(around(o, p).far, o.shape[2])-here.far, 0.f);
    }
}

void bend(const Bind &b, const Bone *bones, int64_t count, V p, bool faces, V &place, V &n) {
    const V middle = at(b.middle);
    const float own = float(b.own)/65535.f, fall = half(b.fall);
    const bool hangs = b.loose > 0.f && fall > 0.f;
    // A long lock swings slowly and a short one fast. What holds it is that far above it.
    const float beat = hangs ? std::clamp(std::log2(std::max(fall*(.75f+.6f*own), 1e-4f)/.07f)/1.6f, 0.f, 2.f) : 0.f;
    const int slow = std::min(int(beat), 1);
    const V held = p+V{0, 0, fall};
    Q q = {0, 0, 0, 0};
    V to = {0, 0, 0}, lag = {0, 0, 0};
    float swell = 0, stir = 0, air[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) {
        const float w = float(b.weight[k])/65535.f;
        if (w == 0.f) continue;
        const Bone &o = bones[b.bone[k]];
        add(q, o.turn, w);
        to += placed(o.now, middle)*w;
        swell += w*o.swell[0];
        if (!hangs) continue;
        lag += mixv(placed(o.late[slow], held), placed(o.late[slow+1], held), beat-float(slow))*w;
        for (int c = 0; c < 4; ++c) air[c] += w*o.air[c];
        stir += w*o.shape[1];
    }
    q = unit(q);
    place = to+turned(q, p-middle)*(1.f+swell);
    n = turned(q, n);
    if (hangs) hang(b, bones, count, p, q, air, stir, lag, faces, place, n);
}

// Which way the triangles around each point face, added up in their order so every run gives the same.
std::vector<float> facing(const float *points, int64_t n, const uint32_t *corners, int64_t triangles) {
    std::vector<float> sum(size_t(3*n), 0.f);
    for (int64_t i = 0; i < triangles; ++i) {
        const uint32_t *k = corners+3*i;
        const V a = at(points+3*size_t(k[0])), face = simd_cross(at(points+3*size_t(k[1]))-a, at(points+3*size_t(k[2]))-a)*1e6f;
        for (int c = 0; c < 3; ++c) for (int x = 0; x < 3; ++x) sum[3*size_t(k[c])+size_t(x)] += face[x];
    }
    return sum;
}

// Skin that stretches over a bend faces another way than its bones alone would turn it.
void restretch(const Bind &b, const Bone *bones, V before, V after, float *normal) {
    const float la = simd_length(before), lb = simd_length(after);
    if (la < 1e-9f || lb < 1e-9f) return;
    Q q = {0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) if (b.weight[k]) add(q, bones[b.bone[k]].turn, float(b.weight[k])/65535.f);
    const V a = turned(unit(q), before/la), to = after/lb;
    const float c = simd_dot(a, to);
    if (c > .99999f || c < -.5f) return;
    const V v = simd_cross(a, to), n = at(normal);
    put(normal, unit(n+simd_cross(v, n)+simd_cross(v, simd_cross(v, n))/(1.f+c)));
}

template <class F> void each(int64_t n, F f) {
    dispatch_apply_f(size_t(n), DISPATCH_APPLY_AUTO, &f, [](void *c, size_t i) { (*static_cast<F *>(c))(int64_t(i)); });
}
template <class F> void blocks(int64_t n, F f) {
    const int64_t K = 4096;
    each((n+K-1)/K, [&](int64_t j) { for (int64_t i = j*K; i < std::min(n, (j+1)*K); ++i) f(i); });
}
}

// Without corners, as for hair, only the bones turn the normals.
extern "C" void ashen_bend(const float *points, const float *normals, const Bind *bind, int64_t n, const Bone *bones, int64_t count,
                           const uint32_t *corners, int64_t triangles, float *bent, float *directions) {
    blocks(n, [&](int64_t i) {
        V place, way = at(normals+3*i);
        bend(bind[i], bones, count, at(points+3*i), corners != nullptr, place, way);
        put(bent+3*i, place);
        put(directions+3*i, way);
    });
    if (!corners) return;
    std::vector<float> sums[2];
    each(2, [&](int64_t k) { sums[k] = facing(k ? bent : points, n, corners, triangles); });
    blocks(n, [&](int64_t i) { restretch(bind[i], bones, at(&sums[0][size_t(3*i)]), at(&sums[1][size_t(3*i)]), directions+3*i); });
}

// Give every point of a sculpture one row, however many corners share it. `from` gets the first corner of each row and
// `index` the row of each corner, counted on from `base`. A point without a side gets a row for each corner, for it takes
// its side from the triangle. Says whether anything in `index` is new.
extern "C" void ashen_share(const float *normals, int64_t points, const uint32_t *corners, int64_t n, int kind, uint32_t base,
                            uint32_t *from, uint32_t *index, int64_t *rows, int *fresh) {
    const uint32_t none = ~0u;
    std::vector<uint32_t> row(size_t(points), none);
    uint32_t used = 0, other = 0;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t &mine = row[corners[i]];
        if (mine == none || (kind != 11 && !(simd_length_squared(at(normals+3*size_t(corners[i]))) > 1e-12f))) {
            from[used] = uint32_t(i);
            mine = used++;
        }
        other |= index[i]^(base+mine);
        index[i] = base+mine;
    }
    *rows = used;
    *fresh = other != 0;
}

// Lay a sculpture out as flatten.py does, one row for each corner: point, normal, colour and finish, then what its
// material and its copy give all of it, and last the point at rest where the row has room for it. `place` and `turn`
// hold the rows that take points and normals into the scene. With `from` there is a row only for each corner in it. `still` gets what the look of skin and hair needs on top,
// as said in deform.py.
extern "C" void ashen_spread(const float *points, const float *normals, const float *surface, const float *rest, const uint32_t *corners, const uint32_t *from, int64_t n,
                             const float (*place)[4], const float (*turn)[4], const float *row, int64_t wide, float *out, float *still, int kind) {
    blocks(n, [&](int64_t i) {
        const int64_t corner = from ? from[i] : i;
        const size_t k = 3*size_t(corners[corner]);
        const V p = at(points+k);
        V way = at(normals+k);
        if (kind != 11 && !(simd_length_squared(way) > 1e-12f)) {       // fewer points can leave one without a side
            const uint32_t *t = corners+corner/3*3;
            const V a = at(points+3*size_t(t[0]));
            way = simd_cross(at(points+3*size_t(t[1]))-a, at(points+3*size_t(t[2]))-a)*1e6f;
            if (!(simd_length_squared(way) > 1e-12f)) way = {0, 0, 1};
        }
        const V facing = {simd_dot(at(turn[0]), way), simd_dot(at(turn[1]), way), simd_dot(at(turn[2]), way)};
        float *o = out+i*wide;
        put(o, {simd_dot(at(place[0]), p)+place[0][3], simd_dot(at(place[1]), p)+place[1][3], simd_dot(at(place[2]), p)+place[2][3]});
        put(o+3, facing);
        std::copy(surface+2*k, surface+2*k+6, o+6);
        std::copy(row+12, row+wide, o+12);
        if (wide%4 == 3) put(o+wide-3, at(rest+k));
        if (!still) return;
        float *s = still+4*i;
        s[0] = s[1] = s[2] = s[3] = 0.f;
        if (kind == 9) put(s, at(rest+k));
        if (kind != 11) return;
        // The normals of hair run along it and finish.y is half its width, as in strandPoint in Core.metal.
        const float half_ = surface[2*k+4];
        const V side = unit(simd_cross(way, std::fabs(way.z) < .95f ? V{0, 0, 1} : V{0, 1, 0})), middle = p-side*half_;
        put(s, {simd_dot(at(place[0]), middle)+place[0][3], simd_dot(at(place[1]), middle)+place[1][3], simd_dot(at(place[2]), middle)+place[2][3]});
        s[3] = half_*simd_length({simd_dot(at(place[0]), side), simd_dot(at(place[1]), side), simd_dot(at(place[2]), side)});
    });
}
