// Cloth and clay for Linux: the Mac's own two files, unchanged, and calls that come back with an answer when the
// work takes more memory or time than it may. studio/native.py builds this and checks what goes in.
//
// Added 2026-12-25 by qxp1X, unofficial Linux work.
#include "../../mac/metal/Cloth.cpp"
#include "../../mac/metal/Clay.cpp"
#include "limits.h"
#include <stdexcept>

namespace {
enum { FINE, MEMORY, TIME, OTHER };
template <class F> int within(int64_t bytes, double seconds, const F &work) {
    const Limits limits(bytes, seconds);
    try { work(); return FINE; }
    catch (const std::bad_alloc &) { return MEMORY; }
    catch (const std::length_error &) { return MEMORY; }
    catch (const Late &) { return TIME; }
    catch (...) { return OTHER; }
}
}

extern "C" {
int ashen_linux_cloth(const ClothStep *step, int64_t bytes, double seconds) { return within(bytes, seconds, [&] { ashen_cloth(step); }); }

int ashen_linux_clay(const ClayStroke *strokes, int count, const float *data, int groups, int group, const float *base,
                     const float *box, const float *cells, int64_t *sizes, int64_t bytes, double seconds) {
    const int failed = within(bytes, seconds, [&] { ashen_clay(strokes, count, data, groups, group, base, box, cells, sizes); });
    if (failed) { made.clear(); made.shrink_to_fit(); }
    return failed;
}

int ashen_linux_clay_take(float *p, float *n, float *look, uint32_t *id, int64_t bytes, double seconds) {
    return within(bytes, seconds, [&] { ashen_clay_take(p, n, look, id); });
}

int ashen_linux_clay_field(const ClayStroke *strokes, int count, const float *data, int groups, int group, const float *p, int64_t n,
                           float reach, float *d, int64_t bytes, double seconds) {
    return within(bytes, seconds, [&] { ashen_clay_field(strokes, count, data, groups, group, p, n, reach, d); });
}

int ashen_linux_clay_wear(float *xyz, int64_t n, const uint32_t *link, const float *rest, const float *give, int64_t m, const float *hold,
                          const float *grid, const int *dims, const float *corner, float cell, float gap, float grip, float seconds, int steps,
                          int64_t bytes, double most) {
    return within(bytes, most, [&] { ashen_clay_wear(xyz, n, link, rest, give, m, hold, grid, dims, corner, cell, gap, grip, seconds, steps); });
}

int ashen_linux_stroke_size() { return int(sizeof(ClayStroke)); }
}
