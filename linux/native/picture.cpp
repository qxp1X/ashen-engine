// Pictures for Linux: painting what was hidden and pulling edges tight, as the Mac does it. studio/painting.py puts the
// two functions of mac/metal/Picture.mm where the line with its name stands, and builds this with dispatch.cpp.
//
// Added 2026-12-25 by qxp1X, unofficial Linux work.
#include "dispatch/dispatch.h"
#include "limits.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
// The Mac's bands take a block, which is an extension of Apple's compiler. These take any function.
template <class F> void bands(int n, const F &work) {
    const int k = std::max(1, std::min(n/8, 48));
    struct Call { int n, k; const F *work; } call{n, k, &work};
    dispatch_apply_f(k, DISPATCH_APPLY_AUTO, &call, [](void *context, size_t i) {
        const Call &c = *static_cast<Call *>(context); const int64_t at = int64_t(i);
        (*c.work)(int(c.n*at/c.k), int(c.n*(at+1)/c.k));
    });
}
}

//// mac/metal/Picture.mm

namespace {
template <class F> int within(int64_t bytes, double seconds, const F &work) {
    const Limits limits(bytes, seconds);
    try { work(); return 0; }
    catch (const std::bad_alloc &) { return 1; }
    catch (const std::length_error &) { return 1; }
    catch (const Late &) { return 2; }
    catch (...) { return 3; }
}
}

extern "C" {
int ashen_linux_picture_fill(float *rgb, const uint8_t *hole, const uint8_t *known, int w, int h, int64_t bytes, double seconds) {
    return within(bytes, seconds, [&] { ashen_picture_fill(rgb, hole, known, w, h); });
}

int ashen_linux_picture_sharpen(float *light, int w, int h, int rounds, float width, float strength, int64_t bytes, double seconds) {
    return within(bytes, seconds, [&] { ashen_picture_sharpen(light, w, h, rounds, width, strength); });
}
}
