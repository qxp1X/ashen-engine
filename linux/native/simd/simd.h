// The part of a vector library that mac/metal/Cloth.cpp and Clay.cpp use, in plain C++17 for Linux.
// Written from those two files and public documentation. It holds nothing of Apple's header of this name.
// Three floats take the room of four, as there. Everything else goes number by number, and the compiler
// is free to do several at a time.
//
// Modified 2026-12-25 by qxp1X, unofficial Linux work: written anew in place of nirzaf's header of this name.
#pragma once
#include <cmath>

struct alignas(16) simd_float3 {
    float x, y, z;
    float &operator[](int i) { return i == 0 ? x : i == 1 ? y : z; }
    const float &operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
};
struct simd_int3 { int x, y, z; };                                      // what a comparison gives: -1 where it holds, 0 elsewhere

#define SHIM_SIMD(op) \
    inline simd_float3 operator op(simd_float3 a, simd_float3 b) { return {a.x op b.x, a.y op b.y, a.z op b.z}; } \
    inline simd_float3 operator op(simd_float3 a, float b) { return {a.x op b, a.y op b, a.z op b}; } \
    inline simd_float3 operator op(float a, simd_float3 b) { return {a op b.x, a op b.y, a op b.z}; } \
    inline simd_float3 &operator op##=(simd_float3 &a, simd_float3 b) { return a = a op b; } \
    inline simd_float3 &operator op##=(simd_float3 &a, float b) { return a = a op b; }
SHIM_SIMD(+)
SHIM_SIMD(-)
SHIM_SIMD(*)
SHIM_SIMD(/)
#undef SHIM_SIMD
inline simd_float3 operator-(simd_float3 a) { return {-a.x, -a.y, -a.z}; }
inline simd_int3 operator<(simd_float3 a, simd_float3 b) { return {-(a.x < b.x), -(a.y < b.y), -(a.z < b.z)}; }
inline simd_int3 operator>(simd_float3 a, simd_float3 b) { return b < a; }

inline float simd_min(float a, float b) { return a < b || b != b ? a : b; }     // the number, where the other is none
inline float simd_max(float a, float b) { return a > b || b != b ? a : b; }
inline float simd_clamp(float a, float low, float high) { return simd_min(simd_max(a, low), high); }
inline simd_float3 simd_min(simd_float3 a, simd_float3 b) { return {simd_min(a.x, b.x), simd_min(a.y, b.y), simd_min(a.z, b.z)}; }
inline simd_float3 simd_max(simd_float3 a, simd_float3 b) { return {simd_max(a.x, b.x), simd_max(a.y, b.y), simd_max(a.z, b.z)}; }
inline simd_float3 simd_abs(simd_float3 a) { return {std::fabs(a.x), std::fabs(a.y), std::fabs(a.z)}; }
inline float simd_reduce_min(simd_float3 a) { return simd_min(simd_min(a.x, a.y), a.z); }
inline bool simd_any(simd_int3 a) { return (a.x | a.y | a.z) < 0; }

inline float simd_dot(simd_float3 a, simd_float3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline simd_float3 simd_cross(simd_float3 a, simd_float3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
inline float simd_length_squared(simd_float3 a) { return simd_dot(a, a); }
inline float simd_length(simd_float3 a) { return std::sqrt(simd_dot(a, a)); }
inline float simd_distance_squared(simd_float3 a, simd_float3 b) { return simd_length_squared(a-b); }
