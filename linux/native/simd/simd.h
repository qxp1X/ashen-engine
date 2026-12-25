#pragma once
// The float3 operations used by mac/metal/Cloth.cpp. Only the Linux cloth
// build adds this directory to the include path. The C ABI uses packed floats.
#include <algorithm>
#include <cmath>

struct simd_float3 {
    float x, y, z;
    void operator+=(simd_float3 v) { x += v.x; y += v.y; z += v.z; }
    void operator-=(simd_float3 v) { x -= v.x; y -= v.y; z -= v.z; }
    void operator*=(float s) { x *= s; y *= s; z *= s; }
};

using ClothVec = simd_float3;
inline ClothVec operator+(ClothVec a, ClothVec b) { a += b; return a; }
inline ClothVec operator-(ClothVec a, ClothVec b) { a -= b; return a; }
inline ClothVec operator*(ClothVec a, float s) { a *= s; return a; }
inline ClothVec operator/(ClothVec a, float s) { return {a.x/s, a.y/s, a.z/s}; }
inline ClothVec operator+(ClothVec a, float s) { return {a.x+s, a.y+s, a.z+s}; }
inline ClothVec operator-(ClothVec a, float s) { return a + (-s); }

struct ClothMask { bool x, y, z; };
inline ClothMask operator<(ClothVec a, ClothVec b) { return {a.x<b.x, a.y<b.y, a.z<b.z}; }
inline ClothMask operator>(ClothVec a, ClothVec b) { return b < a; }
inline bool simd_any(ClothMask m) { return m.x || m.y || m.z; }

inline float simd_dot(ClothVec a, ClothVec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline float simd_length_squared(ClothVec v) { return simd_dot(v, v); }
inline float simd_length(ClothVec v) { return std::sqrt(simd_length_squared(v)); }
inline float simd_clamp(float x, float lo, float hi) { return std::clamp(x, lo, hi); }
inline ClothVec simd_cross(ClothVec a, ClothVec b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline ClothVec simd_min(ClothVec a, ClothVec b) {
    return {std::min(a.x,b.x), std::min(a.y,b.y), std::min(a.z,b.z)};
}
inline ClothVec simd_max(ClothVec a, ClothVec b) {
    return {std::max(a.x,b.x), std::max(a.y,b.y), std::max(a.z,b.z)};
}
