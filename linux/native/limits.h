// What one call into the sculptor may take: an amount of memory and a number of seconds.
//
// Added 2026-12-25 by qxp1X, unofficial Linux work.
#pragma once
#include <cstdint>
#include <exception>

struct Late : std::exception {};                                        // thrown between two pieces of work once the time is up
// While one of these lives, memory past `bytes` throws std::bad_alloc and work past `seconds` throws Late, on every thread.
struct Limits {
    Limits(int64_t bytes, double seconds);
    ~Limits();
};
