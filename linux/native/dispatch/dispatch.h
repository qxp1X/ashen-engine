// The one call of Grand Central Dispatch that mac/metal/Clay.cpp makes, for Linux. dispatch.cpp has the threads.
// Written from that file and public documentation. It holds nothing of Apple's header of this name.
//
// Added 2026-12-25 by qxp1X, unofficial Linux work.
#pragma once
#include <cstddef>

typedef struct shim_queue *dispatch_queue_t;
#define DISPATCH_APPLY_AUTO ((dispatch_queue_t)0)

// Calls work(context, i) for every i below n, several at a time and in no order, and returns when all are done.
// Unlike the original it also stops when a call throws, and throws the same thing where it was called.
void dispatch_apply_f(size_t n, dispatch_queue_t queue, void *context, void (*work)(void *, size_t));
