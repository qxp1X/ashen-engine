// Threads for mac/metal/Clay.cpp on Linux, and an end to work that asks for too much memory or time.
//
// The threads stay between calls, because cloth asks for them tens of thousands of times. The one that calls
// works too, so nothing waits for a thread that could not be started or that a fork left behind.
//
// Added 2026-12-25 by qxp1X, unofficial Linux work.
#include "dispatch/dispatch.h"
#include "limits.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <malloc.h>
#include <mutex>
#include <new>
#include <pthread.h>
#include <thread>
#include <unistd.h>

namespace {
using Clock = std::chrono::steady_clock;
// Memory is counted for all of this library. Each thread keeps small change to itself until it is worth telling.
std::atomic<int64_t> taken{0}, most{INT64_MAX};
std::atomic<int64_t> until{INT64_MAX};                                  // in the clock's own ticks
thread_local int64_t change = 0;
const int64_t WORTH = 1<<18;

inline void count(int64_t bytes) {
    change += bytes;
    if (change > WORTH || change < -WORTH) { taken.fetch_add(change, std::memory_order_relaxed); change = 0; }
}

struct Job {
    size_t n; void *context; void (*work)(void *, size_t);
    std::atomic<size_t> next{0}; std::atomic<bool> failed{false};
    std::exception_ptr wrong;
    void run() {
        const int64_t end = until.load(std::memory_order_relaxed);
        for (size_t i; !failed.load(std::memory_order_relaxed) && (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) {
            try {
                if (end != INT64_MAX && Clock::now().time_since_epoch().count() > end) throw Late();
                work(context, i);
            } catch (...) {
                if (!failed.exchange(true)) wrong = std::current_exception();
            }
        }
    }
};

struct Pool {
    const pid_t owner = getpid();
    std::mutex calling, lock;                                           // one call at a time, and what follows below
    std::condition_variable come, left;
    Job *job = nullptr; int seats = 0, inside = 0, hired = 0;

    void live() {
        std::unique_lock<std::mutex> hold(lock);
        for (;;) {
            come.wait(hold, [&] { return job && seats > 0; });
            Job *mine = job; --seats; ++inside; hold.unlock();
            mine->run();
            hold.lock(); if (!--inside) left.notify_one();
        }
    }
    void hire(int wanted) {
        sigset_t all, before; sigfillset(&all); pthread_sigmask(SIG_SETMASK, &all, &before);      // Ctrl-C belongs to Python's own thread
        try { for (; hired < wanted; ++hired) std::thread([this] { live(); }).detach(); } catch (const std::exception &) {}       // fewer do as well
        pthread_sigmask(SIG_SETMASK, &before, nullptr);
    }
    void apply(Job &work, int others) {
        if (hired < others) hire(others);
        { std::lock_guard<std::mutex> hold(lock); job = &work; seats = others; }
        for (int i = 0; i < others; ++i) come.notify_one();
        work.run();
        std::unique_lock<std::mutex> hold(lock); job = nullptr; left.wait(hold, [&] { return !inside; });
    }
};
std::atomic<int> threads{1};
std::atomic<Pool *> pool{nullptr};                                      // never taken down, so no thread outlives what it uses
}

void dispatch_apply_f(size_t n, dispatch_queue_t, void *context, void (*work)(void *, size_t)) {
    Job job; job.n = n; job.context = context; job.work = work;
    const int others = int(std::min(size_t(threads.load()), n))-1;
    Pool *p = pool.load();
    if (others > 0 && (!p || p->owner != getpid())) {                   // the first call here, or the first after a fork
        Pool *fresh = new Pool; if (pool.compare_exchange_strong(p, fresh)) p = fresh; else delete fresh;
    }
    std::unique_lock<std::mutex> mine;
    if (others > 0) mine = std::unique_lock<std::mutex>(p->calling, std::try_to_lock);
    if (mine.owns_lock()) p->apply(job, others); else job.run();        // somebody else has the threads, or one is enough
    if (job.wrong) std::rethrow_exception(job.wrong);
}

Limits::Limits(int64_t bytes, double seconds) {
    most = taken.load()+bytes;
    until = (Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds))).time_since_epoch().count();
}
Limits::~Limits() { most = INT64_MAX; until = INT64_MAX; }

extern "C" void ashen_linux_threads(int n) { threads = n < 1 ? 1 : n > 256 ? 256 : n; }

// Everything the sculptor keeps comes from here. exports.map keeps these to this library.
void *operator new(std::size_t size) {
    const int64_t end = most.load(std::memory_order_relaxed);
    if (end != INT64_MAX && (size > size_t(INT64_MAX)/2 || taken.load(std::memory_order_relaxed)+change+int64_t(size) > end)) throw std::bad_alloc();
    void *p = std::malloc(size ? size : 1);
    if (!p) throw std::bad_alloc();
    count(int64_t(malloc_usable_size(p))); return p;
}
void operator delete(void *p) noexcept { if (p) { count(-int64_t(malloc_usable_size(p))); std::free(p); } }
void operator delete(void *p, std::size_t) noexcept { operator delete(p); }
void *operator new[](std::size_t size) { return operator new(size); }
void operator delete[](void *p) noexcept { operator delete(p); }
void operator delete[](void *p, std::size_t) noexcept { operator delete(p); }
