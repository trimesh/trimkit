// wasm.hpp: the platform of WebAssembly (wasm32-wasip1), which platform.hpp
// is in its entirety when it is built for trimkit.wasm (src/wasm.cpp).
//
// A wasip1 module has one thread, no signals, no fork and no CPUs to count,
// so every function here is the trivial answer, by the same names
// platform.hpp gives them. There is one CPU, so the pool never starts a
// worker (parallel.hpp caps workers at the CPUs less one) and the calling
// thread runs every range itself. Nothing else could change a word it waited
// on, so a wait would never end: one reached is a broken promise, and a
// thread start fails as one does when the system refuses it. A body's
// exception is a C++ one, as wasm's exception handling carries it
// (-fwasm-exceptions), so a failure is an exception_ptr as on every native
// platform.
#pragma once

#if !defined(__wasm__)
#error "src/wasm.hpp is the platform of trimkit.wasm alone (`uv run scripts wasm`)"
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <time.h>

namespace trimkit::platform {

static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t) &&
              std::atomic<std::uint32_t>::is_always_lock_free);
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

constexpr bool MODEL_CHECKING = false;

// Nanoseconds on WASI's monotonic clock
inline std::int64_t monotonic_ns() {
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (static_cast<std::int64_t>(now.tv_sec) * 1'000'000'000) + now.tv_nsec;
}

inline void cpu_relax() {}

constexpr std::uint32_t FOREVER = UINT32_MAX;

// a broken promise: said on stderr (the host's, if it gave one), then a trap
[[noreturn]] inline void fail_fast(const char* reason) {
    (void)std::fputs("trimkit: broken promise: ", stderr);
    (void)std::fputs(reason, stderr);
    (void)std::fputc('\n', stderr);
    std::abort();
}

// With one thread nothing else can change the word: a wait would never end
inline void wait_while_equal(std::atomic<std::uint32_t>& /*word*/, std::uint32_t /*expected*/,
                             std::uint32_t /*timeout_ms*/) {
    fail_fast("a wait with one thread: nothing can wake it");
}
// no thread sleeps on a word, so there is none to wake
inline void wake_all(std::atomic<std::uint32_t>& /*word*/) {}
inline std::uint32_t wake_some(std::atomic<std::uint32_t>& /*word*/, std::uint32_t /*count*/) { return 0; }

// wasip1 has no threads to start
inline bool start_detached_thread(void* (* /*entry*/)(void*), std::size_t /*stack_bytes*/) { return false; }
inline void name_this_thread() {}

inline std::uint32_t cpus_online() { return 1; }
inline std::uint32_t cpus_in_affinity() { return 1; }
inline std::uint32_t cpus_in_quota() { return 1; }

// no fork: no child ever runs a hook, and the generation never moves
inline std::uint32_t fork_generation() { return 0; }
inline bool on_fork_child(void (* /*hook*/)()) { return true; }

using Failure = std::exception_ptr;

template <typename Error>
Failure failure() {
    return std::make_exception_ptr(Error{});
}

template <typename Run, typename Ending>
Failure run_catching(const Run& run, const Ending& /*ending*/) {
    try {
        run();
        return nullptr;
    } catch (...) {
        return std::current_exception();
    }
}

}  // namespace trimkit::platform
