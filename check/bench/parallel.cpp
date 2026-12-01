// src/parallel.hpp against what people write by hand, on the same work.
//
//   serial      the plain loop
//   pool        parallel.hpp's run_job
//   spawn       a std::thread per core started every call, an even split, joined
//   cv_static   a persistent pool (mutex and condition_variable), an even split
//   cv_chunks   the same pool, threads taking fixed chunks (count / (8 * threads))
//               from one atomic counter
//
// Every item spins for a calibrated cost, and each cell's costs are one of:
// even; scattered, heavy items at pseudo-random places in pseudo-random
// clusters and of pseudo-random weight from 2 to 128 times, small ones far
// likelier (no period or size a branch predictor, a prefetcher or a policy
// tuned by measuring could learn); or the first eighth 20 times (a
// front-loaded mesh). `callers` threads make the same call, each its own job
// and each as soon as its thread has started: one after another, microseconds
// apart, as callers come. `noise` threads of another process spin the whole
// time, as other work on a busy machine would. The ways take turns within
// each of 7 rounds, so a machine whose load drifts slows them alike, the
// serial loop runs just before the pool and just after it, and every core is
// run flat out just before each turn, so each starts at the same clock speed
// (warm_cores), and no core sleeps deeper than a wake can leave in a
// microsecond (start_keepers). Each caller times its own call. Each cell prints one JSON
// line: each way's best turn, from its first call beginning to its last
// returning, and the CPU time that turn took, in microseconds (this process's
// alone, read once its threads have settled, so a pool's spinning after the
// work counts against it); the most any caller's pool call was over the
// slower of that caller's own two serial loops, and the furthest any caller's
// two were apart, each in the median round (so the pool is held to the serial
// loop call by call, by rounds that also say what a call's timing is worth
// here); how many threads ran the pool's items and what the pool did for
// them over every round (publishes, wakes, sleeps, spawns, workers woken,
// time spent waking them and spinning, and wakes lost: built with
// TRIMKIT_PARALLEL_COUNTERS); the costliest single item and one first claim,
// the tail no dynamic schedule can promise to beat at the end of a job
// (src/parallel.hpp, policy::MIN_CLAIM_NS); and C, what the pool's policy
// takes a wake-up to cost (policy::WAKE_COST_NS), which `bench` reports
// beside what waking a worker cost its caller here. And every turn, with what
// the machine did to it, which the warm-up can't hold still: how long the
// process's threads waited, runnable, for a core (the kernel's count; on a
// busy machine others' work takes the bench's cores for milliseconds at a
// time), and how fast its items ran (their time beside their spins; the clock
// moves with the whole package's load), so `bench` gates on what the pool did
// and never on which turn the machine favoured (_bench_bounds).
// Every item is checked to run exactly once.
//
//   check/bench/parallel [threads] [callers] [noise] [most serial ns]
//
// Cells whose serial work would pass `most serial ns` (2 s by default) are skipped.
//
// `uv run scripts bench` builds it and gates on it (scripts/__main__.py).
#ifndef TRIMKIT_PARALLEL_COUNTERS
#define TRIMKIT_PARALLEL_COUNTERS 1
#endif
#include "../../src/parallel.hpp"

#include <dirent.h>
#include <sched.h>
#include <sys/prctl.h>
#include <signal.h>
#include <time.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

double spins_per_ns = 1.0;

[[gnu::noinline]] std::uint64_t spin(std::uint64_t iterations) {
    std::uint64_t x = iterations | 1;
    for (std::uint64_t i = 0; i < iterations; i++) {
        x = (x * 6364136223846793005ULL) + 1442695040888963407ULL;
    }
    return x;
}

void calibrate() {
    constexpr std::uint64_t ITERATIONS = 50'000'000;
    const auto start = std::chrono::steady_clock::now();
    volatile std::uint64_t sink = spin(ITERATIONS);
    (void)sink;
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
    spins_per_ns = static_cast<double>(ITERATIONS) / ns;
}

enum class Skew : std::uint8_t { Even, Scattered, FrontLoaded };
constexpr const char* SKEW_NAMES[] = {"even", "random 2-128x", "first 1/8 20x"};

// splitmix64, whose multiplies wrap by design (the overflow builtins say so)
std::uint64_t splitmix(std::uint64_t z) {
    std::uint64_t product = 0;
    __builtin_add_overflow(z, std::uint64_t{0x9e3779b97f4a7c15ULL}, &z);
    __builtin_mul_overflow(z ^ (z >> 30U), std::uint64_t{0xbf58476d1ce4e5b9ULL}, &product);
    __builtin_mul_overflow(product ^ (product >> 27U), std::uint64_t{0x94d049bb133111ebULL}, &product);
    return product ^ (product >> 31U);
}

// What each item costs, in spins, decided once per cell, so the timed loop is
// the same lookup whatever the skew. Scattered: each block of 256 items has a
// density, none, 1/256, 1/64 or 1/16 alike (so heavy items come in clusters
// and gaps, as a mesh's dense regions do), and each heavy item a weight of
// 2**k for k from 1 to 7 alike (2 times as often as 128): the same items,
// pseudo-random by index, for every way and round
std::vector<std::uint64_t> item_spins(std::size_t count, double item_ns, Skew skew) {
    constexpr std::uint64_t DENSITY_PER_4096[] = {0, 16, 64, 256};
    std::vector<std::uint64_t> spins(count);
    for (std::size_t i = 0; i < count; i++) {
        double weight = 1.0;
        if (skew == Skew::Scattered) {
            const std::uint64_t block = splitmix(i / 256);
            const std::uint64_t item = splitmix(~std::uint64_t{i});
            if (item % 4096 < DENSITY_PER_4096[block % 4]) {
                weight = std::ldexp(1.0, 1 + static_cast<int>((item >> 12U) % 7));
            }
        }
        if (skew == Skew::FrontLoaded && i < count / 8) {
            weight = 20.0;
        }
        spins[i] = static_cast<std::uint64_t>(weight * item_ns * spins_per_ns);
    }
    return spins;
}

// How fast a turn's items ran, which is the machine's: the time its ranges
// took, summed over every thread that ran them, beside the spins they did. A
// core's clock moves with the whole package's load (other cores', other
// processes'): the same serial loop took up to 1.3 times as long from one
// round of a cell to the next on idle cores of an i9-14900K. A slot a thread,
// each its own line, so no way pays a contended write a range
struct alignas(64) ItemClock {
    std::atomic<std::uint64_t> ns{0};
    std::atomic<std::uint64_t> spins{0};
};
constexpr unsigned ITEM_CLOCKS = 64;
ItemClock item_clocks[ITEM_CLOCKS];
std::atomic<unsigned> item_clocks_taken{0};
thread_local const unsigned item_clock = item_clocks_taken.fetch_add(1) % ITEM_CLOCKS;

struct Work {
    std::size_t count = 0;
    double item_ns = 0;
    Skew skew = Skew::Even;
    const std::vector<std::uint64_t>* spins = nullptr;  // each item's cost (item_spins)
    std::vector<std::atomic<std::uint32_t>>* ran = nullptr;

    double costliest() const {
        return spins->empty() ? 0.0 : static_cast<double>(*std::max_element(spins->begin(), spins->end())) / spins_per_ns;
    }

    // the pool's thread indexes that ran an item, a bit each (index 63 and up share one)
    std::atomic<std::uint64_t>* indexes = nullptr;

    void run(std::size_t begin, std::size_t end) const {
        const auto start = std::chrono::steady_clock::now();
        std::uint64_t sink = 0;
        std::uint64_t spun = 0;
        for (std::size_t i = begin; i < end; i++) {
            sink += spin((*spins)[i]);
            spun += (*spins)[i];
            (*ran)[i].fetch_add(1, std::memory_order_relaxed);
        }
        ItemClock& clock = item_clocks[item_clock];
        clock.ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count(),
                           std::memory_order_relaxed);
        clock.spins.fetch_add(spun, std::memory_order_relaxed);
        // which of the pool's threads ran items: written once a thread, so the
        // pool pays no contended write a range that the hand-written ways don't
        if (indexes != nullptr) {
            const std::uint64_t bit = std::uint64_t{1} << std::min(63U, trimkit::parallel::thread_index());
            if ((indexes->load(std::memory_order_relaxed) & bit) == 0) {
                indexes->fetch_or(bit, std::memory_order_relaxed);
            }
        }
        if (sink == 42) {
            std::puts("");
        }
    }
};

unsigned threads = 8;

// How long this thread has waited, runnable, for a core, as the kernel counts
// it (sched_info's run_delay, /proc/<tid>/schedstat): ns, or 0 if unreadable
std::uint64_t waited_ns(const char* schedstat) {
    unsigned long long ran = 0;
    unsigned long long waited = 0;
    FILE* file = std::fopen(schedstat, "r");
    if (file == nullptr) {
        return 0;
    }
    if (std::fscanf(file, "%llu %llu", &ran, &waited) != 2) {
        waited = 0;
    }
    std::fclose(file);
    return waited;
}

// what threads that ended in a turn had waited (spawn's): /proc has them no more
std::atomic<std::uint64_t> ended_waited_ns{0};

void serial(const Work& work) { work.run(0, work.count); }

void pool(const Work& work) {
    (void)trimkit::parallel::for_each_range(work.count, [&](std::size_t begin, std::size_t end) { work.run(begin, end); });
}

void spawn(const Work& work) {
    std::vector<std::thread> started;
    const std::size_t share = (work.count + threads - 1) / threads;
    for (unsigned k = 1; k < threads; k++) {
        const std::size_t begin = std::min(work.count, k * share);
        const std::size_t end = std::min(work.count, (k + 1) * share);
        // each says what it waited before it ends, which its turn's time includes
        started.emplace_back([&work, begin, end] {
            work.run(begin, end);
            ended_waited_ns.fetch_add(waited_ns("/proc/thread-self/schedstat"));
        });
    }
    work.run(0, std::min(work.count, share));
    for (std::thread& thread : started) {
        thread.join();
    }
}

// The persistent pool a careful person writes: workers wait on a condition
// variable for the next generation, each run its share, and count down
class ConditionPool {
public:
    explicit ConditionPool(unsigned count) {
        for (unsigned k = 1; k < count; k++) {
            workers_.emplace_back([this, k] { serve(k); });
        }
    }
    ConditionPool(const ConditionPool&) = delete;
    ConditionPool& operator=(const ConditionPool&) = delete;
    ~ConditionPool() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            quit_ = true;
        }
        start_.notify_all();
        for (std::thread& worker : workers_) {
            worker.join();
        }
    }

    // one task at a time: callers take turns, as such a pool makes them
    void run(const std::function<void(unsigned)>& task) {
        const std::lock_guard<std::mutex> turn(turn_);
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            task_ = task;
            remaining_ = static_cast<unsigned>(workers_.size());
            generation_++;
        }
        start_.notify_all();
        task(0);
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [&] { return remaining_ == 0; });
    }

private:
    void serve(unsigned k) {
        std::uint64_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            start_.wait(lock, [&] { return quit_ || generation_ != seen; });
            if (quit_) {
                return;
            }
            seen = generation_;
            const std::function<void(unsigned)> task = task_;
            lock.unlock();
            task(k);
            lock.lock();
            if (--remaining_ == 0) {
                done_.notify_one();
            }
        }
    }

    std::mutex turn_;
    std::mutex mutex_;
    std::condition_variable start_;
    std::condition_variable done_;
    std::uint64_t generation_ = 0;
    unsigned remaining_ = 0;
    bool quit_ = false;
    std::function<void(unsigned)> task_;
    std::vector<std::thread> workers_;
};

ConditionPool* condition_pool = nullptr;

void cv_static(const Work& work) {
    const std::size_t share = (work.count + threads - 1) / threads;
    condition_pool->run([&](unsigned k) {
        work.run(std::min(work.count, k * share), std::min(work.count, (k + 1) * share));
    });
}

void cv_chunks(const Work& work) {
    std::atomic<std::size_t> next{0};
    const std::size_t chunk = std::max<std::size_t>(1, work.count / (8 * threads));
    condition_pool->run([&](unsigned) {
        for (;;) {
            const std::size_t begin = next.fetch_add(chunk);
            if (begin >= work.count) {
                return;
            }
            work.run(begin, std::min(work.count, begin + chunk));
        }
    });
}

// every thread of this process, the running ones included, exactly: what
// getrusage reports only as of each thread's last tick
double cpu_seconds() {
    timespec now{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &now);
    return static_cast<double>(now.tv_sec) + (static_cast<double>(now.tv_nsec) * 1e-9);
}

// Whether a thread of this process but the calling one is runnable now
// (/proc/self/task/<tid>/stat's state R): one waiting for a core, whose wait
// the kernel adds to its run_delay only once it runs
bool others_runnable() {
    const pid_t self = gettid();
    bool runnable = false;
    DIR* tasks = opendir("/proc/self/task");
    while (const dirent* task = tasks != nullptr ? readdir(tasks) : nullptr) {
        char path[96];
        if (task->d_name[0] == '.' || std::atoi(task->d_name) == self) {
            continue;
        }
        std::snprintf(path, sizeof path, "/proc/self/task/%s/stat", task->d_name);
        if (FILE* file = std::fopen(path, "r")) {
            char state = 0;
            // after the name, in parentheses, which may hold spaces
            if (std::fscanf(file, "%*d (%*[^)]) %c", &state) == 1 && state == 'R') {
                runnable = true;
            }
            std::fclose(file);
        }
    }
    if (tasks != nullptr) {
        closedir(tasks);
    }
    return runnable;
}

// Long enough for a pool's workers to stop spinning and sleep, so the CPU a
// run took includes its spinning, and the next run starts from quiet; then on
// until no thread of this process waits for a core, so each wait a turn
// caused is counted in it (process_waited_ns)
void settle() {
    std::this_thread::sleep_for(std::chrono::microseconds(500));
    while (others_runnable()) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// How long this process's threads have waited, runnable, for a core: every
// live thread's run_delay, and what threads that ended reported. A wait is a
// core the machine gave something else, or one thread of ours queued behind
// another; on cores the bench has to itself, with no more threads than cores,
// it is none
std::uint64_t process_waited_ns() {
    std::uint64_t waited = ended_waited_ns.load();
    DIR* tasks = opendir("/proc/self/task");
    while (const dirent* task = tasks != nullptr ? readdir(tasks) : nullptr) {
        char path[96];
        if (task->d_name[0] != '.') {
            std::snprintf(path, sizeof path, "/proc/self/task/%s/schedstat", task->d_name);
            waited += waited_ns(path);
        }
    }
    if (tasks != nullptr) {
        closedir(tasks);
    }
    return waited;
}

// What the items of every turn so far took, and the spins they did
std::pair<std::uint64_t, std::uint64_t> item_clock_now() {
    std::uint64_t ns = 0;
    std::uint64_t spins = 0;
    for (const ItemClock& clock : item_clocks) {
        ns += clock.ns.load();
        spins += clock.spins.load();
    }
    return {ns, spins};
}

// Every core run flat out for WARM_MS, just before a turn, so each turn starts
// with the cores as a busy machine has them: at full clock speed, and awake.
// A core that has idled runs slow until it has been busy a while, and is slow
// to wake a thread on. Measured on an E-core of an i9-14900K: the same loop
// ran 2.3 times slower after 1 ms of work than after 3, and 5.5 times slower
// when its work came 30 us at a time, a millisecond apart; a woken thread ran
// 4 us later on a core idle for half a millisecond, and 34 us later (71 at the
// 90th percentile) on one idle for five. So a way's time was what the turn
// before it had left the cores at, and which cores its threads woke on. Then
// the caller alone runs on for WARM_GAP, so the warm-up's threads have left
// their cores before the turn begins: a turn begun as they exited had its
// helpers queued behind them, for a median 97 us. The other cores idle
// through it awake, as the keepers hold them (start_keepers)
constexpr auto WARM_MS = std::chrono::milliseconds(3);
constexpr auto WARM_GAP = std::chrono::microseconds(200);
void warm_cores() {
    const auto until = std::chrono::steady_clock::now() + WARM_MS;
    const auto spin_until = [until] {
        while (std::chrono::steady_clock::now() < until) {
        }
    };
    std::vector<std::thread> others;
    for (unsigned k = 1; k < threads; k++) {
        others.emplace_back(spin_until);
    }
    spin_until();
    for (std::thread& other : others) {
        other.join();
    }
    for (const auto gap = std::chrono::steady_clock::now() + WARM_GAP; std::chrono::steady_clock::now() < gap;) {
    }
}

// a round's turns: the serial loop on each side of the pool, then the ways
// written by hand
using Way = void (*)(const Work&);
constexpr Way WAYS[] = {serial, pool, serial, spawn, cv_static, cv_chunks};
constexpr std::size_t WAY_COUNT = sizeof(WAYS) / sizeof(WAYS[0]);
constexpr std::size_t SERIAL = 0;
constexpr std::size_t POOL = 1;
constexpr std::size_t SERIAL_AFTER = 2;
constexpr std::size_t ROUNDS = 7;

// what the pool did, as its counters say
struct PoolDid {
    std::uint64_t publishes, wakes, sleeps, spawns, woken, spin_ns, wake_ns;
};

PoolDid pool_did() {
    const trimkit::parallel::PoolCounters& counters = trimkit::parallel::counters;
    return PoolDid{counters.publishes.load(), counters.wakes.load(),   counters.sleeps.load(), counters.spawns.load(),
                   counters.woken.load(),     counters.spin_ns.load(), counters.wake_ns.load()};
}

struct Cell {
    double turn_us[WAY_COUNT];  // each way's best turn: from the first caller's call beginning to the last's returning
    double cpu_us[WAY_COUNT];   // and the CPU that turn took
    // in the median round: the most any caller's pool call took over the
    // slower of its own serial loops before and after, and the furthest any
    // caller's two serial loops were apart
    double pool_over_serial_us = 0;
    double serial_apart_us = 0;
    int pool_threads = 0;
    int pool_threads_most = 0;  // the most threads that ran the pool's items in any turn
    PoolDid did{};  // over every round
    // every turn, and what the machine did in it: how long it took, its CPU,
    // how long this process's threads waited for a core (process_waited_ns),
    // and its items' time beside what they take at the calibrated speed, all us
    struct Turn {
        double us, cpu_us, waited_us, items_us, work_us;
    } turns[WAY_COUNT][ROUNDS];
};

// every way's turns, by its name: [us, cpu_us, waited_us, items_us, work_us] each
std::string turns_json(const Cell& cell) {
    constexpr const char* NAMES[WAY_COUNT] = {"serial", "pool", "serial_after", "spawn", "cv_static", "cv_chunks"};
    std::string json = "{";
    for (std::size_t way = 0; way < WAY_COUNT; way++) {
        json += std::string(way > 0 ? ", \"" : "\"") + NAMES[way] + "\": [";
        for (std::size_t round = 0; round < ROUNDS; round++) {
            const Cell::Turn& turn = cell.turns[way][round];
            char each[160];
            std::snprintf(each, sizeof each, "%s[%.1f, %.1f, %.1f, %.1f, %.1f]", round > 0 ? ", " : "", turn.us,
                          turn.cpu_us, turn.waited_us, turn.items_us, turn.work_us);
            json += each;
        }
        json += "]";
    }
    return json + "}";
}

double median(double (&values)[ROUNDS]) {
    std::sort(values, values + ROUNDS);
    return values[ROUNDS / 2];
}

// When one caller's call began and returned, on the clock every caller reads
struct CallSpan {
    std::chrono::steady_clock::time_point began, returned;
    double us() const { return std::chrono::duration<double, std::micro>(returned - began).count(); }
};

// ROUNDS rounds, every way once a round, in turn, with `callers` threads each
// making the call on its own copy of the work, each as soon as it has
// started: one after another, as callers come, the first under way before the
// last begins. Each caller times its own call, so a turn is timed from the
// first call beginning, not from its threads being asked for. Every item is
// checked to have run exactly once
Cell measure(const Work& shape, unsigned callers) {
    std::vector<std::vector<std::atomic<std::uint32_t>>> ran(callers);
    std::vector<Work> works(callers, shape);
    std::atomic<std::uint64_t> indexes{0};
    for (unsigned c = 0; c < callers; c++) {
        ran[c] = std::vector<std::atomic<std::uint32_t>>(shape.count);
        works[c].ran = &ran[c];
    }
    Cell cell{};
    for (double& turn : cell.turn_us) {
        turn = 1e300;
    }
    double pool_over_serial[ROUNDS];
    double serial_apart[ROUNDS];
    std::vector<CallSpan> calls(WAY_COUNT * callers);  // each caller's call, by way
    for (std::size_t round = 0; round < ROUNDS; round++) {
        for (std::size_t way = 0; way < WAY_COUNT; way++) {
            for (auto& each : ran) {
                for (auto& item : each) {
                    item.store(0, std::memory_order_relaxed);
                }
            }
            indexes.store(0);
            for (Work& work : works) {
                work.indexes = way == POOL ? &indexes : nullptr;
            }
            settle();
            warm_cores();
            // after the warm-up, so its threads' waits are none of the turn's
            // (the keepers hold the cores awake while it is read)
            const std::uint64_t waited = process_waited_ns();
            const PoolDid before = pool_did();
            const auto items = item_clock_now();
            const double cpu = cpu_seconds();
            const auto call = [&, way](unsigned c) {
                CallSpan& span = calls[(way * callers) + c];
                span.began = std::chrono::steady_clock::now();
                WAYS[way](works[c]);
                span.returned = std::chrono::steady_clock::now();
                if (c > 0) {  // a thread that ends with the turn
                    ended_waited_ns.fetch_add(waited_ns("/proc/thread-self/schedstat"));
                }
            };
            std::vector<std::thread> others;
            for (unsigned c = 1; c < callers; c++) {
                others.emplace_back(call, c);
            }
            call(0);
            for (std::thread& other : others) {
                other.join();
            }
            settle();
            const double used = (cpu_seconds() - cpu) * 1e6;
            const auto items_after = item_clock_now();
            for (auto& each : ran) {
                for (std::size_t i = 0; i < shape.count; i++) {
                    if (each[i].load() != 1) {
                        std::fprintf(stderr, "item %zu ran %u times\n", i, each[i].load());
                        std::abort();
                    }
                }
            }
            if (way == POOL) {
                const PoolDid after = pool_did();
                cell.did.publishes += after.publishes - before.publishes;
                cell.did.wakes += after.wakes - before.wakes;
                cell.did.sleeps += after.sleeps - before.sleeps;
                cell.did.spawns += after.spawns - before.spawns;
                cell.did.woken += after.woken - before.woken;
                cell.did.spin_ns += after.spin_ns - before.spin_ns;
                cell.did.wake_ns += after.wake_ns - before.wake_ns;
            }
            CallSpan turn = calls[way * callers];
            for (unsigned c = 1; c < callers; c++) {
                turn.began = std::min(turn.began, calls[(way * callers) + c].began);
                turn.returned = std::max(turn.returned, calls[(way * callers) + c].returned);
            }
            cell.turns[way][round] = Cell::Turn{
                turn.us(), used, static_cast<double>(process_waited_ns() - waited) / 1000,
                static_cast<double>(items_after.first - items.first) / 1000,
                static_cast<double>(items_after.second - items.second) / spins_per_ns / 1000};
            if (way == POOL) {
                cell.pool_threads_most = std::max(cell.pool_threads_most, __builtin_popcountll(indexes.load()));
            }
            if (turn.us() < cell.turn_us[way]) {
                cell.turn_us[way] = turn.us();
                cell.cpu_us[way] = used;
                if (way == POOL) {
                    cell.pool_threads = __builtin_popcountll(indexes.load());
                }
            }
        }
        pool_over_serial[round] = -1e300;
        serial_apart[round] = 0;
        for (unsigned c = 0; c < callers; c++) {
            const double before = calls[(SERIAL * callers) + c].us();
            const double after = calls[(SERIAL_AFTER * callers) + c].us();
            pool_over_serial[round] =
                std::max(pool_over_serial[round], calls[(POOL * callers) + c].us() - std::max(before, after));
            serial_apart[round] = std::max(serial_apart[round], std::abs(before - after));
        }
    }
    cell.pool_over_serial_us = median(pool_over_serial);
    cell.serial_apart_us = median(serial_apart);
    return cell;
}

// A keeper on each of the bench's cores, in a process of its own (so this
// process's CPU time is still the ways' alone), for the life of the bench: a
// thread pinned to the core, at SCHED_IDLE, asleep but for a timer every
// KEEPER_TICK_NS. The idle governor never puts a core into a state whose
// break-even sleep is longer than the time to its next timer, so no bench
// core sleeps deeper than C1 (this machine's E-cores declare 1 us to wake
// from it, and 127 and 1,048 from the next two). Without keepers a woken
// helper started 40 to 150 us late in a third of rounds, on cores the
// governor's history had sent deep, which no warm-up holds still, and the
// best of 7 rounds was the round a way's wakes missed it. A keeper wakes for
// about a microsecond and, at SCHED_IDLE, preempts no thread of the bench as
// it wakes. Keepers that spin instead held a woken thread off the core for up
// to a tick: this kernel preempts lazily (CONFIG_PREEMPT_LAZY), so a wake on a
// core running only SCHED_IDLE work waited for the spinner's next entry into
// the kernel. Lowering a thread's own policy needs no privilege. Main checks
// they are there at the end
constexpr long KEEPER_TICK_NS = 100'000;
pid_t start_keepers() {
    const pid_t pid = fork();
    if (pid == 0) {
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        cpu_set_t cores;
        CPU_ZERO(&cores);
        sched_getaffinity(0, sizeof cores, &cores);
        std::vector<std::thread> keepers;
        for (int core = 0; core < CPU_SETSIZE; core++) {
            if (!CPU_ISSET(core, &cores)) {
                continue;
            }
            keepers.emplace_back([core] {
                cpu_set_t one;
                CPU_ZERO(&one);
                CPU_SET(core, &one);
                const sched_param none{};
                if (sched_setaffinity(0, sizeof one, &one) != 0 || sched_setscheduler(0, SCHED_IDLE, &none) != 0) {
                    _exit(1);  // main sees it gone, and fails
                }
                // a timer this soon is all it takes: the idle governor never
                // picks a state whose break-even sleep is longer than the time
                // to the core's next timer. The slack the kernel would add to
                // a sleep (50 us by default) is taken off
                prctl(PR_SET_TIMERSLACK, 1UL);
                const timespec tick{0, KEEPER_TICK_NS};
                for (;;) {
                    clock_nanosleep(CLOCK_MONOTONIC, 0, &tick, nullptr);
                }
            });
        }
        for (std::thread& keeper : keepers) {
            keeper.join();
        }
        _exit(0);
    }
    return pid;
}

// `count` threads spinning in a process of their own, as other work on the
// machine: so this process's CPU time is still the pool's alone. What each
// spins is written where the compiler must leave it: unused, the loop was
// compiled away, the neighbour ended as it began, and no cell had one (main
// checks that it is still there at the end)
pid_t start_neighbour(unsigned count) {
    const pid_t pid = fork();
    if (pid == 0) {
        std::vector<std::thread> spinning;
        for (unsigned n = 0; n < count; n++) {
            spinning.emplace_back([] {
                for (volatile std::uint64_t sink = 0;;) {
                    sink = spin(1'000'000);
                }
            });
        }
        for (std::thread& thread : spinning) {
            thread.join();
        }
        _exit(0);
    }
    return pid;
}

}  // namespace

int main(int argc, char** argv) {
    threads = argc > 1 ? static_cast<unsigned>(std::atoi(argv[1])) : std::thread::hardware_concurrency();
    const unsigned callers = argc > 2 ? static_cast<unsigned>(std::atoi(argv[2])) : 1;
    const unsigned noise = argc > 3 ? static_cast<unsigned>(std::atoi(argv[3])) : 0;
    const double most_serial_ns = argc > 4 ? std::atof(argv[4]) : 2e9;  // NOLINT(cert-err34-c)
    const pid_t keepers = start_keepers();  // first, so the calibration's clock is the cells'
    calibrate();
    ConditionPool shared(threads);
    condition_pool = &shared;
    const pid_t neighbour = noise > 0 ? start_neighbour(noise) : 0;
    for (const double item_ns : {50.0, 1'000.0, 20'000.0}) {
        for (const std::size_t count : {100UL, 1'000UL, 10'000UL, 100'000UL, 1'000'000UL}) {
            if (static_cast<double>(count) * item_ns > most_serial_ns) {
                continue;
            }
            for (int skew = 0; skew < 3; skew++) {
                if (skew != 0 && count < 1'000) {
                    continue;
                }
                const std::vector<std::uint64_t> spins = item_spins(count, item_ns, static_cast<Skew>(skew));
                const Work shape{count, item_ns, static_cast<Skew>(skew), &spins, nullptr};
                const Cell cell = measure(shape, callers);
                // the serial loop's best of its two turns a round
                const std::size_t serial_best = cell.turn_us[SERIAL] <= cell.turn_us[SERIAL_AFTER] ? SERIAL : SERIAL_AFTER;
                std::printf(
                    "{\"items\": %zu, \"item_ns\": %.0f, \"skew\": \"%s\", \"threads\": %u, "
                    "\"callers\": %u, \"noise\": %u, \"costliest_us\": %.3f, \"claim_us\": %.1f, \"serial\": %.1f, "
                    "\"pool\": %.1f, \"pool_over_serial\": %.1f, \"serial_apart\": %.1f, "
                    "\"spawn\": %.1f, \"cv_static\": %.1f, \"cv_chunks\": %.1f, \"serial_cpu\": %.1f, "
                    "\"pool_cpu\": %.1f, \"spawn_cpu\": %.1f, \"cv_static_cpu\": %.1f, \"cv_chunks_cpu\": %.1f, "
                    "\"pool_threads\": %d, \"pool_threads_most\": %d, \"rounds\": %zu, \"publishes\": %llu, "
                    "\"wakes\": %llu, \"sleeps\": %llu, "
                    "\"spawns\": %llu, \"woken\": %llu, \"spin_us\": %.1f, \"wake_us\": %.1f, \"wake_cost_us\": %.1f, "
                    "\"rechecks\": %llu, \"turns\": %s}\n",
                    count, item_ns, SKEW_NAMES[skew], threads, callers, noise, shape.costliest() / 1000,
                    trimkit::parallel::policy::MIN_CLAIM_NS / 1000, cell.turn_us[serial_best], cell.turn_us[POOL],
                    cell.pool_over_serial_us, cell.serial_apart_us, cell.turn_us[3], cell.turn_us[4], cell.turn_us[5],
                    cell.cpu_us[serial_best], cell.cpu_us[POOL], cell.cpu_us[3], cell.cpu_us[4], cell.cpu_us[5],
                    cell.pool_threads, cell.pool_threads_most, ROUNDS,
                    static_cast<unsigned long long>(cell.did.publishes),
                    static_cast<unsigned long long>(cell.did.wakes), static_cast<unsigned long long>(cell.did.sleeps),
                    static_cast<unsigned long long>(cell.did.spawns), static_cast<unsigned long long>(cell.did.woken),
                    static_cast<double>(cell.did.spin_ns) / 1000, static_cast<double>(cell.did.wake_ns) / 1000,
                    trimkit::parallel::policy::WAKE_COST_NS / 1000,
                    static_cast<unsigned long long>(trimkit::parallel::counters.rechecks.load()),  // so far
                    turns_json(cell).c_str());
                std::fflush(stdout);
            }
        }
    }
    // still keeping every core awake, or the cells were measured without them
    if (waitpid(keepers, nullptr, WNOHANG) != 0) {
        std::fprintf(stderr, "a core's keeper ended before the cells it was for\n");
        return 1;
    }
    kill(keepers, SIGKILL);
    waitpid(keepers, nullptr, 0);
    if (neighbour > 0) {
        // still spinning, or the cells it was for were measured without it
        if (waitpid(neighbour, nullptr, WNOHANG) != 0) {
            std::fprintf(stderr, "the noisy neighbour ended before the cells it was for\n");
            return 1;
        }
        kill(neighbour, SIGKILL);
        waitpid(neighbour, nullptr, 0);
    }
}
