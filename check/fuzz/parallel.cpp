// Property: src/parallel.hpp's run_job, on any number of items of any
// uneven cost, from up to four threads at once, with items that throw, call
// run_job themselves, yield or sleep, and a poll that stops the job: runs
// every item exactly once unless something stopped it, and then each at most
// once; keeps the first exception; and returns only once no worker can touch
// the job again, which lives on the caller's stack, so AddressSanitizer
// reports any later touch as a use after return (check/verify/tla checks the same
// machine in every interleaving, and check/verify/genmc this header in every
// execution, both at small sizes; this runs the real one at real sizes).
// the pool's counters, so a check can say what it did, and a short idle
// exit, so workers exit while it runs (src/parallel.hpp)
#define TRIMKIT_PARALLEL_COUNTERS 1
#define TRIMKIT_IDLE_EXIT_MS 100
#include "../../src/parallel.hpp"

#include <fuzzer/FuzzedDataProvider.h>
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

extern "C" const char* __asan_default_options() { return "detect_stack_use_after_return=1"; }

namespace {

struct Plan {
    std::size_t count = 0;
    std::uint32_t spin_ns = 0;  // an item's cost
    std::uint32_t uneven = 0;   // every `uneven`-th item costs 100 times more
    std::size_t throw_at = SIZE_MAX;
    std::size_t nest_at = SIZE_MAX;
    std::size_t pause_at = SIZE_MAX;  // an item that sleeps, so a range stalls
    // whether the call has a Stop at all: without one its caller waits for
    // its workers with no timeout, so a wake that is lost hangs this input
    bool polled = false;
    std::uint32_t stop_after_polls = 0;  // 0: never stop
    // 0: never; else the poll throws at this poll, as a thread exiting
    // inside it (CPython's take_gil during finalization) unwinds out of it
    std::uint32_t throw_at_poll = 0;
    trimkit::parallel::ItemCost cost = trimkit::parallel::ItemCost::Measured;
    std::size_t min_range = 1;
};

struct PollThrew {};

struct Run {
    const Plan* plan = nullptr;
    std::vector<std::atomic<std::uint32_t>> runs;
    std::atomic<std::uint32_t> polls{0};
    explicit Run(const Plan& p) : plan(&p), runs(p.count) {}
};

void spin(std::uint32_t ns) {
    const std::int64_t until = trimkit::platform::monotonic_ns() + ns;
    while (trimkit::platform::monotonic_ns() < until) {
    }
}

void check(Run& run, const trimkit::parallel::RangeJob& job, bool nested_ok);

void run_items(const void* context, std::size_t begin, std::size_t end) {
    Run& run = *static_cast<Run*>(
        const_cast<void*>(context));  // NOLINT(cppcoreguidelines-pro-type-const-cast): the run counts what ran
    const Plan& plan = *run.plan;
    for (std::size_t i = begin; i < end; i++) {
        run.runs[i].fetch_add(1, std::memory_order_relaxed);
        spin(plan.uneven != 0 && i % plan.uneven == 0 ? plan.spin_ns * 100 : plan.spin_ns);
        if (i == plan.pause_at) {
            const timespec pause{0, 200'000};
            nanosleep(&pause, nullptr);
        }
        if (i % 7 == 0) {
            sched_yield();
        }
        if (i == plan.nest_at) {
            Plan inner;
            inner.count = 300;
            inner.spin_ns = 1'000;
            Run nested(inner);
            trimkit::parallel::RangeJob job;
            job.count = inner.count;
            job.run = run_items;
            job.body = &nested;
            trimkit::parallel::run_job(job);
            check(nested, job, false);
        }
        if (i == plan.throw_at) {
            throw std::runtime_error("item");
        }
    }
}

bool poll(void* context) {
    Run& run = *static_cast<Run*>(context);
    const std::uint32_t polls = run.polls.fetch_add(1) + 1;
    if (run.plan->throw_at_poll != 0 && polls == run.plan->throw_at_poll) {
        throw PollThrew{};
    }
    return run.plan->stop_after_polls != 0 && polls >= run.plan->stop_after_polls;
}

void check(Run& run, const trimkit::parallel::RangeJob& job, bool stoppable) {
    const bool stopped = job.stopped.load();
    if (stopped && !stoppable && run.plan->throw_at == SIZE_MAX) {
        __builtin_trap();
    }
    for (std::size_t i = 0; i < run.plan->count; i++) {
        const std::uint32_t times = run.runs[i].load();
        if (times > 1 || (times == 0 && !stopped)) {
            __builtin_trap();
        }
    }
    const bool threw = run.plan->throw_at < run.plan->count && run.runs[run.plan->throw_at].load() == 1;
    if (threw != static_cast<bool>(job.failure)) {
        __builtin_trap();
    }
}

// the job in its own frame, which a throwing poll unwinds: nothing may touch
// it after, and AddressSanitizer reports a worker that does
[[gnu::noinline]] void run_in_frame(Run& run) {
    trimkit::parallel::RangeJob job;
    job.count = run.plan->count;
    job.run = run_items;
    job.body = &run;
    if (run.plan->polled) {
        job.stop_by.poll = poll;
        job.stop_by.context = &run;
    }
    job.item_cost = run.plan->cost;
    job.min_range = std::max<std::size_t>(1, std::min(run.plan->count, run.plan->min_range));  // as for_each_range
    trimkit::parallel::run_job(job);
    check(run, job, true);
}

void call(const Plan& plan) {
    Run run(plan);
    try {
        run_in_frame(run);
    } catch (const PollThrew&) {
        // unwound: every item ran at most once, and every range has ended
        for (std::size_t i = 0; i < plan.count; i++) {
            if (run.runs[i].load() > 1) {
                __builtin_trap();
            }
        }
    }
}

// with no call running, every slot is free and no thread is counted busy: a
// call that returned or unwound left none open or counted
void check_slots_free() {
    for (const trimkit::parallel::JobSlot& slot : trimkit::parallel::pool.slots) {
        const std::uint64_t word = slot.word.load();
        if ((word & (trimkit::parallel::SlotWord::OPEN | trimkit::parallel::SlotWord::ACTIVE)) != 0) {
            __builtin_trap();
        }
    }
    if (trimkit::parallel::pool.busy.load() != 0) {
        __builtin_trap();
    }
}

// -- fixed checks, run once before any fuzzing --------------------------------

// whether this machine allows `count` workers: a check of what workers do
// says so and passes on one that allows fewer, where its case can't arise
bool allows_workers(std::uint32_t count, const char* check) {
    if (trimkit::parallel::worker_cap() >= count) {
        return true;
    }
    std::fprintf(stderr, "check/fuzz/parallel.cpp: %s needs %u workers, this machine allows %u\n", check, count,
                 trimkit::parallel::worker_cap());
    return false;
}

void expect(bool kept, const char* what) {
    if (!kept) {
        std::fprintf(stderr, "check/fuzz/parallel.cpp: %s\n", what);
        __builtin_trap();
    }
}

// a job of `count` items of `ns` each, `body` called first on each item
template <typename Each>
struct Spun {
    std::size_t count;
    std::uint32_t ns;
    Each each;
    std::vector<std::atomic<std::uint32_t>> runs;
    Spun(std::size_t c, std::uint32_t n, Each e) : count(c), ns(n), each(e), runs(c) {}
    std::size_t ran() const {
        std::size_t total = 0;
        for (const auto& r : runs) {
            total += r.load();
        }
        return total;
    }
    void fill(trimkit::parallel::RangeJob& job) {
        job.count = count;
        job.body = this;
        job.run = [](const void* body, std::size_t begin, std::size_t end) {
            auto& spun = *static_cast<Spun*>(const_cast<void*>(body));  // NOLINT(cppcoreguidelines-pro-type-const-cast)
            for (std::size_t i = begin; i < end; i++) {
                spun.each(i);
                spun.runs[i].fetch_add(1);
                spin(spun.ns);
            }
        };
    }
};

// Every check below waits only for something that must happen, never for a
// poll count, a sleep or a deadline, so no schedule (2 cores or 32, idle or
// loaded) decides what it sees: what could take a while takes longer, and the
// check still sees the same thing. One that waits for what a planted bug
// prevents hangs, and a hang is what the gate counts for exactly those bugs
template <typename Ready>
void wait_for(const Ready& ready) {
    while (!ready()) {
        sched_yield();
    }
}

// A worker's item that waits until `job` stopped or handed out every item, so
// a worker holds the one range it has: with the job stopped, the items never
// handed out never run; not stopped, the caller hands out the rest
void hold_until_stopped_or_handed_out(const trimkit::parallel::RangeJob& job) {
    if (trimkit::parallel::thread_index() != 0) {
        wait_for([&] { return job.stopped.load() || job.next.load() >= job.count; });
    }
}

// How many of this process's other threads the kernel shows blocked in a
// futex wait on the pool's wake: the workers parked. Linux's own view
// (/proc/self/task/*/syscall, the call's number and its first argument),
// which no flag a thread sets before it sleeps can give: a thread that set
// one may not be asleep yet. On the wake alone, as a thread still starting
// may wait on a lock of the allocator's or the sanitizer's
std::uint32_t threads_in_futex() {
    const long self = syscall(SYS_gettid);
    std::uint32_t asleep = 0;
    DIR* tasks = opendir("/proc/self/task");
    expect(tasks != nullptr, "can't read /proc/self/task");
    while (const dirent* task = readdir(tasks)) {
        const long tid = std::strtol(task->d_name, nullptr, 10);
        if (tid <= 0 || tid == self) {
            continue;
        }
        char path[64];
        std::snprintf(path, sizeof(path), "/proc/self/task/%ld/syscall", tid);
        if (std::FILE* file = std::fopen(path, "r")) {
            long number = -1;
            unsigned long long address = 0;
            const bool waiting = std::fscanf(file, "%ld %llx", &number, &address) == 2 && number == SYS_futex;
            asleep += waiting && address == reinterpret_cast<std::uintptr_t>(&trimkit::parallel::pool.wake) ? 1 : 0;
            std::fclose(file);
        }
    }
    closedir(tasks);
    return asleep;
}

// Whether every live worker is parked, blocked in the kernel on the wake. The
// live count is read after the sleepers are counted: a worker started
// meanwhile is counted live at once and isn't among them, so this is never
// true of a pool with a thread still on its way
bool every_worker_parked() {
    const std::uint32_t asleep = threads_in_futex();
    return asleep >= trimkit::parallel::pool.live.load();
}

// once some worker is live and every one is parked: held there
// (hold_idle_workers), so none times out or exits meanwhile
void wait_for_every_worker_parked() {
    wait_for([] { return every_worker_parked() && trimkit::parallel::pool.live.load() > 0; });
}

// B3: a poll that throws stops the job: no range is handed out after it, so
// the unwind waits only for the ranges already running. Workers hold theirs
// until the job stops (or the caller hands out everything, as it would if
// the job didn't stop), and the first poll throws
void check_throwing_poll_stops() {
    trimkit::parallel::RangeJob job;
    auto hold = [&job](std::size_t) { hold_until_stopped_or_handed_out(job); };
    Spun<decltype(hold)> spun(20'000, 1'000, hold);
    spun.fill(job);
    job.item_cost = trimkit::parallel::ItemCost::Coarse;
    job.stop_by.poll = [](void* /*context*/) -> bool { throw PollThrew{}; };
    try {
        trimkit::parallel::run_job(job);
    } catch (const PollThrew&) {
    }
    expect(spun.ran() < spun.count, "a poll that threw left the job running to the end");
}

// B3, for an item: one that throws fails the call and stops the job, so no
// range is handed out after it (fail_job). The caller's first item throws
// while workers hold their ranges, as above
void check_failing_item_stops() {
    trimkit::parallel::RangeJob job;
    std::atomic<bool> thrown{false};
    auto fail_first = [&job, &thrown](std::size_t) {
        if (trimkit::parallel::thread_index() == 0) {
            if (!thrown.exchange(true)) {
                throw std::runtime_error("the caller's first item");
            }
            return;
        }
        hold_until_stopped_or_handed_out(job);
    };
    Spun<decltype(fail_first)> spun(20'000, 1'000, fail_first);
    spun.fill(job);
    job.item_cost = trimkit::parallel::ItemCost::Coarse;
    trimkit::parallel::run_job(job);
    expect(job.failure != nullptr, "an item that threw didn't fail its call");
    // the item that threw never counted as run
    expect(spun.ran() + 1 < spun.count, "an item that threw left the job running to the end");
}

// B5b: a thread that ends mid-range (pthread_exit unwinds it on glibc) is
// never swallowed, which glibc aborts on: on the calling thread the call
// unwinds; on a worker the call fails, as that worker's items never ran;
// either way the pool goes on
void check_thread_ending_in_a_body() {
    std::thread caller([] {
        auto end_here = [](std::size_t i) {
            if (i == 5'000 && trimkit::parallel::thread_index() == 0) {
                pthread_exit(nullptr);
            }
        };
        Spun<decltype(end_here)> spun(20'000, 2'000, end_here);
        trimkit::parallel::RangeJob job;
        spun.fill(job);
        trimkit::parallel::run_job(job);
    });
    caller.join();
    auto end_a_worker = [](std::size_t i) {
        if (i >= 2'000 && trimkit::parallel::thread_index() != 0) {
            pthread_exit(nullptr);
        }
    };
    Spun<decltype(end_a_worker)> spun(20'000, 2'000, end_a_worker);
    trimkit::parallel::RangeJob job;
    spun.fill(job);
    trimkit::parallel::run_job(job);
    expect(spun.ran() == spun.count || job.failure != nullptr,
           "a worker ended mid-range and the call reported success");
    // and the pool still answers in full
    auto none = [](std::size_t) {};
    Spun<decltype(none)> after(20'000, 2'000, none);
    trimkit::parallel::RangeJob again;
    after.fill(again);
    trimkit::parallel::run_job(again);
    expect(after.ran() == after.count && again.failure == nullptr, "the pool doesn't answer after a thread ended");
}

// B5a: at the interpreter's exit every job stops at its next claim, and one
// that didn't run every item fails as StoppedAtExit, never a partial answer
void check_exit_stops_every_job() {
    auto none = [](std::size_t) {};
    Spun<decltype(none)> spun(20'000, 1'000, none);
    trimkit::parallel::RangeJob job;
    spun.fill(job);
    trimkit::parallel::exit_gate.closed.store(true);
    trimkit::parallel::run_job(job);
    trimkit::parallel::exit_gate.closed.store(false);
    bool stopped = false;
    try {
        if (job.failure) {
            std::rethrow_exception(job.failure);
        }
    } catch (const trimkit::parallel::StoppedAtExit&) {
        stopped = true;
    }
    expect(stopped ? spun.ran() < spun.count : spun.ran() == spun.count,
           "a job stopped at exit returned without saying so");
    expect(stopped, "a job started at exit ran anyway");
}

// B7: in a forked child every slot is free under a new epoch, whatever it
// held, and every job the forking thread had shared has failed. Run before
// any job, so there are no workers for the handler to forget
void check_fork_wipes_slots() {
    constexpr std::uint64_t EPOCH = trimkit::parallel::SlotWord::EPOCH;
    constexpr std::uint64_t OPEN = trimkit::parallel::SlotWord::OPEN;
    trimkit::parallel::JobSlot& slot = trimkit::parallel::pool.slots[0];
    trimkit::parallel::RangeJob shared;
    slot.word.store((7 * EPOCH) | OPEN | 3);  // open at epoch 7, its caller and two workers inside
    slot.job.store(&shared);
    trimkit::parallel::HeldSlot held{&shared, nullptr};
    trimkit::parallel::held_slots = &held;
    trimkit::parallel::child_after_fork();
    trimkit::parallel::held_slots = nullptr;
    expect(shared.forked.load() && shared.stopped.load(), "a fork left a shared call to answer");
    expect(slot.word.load() == 8 * EPOCH && slot.job.load() == nullptr, "a fork left a slot held");
    slot.word.store(0);
}

// B6: a body forks on a worker: the child's one thread is that worker, inside
// a job whose caller is gone. The child counts it live, and busy alone, frees
// every slot, stops that job, and runs a call in full; it exits 0 only if all
// of that held
int check_child_of_a_worker(trimkit::parallel::RangeJob* left) {
    if (trimkit::parallel::pool.live.load() != 1 || trimkit::parallel::pool.busy.load() != 1) {
        return 1;
    }
    for (const trimkit::parallel::JobSlot& slot : trimkit::parallel::pool.slots) {
        if (!trimkit::parallel::SlotWord{slot.word.load()}.free()) {
            return 2;
        }
    }
    if (!left->stopped.load()) {
        return 2;
    }
    auto none = [](std::size_t) {};
    Spun<decltype(none)> spun(10'000, 1'000, none);
    trimkit::parallel::RangeJob job;
    spun.fill(job);
    trimkit::parallel::run_job(job);
    return spun.ran() == spun.count && job.failure == nullptr ? 0 : 3;
}

void check_fork_from_a_worker() {
    if (!allows_workers(1, "forking from a worker")) {
        return;
    }
    struct Forked {
        std::atomic<bool> once{false};
        int status = -1;
        trimkit::parallel::RangeJob* job = nullptr;
    } forked;
    // the caller's items wait until a worker has forked, so one does,
    // shared at once so a worker is woken while the caller waits
    auto fork_on_a_worker = [&forked](std::size_t) {
        if (trimkit::parallel::thread_index() == 0) {
            wait_for([&] { return forked.once.load(); });
            return;
        }
        if (forked.once.exchange(true)) {
            return;
        }
        const pid_t pid = fork();
        if (pid == 0) {
            _exit(check_child_of_a_worker(forked.job));
        }
        waitpid(pid, &forked.status, 0);
    };
    Spun<decltype(fork_on_a_worker)> spun(20'000, 2'000, fork_on_a_worker);
    trimkit::parallel::RangeJob job;
    spun.fill(job);
    job.item_cost = trimkit::parallel::ItemCost::Coarse;
    forked.job = &job;
    trimkit::parallel::run_job(job);
    expect(forked.once.load(), "no worker ran an item, so nothing forked");
    expect(WIFEXITED(forked.status) && WEXITSTATUS(forked.status) == 0,
           "a child forked from a worker found the pool broken");
}

// B8: a caller's poll forks while its job is shared (a signal handler that
// forks). In the child that call fails with ForkedDuringCall, whatever had
// run, its return leaves every slot free, and the next call runs in full;
// the parent's call is untouched
void check_fork_from_a_poll() {
    if (!allows_workers(1, "forking from a poll while shared")) {
        return;
    }
    // The caller's items wait until a worker is inside the job, and the
    // workers' until the poll has forked: the first poll after a worker is
    // inside forks, with the job shared and a worker in it, and the caller
    // polls between its ranges and while it waits, so it comes
    struct Forking {
        std::atomic<bool> worker_inside{false};
        std::atomic<bool> forked{false};
        bool child = false;
        pid_t pid = -1;
    } forking;
    auto rendezvous = [&forking](std::size_t) {
        if (trimkit::parallel::thread_index() == 0) {
            wait_for([&] { return forking.worker_inside.load(); });
            return;
        }
        forking.worker_inside.store(true);
        wait_for([&] { return forking.forked.load(); });
    };
    Spun<decltype(rendezvous)> spun(4'000, 5'000, rendezvous);
    trimkit::parallel::RangeJob job;
    spun.fill(job);
    job.item_cost = trimkit::parallel::ItemCost::Coarse;  // shared before its first poll
    job.stop_by.poll = [](void* context) -> bool {
        auto& state = *static_cast<Forking*>(context);
        if (state.pid == -1 && state.worker_inside.load()) {
            state.pid = fork();
            state.child = state.pid == 0;
            if (!state.child) {
                state.forked.store(true);  // the parent's workers go on
            }
        }
        return false;
    };
    job.stop_by.context = &forking;
    trimkit::parallel::run_job(job);
    if (forking.child) {
        bool failed = false;
        try {
            if (job.failure) {
                std::rethrow_exception(job.failure);
            }
        } catch (const trimkit::parallel::ForkedDuringCall&) {
            failed = true;
        } catch (...) {
        }
        for (const trimkit::parallel::JobSlot& slot : trimkit::parallel::pool.slots) {
            failed = failed && trimkit::parallel::SlotWord{slot.word.load()}.free();
        }
        auto none = [](std::size_t) {};
        Spun<decltype(none)> after(10'000, 1'000, none);
        trimkit::parallel::RangeJob again;
        after.fill(again);
        trimkit::parallel::run_job(again);
        _exit(failed && after.ran() == after.count && again.failure == nullptr ? 0 : 1);
    }
    int status = -1;
    expect(forking.pid > 0, "the poll never forked");
    waitpid(forking.pid, &status, 0);
    expect(WIFEXITED(status) && WEXITSTATUS(status) == 0, "a call forked from its poll answered in the child");
    expect(spun.ran() == spun.count && job.failure == nullptr, "a fork failed its parent's call");
}

// a call worth sharing with every worker: 64 items of 200 us, shared at once
void run_coarse_call(std::size_t count) {
    auto none = [](std::size_t) {};
    Spun<decltype(none)> spun(count, 200'000, none);
    trimkit::parallel::RangeJob job;
    spun.fill(job);
    job.item_cost = trimkit::parallel::ItemCost::Coarse;
    trimkit::parallel::run_job(job);
    expect(spun.ran() == spun.count, "a call didn't run every item");
}

// Sleeping workers are woken, not left to their timeouts: with every live
// worker held asleep in the kernel, a call worth sharing wakes some, as the
// system counts them
void check_sleepers_are_woken() {
    if (!allows_workers(1, "waking sleepers")) {
        return;
    }
    trimkit::parallel::hold_idle_workers(true);
    run_coarse_call(64);  // so workers are live
    wait_for_every_worker_parked();
    const std::uint64_t woken = trimkit::parallel::counters.woken.load();
    run_coarse_call(64);
    expect(trimkit::parallel::counters.woken.load() > woken, "a call worth sharing woke no sleeping worker");
    trimkit::parallel::hold_idle_workers(false);
}

// P3 on real calls: an idle worker exits starting nothing. A call worth
// sharing wakes every worker, then a smaller one wakes a few, leaving the
// rest asleep on a wake that has moved; once the spawn chain either call
// began is done, no thread starts while every worker goes idle and exits
// (the idle-respawn the pool once had: each such worker, timing out, started
// a replacement)
void check_idle_workers_start_nothing() {
    if (!allows_workers(2, "an idle exit")) {
        return;
    }
    namespace parallel = trimkit::parallel;
    // Held asleep after each call, so none exits early and every spawn either
    // call began is done (a worker still starting isn't parked). The small
    // call wakes one, leaving the rest asleep on a wake that has moved
    parallel::hold_idle_workers(true);
    run_coarse_call(256);
    wait_for_every_worker_parked();
    expect(parallel::pool.live.load() > 1, "too few workers are live to go idle");
    run_coarse_call(2);
    wait_for_every_worker_parked();
    // at least IDLE_EXIT_MS since any worker's last job, so each is past its
    // idle time when let go: a wait that only ever errs long
    const timespec idle{0, static_cast<long>(parallel::IDLE_EXIT_MS) * 2'000'000L};
    nanosleep(&idle, nullptr);
    const std::uint64_t spawns = parallel::counters.spawns.load();
    parallel::hold_idle_workers(false);
    // every worker exits, or one starts another: no deadline either way
    wait_for([&] { return parallel::pool.live.load() == 0 || parallel::counters.spawns.load() != spawns; });
    expect(parallel::counters.spawns.load() == spawns, "P3: a thread started with no call running");
}

// The scheduling policy (src/parallel.hpp, namespace policy): pure functions,
// checked over grids of inputs, W1 and W2 exactly; and a simulation of claim
// sizing on clocks of 1, 41 and 100 ns ticks, with no stealing, so no claim
// may run much past its aim
void check_policy() {
    namespace policy = trimkit::parallel::policy;
    using policy::Ran;
    using policy::WAKE_COST_NS;
    using trimkit::parallel::ItemCost;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const std::uint32_t cap : {0U, 1U, 7U, 31U, 255U}) {
        for (const std::size_t left : {0UL, 1UL, 2UL, 3UL, 1'000UL, 1'000'000UL}) {
            const auto room = static_cast<std::uint32_t>(std::min<std::size_t>(cap, left > 0 ? left - 1 : 0));
            expect(policy::helpers_wanted(ItemCost::Coarse, Ran{}, left, cap) == room, "Coarse wants all it can use");
            {
                const double wake_ns = WAKE_COST_NS;
                for (const std::size_t items : {1UL, 3UL, 100UL, 1'000'000UL}) {
                    std::uint32_t before = 0;
                    for (int k = 0; k <= 300; k++) {
                        for (const double nudge : {-1.0, 0.0, 1.0}) {
                            const double ns = (k * wake_ns) + nudge;
                            const std::uint32_t want =
                                policy::helpers_wanted(ItemCost::Measured, Ran{ns, items, 0}, left, cap);
                            expect(ns >= wake_ns || want == 0, "W1: helpers wanted before the caller ran items for C");
                            const double work_left = ns / static_cast<double>(items) * static_cast<double>(left);
                            expect(want <= room, "W2: more helpers than the cap or the items left");
                            expect(static_cast<double>(want) * 2 * wake_ns <= std::max(0.0, work_left),
                                   "W2: helpers cost more than the work they share");
                            if (nudge == 0.0) {
                                expect(want >= before, "more time run wants fewer helpers");
                                before = want;
                            }
                        }
                    }
                }
            }
            for (const double odd : {-1e9, -0.0, nan, inf, -inf}) {
                expect(
                    policy::helpers_wanted(ItemCost::Measured, Ran{odd, 10, 0}, left, cap) == (odd == inf ? room : 0),
                    "a clock gone wrong wanted helpers");
            }
            expect(policy::helpers_wanted(ItemCost::Measured, Ran{1e9, 0, 0}, left, cap) == 0,
                   "helpers wanted for a caller that ran no items");
        }
    }
    // W2 by hand, with C at 5 us, so one helper per 10 us of work left: what the
    // caller ran, the items left, the cap, and the helpers that is
    struct Worked {
        Ran ran;
        std::size_t left;
        std::uint32_t cap;
        std::uint32_t helpers;
    };
    static_assert(WAKE_COST_NS == 5'000, "the cases below were worked with C at 5 us");
    for (const Worked& w : {
             Worked{Ran{10'000, 10, 0}, 100, 255, 10},  // 1 us an item, 100 left: 100 us
             Worked{Ran{5'000, 1, 0}, 3, 255, 1},       // 5 us an item, 3 left: 15 us
             Worked{Ran{5'000, 5, 0}, 4, 7, 0},         // 1 us an item, 4 left: 4 us, not worth one
             Worked{Ran{1e6, 1, 0}, 1'000, 7, 7},       // a second of work: the cap
             Worked{Ran{1e6, 1, 0}, 3, 7, 2},           // 3 items left: one is the caller's
         }) {
        expect(policy::helpers_wanted(ItemCost::Measured, w.ran, w.left, w.cap) == w.helpers,
               "W2: not one helper per 2C of the work left");
    }
    expect(policy::spin_ns() <= WAKE_COST_NS, "W3: idle workers spin longer than C");
    expect(!policy::share_at_once(ItemCost::Measured, 0, 7) && policy::share_at_once(ItemCost::Measured, 1, 7) &&
               policy::share_at_once(ItemCost::Coarse, 0, 7) && !policy::share_at_once(ItemCost::Coarse, 3, 0),
           "a call shares at once only Coarse or with workers spinning, and with a cap");
    for (const double item_ns : {0.0, 1e-3, 1.0, 50.0, 1e4, 1e9, nan, inf}) {
        for (const double ns : {0.0, 1e3, 1e5, 1e9}) {
            for (const std::size_t left : {0UL, 1UL, 7UL, 1'000UL, 1'000'000UL}) {
                for (const std::uint32_t sharing : {0U, 1U, 2U, 8U}) {
                    for (const std::size_t min_range : {1UL, 5UL}) {
                        const std::size_t take = policy::claim_items(Ran{ns, 1, item_ns}, left, sharing, min_range);
                        expect(take >= min_range, "C1: a claim smaller than min_range");
                        // half an even share, or MIN_CLAIM_NS of items while that many are left
                        const double floor = item_ns > 0 && item_ns < inf
                                                 ? std::min(static_cast<double>(left), policy::MIN_CLAIM_NS / item_ns)
                                                 : 0.0;
                        expect(static_cast<double>(take) <=
                                   std::max({static_cast<double>(min_range),
                                             static_cast<double>(left / (2 * std::max(1U, sharing))), floor}),
                               "C1: a claim of more than half an even share of what is left, or its floor");
                        if (item_ns > 0 && item_ns < inf) {
                            expect(static_cast<double>(take) <=
                                       std::max(static_cast<double>(min_range), policy::MAX_CLAIM_NS / item_ns + 1),
                                   "C1: a claim aimed past MAX_CLAIM_NS");
                        }
                        // a first claim, as every claim of a worker is: however
                        // much is left and whoever shares it, MIN_CLAIM_NS of items
                        const std::size_t first = policy::claim_items(Ran{0, 0, item_ns}, left, sharing, min_range);
                        expect(static_cast<double>(first) <=
                                   std::max({static_cast<double>(min_range), 1.0,
                                             item_ns > 0 ? policy::MIN_CLAIM_NS / item_ns : 0.0}),
                               "C1: a first claim of more than MIN_CLAIM_NS of items");
                        // a caller alone: never more than is left (or min_range),
                        // nor aimed past ALONE_CLAIM_NS, and never less than it
                        // would claim with company
                        const std::size_t alone =
                            policy::claim_items(Ran{ns, 1, item_ns}, left, sharing, min_range, true);
                        expect(alone >= take, "C1: a caller alone claimed less than with company");
                        expect(alone <= std::max(left, min_range), "C1: a caller alone claimed more than was left");
                        if (item_ns > 0 && item_ns < inf) {
                            expect(static_cast<double>(alone) <=
                                       std::max(static_cast<double>(min_range), policy::ALONE_CLAIM_NS / item_ns + 1),
                                   "C1: a caller alone aimed past ALONE_CLAIM_NS");
                        }
                    }
                }
            }
        }
    }
    for (const double took : {nan, -1e9, -1.0}) {
        const Ran after = policy::after_range(Ran{1e3, 4, 5.0}, took, 4);
        expect(after.ns == 1e3 && after.items == 8 && after.item_ns == policy::TIMED_NS / 4,
               "a range timed wrong changed the time run, or claimed no floor");
    }
    // the simulation: one thread, no stealing, every range timed on a clock of
    // `tick` ns, so a short one reads as nothing. Each claim's true time is at
    // most 1.1 times its aim or is one item; claims reach half the aim within
    // 40 ranges; and after the items turn 20 times dearer, the next claim but
    // one is back within its aim
    for (const double cost : {0.5, 5.0, 50.0, 500.0, 5e3, 5e5}) {
        for (const double tick : {1.0, 41.0, 100.0}) {
            Ran ran;
            double each = cost;
            bool reached = false;
            for (int range = 0; range < 80; range++) {
                if (range == 60) {
                    each = cost * 20;
                }
                const double aim = std::min(policy::MAX_CLAIM_NS, std::max(policy::MIN_CLAIM_NS, ran.ns));
                const std::size_t take = policy::claim_items(ran, 1'000'000'000, 1, 1);
                const double truth = static_cast<double>(take) * each;
                if (range != 60) {  // the claim sized before the change is the one that may run long
                    expect(take == 1 || truth <= 1.1 * aim, "a claim ran past its aim");
                }
                reached = reached || truth >= aim / 2;
                if (range == 40) {
                    expect(reached || take == 1, "claims never grew toward their aim");
                }
                ran = policy::after_range(ran, std::floor(truth / tick) * tick, take);
            }
        }
    }
}

// W1 on real calls: a Measured call whose caller spent less than C on it
// wakes no sleeping worker and starts none, read from the pool's counters. Timed around
// run_job, which times what it spent from inside, so a call timed under C
// here spent under C there: no margin. Workers may be spinning from an
// earlier call and help, which W1 allows, as they cost no wake. And at rest
// no more workers are live than the cap allows
void check_small_calls_wake_no_one() {
    auto none = [](std::size_t) {};
    int counted = 0;
    for (int round = 0; round < 2'000; round++) {
        // every live worker parked first: a spawn an earlier call began
        // (a worker's Start starts the next) may still be on its way, and the
        // counters are the whole process's, not this call's
        wait_for(every_worker_parked);
        Spun<decltype(none)> spun(16, round % 2 == 0 ? 100 : 250, none);
        trimkit::parallel::RangeJob job;
        spun.fill(job);
        const std::uint64_t roused =
            trimkit::parallel::counters.wakes.load() + trimkit::parallel::counters.spawns.load();
        const std::int64_t start = trimkit::platform::monotonic_ns();
        trimkit::parallel::run_job(job);
        const auto took = static_cast<double>(trimkit::platform::monotonic_ns() - start);
        expect(spun.ran() == spun.count, "a small call didn't run every item");
        if (took < trimkit::parallel::policy::WAKE_COST_NS) {
            counted++;
            expect(trimkit::parallel::counters.wakes.load() + trimkit::parallel::counters.spawns.load() == roused,
                   "W1: a call that spent less than C woke or started a worker");
        }
    }
    if (counted == 0) {
        // no call was small enough here (an emulator, a sanitizer on a slow
        // host): said, as allows_workers says, rather than failed
        std::fprintf(stderr, "check/fuzz/parallel.cpp: no call was small enough to check W1 on\n");
    }
    expect(trimkit::parallel::pool.live.load() <= trimkit::parallel::worker_cap() + 1,
           "more workers live than the cap allows");
}

// O1 on real calls: with a caller on every core, a call shares nothing, wakes
// and starts no one, and sleeps for no one, read from the pool's counters. As
// many threads call at once as there are cores. Each holds its first item
// until all of them are inside their calls (pool.busy), and its last until all
// have handed out every item: so from each call's first decision to its last,
// a caller is on every core. Every call is long enough to want every helper
// (W2). The workers are held asleep first: one spinning would be shared with
// for no wake (W1) by a call that came before the last
void check_callers_on_every_core_run_alone() {
    namespace parallel = trimkit::parallel;
    const std::uint32_t callers = parallel::worker_cap() + 1;
    parallel::hold_idle_workers(true);
    if (callers > 1) {
        run_coarse_call(std::size_t{4} * callers);  // so every worker sleeps again held, with no timeout
        wait_for_every_worker_parked();
    }
    const auto did = [] {
        return parallel::counters.publishes.load() + parallel::counters.wakes.load() +
               parallel::counters.spawns.load() + parallel::counters.sleeps.load();
    };
    const std::uint64_t before = did();
    constexpr std::size_t COUNT = 64;
    std::atomic<std::uint32_t> handed_out{0};
    const auto call = [&] {
        auto hold = [&](std::size_t i) {
            if (i == 0) {
                wait_for([&] { return parallel::pool.busy.load() >= callers; });
            }
            if (i == COUNT - 1) {
                handed_out.fetch_add(1);
                wait_for([&] { return handed_out.load() >= callers; });
            }
        };
        Spun<decltype(hold)> spun(COUNT, 2 * static_cast<std::uint32_t>(parallel::policy::WAKE_COST_NS), hold);
        parallel::RangeJob job;
        spun.fill(job);
        parallel::run_job(job);
        expect(spun.ran() == spun.count && job.failure == nullptr, "a call beside a caller on every core failed");
    };
    std::vector<std::thread> others;
    for (std::uint32_t c = 1; c < callers; c++) {
        others.emplace_back(call);
    }
    call();
    for (std::thread& other : others) {
        other.join();
    }
    expect(did() == before,
           "O1: a call shared its job, woke or started a worker, or slept, with a caller on every core");
    parallel::hold_idle_workers(false);
}

// O1, for workers inside a job as the cores fill: each gives its core up at
// its next claim, and sleeps. One call shares a job with no end in sight with
// every worker, each holding its item; then a caller enters for every core,
// each holding its first item, so more threads are busy than there are cores;
// then the workers' items end. Every worker must then be asleep in the kernel,
// none of them counted busy. A worker that never yields claims on, and this
// waits for ever: that hang is the verdict
void check_workers_yield_their_cores() {
    if (!allows_workers(1, "a worker yielding its core")) {
        return;
    }
    namespace parallel = trimkit::parallel;
    const std::uint32_t callers = parallel::worker_cap() + 1;
    struct CoresFilling {
        std::atomic<std::uint32_t> worker_items{0};  // items workers have begun
        std::atomic<std::uint32_t> callers_inside{0};
        std::atomic<bool> full{false};      // a caller is inside for every core
        std::atomic<bool> released{false};  // the check is over
    } filling;
    parallel::hold_idle_workers(true);
    std::thread sharing([&filling] {
        parallel::RangeJob job;
        // more items than every worker could claim before this is over
        job.count = static_cast<std::size_t>(std::min<std::uint64_t>(SIZE_MAX, parallel::MAX_ITEMS));
        job.item_cost = parallel::ItemCost::Coarse;
        job.body = &filling;
        job.run = [](const void* body, std::size_t begin, std::size_t end) {
            auto& state =
                *static_cast<CoresFilling*>(const_cast<void*>(body));  // NOLINT(cppcoreguidelines-pro-type-const-cast)
            if (parallel::thread_index() == 0) {
                wait_for([&] { return state.released.load(); });
                return;
            }
            state.worker_items.fetch_add(1);
            wait_for([&] { return state.full.load(); });
            // each item costs its time, so a claim is a few of them: free, a
            // worker's claims would double until they had taken the job whole
            for (std::size_t i = begin; i < end; i++) {
                spin(1'000);
            }
        };
        // the caller's first range ends once the check is over, and its poll stops the job
        job.stop_by.poll = [](void* context) { return static_cast<CoresFilling*>(context)->released.load(); };
        job.stop_by.context = &filling;
        parallel::run_job(job);
    });
    wait_for([&] { return filling.worker_items.load() > 0; });
    std::vector<std::thread> entering;
    for (std::uint32_t c = 0; c < callers; c++) {
        entering.emplace_back([&filling] {
            auto hold = [&filling](std::size_t i) {
                if (i == 0) {
                    filling.callers_inside.fetch_add(1);
                    wait_for([&] { return filling.released.load(); });
                }
            };
            Spun<decltype(hold)> spun(2, 0, hold);
            parallel::RangeJob job;
            spun.fill(job);
            parallel::run_job(job);
        });
    }
    wait_for([&] { return filling.callers_inside.load() == callers; });
    expect(parallel::pool.busy.load() > callers + 1, "no worker was inside the job as the cores filled");
    filling.full.store(true);
    wait_for_every_worker_parked();
    expect(parallel::pool.busy.load() == callers + 1, "O1: a worker asleep is still counted busy");
    filling.released.store(true);
    sharing.join();
    for (std::thread& caller : entering) {
        caller.join();
    }
    parallel::hold_idle_workers(false);
}

// C1 on real calls: a worker's claim never grows. Each item costs twice
// MIN_CLAIM_NS, so a first claim is one item, and every range a worker runs
// is one item however long it has run. The caller holds its first item until
// some worker has run 8 ranges, by which a claim that grew with the time run
// (as the caller's do) would be several items
void check_worker_claims_stay_first() {
    if (!allows_workers(1, "a worker's claims")) {
        return;
    }
    namespace parallel = trimkit::parallel;
    struct WorkerRanges {
        std::vector<std::atomic<std::uint32_t>> ranges;  // by thread index
        std::atomic<std::size_t> longest{0};             // the most items in one range of a worker's
        std::atomic<bool> held{false};
        parallel::RangeJob job;
        std::uint32_t most() const {
            std::uint32_t most = 0;
            for (const auto& count : ranges) {
                most = std::max(most, count.load());
            }
            return most;
        }
    } seen{std::vector<std::atomic<std::uint32_t>>(parallel::thread_slots())};
    constexpr std::uint32_t ENOUGH = 8;
    seen.job.count = std::size_t{64} * parallel::thread_slots();
    seen.job.item_cost = parallel::ItemCost::Coarse;
    seen.job.body = &seen;
    seen.job.run = [](const void* body, std::size_t begin, std::size_t end) {
        auto& state =
            *static_cast<WorkerRanges*>(const_cast<void*>(body));  // NOLINT(cppcoreguidelines-pro-type-const-cast)
        if (parallel::thread_index() == 0) {
            if (!state.held.exchange(true)) {
                wait_for([&] { return state.most() >= ENOUGH || state.job.next.load() >= state.job.count; });
            }
        } else {
            state.ranges[parallel::thread_index()].fetch_add(1);
            std::size_t longest = state.longest.load();
            while (longest < end - begin && !state.longest.compare_exchange_weak(longest, end - begin)) {
            }
        }
        for (std::size_t i = begin; i < end; i++) {
            spin(2 * static_cast<std::uint32_t>(parallel::policy::MIN_CLAIM_NS));
        }
    };
    parallel::run_job(seen.job);
    expect(seen.most() >= ENOUGH, "no worker ran enough ranges to show a claim growing");
    expect(seen.longest.load() == 1, "C1: a worker's claim grew past a first claim");
}

}  // namespace

// A min_range far past the count, Coarse so the job is shared at once: no
// claim may wrap `next` round to run an item again
void check_huge_min_range() {
    for (int round = 0; round < 200; round++) {
        std::atomic<int> ran[3] = {};
        const auto failure = trimkit::parallel::for_each_range(
            3,
            [&](std::size_t begin, std::size_t end) {
                for (std::size_t i = begin; i < end; i++) {
                    ran[i].fetch_add(1, std::memory_order_relaxed);
                }
            },
            trimkit::parallel::ItemCost::Coarse, (SIZE_MAX / 2) + 1);  // the top bit, at any width
        expect(!failure, "a call with a huge min_range failed");
        for (auto& count : ran) {
            expect(count.load() == 1, "a huge min_range ran an item twice, or not at all");
        }
    }
}

// More than MAX_ITEMS fails at once with TooManyItems, running nothing: so
// `next` can't wrap (claim_range). Where size_t is 32 bits no count is more,
// so every count runs: the largest stops at its first range's throw
void check_too_many_items() {
    std::atomic<int> ran{0};
    const bool narrow = sizeof(std::size_t) < sizeof(std::uint64_t);
    const std::size_t count = narrow ? SIZE_MAX : static_cast<std::size_t>(trimkit::parallel::MAX_ITEMS + 1);
    const auto failure = trimkit::parallel::for_each_range(count, [&](std::size_t, std::size_t) {
        ran.fetch_add(1);
        throw std::runtime_error("first range");
    });
    bool too_many = false;
    try {
        std::rethrow_exception(failure);
    } catch (const trimkit::parallel::TooManyItems&) {
        too_many = true;
    } catch (...) {
    }
    if (narrow) {
        expect(!too_many && ran.load() > 0, "a 32-bit call of SIZE_MAX items was refused");
    } else {
        expect(too_many && ran.load() == 0, "a call of more than MAX_ITEMS ran, or failed some other way");
    }
}

extern "C" int LLVMFuzzerInitialize(int* /*argc*/, char*** /*argv*/) {
    check_fork_wipes_slots();                   // first: before any worker exists
    trimkit::parallel::install_fork_handler();  // as the module's init does
    check_policy();
    check_throwing_poll_stops();
    check_failing_item_stops();
    check_thread_ending_in_a_body();
    check_exit_stops_every_job();
    check_fork_from_a_worker();
    check_fork_from_a_poll();
    check_sleepers_are_woken();
    check_idle_workers_start_nothing();
    check_small_calls_wake_no_one();
    check_callers_on_every_core_run_alone();
    check_workers_yield_their_cores();
    check_worker_claims_stay_first();
    check_huge_min_range();
    check_too_many_items();
    check_slots_free();
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    FuzzedDataProvider input(data, size);
    const auto callers = input.ConsumeIntegralInRange<std::size_t>(1, 4);
    std::vector<Plan> plans(callers);
    for (Plan& plan : plans) {
        plan.count = input.ConsumeIntegralInRange<std::size_t>(0, 4'000);
        plan.spin_ns = input.ConsumeIntegralInRange<std::uint32_t>(0, 1'000);
        plan.uneven = input.ConsumeIntegralInRange<std::uint32_t>(0, 50);
        if (plan.count > 0 && input.ConsumeBool()) {
            plan.throw_at = input.ConsumeIntegralInRange<std::size_t>(0, plan.count - 1);
        }
        if (plan.count > 0 && input.ConsumeBool()) {
            plan.nest_at = input.ConsumeIntegralInRange<std::size_t>(0, plan.count - 1);
        }
        if (plan.count > 0 && input.ConsumeBool()) {
            plan.pause_at = input.ConsumeIntegralInRange<std::size_t>(0, plan.count - 1);
        }
        if (input.ConsumeBool()) {
            plan.stop_after_polls = input.ConsumeIntegralInRange<std::uint32_t>(1, 64);
        }
        if (input.ConsumeBool()) {
            plan.throw_at_poll = input.ConsumeIntegralInRange<std::uint32_t>(1, 64);
        }
        plan.polled = plan.stop_after_polls != 0 || plan.throw_at_poll != 0;
        if (input.ConsumeBool()) {
            plan.cost = trimkit::parallel::ItemCost::Coarse;
        }
        plan.min_range = input.ConsumeIntegralInRange<std::size_t>(1, 64);
    }
    std::vector<std::thread> threads;
    for (std::size_t c = 1; c < callers; c++) {
        threads.emplace_back(call, plans[c]);
    }
    call(plans[0]);
    for (std::thread& thread : threads) {
        thread.join();
    }
    check_slots_free();
    return 0;
}
