// The pool as it runs, logged for check/verify/tla/SchedulerTrace.tla to replay
// against the model. Built with TRIMKIT_TRACE (`uv run scripts model`):
// `trace <callers> <calls> <items> <round> <TraceLog.tla>` runs, on each of
// `callers` threads, `calls` calls of `items` items each on the real pool,
// round after round a mix of Coarse calls, Measured calls long enough to be
// shared and ones too short to be (round 0 then waits until its workers exit
// idle, and calls once more; round 7 is one caller whose poll says stop,
// once; round 8 is a caller on every core, see fill_every_core), then writes
// every step the pool took as TraceLog.tla, and prints the constants the
// model needs to replay it
#define TRIMKIT_TRACE 1
#include "parallel.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>
#include <vector>

namespace parallel = trimkit::parallel;

namespace {

// about `ns` of work, so workers have something to wake for
void work(std::int64_t ns) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::nanoseconds(ns);
    while (std::chrono::steady_clock::now() < until) {
    }
}

// Ctrl-C, once: the model's Interrupt, which the first poll finds
std::atomic<bool> interrupt{false};

void call(std::size_t items, int kind, bool polled) {
    std::vector<std::atomic<int>> ran(items);
    const std::int64_t each = kind == 2 ? 100 : 100'000;  // the last kind is too short to share
    bool stopped = false;
    parallel::Stop stop;
    if (polled) {
        stop.poll = [](void* context) {
            const bool now = interrupt.exchange(false);
            *static_cast<bool*>(context) |= now;
            return now;
        };
        stop.context = &stopped;
    }
    const auto failure = parallel::for_each_range(
        items,
        [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; i++) {
                work(each);
                ran[i].fetch_add(1, std::memory_order_relaxed);
            }
        },
        kind == 0 ? parallel::ItemCost::Coarse : parallel::ItemCost::Measured, 1, stop);
    for (auto& count : ran) {
        if (failure || count.load() > 1 || (count.load() == 0 && !stopped)) {
            std::fprintf(stderr, "a call didn't run every item once\n");
            std::exit(2);
        }
    }
}

// The round with a caller on every core, which the other rounds reach only
// by chance: each step here waits for the one before, so every log of it
// holds a worker giving up its core (Yield), then joining with none free.
// The first call shares its two items with a worker, which holds its item. A
// second call shares too, while a core is still free, which moves the wake.
// Then the rest enter, one a core, each holding its first item: a thread more
// than there are cores is busy. The worker's item ends, it gives up its core
// at its next claim, finds the wake moved, joins the first call again, takes
// no core, and sleeps. Then every caller lets go. It needs 4 cores: on 3 the
// second call finds none free, and the wake never moves
struct EveryCoreBusy {
    std::atomic<bool> worker_inside{false};
    std::atomic<std::uint32_t> callers_inside{0};
    std::atomic<bool> full{false};
    std::atomic<bool> released{false};
};

template <typename Ready>
void wait_for(const Ready& ready) {
    while (!ready()) {
        std::this_thread::yield();
    }
}

// how many steps named `action` the log holds so far
std::size_t steps_logged(std::string_view action) {
    while (parallel::trace_log.locked.exchange(true)) {
    }
    std::size_t steps = 0;
    for (std::size_t i = 0; i < parallel::trace_log.size; i++) {
        steps += parallel::trace_log.records[i].action == action ? 1 : 0;
    }
    parallel::trace_log.locked.store(false);
    return steps;
}

void fill_every_core(std::uint32_t callers) {
    EveryCoreBusy busy;
    const auto caller = [&busy](std::uint32_t number, parallel::ItemCost cost) {
        parallel::trace_thread = number;
        std::atomic<int> ran[2] = {};
        const auto failure = parallel::for_each_range(
            2,
            [&](std::size_t begin, std::size_t end) {
                for (std::size_t i = begin; i < end; i++) {
                    ran[i].fetch_add(1, std::memory_order_relaxed);
                    if (parallel::thread_index() == 0) {
                        busy.callers_inside.fetch_add(1);
                        wait_for([&] { return busy.released.load(); });
                    } else {
                        busy.worker_inside.store(true);
                        wait_for([&] { return busy.full.load(); });
                    }
                }
            },
            cost);
        if (failure || ran[0].load() != 1 || ran[1].load() != 1) {
            std::fprintf(stderr, "a call didn't run every item once\n");
            std::exit(2);
        }
    };
    std::vector<std::thread> threads;
    threads.emplace_back(caller, 1, parallel::ItemCost::Coarse);
    wait_for([&] { return busy.worker_inside.load(); });
    threads.emplace_back(caller, 2, parallel::ItemCost::Coarse);
    wait_for([&] { return busy.callers_inside.load() == 2; });
    for (std::uint32_t c = 2; c < callers; c++) {
        threads.emplace_back(caller, c + 1, parallel::ItemCost::Measured);
    }
    wait_for([&] { return busy.callers_inside.load() == callers; });
    busy.full.store(true);
    wait_for([] { return steps_logged("WorkerYield") >= 2; });
    busy.released.store(true);
    for (std::thread& thread : threads) {
        thread.join();
    }
}

void print_log(std::FILE* out) {
    std::fprintf(out, "---- MODULE TraceLog ----\n\\* Written by check/verify/tla/trace.cpp from a traced run.\nLog == <<\n");
    for (std::size_t i = 0; i < parallel::trace_log.size; i++) {
        const parallel::TraceRecord& r = parallel::trace_log.records[i];
        std::fprintf(out, "%s[thread |-> %u, action |-> \"%s\", arg |-> <<%llu, %llu>>, word |-> <<", i == 0 ? "  " : ", ",
                     r.thread, r.action, static_cast<unsigned long long>(r.arg[0]),
                     static_cast<unsigned long long>(r.arg[1]));
        for (std::size_t s = 0; s < parallel::SLOTS; s++) {
            const parallel::SlotWord w{r.word[s]};
            std::fprintf(out, "%s<<%u, %s, %llu>>", s == 0 ? "" : ", ", w.epoch(), w.open() ? "TRUE" : "FALSE",
                         static_cast<unsigned long long>(w.active()));
        }
        std::fprintf(out, ">>, left |-> <<");
        for (std::size_t s = 0; s < parallel::SLOTS; s++) {
            std::fprintf(out, "%s%u", s == 0 ? "" : ", ", r.left[s]);
        }
        std::fprintf(out, ">>, wake |-> %u, spinning |-> %u, live |-> %u, busy |-> %u]\n", r.wake, r.spinning, r.live,
                     r.busy);
    }
    std::fprintf(out, ">>\n====\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: trace <callers> <calls> <items> <round> <TraceLog.tla>\n");
        return 1;
    }
    const int round = std::atoi(argv[4]);
    // the stopping round: one caller, so the poll that stops is the first
    // logged, as the model's is, and its first call Measured (kind 1), so that
    // poll is the one after its first range
    const bool stopping = round == 7;
    // a caller on every core, each making one call of two items; with fewer
    // than 4 cores, a round like the others
    const bool every_core = round == 8 && parallel::worker_cap() >= 3;
    const int calls = every_core ? 1 : std::atoi(argv[2]);
    const auto items = every_core ? std::size_t{2} : static_cast<std::size_t>(std::atoi(argv[3]));
    const auto callers =
        stopping ? 1U : every_core ? parallel::worker_cap() + 1 : static_cast<std::uint32_t>(std::atoi(argv[1]));
    interrupt.store(stopping);
    std::vector<parallel::TraceRecord> records(std::size_t{1} << 20);
    parallel::trace_log.records = records.data();
    parallel::trace_log.capacity = records.size();
    parallel::trace_log.callers = callers;  // workers number themselves after the callers
    std::vector<std::thread> threads;
    if (every_core) {
        fill_every_core(callers);
    }
    for (std::uint32_t c = 0; c < callers && !every_core; c++) {
        threads.emplace_back([=] {
            parallel::trace_thread = c + 1;
            for (int k = 0; k < calls; k++) {
                call(items, static_cast<int>((c + static_cast<std::uint32_t>(k + round)) % 3), stopping);
            }
            // round 0 waits past IDLE_EXIT_MS, so its workers exit idle, and
            // calls again, so its wake starts workers anew
            if (round == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(parallel::IDLE_EXIT_MS + 500));
                call(items, 0, false);
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    // the workers may still be sleeping: no step of theirs lands while this
    // writes, as each takes the lock this now holds for good
    while (parallel::trace_log.locked.exchange(true)) {
    }
    if (parallel::trace_log.size == parallel::trace_log.capacity) {
        std::fprintf(stderr, "the log filled\n");
        return 2;
    }
    std::FILE* out = std::fopen(argv[5], "w");
    if (out == nullptr) {
        return 1;
    }
    print_log(out);
    std::fclose(out);
    std::printf("Callers = %u\nCalls = %d\nItems = %zu\nCap = %u\nNSlots = %zu\nInterrupt = %d\nrecords = %zu\n", callers,
                calls + (round == 0 ? 1 : 0), items, parallel::worker_cap(), parallel::SLOTS, stopping ? 1 : 0,
                parallel::trace_log.size);
    return 0;
}
