// sandbox.cpp: the host (draco.hpp), which runs the guest in this process.
//
// wasm2c translated the guest into C (src/sandbox/generated/guest.c): code
// that can read and write the guest's own memory, checked on every access,
// and call only what it imports, which is all here. So whatever a damaged or
// hostile buffer makes draco do, it does inside that memory. It can't open a
// file or a socket, start a process or touch anything of this process's,
// Python's included. What it can do is answer wrong, which is why every reply
// is read as hostile, value by value (ReplyReader).
//
// Each call runs in a fresh instance on the calling thread (a pool worker, or
// the caller's own), which costs microseconds, so nothing a buffer does to the
// guest outlives it. A trap (a crash in the guest, or its call stack
// exhausted) is RuntimeError; running out of memory, the guest's 4 GB or what
// the system has, is std::bad_alloc.
//
// Why draco is in here: it parses files from strangers, and its decoder has a
// record of memory bugs. OSS-Fuzz filed at least 79 reports against it
// (github.com/google/draco/issues, "OSS-Fuzz issue" in the title), heap and
// stack overflows and uses after free among them (osv.dev, OSS-Fuzz's draco),
// and #1102, #1105 and #1169 were still open in 2026. meshopt's decoders are
// not in here: they are small, written for untrusted input (meshoptimizer.h),
// fuzzed by OSS-Fuzz, and ran 2.5 to 8 times slower sandboxed. A separate
// locked-down process came first: it needed another lock-down on every system,
// about 1 ms a call to start, and a host that lets programs start.
//
// WebAssembly is little-endian, and the host writes and reads the guest's
// memory in its own byte order: src/trimkit.cpp refuses big-endian machines.
//
// Python-free. Of wasm2c's runtime it includes only the guest's own API
// (guest.h, wasm-rt.h); its internals, and the trap's setjmp, are C's
// (runtime.c).
#include "draco.hpp"

#include "guest.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

// the instances of what the guest imports: everything it has is in its memory
struct w2c_trimkit {};
struct w2c_wasi__snapshot__preview1 {};

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables)
w2c_trimkit trimkit_imports;
w2c_wasi__snapshot__preview1 wasi_imports;
// set by the guest's one import, or a runtime allocation refused, read once it has trapped
thread_local bool ran_out_of_memory = false;
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

// WASI's error for a descriptor that doesn't exist
constexpr u32 NO_SUCH_DESCRIPTOR = 8;
// what the guest addresses: 32 bits
constexpr std::uint64_t GUEST_BYTES = std::uint64_t{1} << 32;

}  // namespace

extern "C" {

// -- What the guest imports ------------------------------------------------------
//
// The C library in the guest asks a system for these, and gets nothing: no
// file to write, no directory, no randomness, and an exit is a trap

u32 w2c_wasi__snapshot__preview1_fd_close(w2c_wasi__snapshot__preview1* /*unused*/, u32 /*unused*/) {
    return NO_SUCH_DESCRIPTOR;
}
u32 w2c_wasi__snapshot__preview1_fd_prestat_get(w2c_wasi__snapshot__preview1* /*unused*/, u32 /*unused*/,
                                                u32 /*unused*/) {
    return NO_SUCH_DESCRIPTOR;
}
u32 w2c_wasi__snapshot__preview1_fd_prestat_dir_name(w2c_wasi__snapshot__preview1* /*unused*/, u32 /*unused*/,
                                                     u32 /*unused*/, u32 /*unused*/) {
    return NO_SUCH_DESCRIPTOR;
}
u32 w2c_wasi__snapshot__preview1_fd_seek(w2c_wasi__snapshot__preview1* /*unused*/, u32 /*unused*/, u64 /*unused*/,
                                         u32 /*unused*/, u32 /*unused*/) {
    return NO_SUCH_DESCRIPTOR;
}
u32 w2c_wasi__snapshot__preview1_fd_write(w2c_wasi__snapshot__preview1* /*unused*/, u32 /*unused*/, u32 /*unused*/,
                                          u32 /*unused*/, u32 /*unused*/) {
    return NO_SUCH_DESCRIPTOR;
}
u32 w2c_wasi__snapshot__preview1_random_get(w2c_wasi__snapshot__preview1* /*unused*/, u32 /*unused*/, u32 /*unused*/) {
    return NO_SUCH_DESCRIPTOR;
}
void w2c_wasi__snapshot__preview1_proc_exit(w2c_wasi__snapshot__preview1* /*unused*/, u32 /*unused*/) {
    wasm_rt_trap(WASM_RT_TRAP_UNREACHABLE);
}

// the guest has asked for memory it can't have: MemoryError, once it traps
void w2c_trimkit_out_of_memory(w2c_trimkit* /*unused*/) {
    ran_out_of_memory = true;
    wasm_rt_trap(WASM_RT_TRAP_UNREACHABLE);
}

// -- The runtime's allocations (runtime.c) -------------------------------------
//
// Grown and freed through the allocation door (allocator.cpp), and made here:
// an instance's memory and tables are made inside the call (run_in_guest),
// so one the door refuses traps, rather than leave wasm2c a null
void* trimkit_door_resize(void* block, std::size_t bytes) noexcept;
void* trimkit_guest_calloc(std::size_t count, std::size_t size);
void* trimkit_guest_calloc(std::size_t count, std::size_t size) {
    void* data = size != 0 && count > SIZE_MAX / size ? nullptr : trimkit_door_resize(nullptr, count * size);
    if (data == nullptr) {
        ran_out_of_memory = true;
        wasm_rt_trap(WASM_RT_TRAP_UNREACHABLE);
    }
    std::memset(data, 0, count * size);
    return data;
}

// runtime.c: `run(context)`, the trap that ended it, or 0
int trimkit_guest_try(void (*run)(void* context), void* context);

}  // extern "C"

namespace {

std::string trapped(const char* library, wasm_rt_trap_t trap) {
    const std::string crashed = std::string(library) + " crashed: ";
    switch (trap) {
        case WASM_RT_TRAP_OOB:
            return crashed + "it read or wrote outside its memory";
        case WASM_RT_TRAP_EXHAUSTION:
            return crashed + "it nested too deeply and ran out of call stack";
        case WASM_RT_TRAP_UNREACHABLE:
            return crashed + "it aborted";
        default:
            return crashed + wasm_rt_strerror(trap);
    }
}

// a size for the guest: std::bad_alloc past what 32 bits address
u32 guest_size(std::uint64_t size) {
    if (size >= GUEST_BYTES) {
        throw std::bad_alloc();
    }
    return static_cast<u32>(size);
}

// `size` bytes of `data` in a block the guest allocates: where they are, an
// offset its memory holds, or the guest's out-of-memory
u32 copy_in(w2c_guest* guest, const void* data, u32 size) {
    const u32 at = w2c_guest_alloc(guest, size);
    const wasm_rt_memory_t* memory = w2c_guest_memory(guest);
    if (std::uint64_t{at} + size > memory->size) {
        wasm_rt_trap(WASM_RT_TRAP_OOB);
    }
    if (size != 0) {
        std::memcpy(memory->data + at, data, size);
    }
    return at;
}

// The guest's instance, freed however the call ends: zeroed until it is
// made, and a half-made one holds only what it made, so freeing frees just
// that. It lives in run_in_guest's frame, which a trap never passes
struct GuestInstance {
    w2c_guest guest{};
    GuestInstance() = default;
    GuestInstance(const GuestInstance&) = delete;
    GuestInstance& operator=(const GuestInstance&) = delete;
    ~GuestInstance() { wasm2c_guest_free(&guest); }
};

// `call(guest)` in a fresh instance on this thread, then the reply of the
// size it returned read by `read(reply)`, whole. `call` copies in and calls,
// holds nothing that needs a destructor and throws nothing: a trap returns to
// runtime.c by longjmp, past every frame between. Every size is checked
// before (guest_size), and `read` runs once the guest has returned
template <typename Call, typename Read>
void run_in_guest(const char* library, const Call& call, const Read& read) {
    GuestInstance instance;
    struct Running {
        w2c_guest* guest;
        const Call* call;
        u32 at;
        u32 size;
    } running{&instance.guest, &call, 0, 0};
    ran_out_of_memory = false;
    const auto trap = static_cast<wasm_rt_trap_t>(trimkit_guest_try(
        [](void* context) {
            auto* run = static_cast<Running*>(context);
            wasm2c_guest_instantiate(run->guest, &trimkit_imports, &wasi_imports);
            w2c_guest_0x5Finitialize(run->guest);
            run->size = (*run->call)(run->guest);
            run->at = w2c_guest_reply(run->guest);
        },
        &running));
    if (trap != WASM_RT_TRAP_NONE) {
        if (ran_out_of_memory) {
            throw std::bad_alloc();
        }
        throw std::runtime_error(trapped(library, trap));
    }
    const wasm_rt_memory_t* memory = w2c_guest_memory(&instance.guest);
    if (std::uint64_t{running.at} + running.size > memory->size) {
        throw std::runtime_error(std::string(library) + "'s reply lies outside its memory");
    }
    trimkit::ReplyReader reply{library, memory->data + running.at, running.size};
    read(&reply);
    if (reply.at != reply.size) {
        throw std::runtime_error(std::string(library) + "'s reply is longer than its items");
    }
}

}  // namespace

void trimkit::sandbox_draco_decode(const std::uint8_t* buffer, std::size_t size, DracoDecoded* decoded) {
    const u32 bytes = guest_size(size);
    run_in_guest(
        "draco", [&](w2c_guest* guest) { return w2c_guest_draco_decode(guest, copy_in(guest, buffer, bytes), bytes); },
        [&](ReplyReader* reply) { read_draco_reply(reply, decoded); });
}

void trimkit::sandbox_draco_encode(const std::vector<std::uint32_t>& triangles, std::size_t count,
                                   const std::vector<DracoAttributeInput>& attributes, std::int64_t bits,
                                   std::vector<char>* encoded, std::string* refusal) {
    // each array its own block of the guest's, and a table naming them,
    // every size counted in 64 bits
    const u32 index_bytes = guest_size(std::uint64_t{triangles.size()} * sizeof(std::uint32_t));
    const u32 points = guest_size(count);
    std::vector<u32> sizes(attributes.size());
    std::vector<DracoGuestAttribute> table(attributes.size());
    for (std::size_t i = 0; i < attributes.size(); i++) {
        const DracoAttributeInput& a = attributes[i];
        sizes[i] = guest_size(std::uint64_t{count} * a.components *
                              DRACO_COMPONENT_BYTES[static_cast<std::size_t>(a.component)]);
        table[i] = {0, static_cast<std::uint32_t>(a.component), static_cast<std::uint32_t>(a.components), a.kind};
    }
    const u32 table_bytes = guest_size(std::uint64_t{table.size()} * sizeof(DracoGuestAttribute));
    run_in_guest(
        "draco",
        [&](w2c_guest* guest) {
            const u32 faces = copy_in(guest, triangles.data(), index_bytes);
            for (std::size_t i = 0; i < table.size(); i++) {
                table[i].data = copy_in(guest, attributes[i].data, sizes[i]);
            }
            return w2c_guest_draco_encode(guest, faces, index_bytes / 4, points,
                                          copy_in(guest, table.data(), table_bytes), static_cast<u32>(table.size()),
                                          static_cast<u64>(bits));
        },
        [&](ReplyReader* reply) {
            *refusal = reply->refusal();
            encoded->clear();
            if (refusal->empty()) {
                reply->values(reply->take<std::uint64_t>(), encoded);
            }
        });
}

// every kind traps, or replies past the guest's memory, before a byte is read
void trimkit::sandbox_selftest(SandboxSelfTest kind) {
    run_in_guest(
        "the selftest", [&](w2c_guest* guest) { return w2c_guest_selftest(guest, static_cast<u32>(kind)); },
        [](ReplyReader* /*unused*/) {});
}
