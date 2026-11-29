// sandbox.cpp: the host (sandbox.hpp), which runs the guest in this process
// for each sandboxed library's calls.
//
// wasm2c translated the guest into C (src/sandbox/generated/guest.c): code
// that can read and write the guest's own memory, checked on every access,
// and call only what it imports, which is all here. So whatever a damaged or
// hostile buffer makes a library do, it does inside that memory. It can't
// open a file or a socket, start a process or touch anything of this
// process's, Python's included. What it can do is answer wrong, which is why
// every reply is read as hostile, value by value, as the guest checked it.
//
// Each call runs in a fresh instance on the calling thread (a pool worker),
// which costs microseconds, so nothing a buffer does to the guest outlives it.
// A trap (a crash in the guest, or its call stack exhausted) is RuntimeError;
// running out of memory, the guest's 4 GB or what the system has, is
// std::bad_alloc. A trap returns to the call here by longjmp, which runs no
// destructor: between the call and the trap nothing of C++ that needs one is
// alive (`run_fresh`), and the instance itself has static storage.
//
// WebAssembly is little-endian, and the host writes and reads the guest's
// memory in its own byte order: src/trimkit.cpp refuses big-endian machines.
//
// Python-free (trimkit.hpp). Of wasm2c's runtime it includes only the guest's
// own API (guest.h, wasm-rt.h); its internals, and the trap's setjmp, are C's
// (runtime.c).
#include "../trimkit.hpp"

#include "guest.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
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
// this thread's instance and whether it holds one: static storage, as a trap
// comes back past every automatic object of the call
thread_local w2c_guest running;
thread_local bool instantiated = false;
// set by the guest's one import, read once it has trapped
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

// -- The guest's memory (runtime.c) ---------------------------------------------
//
// Grown and freed through the allocation door (allocator.cpp,
// trimkit_guest_resize), and made here: an instance's first memory is made
// inside the call (run_fresh), and wasm2c would abort on failing to get it, so
// the instance traps instead
void* trimkit_guest_resize(void* block, std::size_t bytes) noexcept;
void* trimkit_guest_calloc(std::size_t count, std::size_t size);
void* trimkit_guest_calloc(std::size_t count, std::size_t size) {
    void* data = size != 0 && count > SIZE_MAX / size ? nullptr : trimkit_guest_resize(nullptr, count * size);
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

// -- The runtime: a fresh instance per call, and its reply read -------------------

namespace {

// a call made: which library it was, and where its reply is in the guest's
// memory, as the library said
struct GuestCall {
    const char* library;
    u32 at;
    u32 size;
};

// frees this thread's instance when it goes, however the reading ends
struct FreedAfter {
    FreedAfter() = default;
    FreedAfter(const FreedAfter&) = delete;
    FreedAfter& operator=(const FreedAfter&) = delete;
    ~FreedAfter() {
        if (instantiated) {
            instantiated = false;
            wasm2c_guest_free(&running);
        }
    }
};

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

// `call(instance)` in a fresh instance on this thread, which it leaves
// instantiated for its reply, of the size `call` returns, to be read. `call`
// copies in and calls, and holds nothing that needs a destructor: a trap
// returns by longjmp, to runtime.c. Nothing of C++ between there and the trap
// is noexcept either: Windows' longjmp unwinds each frame it passes, and
// clang makes noexcept there a cleanup that calls std::terminate
template <typename Call>
GuestCall run_fresh(const char* library, const Call& call) {
    // once, whichever thread is first: what wasm2c's runtime sets up
    static const bool INITIALIZED = (wasm_rt_init(), true);
    (void)INITIALIZED;
    ran_out_of_memory = false;
    struct Running {
        const Call* call;
        u32 size;
    } running_call{&call, 0};
    const auto trap = static_cast<wasm_rt_trap_t>(trimkit_guest_try(
        [](void* context) {
            auto* run = static_cast<Running*>(context);
            wasm2c_guest_instantiate(&running, &trimkit_imports, &wasi_imports);
            instantiated = true;
            w2c_guest_0x5Finitialize(&running);
            run->size = (*run->call)(&running);
        },
        &running_call));
    if (trap != WASM_RT_TRAP_NONE) {
        if (instantiated) {
            instantiated = false;
            wasm2c_guest_free(&running);
        }
        if (ran_out_of_memory) {
            throw std::bad_alloc();
        }
        throw std::runtime_error(trapped(library, trap));
    }
    return GuestCall{library, w2c_guest_reply(&running), running_call.size};
}

// a buffer for the guest: std::bad_alloc past what 32 bits address
u32 guest_size(std::size_t size) {
    if (std::uint64_t{size} >= GUEST_BYTES) {
        throw std::bad_alloc();
    }
    return static_cast<u32>(size);
}

// `size` bytes the guest allocates, at an offset that lies inside its
// memory, or the guest's out-of-memory
u32 guest_block(w2c_guest* guest, u32 size) {
    const u32 at = w2c_guest_alloc(guest, size);
    if (std::uint64_t{at} + size > w2c_guest_memory(guest)->size) {
        wasm_rt_trap(WASM_RT_TRAP_OOB);
    }
    return at;
}

void write_at(w2c_guest* guest, u32 at, const void* data, std::size_t size) {
    if (size != 0) {
        std::memcpy(w2c_guest_memory(guest)->data + at, data, size);
    }
}

// `size` bytes of `data` in a block of the guest's: where they are
u32 copy_in(w2c_guest* guest, const void* data, u32 size) {
    const u32 at = guest_block(guest, size);
    write_at(guest, at, data, size);
    return at;
}

// The reply in the guest's memory, read a value at a time
struct ReplyBytes {
    const char* library;
    const std::uint8_t* data;
    std::uint64_t size;
    std::uint64_t at;
};

void read_reply_bytes(void* context, void* data, std::size_t size) {
    auto& reply = *static_cast<ReplyBytes*>(context);
    if (size > reply.size - reply.at) {
        throw std::runtime_error(std::string(reply.library) + "'s reply ends before its items do");
    }
    std::memcpy(data, reply.data + reply.at, size);
    reply.at += size;
}

// The reply of `made` read by `read`, whole, then the instance freed
template <typename Read>
void read_reply(const GuestCall& made, const Read& read) {
    const FreedAfter freed;
    const wasm_rt_memory_t* memory = w2c_guest_memory(&running);
    if (std::uint64_t{made.at} + made.size > memory->size) {
        throw std::runtime_error(std::string(made.library) + "'s reply lies outside its memory");
    }
    ReplyBytes reply{made.library, memory->data + made.at, made.size, 0};
    read(trimkit::ReplySource{&read_reply_bytes, &reply});
    if (reply.at != reply.size) {
        throw std::runtime_error(std::string(made.library) + "'s reply is longer than its items");
    }
}

}  // namespace

// -- draco (draco.hpp, draco.cpp) --------------------------------------------------

void trimkit::sandbox_draco_decode(const std::uint8_t* buffer, std::size_t size, DracoDecoded* decoded) {
    const u32 bytes = guest_size(size);
    const GuestCall made = run_fresh(
        "draco", [&](w2c_guest* guest) { return w2c_guest_draco_decode(guest, copy_in(guest, buffer, bytes), bytes); });
    read_reply(made, [&](const ReplySource& source) { read_draco_reply(source, decoded); });
}

void trimkit::sandbox_draco_encode(const std::vector<std::uint32_t>& triangles, std::size_t count,
                                   const std::vector<DracoAttributeInput>& attributes,
                                   const std::vector<std::int64_t>& kinds, std::int64_t bits,
                                   std::vector<char>* encoded, std::string* refusal) {
    if (kinds.size() != attributes.size()) {
        refuse("kinds must have one entry per attribute");
    }
    // each array its own block of the guest's, and a table naming them; a
    // kind past DracoKind's, as -1, is the guest's to refuse, as any is
    const u32 index_count = guest_size(triangles.size());
    const u32 points = guest_size(count);
    std::vector<u32> sizes(attributes.size());
    for (std::size_t i = 0; i < attributes.size(); i++) {
        const std::uint64_t values = std::uint64_t{count} * attributes[i].components;
        sizes[i] = guest_size(static_cast<std::size_t>(std::min<std::uint64_t>(
            values * DRACO_COMPONENT_BYTES[static_cast<std::size_t>(attributes[i].component)], SIZE_MAX)));
    }
    const u32 attribute_count = guest_size(attributes.size());
    const u32 table_bytes = guest_size(attributes.size() * sizeof(DracoGuestAttribute));
    const u32* size = sizes.data();
    const GuestCall made = run_fresh("draco", [&](w2c_guest* guest) {
        const u32 faces = copy_in(guest, triangles.data(), index_count * 4);
        const u32 table = guest_block(guest, table_bytes);
        for (u32 i = 0; i < attribute_count; i++) {
            const DracoAttributeInput& a = attributes[i];
            const DracoGuestAttribute row{copy_in(guest, a.data, size[i]), static_cast<std::uint32_t>(a.component),
                                          static_cast<std::uint32_t>(a.components),
                                          indexes(kinds[i], DRACO_KINDS) ? static_cast<std::int32_t>(kinds[i]) : -1};
            write_at(guest, table + (i * static_cast<u32>(sizeof(row))), &row, sizeof(row));
        }
        return w2c_guest_draco_encode(guest, faces, index_count, points, table, attribute_count,
                                      static_cast<u64>(bits));
    });
    read_reply(made, [&](const ReplySource& source) { read_encoded_reply(source, encoded, refusal); });
}

// -- The guest failing on purpose (guest.cpp) ----------------------------------------

// every kind traps, or replies past the guest's memory, before a byte is read
void trimkit::sandbox_selftest(std::uint32_t kind) {
    const GuestCall made = run_fresh("the selftest", [&](w2c_guest* guest) { return w2c_guest_selftest(guest, kind); });
    read_reply(made, [](const ReplySource& /*unused*/) {});
}
