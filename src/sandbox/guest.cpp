// guest.cpp: the guest's own runtime (sandbox.hpp), which every sandboxed
// library's entry points (src/sandbox/NAME.cpp) run on. Built only for
// WebAssembly, by `uv run scripts guest`.
//
// The host makes a fresh instance for each call, copies the arguments in
// (`alloc`), calls one entry point, and reads back its reply (`reply`, for the
// size the entry point returned). Running out of memory, which a guest of 32
// bits does past 4 GB, is the one import of ours, trimkit.out_of_memory, so
// the host raises it as MemoryError rather than any other trap's RuntimeError.
#include "sandbox.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#if !defined(__wasm__)
#error "src/sandbox/guest.cpp is built only for WebAssembly (`uv run scripts guest`)"
#endif

// the host's: it never returns, as the host ends the call there
extern "C" __attribute__((import_module("trimkit"), import_name("out_of_memory"))) [[noreturn]] void
trimkit_out_of_memory();

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables): one instance, one call, one reply
std::vector<std::uint8_t> reply;
// a test's reply that lies past the guest's memory (SelfTest)
std::uint32_t reply_at = 0;
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

// never inlined into one loop, so the recursion is real
[[clang::noinline]] std::uint32_t descend(std::uint32_t depth) {
    volatile std::uint32_t here = depth;
    return depth == 0 ? here : descend(depth - 1) + here;
}

}  // namespace

void trimkit::reply_measure(void* context, const void* /*data*/, std::size_t size) {
    *static_cast<std::size_t*>(context) += size;
}

void trimkit::reply_append(void* /*context*/, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    reply.insert(reply.end(), bytes, bytes + size);
}

void* trimkit::reply_start(std::size_t size) {
    reply.clear();
    reply.reserve(size);
    return nullptr;
}

// Every allocation of the guest's, ours, the library's and the C++ library's:
// one the guest's memory can't hold is the host's MemoryError
// NOLINTBEGIN(cppcoreguidelines-no-malloc, cppcoreguidelines-owning-memory, misc-new-delete-overloads)
void* operator new(std::size_t bytes) {
    void* block = std::malloc(bytes == 0 ? 1 : bytes);
    if (block == nullptr) {
        trimkit_out_of_memory();
    }
    return block;
}
void* operator new[](std::size_t bytes) { return operator new(bytes); }
void* operator new(std::size_t bytes, const std::nothrow_t& /*unused*/) noexcept { return operator new(bytes); }
void* operator new[](std::size_t bytes, const std::nothrow_t& /*unused*/) noexcept { return operator new(bytes); }
void operator delete(void* block) noexcept { std::free(block); }
void operator delete[](void* block) noexcept { std::free(block); }
void operator delete(void* block, std::size_t /*unused*/) noexcept { std::free(block); }
void operator delete[](void* block, std::size_t /*unused*/) noexcept { std::free(block); }
// NOLINTEND(cppcoreguidelines-no-malloc, cppcoreguidelines-owning-memory, misc-new-delete-overloads)

// What the C++ library does with an exception it can't throw, as the guest
// has none: a length past what a size_t of 32 bits counts, or a failed
// allocation, is running out of memory; anything else is a bug, a trap
// (libc++'s own hook for this, in its versioned namespace, without the
// annotations its macros would push)
namespace std {
inline namespace _LIBCPP_ABI_NAMESPACE {
void __libcpp_verbose_abort(const char* format, ...) noexcept {
    for (const char* name : {"length_error", "bad_alloc", "bad_array_new_length"}) {
        if (std::strncmp(format, name, std::strlen(name)) == 0) {
            trimkit_out_of_memory();
        }
    }
    __builtin_trap();
}
}  // namespace _LIBCPP_ABI_NAMESPACE
}  // namespace std

TRIMKIT_SANDBOX_EXPORT(alloc) void* sandbox_alloc(std::size_t size) { return operator new(size); }

TRIMKIT_SANDBOX_EXPORT(reply) std::uint32_t sandbox_reply() {
    return reply_at != 0 ? reply_at : static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(reply.data()));
}

// What the tests make go wrong on purpose, each of which must end as an error
// in the host, never in a crash, and leave the next call untouched
enum class SelfTest : std::uint32_t { OUT_OF_BOUNDS = 1, UNREACHABLE, DEEP, OUT_OF_MEMORY, REPLY_PAST_MEMORY };

TRIMKIT_SANDBOX_EXPORT(selftest) std::size_t sandbox_selftest(std::uint32_t kind) {
    switch (static_cast<SelfTest>(kind)) {
        case SelfTest::OUT_OF_BOUNDS: {
            // past the end of the guest's memory, which is at most 4 GB
            const auto* volatile far = reinterpret_cast<const volatile std::uint8_t*>(std::uintptr_t{0xFFFFFFF0});
            reply.push_back(static_cast<std::uint8_t>(*far));
            break;
        }
        case SelfTest::UNREACHABLE:
            __builtin_trap();
        case SelfTest::DEEP:
            reply.push_back(static_cast<std::uint8_t>(descend(1U << 20)));
            break;
        case SelfTest::OUT_OF_MEMORY: {
            // 8 GB, more than a guest of 32 bits counts: refused before any
            // byte is allocated, as a declared count past the memory is
            const std::vector<std::uint64_t> huge(std::size_t{1} << 30);
            reply.push_back(static_cast<std::uint8_t>(huge.size()));
            break;
        }
        case SelfTest::REPLY_PAST_MEMORY:
            reply_at = 0xFFFFFF00U;
            return 1024;
    }
    return reply.size();
}
