// guest.cpp: the guest's runtime and entry points (draco.hpp), which the host
// (sandbox.cpp) calls. Built only for WebAssembly, by `uv run scripts guest`.
//
// The host makes a fresh instance for each call, copies the arguments in
// (`alloc`), calls one entry point, and reads back its reply (`reply`, for the
// size the entry point returned). Running out of memory, which a guest of 32
// bits does past 4 GB, is the one import of ours, trimkit.out_of_memory, so
// the host raises it as MemoryError rather than any other trap's RuntimeError.
#include "draco.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#if !defined(__wasm__)
#error "src/sandbox/guest.cpp is built only for WebAssembly (`uv run scripts guest`)"
#endif

// the host's: it never returns, as the host ends the call there
extern "C" __attribute__((import_module("trimkit"), import_name("out_of_memory"))) [[noreturn]] void
trimkit_out_of_memory();

// an entry point the host calls, by `name`
#define TRIMKIT_SANDBOX_EXPORT(name) extern "C" __attribute__((export_name(#name)))

namespace {

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables): one instance, one call, one reply
std::vector<std::uint8_t> reply;
// a test's reply that lies past the guest's memory (SandboxSelfTest)
std::uint32_t reply_at = 0;
// every allocation the guest's memory can't hold, ours, draco's and the C++
// library's, is the host's MemoryError: set as the instance starts
[[maybe_unused]] const std::new_handler UNSET_NEW_HANDLER = std::set_new_handler([] { trimkit_out_of_memory(); });
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables)

// the reply that `write(writer)` writes, kept for the host to read: measured
// first, so it is allocated once and never copied as it grows. Its size,
// which the entry point returns
template <typename Write>
std::size_t reply_with(const Write& write) {
    trimkit::ReplyWriter measure;
    write(&measure);
    reply.clear();
    reply.reserve(measure.size);
    trimkit::ReplyWriter writer{&reply};
    write(&writer);
    return reply.size();
}

// never inlined into one loop, so the recursion is real
[[clang::noinline]] std::uint32_t descend(std::uint32_t depth) {
    volatile std::uint32_t here = depth;
    return depth == 0 ? here : descend(depth - 1) + here;
}

}  // namespace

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

TRIMKIT_SANDBOX_EXPORT(alloc) void* sandbox_alloc(std::size_t size) { return ::operator new(size); }

TRIMKIT_SANDBOX_EXPORT(reply) std::uint32_t sandbox_reply() {
    return reply_at != 0 ? reply_at : static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(reply.data()));
}

TRIMKIT_SANDBOX_EXPORT(draco_decode) std::size_t sandbox_draco_decode(const std::uint8_t* data, std::size_t size) {
    trimkit::DracoDecoded decoded;
    trimkit::draco_decode_mesh(data, size, &decoded);
    return reply_with([&](trimkit::ReplyWriter* writer) { trimkit::draco_write_reply(writer, decoded); });
}

// the host's table of attributes (DracoGuestAttribute), checked by the binding
TRIMKIT_SANDBOX_EXPORT(draco_encode)
std::size_t sandbox_draco_encode(const std::uint32_t* triangles, std::size_t index_count, std::size_t points,
                                 const trimkit::DracoGuestAttribute* table, std::size_t attribute_count,
                                 std::int64_t bits) {
    std::vector<trimkit::DracoAttributeInput> attributes(attribute_count);
    for (std::size_t i = 0; i < attribute_count; i++) {
        attributes[i] = {reinterpret_cast<const void*>(static_cast<std::uintptr_t>(table[i].data)),
                         static_cast<trimkit::DracoComponent>(table[i].component), table[i].components,
                         static_cast<std::uint8_t>(table[i].kind)};
    }
    std::vector<char> encoded;
    const std::string refusal = trimkit::draco_encode_mesh(triangles, index_count, points, attributes, bits, &encoded);
    // a refusal, or none, then the encoded bytes' count as a u64 and the bytes
    return reply_with([&](trimkit::ReplyWriter* writer) {
        if (!refusal.empty()) {
            writer->refusal(refusal);
            return;
        }
        writer->put(std::uint16_t{0});
        writer->put(std::uint64_t{encoded.size()});
        writer->write(encoded.data(), encoded.size());
    });
}

TRIMKIT_SANDBOX_EXPORT(selftest) std::size_t sandbox_selftest(std::uint32_t kind) {
    using trimkit::SandboxSelfTest;
    switch (static_cast<SandboxSelfTest>(static_cast<std::uint8_t>(kind))) {
        case SandboxSelfTest::OUT_OF_BOUNDS: {
            // past the end of the guest's memory, which is at most 4 GB
            const auto* volatile far = reinterpret_cast<const volatile std::uint8_t*>(std::uintptr_t{0xFFFFFFF0});
            reply.push_back(static_cast<std::uint8_t>(*far));
            break;
        }
        case SandboxSelfTest::UNREACHABLE:
            __builtin_trap();
        case SandboxSelfTest::DEEP:
            reply.push_back(static_cast<std::uint8_t>(descend(1U << 20)));
            break;
        case SandboxSelfTest::OUT_OF_MEMORY: {
            // 8 GB, more than a guest of 32 bits counts: refused before any
            // byte is allocated, as a declared count past the memory is
            const std::vector<std::uint64_t> huge(std::size_t{1} << 30);
            reply.push_back(static_cast<std::uint8_t>(huge.size()));
            break;
        }
        case SandboxSelfTest::REPLY_PAST_MEMORY:
            reply_at = 0xFFFFFF00U;
            return 1024;
        case SandboxSelfTest::GROW_PAST_4GB:
            // 65536 pages, which a host with a 32-bit size_t can't allocate:
            // refused before a byte is, as the guest may have at most 65535
            if (__builtin_wasm_memory_grow(0, 65536 - __builtin_wasm_memory_size(0)) == static_cast<std::size_t>(-1)) {
                trimkit_out_of_memory();
            }
            __builtin_trap();
        case SandboxSelfTest::NEW_FAILS:
            // more than the guest's memory can ever hold, refused by malloc
            // without growing it
            reply.push_back(
                static_cast<std::uint8_t>(*static_cast<volatile std::uint8_t*>(::operator new(0xFFFF0000U))));
            break;
    }
    return reply.size();
}
