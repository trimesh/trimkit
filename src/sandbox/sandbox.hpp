// sandbox.hpp: running a C++ library we don't trust with untrusted bytes, in
// this process, where nothing it does can reach anything but its own memory.
// Python-free (trimkit.hpp includes it through each library's header).
//
// The library and our code calling it are compiled to WebAssembly (wasi-sdk),
// then translated back to C (wasm2c) into src/sandbox/generated/, which git
// doesn't hold: `uv run scripts guest` builds it, as every other command does
// first when its sources changed. That C, "the guest", can read and write one
// block of memory of its own, every access checked, and call only the eight
// functions the host gives it (sandbox.cpp): seven that tell it there are no
// files, and one that says it ran out of memory. Each call runs in a fresh
// instance, so nothing one buffer does outlives it. A crash in the guest is
// RuntimeError, running out of memory (or past the guest's 4 GB) is
// MemoryError, and Python never sees either as anything else.
//
// What the guest can still do is answer wrong, so every answer comes back as
// a reply the host reads as hostile: each value checked as the library
// checked it, memory spent only on bytes that arrived.
//
// To sandbox a library, NAME (draco is the one so far):
//   1. vendor it, and give it a part in trimkit.toml with `guest = true`: its
//      unit is src/sandbox/NAME.cpp, compiled into the guest, never the module
//   2. src/sandbox/NAME.hpp: the types both sides share, the reply's writer
//      and its hostile reader (this file's `ReplySink` and `ReplySource`), and
//      the host's calls, which trimkit.cpp binds
//   3. src/sandbox/NAME.cpp: the library's work, without exceptions, so it
//      refuses by returning why; and its entry points, each marked
//      TRIMKIT_SANDBOX_EXPORT and answering with `reply_with`
//   4. src/sandbox/sandbox.cpp: each host call, which copies its arguments
//      into a fresh instance (`run_fresh`, `copy_in`), calls the entry point
//      wasm2c made of it, and reads the reply (`read_reply`)
//   5. a probe in check/verify/sandbox.cpp if it can fail in a new way
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if !defined(__wasm__)
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>
#endif

namespace trimkit {

// whether `value` is in [0, bound)
constexpr bool indexes(std::int64_t value, std::uint64_t bound) {
    return value >= 0 && static_cast<std::uint64_t>(value) < bound;
}

// -- The reply ----------------------------------------------------------------
//
// Written by the guest into its own memory and read back by the host a value
// at a time, in little-endian byte order (WebAssembly's): each item a
// ReplyStatus, then the library's payload or a refusal's message

enum class ReplyStatus : std::uint8_t { DECODED, REFUSED, ENCODED };
// how long a refusal's message may be, in bytes, and it is printable ASCII
constexpr std::size_t REPLY_MESSAGE_LIMIT = 512;

// The guest's end: `write` appends exactly `size` bytes
struct ReplySink {
    void (*write)(void* context, const void* data, std::size_t size);
    void* context;
    template <typename T>
    void put(const T& value) const {
        write(context, &value, sizeof(T));
    }
};

// a refusal's message as it is sent, cut to REPLY_MESSAGE_LIMIT
inline void write_reply_message(const ReplySink& sink, const std::string& message) {
    const auto length = static_cast<std::uint16_t>(std::min(message.size(), REPLY_MESSAGE_LIMIT));
    sink.put(length);
    sink.write(sink.context, message.data(), length);
}

// An encode's answer: ENCODED, its size as a u64, then its bytes; or REFUSED
// and why
inline void write_encoded_reply(const ReplySink& sink, const std::string& refusal, const void* data, std::size_t size) {
    if (!refusal.empty()) {
        sink.put(ReplyStatus::REFUSED);
        write_reply_message(sink, refusal);
        return;
    }
    sink.put(ReplyStatus::ENCODED);
    sink.put(std::uint64_t{size});
    sink.write(sink.context, data, size);
}

#if defined(__wasm__)

// -- Inside the guest (guest.cpp) ---------------------------------------------

// an entry point the host calls, by `name`
#define TRIMKIT_SANDBOX_EXPORT(name) extern "C" __attribute__((export_name(#name)))

// the reply that `write(sink)` writes, kept for the host to read: measured
// first, so it is allocated once and never copied as it grows. Its size,
// which the entry point returns
void reply_measure(void* context, const void* data, std::size_t size);
void reply_append(void* context, const void* data, std::size_t size);
void* reply_start(std::size_t size);
template <typename Write>
std::size_t reply_with(const Write& write) {
    std::size_t size = 0;
    write(ReplySink{&reply_measure, &size});
    write(ReplySink{&reply_append, reply_start(size)});
    return size;
}

#else

// -- Outside, the host (sandbox.cpp) ------------------------------------------

// The host's end of a reply: `read` fills exactly `size` bytes, or throws
// once the reply has fewer left
struct ReplySource {
    void (*read)(void* context, void* data, std::size_t size);
    void* context;
    template <typename T>
    T take() const {
        T value{};
        read(context, &value, sizeof(T));
        return value;
    }
};

// a refusal's message, every byte that isn't printable ASCII made a '?'
inline std::string read_reply_message(const ReplySource& source) {
    const auto length = source.take<std::uint16_t>();
    if (length > REPLY_MESSAGE_LIMIT) {
        throw std::invalid_argument("a sandboxed library's reply names a message longer than any it sends");
    }
    std::string message(length, '\0');
    source.read(source.context, message.data(), length);
    std::transform(message.begin(), message.end(), message.begin(),
                   [](char c) { return c >= ' ' && c <= '~' ? c : '?'; });
    return message;
}

// `count` values read into `values`, grown as they arrive, never sized ahead
// by a count the guest sent
template <typename T>
void read_reply_values(const ReplySource& source, std::uint64_t count, std::vector<T>* values) {
    constexpr std::uint64_t STEP = (std::uint64_t{1} << 20) / sizeof(T);
    values->clear();
    for (std::uint64_t done = 0; done < count;) {
        const std::uint64_t part = std::min(count - done, STEP);
        if (done + part > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        values->resize(static_cast<std::size_t>(done + part));
        source.read(source.context, values->data() + done, static_cast<std::size_t>(part) * sizeof(T));
        done += part;
    }
}

// whether the item is a refusal, its message in `refusal`; else it must be
// `wanted`
inline bool read_reply_refusal(const ReplySource& source, ReplyStatus wanted, std::string* refusal) {
    refusal->clear();
    const auto status = source.take<ReplyStatus>();
    if (status == ReplyStatus::REFUSED) {
        std::string message = read_reply_message(source);
        if (message.empty()) {
            throw std::invalid_argument("a sandboxed library's reply refuses without saying why");
        }
        *refusal = std::move(message);
        return true;
    }
    if (status != wanted) {
        throw std::invalid_argument("a sandboxed library's reply has an item of the wrong kind");
    }
    return false;
}

// what write_encoded_reply sent: the encoded bytes, or a refusal
template <typename T>
void read_encoded_reply(const ReplySource& source, std::vector<T>* encoded, std::string* refusal) {
    static_assert(sizeof(T) == 1, "bytes");
    encoded->clear();
    if (!read_reply_refusal(source, ReplyStatus::ENCODED, refusal)) {
        read_reply_values(source, source.take<std::uint64_t>(), encoded);
    }
}

// one of the guest's failures on purpose (guest.cpp, SelfTest), raised as any
// library's would be: for check/verify/sandbox.cpp
void sandbox_selftest(std::uint32_t kind);

#endif

}  // namespace trimkit
