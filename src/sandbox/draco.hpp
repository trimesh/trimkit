// draco.hpp: glTF's KHR_draco_mesh_compression, with google/draco run in a
// sandbox: in this process, where nothing it does can reach anything but its
// own memory. Python-free (trimkit.hpp includes it).
//
// draco and our code calling it (draco.cpp, guest.cpp) are compiled to
// WebAssembly (wasi-sdk), then translated back to C (wasm2c) into
// src/sandbox/generated/, which git doesn't hold: `uv run scripts guest`
// builds it, as every other command does first when its sources changed.
// That C, "the guest", can read and write one block of memory of its own,
// every access checked, and call only the functions the host gives it
// (sandbox.cpp): seven that tell it there are no files, and one that says it
// ran out of memory. Each call runs in a fresh instance, so nothing one buffer
// does outlives it. A crash in the guest is RuntimeError, running out of
// memory (or past the guest's 4 GB) is MemoryError.
//
// What the guest can still do is answer wrong, so its reply is read as
// hostile (ReplyReader): each value checked as draco.cpp checked it, memory
// spent only on bytes that arrived, and any reply that isn't one is
// RuntimeError.
//
// A buffer is encoded sequentially so draco keeps the vertex order, and
// decoded once. A component is the type of an attribute's values: the first
// DRACO_GLTF_COMPONENTS are glTF accessors', in this order, all an encode
// takes, and a decode returns any draco stores. A kind is a DracoKind value
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if !defined(__wasm__)
#include <limits>
#include <stdexcept>
#include <utility>
#endif

namespace trimkit {

// whether `value` is in [0, bound)
constexpr bool indexes(std::int64_t value, std::uint64_t bound) {
    return value >= 0 && static_cast<std::uint64_t>(value) < bound;
}

enum class DracoComponent : std::uint8_t {
    INT8,
    UINT8,
    INT16,
    UINT16,
    INT32,
    UINT32,
    FLOAT32,
    INT64,
    UINT64,
    FLOAT64,
    BOOL
};
constexpr std::size_t DRACO_GLTF_COMPONENTS = 7;
constexpr std::size_t DRACO_COMPONENTS = 11;
// the bytes a value of each DracoComponent takes, in its order
constexpr std::size_t DRACO_COMPONENT_BYTES[DRACO_COMPONENTS] = {1, 1, 2, 2, 4, 4, 4, 8, 8, 8, 1};
constexpr std::size_t DRACO_KINDS = 5;  // POSITION, NORMAL, TEXCOORD, COLOR, GENERIC
// the most bits a float attribute is quantized onto: a step is then float32's
// own precision at the top of an extent. draco takes up to 30, which keeps
// nothing more and costs about what lossless does
constexpr std::int64_t DRACO_MOST_QUANTIZATION_BITS = 24;
// An encode's attribute, checked by the binding: a glTF component, 1 to 16
// components, and a kind below DRACO_KINDS
struct DracoAttributeInput {
    const void* data;  // `count` rows of `components` values, tightly packed
    DracoComponent component;
    std::size_t components;
    std::uint8_t kind;
};
struct DracoAttributeOutput {
    std::uint32_t unique_id = 0;       // the id the extension's `attributes` JSON names it by
    std::vector<std::uint8_t> values;  // one row of `components` a point, tightly packed; a BOOL is 0 or 1
    DracoComponent component = DracoComponent::UINT8;
    std::size_t components = 0;  // 1 to 255
};
// One buffer decoded: its triangles, 3 a face, and every attribute in the
// order the buffer holds them, or why it isn't a mesh (`refusal`)
struct DracoDecoded {
    std::string refusal;
    std::uint64_t points = 0;
    std::vector<std::int64_t> faces;
    std::vector<DracoAttributeOutput> attributes;
};
// An encode's attribute as the host lays it out in the guest's memory: where
// its values are, as an offset there, and what they are. Fixed widths, so it
// is the same on both sides
struct DracoGuestAttribute {
    std::uint32_t data;
    std::uint32_t component;   // a DracoComponent
    std::uint32_t components;  // 1 to 16
    std::uint32_t kind;        // below DRACO_KINDS
};

// each byte 0 or 1, which numpy reads as a bool
inline void draco_as_bools(std::vector<std::uint8_t>* values) {
    std::transform(values->begin(), values->end(), values->begin(),
                   [](std::uint8_t value) { return static_cast<std::uint8_t>(value != 0 ? 1 : 0); });
}

// whether two of `attributes` share an id: sorted, so a buffer declaring a
// million attributes costs no more than reading them
inline bool draco_ids_repeat(const std::vector<DracoAttributeOutput>& attributes) {
    std::vector<std::uint32_t> ids(attributes.size());
    std::transform(attributes.begin(), attributes.end(), ids.begin(),
                   [](const DracoAttributeOutput& a) { return a.unique_id; });
    std::sort(ids.begin(), ids.end());
    return std::adjacent_find(ids.begin(), ids.end()) != ids.end();
}

// What the guest does wrong on purpose (guest.cpp), each of which must end as
// an error in the host, never a crash, and leave the next call untouched: for
// the tests and check/verify/sandbox.cpp
enum class SandboxSelfTest : std::uint8_t {
    OUT_OF_BOUNDS = 1,  // a read past its memory
    UNREACHABLE,        // an abort
    DEEP,               // recursion past its call stack
    OUT_OF_MEMORY,      // a vector of 8 GB, more than 32 bits count
    REPLY_PAST_MEMORY,  // a reply that lies past its memory
    GROW_PAST_4GB,      // its memory grown to 4 GB, a page past the most it may have
    NEW_FAILS,          // operator new refused
};

// -- The reply ------------------------------------------------------------------
//
// Written by the guest into its own memory, little-endian (WebAssembly's): a
// u16, the length of why it refused, then that message, printable ASCII; or
// 0, then the answer

// how long a refusal's message may be, in bytes
constexpr std::size_t REPLY_MESSAGE_LIMIT = 512;

// The guest's end: measured first (`bytes` null), so the reply is allocated
// once, then written into `bytes`
struct ReplyWriter {
    std::vector<std::uint8_t>* bytes = nullptr;
    std::size_t size = 0;
    void write(const void* data, std::size_t count) {
        if (bytes != nullptr && count != 0) {
            const auto* from = static_cast<const std::uint8_t*>(data);
            bytes->insert(bytes->end(), from, from + count);
        }
        size += count;
    }
    template <typename T>
    void put(const T& value) {
        write(&value, sizeof(T));
    }
    // the reply's head: why it refused, never empty, cut to
    // REPLY_MESSAGE_LIMIT; or nothing, and the answer follows
    void refusal(const std::string& message) {
        const auto length = static_cast<std::uint16_t>(std::min(message.size(), REPLY_MESSAGE_LIMIT));
        put(length);
        write(message.data(), length);
    }
};

// Builds from draco.cpp: a buffer and what it decodes to, or why it isn't a
// mesh. draco.cpp is compiled into the guest, and natively only for the fuzzers

// `index_count` indices of `triangles` (3 a face) over `count` points, with
// `attributes` checked by the binding, encoded into `encoded`; `bits` negative
// for each kind's default quantization, else at most
// DRACO_MOST_QUANTIZATION_BITS. Returns why it can't be, or nothing
std::string draco_encode_mesh(const std::uint32_t* triangles, std::size_t index_count, std::size_t count,
                              const std::vector<DracoAttributeInput>& attributes, std::int64_t bits,
                              std::vector<char>* encoded);
// Refuses (`refusal`) a buffer that isn't a mesh: one draco can't decode,
// whose faces or attributes name values it doesn't hold, with two attributes
// of one id, or one that isn't tightly packed
void draco_decode_mesh(const std::uint8_t* buffer, std::size_t size, DracoDecoded* decoded);
// What a decode replies: the points and faces as u64s, the attributes as a
// u32, each attribute's id (u32), component and component count (u8s), the
// faces' int64s, then each attribute's values. Every length follows from
// those, so none is sent
void draco_write_reply(ReplyWriter* reply, const DracoDecoded& decoded);

#if !defined(__wasm__)

// -- The host's end -------------------------------------------------------------

// A reply in the guest's memory, read a value at a time, any that isn't one
// RuntimeError
struct ReplyReader {
    const char* library = nullptr;
    const std::uint8_t* data = nullptr;
    std::uint64_t size = 0;
    std::uint64_t at = 0;
    [[noreturn]] void malformed(const char* why) const { throw std::runtime_error(std::string(library) + why); }
    void read(void* into, std::uint64_t count) {
        if (count > size - at) {
            malformed("'s reply ends before its items do");
        }
        if (count != 0) {
            std::memcpy(into, data + at, static_cast<std::size_t>(count));
        }
        at += count;
    }
    template <typename T>
    T take() {
        T value{};
        read(&value, sizeof(T));
        return value;
    }
    // `count` values, no more than the reply has left: never sized by a
    // count alone
    template <typename T>
    void values(std::uint64_t count, std::vector<T>* into) {
        if (count > (size - at) / sizeof(T)) {
            malformed("'s reply ends before its items do");
        }
        into->resize(static_cast<std::size_t>(count));
        read(into->data(), count * sizeof(T));
    }
    // why the library refused, every byte that isn't printable ASCII a '?';
    // empty when an answer follows
    std::string refusal() {
        const auto length = take<std::uint16_t>();
        if (length > REPLY_MESSAGE_LIMIT) {
            malformed("'s reply names a message longer than any it sends");
        }
        std::string message(length, '\0');
        read(message.data(), length);
        std::transform(message.begin(), message.end(), message.begin(),
                       [](char c) { return c >= ' ' && c <= '~' ? c : '?'; });
        return message;
    }
};

// what draco_write_reply sent, each count and length checked as
// draco_decode_mesh checks it, in 64 bits
inline void read_draco_reply(ReplyReader* reply, DracoDecoded* decoded) {
    *decoded = DracoDecoded{};
    decoded->refusal = reply->refusal();
    if (!decoded->refusal.empty()) {
        return;
    }
    const auto points = reply->take<std::uint64_t>();
    const auto face_count = reply->take<std::uint64_t>();
    const auto count = reply->take<std::uint32_t>();
    if (points > std::numeric_limits<std::uint32_t>::max() || face_count > std::numeric_limits<std::uint32_t>::max()) {
        reply->malformed("'s reply names more points or faces than draco holds");
    }
    decoded->points = points;
    // each attribute's header is 6 bytes of the reply, so `count` is bounded
    // by what arrived
    for (std::uint32_t w = 0; w < count; w++) {
        DracoAttributeOutput out;
        out.unique_id = reply->take<std::uint32_t>();
        const auto component = reply->take<std::uint8_t>();
        out.components = reply->take<std::uint8_t>();
        if (component >= DRACO_COMPONENTS || out.components == 0) {
            reply->malformed("'s reply names an attribute of no type or no components");
        }
        out.component = static_cast<DracoComponent>(component);
        decoded->attributes.push_back(std::move(out));
    }
    if (draco_ids_repeat(decoded->attributes)) {
        reply->malformed("'s reply names two attributes of one id");
    }
    reply->values(3 * face_count, &decoded->faces);
    if (!std::all_of(decoded->faces.begin(), decoded->faces.end(),
                     [&](std::int64_t index) { return indexes(index, points); })) {
        reply->malformed("'s reply has a face naming a point it doesn't have");
    }
    for (DracoAttributeOutput& out : decoded->attributes) {
        // at most 2**32 points of 255 values of 8 bytes: far inside 64 bits
        reply->values(points * out.components * DRACO_COMPONENT_BYTES[static_cast<std::size_t>(out.component)],
                      &out.values);
        if (out.component == DracoComponent::BOOL) {
            draco_as_bools(&out.values);
        }
    }
}

// The host's calls (sandbox.cpp), each in a fresh instance: a decode, refused
// in `decoded.refusal`; an encode of attributes the binding checked, refused
// in `refusal`; and a failure on purpose
void sandbox_draco_decode(const std::uint8_t* buffer, std::size_t size, DracoDecoded* decoded);
void sandbox_draco_encode(const std::vector<std::uint32_t>& triangles, std::size_t count,
                          const std::vector<DracoAttributeInput>& attributes, std::int64_t bits,
                          std::vector<char>* encoded, std::string* refusal);
void sandbox_selftest(SandboxSelfTest kind);

#endif

}  // namespace trimkit
