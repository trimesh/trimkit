// draco.hpp: glTF's KHR_draco_mesh_compression, sandboxed (sandbox.hpp).
// draco.cpp is draco's side, inside the guest; sandbox.cpp runs it for the
// host's calls below, which trimkit.cpp binds.
//
// A glTF draco buffer, encoded sequentially so draco keeps the vertex order,
// and decoded once. A component is the type of an attribute's values: the
// first DRACO_GLTF_COMPONENTS are glTF accessors', in this order, all an
// encode takes, and a decode returns any draco stores. A kind is a DracoKind
// value
#pragma once

#include "sandbox.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#if !defined(__wasm__)
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#endif

namespace trimkit {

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
struct DracoAttributeInput {
    const void* data;  // `count` rows of `components` values, tightly packed
    DracoComponent component;
    std::size_t components;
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
    std::int32_t kind;         // a DracoKind
};

// -- draco.cpp: draco itself, in the guest, and natively for the fuzzers ------

// `index_count` indices of `triangles` (3 a face) over `count` points with
// `attributes` of `kinds`, encoded into `encoded`; `bits` negative for each
// kind's default quantization. Returns why it can't be, or nothing
std::string draco_encode_mesh(const std::uint32_t* triangles, std::size_t index_count, std::size_t count,
                              const std::vector<DracoAttributeInput>& attributes,
                              const std::vector<std::int64_t>& kinds, std::int64_t bits, std::vector<char>* encoded);
// Refuses (`refusal`) a buffer that isn't a mesh: one draco can't decode,
// whose faces or attributes name values it doesn't hold, with two attributes
// of one id, or one that isn't tightly packed
void draco_decode_mesh(const std::uint8_t* buffer, std::size_t size, DracoDecoded* decoded);
// What a decode sends. DECODED: the points and faces, each attribute's id,
// component and component count, the faces' int64s, then each attribute's
// values. Every length follows from those, so none is sent. REFUSED: why
void draco_write_reply(const ReplySink& sink, const DracoDecoded& decoded);

#if !defined(__wasm__)

// -- The host's end -----------------------------------------------------------

// what draco_write_reply sent, each count and length checked as
// draco_decode_mesh checks it, in 64 bits
inline void read_draco_reply(const ReplySource& source, DracoDecoded* decoded) {
    *decoded = DracoDecoded{};
    if (read_reply_refusal(source, ReplyStatus::DECODED, &decoded->refusal)) {
        return;
    }
    const auto points = source.take<std::uint64_t>();
    const auto face_count = source.take<std::uint64_t>();
    const auto count = source.take<std::uint32_t>();
    if (points > std::numeric_limits<std::uint32_t>::max() || face_count > std::numeric_limits<std::uint32_t>::max() ||
        count > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("a draco reply names more points, faces or attributes than draco holds");
    }
    decoded->points = points;
    std::vector<std::uint64_t> sizes;
    for (std::uint32_t w = 0; w < count; w++) {
        DracoAttributeOutput out;
        out.unique_id = source.take<std::uint32_t>();
        const auto component = source.take<std::uint8_t>();
        out.components = source.take<std::uint8_t>();
        if (component >= DRACO_COMPONENTS || out.components == 0) {
            throw std::invalid_argument("a draco reply names an attribute of no type or no components");
        }
        if (std::any_of(decoded->attributes.begin(), decoded->attributes.end(),
                        [&](const DracoAttributeOutput& before) { return before.unique_id == out.unique_id; })) {
            throw std::invalid_argument("a draco reply names two attributes of one id");
        }
        out.component = static_cast<DracoComponent>(component);
        // at most 2**32 points of 255 values of 8 bytes: far inside 64 bits
        sizes.push_back(points * out.components * DRACO_COMPONENT_BYTES[component]);
        decoded->attributes.push_back(std::move(out));
    }
    read_reply_values(source, 3 * face_count, &decoded->faces);
    if (!std::all_of(decoded->faces.begin(), decoded->faces.end(),
                     [&](std::int64_t index) { return indexes(index, points); })) {
        throw std::invalid_argument("a draco reply has a face naming a point it doesn't have");
    }
    for (std::size_t w = 0; w < decoded->attributes.size(); w++) {
        DracoAttributeOutput& out = decoded->attributes[w];
        read_reply_values(source, sizes[w], &out.values);
        // a bool is one byte that numpy reads as 0 or 1
        if (out.component == DracoComponent::BOOL) {
            std::transform(out.values.begin(), out.values.end(), out.values.begin(),
                           [](std::uint8_t value) { return static_cast<std::uint8_t>(value != 0 ? 1 : 0); });
        }
    }
}

// The host's calls (sandbox.cpp), each buffer in a fresh instance: a decode,
// refused in `decoded.refusal`, and an encode, refused in `refusal`
void sandbox_draco_decode(const std::uint8_t* buffer, std::size_t size, DracoDecoded* decoded);
void sandbox_draco_encode(const std::vector<std::uint32_t>& triangles, std::size_t count,
                          const std::vector<DracoAttributeInput>& attributes, const std::vector<std::int64_t>& kinds,
                          std::int64_t bits, std::vector<char>* encoded, std::string* refusal);

#endif

}  // namespace trimkit
