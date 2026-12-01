// draco.cpp: glTF `KHR_draco_mesh_compression` with google/draco, inside the
// sandbox's guest (draco.hpp; its entry points are guest.cpp's), never in the
// module, and natively only for the fuzzers. Built without exceptions, so it
// refuses by saying why, never by throwing.
//
// Both directions speak the extension's own vocabulary: attributes are passed
// in order with a kind for each, and identified in the buffer by the draco
// unique id stored in the extension JSON. An encode takes only glTF accessor
// component types; a decode returns every attribute in whatever type draco
// stored.
//
// Decoding has no size limit but the guest's: draco sizes its allocations
// from counts the buffer declares, and a valid buffer of a few bytes can
// really decode to millions of points (rANS codes a near-certain symbol in
// almost no bits). What doesn't fit is the guest's out-of-memory, which the
// host raises as MemoryError (sandbox.cpp).

#include "draco.hpp"

#include <draco/compression/decode.h>
#include <draco/compression/config/encoder_options.h>
#include <draco/compression/mesh/mesh_sequential_encoder.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

// draco's data type for each DracoComponent, in its order: every type it
// stores, the glTF ones first
constexpr draco::DataType DATA_TYPES[] = {draco::DT_INT8,   draco::DT_UINT8,   draco::DT_INT16,   draco::DT_UINT16,
                                          draco::DT_INT32,  draco::DT_UINT32,  draco::DT_FLOAT32, draco::DT_INT64,
                                          draco::DT_UINT64, draco::DT_FLOAT64, draco::DT_BOOL};
static_assert(std::size(DATA_TYPES) == trimkit::DRACO_COMPONENTS);
static_assert(DATA_TYPES[trimkit::DRACO_GLTF_COMPONENTS - 1] == draco::DT_FLOAT32, "the glTF types come first");

// draco's attribute type for each kind, in DracoKind's order
constexpr draco::GeometryAttribute::Type KIND_TYPES[] = {
    draco::GeometryAttribute::POSITION, draco::GeometryAttribute::NORMAL, draco::GeometryAttribute::TEX_COORD,
    draco::GeometryAttribute::COLOR, draco::GeometryAttribute::GENERIC};
static_assert(std::size(KIND_TYPES) == trimkit::DRACO_KINDS);

// how hard draco tries, which trades export time for size and is not lossy
constexpr int COMPRESSION_LEVEL = 6;

// bits float attributes are quantized onto by default, what blender emits: a position
// moves at most half a step, i.e. `extents.max() * 2**-15`
int quantization_bits(draco::GeometryAttribute::Type type) {
    switch (type) {
        case draco::GeometryAttribute::POSITION:
            return 14;
        case draco::GeometryAttribute::NORMAL:
            return 10;
        case draco::GeometryAttribute::TEX_COORD:
            return 12;
        case draco::GeometryAttribute::COLOR:
            return 10;
        default:
            return 0;
    }
}

// draco wraps each integer attribute's values within their range, in int32:
// for a range past this its encoder ignores that it failed, and writes a buffer
// its own decoder refuses
constexpr std::int64_t MOST_INTEGER_RANGE = std::numeric_limits<std::int32_t>::max() - 1;

template <typename T>
bool range_fits(const void* data, std::size_t size) {
    const auto* values = static_cast<const T*>(data);
    const auto [lowest, highest] = std::minmax_element(values, values + size);
    return std::int64_t{*highest} - std::int64_t{*lowest} <= MOST_INTEGER_RANGE;
}

// Whether draco can quantize these float32 values to `bits`: it divides
// 2**bits - 1 by their widest range, in float, and a range too narrow to
// divide by (a few denormals wide) makes that infinite, every value then a
// quantized int32 out of range that its own decoder refuses. Such an
// attribute is stored losslessly, which keeps every promise quantizing does
bool quantizable(const void* data, std::size_t count, std::size_t components, int bits) {
    const auto* values = static_cast<const float*>(data);
    float range = 0.f;
    for (std::size_t c = 0; c < components && count > 0; c++) {
        float lowest = values[c];
        float highest = values[c];
        for (std::size_t i = 1; i < count; i++) {
            lowest = std::min(lowest, values[(i * components) + c]);
            highest = std::max(highest, values[(i * components) + c]);
        }
        range = std::max(range, highest - lowest);
    }
    return range == 0.f || std::isfinite(static_cast<float>((1 << bits) - 1) / range);
}

}  // namespace

std::string trimkit::draco_encode_mesh(const std::uint32_t* triangles, std::size_t index_count, std::size_t count,
                                       const std::vector<DracoAttributeInput>& attributes, std::int64_t bits,
                                       std::vector<char>* encoded) {
    encoded->clear();
    const std::size_t face_count = index_count / 3;
    draco::Mesh mesh;
    mesh.set_num_points(static_cast<std::uint32_t>(count));
    mesh.SetNumFaces(face_count);
    for (std::size_t i = 0; i < face_count; i++) {
        const draco::Mesh::Face face{draco::PointIndex(triangles[3 * i]), draco::PointIndex(triangles[(3 * i) + 1]),
                                     draco::PointIndex(triangles[(3 * i) + 2])};
        mesh.SetFace(draco::FaceIndex(static_cast<std::uint32_t>(i)), face);
    }
    // one value per point in point order, so draco keeps our vertex order
    draco::EncoderOptions options = draco::EncoderOptions::CreateDefaultOptions();
    for (std::size_t i = 0; i < attributes.size(); i++) {
        const DracoAttributeInput& a = attributes[i];
        const draco::DataType type = DATA_TYPES[static_cast<std::size_t>(a.component)];
        const draco::GeometryAttribute::Type kind = KIND_TYPES[a.kind];
        const std::size_t values = count * a.components;
        if ((type == draco::DT_INT32 && !range_fits<std::int32_t>(a.data, values)) ||
            (type == draco::DT_UINT32 && !range_fits<std::uint32_t>(a.data, values))) {
            return "draco failed to encode: attributes[" + std::to_string(i) +
                   "] has a range of integers over 2**31 - 2";
        }
        const auto stride = static_cast<std::int64_t>(
            a.components * trimkit::DRACO_COMPONENT_BYTES[static_cast<std::size_t>(a.component)]);
        draco::GeometryAttribute g;
        g.Init(kind, nullptr, static_cast<std::uint8_t>(a.components), type,
               type != draco::DT_FLOAT32 && kind != draco::GeometryAttribute::GENERIC, stride, 0);
        const int id = mesh.AddAttribute(g, true, static_cast<std::uint32_t>(count));
        // the contract callers rely on: draco attribute i is attributes[i]
        if (id < 0 || mesh.attribute(id)->unique_id() != i) {
            return "draco failed to encode: could not add attribute " + std::to_string(i);
        }
        mesh.attribute(id)->buffer()->Update(a.data, stride * static_cast<std::int64_t>(count));
        const int quantized = bits >= 0 ? static_cast<int>(bits) : quantization_bits(kind);
        if (type == draco::DT_FLOAT32 && quantized > 0 && quantizable(a.data, count, a.components, quantized)) {
            options.SetAttributeInt(id, "quantization_bits", quantized);
        }
    }
    options.SetSpeed(10 - COMPRESSION_LEVEL, 10 - COMPRESSION_LEVEL);
    // sequential, which keeps vertex order (edgebreaker reorders them), and
    // the one mesh encoder linked: its edgebreaker decoder stays
    draco::MeshSequentialEncoder encoder;
    encoder.SetMesh(mesh);
    draco::EncoderBuffer buffer;
    const draco::Status status = encoder.Encode(options, &buffer);
    if (!status.ok()) {
        return "draco failed to encode: " + status.error_msg_string();
    }
    // taken, not copied: an encoding is about as large as its mesh
    encoded->swap(*buffer.buffer());
    return "";
}

void trimkit::draco_decode_mesh(const std::uint8_t* buffer, std::size_t size, DracoDecoded* decoded) {
    *decoded = DracoDecoded{};
    draco::DecoderBuffer input;
    input.Init(reinterpret_cast<const char*>(buffer), size);  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
    draco::Decoder decoder;
    draco::StatusOr<std::unique_ptr<draco::Mesh>> read = decoder.DecodeMeshFromBuffer(&input);
    if (!read.ok()) {
        decoded->refusal = "draco failed to decode: " + read.status().error_msg_string();
        return;
    }
    const std::unique_ptr<draco::Mesh> mesh = std::move(read).value();
    // a face naming a point the mesh doesn't have, or a point naming a value
    // its attribute doesn't hold: a buffer draco decoded but that isn't a mesh
    bool malformed = false;
    const std::size_t points = mesh->num_points();
    decoded->points = points;
    decoded->faces.resize(3 * std::size_t{mesh->num_faces()});
    for (std::uint32_t i = 0; i < mesh->num_faces(); i++) {
        const auto& face = mesh->face(draco::FaceIndex(i));
        for (std::size_t j = 0; j < 3; j++) {
            decoded->faces[(3 * std::size_t{i}) + j] = face[j].value();
            malformed = malformed || face[j].value() >= points;
        }
    }
    const auto count = static_cast<std::size_t>(std::max(mesh->num_attributes(), 0));
    decoded->attributes.resize(count);
    // one copy when each point has its own value, else gather: either way no
    // value is read that the attribute doesn't hold
    for (std::size_t w = 0; w < count && !malformed; w++) {
        const draco::PointAttribute* a = mesh->attribute(static_cast<std::int32_t>(w));
        if (a == nullptr) {
            malformed = true;
            break;
        }
        // the values the attribute holds, and no more than its bytes do, the
        // buffer's stride and offset compared before they are narrowed
        const std::uint64_t bytes = a->buffer() == nullptr ? 0 : a->buffer()->data_size();
        const std::int64_t stride_given = a->byte_stride();
        const std::int64_t offset_given = a->byte_offset();
        if (!indexes(stride_given, bytes + 1) || stride_given == 0 || !indexes(offset_given, bytes + 1) ||
            std::uint64_t{points} * static_cast<std::uint64_t>(stride_given) >
                std::numeric_limits<std::size_t>::max()) {
            malformed = malformed || points > 0;
            continue;
        }
        const auto stride = static_cast<std::size_t>(stride_given);
        const auto offset = static_cast<std::size_t>(offset_given);
        // at most a->size(), so it fits a size_t
        const auto held = static_cast<std::size_t>(std::min<std::uint64_t>(a->size(), (bytes - offset) / stride));
        std::vector<std::uint8_t>& values = decoded->attributes[w].values;
        values.resize(points * stride);
        if (a->is_mapping_identity()) {
            malformed = malformed || held < points;
            std::copy_n(a->GetAddress(draco::AttributeValueIndex(0)), std::min(held, points) * stride, values.data());
            continue;
        }
        for (std::uint32_t p = 0; p < points; p++) {
            const draco::AttributeValueIndex at = a->mapped_index(draco::PointIndex(p));
            if (at.value() >= held) {
                malformed = true;
                break;
            }
            std::copy_n(a->GetAddress(at), stride, values.data() + (p * stride));
        }
    }
    if (malformed) {
        decoded->refusal = "draco failed to decode: the buffer's faces or attributes name values it doesn't hold";
        return;
    }
    for (std::size_t w = 0; w < count; w++) {
        const draco::PointAttribute* a = mesh->attribute(static_cast<std::int32_t>(w));
        DracoAttributeOutput& out = decoded->attributes[w];
        out.unique_id = a->unique_id();
        const draco::DataType* type = std::find(std::begin(DATA_TYPES), std::end(DATA_TYPES), a->data_type());
        if (type == std::end(DATA_TYPES)) {
            decoded->refusal = "draco attribute " + std::to_string(out.unique_id) + " has no type draco names";
            return;
        }
        out.component = static_cast<DracoComponent>(type - std::begin(DATA_TYPES));
        out.components = a->num_components();
        // the output is viewed as (points, c) of the type: only a tightly
        // packed attribute has exactly that many bytes, so refuse any other
        if (out.components == 0 ||
            out.values.size() !=
                points * out.components * DRACO_COMPONENT_BYTES[static_cast<std::size_t>(out.component)]) {
            decoded->refusal = "draco attribute " + std::to_string(out.unique_id) + " is not tightly packed";
            return;
        }
        // a bool is one byte that numpy reads as 0 or 1, and these are the buffer's
        if (out.component == DracoComponent::BOOL) {
            draco_as_bools(&out.values);
        }
    }
    if (draco_ids_repeat(decoded->attributes)) {
        decoded->refusal = "the buffer has two draco attributes of one id";
    }
}

// -- The reply: what the guest sends the host (draco.hpp) ---------------------

void trimkit::draco_write_reply(ReplyWriter* reply, const DracoDecoded& decoded) {
    if (!decoded.refusal.empty()) {
        reply->refusal(decoded.refusal);
        return;
    }
    reply->put(std::uint16_t{0});
    reply->put(std::uint64_t{decoded.points});
    reply->put(std::uint64_t{decoded.faces.size() / 3});
    reply->put(static_cast<std::uint32_t>(decoded.attributes.size()));
    for (const DracoAttributeOutput& a : decoded.attributes) {
        reply->put(a.unique_id);
        reply->put(static_cast<std::uint8_t>(a.component));
        reply->put(static_cast<std::uint8_t>(a.components));
    }
    reply->write(decoded.faces.data(), decoded.faces.size() * sizeof(std::int64_t));
    for (const DracoAttributeOutput& a : decoded.attributes) {
        reply->write(a.values.data(), a.values.size());
    }
}
