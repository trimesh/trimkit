// zeux/meshoptimizer: quadric edge-collapse simplification, and glTF's
// EXT_meshopt_compression with its codecs and filters. Python-free
// (trimkit.hpp).
//
// meshoptimizer reads float32 positions and uint32 indices, so the input is
// converted first (see `float32_positions`). Its simplifier only removes
// vertices and never moves them, so each output vertex is the caller's exact
// float64 value, with any per-vertex attribute carried over by the same
// index. It keeps no global state, so concurrent calls are safe; it has no
// progress callback, so a call can't be interrupted (a million faces take ~1 s).

#include "trimkit.hpp"

#include <meshoptimizer.h>

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

void trimkit::simplify_mesh(const double* vertices, std::size_t vertex_count, const std::vector<std::uint32_t>& indices,
                            std::int64_t face_count, double maximum_error, bool lock_border,
                            std::vector<double>* output_vertices, std::vector<std::int64_t>* output_faces,
                            std::vector<std::int64_t>* vertex_sources) {
    if (face_count < 0) {
        refuse("face_count must be at least 0");
    }
    if (!(maximum_error >= 0.0)) {
        refuse("maximum_error must be at least 0");
    }
    double scale = 1.0;
    const std::vector<float> positions = float32_positions(vertices, vertex_count, &scale);
    // never more than the input, clamped before multiplying so it can't overflow
    const std::size_t target = 3 * std::min(at_most(face_count), indices.size() / 3);
    // in the scaled units meshoptimizer sees, exactly, as the scale is a power of two
    const double scaled_error = maximum_error * scale;
    const float target_error = scaled_error < static_cast<double>(FLT_MAX) ? static_cast<float>(scaled_error) : FLT_MAX;
    // absolute error, so `maximum_error` is a length rather than a fraction
    // of the extent; RegularizeLight measured as removing 90-95% of slivers
    // and every inverted face for the same error and time
    unsigned int options = meshopt_SimplifyErrorAbsolute | meshopt_SimplifyRegularizeLight;
    if (lock_border) {
        options |= meshopt_SimplifyLockBorder;
    }
    // the destination must hold the whole input, whatever the target
    std::vector<std::uint32_t> kept(indices.size());
    std::size_t kept_count = 0;
    if (!indices.empty()) {
        kept_count = meshopt_simplify(kept.data(), indices.data(), indices.size(), positions.data(), vertex_count,
                                      3 * sizeof(float), target, target_error, options, nullptr);
    }
    kept.resize(kept_count);
    // the vertices the kept triangles use, renumbered in order of first use,
    // so the output is compact and the same for the same input
    std::vector<std::int64_t> renumbered(vertex_count, -1);
    output_faces->resize(kept.size());
    for (std::size_t i = 0; i < kept.size(); i++) {
        const std::uint32_t source = kept[i];
        if (renumbered[source] < 0) {
            renumbered[source] = static_cast<std::int64_t>(vertex_sources->size());
            vertex_sources->push_back(source);
        }
        (*output_faces)[i] = renumbered[source];
    }
    // it only removes vertices, so each output vertex is exactly its source
    output_vertices->resize(3 * vertex_sources->size());
    for (std::size_t i = 0; i < vertex_sources->size(); i++) {
        std::copy_n(vertices + (3 * (*vertex_sources)[i]), 3, output_vertices->data() + (3 * i));
    }
}

// -- EXT_meshopt_compression ----------------------------------------------------
//
// Each bufferView is one call of meshoptimizer's decoder for its mode, then
// its filter's in place. Its layout was checked first (meshopt_layout_refusal,
// below): the decoders read only the buffer they are handed, and were
// written for untrusted files, but check none of the layout themselves

const char* trimkit::meshopt_layout_refusal(const MeshoptLayout& layout) noexcept {
    if (!indexes(layout.mode, MESHOPT_MODES)) {
        return "its mode is not a MeshoptMode";
    }
    if (!indexes(layout.filter, MESHOPT_FILTERS)) {
        return "its filter is not a MeshoptFilter";
    }
    if (layout.count < 0) {
        return "its count must be at least 0";
    }
    const auto mode = static_cast<MeshoptMode>(layout.mode);
    const auto filter = static_cast<MeshoptFilter>(layout.filter);
    const std::int64_t stride = layout.stride;
    switch (mode) {
        case MeshoptMode::ATTRIBUTES:
            if (stride < 4 || stride > 256 || stride % 4 != 0) {
                return "ATTRIBUTES needs a byteStride that is a multiple of 4, from 4 to 256";
            }
            break;
        case MeshoptMode::TRIANGLES:
            if (layout.count % 3 != 0) {
                return "TRIANGLES needs a count that is a multiple of 3";
            }
            [[fallthrough]];
        case MeshoptMode::INDICES:
            if (stride != 2 && stride != 4) {
                return "TRIANGLES and INDICES need a byteStride of 2 or 4";
            }
            break;
    }
    if (filter != MeshoptFilter::NONE && mode != MeshoptMode::ATTRIBUTES) {
        return "only ATTRIBUTES can have a filter";
    }
    switch (filter) {
        case MeshoptFilter::NONE:
        case MeshoptFilter::EXPONENTIAL:  // any multiple of 4, as ATTRIBUTES is
            break;
        case MeshoptFilter::OCTAHEDRAL:
            if (stride != 4 && stride != 8) {
                return "OCTAHEDRAL needs a byteStride of 4 or 8";
            }
            break;
        case MeshoptFilter::QUATERNION:
            if (stride != 8) {
                return "QUATERNION needs a byteStride of 8";
            }
            break;
        case MeshoptFilter::COLOR:
            if (stride != 4 && stride != 8) {
                return "COLOR needs a byteStride of 4 or 8";
            }
            break;
    }
    // compared before multiplying, so it can't wrap (a 32-bit size_t too), and
    // within what a vector may hold, so a view too large is MemoryError
    if (static_cast<std::uint64_t>(layout.count) >
        static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) / static_cast<std::uint64_t>(stride)) {
        return "its count * byteStride bytes are more than any memory holds";
    }
    return nullptr;
}

const char* trimkit::meshopt_decode_view(const std::uint8_t* buffer, std::size_t size, const MeshoptLayout& layout,
                                         std::uint8_t* view) noexcept {
    const auto count = static_cast<std::size_t>(layout.count);
    const auto stride = static_cast<std::size_t>(layout.stride);
    int failed = 0;
    switch (static_cast<MeshoptMode>(layout.mode)) {
        case MeshoptMode::ATTRIBUTES:
            failed = meshopt_decodeVertexBuffer(view, count, stride, buffer, size);
            break;
        case MeshoptMode::TRIANGLES:
            failed = meshopt_decodeIndexBuffer(view, count, stride, buffer, size);
            break;
        case MeshoptMode::INDICES:
            failed = meshopt_decodeIndexSequence(view, count, stride, buffer, size);
            break;
    }
    // what each decoder's codes mean (meshoptimizer.h)
    if (failed == -1) {
        return "its bytes are not a meshopt stream of its mode, or of a version this decoder reads";
    }
    if (failed == -2) {
        return "its bytes end before the stream does";
    }
    if (failed != 0) {
        return "its bytes are not a meshopt stream: data is left after it";
    }
    switch (static_cast<MeshoptFilter>(layout.filter)) {
        case MeshoptFilter::NONE:
            break;
        case MeshoptFilter::OCTAHEDRAL:
            meshopt_decodeFilterOct(view, count, stride);
            break;
        case MeshoptFilter::QUATERNION:
            meshopt_decodeFilterQuat(view, count, stride);
            break;
        case MeshoptFilter::EXPONENTIAL:
            meshopt_decodeFilterExp(view, count, stride);
            break;
        case MeshoptFilter::COLOR:
            meshopt_decodeFilterColor(view, count, stride);
            break;
    }
    return nullptr;
}

const char* trimkit::meshopt_encode_view(const std::uint8_t* view, const MeshoptLayout& layout,
                                         std::vector<std::uint8_t>* encoded) {
    const auto count = static_cast<std::size_t>(layout.count);
    const auto stride = static_cast<std::size_t>(layout.stride);
    const auto mode = static_cast<MeshoptMode>(layout.mode);
    if (mode == MeshoptMode::ATTRIBUTES) {
        encoded->resize(meshopt_encodeVertexBufferBound(count, stride));
        // the level is ignored at version 0, and the version is passed here,
        // never set with meshopt_encodeVertexVersion, a global two calls would race on
        encoded->resize(meshopt_encodeVertexBufferLevel(encoded->data(), encoded->size(), view, count, stride, 2, 0));
        // 0 only past the bound it gave: a bug of meshoptimizer's
        if (encoded->empty()) {
            throw std::runtime_error("meshoptimizer's encoder wrote past its own bound");
        }
        return nullptr;
    }
    // the index encoders take uint32, and a view of bytes is only 1-aligned
    std::vector<std::uint32_t> indices(count);
    std::uint32_t largest = 0;
    for (std::size_t i = 0; i < count; i++) {
        std::uint32_t index = 0;
        if (stride == 2) {
            std::uint16_t narrow = 0;
            std::memcpy(&narrow, view + (2 * i), 2);
            index = narrow;
        } else {
            std::memcpy(&index, view + (4 * i), 4);
        }
        indices[i] = index;
        largest = std::max(largest, index);
    }
    // the bound only grows with the vertex count, so one past the largest
    // index, as many as a size_t counts, is always enough
    const std::size_t vertices = static_cast<std::size_t>(
        std::min<std::uint64_t>(count == 0 ? 0 : std::uint64_t{largest} + 1, std::numeric_limits<std::size_t>::max()));
    if (mode == MeshoptMode::TRIANGLES) {
        // after a (0, 1, 2) that isn't the first triangle, the encoder's empty
        // slots match this index and the decoder's don't: it decodes as another
        // vertex. glTF doesn't allow it, so it is refused wherever it is
        if (largest == std::numeric_limits<std::uint32_t>::max()) {
            return "TRIANGLES with an index of 2**32 - 1, which glTF doesn't allow, can't be encoded: meshopt's "
                   "codec may lose it";
        }
        encoded->resize(meshopt_encodeIndexBufferBound(count, vertices));
        encoded->resize(meshopt_encodeIndexBuffer(encoded->data(), encoded->size(), indices.data(), count));
    } else {
        encoded->resize(meshopt_encodeIndexSequenceBound(count, vertices));
        encoded->resize(meshopt_encodeIndexSequence(encoded->data(), encoded->size(), indices.data(), count));
        // the sequence codec zigzags each index's 32-bit difference from a
        // baseline into 32 bits with a flag: a jump of 2**30 or more either
        // way loses its top bit, and it says nothing, so it is read back
        std::vector<std::uint32_t> back(count);
        if (meshopt_decodeIndexSequence(back.data(), count, 4, encoded->data(), encoded->size()) != 0 ||
            back != indices) {
            encoded->clear();
            return "INDICES with a jump of 2**30 or more, as 32-bit differences, can't be encoded: meshopt's "
                   "codec loses its top bit";
        }
    }
    // every encoder writes at least its header, and 0 only past its bound
    if (encoded->empty()) {
        throw std::runtime_error("meshoptimizer's encoder wrote past its own bound");
    }
    return nullptr;
}
