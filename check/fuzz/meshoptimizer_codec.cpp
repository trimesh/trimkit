// Properties of glTF's EXT_meshopt_compression as src/meshoptimizer.cpp runs
// it, for `trimkit.exchange.meshopt_decode` and `meshopt_encode`:
//   - a layout is refused exactly when the extension's rules, restated here,
//     refuse it, and an accepted one's bytes, any bytes, decode or are refused
//     writing nothing past the view (ASan sees any other write)
//   - what is encoded decodes back: attributes and indices exactly, at vertex
//     codec version 0 (ours) and 1 (upstream's own encoder), triangles each
//     the same up to which vertex starts it, in the same order; INDICES under
//     2**29 are never refused, and TRIANGLES exactly when an index is 2**32 - 1
// What each filter decodes to is check/tests/test_meshoptimizer.py's, exactly
#include "../../src/trimkit.hpp"

#include <meshoptimizer.h>

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using trimkit::MeshoptLayout;
using trimkit::MeshoptMode;

// an int64 from `lowest` to `highest`, drawn as an unsigned offset: libFuzzer's
// own arithmetic for a range below zero wraps, which UBSan reports
std::int64_t in_range(FuzzedDataProvider& input, std::int64_t lowest, std::int64_t highest) {
    const auto span = static_cast<std::uint64_t>(highest - lowest);
    return lowest + static_cast<std::int64_t>(input.ConsumeIntegralInRange<std::uint64_t>(0, span));
}

// the extension's rules, written out again from its README
bool layout_allowed(const MeshoptLayout& layout) {
    if (layout.mode < 0 || layout.mode > 2 || layout.filter < 0 || layout.filter > 4 || layout.count < 0) {
        return false;
    }
    const std::int64_t s = layout.stride;
    const bool attributes = layout.mode == 0;
    if (attributes ? (s < 4 || s > 256 || s % 4 != 0) : (s != 2 && s != 4)) {
        return false;
    }
    if (layout.mode == 1 && layout.count % 3 != 0) {
        return false;
    }
    switch (layout.filter) {
        case 0:
            return true;
        case 1:
            return attributes && (s == 4 || s == 8);
        case 2:
            return attributes && s == 8;
        case 3:
            return attributes;
        default:
            return attributes && (s == 4 || s == 8);
    }
}

// `bytes` decoded as `layout`, into a view of exactly its size, or why not
std::vector<std::uint8_t> decoded(const std::vector<std::uint8_t>& bytes, const MeshoptLayout& layout,
                                  const char** refusal) {
    std::vector<std::uint8_t> view(static_cast<std::size_t>(layout.count * layout.stride));
    *refusal = trimkit::meshopt_decode_view(bytes.data(), bytes.size(), layout, view.data());
    return view;
}

void round_trip_codecs(FuzzedDataProvider& input) {
    const auto mode = static_cast<MeshoptMode>(input.ConsumeIntegralInRange<int>(0, 2));
    const std::size_t stride = mode == MeshoptMode::ATTRIBUTES ? 4 * input.ConsumeIntegralInRange<std::size_t>(1, 64)
                                                               : 2 * input.ConsumeIntegralInRange<std::size_t>(1, 2);
    std::size_t count = input.ConsumeIntegralInRange<std::size_t>(0, 600);
    count -= mode == MeshoptMode::TRIANGLES ? count % 3 : 0;
    std::vector<std::uint8_t> rows(count * stride);
    // smooth, as real attributes are, or anything
    const bool smooth = input.ConsumeBool();
    for (std::size_t i = 0; i < rows.size(); i++) {
        rows[i] = smooth && i >= stride ? static_cast<std::uint8_t>(rows[i - stride] + in_range(input, -2, 2))
                                        : input.ConsumeIntegral<std::uint8_t>();
    }
    // indices under 2**29, well inside the sequence codec's limit, which must
    // never be refused; or any, which may be
    const bool narrow = input.ConsumeBool();
    if (narrow && mode == MeshoptMode::INDICES && stride == 4) {
        for (std::size_t i = 0; i < count; i++) {
            rows[(4 * i) + 3] &= 0x1F;
        }
    }
    const MeshoptLayout layout{static_cast<std::int64_t>(count), static_cast<std::int64_t>(stride),
                               static_cast<std::int64_t>(mode), 0};
    bool holds_largest = false;
    for (std::size_t i = 0; mode == MeshoptMode::TRIANGLES && stride == 4 && i < count; i++) {
        std::uint32_t index = 0;
        std::memcpy(&index, rows.data() + (4 * i), 4);
        holds_largest = holds_largest || index == 0xFFFFFFFF;
    }
    std::vector<std::vector<std::uint8_t>> encodings(1);
    if (trimkit::meshopt_encode_view(rows.data(), layout, &encodings[0]) != nullptr) {
        if (!holds_largest && (mode != MeshoptMode::INDICES || stride != 4 || narrow)) {
            __builtin_trap();
        }
        return;
    }
    if (holds_largest) {
        __builtin_trap();
    }
    if (mode == MeshoptMode::ATTRIBUTES) {
        // version 1, which a glTF may carry under KHR_meshopt_compression and this decodes too
        std::vector<std::uint8_t> v1(meshopt_encodeVertexBufferBound(count, stride));
        v1.resize(meshopt_encodeVertexBufferLevel(v1.data(), v1.size(), rows.data(), count, stride,
                                                  input.ConsumeIntegralInRange<int>(0, 3), 1));
        encodings.push_back(v1);
    }
    for (const std::vector<std::uint8_t>& encoded : encodings) {
        const char* refusal = nullptr;
        const std::vector<std::uint8_t> view = decoded(encoded, layout, &refusal);
        if (refusal != nullptr) {
            __builtin_trap();
        }
        if (mode != MeshoptMode::TRIANGLES) {
            if (view != rows) {
                __builtin_trap();
            }
        } else {
            for (std::size_t t = 0; t < count / 3; t++) {
                std::uint32_t got[3];
                std::uint32_t given[3];
                for (std::size_t k = 0; k < 3; k++) {
                    got[k] = given[k] = 0;
                    std::memcpy(&got[k], view.data() + ((3 * t + k) * stride), stride);
                    std::memcpy(&given[k], rows.data() + ((3 * t + k) * stride), stride);
                }
                bool rotated = false;
                for (std::size_t r = 0; r < 3; r++) {
                    rotated =
                        rotated || (got[0] == given[r] && got[1] == given[(r + 1) % 3] && got[2] == given[(r + 2) % 3]);
                }
                if (!rotated) {
                    __builtin_trap();
                }
            }
        }
    }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    FuzzedDataProvider input(data, size);
    MeshoptLayout layout{};
    layout.count = in_range(input, -2, 700);
    layout.stride = in_range(input, -2, 300);
    layout.mode = in_range(input, -1, 3);
    layout.filter = in_range(input, -1, 5);
    const char* refusal = trimkit::meshopt_layout_refusal(layout);
    if ((refusal == nullptr) != layout_allowed(layout)) {
        __builtin_trap();
    }
    const std::vector<std::uint8_t> bytes =
        input.ConsumeBytes<std::uint8_t>(input.ConsumeIntegralInRange<std::size_t>(0, 8192));
    if (refusal == nullptr) {
        const char* not_a_stream = nullptr;
        (void)decoded(bytes, layout, &not_a_stream);
    }
    round_trip_codecs(input);
    return 0;
}
