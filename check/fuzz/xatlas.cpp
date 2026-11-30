// Property: any small mesh parameterizes as `trimkit.parametrize` does
// (src/xatlas.cpp), on the real pool, within libFuzzer's timeout: valid
// indices are never refused, every output vertex maps back to a real input
// vertex, every face indexes the output, and every uv is in the unit square.
// Positions span any scale, as the unit centers and scales them itself.
//
// And any request for memory may be the one refused: the mesh is run again
// with one of the requests its first run made of the allocation door refused,
// which must come back as std::bad_alloc with every block handed back, and
// nothing AddressSanitizer or UBSan objects to on the way out of xatlas,
// which isn't exception safe (src/xatlas.cpp frees a call's blocks itself).
#include "../../src/trimkit.hpp"

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <vector>

// The allocation door's realloc and free, which src/xatlas.cpp takes xatlas's
// memory through (src/allocator.cpp in the extension): here every request is
// counted, and the one numbered `refused_request` gets nullptr
extern "C" void* trimkit_door_resize(void* block, std::size_t bytes) noexcept;
extern "C" void trimkit_door_release(void* block) noexcept;

namespace {
std::atomic<std::uint64_t> requests{0};
std::atomic<std::uint64_t> refused_request{0};  // counted from 1: 0 refuses none
std::atomic<std::int64_t> blocks_out{0};
}  // namespace

void* trimkit_door_resize(void* block, std::size_t bytes) noexcept {
    if (requests.fetch_add(1) + 1 == refused_request.load()) {
        return nullptr;
    }
    // NOLINTNEXTLINE(cppcoreguidelines-no-malloc, cppcoreguidelines-owning-memory): this is the door
    void* grown = std::realloc(block, bytes);
    if (grown == nullptr) {
        return nullptr;
    }
    blocks_out.fetch_add(block == nullptr ? 1 : 0);
    return grown;
}

void trimkit_door_release(void* block) noexcept {
    blocks_out.fetch_sub(block == nullptr ? 0 : 1);
    std::free(block);  // NOLINT(cppcoreguidelines-no-malloc, cppcoreguidelines-owning-memory)
}

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    FuzzedDataProvider in(data, size);
    const auto n = in.ConsumeIntegralInRange<std::uint32_t>(3, 64);
    const auto m = in.ConsumeIntegralInRange<std::uint32_t>(1, 128);
    const double scale = std::ldexp(1.0, in.ConsumeIntegralInRange<int>(0, 140) - 60);
    const double offset = in.ConsumeFloatingPointInRange<double>(-1e20, 1e20);
    std::vector<double> points(3 * std::size_t{n});
    for (double& p : points) {
        p = offset + (scale * in.ConsumeFloatingPointInRange<double>(-1.0, 1.0));
    }
    std::vector<std::uint32_t> indices(3 * std::size_t{m});
    if (in.ConsumeBool() && n >= 9) {
        // a grid's connectivity with fuzzed positions: random faces almost never
        // form a surface, and a surface is what reaches charting and packing
        const std::uint32_t side = 3 + (n - 9) / 16;
        indices.clear();
        for (std::uint32_t i = 0; i + 1 < side; i++) {
            for (std::uint32_t j = 0; j + 1 < side; j++) {
                const std::uint32_t a = (i * side) + j;
                indices.insert(indices.end(), {a, a + side, a + 1, a + 1, a + side, a + side + 1});
            }
        }
    } else {
        for (auto& i : indices) {
            i = in.ConsumeIntegralInRange<std::uint32_t>(0, n - 1);
        }
    }
    // after the mesh, so what a seed's bytes meant before this was read still holds
    const auto refused = in.ConsumeIntegral<std::uint32_t>();
    std::vector<std::int64_t> sources;
    std::vector<std::int64_t> faces;
    std::vector<double> uv;
    requests = 0;
    try {
        trimkit::parametrize_mesh(points.data(), n, indices, trimkit::parallel::Stop{}, &sources, &faces, &uv);
    } catch (const std::invalid_argument&) {
        __builtin_trap();  // every index is in range: nothing to refuse
    }
    // one of that run's requests refused: any of them, as the fuzzer picks
    refused_request = 1 + (refused % std::max<std::uint64_t>(requests.load(), 1));
    requests = 0;
    bool raised = false;
    try {
        std::vector<std::int64_t> unused_sources;
        std::vector<std::int64_t> unused_faces;
        std::vector<double> unused_uv;
        trimkit::parametrize_mesh(points.data(), n, indices, trimkit::parallel::Stop{}, &unused_sources, &unused_faces,
                                  &unused_uv);
    } catch (const std::bad_alloc&) {
        raised = true;
    }
    // on several threads the requests come in another order and number, so a
    // run may end before the refused one: one that reached it must have raised
    if (blocks_out != 0 || (!raised && requests.load() >= refused_request.load())) {
        __builtin_trap();
    }
    refused_request = 0;
    if (uv.size() != 2 * sources.size() || faces.size() % 3 != 0) {
        __builtin_trap();
    }
    for (const std::int64_t source : sources) {
        if (source < 0 || source >= n) {
            __builtin_trap();
        }
    }
    for (const std::int64_t index : faces) {
        if (index < 0 || static_cast<std::size_t>(index) >= sources.size()) {
            __builtin_trap();
        }
    }
    for (const double value : uv) {
        if (!(value >= 0.0 && value <= 1.0)) {
            __builtin_trap();
        }
    }
    return 0;
}
