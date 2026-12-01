// UV parameterization with jpcy/xatlas. Python-free (trimkit.hpp).
//
// xatlas only reads float32 positions and uint32 indices, so the input is
// converted first, then charting and packing run on the pool. The progress
// callback polls the Stop and cancels on it. Its memory comes through the
// allocation door, a call's blocks freed together however the call ends.

#include "trimkit.hpp"

#include <xatlas.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <forward_list>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

// the allocation door's realloc and free (src/allocator.cpp; fuzz/xatlas.cpp
// has its own, which refuses on purpose): nullptr for what doesn't fit
extern "C" void* trimkit_door_resize(void* block, std::size_t bytes) noexcept;
extern "C" void trimkit_door_release(void* block) noexcept;

namespace {

// One block xatlas holds: where it is now, or nullptr once freed, when the
// cell waits in `next_spare` for the next block of the thread that freed it
struct XatlasBlockCell {
    void* block = nullptr;
    XatlasBlockCell* next_spare = nullptr;
};

// ahead of each block xatlas is handed: its cell, in the room alignment takes
struct alignas(std::max_align_t) XatlasBlockHeader {
    XatlasBlockCell* cell;
};

// the cells one thread index made, and the freed ones it uses next (a cache
// line each measured no faster, 2026-11-30)
struct XatlasThreadCells {
    std::forward_list<XatlasBlockCell> made;
    XatlasBlockCell* spare = nullptr;
};

// Every block xatlas holds for one call of parametrize_mesh, all freed when
// the call ends, which is the only teardown there is: xatlas isn't exception
// safe, so when the door refuses a request mid-way (std::bad_alloc, thrown
// through it) xatlas::Destroy would walk structures half built, and at 94 in
// 100 allocations blocks are left that nothing of xatlas's still points at
// (vendor/patches/xatlas-grow-then-size.patch, which makes the unwinding
// itself safe). No lock: a thread touches only its own index's cells
// (trimkit::thread_index, as xatlas's own scratch does) and the cell of a
// block it holds, which another thread may have made, and no block is in
// two threads' hands at once
struct XatlasCallBlocks {
    std::vector<XatlasThreadCells> threads = std::vector<XatlasThreadCells>(trimkit::thread_slots());
    XatlasCallBlocks() = default;
    XatlasCallBlocks(const XatlasCallBlocks&) = delete;
    XatlasCallBlocks& operator=(const XatlasCallBlocks&) = delete;
    ~XatlasCallBlocks() {
        for (const XatlasThreadCells& thread : threads) {
            for (const XatlasBlockCell& cell : thread.made) {
                trimkit_door_release(cell.block);
            }
        }
    }
};

// the call this thread is running xatlas for: its caller's thread, and each
// pool thread while it runs one of the call's task ranges
thread_local XatlasCallBlocks* blocks_of_call = nullptr;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

// sets the thread's call for a scope, back to what it was after
struct XatlasCallOnThread {
    XatlasCallBlocks* before = blocks_of_call;
    explicit XatlasCallOnThread(XatlasCallBlocks* call) { blocks_of_call = call; }
    XatlasCallOnThread(const XatlasCallOnThread&) = delete;
    XatlasCallOnThread& operator=(const XatlasCallOnThread&) = delete;
    ~XatlasCallOnThread() { blocks_of_call = before; }
};

// xatlas's realloc (xatlas::SetAlloc): through the door, and std::bad_alloc
// for what it refuses, as xatlas checks nothing it is handed. A new block
// takes a spare cell, which a thread with none makes first, so a refusal
// leaves nothing to undo; a block that moved keeps its cell
void* resize_block(void* block, std::size_t bytes) {
    XatlasThreadCells& mine = blocks_of_call->threads[trimkit::thread_index()];
    void* held = nullptr;
    if (block != nullptr) {
        held = static_cast<unsigned char*>(block) - sizeof(XatlasBlockHeader);
    } else if (mine.spare == nullptr) {
        mine.spare = &mine.made.emplace_front();
    }
    void* grown = bytes > std::numeric_limits<std::size_t>::max() - sizeof(XatlasBlockHeader)
                      ? nullptr
                      : trimkit_door_resize(held, bytes + sizeof(XatlasBlockHeader));
    if (grown == nullptr) {
        throw std::bad_alloc();
    }
    if (block == nullptr) {
        ::new (grown) XatlasBlockHeader{mine.spare};
        mine.spare = mine.spare->next_spare;
    }
    static_cast<XatlasBlockHeader*>(grown)->cell->block = grown;
    return static_cast<unsigned char*>(grown) + sizeof(XatlasBlockHeader);
}

// xatlas's free, never asked for nullptr: the block's cell is this thread's to use next
void release_block(void* block) {
    XatlasThreadCells& mine = blocks_of_call->threads[trimkit::thread_index()];
    void* held = static_cast<unsigned char*>(block) - sizeof(XatlasBlockHeader);
    XatlasBlockCell* cell = static_cast<XatlasBlockHeader*>(held)->cell;
    cell->block = nullptr;
    cell->next_spare = mine.spare;
    mine.spare = cell;
    trimkit_door_release(held);
}

}  // namespace

// xatlas's task groups, on the one pool (vendor/patches/xatlas-one-pool.patch):
// its tasks are coarse (a mesh, a group of charts, a chart), so every worker
// is woken at once, and each thread running them has its own scratch index
std::uint32_t xatlas::TrimkitThreadSlots() { return trimkit::thread_slots(); }
std::uint32_t xatlas::TrimkitThreadIndex() { return trimkit::thread_index(); }
void xatlas::TrimkitRunTasks(std::uint32_t count, void (*run)(void* context, std::uint32_t begin, std::uint32_t end),
                             void* context) {
    struct Tasks {
        void (*run)(void*, std::uint32_t, std::uint32_t);
        void* context;
        XatlasCallBlocks* blocks;
    } tasks{run, context, blocks_of_call};
    trimkit::run_ranges(
        count,
        [](void* each, std::size_t begin, std::size_t end) {
            const Tasks& group = *static_cast<const Tasks*>(each);
            // what the tasks allocate is their call's, on whichever thread
            const XatlasCallOnThread on_thread(group.blocks);
            group.run(group.context, static_cast<std::uint32_t>(begin), static_cast<std::uint32_t>(end));
        },
        &tasks);
}

namespace {

// what xatlas's progress callback polls, and whether it cancelled the run
struct XatlasProgress {
    trimkit::parallel::Stop stop;
    std::atomic<bool> cancelled{false};
};

// xatlas reports progress from whichever thread runs a task, and stops when
// the Stop says so (only the calling thread's look can see Ctrl-C)
bool progress(xatlas::ProgressCategory /*category*/, int /*percent*/, void* context) {
    auto& polled = *static_cast<XatlasProgress*>(context);
    if (trimkit::stopped(polled.stop)) {
        polled.cancelled = true;
    }
    return !polled.cancelled;
}

}  // namespace

void trimkit::parametrize_mesh(const double* vertices, std::size_t vertex_count,
                               const std::vector<std::uint32_t>& indices, const parallel::Stop& stop,
                               std::vector<std::int64_t>* vertex_sources, std::vector<std::int64_t>* faces,
                               std::vector<double>* uv) {
    // with no faces there is nothing to parametrize, and given no indices
    // xatlas would read the vertices as an unindexed triangle list instead
    if (indices.empty()) {
        return;
    }
    // the one unavoidable conversion: xatlas only reads float32 positions,
    // and its tolerances are absolute, so centered and scaled to an extent
    // near 1 (a 1 cm grid got every uv at one point, a sphere offset by 1e8
    // every uv at zero, and a 1e20 mesh hung). The uv come out the same, as
    // xatlas normalizes them to the atlas and the scale is a power of two
    double scale = 1.0;
    const std::vector<float> positions = float32_positions(vertices, vertex_count, &scale);
    xatlas::MeshDecl mesh;
    mesh.vertexPositionData = positions.data();
    mesh.vertexPositionStride = 3 * sizeof(float);
    mesh.vertexCount = static_cast<std::uint32_t>(vertex_count);
    mesh.indexData = indices.data();
    mesh.indexCount = static_cast<std::uint32_t>(indices.size());
    mesh.indexFormat = xatlas::IndexFormat::UInt32;

    // xatlas prints its warnings (charts it couldn't parameterize, a run cut
    // short by a stop) to stdout through one global hook, and a library never
    // writes to its caller's terminal: the hook cleared, once, before any atlas.
    // Its allocator is one global hook too, libc's until set: ours, through the door
    static const bool HOOKED = [] {
        xatlas::SetPrint(nullptr, false);
        xatlas::SetAlloc(&resize_block, &release_block);
        return true;
    }();
    (void)HOOKED;
    // the atlas and all xatlas makes for it are `blocks`', freed with it however
    // this ends, a std::bad_alloc included: xatlas::Destroy is never called
    XatlasCallBlocks blocks;
    const XatlasCallOnThread on_thread(&blocks);
    xatlas::Atlas* atlas = xatlas::Create();
    XatlasProgress polled{stop};
    xatlas::SetProgressCallback(atlas, &progress, &polled);
    const xatlas::AddMeshError error = xatlas::AddMesh(atlas, mesh);
    if (error == xatlas::AddMeshError::Success) {
        // cap charts at 4096 texels: a needle triangle (10^7 : 1) otherwise
        // overflows xatlas's packing bitmap, and ordinary charts are smaller
        xatlas::PackOptions pack;
        pack.maxChartSize = 4096;
        xatlas::Generate(atlas, xatlas::ChartOptions(), pack);
    }
    // only a run the callback cancelled, which xatlas cut short: a Ctrl-C
    // after its last report leaves it whole, and Python raises it on return
    if (polled.cancelled) {
        throw Stopped{};
    }
    if (error != xatlas::AddMeshError::Success) {
        refuse(xatlas::StringForEnum(error));
    }
    // one mesh went in, so one comes out: anything else is xatlas failing,
    // not the input being wrong
    if (atlas->meshCount != 1) {
        throw std::runtime_error("xatlas produced no atlas for the mesh");
    }
    const xatlas::Mesh& out = atlas->meshes[0];
    // xatlas reports texels: normalize into the unit square as float64.
    // Not by sides rounded up to powers of two: xatlas sizes its atlas
    // to land near 1024, usually just over, so that left about two
    // thirds of the texture empty (36% used on average, measured)
    const double width = atlas->width > 0 ? atlas->width : 1.0;
    const double height = atlas->height > 0 ? atlas->height : 1.0;
    vertex_sources->resize(out.vertexCount);
    uv->resize(2 * std::size_t{out.vertexCount});
    for (std::size_t i = 0; i < out.vertexCount; i++) {
        (*vertex_sources)[i] = out.vertexArray[i].xref;
        (*uv)[2 * i] = static_cast<double>(out.vertexArray[i].uv[0]) / width;
        (*uv)[(2 * i) + 1] = static_cast<double>(out.vertexArray[i].uv[1]) / height;
    }
    faces->assign(out.indexArray, out.indexArray + out.indexCount);
}
