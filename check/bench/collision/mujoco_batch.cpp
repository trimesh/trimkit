// MuJoCo's collision and distance queries over a batch of robot poses, for
// check/bench/benchmarks.py, which compiles this and calls it with ctypes.
//
// MuJoCo at its best for a batch: C, with no Python between calls, and
// threads that each take whole poses, so none waits for another until the end.
// Each has its own mjData, made before any call is timed.
#include <mujoco/mujoco.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

struct Batch {
    const mjModel* model;
    std::vector<mjData*> datas;  // one a thread
};

// whether a pair touches, as mj_collision tests an explicit one: bounding
// spheres, then the function its table names for the two shapes
bool touches(const mjModel* model, mjData* data, int a, int b) {
    const double* pa = data->geom_xpos + (3 * a);
    const double* pb = data->geom_xpos + (3 * b);
    const double bound = model->geom_rbound[a] + model->geom_rbound[b];
    const double dx = pb[0] - pa[0];
    const double dy = pb[1] - pa[1];
    const double dz = pb[2] - pa[2];
    if ((dx * dx) + (dy * dy) + (dz * dz) > bound * bound) {
        return false;
    }
    mjPreContact contacts[mjMAXCONPAIR];
    return mjCOLLISIONFUNC[model->geom_type[a]][model->geom_type[b]](model, data, contacts, a, b, 0.0) > 0;
}

}  // namespace

extern "C" void* batch_open(const mjModel* model, int threads) {
    auto* batch = new Batch{model, {}};
    for (int t = 0; t < threads; t++) {
        batch->datas.push_back(mj_makeData(model));
    }
    return batch;
}

extern "C" void batch_close(void* opened) {
    auto* batch = static_cast<Batch*>(opened);
    std::for_each(batch->datas.begin(), batch->datas.end(), mj_deleteData);
    delete batch;
}

// How many pairs touch over every pose, or with `distances` given, each pair's
// signed distance, and its witness points as trimkit always finds them. A
// pose is each geom's position (3) then rotation (9)
extern "C" std::int64_t batch_query(void* opened, const double* poses, std::int64_t pose_count,
                                    const std::int64_t* pairs, std::int64_t pair_count, double reach,
                                    double* distances) {
    const auto* batch = static_cast<const Batch*>(opened);
    const mjModel* model = batch->model;
    std::atomic<std::int64_t> next{0};
    std::atomic<std::int64_t> touching{0};
    const auto work = [&](mjData* data) {
        std::int64_t found = 0;
        for (std::int64_t pose; (pose = next.fetch_add(1)) < pose_count;) {
            for (int g = 0; g < model->ngeom; g++) {
                const double* at = poses + (12 * ((pose * model->ngeom) + g));
                std::copy_n(at, 3, data->geom_xpos + (3 * g));
                std::copy_n(at + 3, 9, data->geom_xmat + (9 * g));
            }
            for (std::int64_t p = 0; p < pair_count; p++) {
                const int a = static_cast<int>(pairs[2 * p]);
                const int b = static_cast<int>(pairs[(2 * p) + 1]);
                if (distances != nullptr) {
                    mjtNum witness[6];
                    distances[(pose * pair_count) + p] = mj_geomDistance(model, data, a, b, reach, witness);
                } else {
                    found += touches(model, data, a, b) ? 1 : 0;
                }
            }
        }
        touching += found;
    };
    std::vector<std::thread> threads;
    for (std::size_t t = 1; t < batch->datas.size(); t++) {
        threads.emplace_back(work, batch->datas[t]);
    }
    work(batch->datas[0]);
    for (std::thread& thread : threads) {
        thread.join();
    }
    return touching;
}
