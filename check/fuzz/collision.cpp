// Property: for two small triangle meshes in any rigid poses,
// `trimkit.CollisionScene` (src/collision.cpp), given them as two instances
// in those poses, agrees with testing every pair of their triangles with
// the tests its walk of the two hierarchies makes at its leaves (the
// closed-form overlap for two triangles with area, else the exact triangle
// distance, as `collide_triangles` tests them): it never reports a
// collision they don't, and misses none they find but a contact at zero
// distance, where bounding-volume rounding may fall either way; and it
// finds the same minimum distance. A bounding volume that didn't contain
// its triangles, or a pruning test that wasn't conservative, would differ.
// It is what users run: culls and upper bounds included.
#include "../../src/trimkit.hpp"

#include <fuzzer/FuzzedDataProvider.h>

#include <coal/collision_data.h>
#include <coal/data_types.h>
#include <coal/internal/intersect.h>
#include <coal/math/transform.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

namespace {

struct Mesh {
    std::vector<coal::Vec3s> vertices;
    std::vector<coal::Triangle32> faces;
};

void read_mesh(FuzzedDataProvider& input, Mesh& mesh) {
    const auto vertex_count = input.ConsumeIntegralInRange<std::uint32_t>(3, 24);
    const auto face_count = input.ConsumeIntegralInRange<std::uint32_t>(1, 32);
    mesh.vertices.resize(vertex_count);
    for (coal::Vec3s& vertex : mesh.vertices) {
        for (Eigen::Index axis = 0; axis < 3; axis++) {
            vertex[axis] = input.ConsumeFloatingPointInRange<double>(-1.0, 1.0);
        }
    }
    mesh.faces.resize(face_count);
    for (coal::Triangle32& face : mesh.faces) {
        face = coal::Triangle32(input.ConsumeIntegralInRange<std::uint32_t>(0, vertex_count - 1),
                                input.ConsumeIntegralInRange<std::uint32_t>(0, vertex_count - 1),
                                input.ConsumeIntegralInRange<std::uint32_t>(0, vertex_count - 1));
    }
}

// a rigid transform from a fuzzed quaternion and translation
coal::Transform3s read_pose(FuzzedDataProvider& input) {
    double q[4];
    for (double& value : q) {
        value = input.ConsumeFloatingPointInRange<double>(-1.0, 1.0);
    }
    const double norm = std::sqrt((q[0] * q[0]) + (q[1] * q[1]) + (q[2] * q[2]) + (q[3] * q[3]));
    const coal::Quats rotation =
        norm < 1e-6 ? coal::Quats::Identity() : coal::Quats(q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm);
    coal::Vec3s translation;
    for (Eigen::Index axis = 0; axis < 3; axis++) {
        translation[axis] = input.ConsumeFloatingPointInRange<double>(-2.0, 2.0);
    }
    return coal::Transform3s(rotation.toRotationMatrix(), translation);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    FuzzedDataProvider input(data, size);
    Mesh first;
    Mesh second;
    read_mesh(input, first);
    read_mesh(input, second);
    const coal::Transform3s first_pose = read_pose(input);
    const coal::Transform3s second_pose = read_pose(input);

    // the least distance over every pair of triangles, measured as the
    // walk's leaves measure them: in the first mesh's frame, the second's
    // carried there by its pose in that frame, computed as the walk does.
    // The exact triangle distance is ill-conditioned for triangles without
    // area, so any other frame can differ from the leaves' by ~1e-6
    const coal::Matrix3s rotation = first_pose.getRotation().transpose() * second_pose.getRotation();
    const coal::Vec3s translation =
        first_pose.getRotation().transpose() * (second_pose.getTranslation() - first_pose.getTranslation());
    double least = std::numeric_limits<double>::infinity();
    double least_in_scene = std::numeric_limits<double>::infinity();
    // whether the closest pair has a triangle without area: see below
    bool least_degenerate = false;
    auto has_area = [](const coal::Vec3s& u, const coal::Vec3s& v, const coal::Vec3s& w) {
        return (v - u).cross(w - u).squaredNorm() > 0;
    };
    for (const coal::Triangle32& a : first.faces) {
        for (const coal::Triangle32& b : second.faces) {
            coal::Vec3s p;
            coal::Vec3s q;
            const coal::Vec3s s[3] = {first.vertices[a[0]], first.vertices[a[1]], first.vertices[a[2]]};
            coal::Vec3s t[3];
            for (std::size_t corner = 0; corner < 3; corner++) {
                t[corner] = (rotation * second.vertices[b[corner]]) + translation;
            }
            const double pair = std::sqrt(coal::TriangleDistance::sqrTriDistance(s, t, p, q));
            if (pair < least) {
                least = pair;
                least_degenerate = !has_area(s[0], s[1], s[2]) || !has_area(t[0], t[1], t[2]);
            }
            // and in the scene's
            const coal::Vec3s ws[3] = {first_pose.transform(s[0]), first_pose.transform(s[1]),
                                       first_pose.transform(s[2])};
            const coal::Vec3s wt[3] = {second_pose.transform(second.vertices[b[0]]),
                                       second_pose.transform(second.vertices[b[1]]),
                                       second_pose.transform(second.vertices[b[2]])};
            least_in_scene = std::min(least_in_scene, std::sqrt(coal::TriangleDistance::sqrTriDistance(ws, wt, p, q)));
        }
    }
    // the walk measures in the first's frame too, but how deep two triangles
    // reach is measured in the scene's: rounding, ~1e-16 for coordinates
    // near 1 in squared distances, which a square root makes ~1e-8 near contact
    constexpr double ROUNDING = 1e-7;

    // collision, through every pair of triangles by the leaves' own tests,
    // on the triangles as the walk places them: the closed-form overlap for
    // two triangles with area, on the second mesh's carried into the first's
    // frame (so the arithmetic is the walk's exactly), else the exact
    // triangle distance there, as a leaf measures a pair without area. Not
    // GJK in the scene's frame, whose tolerance (1e-6) signed a point 5e-7
    // from a sliver as 5e-7 inside it, which exact arithmetic says it isn't
    const coal::CollisionRequest collision_request(coal::NO_REQUEST, 1);
    bool any_touch = false;
    // how deep the deepest touching pair interpenetrates, in closed form:
    // how far the second triangle reaches below the first's plane in the
    // scene's frame, or nothing for two the exact distance finds apart there.
    // A miss is only allowed when every touching pair merely touches
    double deepest = 0.0;
    auto depth = [&](const coal::Vec3s& p0, const coal::Vec3s& p1, const coal::Vec3s& p2, const coal::Vec3s& q0,
                     const coal::Vec3s& q1, const coal::Vec3s& q2) {
        const coal::Vec3s one[3] = {first_pose.transform(p0), first_pose.transform(p1), first_pose.transform(p2)};
        const coal::Vec3s two[3] = {second_pose.transform(q0), second_pose.transform(q1), second_pose.transform(q2)};
        coal::Vec3s w1;
        coal::Vec3s w2;
        if (coal::TriangleDistance::sqrTriDistance(one, two, w1, w2) > 0) {
            return 0.0;
        }
        const coal::Vec3s normal = (one[1] - one[0]).cross(one[2] - one[0]).normalized();
        return std::max({(one[0] - two[0]).dot(normal), (one[0] - two[1]).dot(normal), (one[0] - two[2]).dot(normal)});
    };
    for (const coal::Triangle32& a : first.faces) {
        for (const coal::Triangle32& b : second.faces) {
            const coal::Vec3s& p0 = first.vertices[a[0]];
            const coal::Vec3s& p1 = first.vertices[a[1]];
            const coal::Vec3s& p2 = first.vertices[a[2]];
            const coal::Vec3s& q0 = second.vertices[b[0]];
            const coal::Vec3s& q1 = second.vertices[b[1]];
            const coal::Vec3s& q2 = second.vertices[b[2]];
            const bool both_have_area =
                (p1 - p0).cross(p2 - p0).squaredNorm() > 0 && (q1 - q0).cross(q2 - q0).squaredNorm() > 0;
            if (both_have_area) {
                coal::Vec3s q[3];
                for (std::size_t corner = 0; corner < 3; corner++) {
                    q[corner] = (rotation * second.vertices[b[corner]]) + translation;
                }
                if (trimkit::triangles_share_a_point({p0.data(), p1.data(), p2.data()},
                                                     {q[0].data(), q[1].data(), q[2].data()})) {
                    any_touch = true;
                    deepest = std::max(deepest, depth(p0, p1, p2, q0, q1, q2));
                }
                continue;
            }
            coal::Vec3s w1;
            coal::Vec3s w2;
            const double distance = std::sqrt(
                coal::TriangleDistance::sqrTriDistance(p0, p1, p2, q0, q1, q2, rotation, translation, w1, w2));
            if (distance <= collision_request.collision_distance_threshold) {
                any_touch = true;
                deepest = std::max(deepest, depth(p0, p1, p2, q0, q1, q2));
            }
        }
    }
    // the two may differ only where the meshes touch to within rounding, and
    // the walk may never miss two triangles that truly interpenetrate
    const bool touching = std::min(least, least_in_scene) <= ROUNDING;

    // the unit, as a scene of the two meshes placed by these poses
    std::vector<std::uint32_t> first_faces;
    std::vector<std::uint32_t> second_faces;
    std::vector<double> first_vertices;
    std::vector<double> second_vertices;
    for (const auto& [mesh, faces, vertices] :
         {std::tie(first, first_faces, first_vertices), std::tie(second, second_faces, second_vertices)}) {
        for (const coal::Triangle32& face : mesh.faces) {
            faces.insert(faces.end(), {face[0], face[1], face[2]});
        }
        for (const coal::Vec3s& vertex : mesh.vertices) {
            vertices.insert(vertices.end(), {vertex[0], vertex[1], vertex[2]});
        }
    }
    const trimkit::CollisionMeshes scene(
        {{first_vertices.data(), first.vertices.size(), first_faces.data(), first.faces.size(), false},
         {second_vertices.data(), second.vertices.size(), second_faces.data(), second.faces.size(), false}});
    trimkit::Instances instances;
    instances.count = 2;
    instances.given_matrices = true;
    for (const coal::Transform3s& pose : {first_pose, second_pose}) {
        for (Eigen::Index r = 0; r < 3; r++) {
            instances.matrices.insert(instances.matrices.end(), {pose.getRotation()(r, 0), pose.getRotation()(r, 1),
                                                                 pose.getRotation()(r, 2), pose.getTranslation()[r]});
        }
        instances.matrices.insert(instances.matrices.end(), {0.0, 0.0, 0.0, 1.0});
    }
    std::vector<trimkit::Unset<std::int64_t>> collided;
    scene.collides(instances, std::nullopt, 0.0, 1, trimkit::parallel::Stop{}, &collided, nullptr);
    if (!collided.empty() != any_touch && (!touching || deepest > ROUNDING)) {
        __builtin_trap();
    }
    std::vector<trimkit::Unset<trimkit::CollisionRow>> measured =
        scene.distances(instances, std::nullopt, trimkit::COORDINATE_LIMIT, trimkit::parallel::Stop{});
    if (measured.size() != 1) {
        __builtin_trap();
    }

    // The walk measures each leaf exactly as above, so it differs only by
    // pruning a closer pair. It does, by up to ~1e-5, when the closest pair
    // has a triangle without area (a segment or a point): 5.5e-6 for two
    // such triangles touching, as coal's own traversal of them does. The
    // input, as `LLVMFuzzerTestOneInput` reads it, in hex:
    //   0a010129000104000000ef0000000000000000002e08000000000000000000000000001b
    //   000000000000000000000029000104000000ef00000000000000d4d4d4d400002e000000
    //   0000000000000000000000000000003a00
    // Collision is unaffected. So within that, or touching where the oracle is
    constexpr double DEGENERATE = 1e-5;
    const double unit_distance = trimkit::elements(measured)[0].distance;
    if (std::abs(unit_distance - least) > (least_degenerate ? DEGENERATE : ROUNDING) &&
        !(touching && unit_distance <= ROUNDING)) {
        __builtin_trap();
    }

    return 0;
}
