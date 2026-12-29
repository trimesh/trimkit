// Collision and distance queries between rigidly placed triangle meshes, with
// coal-library/coal. Python-free (trimkit.hpp).
//
// A `CollisionMeshes` builds each of its meshes once: an OBBRSS bounding
// volume hierarchy over its triangles and, when it is declared convex, a coal
// convex shape whose support walks the hull. It only holds meshes: every
// query carries its own instances (which mesh, placed where), so nothing
// about a scene ever changes after it is built, and threads may share one
// freely.
//
// A pair of instances goes through one of three kernels: GJK/EPA between the
// convex shapes when both meshes are convex, which gives a signed distance
// and a normal; a mesh's hierarchy against a convex shape, by coal's
// traversal node, GJK at its leaves; and two meshes' hierarchies against
// each other, on coal's boxes, swept spheres and triangle distance. The
// walks down the hierarchies are ours, in the order of coal's recursion
// (`collide_surfaces`, `measure_surfaces`, `collide_surface_solid`,
// `measure_surface_solid`). A pair whose world-space bounding boxes are
// apart is never handed to any. Only coal's
// `RelativeTransformationIsIdentity == 0` traversal nodes are used: the
// default ones rewrite the shared mesh's vertices into the other's frame.

#include "trimkit.hpp"

#include <coal/BVH/BVH_model.h>
#include <coal/broadphase/broadphase_callbacks.h>
#include <coal/broadphase/broadphase_dynamic_AABB_tree_array.h>
#include <coal/collision_data.h>
#include <coal/collision_object.h>
#include <coal/internal/intersect.h>
#include <coal/internal/shape_shape_func.h>
#include <coal/internal/traversal_node_bvh_shape.h>
#include <coal/internal/traversal_node_setup.h>
#include <coal/narrowphase/narrowphase.h>
#include <coal/shape/convex.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using Model = coal::BVHModel<coal::OBBRSS>;
using Convex = coal::ConvexTpl<coal::Triangle32>;
using MeshConvexCollision = coal::MeshShapeCollisionTraversalNode<coal::OBBRSS, coal::ConvexBase32, 0>;
using MeshConvexDistance = coal::MeshShapeDistanceTraversalNodeOBBRSS<coal::ConvexBase32>;

// a dropped template argument would select the overloads that write to the
// shared model, so pin the read-only ones here (the OBBRSS mesh/convex
// distance node is set up oriented, from a const model, by construction)
static_assert(MeshConvexCollision::RTIsIdentity == 0, "collision must not move the model");

}  // namespace

// One mesh of a CollisionMeshes, built once however often its queries place it
class trimkit::CollisionMesh {
public:
    explicit CollisionMesh(const CollisionMeshInput& mesh) : face_count_(mesh.face_count) {
        if (face_count_ == 0) {
            // no model holds them, so a pickle can still give them back
            append_checked(mesh.vertices, 3 * mesh.vertex_count, &loose_vertices_);
            return;
        }
        std::vector<double> checked;
        append_checked(mesh.vertices, 3 * mesh.vertex_count, &checked);
        // in coal's layout for addSubModel to copy into the model, which then
        // holds the only copy kept: the convex shape shares the model's
        std::vector<coal::Vec3s> vertices(mesh.vertex_count);
        for (std::size_t v = 0; v < mesh.vertex_count; v++) {
            vertices[v] = coal::Vec3s(checked[3 * v], checked[(3 * v) + 1], checked[(3 * v) + 2]);
        }
        std::vector<coal::Triangle32> triangles(face_count_);
        for (std::size_t f = 0; f < face_count_; f++) {
            triangles[f] = coal::Triangle32(mesh.faces[3 * f], mesh.faces[(3 * f) + 1], mesh.faces[(3 * f) + 2]);
        }
        bounds_ = bounds_of(checked.data(), mesh.vertex_count);
        model_ = std::make_shared<Model>();
        // coal says what went wrong by return code (and a line on stderr):
        // in this order, with these counts, nothing can, so any is a bug
        if (model_->beginModel(static_cast<unsigned int>(face_count_), static_cast<unsigned int>(mesh.vertex_count)) !=
                coal::BVH_OK ||
            model_->addSubModel(vertices, triangles) != coal::BVH_OK || model_->endModel() != coal::BVH_OK) {
            throw std::runtime_error("coal refused to build a mesh's hierarchy");
        }
        if (mesh.convex) {
            convex_ = std::make_unique<Convex>(model_->vertices, static_cast<unsigned int>(mesh.vertex_count),
                                               model_->tri_indices, static_cast<unsigned int>(face_count_));
            convex_->computeLocalAABB();  // the center its GJK starts from
        }
    }

    // the mesh as it was given: the model's own copy, in the order given
    void as_given(std::vector<double>* vertices, std::vector<std::int64_t>* faces) const {
        *vertices = loose_vertices_;
        faces->assign(3 * face_count_, 0);
        if (model_) {
            vertices->resize(3 * model_->vertices->size());
            for (std::size_t i = 0; i < model_->vertices->size(); i++) {
                for (std::size_t axis = 0; axis < 3; axis++) {
                    (*vertices)[(3 * i) + axis] = (*model_->vertices)[i][static_cast<Eigen::Index>(axis)];
                }
            }
            for (std::size_t f = 0; f < face_count_; f++) {
                for (std::size_t corner = 0; corner < 3; corner++) {
                    (*faces)[(3 * f) + corner] = (*model_->tri_indices)[f][static_cast<std::uint32_t>(corner)];
                }
            }
        }
    }

    bool empty() const { return face_count_ == 0; }
    const Model& model() const { return *model_; }
    const std::shared_ptr<Model>& shared_model() const { return model_; }
    const Convex* convex() const { return convex_.get(); }
    // the root of its hierarchy, the oriented box of every triangle
    const coal::OBB& bounds() const { return model_->getBV(0).bv.obb; }
    // the root's oriented box and rectangle swept sphere, both, as coal's
    // traversals test them
    const coal::OBBRSS& root() const { return model_->getBV(0).bv; }
    // the box of its vertices, its least and greatest value on each axis
    const PointBounds& corners() const { return bounds_; }

private:
    std::size_t face_count_ = 0;
    // the vertices of a mesh without faces, which no model holds
    std::vector<double> loose_vertices_;
    PointBounds bounds_{};
    std::shared_ptr<Model> model_;
    std::unique_ptr<Convex> convex_;
};

namespace {

using trimkit::CollisionMesh;
using trimkit::CollisionRow;

// An instance as one query places it: its mesh, rigid transform and world
// bounding box (center, half extent per axis)
struct Placed {
    const CollisionMesh* mesh = nullptr;
    coal::Transform3s transform;
    std::array<double, 6> box{};  // (center, half extent) per axis, as the culls test it
};

// what a cull pads a placed box by: BOX_SLACK of its farthest coordinate,
// so rounding in placing it never culls a pair coal's tests find touching
double slack(const std::array<double, 6>& box) {
    double farthest = 0.0;
    for (std::size_t axis = 0; axis < 3; axis++) {
        farthest = std::max(farthest, std::abs(box[axis]) + box[3 + axis]);
    }
    return trimkit::BOX_SLACK * farthest;
}

// a lower bound on the gap between two boxes' surfaces, each padded by its
// slack, or 0 when they touch or overlap
double box_gap(const std::array<double, 6>& a, const std::array<double, 6>& b) {
    const double padded = slack(a) + slack(b);
    double squared = 0.0;
    for (std::size_t axis = 0; axis < 3; axis++) {
        const double apart = std::abs(a[axis] - b[axis]) - a[3 + axis] - b[3 + axis] - padded;
        squared += apart > 0.0 ? apart * apart : 0.0;
    }
    return std::sqrt(squared);
}

// b's pose in a's frame, as coal's traversals carry their second model:
// `rotation` and `translation` carry b's points into a's frame, and the
// `back_` two a's into b's
struct RelativePose {
    coal::Matrix3s rotation;
    coal::Vec3s translation;
    coal::Matrix3s back_rotation;
    coal::Vec3s back_translation;

    RelativePose(const Placed& a, const Placed& b)
        : rotation(a.transform.getRotation().transpose() * b.transform.getRotation()),
          translation(a.transform.getRotation().transpose() *
                      (b.transform.getTranslation() - a.transform.getTranslation())),
          back_rotation(rotation.transpose()),
          back_translation(-(back_rotation * translation)) {}
};

// Whether two oriented boxes are too far apart for anything in one to be
// within the request's margin of anything in the other: `rotation` and
// `translation` carry `other` into the frame `box` is given in. By
// separating axes, each box's three and the nine crosses of one of each's,
// in the arithmetic of coal's test of them (`coal::overlap`), and as there
// apart only by more than the request's break distance past the margin, so
// no rounding here loses a contact. coal's takes the transform the other way
// and turns it back at every pair of boxes, inside products that then don't
// vectorize: turned once for a pair of meshes, as here, three robots' and an
// assembly's meshes collide in a tenth less time (2026-11-30, one thread:
// 489 to 423, 437 to 382 and 5.8 to 5.4 microseconds a configuration, 2.9 to
// 2.6 ms, answers identical)
bool boxes_apart(const coal::OBB& box, const coal::OBB& other, const coal::Matrix3s& rotation,
                 const coal::Vec3s& translation, const coal::CollisionRequest& request) {
    // `other` as `box` sees it from its own center and axes: where, and how turned
    const coal::Vec3s where = box.axes.transpose() * ((rotation * other.To) + translation - box.To);
    const coal::Matrix3s turned = box.axes.transpose() * rotation * other.axes;
    const coal::Matrix3s reach = turned.cwiseAbs();
    // each box grown by half the margin
    const coal::Vec3s a((box.extent.array() + (request.security_margin / 2)).max(0.0));
    const coal::Vec3s b((other.extent.array() + (request.security_margin / 2)).max(0.0));
    const double far = request.break_distance * request.break_distance;
    // along `box`'s three axes, whose gaps add as squares, then along `other`'s
    double gaps = 0.0;
    for (Eigen::Index axis = 0; axis < 3; axis++) {
        const double gap = std::abs(where[axis]) - a[axis] - reach.row(axis).dot(b);
        gaps += gap > 0 ? gap * gap : 0.0;
        if (gaps > far) {
            return true;
        }
    }
    gaps = 0.0;
    for (Eigen::Index axis = 0; axis < 3; axis++) {
        const double gap = std::abs(turned.col(axis).dot(where)) - reach.col(axis).dot(a) - b[axis];
        gaps += gap > 0 ? gap * gap : 0.0;
        if (gaps > far) {
            return true;
        }
    }
    // along an axis of each crossed, nine pairs, but for two nearly parallel
    for (Eigen::Index pair = 0; pair < 9; pair++) {
        const Eigen::Index i = pair / 3;
        const Eigen::Index j = pair % 3;
        const Eigen::Index i1 = (i + 1) % 3;
        const Eigen::Index i2 = (i + 2) % 3;
        const double sine_squared = 1 - (reach(i, j) * reach(i, j));
        const double gap = std::abs((where[i2] * turned(i1, j)) - (where[i1] * turned(i2, j))) -
                           ((a[i1] * reach(i2, j)) + (a[i2] * reach(i1, j)) + (b[(j + 1) % 3] * reach(i, (j + 2) % 3)) +
                            (b[(j + 2) % 3] * reach(i, (j + 1) % 3)));
        if (sine_squared >= 1e-6 && gap > 0 && gap * gap / sine_squared > far) {
            return true;
        }
    }
    return false;
}

// Whether two placed meshes may touch or come within `request`'s margin:
// their world boxes, then their hierarchies' roots as coal's collision
// traversal prunes, by oriented boxes. False only when they can't. The root
// test is not coal's work done twice for convex solids, which have no
// hierarchy between the boxes and GJK: without it, three robots' named pairs
// took 6 to 11, 146 to 218 and 117 to 200 microseconds a configuration
// (2026-11-12, answers identical); between meshes it changes nothing
bool may_touch(const Placed& a, const Placed& b, const coal::CollisionRequest& request) {
    if (a.mesh->empty() || b.mesh->empty() || box_gap(a.box, b.box) > request.security_margin) {
        return false;
    }
    // exactly as `collide_surfaces` tests two hierarchies' boxes: a's
    // carried into b's frame
    const RelativePose pose(a, b);
    return !boxes_apart(b.mesh->bounds(), a.mesh->bounds(), pose.back_rotation, pose.back_translation, request);
}

// How far a measurement of two placed meshes runs to settle whether they
// are within `bound`: past it by their boxes' slack, and by at least one
// double. Every lower bound that culls or stops a measurement early (the
// boxes', the roots', GJK's) rounds like a box does, so one held to the bare
// bound loses pairs exactly that far; whether a pair is within is decided
// after, exactly, on the distance measured (`distance_pair`)
double cutoff_for(const Placed& a, const Placed& b, double bound) {
    if (std::isinf(bound)) {
        return std::numeric_limits<double>::max();
    }
    return std::max(std::nextafter(bound, std::numeric_limits<double>::infinity()),
                    bound + slack(a.box) + slack(b.box));
}

// Whether two placed meshes may be within `cutoff_for` of them: their world
// boxes, then their roots' rectangle swept spheres, a lower bound on their
// distance, as coal's distance traversal prunes. False only when they can't.
// Worth up to 7% of a bounded query between convex solids, and nothing
// between meshes (2026-11-12, the same three robots, answers identical)
bool may_be_within(const Placed& a, const Placed& b, double cutoff) {
    if (a.mesh->empty() || b.mesh->empty() || box_gap(a.box, b.box) > cutoff) {
        return false;
    }
    if (cutoff == std::numeric_limits<double>::max()) {
        return true;
    }
    const RelativePose pose(a, b);
    return coal::distance(pose.rotation, pose.translation, a.mesh->root(), b.mesh->root()) <= cutoff;
}

// coal warm-starts every support search from the solver's last run (`set`
// keeps that), so each pair starts it afresh: no answer may depend on the
// pair before it, nor on how pairs fell across threads
template <typename Request>
void start_solver(coal::GJKSolver& solver, const Request& request) {
    solver.set(request);
    solver.support_func_cached_guess = coal::support_func_guess_t::Zero();
}

// Two meshes' triangles against each other: their triangles are tested in
// the first's frame, the second's carried there, and the boxes of their
// hierarchies in the second's
struct SurfacePair : RelativePose {
    const Model* first;
    const Model* second;
    const coal::Transform3s* first_pose;
    const coal::Transform3s* second_pose;

    SurfacePair(const Placed& a, const Placed& b)
        : RelativePose(a, b),
          first(&a.mesh->model()),
          second(&b.mesh->model()),
          first_pose(&a.transform),
          second_pose(&b.transform) {}
};

using HierarchyNode = coal::BVNode<coal::OBBRSS>;

// A node of each of two meshes' hierarchies that a walk of both has yet to
// visit together, and for a walk that measures, a lower bound on how far
// apart they are
struct NodePair {
    unsigned first = 0;
    unsigned second = 0;
    double apart = 0.0;
};
// the pairs a walk has yet to visit, last in first out: one per chunk of
// instance pairs, which each walk starts over, so a walk allocates nothing
// once it has grown and a deep hierarchy costs heap, not the thread's stack
using NodePairs = std::vector<NodePair>;

// The two pairs of nodes a walk goes on to from a pair that aren't both
// leaves, as coal's traversals choose them: the halves of the first's node,
// unless it is a leaf or its box the smaller, then of the second's
std::array<NodePair, 2> halves_of(const HierarchyNode& first_node, unsigned first, const HierarchyNode& second_node,
                                  unsigned second) {
    if (second_node.isLeaf() || (!first_node.isLeaf() && first_node.bv.size() > second_node.bv.size())) {
        const auto left = static_cast<unsigned>(first_node.leftChild());
        return {{{left, second, 0.0}, {left + 1, second, 0.0}}};
    }
    const auto left = static_cast<unsigned>(second_node.leftChild());
    return {{{first, left, 0.0}, {first, left + 1, 0.0}}};
}

// one of a model's triangles: its three corners, in the model's frame
std::array<coal::Vec3s, 3> corners_of(const Model& model, int face) {
    const coal::Triangle32& triangle = (*model.tri_indices)[static_cast<std::size_t>(face)];
    const std::vector<coal::Vec3s>& vertices = *model.vertices;
    return {vertices[triangle[0]], vertices[triangle[1]], vertices[triangle[2]]};
}

// Two crossing triangles as a contact, both given in the scene's frame, the
// way a contact between two solids is described: the direction is the
// first's normal, the distance how far the second reaches below the first's
// plane, negated, and both witnesses are one point they share: the mean of
// where each one's edges pass through the other, or of all six corners when
// no edge does (two triangles in one plane)
void crossing_contact(const std::array<coal::Vec3s, 3>& first, const std::array<coal::Vec3s, 3>& second,
                      std::array<coal::Vec3s, 2>& witnesses, coal::Vec3s& normal, double& distance) {
    normal = (first[1] - first[0]).cross(first[2] - first[0]).normalized();
    distance = -std::max(
        {(first[0] - second[0]).dot(normal), (first[0] - second[1]).dot(normal), (first[0] - second[2]).dot(normal)});
    coal::Vec3s passing = coal::Vec3s::Zero();
    int passes = 0;
    for (const auto& [edges, face] : {std::tie(first, second), std::tie(second, first)}) {
        const coal::Vec3s face_normal = (face[1] - face[0]).cross(face[2] - face[0]);
        for (std::size_t corner = 0; corner < 3; corner++) {
            const coal::Vec3s& from = edges[corner];
            const coal::Vec3s along = edges[(corner + 1) % 3] - from;
            const double slope = face_normal.dot(along);
            // an edge along the face's plane, or as good as, passes through nowhere
            if (std::abs(slope) <=
                std::numeric_limits<double>::epsilon() * std::max(face_normal.norm() * along.norm(), 1.0)) {
                continue;
            }
            const double reach = face_normal.dot(face[0] - from) / slope;
            if (reach < 0 || reach > 1) {
                continue;  // the plane is past one of the edge's ends
            }
            const coal::Vec3s through = from + (reach * along);
            // within the face: outside none of its three edges
            bool within = true;
            for (std::size_t side = 0; side < 3; side++) {
                const coal::Vec3s outward = (face[(side + 1) % 3] - face[side]).cross(through - face[side]);
                within = within && !(face_normal.dot(outward) < 0);
            }
            if (within) {
                passing += through;
                passes++;
            }
        }
    }
    witnesses[0] = witnesses[1] =
        passes > 0 ? coal::Vec3s(passing / static_cast<double>(passes))
                   : coal::Vec3s((first[0] + first[1] + first[2] + second[0] + second[1] + second[2]) / 6.0);
}

// Whether two triangles of a pair of surfaces touch or come within the
// request's margin: a contact in `result` when they do and it has room.
// Asked only whether they touch, two triangles with area are tested in
// closed form; any others are measured exactly, and described when the
// request wants contacts
void collide_triangles(const SurfacePair& pair, int first_face, int second_face, const coal::CollisionRequest& request,
                       coal::CollisionResult& result) {
    const std::array<coal::Vec3s, 3> p = corners_of(*pair.first, first_face);
    const std::array<coal::Vec3s, 3> q = corners_of(*pair.second, second_face);
    const std::array<coal::Vec3s, 3> carried = {coal::Vec3s((pair.rotation * q[0]) + pair.translation),
                                                coal::Vec3s((pair.rotation * q[1]) + pair.translation),
                                                coal::Vec3s((pair.rotation * q[2]) + pair.translation)};
    // of a contact nobody asked to have described, only that there is one is read
    std::array<coal::Vec3s, 2> witnesses = {coal::Vec3s::Zero(), coal::Vec3s::Zero()};
    coal::Vec3s normal = coal::Vec3s::Zero();
    double distance = 0.0;
    if (!request.enable_contact && request.security_margin == 0 && (p[1] - p[0]).cross(p[2] - p[0]).squaredNorm() > 0 &&
        (q[1] - q[0]).cross(q[2] - q[0]).squaredNorm() > 0) {
        if (!trimkit::triangles_share_a_point({p[0].data(), p[1].data(), p[2].data()},
                                              {carried[0].data(), carried[1].data(), carried[2].data()})) {
            return;
        }
    } else {
        const double squared =
            coal::TriangleDistance::sqrTriDistance(p.data(), carried.data(), witnesses[0], witnesses[1]);
        if (squared > 0) {
            // apart: its closest points, found in the first's frame, in the scene's
            distance = std::sqrt(squared);
            witnesses = {pair.first_pose->transform(witnesses[0]), pair.first_pose->transform(witnesses[1])};
            normal = (witnesses[1] - witnesses[0]) / distance;
        } else if (request.enable_contact) {
            crossing_contact(
                {pair.first_pose->transform(p[0]), pair.first_pose->transform(p[1]), pair.first_pose->transform(p[2])},
                {pair.second_pose->transform(q[0]), pair.second_pose->transform(q[1]),
                 pair.second_pose->transform(q[2])},
                witnesses, normal, distance);
        }
        if (!(distance - request.security_margin <= request.collision_distance_threshold)) {
            return;  // farther apart than the margin
        }
    }
    if (result.numContacts() < request.num_max_contacts) {
        result.addContact(coal::Contact(pair.first, pair.second, first_face, second_face, witnesses[0], witnesses[1],
                                        normal, distance));
    }
}

// Every contact the request asks for between two surfaces' triangles, into
// `result`: coal's collision recursion (traversal_recurse.cpp) in its order,
// written out for these hierarchies alone, so nothing in it is a virtual
// call. A pair of nodes whose oriented boxes are apart by more than the
// margin holds no contact; a pair of leaves is two triangles
void collide_surfaces(const SurfacePair& pair, const coal::CollisionRequest& request, NodePairs& pending,
                      coal::CollisionResult& result) {
    pending.assign(1, NodePair{});  // the two roots
    while (!pending.empty() && result.numContacts() < request.num_max_contacts) {
        const NodePair next = pending.back();
        pending.pop_back();
        const HierarchyNode& first_node = pair.first->getBV(next.first);
        const HierarchyNode& second_node = pair.second->getBV(next.second);
        if (first_node.isLeaf() && second_node.isLeaf()) {
            collide_triangles(pair, first_node.primitiveId(), second_node.primitiveId(), request, result);
            continue;
        }
        if (!boxes_apart(second_node.bv.obb, first_node.bv.obb, pair.back_rotation, pair.back_translation, request)) {
            const std::array<NodePair, 2> halves = halves_of(first_node, next.first, second_node, next.second);
            pending.push_back(halves[1]);
            pending.push_back(halves[0]);
        }
    }
}

// the distance between two triangles of a pair of surfaces, kept in `result`
// with its closest points (in the first's frame) when it is the least so far
void measure_triangles(const SurfacePair& pair, int first_face, int second_face, coal::DistanceResult& result) {
    const std::array<coal::Vec3s, 3> p = corners_of(*pair.first, first_face);
    const std::array<coal::Vec3s, 3> q = corners_of(*pair.second, second_face);
    std::array<coal::Vec3s, 2> closest{};
    const double distance = std::sqrt(coal::TriangleDistance::sqrTriDistance(p.data(), q.data(), pair.rotation,
                                                                             pair.translation, closest[0], closest[1]));
    if (distance < result.min_distance) {
        result.min_distance = distance;
        result.b1 = first_face;
        result.b2 = second_face;
        result.nearest_points = closest;
    }
}

// The least distance between two surfaces' triangles under what `result`
// starts at, into it: coal's distance recursion in its order, as
// `collide_surfaces` is its collision one. It starts from the first triangle
// of each; a pair of nodes whose rectangle swept spheres are no nearer than
// the closest triangles so far holds nothing closer, and of two halves the
// nearer is walked first
void measure_surfaces(const SurfacePair& pair, NodePairs& pending, coal::DistanceResult& result) {
    measure_triangles(pair, 0, 0, result);
    // the two roots, which coal walks whatever is known
    pending.assign(1, NodePair{0, 0, -std::numeric_limits<double>::infinity()});
    while (!pending.empty()) {
        const NodePair next = pending.back();
        pending.pop_back();
        if (next.apart >= result.min_distance) {
            continue;
        }
        const HierarchyNode& first_node = pair.first->getBV(next.first);
        const HierarchyNode& second_node = pair.second->getBV(next.second);
        if (first_node.isLeaf() && second_node.isLeaf()) {
            measure_triangles(pair, first_node.primitiveId(), second_node.primitiveId(), result);
            continue;
        }
        std::array<NodePair, 2> halves = halves_of(first_node, next.first, second_node, next.second);
        for (NodePair& half : halves) {
            half.apart = coal::distance(pair.rotation, pair.translation, pair.first->getBV(half.first).bv,
                                        pair.second->getBV(half.second).bv);
        }
        const std::size_t nearer = halves[1].apart < halves[0].apart ? 1 : 0;
        pending.push_back(halves[1 - nearer]);
        pending.push_back(halves[nearer]);
    }
}

// Every contact the request asks for between a mesh's triangles and a convex
// solid, into the node's result: coal's collision recursion down the mesh's
// hierarchy, in its order, with the node's tests named outright so none is a
// virtual call. A node whose box is apart from the solid's holds no contact;
// a leaf is a triangle, for GJK
void collide_surface_solid(const MeshConvexCollision& node, NodePairs& pending) {
    // the scene's frame, where the solid's box is, into the mesh's
    const coal::Matrix3s back_rotation = node.tf1.getRotation().transpose();
    const coal::Vec3s back_translation = -(back_rotation * node.tf1.getTranslation());
    pending.assign(1, NodePair{});  // the root
    coal::Scalar lower = 0;
    while (!pending.empty() && !node.canStop()) {
        const unsigned at = pending.back().first;
        pending.pop_back();
        const HierarchyNode& surface_node = node.model1->getBV(at);
        if (surface_node.isLeaf()) {
            node.MeshConvexCollision::leafCollides(at, 0, lower);
        } else if (!boxes_apart(surface_node.bv.obb, node.model2_bv.obb, back_rotation, back_translation,
                                node.request)) {
            const auto left = static_cast<unsigned>(surface_node.leftChild());
            pending.push_back({left + 1, 0, 0.0});
            pending.push_back({left, 0, 0.0});
        }
    }
}

// The least distance between a mesh's triangles and a convex solid under
// what the node's result starts at, into it: coal's distance recursion down
// the mesh's hierarchy, as `collide_surface_solid` is its collision one and
// as `measure_surfaces` walks two
void measure_surface_solid(MeshConvexDistance& node, NodePairs& pending) {
    node.MeshConvexDistance::preprocess();  // the mesh's first triangle
    pending.assign(1, NodePair{0, 0, -std::numeric_limits<double>::infinity()});
    while (!pending.empty()) {
        const NodePair next = pending.back();
        pending.pop_back();
        if (node.MeshConvexDistance::canStop(next.apart)) {
            continue;
        }
        const HierarchyNode& surface_node = node.model1->getBV(next.first);
        if (surface_node.isLeaf()) {
            node.MeshConvexDistance::leafComputeDistance(next.first, 0);
            continue;
        }
        const auto left = static_cast<unsigned>(surface_node.leftChild());
        std::array<NodePair, 2> halves = {{{left, 0, 0.0}, {left + 1, 0, 0.0}}};
        for (NodePair& half : halves) {
            half.apart = node.MeshConvexDistance::BVDistanceLowerBound(half.first, 0);
        }
        const std::size_t nearer = halves[1].apart < halves[0].apart ? 1 : 0;
        pending.push_back(halves[1 - nearer]);
        pending.push_back(halves[nearer]);
    }
}

// Whether two placed meshes touch (or come within the request's margin):
// GJK/EPA between two convex solids, a mesh's triangles against a convex
// solid, or triangles against triangles. `result` and `pending` are the
// caller's, reused.
bool collide_pair(const Placed& a, const Placed& b, const coal::CollisionRequest& request, coal::GJKSolver& solver,
                  NodePairs& pending, coal::CollisionResult& result) {
    result.clear();
    const Convex* solid_a = a.mesh->convex();
    const Convex* solid_b = b.mesh->convex();
    if (solid_a != nullptr && solid_b != nullptr) {
        start_solver(solver, request);
        // GJK starts between the two boxes' centers, as MuJoCo's between its
        // geoms', not along coal's (1, 0, 0): the pair's own data, so as
        // deterministic, and one support step tells most separated pairs
        // apart. Only here, where both shapes have a box (a triangle has none)
        solver.gjk_initial_guess = coal::GJKInitialGuess::BoundingVolumeGuess;
        return coal::ShapeShapeCollide<coal::ConvexBase32, coal::ConvexBase32>(
                   solid_a, a.transform, solid_b, b.transform, &solver, request, result) > 0;
    }
    if (solid_a != nullptr || solid_b != nullptr) {
        const Placed& surface = solid_a != nullptr ? b : a;
        const Placed& solid = solid_a != nullptr ? a : b;
        start_solver(solver, request);
        MeshConvexCollision node(request);
        coal::initialize(node, surface.mesh->model(), surface.transform, solid.mesh->convex()->base(), solid.transform,
                         &solver, result);
        collide_surface_solid(node, pending);
        return result.isCollision();
    }
    collide_surfaces(SurfacePair(a, b), request, pending, result);
    return result.isCollision();
}

// a pair farther apart than asked about: infinitely far, nowhere
void write_far(CollisionRow* row) {
    constexpr double NOTHING = std::numeric_limits<double>::quiet_NaN();
    row->faces[0] = row->faces[1] = coal::Contact::NONE;
    row->distance = std::numeric_limits<double>::infinity();
    std::fill(row->points, row->points + 6, NOTHING);
    std::fill(row->normal, row->normal + 3, NOTHING);
}

// What coal measured or found for a pair, in the pair's (a, b) order: coal
// measures from its first shape, which is b when `swapped` (a convex a against
// a mesh b, whose surface goes first), so its faces and witness points trade
// places and its normal, from its first shape toward its second, turns around
void write_witness(bool swapped, std::int64_t first_face, std::int64_t second_face,
                   const std::array<coal::Vec3s, 2>& witnesses, const coal::Vec3s& normal, double distance,
                   CollisionRow* row) {
    row->faces[0] = swapped ? second_face : first_face;
    row->faces[1] = swapped ? first_face : second_face;
    row->distance = distance;
    const double flip = swapped ? -1.0 : 1.0;
    for (Eigen::Index axis = 0; axis < 3; axis++) {
        row->points[axis] = witnesses[swapped ? 1 : 0][axis];
        row->points[3 + axis] = witnesses[swapped ? 0 : 1][axis];
        row->normal[axis] = flip * normal[axis];
    }
}

// whether coal puts b first for this pair: a convex a against a mesh b
bool swapped_for(const Placed& a, const Placed& b) {
    return a.mesh->convex() != nullptr && b.mesh->convex() == nullptr;
}

// The distance between two placed meshes, its closest points (a's, then b's)
// and the unit direction from a toward b. Signed when a convex solid is one
// side; between surfaces 0 once they touch, with no direction then. A pair
// farther apart than `upper_bound` is left as it is, infinitely far with no
// points or direction, and coal stops measuring it as soon as it can tell:
// GJK by its own early stop, a hierarchy by never descending into boxes
// farther than the closest distance so far, which starts at `cutoff`
// (`cutoff_for` the bound): neither stops on a pair exactly that far.
void distance_pair(const Placed& a, const Placed& b, const coal::DistanceRequest& request, double upper_bound,
                   double cutoff, coal::GJKSolver& solver, NodePairs& pending, coal::DistanceResult& result,
                   CollisionRow* row) {
    result.clear();
    const Convex* solid_a = a.mesh->convex();
    const Convex* solid_b = b.mesh->convex();
    // coal measures from its first shape: a, unless a convex a goes second
    const bool swapped = swapped_for(a, b);
    double measured = 0.0;
    if (solid_a != nullptr && solid_b != nullptr) {
        start_solver(solver, request);
        solver.gjk_initial_guess = coal::GJKInitialGuess::BoundingVolumeGuess;  // as collide_pair
        solver.distance_upper_bound = cutoff;
        measured = coal::ShapeShapeDistance<coal::ConvexBase32, coal::ConvexBase32>(
            solid_a, a.transform, solid_b, b.transform, &solver, request, result);
        if (solver.gjk.status == coal::details::GJK::NoCollisionEarlyStopped) {
            write_far(row);  // proven farther than the bound
            return;
        }
    } else if (solid_a != nullptr || solid_b != nullptr) {
        const Placed& surface = swapped ? b : a;
        const Placed& solid = swapped ? a : b;
        start_solver(solver, request);
        result.min_distance = cutoff;
        MeshConvexDistance node;
        coal::initialize(node, surface.mesh->model(), surface.transform, solid.mesh->convex()->base(), solid.transform,
                         &solver, request, result);
        measure_surface_solid(node, pending);
        measured = result.min_distance;
    } else {
        result.min_distance = cutoff;
        measure_surfaces(SurfacePair(a, b), pending, result);
        measured = result.min_distance;
        if (measured < cutoff) {
            // the closest points, found in a's frame, in the scene's, and
            // the direction between them
            result.nearest_points = {a.transform.transform(result.nearest_points[0]),
                                     a.transform.transform(result.nearest_points[1])};
            result.normal = result.nearest_points[1] - result.nearest_points[0];
            result.normal = measured > 0.0 ? coal::Vec3s(result.normal / measured)
                                           : coal::Vec3s::Constant(std::numeric_limits<double>::quiet_NaN());
        }
    }
    if (measured > upper_bound) {
        write_far(row);
        return;
    }
    write_witness(swapped, result.b1, result.b2, result.nearest_points, result.normal, measured, row);
}

// collects every pair of objects whose boxes overlap, as (lower, higher) instance rows
struct Candidates final : coal::CollisionCallBackBase {
    std::vector<std::array<std::int64_t, 2>> pairs;
    bool collide(coal::CollisionObject* a, coal::CollisionObject* b) override {
        // each object's user data is its instance's row, a real int64
        const std::int64_t i = *static_cast<const std::int64_t*>(a->getUserData());
        const std::int64_t j = *static_cast<const std::int64_t*>(b->getUserData());
        pairs.push_back({std::min(i, j), std::max(i, j)});
        return false;  // keep going: every candidate is wanted
    }
};

// The scene's box around `mesh` as `pose` places it. Its box bounds
// the mesh twice, carried into the scene by rotating each center and taking
// half extents through the absolute values of the rotated axes (Arvo): from
// the vertices' box, and from the hierarchy's root oriented box. Either bounds
// it, so their overlap does: the oriented box is far tighter for a mesh lying
// diagonally in its own frame, and looser for a cube, whose principal axes
// are arbitrary
trimkit::PointBounds box_around(const CollisionMesh& mesh, const coal::Transform3s& pose) {
    const coal::Matrix3s& rotation = pose.getRotation();
    const coal::Vec3s& translation = pose.getTranslation();
    // a mesh without faces never touches anything: a point where it is placed
    trimkit::PointBounds corners = {{translation[0], translation[1], translation[2]},
                                    {translation[0], translation[1], translation[2]}};
    if (mesh.empty()) {
        return corners;
    }
    // The vertices' box carried corner by corner, as tinybvh carries
    // a ray scene's: a box rebuilt from a center and half extent
    // loses its small end beside a far one ([-1, 1e17] would start
    // at 0), and an identity placement here is exact. Then narrowed
    // by the oriented root box, which coal holds as a center and half
    // extent, so it is padded by its own rounding first
    const trimkit::PointBounds& vertex = mesh.corners();
    const coal::OBB& oriented = mesh.bounds();
    const coal::Vec3s oriented_center = (rotation * oriented.To) + translation;
    const coal::Matrix3s oriented_axes = rotation * oriented.axes;
    for (Eigen::Index r = 0; r < 3; r++) {
        double low = translation[r];
        double high = translation[r];
        for (Eigen::Index c = 0; c < 3; c++) {
            const double from = rotation(r, c) * vertex.lowest[c];
            const double to = rotation(r, c) * vertex.highest[c];
            low += std::min(from, to);
            high += std::max(from, to);
        }
        const double oriented_half = oriented_axes.row(r).cwiseAbs().dot(oriented.extent);
        const double rounding = trimkit::BOX_SLACK * (std::abs(oriented_center[r]) + oriented_half);
        const auto axis = static_cast<std::size_t>(r);
        corners.lowest[axis] = std::max(oriented_center[r] - oriented_half - rounding, low);
        corners.highest[axis] = std::min(oriented_center[r] + oriented_half + rounding, high);
    }
    return corners;
}

// `keep(i, mesh, pose, corners)` for every instance a query names, on the
// pool: read, refused unless rigid, and placed, its box's corners in range.
// Each is read as it is placed, never all of them copied first: beside what a
// query keeps, that copy was enough for glibc to give the memory back after
// every call and fault it all in again at the next (2026-12-29: 2,100 faults)
template <typename Keep>
void place_each(const std::vector<std::unique_ptr<CollisionMesh>>& meshes, const trimkit::InstanceArrays& instances,
                std::size_t count, const Keep& keep) {
    constexpr std::size_t BLOCK = 64;  // a few microseconds of them
    trimkit::check_in_blocks(
        count,
        [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; i++) {
                double m[16];
                const CollisionMesh& mesh = *meshes[trimkit::read_instance(instances, i, meshes.size(), m)];
                if (!trimkit::is_rigid(m)) {
                    trimkit::refuse("instance_matrices must be rigid: instance " + std::to_string(i) +
                                    " rotates by a matrix that isn't a rotation");
                }
                coal::Matrix3s rotation;
                rotation << m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10];
                const coal::Transform3s pose(rotation, coal::Vec3s(m[3], m[7], m[11]));
                const trimkit::PointBounds corners = box_around(mesh, pose);
                trimkit::refuse_placed_beyond(corners.lowest, corners.highest, i);
                keep(i, mesh, pose, corners);
            }
        },
        BLOCK);
}

// every instance placed, each made by the thread that places it
std::vector<trimkit::Unset<Placed>> place_all(const std::vector<std::unique_ptr<CollisionMesh>>& meshes,
                                              const trimkit::InstanceArrays& instances) {
    std::vector<trimkit::Unset<Placed>> placed(trimkit::count_instances(instances, meshes.size()));
    Placed* out = trimkit::elements(placed);
    place_each(meshes, instances, placed.size(),
               [&](std::size_t i, const CollisionMesh& mesh, const coal::Transform3s& pose,
                   const trimkit::PointBounds& corners) {
                   std::array<double, 6> box{};
                   trimkit::center_half(corners.lowest, corners.highest, box.data());
                   new (out + i) Placed{&mesh, pose, box};
               });
    return placed;
}

// the pairs a query names of its `count` instances, copied and the copy
// checked: each in range before it is cast, so a 32-bit size_t never wraps
// one into it
std::vector<trimkit::Unset<std::int64_t>> read_pairs(const trimkit::InstancePairs& pairs, std::size_t count) {
    std::vector<trimkit::Unset<std::int64_t>> copy(2 * pairs.count);
    std::int64_t* rows = trimkit::elements(copy);
    trimkit::check_in_blocks(pairs.count, [&](std::size_t begin, std::size_t end) {
        std::copy(pairs.rows + (2 * begin), pairs.rows + (2 * end), rows + (2 * begin));
        for (std::size_t p = begin; p < end; p++) {
            const std::int64_t a = rows[2 * p];
            const std::int64_t b = rows[(2 * p) + 1];
            if (!trimkit::indexes(a, count) || !trimkit::indexes(b, count)) {
                trimkit::refuse("pairs names an instance out of range at row " + std::to_string(p));
            }
            if (a == b) {
                trimkit::refuse("pairs names one instance twice at row " + std::to_string(p));
            }
        }
    });
    return copy;
}

// Every pair of instances whose boxes may come within `margin`, as ascending
// (i < j) rows: coal's dynamic AABB tree, built for this query alone over
// the placed boxes (each grown by half the margin and by its slack), so
// nothing about the scene changes and threads never share it
std::vector<trimkit::Unset<std::int64_t>> overlapping(const Placed* placed, std::size_t count, double margin) {
    std::vector<coal::CollisionObject> objects;
    objects.reserve(count);
    // as many as there could be, written by index, then cut to those kept
    std::vector<coal::CollisionObject*> registered(count);
    std::size_t kept = 0;
    std::vector<std::int64_t> rows_of(count);
    std::iota(rows_of.begin(), rows_of.end(), std::int64_t{0});
    for (std::size_t i = 0; i < count; i++) {
        if (placed[i].mesh->empty()) {
            continue;  // a mesh without faces never touches anything
        }
        // the geometry's own box is never computed: these are the boxes
        coal::CollisionObject& object =
            objects.emplace_back(placed[i].mesh->shared_model(), placed[i].transform, false);
        object.setUserData(&rows_of[i]);
        const std::array<double, 6>& box = placed[i].box;
        for (Eigen::Index axis = 0; axis < 3; axis++) {
            const double half = box[3 + static_cast<std::size_t>(axis)] + (margin / 2.0) + slack(box);
            object.getAABB().min_[axis] = box[static_cast<std::size_t>(axis)] - half;
            object.getAABB().max_[axis] = box[static_cast<std::size_t>(axis)] + half;
        }
        registered[kept++] = &object;
    }
    registered.resize(kept);
    Candidates candidates;
    if (registered.size() > 1) {
        coal::DynamicAABBTreeArrayCollisionManager tree;
        tree.registerObjects(registered);
        tree.setup();
        tree.collide(&candidates);
    }
    // in ascending order, so answers never depend on the tree's shape.
    // Each is a candidate only: `may_touch` holds it to the margin, as it
    // holds the explicit pairs
    std::sort(candidates.pairs.begin(), candidates.pairs.end());
    std::vector<trimkit::Unset<std::int64_t>> rows(2 * candidates.pairs.size());
    for (std::size_t p = 0; p < candidates.pairs.size(); p++) {
        std::copy_n(candidates.pairs[p].data(), 2, trimkit::elements(rows) + (2 * p));
    }
    return rows;
}

}  // namespace

bool trimkit::triangles_share_a_point(const std::array<const double*, 3>& first,
                                      const std::array<const double*, 3>& second) {
    using Corner = Eigen::Map<const coal::Vec3s>;
    // from the first's first corner, which then projects to 0 along anything
    const coal::Vec3s a = Corner(first[1]) - Corner(first[0]);
    const coal::Vec3s b = Corner(first[2]) - Corner(first[0]);
    const std::array<coal::Vec3s, 3> q = {coal::Vec3s(Corner(second[0]) - Corner(first[0])),
                                          coal::Vec3s(Corner(second[1]) - Corner(first[0])),
                                          coal::Vec3s(Corner(second[2]) - Corner(first[0]))};
    // whether the corners of each project along `axis` to intervals that don't meet
    const auto apart_along = [&](const coal::Vec3s& axis) {
        const auto [first_low, first_high] = std::minmax({0.0, axis.dot(a), axis.dot(b)});
        const auto [second_low, second_high] = std::minmax({axis.dot(q[0]), axis.dot(q[1]), axis.dot(q[2])});
        return first_low > second_high || second_low > first_high;
    };
    const std::array<coal::Vec3s, 3> first_edges = {a, coal::Vec3s(b - a), coal::Vec3s(-b)};
    const std::array<coal::Vec3s, 3> second_edges = {coal::Vec3s(q[1] - q[0]), coal::Vec3s(q[2] - q[1]),
                                                     coal::Vec3s(q[0] - q[2])};
    const coal::Vec3s first_normal = first_edges[0].cross(first_edges[1]);
    const coal::Vec3s second_normal = second_edges[0].cross(second_edges[1]);
    if (apart_along(first_normal) || apart_along(second_normal)) {
        return false;
    }
    // each edge of one with each edge of the other, nine pairs
    for (std::size_t pair = 0; pair < 9; pair++) {
        if (apart_along(first_edges[pair / 3].cross(second_edges[pair % 3]))) {
            return false;
        }
    }
    // two triangles in one plane, which none of the above tells apart: by
    // each edge's direction within its own triangle's plane
    for (std::size_t edge = 0; edge < 3; edge++) {
        if (apart_along(first_edges[edge].cross(first_normal)) ||
            apart_along(second_edges[edge].cross(second_normal))) {
            return false;
        }
    }
    return true;
}

trimkit::CollisionMeshes::CollisionMeshes(const std::vector<CollisionMeshInput>& meshes) {
    meshes_.resize(meshes.size());
    for (std::size_t i = 0; i < meshes.size(); i++) {
        // a convex mesh is taken at its word: coal measures it as a solid,
        // walking its faces' edges to the vertex farthest along each
        // direction, so it needs faces, but whether they bound a convex
        // solid is the caller's promise to keep (an untrue one gives wrong
        // distances, never a crash)
        if (meshes[i].convex && meshes[i].face_count == 0) {
            refuse("meshes[" + std::to_string(i) + "] is convex, so it needs faces");
        }
        meshes_[i] = std::make_unique<CollisionMesh>(meshes[i]);
    }
}

trimkit::CollisionMeshes::~CollisionMeshes() = default;

bool trimkit::CollisionMeshes::convex(std::size_t mesh) const { return meshes_[mesh]->convex() != nullptr; }

void trimkit::CollisionMeshes::as_given(std::size_t mesh, std::vector<double>* vertices,
                                        std::vector<std::int64_t>* faces) const {
    meshes_[mesh]->as_given(vertices, faces);
}

std::vector<trimkit::Unset<double>> trimkit::CollisionMeshes::boxes(const InstanceArrays& instances) const {
    const std::size_t count = count_instances(instances, meshes_.size());
    std::vector<Unset<double>> boxes(6 * count);
    place_each(meshes_, instances, count,
               [&](std::size_t i, const CollisionMesh& /*mesh*/, const coal::Transform3s& /*pose*/,
                   const PointBounds& corners) {
                   std::copy_n(corners.lowest, 3, elements(boxes) + (6 * i));
                   std::copy_n(corners.highest, 3, elements(boxes) + (6 * i) + 3);
               });
    return boxes;
}

void trimkit::CollisionMeshes::collides(const InstanceArrays& instances, const std::optional<InstancePairs>& pairs,
                                        double margin, std::int64_t maximum_contacts, const parallel::Stop& stop,
                                        std::vector<Unset<std::int64_t>>* touching, CollisionColumns* contacts) const {
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): negated, so NaN is refused too
    if (!(margin >= 0.0 && margin <= COORDINATE_LIMIT)) {
        refuse(std::string("margin must be at least 0 and within ") + COORDINATE_LIMIT_TEXT);
    }
    if (maximum_contacts < 1) {
        refuse("maximum_contacts must be at least 1");
    }
    const std::vector<Unset<Placed>> held = place_all(meshes_, instances);
    const Placed* placed = elements(held);
    // the pairs to test: the given rows, or the boxes' candidates
    const std::vector<Unset<std::int64_t>> named =
        pairs ? read_pairs(*pairs, held.size()) : overlapping(placed, held.size(), margin);
    const std::int64_t* rows = elements(named);
    const std::size_t pair_count = named.size() / 2;
    coal::CollisionRequest request(contacts != nullptr ? coal::CONTACT : coal::NO_REQUEST,
                                   contacts != nullptr ? at_most(maximum_contacts) : 1);
    request.security_margin = margin;
    // GJK stops at the first plane that separates a pair by more than the
    // margin (`set` raises this bound to it): coal's default bound is
    // infinite, which measured every separated pair's distance in full
    request.distance_upper_bound = 0;
    // one pass: each pair culled, then tested, and `keep(p, a, b, result, kept)`
    // for those that touch, so what it keeps is in pair order
    const auto gather_touching = [&](auto* found, const auto& keep) {
        gather_in_parallel(
            pair_count, found,
            [&](std::size_t begin, std::size_t end, auto& kept) {
                coal::GJKSolver solver;
                NodePairs pending;
                coal::CollisionResult result;
                for (std::size_t p = begin; p < end; p++) {
                    const Placed& a = placed[static_cast<std::size_t>(rows[2 * p])];
                    const Placed& b = placed[static_cast<std::size_t>(rows[(2 * p) + 1])];
                    if (may_touch(a, b, request) && collide_pair(a, b, request, solver, pending, result)) {
                        keep(p, a, b, result, kept);
                    }
                }
            },
            stop);
    };
    if (contacts == nullptr) {
        Gathered<std::int64_t> found;
        gather_touching(&found, [&](std::size_t p, const Placed& /*a*/, const Placed& /*b*/,
                                    const coal::CollisionResult& /*result*/, std::vector<std::int64_t>& kept) {
            kept.insert(kept.end(), rows + (2 * p), rows + (2 * p) + 2);
        });
        *touching = gathered_rows(found);
        return;
    }
    // every contact of each pair that touches, as many as `maximum_contacts`
    // per pair, as coal's contact request finds them: each pair's in coal's order
    Gathered<CollisionRow> found;
    gather_touching(&found, [&](std::size_t p, const Placed& a, const Placed& b, const coal::CollisionResult& result,
                                std::vector<CollisionRow>& kept) {
        const bool swapped = swapped_for(a, b);
        // coal signs two crossing triangles by how deep each reaches as a
        // solid, but a surface has no inside: two of them are 0 apart once
        // they touch, with no direction, as distance_pair measures them
        const bool surfaces = a.mesh->convex() == nullptr && b.mesh->convex() == nullptr;
        for (const coal::Contact& contact : result.getContacts()) {
            CollisionRow& row = kept.emplace_back();
            std::copy_n(rows + (2 * p), 2, row.pair);
            const bool crossing = surfaces && !(contact.penetration_depth > 0.0);
            const coal::Vec3s normal =
                crossing ? coal::Vec3s::Constant(std::numeric_limits<double>::quiet_NaN()) : contact.normal;
            write_witness(swapped, contact.b1, contact.b2, contact.nearest_points, normal,
                          crossing ? 0.0 : contact.penetration_depth, &row);
        }
    });
    *contacts = CollisionColumns(found.size());
    found.write([&](std::size_t offset, const CollisionRow* chunk, std::size_t count) {
        for (std::size_t r = 0; r < count; r++) {
            contacts->put(offset + r, chunk[r]);
        }
    });
}

trimkit::CollisionColumns trimkit::CollisionMeshes::distances(const InstanceArrays& instances,
                                                              const std::optional<InstancePairs>& pairs,
                                                              double upper_bound, const parallel::Stop& stop) const {
    if (!(upper_bound > 0.0)) {
        refuse("upper_bound must be positive");
    }
    const std::vector<Unset<Placed>> held = place_all(meshes_, instances);
    const Placed* placed = elements(held);
    const std::size_t count = held.size();
    // every pair is measured, so every pair is named: the given rows, or
    // each i < j in numpy.triu_indices order, found from where each row
    // of them starts rather than listed
    std::vector<Unset<std::int64_t>> named;
    std::vector<std::size_t> starts(pairs ? 0 : count);
    std::size_t pair_count = 0;
    if (pairs) {
        named = read_pairs(*pairs, count);
        pair_count = pairs->count;
    } else {
        // k(k - 1) / 2 of them: counted first, so the sum below can't wrap
        static_cast<void>(element_count(count, std::max<std::size_t>(count, 1) - 1));
        for (std::size_t i = 0; i < count; i++) {
            starts[i] = pair_count;
            pair_count += count - 1 - i;
        }
    }
    const std::int64_t* rows = elements(named);
    CollisionColumns measured(pair_count);
    const coal::DistanceRequest request;
    // one pass: each pair culled, then measured
    in_parallel(
        pair_count,
        [&](std::size_t begin, std::size_t end) {
            coal::GJKSolver solver;
            NodePairs pending;
            coal::DistanceResult result;
            // of every pair, the one before the range's first, to step on from:
            // its row is the last to start at or before `begin`
            std::size_t first = 0;
            std::size_t second = 0;
            if (!pairs) {
                first = static_cast<std::size_t>(std::upper_bound(starts.begin(), starts.end(), begin) -
                                                 starts.begin() - 1);
                second = first + (begin - starts[first]);
            }
            for (std::size_t p = begin; p < end; p++) {
                if (pairs) {
                    first = static_cast<std::size_t>(rows[2 * p]);
                    second = static_cast<std::size_t>(rows[(2 * p) + 1]);
                } else if (++second == count) {
                    first++;
                    second = first + 1;
                }
                CollisionRow row{};
                row.pair[0] = static_cast<std::int64_t>(first);
                row.pair[1] = static_cast<std::int64_t>(second);
                const Placed& a = placed[first];
                const Placed& b = placed[second];
                const double cutoff = cutoff_for(a, b, upper_bound);
                if (may_be_within(a, b, cutoff)) {
                    distance_pair(a, b, request, upper_bound, cutoff, solver, pending, result, &row);
                } else {
                    write_far(&row);
                }
                measured.put(p, row);
            }
        },
        stop);
    return measured;
}
