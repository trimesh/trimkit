import gc
import textwrap
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from helpers import (
    box,
    brute_force,
    check_boxes,
    first_hits,
    flatten,
    heap_in_use,
    in_plane_ray,
    nearest_rows,
    overlapping,
    ray_scene,
    run_python,
    same_answers,
    same_box_distances,
    sphere,
    transform,
)

import trimkit


def exact_t(vertices, triangle, origin, direction) -> Fraction:
    """
    The distance along a ray to a triangle's plane in exact arithmetic.
    """
    a, b, c = ([Fraction(x) for x in vertices[i]] for i in triangle)
    o, d = [Fraction(x) for x in origin], [Fraction(x) for x in direction]
    e1, e2 = [b[k] - a[k] for k in range(3)], [c[k] - a[k] for k in range(3)]
    n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]]
    return sum(n[k] * (a[k] - o[k]) for k in range(3)) / sum(n[k] * d[k] for k in range(3))


def meshes():
    rng = np.random.default_rng(0)
    vertices, faces = sphere(12, 24)
    soup = rng.uniform(-1, 1, (300, 3))
    yield "sphere", vertices, faces
    yield "soup", soup, np.arange(300, dtype=np.int64).reshape((-1, 3))
    # far from the origin, where float32 (Embree) has 8 m of resolution
    yield "offset", vertices + 1e8, faces


def scene_of(vertices, faces):
    """
    A single mesh as rays see it: a scene with one identity instance.
    """
    return ray_scene([(vertices, faces)])


def parameters(distances, directions):
    """
    Distances along each ray back in units of its direction, as brute force
    and exact arithmetic measure them.
    """
    return distances / np.linalg.norm(directions, axis=1)


@pytest.mark.parametrize("name, vertices, faces", list(meshes()))
def test_first_hits_match_brute_force(name, vertices, faces):
    rng = np.random.default_rng(1)
    center = vertices.mean(axis=0)
    # rays from a shell around the mesh at points scattered across it
    origins = center + rng.normal(size=(2000, 3)) * 3
    directions = center + rng.normal(size=(2000, 3)) * 0.6 - origins

    instances, faces_hit, distances = first_hits(scene_of(vertices, faces), origins, directions)
    t = parameters(distances, directions)
    every, _, _ = brute_force(vertices, faces, origins, directions)
    best = every.min(axis=1)
    miss = np.isinf(best)
    assert miss.any() and not miss.all()
    assert np.array_equal(faces_hit == -1, miss) and np.array_equal(instances == -1, miss)
    assert (instances[~miss] == 0).all()
    assert np.isinf(distances[miss]).all()
    # every distance is within a few ulp of the exact one to its triangle
    # (11 is the worst measured, even 1e8 from the origin, plus one for the
    # conversion to a true distance and back), which the reference here,
    # Moller-Trumbore in float64, only manages to about 100
    hit = np.nonzero(~miss)[0]
    eps = np.finfo(float).eps
    for i in hit[:: max(1, len(hit) // 300)]:
        exact = exact_t(vertices, faces[faces_hit[i]], origins[i], directions[i])
        assert abs(Fraction(t[i]) - exact) <= 20 * eps * abs(exact)
    # and it is the nearest hit, its triangle really hit there: a different
    # face from the brute force could only be a tie on a shared edge
    assert np.allclose(t[hit], best[hit], rtol=1e-12, atol=0)
    assert np.allclose(every[hit, faces_hit[hit]], t[hit], rtol=1e-12, atol=0)


def test_distances_are_true_distances():
    # directions of every length give the same hits at the same distance
    vertices, faces = sphere(20, 40)
    scene = scene_of(vertices, faces)
    rng = np.random.default_rng(2)
    origins = rng.normal(size=(500, 3))
    origins *= 4 / np.linalg.norm(origins, axis=1)[:, None]
    unit = -origins / np.linalg.norm(origins, axis=1)[:, None]
    _, faces_unit, d_unit = first_hits(scene, origins, unit)
    scaled = unit * rng.uniform(1e-3, 1e3, (500, 1))
    _, faces_scaled, d_scaled = first_hits(scene, origins, scaled)
    assert np.array_equal(faces_unit, faces_scaled)
    assert np.allclose(d_unit, d_scaled, rtol=1e-12, atol=0)
    # aimed at the center of a unit sphere from 4 away: exactly the nearest
    # triangle a brute force over every triangle finds
    assert np.allclose(d_unit, brute_force(vertices, faces, origins, unit)[0].min(axis=1), rtol=1e-12, atol=0)


def test_closed_mesh_is_watertight():
    # from inside a closed mesh, a ray aimed exactly at any vertex or the
    # middle of any edge must hit: with Moller-Trumbore, or with unpadded
    # traversal, about one in eight of these escaped through the cracks
    vertices, faces = sphere(40, 80)
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape((-1, 2))
    targets = np.vstack([vertices, vertices[edges].mean(axis=1)])
    scene = scene_of(vertices, faces)
    for origin in np.random.default_rng(0).uniform(-0.3, 0.3, (4, 3)):
        origins = np.tile(origin, (len(targets), 1))
        directions = targets - origin
        _, faces_hit, distances = first_hits(scene, origins, directions)
        assert (faces_hit >= 0).all()
        assert scene.intersect_any(origins, directions).all()
        # and on the way out each hits at most a hair past its target
        assert (parameters(distances, directions) <= 1 + 1e-9).all()


def test_empty_and_degenerate():
    vertices, faces = sphere(6, 8)
    origins, directions = np.zeros((3, 3)), np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, 1]])
    # no faces hits nothing, and a ray without a direction goes nowhere
    empty = scene_of(vertices, np.zeros((0, 3), dtype=np.int64))
    instances, faces_hit, distances = first_hits(empty, origins, directions)
    assert instances.tolist() == faces_hit.tolist() == [-1, -1, -1] and np.isinf(distances).all()
    assert not empty.intersect_any(origins, directions).any()
    assert all(len(a) == 0 for a in empty.intersect(origins, directions))
    scene = scene_of(vertices, faces)
    instances, faces_hit, distances = first_hits(scene, origins, directions)
    assert faces_hit[1] == -1 and faces_hit[0] >= 0 and faces_hit[2] >= 0
    assert scene.intersect_any(origins, directions).tolist() == [True, False, True]
    rays, *_ = scene.intersect(origins, directions)
    assert 1 not in rays


def test_bad_input():
    vertices, faces = sphere(6, 8)
    with pytest.raises(ValueError, match=r"meshes\[0\]\[1\] index a vertex out of range"):
        trimkit.RayScene([(vertices, faces + len(vertices))])
    for mesh in ((vertices,), (vertices, faces, faces), vertices):
        with pytest.raises(TypeError, match=r"meshes\[0\] must be a \(vertices, faces\) pair"):
            trimkit.RayScene([mesh])
    scene = scene_of(vertices, faces)
    for query in (scene.intersect, scene.intersect_any):
        with pytest.raises(ValueError, match="same number"):
            query(np.zeros((2, 3)), np.ones((3, 3)))


def test_mesh_owns_its_geometry():
    # a mesh copies its inputs: changing them afterwards changes nothing
    vertices, faces = sphere(8, 16)
    vertices, faces = vertices.copy(), faces.copy()
    scene = trimkit.RayScene([(vertices, faces)])
    before_boxes = scene.boxes().boxes()
    rays = np.array([[0, 0, 5.0]]), np.array([[0, 0, -1.0]])
    before = first_hits(scene, *rays)
    vertices[:] = 1e6
    faces[:] = 0
    after = first_hits(scene, *rays)
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
    assert np.array_equal(scene.boxes().boxes(), before_boxes)


def test_flat_mesh_with_spatial_splits():
    # over 100k triangles takes the spatial-split builder, and a flat grid
    # makes every node flat on z: that binned with 0 * inf, NaN cast to int
    # (UBSan aborts on it in the sanitizer build), until a vendored patch
    side = 230
    i, j = np.meshgrid(
        np.arange(side - 1, dtype=np.int64), np.arange(side - 1, dtype=np.int64), indexing="ij"
    )
    a = (i * side + j).ravel()
    faces = np.vstack(
        [np.column_stack([a, a + side, a + 1]), np.column_stack([a + 1, a + side, a + side + 1])]
    )
    assert len(faces) >= 100_000
    x, y = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float), indexing="ij")
    vertices = np.column_stack([x.ravel(), y.ravel(), np.zeros(side * side)])
    rng = np.random.default_rng(0)
    origins = np.column_stack([rng.uniform(0, side - 1, (5000, 2)), rng.uniform(1, 10, 5000)])
    _, faces_hit, distances = first_hits(
        scene_of(vertices, faces), origins, np.tile([0.0, 0.0, -1.0], (5000, 1))
    )
    # straight down onto z = 0, every ray lands at its own height to an ulp
    assert (faces_hit >= 0).all()
    assert (np.abs(distances - origins[:, 2]) <= np.spacing(origins[:, 2])).all()


def test_failed_spatial_split_keeps_its_faces():
    # the spatial-split builder gives up on a split that leaves every triangle
    # on one side, and makes a leaf of them: that leaf started where they had
    # been, not where the split had moved them, and lost faces, until a
    # vendored patch. Twelve triangles in two boxes, which no plane sorts by
    # centre, and a needle of no area past their end, one ulp off straight,
    # whose tip is counted as the far side and holds nothing
    pages = np.array(
        [[(0, 0, 0), (4, 0, 4), (0.5 + 0.5 * j, 13.75, 3.5 - 0.5 * j)] for j in range(6)]
        + [[(0, 3.5, 4), (4, 3.5, 0), (0.75 + 0.5 * j, 13.75, 0.75 + 0.5 * j)] for j in range(6)],
        dtype=float,
    )
    needle = np.array([(2.25, 0.25, 2.25), (2.25, 16, 2.25), (2.25, 16, 2.25)], dtype=float)
    # over 100k triangles takes that builder: the same cluster on a grid, far
    # apart, and at whole numbers so each is binned exactly as the others
    count = 100_000 // 13 + 1
    at = 64.0 * np.argwhere(np.ones((20, 20, 20), dtype=bool))[:count]
    pages = (at[:, None, None] + pages).reshape(-1, 3, 3)
    needles = at[:, None] + needle
    needles[:, 1:, 2] = np.nextafter(needles[:, 1:, 2], np.inf)
    vertices = np.concatenate([pages, needles]).reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)
    assert len(faces) >= 100_000
    # from just off the middle of each triangle, a ray at it hits it first
    normals = np.cross(pages[:, 1] - pages[:, 0], pages[:, 2] - pages[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    origins = pages.mean(axis=1) + normals / 1024
    _, faces_hit, _ = first_hits(scene_of(vertices, faces), origins, -normals)
    assert np.array_equal(faces_hit, np.arange(len(pages), dtype=np.int64))


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_tree_no_deeper_than_its_walks_stack(side):
    # tinybvh walks a tree with a stack of 128 nodes that nothing checks, and
    # its builders split as deep as the faces let them: a ray wrote past that
    # stack, and the spatial-split builder refused the mirrored mesh as too
    # deep, until a vendored patch made the node at that depth a leaf. Every
    # split here takes one sliver off the rest: each starts 2^-12 past the
    # last along x and all end together, so only the first's middle is short
    # of the node's, and a wide triangle past them keeps the rest's box large.
    # A thousand, so the stack is overrun by enough to fail unsanitized too
    count, thin, end = 1000, 2.0**-20, 1 - 2.0**-13
    start = np.arange(1.0, count + 2) * 2.0**-12
    corners = np.array([(0, -1, -1), (1, 1, -1), (1, -1, 1)], dtype=float)
    triangle = corners, np.arange(3, dtype=np.int64)[None]
    # the triangle placed as each sliver, and last as the wide one
    placed = np.tile(np.eye(4), (count + 1, 1, 1))
    placed[:, 0, 0], placed[:, 1, 1], placed[:, 2, 2] = side * (end - start), thin, thin
    placed[-1, [0, 1, 2], [0, 1, 2]] = side * (1 - start[-1]), 1, 1
    placed[:, 0, 3] = side * start
    index = np.zeros(count + 1, dtype=np.int64)
    # along x through every one of them, from past the wide one and back
    origins = np.array([(2 * side, -thin / 2, -thin / 2), (-side, -thin / 2, -thin / 2)])
    directions = np.array([(-side, 0, 0), (side, 0, 0)], dtype=float)
    crossed = np.concatenate([np.arange(count, -1, -1, dtype=np.int64), np.arange(count + 1, dtype=np.int64)])

    # a top level over the instances, then one mesh of them
    scene = ray_scene([triangle], placed, index)
    assert np.array_equal(scene.intersect(origins, directions, placed, index)[1], crossed)
    assert scene.intersect_any(origins, directions, placed, index).all()
    vertices, faces, _ = flatten([triangle], placed, index)
    scene = scene_of(vertices, faces)
    assert np.array_equal(scene.intersect(origins, directions)[2], crossed)
    assert scene.intersect_any(origins, directions).all()

    # over 100k triangles takes the spatial-split builder, where one wide
    # triangle is not worth a split: 100k of them in one box, which no plane
    # sorts, each a little behind the last, and one far off so that none of
    # this overlaps enough of the whole to be cut instead
    slivers, wide = vertices[:-3].reshape(-1, 3, 3), np.tile(vertices[-3:], (100_000, 1, 1))
    wide[:, 2, 0] -= side * 2.0**-30 * np.arange(len(wide), dtype=float)
    far = wide[:1] + np.array([1000 * side, 0, 0], dtype=float)
    vertices = np.concatenate([slivers, wide, far]).reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)
    _, faces_hit, _ = first_hits(scene_of(vertices, faces), origins, directions)
    assert np.array_equal(faces_hit, [count, 0])


def _transforms(rng, k):
    # random rotations, non-uniform scales and translations
    out = np.tile(np.eye(4), (k, 1, 1))
    for m in out:
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        m[:3, :3] = q * np.sign(np.diag(r)) * rng.uniform(0.3, 2.0, 3)
        m[:3, 3] = rng.uniform(-20, 20, 3)
    return out


def test_defaults_and_fast_path():
    # a bare query is each mesh once where it is: one identity instance,
    # traced without a top level, the same as spelling it out, and as two
    # instances that need one
    mesh = sphere(16, 32)
    rng = np.random.default_rng(5)
    origins = rng.normal(size=(3000, 3)) * 3
    directions = rng.normal(size=(3000, 3)) * 0.3 - origins
    far = np.eye(4)
    far[0, 3] = 1000.0  # a second instance well out of the way
    one, two = np.eye(4)[None], np.stack([np.eye(4), far])
    scene = ray_scene([mesh])
    check_boxes(scene, [mesh], two, np.array([0, 0], dtype=np.int64))
    assert len(scene) == 1
    for query in (scene.intersect, scene.intersect_any):
        expected = query(origins, directions)
        for placed in (
            (one, np.array([0], dtype=np.int64)),
            (one, None),
            (two, np.array([0, 0], dtype=np.int64)),
        ):
            assert same_answers(query(origins, directions, *placed), expected)
    # matrices alone default the meshes, one each
    pair = ray_scene([mesh, mesh], two)
    assert same_answers(
        first_hits(pair, origins, directions, two),
        first_hits(scene, origins, directions, two, np.zeros(2, np.int64)),
    )
    # and every way of spelling the same instances places them the same
    assert np.array_equal(scene.boxes().boxes(), scene.boxes(one, np.array([0], dtype=np.int64)).boxes())


def test_instances_convert_once():
    # a query's instances are viewed once: what converts (a list, float32
    # matrices) warns once per argument, though the scene first compares them
    # with the instances it remembers and then builds from them
    scene = trimkit.RayScene([box()])
    origins, directions = np.array([[0.5, 0.5, 5.0]]), np.array([[0.0, 0.0, -1.0]])
    matrices = np.tile(np.eye(4), (2, 1, 1))
    matrices[1, 0, 3] = 3.0
    scene.intersect_any(origins, directions, matrices, np.zeros(2, dtype=np.int64))
    moved = matrices.copy()
    moved[1, 0, 3] = 4.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hits = scene.intersect_any(origins, directions, moved.astype(np.float32), [0, 0])
    assert hits.tolist() == [True]
    assert sorted(str(w.message).split(":")[0] for w in caught) == ["instance_index", "instance_matrices"]


def test_remembered_instances_answer_the_same():
    # a scene builds a top level from exactly the instance arrays a query
    # gives and remembers the last: asking again, asking something else in
    # between, or changing the same array in place, every answer is the one
    # a fresh scene gives
    rng = np.random.default_rng(9)
    meshes = [sphere(10, 20), box()]
    index = rng.integers(0, 2, 40)
    first, second = _transforms(rng, 40), _transforms(rng, 40)
    origins = rng.uniform(-30, 30, (5000, 3))
    directions = first[rng.integers(0, 40, 5000), :3, 3] - origins
    scene = ray_scene(meshes, first, index)

    def fresh(matrices):
        return trimkit.RayScene(meshes).intersect(origins, directions, matrices, index)

    expected = fresh(first)
    other = fresh(second)
    assert expected[0].size and not all(np.array_equal(x, y) for x, y in zip(expected, other, strict=True))
    assert same_answers(scene.intersect(origins, directions, first, index), expected)
    assert same_answers(scene.intersect(origins, directions, first, index), expected)
    assert same_answers(scene.intersect(origins, directions, second, index), other)
    assert same_answers(scene.intersect(origins, directions, first.copy(), index), expected)
    # the same array, its values changed: the bytes say it moved
    moving = first.copy()
    assert same_answers(scene.intersect(origins, directions, moving, index), expected)
    moving[...] = second
    assert same_answers(scene.intersect(origins, directions, moving, index), other)
    # another index over the same matrices, and None for each mesh once
    swapped = 1 - index
    assert same_answers(
        scene.intersect(origins, directions, first, swapped),
        trimkit.RayScene(meshes).intersect(origins, directions, first, swapped),
    )
    assert same_answers(
        first_hits(scene, origins, directions),
        first_hits(trimkit.RayScene(meshes), origins, directions),
    )


def test_remembered_instances_from_many_threads():
    # threads alternating placements on one scene, each swapping what it
    # remembers under the others: every answer is the serial one
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(10)
    meshes = [sphere(12, 24), box()]
    index = rng.integers(0, 2, 30)
    placements = [_transforms(rng, 30) for _ in range(3)]
    origins = rng.uniform(-30, 30, (2000, 3))
    directions = placements[0][rng.integers(0, 30, 2000), :3, 3] - origins
    scene = ray_scene(meshes, placements[0], index)
    expected = [first_hits(trimkit.RayScene(meshes), origins, directions, m, index) for m in placements]
    with ThreadPoolExecutor(8) as pool:
        results = list(
            pool.map(
                lambda k: (k % 3, first_hits(scene, origins, directions, placements[k % 3], index)),
                range(48),
            )
        )
    for k, result in results:
        assert same_answers(result, expected[k])


def test_instances_match_flattened_scene():
    # instancing is only a way to store a scene: the same rays cast at every
    # instance's transformed copy, concatenated into one mesh, must agree
    rng = np.random.default_rng(3)
    meshes = [sphere(10, 20), box(), sphere(6, 8)]
    index = rng.integers(0, len(meshes), 60)
    transforms = _transforms(rng, len(index))
    scene = ray_scene(meshes, transforms, index)
    vertices, faces, face_starts = flatten(meshes, transforms, index)
    # rays from all over aimed near random instances, so about half hit
    origins = rng.uniform(-40, 40, (20000, 3))
    directions = (
        transforms[rng.integers(0, len(index), 20000), :3, 3] + rng.normal(size=(20000, 3)) * 2 - origins
    )

    instances, faces_hit, distances = first_hits(scene, origins, directions, transforms, index)
    flattened = scene_of(vertices, faces)
    _, flat, d_flat = first_hits(flattened, origins, directions)
    miss = flat == -1
    assert miss.any() and not miss.all()
    assert np.array_equal(instances == -1, miss) and np.array_equal(faces_hit == -1, miss)
    assert np.isinf(distances[miss]).all()
    # the same distance, computed once in each instance's own frame
    assert np.allclose(distances[~miss], d_flat[~miss], rtol=1e-12, atol=0)
    # and the same triangle, unless another ties it at that distance: then
    # the flattened scene hits the instanced one's triangle there too
    mapped = np.where(miss, -1, face_starts[instances] + faces_hit)
    for ray in np.flatnonzero(mapped != flat):
        _, _, tied, at = flattened.intersect(origins[ray : ray + 1], directions[ray : ray + 1])
        assert mapped[ray] in tied[np.isclose(at, d_flat[ray], rtol=1e-12, atol=0)]
    assert np.array_equal(scene.intersect_any(origins, directions, transforms, index), ~miss)


def test_instances_are_watertight():
    # from inside a rotated, scaled closed mesh, rays aimed exactly at its
    # transformed vertices and edge midpoints all hit, as without instancing
    vertices, faces = sphere(30, 60)
    rng = np.random.default_rng(4)
    transforms = _transforms(rng, 3)
    index = np.zeros(3, dtype=np.int64)
    scene = ray_scene([(vertices, faces)], transforms, index)
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape((-1, 2))
    local = np.vstack([vertices, vertices[edges].mean(axis=1)])
    for m in transforms:
        targets = np.ascontiguousarray(transform(local, m))
        origin = m[:3, 3]  # the transformed center of the sphere
        origins = np.tile(origin, (len(targets), 1))
        instances, _, distances = first_hits(scene, origins, targets - origin, transforms, index)
        assert (instances >= 0).all()
        assert (parameters(distances, targets - origin) <= 1 + 1e-9).all()


def test_instances_of_nothing_and_lifetime():
    # an instance of a mesh without faces is never hit, and the rest keep
    # their own index; the scene holds its meshes once the caller lets go
    meshes = [(np.zeros((3, 3)), np.zeros((0, 3), dtype=np.int64)), box()]
    transforms = np.tile(np.eye(4), (3, 1, 1))
    transforms[:, 0, 3] = [0.0, 0.0, 5.0]
    index = np.array([0, 1, 1], dtype=np.int64)
    scene = ray_scene(meshes, transforms, index)
    del meshes
    origins = np.array([[5.5, 0.5, 10.0], [0.5, 0.5, 10.0], [50.0, 0, 0]])
    instances, faces_hit, distances = first_hits(
        scene, origins, np.tile([0, 0, -1.0], (3, 1)), transforms, index
    )
    assert instances.tolist() == [2, 1, -1] and faces_hit[2] == -1
    assert np.allclose(distances[:2], 9.0) and np.isinf(distances[2])
    # with nothing that can be hit, every ray misses
    none = ray_scene([])
    instances, faces_hit, distances = first_hits(none, np.zeros((2, 3)), np.ones((2, 3)))
    assert (instances == -1).all() and (faces_hit == -1).all() and np.isinf(distances).all()


def test_scene_bad_input():
    mesh = box()
    eye = np.eye(4)[None]
    for transforms, index, match in [
        (np.concatenate([eye, eye]), np.array([0], dtype=np.int64), "one row per instance"),
        (eye, np.array([1], dtype=np.int64), "out of range"),
        (eye * np.array([1, 1, 1, 2.0])[:, None], np.array([0], dtype=np.int64), "affine"),
        (eye * np.array([1, 0, 1, 1.0]), np.array([0], dtype=np.int64), "not invertible"),
        (eye * np.nan, np.array([0], dtype=np.int64), "finite"),
    ]:
        # every query, and boxes, place instances alike, refusals included
        scene = trimkit.RayScene([mesh])
        for query in (scene.intersect, scene.intersect_any):
            with pytest.raises(ValueError, match=match):
                query(np.zeros((1, 3)), np.ones((1, 3)), transforms, index)
        with pytest.raises(ValueError, match=match):
            scene.boxes(transforms, index)
        # and a refused placement is never remembered
        assert same_answers(
            first_hits(scene, np.zeros((1, 3)), np.ones((1, 3))),
            first_hits(trimkit.RayScene([mesh]), np.zeros((1, 3)), np.ones((1, 3))),
        )
    with pytest.raises(ValueError, match="one instance per mesh"):
        first_hits(trimkit.RayScene([mesh]), np.zeros((1, 3)), np.ones((1, 3)), np.concatenate([eye, eye]))
    with pytest.raises(TypeError, match=r"meshes\[1\] must be a \(vertices, faces\) pair, not str"):
        trimkit.RayScene([mesh, "not a mesh"])


def test_all_hits_match_brute_force_and_first():
    rng = np.random.default_rng(6)
    meshes = [sphere(10, 20), box()]
    index = np.array([0, 1, 0, 1], dtype=np.int64)
    transforms = _transforms(rng, 4)
    scene = ray_scene(meshes, transforms, index)
    origins = rng.uniform(-40, 40, (3000, 3))
    directions = transforms[rng.integers(0, 4, 3000), :3, 3] + rng.normal(size=(3000, 3)) - origins
    rays, instances, faces_hit, distances = scene.intersect(origins, directions, transforms, index)
    assert len(rays) > 0
    # sorted by ray, then nearest first
    order = np.lexsort((distances, rays))
    assert np.array_equal(order, np.arange(len(rays), dtype=np.int64))
    # the first row of each ray is exactly its nearest hit, capped at one
    _, _, first_distances = first_hits(scene, origins, directions, transforms, index)
    heads = np.flatnonzero(np.r_[True, rays[1:] != rays[:-1]])
    assert np.array_equal(first_distances[rays[heads]], distances[heads])
    hit = np.isfinite(first_distances)
    assert np.array_equal(np.sort(rays[heads]), np.flatnonzero(hit))
    # every hit against brute force over each instance's transformed copy
    for k, (g, m) in enumerate(zip(index, transforms, strict=True)):
        vertices = transform(meshes[g][0], m)
        every, inside, _ = brute_force(vertices, meshes[g][1], origins, directions)
        expected = {tuple(row) for row in np.argwhere(np.isfinite(every)).tolist()}
        mine = rays[instances == k], faces_hit[instances == k]
        found = set(zip(*(a.tolist() for a in mine), strict=True))
        # the two disagree only on a ray through a shared edge or vertex: one
        # crossing, so one hit here, where the float64 reference finds every
        # triangle there, or none
        for ray, face in expected ^ found:
            assert abs(inside[ray, face]) < 1e-9
        # and where both hit, at the same distance
        t = parameters(distances[instances == k], directions[mine[0]])
        agreed = np.array([(ray, face) in expected for ray, face in zip(*mine, strict=True)], dtype=bool)
        assert np.allclose(t[agreed], every[mine[0][agreed], mine[1][agreed]], rtol=1e-9, atol=0)


def test_all_hits_cross_closed_meshes_in_pairs():
    # from outside, a ray crosses a closed mesh as often going in as out, once
    # hits at one distance (a shared edge or vertex) count once
    vertices, faces = sphere(20, 40)
    scene = scene_of(vertices, faces)
    rng = np.random.default_rng(7)
    origins = rng.normal(size=(2000, 3))
    origins *= 5 / np.linalg.norm(origins, axis=1)[:, None]
    directions = rng.normal(size=(2000, 3)) * 0.5 - origins
    rays, _, _, distances = scene.intersect(origins, directions)
    distinct = np.unique(np.column_stack([rays, distances]), axis=0)[:, 0].astype(np.int64)
    counts = np.bincount(distinct, minlength=2000)
    assert (counts % 2 == 0).all() and counts.any()


def test_no_leaks_and_shared_meshes():
    # nanobind reports any instance alive at shutdown: build, share, query and
    # drop every kind of object, and a mesh deleted under a scene stays usable
    code = textwrap.dedent(
        """
        import numpy as np
        from helpers import sphere, box
        import trimkit
        mesh = sphere(8, 16)
        other = box()
        scenes = [trimkit.RayScene([mesh]), trimkit.RayScene([mesh, other])]
        del mesh, other
        rays = np.array([[0, 0, 5.0]]), np.array([[0, 0, -1.0]])
        # a remembered placement, replaced, and the default again
        placed = (None, np.array([0, 1, 0], dtype=np.int64))
        for scene, instances in [(scenes[0], ()), (scenes[1], placed), (scenes[1], ())]:
            assert len(scene.intersect(*rays, *instances, maximum_hits=1)[0]) == 1
            scene.intersect(*rays, *instances)
            scene.intersect_any(*rays, *instances)
            scene.boxes(*instances).boxes()
        boxes = trimkit.Boxes(np.zeros((4, 2, 3)))
        boxes.intersection(np.zeros((2, 2, 3)))
        boxes.nearest(np.zeros((2, 2, 3)), maximum_hits=2)
        boxes.bounds, boxes.boxes()
        del scenes, boxes
        """
    )
    tests = str(Path(__file__).parent)
    result = run_python(
        "-c",
        code,
        text=True,
        cwd=tests,
    )
    assert result.returncode == 0, result.stderr
    assert "leaked" not in result.stderr, result.stderr


def random_boxes(rng, n, d, scale=1.0):
    corner = rng.uniform(-10, 10, (n, d))
    return np.stack([corner, corner + rng.uniform(0, 3 * scale, (n, d))], axis=1)


@pytest.mark.parametrize("d", [2, 3])
def test_boxes_match_brute_force(d):
    rng = np.random.default_rng(d)
    # sparse enough in either dimension that many queries hit nothing
    boxes = random_boxes(rng, 3000, d, scale=0.15 if d == 2 else 1.0)
    # big enough batches that queries split across threads
    queries = random_boxes(rng, 5000, d, scale=0.5)
    tree = trimkit.Boxes(boxes)
    assert len(tree) == len(boxes)
    pairs = tree.intersection(queries)
    assert pairs.shape[1] == 2 and pairs.dtype == np.int64
    assert np.array_equal(pairs, overlapping(boxes, queries))
    # some but not all queries hit something, so the comparison means something
    assert 0 < len(np.unique(pairs[:, 0])) < len(queries)
    # the k nearest on integer boxes, where most distances tie: the same
    # rows as brute force, the lower box first, and distances to the bit
    corner = rng.integers(-4, 4, (2000, d)).astype(np.float64)
    grid = np.stack([corner, corner + rng.integers(0, 2, (2000, d))], axis=1)
    query_boxes = np.round(queries[:500])
    tree = trimkit.Boxes(grid)
    for k in (1, 3, 17, len(grid) + 5):
        hits, distances = tree.nearest(query_boxes, maximum_hits=k)
        truth_hits, truth_distances = nearest_rows(grid, query_boxes, k)
        assert hits.dtype == np.int64 and distances.dtype == np.float64
        assert np.array_equal(hits, truth_hits)
        assert same_box_distances(distances, truth_distances, grid, query_boxes, truth_hits)
    # ties and overlaps, so the order means something
    assert (distances == 0.0).any() and len(np.unique(distances)) < len(distances)


@pytest.mark.parametrize("d", [2, 3])
def test_boxes_moving_loop(d):
    # what a simulation does: boxes and queries move along straight lines,
    # crossing and touching, and each frame builds a new tree. Every frame
    # both queries match brute force, and the boxes `intersection` finds are
    # exactly those `nearest` puts at distance 0
    rng = np.random.default_rng(20 + d)
    start, velocity = rng.uniform(-10, 10, (300, d)), rng.normal(size=(300, d))
    size = rng.uniform(0, 2, (300, 1))
    query_start, query_velocity = rng.uniform(-10, 10, (40, d)), rng.normal(size=(40, d))
    for frame in range(60):
        corner = start + velocity * (0.25 * frame)
        boxes = np.stack([corner, corner + size], axis=1)
        query_corner = query_start + query_velocity * (0.25 * frame)
        queries = np.stack([query_corner, query_corner + 0.5], axis=1)
        # every other frame flat, through the same door
        flat = frame % 2 == 1
        tree = trimkit.Boxes(boxes.reshape((len(boxes), -1)) if flat else boxes)
        asked = queries.reshape((len(queries), -1)) if flat else queries
        truth_hits, truth_distances = nearest_rows(boxes, queries, len(boxes))
        truth_hits = truth_hits.reshape((len(queries), len(boxes), 2))
        truth_distances = truth_distances.reshape((len(queries), len(boxes)))
        for k in (1, 5, len(boxes)):
            hits, distances = tree.nearest(asked, maximum_hits=k)
            assert np.array_equal(hits, truth_hits[:, :k].reshape((-1, 2)))
            assert same_box_distances(distances, truth_distances[:, :k], boxes, queries, hits)
        touching = truth_hits[truth_distances == 0.0]
        touching = touching[np.lexsort((touching[:, 1], touching[:, 0]))]
        assert np.array_equal(tree.intersection(asked), touching)


def test_boxes_every_query_form():
    # one query flat or as corners answers its boxes, many either way their
    # pairs: every form against brute force, and one query is its batch's row
    for dimension in (2, 3):
        rng = np.random.default_rng(10 + dimension)
        boxes = random_boxes(rng, 2000, dimension, scale=0.3)
        queries = random_boxes(rng, 300, dimension, scale=2.0)
        tree = trimkit.Boxes(boxes)
        truth = overlapping(boxes, queries)
        assert np.array_equal(tree.intersection(queries), truth)
        assert np.array_equal(tree.intersection(queries.reshape((-1, 2 * dimension))), truth)
        for query_index, query in enumerate(queries):
            row = truth[truth[:, 0] == query_index, 1]
            for single_query in (query, query.reshape(2 * dimension)):
                found = tree.intersection(single_query)
                assert found.dtype == np.int64 and found.shape == row.shape
                assert np.array_equal(found, row)
        # some but not all queries hit something, so the comparison means something
        assert 0 < len(np.unique(truth[:, 0])) < len(queries)
        # one empty query is an empty column, an empty batch empty pairs
        assert tree.intersection(np.full(2 * dimension, 1e6)).shape == (0,)
        assert tree.intersection(np.zeros((0, 2 * dimension))).shape == (0, 2)
        # the nearest: every form the same rows, and one query its batch's row
        hits, distances = tree.nearest(queries, maximum_hits=4)
        flat_hits, flat_distances = tree.nearest(queries.reshape((-1, 2 * dimension)), maximum_hits=4)
        assert np.array_equal(flat_hits, hits) and flat_distances.tobytes() == distances.tobytes()
        for query_index, query in enumerate(queries):
            for single_query in (query, query.reshape(2 * dimension)):
                found, near = tree.nearest(single_query, maximum_hits=4)
                assert found.dtype == np.int64 and found.shape == (4,) and near.shape == (4,)
                assert np.array_equal(found, hits[4 * query_index : 4 * query_index + 4, 1])
                assert near.tobytes() == distances[4 * query_index : 4 * query_index + 4].tobytes()
        assert np.array_equal(hits[:, 0], np.repeat(np.arange(len(queries), dtype=np.int64), 4))
        empty = tree.nearest(np.zeros((0, 2 * dimension)))
        assert empty[0].shape == (0, 2) and empty[1].shape == (0,)


def test_boxes_query_shapes_refused():
    tree = trimkit.Boxes(np.zeros((1, 2, 3)))
    for shape in [(3,), (5,), (3, 3), (1, 5), (1, 3, 3), (1, 2, 2), (1, 1, 2, 3), ()]:
        with pytest.raises(TypeError, match=r"queries must be float64 of shape \(6,\) or \(2, 3\)"):
            tree.intersection(np.zeros(shape))
    with pytest.raises(TypeError, match="queries must be"):
        tree.intersection("not boxes")
    # None is refused by the binding itself, as for every array argument
    with pytest.raises(TypeError):
        tree.intersection(None)
    with pytest.raises(TypeError, match=r"queries must be float64 of shape \(6,\) or \(2, 3\)"):
        tree.nearest(np.zeros(4))
    # fewer than one is refused as RayScene refuses it, and only an int is one
    for hits in (0, -1):
        with pytest.raises(ValueError, match="maximum_hits must be at least 1"):
            tree.nearest(np.zeros(6), maximum_hits=hits)
    for hits in (1.5, None):
        with pytest.raises(TypeError):
            tree.nearest(np.zeros(6), maximum_hits=hits)


def test_boxes_touching_and_degenerate():
    # boxes that only share a face, an edge, a corner, and points, all overlap
    boxes = np.array(
        [[[0, 0, 0], [1, 1, 1]], [[1, 0, 0], [2, 1, 1]], [[1, 1, 0], [2, 2, 1]], [[1, 1, 1], [2, 2, 2]]],
        dtype=np.float64,
    )
    points = np.array([[[0.5, 0.5, 0.5]] * 2, [[5, 5, 5]] * 2], dtype=np.float64)
    tree = trimkit.Boxes(np.concatenate([boxes, points]))
    assert tree.intersection(boxes[:1]).tolist() == [[0, 0], [0, 1], [0, 2], [0, 3], [0, 4]]
    assert tree.intersection(points).tolist() == [[0, 0], [0, 4], [1, 5]]
    # every box it touches or overlaps is at 0, in ascending order, and a
    # point inside one is at 0 from it
    hits, distances = tree.nearest(boxes[:1], maximum_hits=6)
    assert hits.tolist() == [[0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [0, 5]]
    assert distances[:5].tolist() == [0.0] * 5 and distances[5] == np.sqrt(48.0)
    hits, distances = tree.nearest(points[0], maximum_hits=3)
    assert hits.tolist() == [0, 4, 1] and distances.tolist() == [0.0, 0.0, 0.5]
    # of a box given twice, the lower index is nearer, whichever is asked for
    twice = trimkit.Boxes(np.concatenate([boxes[3:], boxes[:3], boxes[3:]]))
    assert twice.nearest(np.full(3, 9.0).repeat(2), maximum_hits=2)[0].tolist() == [0, 4]


def test_boxes_deeply_nested():
    # boxes nested a thousand deep build a deep tree: the traversal stack
    # spills to the heap rather than overflowing
    sizes = 2.0 ** -np.arange(1000, dtype=np.float64)
    bounds = np.stack([np.zeros((1000, 3)), np.repeat(sizes[:, None], 3, axis=1)], axis=1)
    pairs = trimkit.Boxes(bounds).intersection(np.zeros((1, 2, 3)))
    assert pairs[:, 1].tolist() == list(range(1000))
    hits, distances = trimkit.Boxes(bounds).nearest(np.zeros((1, 2, 3)), maximum_hits=2000)
    assert hits[:, 1].tolist() == list(range(1000)) and not distances.any()


@pytest.mark.parametrize("d", [2, 3])
def test_boxes_round_trip(d):
    # every box back exactly as given, -0.0 included, and their bounds
    boxes = random_boxes(np.random.default_rng(d), 500, d)
    boxes[7, 0, 0] = -0.0
    tree = trimkit.Boxes(boxes)
    copy = tree.boxes()
    assert copy.shape == boxes.shape and copy.tobytes() == boxes.tobytes()
    assert not np.shares_memory(copy, tree.boxes())
    assert np.array_equal(tree.bounds, [boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)])
    assert np.array_equal(trimkit.Boxes(copy).intersection(boxes), tree.intersection(boxes))
    again = trimkit.Boxes(copy).nearest(boxes, maximum_hits=3)
    for mine, theirs in zip(again, tree.nearest(boxes, maximum_hits=3), strict=True):
        assert mine.tobytes() == theirs.tobytes()
    # flat, (min..., max...), is the same tree
    flat = trimkit.Boxes(boxes.reshape((-1, 2 * d)))
    assert flat.boxes().shape == boxes.shape and flat.boxes().tobytes() == boxes.tobytes()


def test_boxes_empty():
    tree = trimkit.Boxes(np.zeros((0, 2, 3)))
    assert len(tree) == 0
    assert tree.boxes().shape == (0, 2, 3)
    assert tree.bounds.tolist() == [[np.inf] * 3, [-np.inf] * 3]
    assert trimkit.Boxes(np.zeros((0, 2, 2))).bounds.tolist() == [[np.inf] * 2, [-np.inf] * 2]
    # flat and empty still says its dimension
    assert trimkit.Boxes(np.zeros((0, 6))).boxes().shape == (0, 2, 3)
    assert trimkit.Boxes(np.zeros((0, 4))).boxes().shape == (0, 2, 2)
    assert tree.intersection(np.zeros((3, 2, 3))).shape == (0, 2)
    pairs = trimkit.Boxes(np.ones((2, 2, 2))).intersection(np.zeros((0, 2, 2)))
    assert pairs.shape == (0, 2)
    # nothing is nearest in an empty tree, for one query or many
    assert [a.shape for a in tree.nearest(np.zeros(6), maximum_hits=3)] == [(0,), (0,)]
    assert [a.shape for a in tree.nearest(np.zeros((3, 2, 3)))] == [(0, 2), (0,)]


def test_boxes_bad_input():
    good = np.zeros((1, 2, 3))
    with pytest.raises(ValueError, match="minimum above its maximum"):
        trimkit.Boxes(np.array([[[1.0, 0, 0], [0, 1, 1]]]))
    with pytest.raises(TypeError, match=r"queries must be float64 of shape \(6,\) or \(2, 3\)"):
        trimkit.Boxes(good).intersection(np.zeros((1, 2, 2)))
    # a shape of no 2D or 3D boxes is the wrong type, and one box alone too
    for shape in [(1, 2, 4), (1, 3, 3), (6,), (2, 3), (1, 5), ()]:
        with pytest.raises(TypeError, match=r"boxes must be float64 of shape \(\*, 4\), \(\*, 6\)"):
            trimkit.Boxes(np.zeros(shape))


@pytest.mark.parametrize("scale", [1e-170, 1e-5, 1.0, 1e5, 1e30])
def test_distance_for_any_direction_length(scale):
    # the direction's length must neither underflow nor overflow on the way
    # to a distance in the scene's units
    vertices = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    scene = scene_of(vertices, np.array([[0, 1, 2]], dtype=np.int64))
    _, faces, distances = first_hits(scene, np.array([[0.0, 0.0, 5.0]]), np.array([[0.0, 0.0, -scale]]))
    assert faces.tolist() == [0]
    assert np.isclose(distances[0], 5.0)


def test_transform_inverse_must_be_bounded():
    # invertible, but its inverse (scale 1e31) carries rays into the mesh's
    # frame past the bound, where the triangle test would overflow
    vertices, faces = box()
    tiny = np.tile(np.eye(4), (1, 1, 1))
    tiny[0, :3, :3] *= 1e-31
    with pytest.raises(ValueError, match="not invertible with an inverse within"):
        first_hits(
            trimkit.RayScene([(vertices, faces)]),
            np.zeros((1, 3)),
            np.ones((1, 3)),
            tiny,
            np.zeros(1, np.int64),
        )


def test_instanced_scene_near_the_bound_still_hits():
    # a sphere at 1e29 placed by a 10x transform reaches 1e30: every ray from
    # its center hits, where unbounded inputs used to silently miss
    vertices, faces = sphere(8, 16)
    scaled = np.tile(np.eye(4), (1, 1, 1))
    scaled[0, :3, :3] *= 10.0
    scene = ray_scene([(vertices * 1e29, faces)], scaled)
    directions = np.random.default_rng(0).normal(size=(100, 3))
    _, hit_faces, distances = first_hits(scene, np.zeros((100, 3)), directions, scaled)
    assert (hit_faces >= 0).all() and np.isfinite(distances).all()


def test_empty_mesh_instances_are_checked_too():
    # an instance of a mesh with no faces is never hit, but its transform is
    # still refused when it isn't invertible within the bound
    empty = (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    singular = np.zeros((1, 4, 4))
    singular[0, 3, 3] = 1.0
    with pytest.raises(ValueError, match="not invertible"):
        first_hits(trimkit.RayScene([empty]), np.zeros((1, 3)), np.ones((1, 3)), singular)


def test_scene_boxes_hold_every_instance():
    # random affine placements of several meshes, an empty one among them:
    # each box is between its placed faces and its mesh's box carried along
    rng = np.random.default_rng(8)
    meshes = [
        sphere(10, 20),
        box(),
        (np.zeros((0, 3)), np.zeros((0, 3), np.int64)),
        (box()[0] * 1e6, box()[1]),
    ]
    index = rng.integers(0, len(meshes), 200)
    transforms = _transforms(rng, len(index))
    scene = ray_scene(meshes, transforms, index)
    # boxes of other placements, before and after a query remembers one
    for count in (0, 1, 7):
        check_boxes(scene, meshes, transforms[:count], index[:count])
    scene.intersect_any(np.zeros((1, 3)), np.ones((1, 3)), transforms, index)
    check_boxes(scene, meshes, transforms, index)
    check_boxes(scene, meshes)


@pytest.mark.parametrize("x", [1e3, 1e7, 2e7, 1e9, 1e29])
def test_all_hits_on_axis_aligned_rays_far_out(x):
    # a ray along one axis has a zero direction on the others, so a node's
    # planes there are 0 * inf: NaN, which the slab test must drop exactly as
    # tinybvh's does. Kept, every hit past |x| ~1.7e7 was lost
    width = max(1.0, x * 1e-9)  # wide enough to be a triangle at x's precision
    triangle = np.array([[x - width, -1, 0], [x + width, -1, 0], [x, 1, 0]], dtype=np.float64)
    scene = ray_scene([(triangle, np.array([[0, 1, 2]], dtype=np.int64))])
    origins, directions = np.array([[x, 0.0, 10.0]]), np.array([[0.0, 0.0, -1.0]])
    first = first_hits(scene, origins, directions)
    every = scene.intersect(origins, directions)
    assert first[2].tolist() == [10.0]
    ray = np.zeros(1, dtype=np.int64)
    assert same_answers((every[0], every[1], every[2], every[3]), (ray, first[0], first[1], first[2]))


@pytest.mark.parametrize("exponent", range(1, 15))
def test_far_origins_keep_parity(exponent):
    # Found by review: past a far hit the step was 2^-40 of its distance,
    # about 9 at 1e13, and jumped a unit cube's far face. From as far as
    # doubles still tell the faces apart (an ulp of 1e14 is 1/64), a ray
    # through the cube crosses it twice, each within a few ulps of its face
    z = 10.0**exponent
    scene = ray_scene([box()])
    rays, _, _, distances = scene.intersect(np.array([[0.3, 0.4, z]]), np.array([[0.0, 0.0, -1.0]]))
    assert rays.tolist() == [0, 0]
    assert np.abs(distances - [z - 1.0, z]).max() <= 4 * np.spacing(z)


@pytest.mark.parametrize("length", [2.0**-1000, 1e-300, 1e-280, 1e-150, 2.0**-20, 1e-20, 3.0, 1e20, 1e30])
def test_direction_length_changes_nothing(length):
    # Found by review: tinybvh measures t in the direction's units, against
    # 1e300 for no hit, so (0, 0, -1e-280) from 1e20 missed what (0, 0, -1)
    # hits. Any length crosses at the same faces and distances: the same
    # bits when the length is a power of two, a power of two only moving the
    # exponent, and within a rounding otherwise
    scene = ray_scene([box()])
    origins = np.array([[0.3, 0.4, 3.0], [0.3, 0.4, 1e20], [-2.0, 0.45, 0.55]])
    unit = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [1.0, 0.125, -0.0625]])
    expected = scene.intersect(origins, unit)
    given = scene.intersect(origins, unit * length)
    assert all(np.array_equal(a, b) for a, b in zip(given[:3], expected[:3], strict=True))
    if np.log2(length).is_integer():
        assert np.array_equal(given[3], expected[3])
    else:
        assert np.allclose(given[3], expected[3], rtol=4 * np.finfo(np.float64).eps, atol=0)
    assert scene.intersect_any(origins, unit * length).tolist() == [True, True, True]


def test_one_row_is_every_rays():
    # a (3,) origin or direction is every ray's: the answers of the array that
    # repeats it; one row of a (1, 3) is one ray, never every ray's
    scene = scene_of(*sphere(20, 40))
    rng = np.random.default_rng(5)
    origins = rng.normal(size=(500, 3)) * 2.0
    direction = np.array([0.03, -0.02, -1.0])
    expected = scene.intersect(origins, np.tile(direction, (500, 1)))
    assert len(expected[0]) > 0
    assert same_answers(expected, scene.intersect(origins, direction))
    assert len(scene.intersect(np.zeros((0, 3)), direction)[0]) == 0
    with pytest.raises(ValueError, match="same number of rays"):
        scene.intersect(origins[:1], np.tile(direction, (500, 1)))


def test_hit_counts_tell_inside_from_outside():
    # a closed mesh is crossed an odd number of times from inside and an even
    # number from outside, whichever way a ray goes: so hit counts are a
    # containment test. That needs a ray through a shared edge or vertex to
    # cross once there (one hit), not once per triangle meeting there
    vertices, faces = sphere(40, 80)
    scene = scene_of(vertices, faces)
    rng = np.random.default_rng(3)
    points = rng.uniform(-1.5, 1.5, (3000, 3))
    radius = np.linalg.norm(points, axis=1)
    # the faceted sphere lies just inside the unit sphere: stay clear of its skin
    points = points[(radius < 0.95) | (radius > 1.05)]
    inside = np.linalg.norm(points, axis=1) < 1.0
    rays, _, _, _ = scene.intersect(points, rng.normal(size=points.shape))
    assert np.array_equal(np.bincount(rays, minlength=len(points)) % 2 == 1, inside)
    # and straight at every vertex and every edge's midpoint from inside, the
    # rays that used to get two hits for one crossing: exactly one each
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape((-1, 2))
    targets = np.vstack([vertices, vertices[edges].mean(axis=1)])
    origin = np.array([0.1, -0.2, 0.05])
    rays, _, _, distances = scene.intersect(np.tile(origin, (len(targets), 1)), targets - origin)
    assert np.array_equal(np.bincount(rays, minlength=len(targets)), np.ones(len(targets), dtype=np.int64))
    assert (parameters(distances, (targets - origin)[rays]) <= 1 + 1e-9).all()


def test_a_ray_in_a_triangles_plane_ends():
    # a ray in a triangle's plane touches it along a segment, at 0 from the
    # ray's origin, behind the last crossing: stepping past that moved the
    # origin back, to cross the same two triangles forever
    vertices, faces, origin, direction = in_plane_ray()
    # capped past its 10 faces, which caps nothing that ends: nearest first,
    # each crossing once
    _, _, crossed, distances = scene_of(vertices, faces).intersect(origin, direction, maximum_hits=16)
    assert len(crossed) == len(set(crossed.tolist())) and (np.diff(distances) > 0).all()


def test_maximum_hits_caps_each_ray():
    # the first k hits of each ray, exactly the full answer's first k rows for
    # it; one hit per ray is the nearest
    vertices, faces = sphere(10, 20)
    meshes = [(vertices, faces), (vertices + np.array([3.0, 0.0, 0.0]), faces)]
    scene = ray_scene(meshes)
    rng = np.random.default_rng(4)
    origins = np.column_stack([np.full(50, -5.0), rng.uniform(-0.5, 0.5, (50, 2))])
    directions = np.tile([1.0, 0.0, 0.0], (50, 1))
    full = scene.intersect(origins, directions)
    assert np.array_equal(np.bincount(full[0]), np.full(50, 4, dtype=np.int64))
    for k in (1, 2, 3, 4, 10):
        keep = np.concatenate([np.flatnonzero(full[0] == ray)[:k] for ray in range(50)])
        for column, expected in zip(scene.intersect(origins, directions, maximum_hits=k), full, strict=True):
            assert np.array_equal(column, expected[keep])
    rays, instances, faces_hit, distances = scene.intersect(origins, directions, maximum_hits=1)
    first = first_hits(scene, origins, directions)
    assert np.array_equal(rays, np.arange(50, dtype=np.int64))
    for mine, theirs in zip((instances, faces_hit, distances), first, strict=True):
        assert np.array_equal(mine, theirs)


def test_trees_keep_no_build_scratch():
    # What a built tree holds for as long as it lives, per primitive: tinybvh's
    # nodes (64 bytes, two per primitive, three with spatial splits) and index,
    # and our own copy of the input. tinybvh also keeps a 64-byte box per
    # primitive from the build (1.5 per triangle with spatial splits), which
    # nothing reads again: every tree is made by src/bvh.cpp's built_bvh, which
    # gives it back. Kept, it adds 64 to 96 bytes and fails each bound here
    if heap_in_use() is None:
        pytest.skip("the heap is counted by glibc's mallinfo2")

    def held_per(count, build):
        gc.collect()
        before = heap_in_use()
        kept = build()
        gc.collect()
        held = heap_in_use() - before
        del kept
        return held / count

    rng = np.random.default_rng(0)
    corners = rng.random((200_000, 3)) * 100
    boxes = np.stack([corners, corners + 0.5], axis=1)
    # 128 of nodes, 8 of index, 48 of boxes: 184
    assert held_per(len(boxes), lambda: trimkit.Boxes(boxes)) < 200
    # below 100k triangles: 128 of nodes, 8 of index, ours: 172
    vertices, faces = sphere(60, 120)
    assert held_per(len(faces), lambda: trimkit.RayScene([(vertices, faces)])) < 200
    # from 100k, spatial splits: 192 of nodes, 12 of index, ours: 225
    vertices, faces = sphere(200, 400)
    assert held_per(len(faces), lambda: trimkit.RayScene([(vertices, faces)])) < 260


def test_nearest_past_memory_is_memory_error():
    # a million queries each wanting all of a million boxes: 10**12 rows, more
    # than any memory holds. A 32-bit size_t wrapped their count to a small
    # one, and the walk wrote past it
    corners = np.zeros((1_000_000, 2))
    tree = trimkit.Boxes(np.stack([corners, corners + 1.0], axis=1))
    with pytest.raises(MemoryError):
        tree.nearest(np.stack([corners, corners], axis=1), maximum_hits=len(corners))
