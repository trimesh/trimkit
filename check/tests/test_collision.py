"""
Collision and distance between placed meshes: what a bare query means, the
difference between convex solids and triangle surfaces, exact answers on
boxes, and agreement with an exact separating-axis test over random poses.
"""

import math
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from helpers import box, check_boxes, collision_fields, cycloidal, exploded, sphere

import trimkit


def placed(*offsets, rotations=None) -> np.ndarray:
    # one rigid transform per offset along x, or per (x, y, z) offset
    matrices = np.tile(np.eye(4), (len(offsets), 1, 1))
    for i, offset in enumerate(offsets):
        matrices[i, :3, 3] = offset if np.ndim(offset) else (offset, 0.0, 0.0)
        if rotations is not None:
            matrices[i, :3, :3] = rotations[i]
    return matrices


def rotation(rng) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def scene(convex, *meshes) -> trimkit.CollisionScene:
    """
    A scene of these meshes (by default one unit cube), all convex or all
    not, or convex by mesh, checked to know where its meshes are.
    """
    meshes = list(meshes) or [box()]
    built = trimkit.CollisionScene(meshes, convex=convex if isinstance(convex, bool) else np.array(convex))
    check_boxes(built, meshes)
    return built


@pytest.mark.parametrize("convex", [False, True])
def test_bare_query_is_the_scene_as_built(convex):
    # no instances given: each mesh once, where it is, every pair
    touching = scene(convex, box(), box((0.5, 0, 0), (1.5, 1, 1)), box((5, 0, 0), (6, 1, 1)))
    assert touching.collides().pairs.tolist() == [[0, 1]]
    distances = touching.distances().distances
    assert distances[1:] == pytest.approx([4.0, 3.5])


def test_found_pairs_match_named_pairs():
    # the tree finds the same touching pairs as naming every pair, ascending
    four = scene(False)
    matrices = placed(0.0, 0.5, 5.0, 5.5)
    index = np.zeros(4, np.int64)
    check_boxes(four, [box()], matrices, index)
    explicit = np.column_stack(np.triu_indices(4, 1)).astype(np.int64)
    assert (
        four.collides(matrices, index).pairs.tolist()
        == four.collides(matrices, index, pairs=explicit).pairs.tolist()
    )
    assert four.collides(matrices, index).pairs.tolist() == [[0, 1], [2, 3]]
    # named pairs come back as named, in their order
    assert four.collides(
        matrices, index, pairs=np.array([[3, 2], [1, 3], [1, 0]], dtype=np.int64)
    ).pairs.tolist() == [
        [3, 2],
        [1, 0],
    ]


def test_convex_meshes_are_solids():
    # a small box inside a big one: their triangles never touch, but as
    # convex solids they overlap, with a negative signed distance
    inner, outer = box((0.4, 0.4, 0.4), (0.6, 0.6, 0.6)), box()
    assert scene(False, inner, outer).collides().pairs.tolist() == []
    assert scene(True, inner, outer).collides().pairs.tolist() == [[0, 1]]
    assert scene(False, inner, outer).distances().distances[0] == pytest.approx(0.4)
    # as solids: the least translation that separates them, 0.6 along an axis
    assert scene(True, inner, outer).distances().distances[0] == pytest.approx(-0.6, abs=1e-9)


@pytest.mark.parametrize("convex", [False, True])
def test_box_distance_points_and_normal(convex):
    two = scene(convex)
    result = two.distances(placed(0.0, 1.5), np.zeros(2, np.int64))
    distances, points, normals = result.distances, result.points, result.normals
    assert distances == pytest.approx([0.5])
    # the closest points are on the facing sides, the normal from first to second
    assert points[0, 0, 0] == pytest.approx(1.0)
    assert points[0, 1, 0] == pytest.approx(1.5)
    assert normals[0] == pytest.approx([1.0, 0.0, 0.0])


def test_mesh_normal_is_nan_once_touching():
    normals = scene(False).distances(placed(0.0, 0.5), np.zeros(2, np.int64)).normals
    assert np.isnan(normals).all()


def test_collides_agrees_with_distances_on_a_real_assembly():
    # the cycloidal drive, as loaded and pulled apart: the pairs `collides`
    # finds are exactly those `distances` puts at most the margin apart. 0.3.1
    # culled two pairs touching within rounding, (19, 24) and (20, 24), that
    # its own `distances` put at 0. No pair is within 0.07 mm of 1 mm
    meshes, matrices, index = cycloidal()
    scene = trimkit.CollisionScene(meshes)
    for pose in (1.0, 2.0, 5.0):
        placed = exploded(meshes, matrices, index, pose)
        measured = scene.distances(placed, index)
        for margin in (0.0, 1.0):
            within = measured.pairs[measured.distances <= margin]
            found = scene.collides(placed, index, margin=margin).pairs
            assert sorted(found.tolist()) == sorted(within.tolist()), f"pulled apart {pose}x, margin {margin}"


def test_every_pair_past_memory_is_memory_error():
    # 300,000 instances have 4.5e10 pairs, more than any memory holds: a 32-bit
    # size_t wrapped their count, and gave too few rows back
    count = 300_000
    scene = trimkit.CollisionScene([box()])
    with pytest.raises(MemoryError):
        scene.distances(np.tile(np.eye(4), (count, 1, 1)), np.zeros(count, np.int64))


@pytest.mark.skipif(sys.maxsize > 2**32, reason="only a 32-bit vector's max_size is below these rows")
def test_rows_past_a_vectors_size_are_memory_error():
    # Found by review: 6,500 instances have 2.1e7 pairs, 2.2 GB of rows,
    # more than a 32-bit vector's max_size of PTRDIFF_MAX bytes, whose
    # std::length_error nanobind raised as ValueError
    count = 6_500
    scene = trimkit.CollisionScene([box()])
    with pytest.raises(MemoryError):
        scene.distances(np.tile(np.eye(4), (count, 1, 1)), np.zeros(count, np.int64))


def test_touching_within_rounding_collides():
    # the fuzzer's find: a sliver and a segment (a triangle without area)
    # meeting another sliver exactly, as fractions show, across the plane
    # x = -2.113725490196078 their placement puts them on. Rounded there,
    # their boxes miss each other by an ulp, and a broadphase culling on
    # them unpadded said they didn't collide
    first = np.array(
        [
            [-0.9921862928003959, -0.11372549019607847, -0.11372543152275627],
            [-0.11373901367187189, -0.1137254934557076, -0.11372549019607847],
            [-0.11372549019607847, -0.11372549019607847, -0.11372549019607847],
        ]
    )
    second = np.array(
        [
            [-0.1137254934557076, -0.11372549019607847, -0.11372549019607847],
            [-0.11372549019607847, -0.11372549019607847, -0.1138475605086069],
            [-0.6059129901960785, -0.11372549019607847, -0.11718630744137126],
        ]
    )
    place = np.array(
        [[0.0, 0.0, 1.0, -2.0], [1.0, 0.0, 0.0, -2.0], [0.0, 1.0, 0.0, -2.0], [0.0, 0.0, 0.0, 1.0]]
    )
    scene = trimkit.CollisionScene(
        [
            (first, np.array([[2, 0, 1], [2, 2, 0]], dtype=np.int64)),
            (second, np.array([[1, 0, 2]], dtype=np.int64)),
        ]
    )
    matrices = np.stack([place, place])
    assert scene.distances(matrices).distances.tolist() == [0.0]
    assert scene.collides(matrices).pairs.tolist() == [[0, 1]]
    assert scene.collides(matrices, pairs=np.array([[0, 1]], dtype=np.int64)).pairs.tolist() == [[0, 1]]


@pytest.mark.parametrize("convex", [False, True])
def test_margin_counts_near_pairs(convex):
    two, matrices, index = scene(convex), placed(0.0, 1.5), np.zeros(2, np.int64)
    assert two.collides(matrices, index).pairs.tolist() == []
    assert two.collides(matrices, index, margin=0.4).pairs.tolist() == []
    assert two.collides(matrices, index, margin=0.6).pairs.tolist() == [[0, 1]]


def test_upper_bound_skips_far_pairs():
    two, matrices, index = scene(True), placed(0.0, 1.5), np.zeros(2, np.int64)
    result = two.distances(matrices, index, upper_bound=0.4)
    distances, points, normals = result.distances, result.points, result.normals
    assert distances.tolist() == [np.inf]
    assert np.isnan(points).all() and np.isnan(normals).all()
    assert two.distances(matrices, index, upper_bound=0.6).distances == pytest.approx([0.5])


def test_empty_meshes_never_touch():
    # placed anywhere, even right on the other mesh, and its box is the point
    empty = (np.zeros((0, 3)), np.zeros((0, 3), np.int64))
    both = scene(False, empty, box())
    assert both.collides().pairs.tolist() == []
    assert both.distances().distances.tolist() == [np.inf]
    on_top = placed((0.5, 0.5, 0.5), 0.0)
    check_boxes(both, [empty, box()], on_top)
    assert both.collides(on_top).pairs.tolist() == []


def separated(first: np.ndarray, second: np.ndarray) -> bool:
    """
    Whether two unit cubes placed by rigid transforms are apart: exact, by the
    separating axis theorem's fifteen axes.
    """
    corners = np.array([[x, y, z, 1.0] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    a = (corners @ first.T)[:, :3]
    b = (corners @ second.T)[:, :3]
    axes = [*first[:3, :3].T, *second[:3, :3].T]
    axes += [np.cross(u, v) for u in first[:3, :3].T for v in second[:3, :3].T]
    for axis in axes:
        if np.linalg.norm(axis) < 1e-12:
            continue
        pa, pb = a @ axis, b @ axis
        if pa.max() < pb.min() - 1e-9 or pb.max() < pa.min() - 1e-9:
            return True
    return False


@pytest.mark.parametrize("convex", [False, True])
def test_agrees_with_separating_axes(convex):
    rng = np.random.default_rng(1)
    count = 40
    matrices = placed(*rng.uniform(0, 3, (count, 3)), rotations=[rotation(rng) for _ in range(count)])
    cubes = scene(convex)
    check_boxes(cubes, [box()], matrices, np.zeros(count, np.int64))
    found = cubes.collides(matrices, np.zeros(count, np.int64)).pairs
    pairs = np.column_stack(np.triu_indices(count, 1)).astype(np.int64)
    touching = {tuple(row) for row in found.tolist()}
    hits = [tuple(row) in touching for row in pairs.tolist()]
    expected = [not separated(matrices[i], matrices[j]) for i, j in pairs]
    # as surfaces too: triangles miss only a solid wholly inside the other,
    # which a cube can't be of another the same size
    assert hits == expected
    assert any(expected) and not all(expected)


def test_both_kernels_agree_on_distance():
    rng = np.random.default_rng(2)
    count = 20
    matrices = placed(*rng.uniform(0, 8, (count, 3)), rotations=[rotation(rng) for _ in range(count)])
    index = np.zeros(count, np.int64)
    meshes = scene(False).distances(matrices, index).distances
    solids = scene(True).distances(matrices, index).distances
    apart = solids > 1e-6
    assert apart.any()
    assert meshes[apart] == pytest.approx(solids[apart], abs=1e-6)


def test_large_convex_measures_as_its_corners():
    # past 32 vertices coal finds a solid's farthest vertex by climbing its
    # edges from a warm start, here over faces that are grids of coplanar
    # vertices, level to any direction square to them: the same solid as the
    # cube of 8 corners, which it finds by looking at every vertex
    line = np.linspace(0, 1, 4)
    grid = np.array([[u, v] for u in line for v in line])
    cell = np.array([4 * i + j for i in range(3) for j in range(3)], dtype=np.int64)
    triangles = np.vstack([cell[:, None] + [0, 4, 5], cell[:, None] + [0, 5, 1]])
    sides = [np.insert(grid, axis, side, axis=1) for axis in range(3) for side in (0.0, 1.0)]
    vertices, merged = np.unique(np.vstack(sides), axis=0, return_inverse=True)
    # np.unique's inverse is intp: int32 on 32-bit
    faces = merged.reshape(6, 16)[:, triangles].reshape(-1, 3).astype(np.int64)
    assert len(vertices) == 56
    rng = np.random.default_rng(3)
    count = 30
    # half of them square to each other, so faces meet faces
    rotations = [np.eye(3)] * (count // 2) + [rotation(rng) for _ in range(count // 2)]
    matrices = placed(*rng.uniform(0, 2.5, (count, 3)), rotations=rotations)
    index = np.zeros(count, np.int64)
    corners, gridded = scene(True), scene(True, (vertices, faces))
    expected, measured = corners.distances(matrices, index), gridded.distances(matrices, index)
    assert (expected.distances < -1e-3).any() and (expected.distances > 1e-3).any()
    assert measured.distances == pytest.approx(expected.distances, abs=1e-5)
    assert np.array_equal(gridded.collides(matrices, index).pairs, corners.collides(matrices, index).pairs)
    # no pair's answer depends on the pairs measured before it
    backward = gridded.distances(matrices, index, pairs=measured.pairs[::-1])
    assert np.array_equal(backward.distances, measured.distances[::-1])


def test_overlapping_convex_solids_collide():
    # like solids overlapping deeply: a GJK started between their centers
    # often stops on a simplex through the origin, sure of the overlap but
    # with no depth, which coal alone would count as a gap
    rng = np.random.default_rng(15)
    count = 60
    matrices = placed(*rng.uniform(0, 3, (count, 3)), rotations=[rotation(rng) for _ in range(count)])
    index = np.zeros(count, np.int64)
    balls = scene(True, sphere(10, 20))
    measured = balls.distances(matrices, index)
    overlapping = measured.pairs[measured.distances < 0]
    assert len(overlapping) > 100
    assert np.array_equal(balls.collides(matrices, index, pairs=measured.pairs).pairs, overlapping)


@pytest.mark.parametrize(
    ("matrix", "match"),
    [
        (np.diag([2.0, 1.0, 1.0, 1.0]), "rigid"),
        (np.diag([-1.0, 1.0, 1.0, 1.0]), "rigid"),
        (np.vstack([np.eye(4)[:3], [0.0, 0.0, 1.0, 1.0]]), "last row"),
    ],
)
def test_matrices_must_be_rigid(matrix, match):
    with pytest.raises(ValueError, match=match):
        scene(False).collides(matrix[None].copy())


def test_instances_are_checked():
    one = scene(False)
    with pytest.raises(ValueError, match="out of range"):
        one.collides(None, np.array([0, 1], dtype=np.int64))
    with pytest.raises(ValueError, match="one row per instance"):
        one.collides(placed(0.0, 1.0, 2.0), np.zeros(2, np.int64))
    with pytest.raises(ValueError, match="one instance per mesh"):
        one.collides(placed(0.0, 1.0))
    with pytest.raises(ValueError, match="out of range"):
        one.collides(placed(0.0, 1.0), np.zeros(2, np.int64), pairs=np.array([[0, 2]], dtype=np.int64))
    with pytest.raises(ValueError, match="twice"):
        one.collides(placed(0.0, 1.0), np.zeros(2, np.int64), pairs=np.array([[1, 1]], dtype=np.int64))


def refusals_by_schedule(call) -> set[str]:
    # what `call` is refused with, as the serial loop runs it, on the pool's
    # own schedule, and on drawn ones
    said = set()
    try:
        for schedule in range(-1, 9):
            trimkit._schedule(schedule)
            with pytest.raises(ValueError, match="instance") as refused:
                call()
            said.add(str(refused.value))
    finally:
        trimkit._schedule(0)
    return said


@pytest.mark.parametrize(
    ("spoil", "said"),
    [
        (lambda m, _: m.__setitem__((slice(None), 0, 0), 2.0), "must be rigid: instance 7001 "),
        (lambda m, _: m.__setitem__((slice(None), 3, 0), 1.0), "the last row of instance 7001 is not"),
        (lambda m, _: m.__setitem__((slice(None), 0, 3), 9.99e29), "instance 7001 is placed beyond"),
        (lambda _, i: i.__setitem__(slice(None), 1), "names a mesh out of range at instance 7001"),
    ],
)
def test_a_refusal_names_the_first_bad_instance(spoil, said):
    # many instances checked on many threads at once, the same thing wrong
    # with thousands of them and something else with the last: every schedule
    # names the first, as a serial loop does
    count = 20_000
    matrices = np.tile(np.eye(4), (count, 1, 1))
    index = np.zeros(count, dtype=np.int64)
    spoil(matrices[7001:-1:3], index[7001:-1:3])
    matrices[-1, 3, 3] = 2.0 if "beyond" not in said else 1.0
    wide = scene(True, box((-1e28, -1e28, -1e28), (1e28, 1e28, 1e28)))
    none = np.zeros((0, 2), dtype=np.int64)
    for call in (
        lambda: wide.collides(matrices, index, pairs=none),
        lambda: wide.distances(matrices, index, pairs=none),
        lambda: wide.boxes(matrices, index),
    ):
        (message,) = refusals_by_schedule(call)
        assert said in message
    if "rigid" not in said:
        # and a ray scene, which reads its instances with the same code
        rays = trimkit.RayScene([box((-1e28, -1e28, -1e28), (1e28, 1e28, 1e28))])
        (message,) = refusals_by_schedule(lambda: rays.boxes(matrices, index))
        assert said in message


@pytest.mark.parametrize(
    ("bad", "said"),
    [
        ((0, 2), "out of range at row 30001"),
        ((-1, 0), "out of range at row 30001"),
        ((1, 1), "twice at row 30001"),
    ],
)
def test_a_refusal_names_the_first_bad_pair(bad, said):
    # the same for the pairs a query names, wrong in both ways after the first
    two = scene(True, box(), box())
    pairs = np.tile(np.array([[0, 1]], dtype=np.int64), (200_000, 1))
    pairs[30_001::7] = bad
    pairs[30_002::7] = (0, 9)
    pairs[30_003::7] = (0, 0)
    for call in (
        lambda: two.collides(pairs=pairs),
        lambda: two.collides(pairs=pairs, return_distance=True),
        lambda: two.distances(pairs=pairs),
    ):
        (message,) = refusals_by_schedule(call)
        assert said in message


def test_answers_are_the_same_on_any_schedule():
    # every kernel in one batch, so what a thread keeps from pair to pair
    # (coal's solver, its results, a walk's stack) follows each other kernel
    # in every order the schedules draw: the answers stay the serial loop's
    rng = np.random.default_rng(17)
    mixed = scene([True, True, False, False], box(), sphere(8, 12), box(), sphere(6, 9))
    count = 3_000
    index = rng.integers(0, 4, count)
    matrices = placed(*rng.uniform(0, 6, (count, 3)), rotations=[rotation(rng) for _ in range(count)])
    first = np.arange(count, dtype=np.int64)
    pairs = np.stack([first, (first + rng.integers(1, count, count)) % count], axis=1)
    pairs = np.tile(pairs, (3, 1))

    def answers():
        return [
            *collision_fields(mixed.distances(matrices, index, pairs=pairs)),
            *collision_fields(mixed.distances(matrices, index, pairs=pairs, upper_bound=0.5)),
            *collision_fields(
                mixed.collides(matrices, index, pairs=pairs, return_distance=True, maximum_contacts=3)
            ),
            mixed.collides(matrices, index, pairs=pairs).pairs,
            mixed.collides(matrices, index).pairs,
            mixed.boxes(matrices, index).boxes(),
        ]

    try:
        trimkit._schedule(-1)
        serial = answers()
        for schedule in range(8):
            trimkit._schedule(schedule)
            for got, want in zip(answers(), serial, strict=True):
                assert got.tobytes() == want.tobytes()
    finally:
        trimkit._schedule(0)


def test_arrays_written_during_a_call_are_refused_or_answered():
    # another thread writes values out of range into a query's arrays, and
    # back, all the while: what is checked is a copy, so each call is refused
    # or answers for instances it has, and none reads past them
    import threading

    count = 6_000
    one = scene(True)
    matrices = placed(*np.random.default_rng(2).uniform(0, 40, (count, 3)))
    index = np.zeros(count, dtype=np.int64)
    pairs = np.arange(count - 1, dtype=np.int64)[:, None] + [0, 1]
    calls = [
        lambda: one.collides(matrices, index, pairs=pairs),
        lambda: one.collides(matrices, index, pairs=pairs, return_distance=True),
        lambda: one.distances(matrices, index, pairs=pairs),
    ]
    done = threading.Event()

    def write():
        while not done.is_set():
            for array, bad in ((index, 1 << 40), (pairs, -(1 << 40)), (matrices, np.nan)):
                kept = array[4_321].copy()
                array[4_321] = bad
                array[4_321] = kept

    writer = threading.Thread(target=write)
    writer.start()
    try:
        for turn in range(300):
            try:
                found = calls[turn % len(calls)]().pairs
            except ValueError:
                continue
            assert ((found >= 0) & (found < count)).all()
    finally:
        done.set()
        writer.join()


def test_convex_scalar_is_every_mesh():
    meshes = [box(), box((0.5, 0.5, 0.5), (2, 2, 2))]
    matrices = placed(0.0, 0.0)
    for scalar in (True, False):
        mask = np.full(len(meshes), scalar)
        every = trimkit.CollisionScene(meshes, convex=scalar).distances(matrices)
        masked = trimkit.CollisionScene(meshes, convex=mask).distances(matrices)
        for a, b in zip(collision_fields(every), collision_fields(masked), strict=True):
            assert np.array_equal(a, b, equal_nan=True)
    # the default is none, and the two answers differ: one solid inside the
    # other is penetrated, two surfaces crossing touch
    default = trimkit.CollisionScene(meshes).distances(matrices).distances
    assert np.array_equal(default, trimkit.CollisionScene(meshes, convex=False).distances(matrices).distances)
    assert default[0] == 0.0
    assert trimkit.CollisionScene(meshes, convex=True).distances(matrices).distances[0] < 0.0


def test_convex_is_a_promise():
    # a box whose top face dips to a vertex inside it: not convex, but its
    # vertices' hull is the box, which is what a convex mesh is measured as
    vertices, faces = box()
    dented = np.vstack([vertices, [[0.5, 0.5, 0.6]]])
    top = [[1, 5, 8], [5, 7, 8], [7, 3, 8], [3, 1, 8]]
    dented = dented, np.vstack([faces[:-2], top])
    probe = box((0.4, 0.4, 0.9), (0.6, 0.6, 1.9))
    matrices, pairs = placed(0.0, 0.0), np.array([[0, 1]], dtype=np.int64)
    honest = scene(True, box(), probe).distances(matrices, pairs=pairs)
    promised = scene(True, dented, probe).distances(matrices, pairs=pairs)
    for a, b in zip(collision_fields(honest), collision_fields(promised), strict=True):
        assert np.array_equal(a, b)
    assert np.isclose(promised.distances[0], -0.1)
    # measured as the surface it is, the probe sits in the dent untouched
    assert scene(False, dented, probe).collides(matrices, pairs=pairs).pairs.shape == (0, 2)
    with pytest.raises(ValueError, match=r"^meshes\[0\] is convex, so it needs faces$"):
        trimkit.CollisionScene([(vertices, faces[:0])], convex=True)
    with pytest.raises(ValueError, match="one row per mesh"):
        trimkit.CollisionScene([box()], convex=np.array([True, False]))
    with pytest.raises(TypeError, match="convex"):
        trimkit.CollisionScene([box()], convex=np.array([1], dtype=np.int64))
    with pytest.raises(TypeError, match="convex"):
        trimkit.CollisionScene([box()], convex=None)
    # a sphere's surface is a convex solid
    scene(True, sphere(10, 20))


def test_shared_scene():
    # one scene queried from many threads at once gives the serial answers
    rng = np.random.default_rng(3)
    count = 60
    matrices = placed(*rng.uniform(0, 4, (count, 3)), rotations=[rotation(rng) for _ in range(count)])
    index = rng.integers(0, 2, count)
    shared = scene([False, True], sphere(12, 24), sphere(12, 24))
    check_boxes(shared, [sphere(12, 24)] * 2, matrices, index)
    expected = shared.distances(matrices, index)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: shared.distances(matrices, index), range(16)))
    for result in results:
        for got, want in zip(collision_fields(result), collision_fields(expected), strict=True):
            assert np.array_equal(got, want, equal_nan=True)


def test_one_mesh_many_instances():
    # instances place meshes: one cube built once, placed three times, two of
    # them overlapping, and the same answer as three separate cube meshes
    one = scene(False)
    three = scene(False, box(), box(), box())
    matrices = placed(0.0, 0.5, 5.0)
    assert one.collides(matrices, np.zeros(3, np.int64)).pairs.tolist() == [[0, 1]]
    assert three.collides(matrices).pairs.tolist() == [[0, 1]]


def test_convex_is_a_solid_against_every_mesh():
    # a small plain mesh inside a convex box touches it, either way round,
    # and its distance to the solid is negative; as two surfaces it doesn't
    inner, outer = box((0.4, 0.4, 0.4), (0.6, 0.6, 0.6)), box()
    mixed = scene([False, True], inner, outer)
    flipped = scene([True, False], outer, inner)
    assert mixed.collides().pairs.tolist() == [[0, 1]]
    assert flipped.collides().pairs.tolist() == [[0, 1]]
    # the inner surface is 0.4 inside the solid's boundary, either way round
    assert mixed.distances().distances[0] == pytest.approx(-0.4, abs=1e-9)
    assert flipped.distances().distances[0] == pytest.approx(-0.4, abs=1e-9)
    # apart, a mixed pair measures the same as two surfaces, either way round
    matrices = placed(0.0, 2.0)
    for order in ([False, True], [True, False]):
        two = scene(order, box(), box())
        result = two.distances(matrices)
        distance, points, normals = result.distances, result.points, result.normals
        assert distance == pytest.approx([1.0])
        assert points[0, 0, 0] == pytest.approx(1.0) and points[0, 1, 0] == pytest.approx(2.0)
        assert normals[0] == pytest.approx([1.0, 0.0, 0.0])


def test_boxes_bound_tightly():
    # a long thin bar lying diagonally in its own frame, straightened by its
    # instance's rotation: its vertices' box, rotated, would reach a parallel
    # bar 3 away, while its oriented box doesn't, and either way a pair past
    # `upper_bound` is infinitely far
    vertices, faces = box((0, 0, 0), (10, 0.1, 0.1))
    diagonal = np.array([[np.sqrt(0.5), -np.sqrt(0.5), 0], [np.sqrt(0.5), np.sqrt(0.5), 0], [0, 0, 1]])
    turned = np.ascontiguousarray(vertices @ diagonal.T)
    straighten = np.eye(4)
    straighten[:3, :3] = diagonal.T
    beside = np.eye(4)
    beside[1, 3] = 3.0
    bars = scene(False, (turned, faces), (vertices, faces))
    matrices = np.stack([straighten, beside])
    check_boxes(bars, [(turned, faces), (vertices, faces)], matrices)
    # the turned bar's box comes from its oriented box, so the two bars'
    # boxes don't meet, where its vertices' box, turned, reaches past y = 3
    turned_box, beside_box = bars.boxes(matrices).boxes()
    assert turned_box[1, 1] < beside_box[0, 1]
    assert bars.distances(matrices, upper_bound=1.0).distances.tolist() == [np.inf]
    assert bars.distances(matrices).distances == pytest.approx([2.9])


@pytest.mark.parametrize("convex", [False, True])
def test_boxes_hold_far_and_tiny_meshes(convex):
    # Found by review: a box rebuilt from its center and half extent lost
    # its small end beside a far one ([-1, 1e17] came back starting at 0) and
    # a needle's tip. Placed where they are, each box is exactly its
    # vertices' least and greatest
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    far = np.array([[-1.0, 0.0, 0.0], [1e17, 0.0, 0.0], [0.0, 1.0, 0.0]])
    needle = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1e-300, 0.0]])
    for vertices in (far, needle):
        (corners,) = scene(convex, (vertices, faces)).boxes().boxes()
        assert corners.tolist() == [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()]


@pytest.mark.parametrize("convex", [(False, False), (False, True), (True, False), (True, True)])
def test_upper_bound_is_exact(convex):
    # two spheres whose boxes come within the bound while the spheres don't:
    # past the bound is infinitely far, with nothing measured, and anything
    # at most that far is measured exactly as without a bound
    two = scene(list(convex), sphere(), sphere())
    matrices = placed(0.0, (2.2, 2.2, 2.2))
    result = two.distances(matrices)
    measured, points, normals = result.distances, result.points, result.normals
    gap = measured[0]
    # the gap a brute-force minimum over every vertex of either sphere against
    # every triangle of the other gives (2026-11-09), from each kernel alike
    assert gap == pytest.approx(1.813354063143859, abs=1e-9)
    result = two.distances(matrices, upper_bound=1.0)
    far, far_points, far_normals = result.distances, result.points, result.normals
    assert far.tolist() == [np.inf]
    assert np.isnan(far_points).all() and np.isnan(far_normals).all()
    for bound in (gap, np.nextafter(gap, np.inf), 2.0):
        result = two.distances(matrices, upper_bound=bound)
        near, near_points, near_normals = result.distances, result.points, result.normals
        assert near.tolist() == measured.tolist()
        assert np.array_equal(near_points, points) and np.array_equal(near_normals, normals)
    assert two.distances(matrices, upper_bound=np.nextafter(gap, 0.0)).distances.tolist() == [np.inf]


def exact_rotation(rng) -> np.ndarray:
    # a rotation from a uniform quaternion with only +, *, / and a square
    # root, each correctly rounded, so every platform builds the same bits
    # (QR goes through LAPACK, and normal draws through libm)
    w, x, y, z = (float(v) for v in rng.uniform(-1.0, 1.0, 4))
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


@pytest.mark.parametrize("convex", [False, True])
def test_upper_bound_at_the_distance_measures_it(convex):
    # Found by review: the cull and coal's early stops held rounded lower
    # bounds to the bare bound, so about 5% of convex pairs exactly that far
    # came back infinitely far. Over many poses, a bound of exactly the
    # distance measures the pair as no bound does, and the double just below
    # it doesn't
    rng = np.random.default_rng(7)
    two = scene(convex, box(), box())
    for _ in range(300):
        offset = rng.uniform(-3.0, 3.0, 3)
        matrices = placed(0.0, offset, rotations=[exact_rotation(rng), exact_rotation(rng)])
        unbounded = two.distances(matrices)
        gap = unbounded.distances[0]
        if not gap > 0:
            continue  # overlapping: no bound below it to ask about
        at = two.distances(matrices, upper_bound=gap)
        assert at.distances.tolist() == [gap], offset.tolist()
        assert np.array_equal(at.points, unbounded.points) and np.array_equal(at.normals, unbounded.normals)
        below = two.distances(matrices, upper_bound=np.nextafter(gap, 0.0))
        assert below.distances.tolist() == [np.inf], offset.tolist()


@pytest.mark.parametrize("offset", [1.7, 0.6], ids=["apart", "penetrating"])
def test_distance_gradient(offset):
    # what a planner differentiates: for two convex solids, moving the second
    # by a small step changes the signed distance by the normal along that
    # step, and turning it about its origin by the closest point's lever arm
    rng = np.random.default_rng(3)
    two = scene(True, *[box((-0.5,) * 3, (0.5,) * 3)] * 2)
    turned = placed(0.0, (offset, 0.2, 0.1), rotations=[np.eye(3), rotation(rng)])
    result = two.distances(turned)
    distance, points, normals = result.distances, result.points, result.normals
    lever = points[0, 1] - turned[1, :3, 3]
    step = 1e-4
    for _ in range(4):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        moved = []
        for sign in (1.0, -1.0):
            matrices = turned.copy()
            matrices[1, :3, 3] += sign * step * direction
            moved.append(two.distances(matrices).distances[0])
        assert (moved[0] - moved[1]) / (2 * step) == pytest.approx(normals[0] @ direction, abs=1e-3)
        moved = []
        for sign in (1.0, -1.0):
            angle = sign * step
            axis = np.array(
                [
                    [0, -direction[2], direction[1]],
                    [direction[2], 0, -direction[0]],
                    [-direction[1], direction[0], 0],
                ]
            )
            spin = np.eye(3) + np.sin(angle) * axis + (1 - np.cos(angle)) * axis @ axis
            matrices = turned.copy()
            matrices[1, :3, :3] = spin @ turned[1, :3, :3]
            moved.append(two.distances(matrices).distances[0])
        assert (moved[0] - moved[1]) / (2 * step) == pytest.approx(
            np.cross(lever, normals[0]) @ direction, abs=1e-3
        )
    assert (distance[0] > 0) == (offset > 1.0)


def test_stacked_poses_are_one_call():
    # N poses of an L-link chain as N * L instances, each pose's pairs named:
    # one call answers exactly what N calls of one pose each do
    rng = np.random.default_rng(5)
    links = [box((0, 0, 0), (1.0, 0.2, 0.2)), box((0, 0, 0), (0.3, 0.3, 0.3)), sphere(8, 12)]
    chain = scene(True, *links)
    poses, count = 6, len(links)
    matrices = placed(
        *rng.uniform(-0.6, 0.6, size=(poses * count, 3)),
        rotations=[rotation(rng) for _ in range(poses * count)],
    )
    one = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
    pairs = np.concatenate([one + count * pose for pose in range(poses)])
    index = np.tile(np.arange(count, dtype=np.int64), poses)
    check_boxes(chain, links, matrices, index)
    stacked = chain.distances(matrices, index, pairs=pairs)
    touching = chain.collides(matrices, index, pairs=pairs)
    alone = [chain.distances(matrices[count * pose : count * (pose + 1)], pairs=one) for pose in range(poses)]
    # the same rows, each pose's pairs offset to its own instances
    shifted = [
        trimkit.CollisionResult(
            result.pairs + count * pose, result.faces, result.distances, result.points, result.normals
        )
        for pose, result in enumerate(alone)
    ]
    for stacked_output, *alone_output in zip(
        collision_fields(stacked), *(collision_fields(result) for result in shifted), strict=True
    ):
        assert np.array_equal(stacked_output, np.concatenate(alone_output), equal_nan=True)
    expected = [
        chain.collides(matrices[count * pose : count * (pose + 1)], pairs=one).pairs + count * pose
        for pose in range(poses)
    ]
    assert len(touching) > 0
    assert touching.pairs.tolist() == np.concatenate(expected).tolist()


def test_pairs_and_options_are_keywords():
    # instances are positional; everything after them is named, so a call
    # reads the same in ten years
    two = scene(True, box(), box((2, 0, 0), (3, 1, 1)))
    with pytest.raises(TypeError):
        two.collides(None, None, np.array([[0, 1]], dtype=np.int64))
    with pytest.raises(TypeError):
        two.distances(None, None, np.array([[0, 1]], dtype=np.int64))
    assert two.collides(pairs=np.array([[0, 1]], dtype=np.int64), margin=1.5).pairs.tolist() == [[0, 1]]


def overlap_depth(first: np.ndarray, second: np.ndarray) -> float:
    """
    How deep two unit cubes placed by rigid transforms overlap: the least
    translation that separates them, which for two boxes is the smallest
    overlap along the separating axis theorem's fifteen axes, exactly.
    """
    corners = np.array([[x, y, z, 1.0] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    a = (corners @ first.T)[:, :3]
    b = (corners @ second.T)[:, :3]
    axes = [*first[:3, :3].T, *second[:3, :3].T]
    axes += [np.cross(u, v) for u in first[:3, :3].T for v in second[:3, :3].T]
    depths = []
    for axis in axes:
        length = np.linalg.norm(axis)
        if length < 1e-12:
            continue
        pa, pb = a @ (axis / length), b @ (axis / length)
        depths.append(min(pa.max() - pb.min(), pb.max() - pa.min()))
    return min(depths)


def test_coincident_convex_cubes_overlap_by_their_width():
    # two unit cubes in the same place, as solids: each contact is 1 deep
    # along a unit axis, at no face, with witness points in both cubes
    cubes = scene(True)
    result = cubes.collides(placed(0.0, 0.0), np.zeros(2, np.int64), return_distance=True)
    assert result.pairs.tolist() == [[0, 1]]
    assert result.faces.tolist() == [[-1, -1]]
    assert result.distances == pytest.approx([-1.0], abs=1e-9)
    assert np.sort(np.abs(result.normals[0])) == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)
    assert ((result.points >= -1e-9) & (result.points <= 1.0 + 1e-9)).all()


def test_contact_depth_is_the_separating_axis_overlap():
    # random rigid poses of two convex unit cubes: every touching pair's one
    # contact is exactly as deep as the separating axes say, its normal turns
    # the pair apart, and the pairs are the ones `collides` finds alone
    rng = np.random.default_rng(11)
    cubes = scene(True)
    measured = 0
    for _ in range(60):
        matrices = placed(0.0, rng.uniform(-1.2, 1.2, 3), rotations=[rotation(rng), rotation(rng)])
        index = np.zeros(2, np.int64)
        result = cubes.collides(matrices, index, return_distance=True)
        assert result.pairs.tolist() == cubes.collides(matrices, index).pairs.tolist()
        if len(result) == 0:
            assert separated(matrices[0], matrices[1])
            continue
        measured += 1
        assert result.distances[0] == pytest.approx(-overlap_depth(matrices[0], matrices[1]), abs=1e-6)
        assert np.linalg.norm(result.normals[0]) == pytest.approx(1.0)
        # moving the second cube along the normal by the depth separates them
        moved = matrices.copy()
        moved[1, :3, 3] += result.normals[0] * (-result.distances[0] + 1e-6)
        assert separated(moved[0], moved[1])
    assert measured > 10


def test_mesh_contacts_name_real_faces():
    # two triangle surfaces crossing: every contact names a real triangle of
    # each mesh, and each witness point lies on its own triangle's plane. A
    # surface has no inside, so a contact is never negative: crossing, it is
    # 0 apart with a NaN normal, as `distances` measures it, never coal's
    # depth of two crossing triangles taken as solids
    rng = np.random.default_rng(12)
    meshes = [sphere(10, 20), box()]
    surfaces = scene(False, *meshes)
    for _ in range(10):
        # a unit sphere centered beside the unit box, so their surfaces cross
        center = np.array([1.0, 0.5, 0.5]) + rng.uniform(-0.2, 0.2, 3)
        matrices = placed(center, 0.0, rotations=[rotation(rng), np.eye(3)])
        result = surfaces.collides(matrices, return_distance=True, maximum_contacts=50)
        assert len(result) > 0
        touching = result.distances == 0
        assert (result.distances >= 0).all() and touching.any() and np.isnan(result.normals[touching]).all()
        for side in range(2):
            vertices, faces = meshes[side]
            assert ((result.faces[:, side] >= 0) & (result.faces[:, side] < len(faces))).all()
            corners = (
                vertices[faces[result.faces[:, side]]] @ matrices[side, :3, :3].T + matrices[side, :3, 3]
            )
            normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            offset = ((result.points[:, side] - corners[:, 0]) * normal).sum(axis=1)
            assert np.abs(offset).max() < 1e-9


def test_maximum_contacts_bounds_rows_per_pair():
    # at most that many contacts per pair, every touching pair still named,
    # and asking for more never finds fewer
    rng = np.random.default_rng(13)
    surfaces = scene(False, sphere(10, 20), sphere(10, 20), box())
    matrices = placed(0.0, (0.5, 0.2, 0.0), (0.2, 0.5, 0.3), rotations=[rotation(rng) for _ in range(3)])
    touching = surfaces.collides(matrices).pairs.tolist()
    assert len(touching) > 1
    found = []
    for maximum in (1, 2, 5, 50):
        result = surfaces.collides(matrices, return_distance=True, maximum_contacts=maximum)
        rows, counts = np.unique(result.pairs, axis=0, return_counts=True)
        assert rows.tolist() == touching
        assert (counts <= maximum).all()
        found.append(len(result))
    assert found == sorted(found) and found[0] == len(touching) and found[-1] > found[0]
    with pytest.raises(ValueError, match="maximum_contacts"):
        surfaces.collides(matrices, return_distance=True, maximum_contacts=0)


def test_fields_are_none_unless_measured():
    # without `return_distance` a query finds only pairs: the rest is None,
    # never a placeholder, and a result built by hand holds what it's given
    cubes = scene(True)
    matrices, index = placed(0.0, 0.5, 5.0), np.zeros(3, np.int64)
    fast = cubes.collides(matrices, index)
    assert fast.pairs.tolist() == [[0, 1]] and len(fast) == 1
    assert fast.faces is None and fast.distances is None and fast.points is None and fast.normals is None
    measured = cubes.collides(matrices, index, return_distance=True)
    assert (
        all(field is not None for field in collision_fields(measured))
        and len(collision_fields(measured)) == 5
    )
    given = trimkit.CollisionResult(
        np.array([[0, 1], [2, 3]], dtype=np.int64), distances=np.array([1.0, np.inf])
    )
    assert given.distances.tolist() == [1.0, np.inf] and given.faces is None and len(given) == 2
    with pytest.raises(ValueError, match="one row per pair"):
        trimkit.CollisionResult(np.array([[0, 1]], dtype=np.int64), distances=np.zeros(2))
    with pytest.raises(TypeError, match="faces"):
        trimkit.CollisionResult(np.array([[0, 1]], dtype=np.int64), faces=np.zeros((1, 2)))


def test_distance_faces_are_real_or_convex():
    # a distance names the closest triangle of each mesh, -1 for a convex
    # solid, and -1 for both when the pair is past the bound
    meshes = [sphere(10, 20), box()]
    matrices = placed(0.0, 3.0)
    for convex in ([False, False], [False, True], [True, False], [True, True]):
        result = scene(convex, *meshes).distances(matrices)
        for side in range(2):
            face = result.faces[0, side]
            if convex[side]:
                assert face == -1
            else:
                assert 0 <= face < len(meshes[side][1])
        far = scene(convex, *meshes).distances(matrices, upper_bound=0.5)
        assert far.faces.tolist() == [[-1, -1]] and far.distances.tolist() == [np.inf]
