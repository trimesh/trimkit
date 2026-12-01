"""
Fuzz the Python boundary of every function: random dtypes, shapes, strides,
read-only flags and values go in, and each call must either raise
ValueError or TypeError, or return fresh arrays with indices in range: the
same, to the bit, made as a serial loop and on a schedule drawn from the input.
Run by `uv run scripts fuzz`, after the native harnesses, against an ASan build.
"""

import pathlib
import sys
import warnings
import zlib

import atheris

# the tests' helpers, for the sweep's registry
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tests"))

with atheris.instrument_imports():
    import helpers
    import numpy as np

    import trimkit
DTYPES = [np.float64, np.float32, np.int64, np.int32, np.uint32, np.uint8, np.int16, np.bool_]
# a dtype that casts safely is converted with a warning: here that is only noise
warnings.filterwarnings("ignore", category=UserWarning)


def array(data: atheris.FuzzedDataProvider, columns: int | None, dtype=None) -> np.ndarray:
    rows = data.ConsumeIntInRange(0, 40)
    shape = (
        (rows,)
        if columns is None
        else (rows, data.ConsumeIntInRange(0, 4) if data.ConsumeBool() else columns)
    )
    dtype = dtype or DTYPES[data.ConsumeIntInRange(0, len(DTYPES) - 1)]
    raw = data.ConsumeBytes(int(np.prod(shape)) * np.dtype(dtype).itemsize * 2)
    flat = np.frombuffer(raw.ljust(int(np.prod(shape)) * np.dtype(dtype).itemsize * 2, b"\0"), dtype=dtype)
    # every other element, so the array may arrive strided
    out = (
        flat[::2].reshape(shape) if data.ConsumeBool() else flat[: int(np.prod(shape))].reshape(shape).copy()
    )
    if data.ConsumeBool():
        out.flags.writeable = False
    return out


def indices(data: atheris.FuzzedDataProvider, count: int) -> np.ndarray:
    rows = data.ConsumeIntInRange(0, 60)
    values = data.ConsumeIntListInRange(rows * 3, -2, max(count, 1) + 1)
    return np.array(values + [0] * (rows * 3 - len(values)), dtype=np.int64).reshape((rows, 3))


def check(result) -> None:
    # every array, however deeply nested, dicts' too, is fresh: writable and C-contiguous
    for leaf in helpers.leaves(result):
        if isinstance(leaf, np.ndarray):
            assert leaf.flags.writeable and leaf.flags.c_contiguous


def case_triangulate(data: atheris.FuzzedDataProvider):
    def ring() -> np.ndarray:
        # a small integer lattice now and then: duplicate vertices, rings
        # that touch, and edges that cross, which CDT refuses
        if data.ConsumeBool():
            rows = data.ConsumeIntInRange(0, 12)
            return np.array(data.ConsumeIntListInRange(2 * rows, -4, 4), dtype=np.float64).reshape((rows, 2))
        return array(data, 2)

    exterior = ring()
    interiors = [ring() for _ in range(data.ConsumeIntInRange(0, 3))]
    engine = [None, *trimkit.TriangulateEngine][data.ConsumeIntInRange(0, len(trimkit.TriangulateEngine))]
    vertices, faces = trimkit.triangulate(exterior, interiors, engine=engine)
    assert faces.max(initial=0) < max(len(vertices), 1)
    result = (vertices, faces)
    return result


def case_svg_parse(data: atheris.FuzzedDataProvider):
    text = data.ConsumeUnicodeNoSurrogates(200)
    stop = data.ConsumeBool()
    if stop:
        # a NUL or non-ASCII character ends the path data where it is
        bad = data.PickValueInList(["\0", "\u00e9", "\u2003", "\U0001f600"])
        text = "M0 0 L1 1" + bad + text
    result = trimkit.exchange.svg_parse(text)
    vertices, segments = result
    assert not stop or len(segments) == 1
    assert segments.dtype == trimkit.exchange.SvgSegment and segments["points"].max(initial=-1) < len(
        vertices
    )
    # anything parsed writes, and what is written parses (check/fuzz/svgpath.cpp
    # checks what comes back)
    written = trimkit.exchange.svg_string(vertices, segments, digits=17)
    trimkit.exchange.svg_string(*trimkit.exchange.svg_parse(written))
    return result


def case_svg_string(data: atheris.FuzzedDataProvider):
    # arbitrary vertices and bytes as segments: refused cleanly or written
    size = trimkit.exchange.SvgSegment.itemsize
    raw = data.ConsumeBytes(size * data.ConsumeIntInRange(0, 4))
    segments = np.frombuffer(raw[: len(raw) // size * size], dtype=np.uint8).view(trimkit.exchange.SvgSegment)
    result = trimkit.exchange.svg_string(
        array(data, 2, np.float64), segments, digits=data.ConsumeIntInRange(-2, 20)
    )
    return result


def case_vhacd(data: atheris.FuzzedDataProvider):
    vertices = array(data, 3)
    result = trimkit.decompose(
        vertices,
        indices(data, len(vertices)),
        # every keyword, with values on both sides of each valid range
        resolution=data.ConsumeIntInRange(0, 20000),
        maximum_hulls=data.ConsumeIntInRange(0, 4),
        maximum_error=data.ConsumeFloat(),
        maximum_vertices=data.ConsumeIntInRange(0, 64),
    )
    for hull_vertices, hull_faces in result:
        assert hull_faces.max(initial=-1) < len(hull_vertices)
    return result


def case_xatlas(data: atheris.FuzzedDataProvider):
    vertices = array(data, 3)
    result = trimkit.parametrize(vertices, indices(data, len(vertices)))
    assert result[0].max(initial=0) < max(len(vertices), 1)
    return result


def case_draco_encode(data: atheris.FuzzedDataProvider):
    position = array(data, 3, np.float32)
    buffer = trimkit.exchange.draco_encode(
        indices(data, len(position)),
        [position],
        np.array([trimkit.exchange.DracoKind.POSITION], dtype=np.int64),
        quantization_bits=data.ConsumeIntInRange(-1, 31) if data.ConsumeBool() else None,
    )
    [(faces, by_id)] = trimkit.exchange.draco_decode([buffer])
    assert faces.shape[1:] == (3,) and sorted(by_id) == [0]
    return faces, by_id


def case_draco_decode(data: atheris.FuzzedDataProvider):
    count = data.ConsumeIntInRange(0, 3)
    result = trimkit.exchange.draco_decode([data.ConsumeBytes(400) for _ in range(count)])
    assert len(result) == count
    return result


def case_meshopt_encode(data: atheris.FuzzedDataProvider):
    mode = data.ConsumeIntInRange(-1, 3)
    stride = data.ConsumeIntInRange(0, 260)
    rows = np.frombuffer(data.ConsumeBytes(stride * data.ConsumeIntInRange(0, 50)), np.uint8)
    view = (
        rows[: len(rows) - len(rows) % stride].reshape(-1, stride) if stride else np.zeros((0, 0), np.uint8)
    )
    [buffer] = trimkit.exchange.meshopt_encode([view], np.array([mode], dtype=np.int64))
    [back] = trimkit.exchange.meshopt_decode(
        [buffer], np.array([[len(view), stride, mode, 0]], dtype=np.int64)
    )
    assert back.shape == view.shape
    return back


def case_meshopt_decode(data: atheris.FuzzedDataProvider):
    layout = [data.ConsumeIntInRange(-1, 600), data.ConsumeIntInRange(-1, 260)]
    layout += [data.ConsumeIntInRange(-1, 3), data.ConsumeIntInRange(-1, 5)]
    result = trimkit.exchange.meshopt_decode([data.ConsumeBytes(400)], np.array([layout], dtype=np.int64))
    assert result[0].shape == tuple(layout[:2])
    return result


def case_rays(data: atheris.FuzzedDataProvider):
    vertices = array(data, 3)
    scene = trimkit.RayScene([(vertices, indices(data, len(vertices)))])
    origins, directions = array(data, 3), array(data, 3)
    result = scene.intersect(origins, directions)
    rays, _, faces, _ = result
    assert faces.max(initial=-1) < 60 and rays.max(initial=-1) < len(origins)
    scene.intersect_any(origins, directions)
    return result


def case_instances(data: atheris.FuzzedDataProvider):
    meshes = []
    for _ in range(2):
        vertices = array(data, 3)
        meshes.append((vertices, indices(data, len(vertices))))
    scene = trimkit.RayScene(meshes)
    origins, directions = array(data, 3), array(data, 3)
    # two placements, the first asked again after the second: a remembered
    # top level answers exactly as the one built for it did
    placements = []
    for _ in range(2):
        transforms = array(data, 16).reshape((-1, 4, 4))
        placements.append((transforms, array(data, None, np.int64)))
    answers = [scene.intersect(origins, directions, *placed) for placed in (*placements, placements[0])]
    assert all(a.tobytes() == b.tobytes() for a, b in zip(answers[0], answers[2], strict=True))
    # the boxes of those instances, one each, ordered corners
    boxes = scene.boxes(*placements[0]).boxes()
    assert boxes.shape == (len(placements[0][1]), 2, 3) and (boxes[:, 0] <= boxes[:, 1]).all()
    return (*answers[0], boxes)


def case_meshoptimizer(data: atheris.FuzzedDataProvider):
    vertices = array(data, 3)
    result = trimkit.simplify(
        vertices,
        indices(data, len(vertices)),
        data.ConsumeIntInRange(-1, 70),
        maximum_error=data.ConsumeFloat(),
        lock_border=data.ConsumeBool(),
    )
    assert result[1].max(initial=-1) < len(result[0])
    assert result[2].max(initial=-1) < max(len(vertices), 1)
    return result


def rigid(data: atheris.FuzzedDataProvider, count: int) -> np.ndarray:
    # rigid transforms from fuzzed numbers, so queries reach the kernels and
    # not only the refusal of anything else: a rotation from a normalized
    # quaternion, in plain arithmetic, as numpy's BLAS threads crash under
    # Atheris's ASan runtime by themselves
    out = np.tile(np.eye(4), (count, 1, 1))
    for i in range(count):
        w, x, y, z = (data.ConsumeFloatInRange(-1.0, 1.0) for _ in range(4))
        norm = (w * w + x * x + y * y + z * z) ** 0.5
        w, x, y, z = (1.0, 0.0, 0.0, 0.0) if norm < 1e-6 else (w / norm, x / norm, y / norm, z / norm)
        out[i, :3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
        out[i, :3, 3] = [data.ConsumeFloatInRange(-10.0, 10.0) for _ in range(3)]
    return out


def case_collision(data: atheris.FuzzedDataProvider):
    meshes = []
    for _ in range(data.ConsumeIntInRange(0, 3)):
        vertices = array(data, 3)
        meshes.append((vertices, indices(data, len(vertices))))
    convex = (
        np.array([data.ConsumeBool() for _ in meshes], dtype=bool)
        if data.ConsumeBool()
        else data.ConsumeBool()
    )
    scene = trimkit.CollisionScene(meshes, convex)
    index = array(data, None, np.int64) if data.ConsumeBool() else None
    count = len(index) if index is not None else len(meshes)
    matrices = rigid(data, count) if data.ConsumeBool() else array(data, 16).reshape((-1, 4, 4))
    pairs = array(data, 2, np.int64) if data.ConsumeBool() else None
    hits = scene.collides(
        matrices,
        index,
        pairs=pairs,
        margin=data.ConsumeFloat(),
        return_distance=data.ConsumeBool(),
        maximum_contacts=data.ConsumeIntInRange(1, 4),
    )
    near = scene.distances(matrices, index, pairs=pairs, upper_bound=data.ConsumeFloat())
    out = []
    for result in (hits, near):
        found = result.pairs
        assert found.shape == (len(result), 2)
        assert found.min(initial=0) >= 0 and found.max(initial=-1) < max(count, 1)
        if result.distances is not None:
            assert result.faces.shape == (len(result), 2)
            assert result.distances.shape == (len(result),)
            assert result.points.shape == (len(result), 2, 3)
            assert result.normals.shape == (len(result), 3)
        # built again from its own fields it is the same result
        again = trimkit.CollisionResult(found, result.faces, result.distances, result.points, result.normals)
        assert len(again) == len(result)
        fields = (found, result.distances, result.points, result.normals)
        out.extend(value for value in fields if value is not None)
    boxes = scene.boxes(matrices, index).boxes()
    assert boxes.shape == (count, 2, 3) and (boxes[:, 0] <= boxes[:, 1]).all()
    return (*out, boxes)


def case_boxes(data: atheris.FuzzedDataProvider):
    d = data.ConsumeIntInRange(1, 4)
    # as corners, flat, or any shape at all
    form = data.ConsumeIntInRange(0, 2)
    bounds = array(data, 2 * d) if form < 2 else array(data, None)
    if form == 0:
        bounds = bounds.reshape((-1, 2, d))
    tree = trimkit.Boxes(bounds)
    result = tree.intersection(array(data, 2 * d).reshape((-1, 2, d)))
    assert result.shape[1:] == (2,) and result[:, 1].max(initial=-1) < len(tree)
    # every box back exactly (as the float64 a safely cast input became), and
    # the union of them
    copy = tree.boxes()
    assert copy.tobytes() == np.ascontiguousarray(bounds, dtype=np.float64).tobytes()
    if len(copy):
        assert np.array_equal(tree.bounds, [copy[:, 0].min(axis=0), copy[:, 1].max(axis=0)])
    # the k nearest as brute force finds them, to the bit: each axis's gap
    # squared, summed in axis order, then by distance and the lower box
    asked = array(data, 2 * d).reshape((-1, 2, d))
    k = data.ConsumeIntInRange(0, 5)
    hits, distances = tree.nearest(asked, maximum_hits=k)
    queries = np.asarray(asked, dtype=np.float64)
    lows, highs = copy[None, :, 0], copy[None, :, 1]
    gaps = np.maximum(np.maximum(lows - queries[:, None, 1], queries[:, None, 0] - highs), 0.0)
    squared = gaps[..., 0] * gaps[..., 0]
    for axis in range(1, d):
        squared = squared + gaps[..., axis] * gaps[..., axis]
    truth = np.sqrt(squared)
    index = np.broadcast_to(np.arange(len(copy), dtype=np.int64), truth.shape)
    order = np.lexsort((index, truth), axis=1)[:, :k]
    rows = np.repeat(np.arange(len(queries), dtype=np.int64), order.shape[1])
    assert np.array_equal(hits, np.column_stack([rows, order.ravel()]).reshape((-1, 2)))
    assert distances.tobytes() == np.take_along_axis(truth, order, axis=1).tobytes()
    return result, copy, tree.bounds, hits, distances


def case_contour(data: atheris.FuzzedDataProvider):
    threshold = data.ConsumeFloat() if data.ConsumeBool() else 0.5
    if data.ConsumeBool():
        # a volume of any dtype, or a bool one, in any layout
        values = array(data, None)
        x, y = data.ConsumeIntInRange(1, 3), data.ConsumeIntInRange(1, 3)
        voxels = values[: len(values) // (x * y) * (x * y)].reshape((x, y, -1))
        if data.ConsumeBool():
            voxels = voxels != 0
    else:
        voxels = array(data, 4 if data.ConsumeBool() else 3, np.int64)
        if voxels.ndim == 2 and voxels.shape[1] >= 3 and data.ConsumeBool():
            # rows that don't overlap, so they are meshed: each in a column of its own
            voxels = voxels.copy()
            voxels[:, :3] %= 9
            voxels[:, 0] = np.arange(len(voxels), dtype=np.int64)
            voxels[:, 3:] = voxels[:, 3:] % 9
    weights = array(data, None) if data.ConsumeBool() else None
    vertices, faces, vertex_sources = trimkit.contour(voxels, weights=weights, threshold=threshold)
    sources = voxels.size if voxels.ndim == 3 else len(voxels)
    assert vertices.shape == (len(vertex_sources), 3) and faces.shape[1:] == (3,)
    assert faces.min(initial=0) >= 0 and faces.max(initial=-1) < max(len(vertices), 1)
    assert vertex_sources.min(initial=0) >= 0 and vertex_sources.max(initial=-1) < max(sources, 1)
    return vertices, faces, vertex_sources


# every public name, the case that fuzzes it: checked against the sweep's
# registry (check/tests/helpers.py) at startup, which the tests check against
# the compiled modules, so nothing public goes unfuzzed
FUZZED = {
    "triangulate": case_triangulate,
    "exchange.svg_parse": case_svg_parse,
    "exchange.svg_string": case_svg_string,
    "decompose": case_vhacd,
    "parametrize": case_xatlas,
    "exchange.draco_encode": case_draco_encode,
    "exchange.draco_decode": case_draco_decode,
    "exchange.meshopt_encode": case_meshopt_encode,
    "exchange.meshopt_decode": case_meshopt_decode,
    "RayScene": case_instances,
    "RayScene.boxes": case_instances,
    "RayScene.intersect": case_rays,
    "RayScene.intersect_any": case_rays,
    "simplify": case_meshoptimizer,
    "contour": case_contour,
    "Boxes": case_boxes,
    "Boxes.bounds": case_boxes,
    "Boxes.boxes": case_boxes,
    "Boxes.intersection": case_boxes,
    "Boxes.nearest": case_boxes,
    "CollisionScene": case_collision,
    "CollisionScene.boxes": case_collision,
    "CollisionScene.collides": case_collision,
    "CollisionScene.distances": case_collision,
    "CollisionResult": case_collision,
    "CollisionResult.distances": case_collision,
    "CollisionResult.faces": case_collision,
    "CollisionResult.normals": case_collision,
    "CollisionResult.pairs": case_collision,
    "CollisionResult.points": case_collision,
}
NAMES = sorted(FUZZED)
if sorted(helpers.CASES) != NAMES:
    sys.exit(f"check/fuzz/atheris_bindings.py must fuzz exactly {sorted(helpers.CASES)}, not {NAMES}")


def one(data: atheris.FuzzedDataProvider):
    result = FUZZED[NAMES[data.ConsumeIntInRange(0, len(NAMES) - 1)]](data)
    check(result)
    return result


def answer(raw: bytes, schedule: int):
    """
    The input's call made on `schedule` (trimkit._schedule): what it gave, or
    the refusal it raised. Refusing bad input with ValueError or TypeError is
    a correct outcome; RuntimeError is not (a trap in the sandbox's guest is
    a draco bug to patch), and is raised
    """
    trimkit._schedule(schedule)
    try:
        return one(atheris.FuzzedDataProvider(raw)), None
    except (ValueError, TypeError, MemoryError) as refused:
        return None, type(refused)
    finally:
        trimkit._schedule(0)


def test_one_input(raw: bytes) -> None:
    # the answer a serial loop gives, to the bit, on a schedule drawn from the
    # input (check/tests/test_threads.py, test_answers_are_the_maps): or the
    # same refusal. Not memory, which more threads may use more of
    serial, serial_refused = answer(raw, -1)
    drawn, drawn_refused = answer(raw, 1 + zlib.crc32(raw) % 65536)
    if MemoryError in (serial_refused, drawn_refused):
        return
    assert drawn_refused == serial_refused, f"{drawn_refused} on a drawn schedule, {serial_refused} serially"
    if serial_refused is None:
        assert helpers.same_answers(drawn, serial), "a drawn schedule answered otherwise"


atheris.Setup(sys.argv, test_one_input)
atheris.Fuzz()
