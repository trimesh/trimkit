import numpy as np
import pytest
from helpers import box, sphere, volume

import trimkit


def test_simplifies_to_the_target_keeping_the_shape():
    vertices, faces = sphere(60, 120)
    kept_vertices, new_faces, vertex_sources = trimkit.simplify(vertices, faces, len(faces) // 10)
    # this sphere reaches its target exactly, with 698 of its 6962 vertices
    assert len(new_faces) == len(faces) // 10 == 1392
    assert len(kept_vertices) == 698
    # a subset of the input vertices, unmoved and each used
    assert len(np.unique(vertex_sources)) == len(vertex_sources)
    assert np.array_equal(np.unique(new_faces), np.arange(len(vertex_sources), dtype=np.int64))
    assert np.array_equal(kept_vertices, vertices[vertex_sources])
    # and the shape kept: the coarse sphere's volume is 0.9906 of the fine one's
    assert np.isclose(volume(kept_vertices, new_faces) / volume(vertices, faces), 0.99064273, rtol=1e-6)


def test_maximum_error_stops_it_first():
    vertices, faces = sphere(60, 120)
    _, coarse, _ = trimkit.simplify(vertices, faces, 0)
    _, fine, _ = trimkit.simplify(vertices, faces, 0, maximum_error=1e-3)
    _, none, _ = trimkit.simplify(vertices, faces, 0, maximum_error=0.0)
    assert len(coarse) < len(fine) <= len(none)


def test_lock_border_keeps_the_boundary():
    # an open grid: its outline must survive untouched
    side = 30
    x, y = np.meshgrid(np.linspace(0, 1, side), np.linspace(0, 1, side))
    vertices = np.column_stack([x.ravel(), y.ravel(), np.sin(3 * x.ravel()) * 0.1])
    corner = (
        np.arange(side - 1, dtype=np.int64)[:, None] * side + np.arange(side - 1, dtype=np.int64)
    ).ravel()
    faces = np.concatenate(
        [
            np.column_stack([corner, corner + side, corner + 1]),
            np.column_stack([corner + 1, corner + side, corner + side + 1]),
        ]
    )
    edge = np.flatnonzero((x.ravel() == 0) | (x.ravel() == 1) | (y.ravel() == 0) | (y.ravel() == 1))
    _, _, vertex_sources = trimkit.simplify(vertices, faces, 50, lock_border=True)
    assert set(edge) <= set(vertex_sources.tolist())


@pytest.mark.parametrize("extent", [2.0**-30, 2.0**90])
def test_power_of_two_scales_are_exact(extent):
    # positions are centered and scaled by a power of two inside, which is
    # exact: the same mesh at any such scale within the 1e30 bound simplifies
    # identically, to a face count or to an error that is a length, so
    # scaled with it
    vertices, faces = sphere(20, 40)
    for target, error in ((100, None), (0, 1e-2)):
        bound = {} if error is None else {"maximum_error": error}
        reference = trimkit.simplify(vertices, faces, target, **bound)
        scaled = trimkit.simplify(
            vertices * extent, faces, target, **{k: v * extent for k, v in bound.items()}
        )
        assert np.array_equal(reference[0] * extent, scaled[0])
        assert np.array_equal(reference[1], scaled[1]) and np.array_equal(reference[2], scaled[2])
        assert 0 < len(reference[1]) < len(faces)


@pytest.mark.parametrize(("offset", "extent"), [(1e7, 1.0), (-1e12, 1e3), (0.0, 1e-6), (5.0, 1e29)])
def test_any_position_and_scale(offset, extent):
    # far from the origin, tiny, or near the 1e30 bound: float32 rounds
    # differently, and the greedy collapse order follows it, so the same
    # budget rather than the same triangles: nothing collapses to a point
    vertices, faces = sphere(20, 40)
    _, reference_faces, _ = trimkit.simplify(vertices, faces, 100)
    _, moved_faces, _ = trimkit.simplify(vertices * extent + offset, faces, 100)
    assert len(moved_faces) == len(reference_faces)


def test_nothing_to_do():
    vertices, faces = box()
    # a target above the input keeps it, a soup has no shared edges to collapse
    _, kept_faces, _ = trimkit.simplify(vertices, faces, 1000)
    assert len(kept_faces) == len(faces)
    soup = vertices[faces].reshape((-1, 3))
    _, kept_faces, _ = trimkit.simplify(soup, np.arange(len(soup), dtype=np.int64).reshape((-1, 3)), 1)
    assert len(kept_faces) == len(faces)


def test_faces_must_index_the_vertices():
    vertices, faces = box()
    with pytest.raises(ValueError, match="out of range"):
        trimkit.simplify(vertices, faces + len(vertices), 4)


# -- glTF EXT_meshopt_compression ---------------------------------------------------

MODE = trimkit.exchange.MeshoptMode
FILTER = trimkit.exchange.MeshoptFilter
meshopt_skip = pytest.mark.skipif(
    __import__("sys").byteorder != "little", reason="meshopt refuses big-endian machines"
)


def modes(*values):
    return np.array(values, dtype=np.int64)


def layouts(*rows):
    return np.array(rows, dtype=np.int64).reshape((-1, 4))


def index_rows(indices, stride):
    return (
        np.ascontiguousarray(indices, dtype=np.uint16 if stride == 2 else np.uint32)
        .view(np.uint8)
        .reshape(-1, stride)
    )


@meshopt_skip
@pytest.mark.parametrize("stride", [4, 8, 12, 16, 64, 256])
@pytest.mark.parametrize("count", [0, 1, 255, 256, 257, 5000])
def test_attributes_round_trip_exactly(count, stride):
    rng = np.random.default_rng(count + stride)
    # smooth data, as attributes are, and noise, as the codec's worst case
    smooth = (np.cumsum(rng.integers(-3, 4, (count, stride)), axis=0) % 256).astype(np.uint8)
    for rows in (smooth, rng.integers(0, 256, (count, stride), dtype=np.uint8)):
        [buffer] = trimkit.exchange.meshopt_encode([rows], modes(MODE.ATTRIBUTES))
        # EXT_meshopt_compression's vertex codec is version 0: header 0xa0
        assert buffer[0] == 0xA0
        [view] = trimkit.exchange.meshopt_decode(
            [buffer], layouts([count, stride, MODE.ATTRIBUTES, FILTER.NONE])
        )
        assert view.dtype == np.uint8 and view.shape == (count, stride)
        assert np.array_equal(view, rows)


@meshopt_skip
@pytest.mark.parametrize("stride", [2, 4])
def test_indices_round_trip(stride):
    rng = np.random.default_rng(stride)
    top = 60_000 if stride == 2 else 2**31
    triangles = rng.integers(0, top, (300, 3))
    # TRIANGLES keeps each triangle and their order, but may start one at another of its vertices
    [buffer] = trimkit.exchange.meshopt_encode([index_rows(triangles, stride)], modes(MODE.TRIANGLES))
    assert buffer[0] & 0xF0 == 0xE0
    [view] = trimkit.exchange.meshopt_decode([buffer], layouts([900, stride, MODE.TRIANGLES, FILTER.NONE]))
    decoded = view.view(np.uint16 if stride == 2 else np.uint32).reshape(-1, 3).astype(np.int64)
    rotations = [np.roll(triangles, -k, axis=1) for k in range(3)]
    assert all(any(np.array_equal(d, r[i]) for r in rotations) for i, d in enumerate(decoded))
    # INDICES keeps every index exactly, that no neighbour jumps 2**30 from
    sequence = rng.integers(0, min(top, 2**30), 1000)
    [buffer] = trimkit.exchange.meshopt_encode([index_rows(sequence, stride)], modes(MODE.INDICES))
    assert buffer[0] & 0xF0 == 0xD0
    [view] = trimkit.exchange.meshopt_decode([buffer], layouts([1000, stride, MODE.INDICES, FILTER.NONE]))
    assert np.array_equal(view.view(np.uint16 if stride == 2 else np.uint32).ravel(), sequence)


@meshopt_skip
def test_indices_the_codec_would_lose_are_refused():
    # its zigzagged 32-bit differences lose the top bit of a jump of 2**30 or
    # more either way, which it doesn't say: read back, it is refused
    for sequence in ([0, 2**30], [0, 2**31], [2**31 + 5, 5]):
        with pytest.raises(ValueError, match=r"^views\[0\] can't be encoded: .*2\*\*30"):
            trimkit.exchange.meshopt_encode([index_rows(sequence, 4)], modes(MODE.INDICES))
    # a difference that wraps is a small one, and kept exactly
    for sequence in ([0, 2**30 - 1, 0], [5, 2**32 - 1, 5]):
        [buffer] = trimkit.exchange.meshopt_encode([index_rows(sequence, 4)], modes(MODE.INDICES))
        [view] = trimkit.exchange.meshopt_decode([buffer], layouts([3, 4, MODE.INDICES, FILTER.NONE]))
        assert view.view(np.uint32).ravel().tolist() == sequence


@meshopt_skip
def test_a_batch_is_its_buffers_one_at_a_time():
    rng = np.random.default_rng(0)
    views = [rng.integers(0, 256, (100 * k, 4 * k), dtype=np.uint8) for k in range(1, 9)]
    buffers = trimkit.exchange.meshopt_encode(views, modes(*[MODE.ATTRIBUTES] * len(views)))
    rows = layouts(*[[len(v), v.shape[1], MODE.ATTRIBUTES, FILTER.NONE] for v in views])
    batch = trimkit.exchange.meshopt_decode(buffers, rows)
    for i, view in enumerate(views):
        [one] = trimkit.exchange.meshopt_decode([buffers[i]], rows[i : i + 1])
        assert np.array_equal(batch[i], one) and np.array_equal(one, view)
    assert trimkit.exchange.meshopt_decode([], layouts()) == []
    assert trimkit.exchange.meshopt_encode([], modes()) == []


@meshopt_skip
def test_filters_decode_to_their_types():
    # an encoder's filtered bytes stand in for gltfpack's here: OCTAHEDRAL and
    # COLOR bytes of zeros still decode, to vectors of the right size
    count = 64
    for flt, stride in ((FILTER.OCTAHEDRAL, 4), (FILTER.OCTAHEDRAL, 8), (FILTER.QUATERNION, 8),
                        (FILTER.EXPONENTIAL, 12), (FILTER.COLOR, 4), (FILTER.COLOR, 8)):  # fmt: skip
        rows = np.zeros((count, stride), np.uint8)
        [buffer] = trimkit.exchange.meshopt_encode([rows], modes(MODE.ATTRIBUTES))
        [view] = trimkit.exchange.meshopt_decode([buffer], layouts([count, stride, MODE.ATTRIBUTES, flt]))
        assert view.shape == (count, stride)
    # EXPONENTIAL of a zero mantissa is 0.0, whatever the exponent
    rows = np.zeros((count, 4), np.uint8)
    rows[:, 3] = 7
    [buffer] = trimkit.exchange.meshopt_encode([rows], modes(MODE.ATTRIBUTES))
    [view] = trimkit.exchange.meshopt_decode(
        [buffer], layouts([count, 4, MODE.ATTRIBUTES, FILTER.EXPONENTIAL])
    )
    assert np.array_equal(view.view(np.float32), np.zeros((count, 1), np.float32))


@meshopt_skip
@pytest.mark.parametrize(
    "row, message",
    [
        ([4, 6, MODE.ATTRIBUTES, FILTER.NONE], "multiple of 4"),
        ([4, 0, MODE.ATTRIBUTES, FILTER.NONE], "multiple of 4"),
        ([4, 260, MODE.ATTRIBUTES, FILTER.NONE], "from 4 to 256"),
        ([4, 2, MODE.TRIANGLES, FILTER.NONE], "multiple of 3"),
        ([3, 3, MODE.TRIANGLES, FILTER.NONE], "2 or 4"),
        ([3, 8, MODE.INDICES, FILTER.NONE], "2 or 4"),
        ([3, 4, MODE.INDICES, FILTER.OCTAHEDRAL], "only ATTRIBUTES"),
        ([3, 12, MODE.ATTRIBUTES, FILTER.OCTAHEDRAL], "OCTAHEDRAL needs"),
        ([3, 4, MODE.ATTRIBUTES, FILTER.QUATERNION], "QUATERNION needs"),
        ([3, 12, MODE.ATTRIBUTES, FILTER.COLOR], "COLOR needs"),
        ([-1, 4, MODE.ATTRIBUTES, FILTER.NONE], "at least 0"),
        ([1, 4, 3, FILTER.NONE], "not a MeshoptMode"),
        ([1, 4, MODE.ATTRIBUTES, 5], "not a MeshoptFilter"),
        ([2**62, 256, MODE.ATTRIBUTES, FILTER.NONE], "more than any memory"),
    ],
)
def test_layouts_breaking_the_rules_are_refused_before_decoding(row, message):
    good = trimkit.exchange.meshopt_encode([np.zeros((3, 4), np.uint8)], modes(MODE.ATTRIBUTES))[0]
    # the lowest layout that breaks a rule is named, whatever its bytes
    with pytest.raises(ValueError, match=rf"^layouts\[1\] can't be decoded: .*{message}"):
        trimkit.exchange.meshopt_decode(
            [good, b"", good], layouts([3, 4, MODE.ATTRIBUTES, FILTER.NONE], row, [3, 4, MODE.INDICES, 9])
        )


@meshopt_skip
def test_streams_that_are_not_their_layout_are_refused():
    rows = np.random.default_rng(0).integers(0, 256, (100, 8), dtype=np.uint8)
    [buffer] = trimkit.exchange.meshopt_encode([rows], modes(MODE.ATTRIBUTES))
    attributes = [100, 8, MODE.ATTRIBUTES, FILTER.NONE]
    with pytest.raises(ValueError, match="one row per buffer"):
        trimkit.exchange.meshopt_decode([buffer, buffer], layouts(attributes))
    # another mode's stream, cut short, or a count it doesn't hold
    cases = [
        ([buffer], [100, 4, MODE.INDICES, FILTER.NONE], "not a meshopt stream of its mode"),
        ([buffer[:20]], attributes, "end before the stream does"),
        ([buffer], [50, 8, MODE.ATTRIBUTES, FILTER.NONE], "data is left after it"),
    ]
    for buffers, row, message in cases:
        with pytest.raises(ValueError, match=rf"^buffers\[0\] can't be decoded: .*{message}"):
            trimkit.exchange.meshopt_decode(buffers, layouts(row))
    # every corruption decodes or is refused, never crashes, alone and all at once
    rng = np.random.default_rng(1)
    corrupted, decoded, refused = [], 0, 0
    for _ in range(200):
        raw = np.frombuffer(buffer, dtype=np.uint8).copy()
        hit = rng.integers(0, len(raw), 4)
        raw[hit] = rng.integers(0, 256, 4)
        corrupted.append(raw.tobytes())
        try:
            trimkit.exchange.meshopt_decode([corrupted[-1]], layouts(attributes))
            decoded += 1
        except ValueError:
            refused += 1
    assert decoded > 0 and refused > 0, (decoded, refused)
    with pytest.raises(ValueError, match=r"^buffers\[\d+\] can't be decoded"):
        trimkit.exchange.meshopt_decode(corrupted, layouts(*[attributes] * len(corrupted)))


@meshopt_skip
def test_encode_refuses_what_it_cant_encode():
    with pytest.raises(ValueError, match=r"^views\[0\] can't be encoded: .*multiple of 4"):
        trimkit.exchange.meshopt_encode([np.zeros((3, 6), np.uint8)], modes(MODE.ATTRIBUTES))
    views = [np.zeros((3, 4), np.uint8), np.zeros((4, 2), np.uint8)]
    with pytest.raises(ValueError, match=r"^views\[1\] can't be encoded: .*multiple of 3"):
        trimkit.exchange.meshopt_encode(views, modes(MODE.ATTRIBUTES, MODE.TRIANGLES))
    with pytest.raises(ValueError, match="one entry per view"):
        trimkit.exchange.meshopt_encode([np.zeros((3, 4), np.uint8)], modes())
