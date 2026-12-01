import concurrent.futures

import numpy as np
import pytest
from helpers import LITTLE_ENDIAN, draco_points_bomb

import trimkit

pytestmark = pytest.mark.skipif(
    not LITTLE_ENDIAN,
    reason="draco refuses big-endian machines, as test_draco_refuses_only_big_endian asserts",
)


def primitive(n: int = 1000, seed: int = 0):
    """
    A glTF primitive as its parts: faces, every attribute array, each
    attribute's DracoKind and the glTF name it would carry.
    """
    rng = np.random.default_rng(seed)
    normal = rng.normal(size=(n, 3)).astype(np.float32)
    named = [
        (
            "POSITION",
            trimkit.exchange.DracoKind.POSITION,
            (rng.random((n, 3)) * [10, 1, 0.1]).astype(np.float32),
        ),
        ("NORMAL", trimkit.exchange.DracoKind.NORMAL, normal / np.linalg.norm(normal, axis=1)[:, None]),
        ("TEXCOORD_0", trimkit.exchange.DracoKind.TEXCOORD, rng.random((n, 2)).astype(np.float32)),
        ("COLOR_0", trimkit.exchange.DracoKind.COLOR, rng.integers(0, 256, (n, 4)).astype(np.uint8)),
        ("_SIGNED", trimkit.exchange.DracoKind.GENERIC, rng.integers(-1000, 1000, n).astype(np.int16)),
        ("_BYTE", trimkit.exchange.DracoKind.GENERIC, rng.integers(-128, 128, (n, 2)).astype(np.int8)),
    ]
    faces = rng.integers(0, n, (2 * n, 3))
    names = [n for n, _, _ in named]
    kinds = np.array([k for _, k, _ in named], dtype=np.int64)
    attributes = [a for _, _, a in named]
    return faces, attributes, kinds, names


def decode_one(buffer):
    """The one mesh of a one-buffer call: its faces and attributes by id."""
    [(faces, attributes)] = trimkit.exchange.draco_decode([buffer])
    return faces, attributes


def test_round_trip():
    faces, attributes, kinds, names = primitive()
    buffer = trimkit.exchange.draco_encode(faces, attributes, kinds)
    assert isinstance(buffer, bytes)
    # draco attribute i is attributes[i], and every one comes back, by its id
    decoded_faces, by_id = decode_one(buffer)
    assert isinstance(by_id, dict) and sorted(by_id) == list(range(len(attributes)))
    decoded = [by_id[i] for i in range(len(attributes))]
    # order and count are kept exactly, so accessors written before encoding
    # stay valid and the decoded vertices line up with the source
    assert np.array_equal(decoded_faces, faces)
    for name, value, out in zip(names, attributes, decoded, strict=True):
        assert out.dtype == value.dtype
        assert out.shape == value.shape
        if name == "NORMAL":
            # normals are octahedral encoded: bound the angle, not the axes
            dot = np.einsum("ij,ij->i", out, value)
            assert np.degrees(np.arccos(np.clip(dot, -1, 1))).max() < 0.5
        elif value.dtype.kind == "f":
            # quantized onto 2**bits steps across the attribute's extent
            bits = {"POSITION": 14, "TEXCOORD_0": 12}[name]
            step = np.ptp(value) / (2**bits - 1)
            assert np.abs(out - value).max() <= 0.5 * step + 1e-7
        else:
            assert np.array_equal(out, value)


# 290 bytes the fuzzer found (check/fuzz/draco.cpp): draco decodes them to a mesh whose
# attribute 0 names values it doesn't hold, which read past its buffer
MALFORMED = bytes.fromhex(
    "445241434f02020101000000180c020b0000035f4b1fe80101445241434f0202010000000c01000110bc084341524f7e"
    "ff445241434f0102000200012c0000104e21212121445241434f02020101000000080c024b03000b0000080c024b0300"
    "0b5f05000000010015011021210044d2414321210107dc084341524f7eff3f0100010302020101000000080c020b0005"
    "000000000000ffffffffffffff324103ff0001002c00018d000100090300000001000b01010300010209030000000030"
    "00000000ffff4f3000064d0800fcff000000000000000000000000000000000000000001ffffffffffffffffffff25ff"
    "fffffffffffffffffffffffffff8ffffffffffffffffff000000000080cfff91bebebebebe4141414141414141419741"
    "4141"
)


def test_attributes_in_the_other_byte_order_encode_the_same():
    # an attribute takes any glTF component type as it is, and one in the
    # other byte order is the same values: converted once, with the warning
    # naming it, to the same buffer
    faces, attributes, kinds, _ = primitive()
    expected = trimkit.exchange.draco_encode(faces, attributes, kinds)
    for i, value in enumerate(attributes):
        if value.dtype.itemsize == 1:
            continue
        swapped = [*attributes[:i], value.astype(value.dtype.newbyteorder()), *attributes[i + 1 :]]
        with pytest.warns(UserWarning, match=rf"attributes\[{i}\]: .* converted to"):
            assert trimkit.exchange.draco_encode(faces, swapped, kinds) == expected


def test_decode_refuses_an_attribute_that_names_values_it_does_not_hold():
    # once a segfault: every value read is now checked against what is held
    buffer = np.frombuffer(MALFORMED, dtype=np.uint8)
    with pytest.raises(ValueError, match=r"buffers\[0\] can't be decoded: .*name values it doesn't hold"):
        trimkit.exchange.draco_decode([buffer])


def test_a_batch_is_its_buffers_one_at_a_time():
    buffers = []
    for seed in range(12):
        faces, attributes, kinds, _ = primitive(50 + 40 * seed, seed)
        buffers.append(trimkit.exchange.draco_encode(faces, attributes, kinds))
    batch = trimkit.exchange.draco_decode(buffers)
    assert len(batch) == len(buffers)
    for buffer, (faces, by_id) in zip(buffers, batch, strict=True):
        one_faces, one_by_id = decode_one(buffer)
        assert np.array_equal(faces, one_faces) and sorted(by_id) == sorted(one_by_id)
        assert all(
            np.array_equal(by_id[k], one_by_id[k]) and by_id[k].dtype == one_by_id[k].dtype for k in by_id
        )
    assert trimkit.exchange.draco_decode([]) == []


def test_the_lowest_failing_buffer_is_raised():
    faces, attributes, kinds, _ = primitive(100)
    good = trimkit.exchange.draco_encode(faces, attributes, kinds)
    for buffers, lowest in (
        ([good, b"no", good, MALFORMED], 1),
        ([MALFORMED, good, b"no"], 0),
        ([good, good, b""], 2),
    ):
        with pytest.raises(ValueError, match=rf"^buffers\[{lowest}\] can't be decoded"):
            trimkit.exchange.draco_decode(buffers)


def test_a_large_mesh_round_trips():
    # a guest's memory grows as it decodes, past the allocator's 16 MiB
    # between looks at what the system has, many times over
    points = 1_500_000
    value = np.random.default_rng(0).random((points, 3)).astype(np.float32)
    faces = np.arange(3 * (points // 3), dtype=np.int64).reshape((-1, 3))
    kind = np.array([trimkit.exchange.DracoKind.GENERIC], np.int64)
    buffer = trimkit.exchange.draco_encode(faces, [value], kind)
    decoded_faces, by_id = decode_one(buffer)
    assert np.array_equal(decoded_faces, faces) and np.array_equal(by_id[0], value)


def test_only_its_own_bitstream_version_decodes():
    # glTF's draco extension is bitstream 2.2, the one this decoder reads:
    # older streams' legacy paths aren't compiled in, so they are refused
    faces, attributes, kinds, _ = primitive(50)
    buffer = trimkit.exchange.draco_encode(faces, attributes, kinds)
    assert buffer[:7] == b"DRACO\x02\x02"
    for major, minor, which in ((2, 1, "minor"), (1, 3, "major"), (3, 0, "major")):
        relabeled = buffer[:5] + bytes([major, minor]) + buffer[7:]
        refused = rf"^buffers\[0\] can't be decoded: .*Unsupported {which} version"
        with pytest.raises(ValueError, match=refused):
            decode_one(relabeled)


def test_rejects():
    faces, attributes, _, _ = primitive(100)
    position = [attributes[0]]
    one = np.array([trimkit.exchange.DracoKind.POSITION], dtype=np.int64)
    with pytest.raises(TypeError):
        trimkit.exchange.draco_encode(faces, [attributes[0].astype(np.float64)], one)
    with pytest.raises(ValueError):
        trimkit.exchange.draco_encode(faces + 100, position, one)
    with pytest.raises(ValueError, match="like the rest"):
        trimkit.exchange.draco_encode(
            faces, [np.zeros(100, np.float32), np.zeros(99, np.float32)], np.array([4, 4], dtype=np.int64)
        )
    with pytest.raises(ValueError, match="one entry per attribute"):
        trimkit.exchange.draco_encode(faces, position, np.array([0, 0], dtype=np.int64))
    with pytest.raises(ValueError, match="DracoKind"):
        trimkit.exchange.draco_encode(faces, position, np.array([5], dtype=np.int64))
    with pytest.raises(ValueError, match="at least one"):
        trimkit.exchange.draco_encode(faces, [], np.zeros(0, dtype=np.int64))
    with pytest.raises(TypeError, match=r"buffers\[0\]"):
        trimkit.exchange.draco_decode(["a str is not bytes"])
    # one buffer where the list goes is refused before anything is read for it
    buffer = trimkit.exchange.draco_encode(faces, position, one)
    for bare in (buffer, np.frombuffer(buffer, np.uint8), memoryview(buffer)):
        with pytest.raises(TypeError, match=r"^buffers must be a sequence .* not one alone"):
            trimkit.exchange.draco_decode(bare)


def test_corrupt_buffers_raise_not_crash():
    faces, attributes, kinds, _ = primitive(200)
    buffer = trimkit.exchange.draco_encode(faces, attributes, kinds)
    rng = np.random.default_rng(1)
    decoded = refused = 0
    corrupted, first_refused = [], None
    for i in range(300):
        if i % 2:
            corrupt = buffer[: rng.integers(0, len(buffer))]
        else:
            raw = np.frombuffer(buffer, dtype=np.uint8).copy()
            hit = rng.integers(0, len(raw), 8)
            raw[hit] = rng.integers(0, 256, 8)
            corrupt = raw.tobytes()
        corrupted.append(corrupt)
        try:
            decoded_faces, by_id = decode_one(corrupt)
        except ValueError:
            refused += 1
            first_refused = i if first_refused is None else first_refused
            continue
        decoded += 1
        # a buffer that still decodes must still be internally consistent
        points = len(by_id[0]) if by_id else 0
        assert decoded_faces.min(initial=0) >= 0 and decoded_faces.max(initial=-1) < points
    # both, or the loop checked only one side of it
    assert decoded > 0 and refused > 0, (decoded, refused)
    # and all of them at once refuse as the first of them did alone
    with pytest.raises(ValueError, match=rf"^buffers\[{first_refused}\] can't be decoded"):
        trimkit.exchange.draco_decode(corrupted)


# The sandbox failing on purpose (src/sandbox/draco.hpp, SandboxSelfTest, by
# number): each failure ends as its error in this process, on this thread and
# on another (where a trap returns to is per thread), and the next call works
# as ever. The only test that makes the guest trap on every platform's wheel,
# win32's 32-bit size_t included (GROW_PAST_4GB): check/verify/sandbox.cpp
# runs these and more, in Linux's image alone
@pytest.mark.parametrize(
    ("kind", "error", "message"),
    [
        (1, RuntimeError, "^the selftest crashed: it read or wrote outside its memory$"),  # OUT_OF_BOUNDS
        (2, RuntimeError, "^the selftest crashed: it aborted$"),  # UNREACHABLE
        (3, RuntimeError, "^the selftest crashed: it nested too deeply and ran out of call stack$"),  # DEEP
        (4, MemoryError, None),  # OUT_OF_MEMORY
        (5, RuntimeError, "^the selftest's reply lies outside its memory$"),  # REPLY_PAST_MEMORY
        (6, MemoryError, None),  # GROW_PAST_4GB
        (7, MemoryError, None),  # NEW_FAILS
    ],
)
def test_a_sandbox_failure_is_its_error(kind, error, message):
    faces, attributes, kinds, _ = primitive(50)
    buffer = trimkit.exchange.draco_encode(faces, attributes, kinds)
    with pytest.raises(error, match=message):
        trimkit.exchange._sandbox_selftest(kind)
    with concurrent.futures.ThreadPoolExecutor(1) as pool, pytest.raises(error, match=message):
        pool.submit(trimkit.exchange._sandbox_selftest, kind).result()
    decoded_faces, _ = decode_one(buffer)
    assert len(decoded_faces) == len(faces)


def test_empty_primitive_refused():
    # found by Atheris: draco refuses an attribute with no values, which was
    # dereferenced without a check
    with pytest.raises(ValueError, match="without vertices"):
        trimkit.exchange.draco_encode(
            np.zeros((0, 3), dtype=np.int64), [np.zeros((0, 3), np.float32)], np.array([0], dtype=np.int64)
        )


def test_attribute_without_components_refused():
    # found by Atheris: a (n, 0) attribute indexed past an empty vector in draco
    with pytest.raises(ValueError, match="must be"):
        trimkit.exchange.draco_encode(
            np.zeros((0, 3), dtype=np.int64), [np.zeros((10, 0), np.float32)], np.array([0], dtype=np.int64)
        )


@pytest.mark.parametrize("bits", [None, 11, 24])
def test_a_range_too_narrow_to_quantize_is_kept_whole(bits):
    # found by Atheris: positions one denormal (2.8e-45) apart, which draco
    # quantizes by dividing by their range: infinite, so every value came out
    # an int32 out of range, which its decoder refused (and a 32-bit symbol,
    # which draco-symbol-encoding.patch's `+ 1` hunks once kept in bounds).
    # Such an attribute is stored losslessly
    value = np.zeros((10, 3), np.float32)
    value[0, 0] = np.float32(2.802596928649634e-45)
    kind = np.array([trimkit.exchange.DracoKind.POSITION], np.int64)
    buffer = trimkit.exchange.draco_encode(np.zeros((0, 3), np.int64), [value], kind, quantization_bits=bits)
    faces, by_id = decode_one(buffer)
    assert faces.shape == (0, 3) and np.array_equal(by_id[0], value)


@pytest.mark.parametrize("bits", [0, 1, 8, 14, 22, 24])
@pytest.mark.parametrize("name", ["POSITION", "TEXCOORD", "COLOR", "GENERIC"])
def test_quantization_bits_bound_the_error(name, bits):
    # the one thing that decides how much precision survives: at any bits, no
    # value moves past half a step across the extent, and 0 keeps every bit
    kind = trimkit.exchange.DracoKind[name]
    value = np.random.default_rng(bits).random((500, 3)).astype(np.float32) * 10
    faces = np.arange(498, dtype=np.int64).reshape((-1, 3))
    buffer = trimkit.exchange.draco_encode(faces, [value], np.array([kind], np.int64), quantization_bits=bits)
    out = decode_one(buffer)[1][0]
    if bits == 0:
        assert np.array_equal(out, value)
    else:
        step = np.ptp(value) / (2**bits - 1)
        # float32 rounds too, by an ulp of the largest value
        assert np.abs(out - value).max() <= 0.5 * step + 2 * np.spacing(np.float32(10))


def test_quantization_bits_only_touch_floats():
    value = np.random.default_rng(0).integers(0, 200, (30, 3)).astype(np.uint8)
    faces = np.arange(30, dtype=np.int64).reshape((-1, 3))
    kind = np.array([trimkit.exchange.DracoKind.COLOR], np.int64)
    buffer = trimkit.exchange.draco_encode(faces, [value], kind, quantization_bits=2)
    assert np.array_equal(decode_one(buffer)[1][0], value)


@pytest.mark.parametrize(
    "value",
    [
        np.array([-(2**31), -2] * 3, np.int32),
        np.array([1, 2**31 - 1] * 3, np.int32),
        # 8 GiB of table to count these, before draco-symbol-encoding.patch
        np.array([0, 2**31 - 2] * 3, np.uint32),
        np.random.default_rng(0).integers(0, 2**31 - 1, 498, dtype=np.int64).astype(np.uint32),
    ],
)
def test_integers_of_the_widest_range_round_trip(value):
    faces = np.arange(len(value), dtype=np.int64).reshape((-1, 3))
    kind = np.array([trimkit.exchange.DracoKind.GENERIC], np.int64)
    buffer = trimkit.exchange.draco_encode(faces, [value], kind)
    assert np.array_equal(decode_one(buffer)[1][0], value)


RANGE_TOO_WIDE = "attributes\\[0\\] has a range of integers over 2\\*\\*31 - 2"


@pytest.mark.parametrize(
    "value, message",
    [
        # the largest symbol there is, which draco read as -1 and wrote through null
        (np.array([0, -(2**31)] * 3, np.int32), RANGE_TOO_WIDE),
        (np.array([-(2**31), 2**31 - 1] * 3, np.int32), RANGE_TOO_WIDE),
        # one past the widest: draco would write this, then refuse to read it
        (np.array([0, 2**31 - 1] * 3, np.uint32), RANGE_TOO_WIDE),
        # a narrow range, past what int32 holds
        (np.array([2**31, 2**31 + 5] * 3, np.uint32), "Failed to encode point attributes"),
    ],
)
def test_integers_draco_cannot_store_refused(value, message):
    faces = np.arange(6, dtype=np.int64).reshape((-1, 3))
    kind = np.array([trimkit.exchange.DracoKind.GENERIC], np.int64)
    with pytest.raises(ValueError, match="draco failed to encode: " + message):
        trimkit.exchange.draco_encode(faces, [value], kind)


@pytest.mark.timing
def test_wide_integers_cost_no_table():
    # a table of 8 GiB before draco-symbol-encoding.patch, which the
    # guest's 4 GB can't hold: it encodes only with the patch
    kind = np.array([trimkit.exchange.DracoKind.GENERIC], np.int64)
    value = np.random.default_rng(0).integers(0, 2**31 - 1, 498, dtype=np.int64).astype(np.uint32)
    faces = np.arange(498, dtype=np.int64).reshape((-1, 3))
    trimkit.exchange.draco_encode(faces, [value], kind)


def test_a_count_whose_bytes_wrap_32_bits_is_refused():
    # 2**27 points of 64 bytes, 8 GiB, which draco's own 32-bit arithmetic
    # refuses before allocating anything: a ValueError on every platform.
    # (Counts that fit 32 bits but not the memory are memory_limit.py's)
    with pytest.raises(ValueError, match=r"^buffers\[0\] can't be decoded: draco failed to decode"):
        trimkit.exchange.draco_decode([draco_points_bomb(2**27)])
