"""
The C door (src/door.cpp) as a host calls it, built both ways: trimkit.wasm
through wasmtime, and natively, the dev build's libtrimkit_door, through
ctypes. Every export against the extension's own answer to the same input,
golden.json's corpus against its digests, and the door refusing what it must
without a trap; then what only one host has, wasm's memory and native
threads. `uv run scripts wasm` builds the module and runs this, with the
module's path in TRIMKIT_WASM and the library's in TRIMKIT_DOOR, in the dev
venv beside the extension it is held to.
"""

import ctypes
import functools
import os
import re
import struct
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import wasmtime
from hypothesis import given, settings
from hypothesis import strategies as st

import trimkit
from trimkit import exchange

TESTS = Path(__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(TESTS))
import test_golden  # noqa: E402
from helpers import box  # noqa: E402

MODULE = Path(os.environ.get("TRIMKIT_WASM", "build/docker/wasm/trimkit.wasm"))
LIBRARY = Path(os.environ.get("TRIMKIT_DOOR", "build/docker/dev/build/libtrimkit_door.so"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import api  # noqa: E402

# what the module may import: wasip1's, which a host may give as stubs. A
# new one is a new demand on every host, so it fails here first
IMPORTS = {
    "clock_time_get",
    "environ_get",
    "environ_sizes_get",
    "fd_close",
    "fd_fdstat_get",
    "fd_prestat_dir_name",
    "fd_prestat_get",
    "fd_read",
    "fd_seek",
    "fd_write",
    "proc_exit",
}
# the most bytes it may be: 2,193,952 on 2026-12-01
MODULE_BYTES = 2_400_000

# DoorDtype's order, as numpy names each
DTYPES = [np.dtype(t) for t in ("i1", "u1", "i2", "u2", "i4", "u4", "f4", "i8", "u8", "f8", "?")]
DESCRIPTOR = struct.Struct("<IIBBH4I")
STATUS_ERRORS = {-1: ValueError, -2: MemoryError, -3: RuntimeError}


class Many:
    """A list of arrays as one argument: its descriptors, contiguous."""

    def __init__(self, arrays):
        self.arrays = list(arrays)


class TrimkitWasm:
    """
    One instance of the module, called the way any host calls it: arrays
    written into its memory with their descriptors, an int32 back, and the
    reply's arrays copied out.
    """

    def __init__(self, path: Path = MODULE):
        config = wasmtime.Config()
        config.wasm_exceptions = True
        engine = wasmtime.Engine(config)
        self.store = wasmtime.Store(engine)
        self.store.set_wasi(wasmtime.WasiConfig())
        linker = wasmtime.Linker(engine)
        linker.define_wasi()
        self.module = wasmtime.Module.from_file(engine, str(path))
        self.instance = linker.instantiate(self.store, self.module)
        self.exports = self.instance.exports(self.store)
        self.memory = self.exports["memory"]
        self.exports["_initialize"](self.store)
        self.held = []

    def alloc(self, data: bytes) -> int:
        address = self.exports["trimkit_alloc"](self.store, max(len(data), 1))
        assert address != 0, "the module's memory is full"
        self.memory.write(self.store, data, address)
        self.held.append(address)
        return address

    def descriptor(self, array: np.ndarray) -> bytes:
        array = np.ascontiguousarray(array)
        data = self.alloc(array.tobytes()) if array.nbytes else 0
        shape = list(array.shape) + [0] * (4 - array.ndim)
        return DESCRIPTOR.pack(data, array.nbytes, DTYPES.index(array.dtype), array.ndim, 0, *shape)

    def argument(self, value):
        if value is None:
            return 0
        if isinstance(value, np.ndarray):
            return self.alloc(self.descriptor(value))
        if isinstance(value, Many):
            return self.alloc(b"".join(self.descriptor(a) for a in value.arrays)) if value.arrays else 0
        return value

    def reply(self, count: int) -> list[np.ndarray]:
        address = self.exports["trimkit_reply"](self.store)
        arrays = []
        for i in range(max(count, 1) if count < 0 else count):
            at = address + DESCRIPTOR.size * i
            data, length, dtype, ndim, zero, *shape = DESCRIPTOR.unpack(
                self.memory.read(self.store, at, at + 28)
            )
            assert zero == 0 and dtype < len(DTYPES) and ndim <= 4 and shape[ndim:] == [0] * (4 - ndim)
            values = np.frombuffer(self.memory.read(self.store, data, data + length), dtype=DTYPES[dtype])
            arrays.append(values.reshape(shape[:ndim]))
        return arrays

    def call(self, name: str, *arguments) -> list[np.ndarray]:
        try:
            count = self.exports[name](self.store, *(self.argument(a) for a in arguments))
        finally:
            for address in self.held:
                self.exports["trimkit_free"](self.store, address)
            self.held = []
        if count < 0:
            (reason,) = self.reply(count)
            raise STATUS_ERRORS[count](reason.tobytes().decode())
        return self.reply(count)

    def handle(self, name: str, *arguments) -> int:
        (handle,) = self.call(name, *arguments)
        assert handle.dtype == np.uint32 and handle.shape == (1,)
        return int(handle[0])

    def memory_bytes(self) -> int:
        return self.memory.data_len(self.store)


# each C type of an export's signature, as ctypes calls it
C_TYPES = {
    "const DoorArrayDescriptor*": ctypes.c_void_p,
    "void*": ctypes.c_void_p,
    "std::int32_t": ctypes.c_int32,
    "std::uint32_t": ctypes.c_uint32,
    "std::size_t": ctypes.c_size_t,
    "DoorHandle": ctypes.c_uint64,
    "double": ctypes.c_double,
    "void": None,
}


class TrimkitNative:
    """
    The native door, called the way the Rust crate calls it: descriptors of
    56 bytes pointing at the host's own arrays, an int32 back, and the
    reply's arrays copied out. Each export's types are its signature's, as
    src/door.cpp documents it.
    """

    DESCRIPTOR = struct.Struct("@QQBBH4Q")

    def __init__(self, path: Path = LIBRARY):
        assert self.DESCRIPTOR.size == 56
        self.library = ctypes.CDLL(str(path))
        self.exports = {}
        for export in api.door_exports()["exports"]:
            result, parameters = re.fullmatch(r"(.+?)\s*\w+\((.*)\)", export["signature"]).groups()
            function = getattr(self.library, export["name"])
            function.restype = C_TYPES[result]
            written = [p.strip() for p in parameters.split(",") if p.strip()]
            # each parameter's type: its name and any /*comment*/ dropped
            function.argtypes = [C_TYPES[re.sub(r"\s*/\*.*?\*/|\s+\w+$", "", p)] for p in written]
            self.exports[export["name"]] = function

    def descriptor(self, array: np.ndarray, held: list) -> bytes:
        array = np.ascontiguousarray(array)
        held.append(array)
        shape = list(array.shape) + [0] * (4 - array.ndim)
        data = array.ctypes.data if array.nbytes else 0
        return self.DESCRIPTOR.pack(data, array.nbytes, DTYPES.index(array.dtype), array.ndim, 0, *shape)

    def argument(self, value, held: list):
        if isinstance(value, np.ndarray):
            value = Many([value])
        if isinstance(value, Many):
            if not value.arrays:
                return None
            descriptors = ctypes.create_string_buffer(
                b"".join(self.descriptor(a, held) for a in value.arrays)
            )
            held.append(descriptors)
            return ctypes.addressof(descriptors)
        return value

    def reply(self, count: int) -> list[np.ndarray]:
        address = self.exports["trimkit_reply"]()
        arrays = []
        for i in range(max(count, 1) if count < 0 else count):
            at = address + self.DESCRIPTOR.size * i
            data, length, dtype, ndim, zero, *shape = self.DESCRIPTOR.unpack(ctypes.string_at(at, 56))
            assert zero == 0 and dtype < len(DTYPES) and ndim <= 4 and shape[ndim:] == [0] * (4 - ndim)
            values = np.frombuffer(ctypes.string_at(data, length) if length else b"", DTYPES[dtype])
            arrays.append(values.reshape(shape[:ndim]))
        return arrays

    def call(self, name: str, *arguments) -> list[np.ndarray]:
        held = []
        count = self.exports[name](*(self.argument(a, held) for a in arguments))
        if count < 0:
            (reason,) = self.reply(count)
            raise STATUS_ERRORS[count](reason.tobytes().decode())
        return self.reply(count)

    def handle(self, name: str, *arguments) -> int:
        (handle,) = self.call(name, *arguments)
        assert handle.dtype == np.uint64 and handle.shape == (1,)
        return int(handle[0])


@functools.cache
def native() -> TrimkitNative:
    return TrimkitNative()


@pytest.fixture(scope="module")
def wasm():
    return TrimkitWasm()


@pytest.fixture(scope="module", params=["wasm", "native"])
def door(request):
    # the door either way it is built: what a test of this fixture holds, both do
    return TrimkitWasm() if request.param == "wasm" else native()


def assert_same(wasm_arrays, native_arrays):
    assert len(wasm_arrays) == len(native_arrays)
    for got, native in zip(wasm_arrays, native_arrays, strict=True):
        expected = np.asarray(native)
        assert got.dtype == expected.dtype and got.shape == expected.shape
        np.testing.assert_array_equal(got, expected)


# -- the module as a host sees it ---------------------------------------------------


def test_the_module_imports_only_wasip1_and_fits_its_budget():
    module = TrimkitWasm().module
    imported = {(i.module, i.name) for i in module.imports}
    assert imported == {("wasi_snapshot_preview1", name) for name in IMPORTS}
    assert MODULE.stat().st_size <= MODULE_BYTES, f"trimkit.wasm is {MODULE.stat().st_size:,} bytes"


def test_the_exports_are_the_ones_door_cpp_documents():
    # the docs site lists src/door.cpp's exports from its comments (scripts/api.py,
    # door_exports): every one the module has, and nothing it doesn't
    exported = {e.name for e in TrimkitWasm().module.exports} - {"memory", "_initialize"}
    assert exported == {e["name"] for e in api.door_exports()["exports"]}


def test_version_is_the_extensions(door):
    (text,) = door.call("trimkit_version")
    assert text.tobytes().decode() == trimkit.__version__


def test_a_refusal_leaves_the_instance_usable(door):
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    for _ in range(3):
        with pytest.raises(ValueError, match=r"exterior must be float64 of shape \(\*, 2\), not float32"):
            door.call("trimkit_triangulate", square.astype(np.float32), None, 0, 0)
        assert_same(door.call("trimkit_triangulate", square, None, 0, 0), trimkit.triangulate(square))


def test_calls_free_what_they_allocate():
    # every exception unwinds and every handle dropped frees: the memory a
    # thousand calls end with is what the first hundred grew it to
    wasm = TrimkitWasm()
    vertices, faces = test_golden.lattice_sphere(3)

    def round_of_calls():
        scene = wasm.handle("trimkit_ray_scene_new", Many([vertices, faces]), 1)
        wasm.call("trimkit_ray_scene_intersect_any", scene, *test_golden.exact_rays(), None, None)
        with pytest.raises(ValueError):
            wasm.call("trimkit_ray_scene_intersect", scene, vertices[:, :2], vertices, None, None, 0)
        wasm.call("trimkit_drop", scene)

    for _ in range(100):
        round_of_calls()
    grown = wasm.memory_bytes()
    for _ in range(900):
        round_of_calls()
    assert wasm.memory_bytes() == grown


def test_an_answer_is_the_next_calls_argument_as_it_is(wasm):
    # svg_parse's four arrays handed to svg_string by the reply's own
    # descriptors, nothing copied: the reply is replaced only once the call
    # reading it is done
    path = "M 4 5 A 1 1 0 1 1 3 4 L 10 10 Z"
    assert len(wasm.call("trimkit_svg_parse", np.frombuffer(path.encode(), dtype=np.uint8))) == 4
    reply = wasm.exports["trimkit_reply"](wasm.store)
    vertices, kinds, points, kind_data = (reply + DESCRIPTOR.size * i for i in range(4))
    assert wasm.exports["trimkit_svg_string"](wasm.store, vertices, kinds, points, kind_data, 17) == 1
    (text,) = wasm.reply(1)
    assert text.tobytes().decode() == exchange.svg_string(*exchange.svg_parse(path), digits=17)


def test_handles_are_checked(door):
    boxes = np.array([[0, 0, 1, 1]], dtype=np.float64)
    handle = door.handle("trimkit_boxes_new", boxes)
    assert int(door.call("trimkit_size", handle)[0][0]) == 1
    with pytest.raises(ValueError, match="is not a live RayScene"):
        door.call("trimkit_ray_scene_intersect_any", handle, np.zeros(3), np.ones(3), None, None)
    door.call("trimkit_drop", handle)
    for name in ("trimkit_drop", "trimkit_size", "trimkit_boxes_bounds"):
        with pytest.raises(ValueError, match="is not a live"):
            door.call(name, handle)


def test_memory_the_module_can_not_hold():
    # a host that lets the module grow 32 MB past where it started, as a
    # browser tab might: a 64 MB view is out of memory, not a trap, and the
    # instance goes on answering
    wasm = TrimkitWasm()
    wasm.store.set_limits(memory_size=wasm.memory_bytes() + (32 << 20))
    assert wasm.exports["trimkit_alloc"](wasm.store, 64 << 20) == 0
    with pytest.raises(MemoryError):
        wasm.call("trimkit_meshopt_decode", np.zeros(16, dtype=np.uint8), 4 << 20, 16, 0, 0)
    assert_same(wasm.call("trimkit_version"), [np.frombuffer(trimkit.__version__.encode(), dtype=np.uint8)])


def test_a_full_memory_is_a_status_with_a_reason():
    # every byte taken, so even the reason can't be allocated: the status is
    # still out of memory, its reason is still there to read, and once memory
    # is freed the instance answers again
    wasm = TrimkitWasm()
    wasm.store.set_limits(memory_size=wasm.memory_bytes() + (4 << 20))
    blocks = []
    for size in (1 << 16, 1 << 10, 64, 1):
        while (block := wasm.exports["trimkit_alloc"](wasm.store, size)) != 0:
            blocks.append(block)
    with pytest.raises(MemoryError, match="out of memory"):
        wasm.call("trimkit_version")
    for block in blocks:
        wasm.exports["trimkit_free"](wasm.store, block)
    assert wasm.call("trimkit_version")[0].tobytes().decode() == trimkit.__version__


# -- the door ------------------------------------------------------------------------


def raw_call(wasm, name, descriptor: bytes, *rest):
    # one descriptor exactly as given, its bytes unchecked by the host
    address = wasm.alloc(descriptor)
    try:
        return wasm.exports[name](wasm.store, address, *rest)
    finally:
        for held in wasm.held:
            wasm.exports["trimkit_free"](wasm.store, held)
        wasm.held = []


def test_descriptors_are_checked_against_memory(wasm):
    memory = wasm.memory_bytes()
    data = wasm.alloc(bytes(64))
    f64 = DTYPES.index(np.dtype("f8"))
    cases = {
        "past memory": DESCRIPTOR.pack(memory - 32, 64, f64, 2, 0, 4, 2, 0, 0),
        "at 0": DESCRIPTOR.pack(0, 64, f64, 2, 0, 4, 2, 0, 0),
        "misaligned": DESCRIPTOR.pack(data + 4, 32, f64, 2, 0, 2, 2, 0, 0),
        "length not the shape's": DESCRIPTOR.pack(data, 63, f64, 2, 0, 4, 2, 0, 0),
        "extents that wrap": DESCRIPTOR.pack(data, 0, f64, 4, 0, 1 << 16, 1 << 16, 1 << 16, 1 << 16),
        "an unused extent": DESCRIPTOR.pack(data, 64, f64, 2, 0, 4, 2, 7, 0),
        "an unknown dtype": DESCRIPTOR.pack(data, 64, 11, 2, 0, 4, 2, 0, 0),
        "five dimensions": DESCRIPTOR.pack(data, 64, f64, 5, 0, 4, 2, 1, 1),
        "zero not 0": DESCRIPTOR.pack(data, 64, f64, 2, 1, 4, 2, 0, 0),
    }
    for case, descriptor in cases.items():
        assert raw_call(wasm, "trimkit_triangulate", descriptor, 0, 0, 0) == -1, case


@functools.cache
def fuzzed() -> TrimkitWasm:
    # one instance for every example: a trap in one would show in the next
    return TrimkitWasm()


@settings(max_examples=500, deadline=None, database=None, derandomize=True)
@given(
    data=st.integers(0, 2**32 - 1),
    length=st.integers(0, 2**32 - 1),
    dtype=st.integers(0, 255),
    ndim=st.integers(0, 255),
    zero=st.integers(0, 2**16 - 1),
    shape=st.lists(st.integers(0, 2**32 - 1), min_size=4, max_size=4),
)
def test_any_descriptor_is_refused_or_read_never_trapped(data, length, dtype, ndim, zero, shape):
    wasm = fuzzed()
    status = raw_call(
        wasm, "trimkit_triangulate", DESCRIPTOR.pack(data, length, dtype, ndim, zero, *shape), 0, 0, 0
    )
    assert status == 2 or status in STATUS_ERRORS


def test_none_and_messages_name_arguments_as_python_does(door):
    vertices, faces = box((0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="faces index a vertex out of range at row 0"):
        door.call("trimkit_simplify", vertices, faces + 100, 4, np.inf, 0)
    with pytest.raises(ValueError, match=r"meshes\[0\]\[1\] must be int64 of shape \(\*, 3\)"):
        door.call("trimkit_ray_scene_new", Many([vertices, faces.astype(np.int32)]), 1)
    nan = vertices.copy()
    nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="vertices must be finite and within"):
        door.call("trimkit_parametrize", nan, faces)
    with pytest.raises(ValueError, match="vertices is required"):
        door.call("trimkit_parametrize", None, faces)


# -- the same answers as the extension ---------------------------------------------------


class DoorRayScene:
    """test_golden's RayScene, answered by the door."""

    def __init__(self, door, meshes):
        self.door = door
        self.handle = door.handle(
            "trimkit_ray_scene_new", Many([a for mesh in meshes for a in mesh]), len(meshes)
        )

    def boxes(self, matrices=None, index=None):
        (boxes,) = self.door.call("trimkit_ray_scene_boxes", self.handle, matrices, index)
        return DoorBoxes(self.door, boxes)

    def intersect(self, origins, directions, matrices=None, index=None, maximum_hits=None):
        return tuple(
            self.door.call(
                "trimkit_ray_scene_intersect",
                self.handle,
                origins,
                directions,
                matrices,
                index,
                maximum_hits or 0,
            )
        )

    def intersect_any(self, origins, directions, matrices=None, index=None):
        (hits,) = self.door.call(
            "trimkit_ray_scene_intersect_any", self.handle, origins, directions, matrices, index
        )
        return hits


class DoorBoxes:
    """test_golden's Boxes, answered by the door."""

    def __init__(self, door, boxes):
        self.door = door
        self.handle = door.handle("trimkit_boxes_new", boxes)

    def boxes(self):
        (boxes,) = self.door.call("trimkit_boxes_boxes", self.handle)
        return boxes

    def intersection(self, queries):
        (hits,) = self.door.call("trimkit_boxes_intersection", self.handle, queries)
        return hits

    def nearest(self, queries, maximum_hits=1):
        return tuple(self.door.call("trimkit_boxes_nearest", self.handle, queries, maximum_hits))


def test_golden_answers(door):
    # golden.json's corpus, whose digests every platform the extension runs
    # on is held to, answered by the module
    expected = test_golden.json.loads(test_golden.GOLDEN.read_text())
    scene = DoorRayScene(door, test_golden.meshes())
    answers = test_golden.cases(scene)
    matrices, index = test_golden.exact_instances()
    tree = DoorBoxes(door, scene.boxes(matrices, index).boxes())
    origins, _ = test_golden.exact_rays()
    answers["Boxes.intersection"] = [tree.intersection(np.stack([origins - 0.25, origins + 0.25], axis=1))]
    answers["Boxes.nearest"] = list(tree.nearest(np.tile(origins, 2), maximum_hits=3))
    assert list(answers) == list(expected)
    for name, arrays in answers.items():
        assert test_golden.digest(arrays) == expected[name], (
            f"{name} answers differently than golden.json records"
        )


def test_boxes_as_the_extension(door):
    rng = np.random.default_rng(1)
    corners = rng.random((200, 2, 2))
    boxes = np.sort(corners, axis=1)
    native = trimkit.Boxes(boxes)
    handle = door.handle("trimkit_boxes_new", boxes)
    queries = np.sort(rng.random((50, 2, 2)), axis=1)
    assert_same(door.call("trimkit_boxes_bounds", handle), [native.bounds])
    assert_same(door.call("trimkit_boxes_boxes", handle), [native.boxes()])
    assert_same(door.call("trimkit_boxes_intersection", handle, queries), [native.intersection(queries)])
    assert_same(
        door.call("trimkit_boxes_intersection", handle, queries[0]), [native.intersection(queries[0])]
    )
    assert_same(
        door.call("trimkit_boxes_nearest", handle, queries, 4), native.nearest(queries, maximum_hits=4)
    )
    door.call("trimkit_drop", handle)


def test_triangulate_as_the_extension(door):
    rng = np.random.default_rng(2)
    for engine in (trimkit.TriangulateEngine.EARCUT, trimkit.TriangulateEngine.CDT):
        for n in (3, 17, 200):
            angles = np.sort(rng.random(n)) * 2 * np.pi
            exterior = np.column_stack([np.cos(angles), np.sin(angles)]) * (1 + rng.random((n, 1)))
            hole = exterior[::4][:3] * 0.1
            assert_same(
                door.call("trimkit_triangulate", exterior, Many([hole]), 1, int(engine)),
                trimkit.triangulate(exterior, [hole], engine=engine),
            )


def test_mesh_operations_as_the_extension(door):
    vertices, faces = test_golden.lattice_sphere(6)
    assert_same(
        door.call("trimkit_simplify", vertices, faces, 100, np.inf, 0),
        trimkit.simplify(vertices, faces, 100),
    )
    assert_same(
        door.call("trimkit_simplify", vertices, faces, 50, 0.01, 1),
        trimkit.simplify(vertices, faces, 50, maximum_error=0.01, lock_border=True),
    )
    # the same atlas: xatlas charts and packs in float32, whose last bits
    # differ by platform's libm and contraction, so its uv in the unit square
    # agree to within one float32 step there, and the rest exactly
    sources, atlas_faces, uv = door.call("trimkit_parametrize", vertices, faces)
    native_sources, native_faces, native_uv = trimkit.parametrize(vertices, faces)
    assert_same([sources, atlas_faces], [native_sources, native_faces])
    assert uv.dtype == native_uv.dtype and uv.shape == native_uv.shape
    assert np.abs(uv - native_uv).max() <= np.finfo(np.float32).eps
    # V-HACD's answer is its standard library's: which of two equally good
    # merges, or of two equally good vertices to drop from a hull, it takes
    # follows the order its containers give, and the module's libc++ gives
    # libc++'s (a native build against libc++ answers exactly as the module
    # does; the extension on Linux uses libstdc++). A box, one hull of 8
    # vertices with nothing to choose, is every library's; a sphere, as many
    # hulls, each within its vertex limit
    cube_vertices, cube_faces = box((-1, -2, -3), (3, 2, 1))
    hulls = trimkit.decompose(cube_vertices, cube_faces, maximum_hulls=1, resolution=30000)
    assert_same(
        door.call("trimkit_decompose", cube_vertices, cube_faces, 1, 64, 30000, 1.0),
        [a for hull in hulls for a in hull],
    )
    for maximum_hulls, maximum_vertices in ((2, 64), (4, 20), (8, 12)):
        hulls = trimkit.decompose(
            vertices, faces, maximum_hulls=maximum_hulls, maximum_vertices=maximum_vertices, resolution=20000
        )
        answered = door.call(
            "trimkit_decompose", vertices, faces, maximum_hulls, maximum_vertices, 20000, 1.0
        )
        assert len(answered) == 2 * len(hulls)
        assert all(len(hull_vertices) <= maximum_vertices for hull_vertices in answered[::2])


def test_contour_as_the_extension(door):
    rng = np.random.default_rng(3)
    volume = rng.random((9, 8, 7)) > 0.6
    assert_same(door.call("trimkit_contour", volume, None, 0.5), trimkit.contour(volume))
    weights = rng.random((9, 8, 7))
    assert_same(door.call("trimkit_contour", weights, None, 0.3), trimkit.contour(weights, threshold=0.3))
    rows = np.argwhere(volume).astype(np.int64)
    row_weights = rng.random(len(rows))
    assert_same(
        door.call("trimkit_contour", rows, row_weights, 0.25),
        trimkit.contour(rows, weights=row_weights, threshold=0.25),
    )


def test_svg_as_the_extension(door):
    path = "M 4 5 A 1 1 0 1 1 3 4 L 10 10 Q 12 0 14 10 C 1 2 3 4 5 6 A 3 2 30 0 0 1 1 Z"
    vertices, segments = exchange.svg_parse(path)
    parsed = door.call("trimkit_svg_parse", np.frombuffer(path.encode(), dtype=np.uint8))
    assert_same(parsed, [vertices, segments["kind"], segments["points"], segments["kind_data"]])
    for digits in (3, 8, 17):
        (text,) = door.call("trimkit_svg_string", *parsed, digits)
        assert text.tobytes().decode() == exchange.svg_string(vertices, segments, digits=digits)
    with pytest.raises(ValueError, match="digits must be from 1 to 17"):
        door.call("trimkit_svg_string", *parsed, 18)
    # kind_data a format doesn't read is the caller's, as Python's records are
    vertices, kinds, points, kind_data = (np.array(a) for a in parsed)
    kind_data[kinds == exchange.SvgKind.LINE] = np.nan
    segments = segments.copy()
    segments["kind_data"] = kind_data
    (text,) = door.call("trimkit_svg_string", vertices, kinds, points, kind_data, 8)
    assert text.tobytes().decode() == exchange.svg_string(vertices, segments, digits=8)


def test_draco_as_the_extension(door):
    vertices, faces = test_golden.lattice_sphere(4)
    colors = (np.arange(len(vertices) * 3, dtype=np.int64) % 251).astype(np.uint8).reshape(-1, 3)
    kinds = np.array([exchange.DracoKind.POSITION, exchange.DracoKind.COLOR], dtype=np.int64)
    for bits in (-1, 0, 11):
        (encoded,) = door.call(
            "trimkit_draco_encode", faces, Many([vertices.astype(np.float32), colors]), 2, kinds, bits
        )
        native = exchange.draco_encode(
            faces, [vertices.astype(np.float32), colors], kinds, quantization_bits=None if bits < 0 else bits
        )
        assert encoded.tobytes() == native
        decoded = door.call("trimkit_draco_decode", encoded)
        ((native_faces, attributes),) = exchange.draco_decode([native])
        assert_same(decoded, [native_faces, np.array(list(attributes), dtype=np.int64), *attributes.values()])
    with pytest.raises(ValueError, match="buffer can't be decoded"):
        door.call("trimkit_draco_decode", np.frombuffer(b"DRACO not really", dtype=np.uint8))


def test_meshopt_as_the_extension(door):
    vertices, faces = test_golden.lattice_sphere(5)
    views = [
        np.ascontiguousarray(vertices.astype(np.float32)).view(np.uint8).reshape(len(vertices), 12),
        faces.astype(np.uint32).view(np.uint8).reshape(-1, 4),
    ]
    modes = [exchange.MeshoptMode.ATTRIBUTES, exchange.MeshoptMode.TRIANGLES]
    native = exchange.meshopt_encode(views, np.array(modes, dtype=np.int64))
    for view, mode, buffer in zip(views, modes, native, strict=True):
        (encoded,) = door.call("trimkit_meshopt_encode", view, int(mode))
        assert encoded.tobytes() == buffer
        layout = np.array([[view.shape[0], view.shape[1], int(mode), 0]], dtype=np.int64)
        assert_same(
            door.call("trimkit_meshopt_decode", encoded, view.shape[0], view.shape[1], int(mode), 0),
            exchange.meshopt_decode([buffer], layout),
        )


def test_collision_as_the_extension(door):
    meshes = [box((-1, -1, -1), (1, 1, 1)), test_golden.lattice_sphere(3), box((0, 0, 0), (0.5, 2, 0.5))]
    native = trimkit.CollisionScene(meshes, convex=np.array([True, False, True]))
    handle = door.handle(
        "trimkit_collision_scene_new",
        Many([a for mesh in meshes for a in mesh]),
        3,
        np.array([True, False, True]),
    )
    matrices = np.tile(np.eye(4), (5, 1, 1))
    matrices[:, 0, 3] = np.arange(5, dtype=np.float64) * 0.75
    index = np.array([0, 1, 2, 0, 1], dtype=np.int64)
    pairs = np.array([[0, 1], [1, 2], [0, 4]], dtype=np.int64)
    assert_same(
        door.call("trimkit_collision_scene_boxes", handle, matrices, index),
        [native.boxes(matrices, index).boxes()],
    )
    found = native.collides(matrices, index)
    assert_same(
        door.call("trimkit_collision_scene_collides", handle, matrices, index, None, 0.0, 0, 1), [found.pairs]
    )
    found = native.collides(
        matrices, index, pairs=pairs, margin=0.1, return_distance=True, maximum_contacts=4
    )
    assert_same(
        door.call("trimkit_collision_scene_collides", handle, matrices, index, pairs, 0.1, 1, 4),
        [found.pairs, found.faces, found.distances, found.points, found.normals],
    )
    found = native.distances(matrices, index, upper_bound=5.0)
    assert_same(
        door.call("trimkit_collision_scene_distances", handle, matrices, index, None, 5.0),
        [found.pairs, found.faces, found.distances, found.points, found.normals],
    )
    with pytest.raises(ValueError, match="instance_matrices must be rigid"):
        scaled = matrices.copy()
        scaled[0, 0, 0] = 2.0
        door.call("trimkit_collision_scene_distances", handle, scaled, index, None, 5.0)


# -- the native door's threads ------------------------------------------------------


def test_threads_share_one_scene_and_its_table():
    # every thread querying one RayScene and one CollisionScene at once, each
    # with instances of its own, so each query may replace the scene's last
    # placement while others read it, and every thread making and dropping
    # objects of its own in the one table: each answer as one thread alone
    # gets it
    door = native()
    meshes = [test_golden.lattice_sphere(3), box((0, 0, 0), (1, 1, 1))]
    flat = Many([a for mesh in meshes for a in mesh])
    rays = door.handle("trimkit_ray_scene_new", flat, 2)
    solids = door.handle("trimkit_collision_scene_new", flat, 2, None)
    origins, directions = test_golden.exact_rays()

    def instances(k: int):
        matrices = np.tile(np.eye(4), (4, 1, 1))
        matrices[:, 0, 3] = np.arange(4, dtype=np.float64) * (0.5 + 0.1 * k)
        return matrices, np.array([0, 1, 0, 1], dtype=np.int64)

    def query(k: int) -> list[np.ndarray]:
        matrices, index = instances(k)
        hits = door.call("trimkit_ray_scene_intersect", rays, origins, directions, matrices, index, 0)
        touching = door.call("trimkit_collision_scene_collides", solids, matrices, index, None, 0.05, 1, 2)
        mine = door.handle("trimkit_boxes_new", np.array([[0.0, 0, k, k + 1]]))
        door.call("trimkit_drop", mine)
        return [*hits, *touching]

    expected = [query(k) for k in range(4)]
    answers, failures = {}, []

    def run(thread: int):
        try:
            for round_number in range(25):
                k = (thread + round_number) % 4
                answers[thread, round_number] = (k, query(k))
        except Exception as error:  # reported below, by the thread that met it
            failures.append(error)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failures, failures
    assert len(answers) == 8 * 25
    for k, got in answers.values():
        assert_same(got, expected[k])
    door.call("trimkit_drop", rays)
    door.call("trimkit_drop", solids)


def test_the_deepest_calls_fit_a_small_thread():
    # a call runs some of its items on the calling thread, whose stack is the
    # host's: Rust gives its threads 2 MiB. The parts that recurse, on a
    # thread of that size, answering as on the main thread
    door = native()
    vertices, faces = test_golden.lattice_sphere(8)
    answers = {}

    def run():
        answers["decompose"] = door.call("trimkit_decompose", vertices, faces, 8, 32, 50000, 1.0)
        answers["parametrize"] = door.call("trimkit_parametrize", vertices, faces)

    previous = threading.stack_size(2 << 20)
    try:
        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
    finally:
        threading.stack_size(previous)
    assert_same(answers["decompose"], door.call("trimkit_decompose", vertices, faces, 8, 32, 50000, 1.0))
    assert_same(answers["parametrize"], door.call("trimkit_parametrize", vertices, faces))
