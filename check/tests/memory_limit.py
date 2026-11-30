"""
Run inside a container with a memory limit, by `uv run scripts test`: an input
that would fill it is a MemoryError, not the kernel's SIGKILL, and what fits
still works. A SIGKILL ends this process, which is what fails the stage.
"""

import contextlib
import pathlib

import numpy as np
from helpers import draco_faces_bomb, draco_points_bomb

import trimkit


def decode(buffer):
    # one buffer's decode, in draco's guest, whose memory grows through
    # the allocation door: what doesn't fit is raised here as MemoryError
    return trimkit.exchange.draco_decode([buffer])[0]


def refused(call, *arguments) -> bool:
    try:
        call(*arguments)
    except MemoryError:
        return True
    return False


def main() -> None:
    limit = pathlib.Path("/sys/fs/cgroup/memory.max").read_text().strip()
    assert limit != "max", "run this in a container with a memory limit"
    limit = int(limit)

    # a path past the limit: each `h1` is two bytes of a 56-byte segment and a
    # 16-byte vertex
    lines = "M0 0" + "h1" * (limit // 32)
    assert refused(trimkit.exchange.svg_parse, lines), "a path past the limit parsed"
    del lines

    # past the limit and inside the guest's 4 GB, as 16 float32s a point,
    # so it is the door that refuses; and past the guest's 4 GB, which it
    # refuses itself. (A count whose bytes wrap draco's 32 bits is its own
    # ValueError, test_draco's)
    for points in (3 * limit // 2 // 64, 1_000_000_000):
        assert refused(decode, draco_points_bomb(points)), f"{points} points decoded in {limit} bytes"
    assert refused(decode, draco_faces_bomb()), "every face a header can declare decoded"
    # a meshopt view of more bytes than the limit, which its layout alone declares
    mode = trimkit.exchange.MeshoptMode.ATTRIBUTES
    layouts = np.array([[limit // 4 + 1, 8, mode, trimkit.exchange.MeshoptFilter.NONE]], np.int64)
    assert refused(trimkit.exchange.meshopt_decode, [b"\xa0"], layouts), "a view past the limit decoded"
    # these fill whatever is available, however it is asked for: either answer
    # will do, as what fails this is being killed
    for points in (limit // 128, limit // 32):
        with contextlib.suppress(MemoryError, ValueError):
            decode(draco_points_bomb(points))

    # rows found in parallel: every box overlaps every query, so the pairs
    # (16 bytes each) outgrow the limit while the pool's workers are gathering
    # them. The worker's std::bad_alloc comes back through the scheduler to
    # the caller, as a MemoryError, never a killed or aborted process
    corners = np.zeros((20_000, 3))
    boxes = trimkit.Boxes(np.stack([corners, corners + 1.0], axis=1))
    assert refused(boxes.intersection, np.stack([corners, corners + 1.0], axis=1)), "20k x 20k box pairs fit"
    del boxes

    # a decomposition at the finest voxel grid V-HACD takes, whose fan-outs run
    # on the pool: a MemoryError or an answer, as the grid may fit; never killed
    vertices = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
    faces = np.array(
        [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]],
        dtype=np.int64,
    )  # fmt: skip
    with contextlib.suppress(MemoryError):
        trimkit.decompose(vertices, faces, resolution=64_000_000)

    # a mesh past what xatlas can hold: its memory comes through the door too
    # (left asking libc, which it never checks, it was killed here). A face
    # of this grid is 54 bytes of the caller's arrays and the float32 and
    # uint32 copies xatlas reads, which fit, and 76 more for the copies xatlas
    # makes first (measured 2026-11-30), which don't
    side = int((limit / 100 / 2) ** 0.5)
    index = np.arange(side * side, dtype=np.int64)
    corner = index.reshape((side, side))[:-1, :-1].ravel()
    vertices = np.zeros((side * side, 3))
    vertices[:, 0], vertices[:, 1] = np.divmod(index, side)
    faces = np.concatenate(
        [
            np.column_stack([corner, corner + side, corner + 1]),
            np.column_stack([corner + 1, corner + side, corner + side + 1]),
        ]
    )
    assert refused(trimkit.parametrize, vertices, faces), f"{len(faces)} faces parametrized within the limit"
    del index, corner, vertices, faces

    # outputs handed out first and written by later passes: contour's vertices,
    # sources, faces and keys each fit, together they don't. The door counts
    # what it has handed out but the system hasn't seen written, so the one
    # that doesn't fit is a MemoryError, where each checked alone against
    # what was free got the process killed once they were written. 1000
    # columns apart, each a tall run: about 88 bytes of output per voxel side
    columns = 1000
    length = int(limit * 1.1 / 88 / 4 / columns)
    runs = np.array([[2 * i, 0, 0, length] for i in range(columns)], dtype=np.int64)
    assert refused(trimkit.contour, runs), f"{columns} columns of {length} voxels contoured within the limit"
    del runs

    # what fits still works: a draco mesh at a sixth of the limit, as
    # draco's guest holds its own copy of each call's input and its answer
    # beside the caller's, and the rest at a quarter
    kind = np.array([trimkit.exchange.DracoKind.GENERIC], np.int64)
    points = limit // 6 // (4 * 3 * 2 + 4)
    faces = np.arange(3 * (points // 3), dtype=np.int64).reshape((-1, 3))
    value = np.zeros((points, 3), np.float32)
    decoded = decode(trimkit.exchange.draco_encode(faces, [value], kind))
    assert decoded[1][0].shape == value.shape
    del faces, value, decoded
    segments = limit // 4 // 96
    vertices, parsed = trimkit.exchange.svg_parse("M0 0" + " l1 2" * segments)
    assert len(parsed) == segments and len(vertices) == segments + 1
    print(f"refused or survived every bomb within a limit of {limit} bytes")


main()
