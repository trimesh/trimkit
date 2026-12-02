"""
# `trimkit` rays: a ray tracer in a page of numpy

A `RayScene` builds each mesh's BVH once, and every query places its own
instances: there's no scene to update when things move, only the next query's
matrices. So a field of 64 spinning shapes is three BVHs and one `intersect`
call a frame, and this renders a frame of it, shaded by each hit face's
normal, into `rays.png`.
"""

import time

import numpy as np
import trimesh
from PIL import Image

import trimkit

# the field: 8 x 8 shapes a metre apart, each spinning about its own axis
SIDE, SPACING = 8, 1.0


def field(seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Every shape's transform at `seconds`, and which mesh it places.

    Parameters
    ----------
    seconds : float
      When, as each shape spins at its own rate.

    Returns
    -------
    matrices : (64, 4, 4) float64
      Each shape's transform: turned about its own axis, then placed on the grid.
    index : (64,) int64
      Which of the meshes each places, cycling through them.
    """
    i = np.arange(SIDE * SIDE, dtype=np.int64)
    axes = np.column_stack([np.sin(i), np.cos(i), np.full(len(i), 0.5)])
    rates = 0.5 + 0.3 * (i % 5)
    matrices = np.array(
        [trimesh.transformations.rotation_matrix(r * seconds, a) for r, a in zip(rates, axes, strict=True)]
    )
    matrices[:, :2, 3] = SPACING * (np.column_stack([i % SIDE, i // SIDE]) - (SIDE - 1) / 2)
    return matrices, i % 3


def camera(width: int, height: int, eye: np.ndarray, fov: float) -> tuple[np.ndarray, np.ndarray]:
    """
    A pinhole camera at `eye` looking at the origin, z up: one ray per pixel.

    Parameters
    ----------
    width, height : int
      The image's size in pixels.
    eye : (3,) float64
      Where the camera is.
    fov : float
      The vertical field of view, in degrees.

    Returns
    -------
    origin : (3,) float64
      Every ray's origin, the eye.
    directions : (height * width, 3) float64
      Each pixel's direction, row by row from the top left.
    """
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    scale = np.tan(np.radians(fov) / 2)
    u = (2 * (np.arange(width, dtype=np.float64) + 0.5) / width - 1) * scale * width / height
    v = (1 - 2 * (np.arange(height, dtype=np.float64) + 0.5) / height) * scale
    return eye, (forward + u[None, :, None] * right + v[:, None, None] * up).reshape(-1, 3)


def shapes() -> list[trimesh.Trimesh]:
    """
    The shapes the field places, in `field`'s mesh order.

    Returns
    -------
    meshes : list of Trimesh
      A sphere, a torus and a cube, each about half a metre across.
    """
    return [
        trimesh.creation.icosphere(subdivisions=3, radius=0.38),
        trimesh.creation.torus(major_radius=0.3, minor_radius=0.12),
        trimesh.creation.box(extents=(0.55, 0.55, 0.55)),
    ]


if __name__ == "__main__":
    meshes = shapes()
    scene = trimkit.RayScene([(m.vertices, m.faces) for m in meshes])
    matrices, index = field(1.0)
    width, height = 480, 270
    origin, directions = camera(width, height, np.array([0.0, -7.5, 6.0]), fov=40.0)

    tic = time.perf_counter()
    ray, instance, face, distance = scene.intersect(origin, directions, matrices, index, maximum_hits=1)
    seconds = time.perf_counter() - tic

    # each hit face's normal, turned by its instance, lit from up and to the left: bone, and the tori hot
    normals = [m.face_normals for m in meshes]
    hit = np.array([normals[index[i]][f] for i, f in zip(instance, face, strict=True)]).reshape(-1, 3)
    turned = np.einsum("nij,nj->ni", matrices[instance, :3, :3], hit)
    light = 0.25 + 0.75 * np.clip(turned @ (np.array([-1.0, -1.0, 2.0]) / np.sqrt(6.0)), 0, 1)
    colors = np.where((index[instance] == 1)[:, None], [224, 40, 122], [216, 208, 194])
    image = np.full((height * width, 3), [13, 12, 11], dtype=np.uint8)
    image[ray] = (colors * light[:, None]).astype(np.uint8)
    Image.fromarray(image.reshape(height, width, 3)).save("rays.png")
    faces = sum(len(m.faces) for m in meshes)
    print(
        f"{len(directions):,} rays against {len(index)} instances of {faces:,} faces"
        f" in {seconds * 1e3:.1f} ms: {len(directions) / seconds / 1e6:.1f} M rays/s"
    )
