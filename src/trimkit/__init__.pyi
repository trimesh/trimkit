"""
Thin, stable-ABI numpy bindings to pinned C and C++ geometry libraries.

They depend only on `numpy`, read arrays of exactly the dtype shown (float64
ones finite and within +-1e30) in place when C-contiguous and copy any other
layout once, convert a dtype numpy casts safely (or a list) once with a
UserWarning, return fresh arrays that own their memory, and release the GIL
during compute.

Attributes
----------
__version__ : str
  This package's version.
Mesh : TypeAlias
  A triangle mesh as the scenes take it and `decompose` returns it: a
  (vertices, faces) pair of (n, 3) float64 vertices and (m, 3) int64 triangle
  indices into them, given as a tuple, list or any sequence of two.
exchange : module
  Reading and writing data formats: draco and SVG paths.

Examples
--------
>>> import numpy as np
>>> import trimkit
>>> isinstance(trimkit.__version__, str)
True
>>> mesh: trimkit.Mesh = (np.zeros((3, 3)), np.array([[0, 1, 2]], dtype=np.int64))
>>> len(mesh)
2

Notes
-----
Built from: mapbox/earcut.hpp 2fbafad +patches, artem-ogre/CDT d66c202, kmammou/v-hacd f900e42 +patches, jpcy/xatlas f700c77 +patches, fastfloat/fast_float 8ec5968, jk-jeon/dragonbox beeeef9, google/draco 80bd29b +patches, jbikker/tinybvh c9be310 +patches, KhronosGroup/Vulkan-Headers b26454f, zeux/meshoptimizer 2111560 +patches, WebAssembly/wabt ff0ef7e, simd-everywhere/simde 71fd833, coal-library/coal 83cdaa6 +patches, libeigen/eigen f6db5ea, wjakob/nanobind 68480a9, Tessil/robin-map 4ec1bf1.
"""

from collections.abc import Sequence
import enum
from typing import Annotated, TypeAlias

import numpy
from numpy.typing import NDArray

from trimkit import exchange as exchange


Mesh: TypeAlias = tuple[NDArray[numpy.float64], NDArray[numpy.int64]]

class RayScene:
    """
    Meshes, each built once into a double precision BVH, and the only
    thing rays are cast against.

    Every query names its instances (which mesh, placed where), as a
    CollisionScene's do, so a bare query casts at each mesh once, where it
    is. `intersect` answers where each ray crosses the surface, nearest first
    and as many as asked; `intersect_any` only whether it does. Instances
    are placed under a top-level BVH built from exactly the arrays a query
    gives; the scene remembers the last one, so a query naming
    the same instances again (the same bytes) costs only comparing them, and
    moving anything costs that top level, never a mesh. Answers never depend
    on what was asked before.

    Parameters
    ----------
    meshes : sequence of Mesh
      The meshes to place, each a (vertices, faces) pair of (n, 3) float64
      vertices and (m, 3) int64 triangle indices into them. Copied once
      into tinybvh's float64 layout, which the scene owns, so a mesh
      can never change under the threads sharing the scene.
    use_gpu : bool, default False
      Trace on a Vulkan device (the first GPU that computes in double
      precision) instead of the CPU: the same trees, the same traversal, so
      the same answers to the byte, sooner for large batches of rays. When
      no such device can be used, now or later, the scene warns once (a
      UserWarning naming why) and the CPU answers.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    >>> faces = np.array([[0, 1, 2]], dtype=np.int64)
    >>> scene = trimkit.RayScene([(vertices, faces)])
    >>> len(scene)
    1
    """

    def __init__(self, meshes: Sequence[Mesh], *, use_gpu: bool | numpy.bool_ = False) -> None: ...

    def __reduce__(self) -> tuple:
        """
        Pickle as its constructor's arguments, by name: anything built from them is built again on load.

        Returns
        -------
        reduced : tuple
          Its constructor with those arguments bound, as pickle and copy call it.
        """

    def __len__(self) -> int:
        """
        How many meshes the scene was built from.

        Returns
        -------
        count : int
          The number of meshes the scene was built from.
        """

    def boxes(self, instance_matrices: Annotated[NDArray[numpy.float64], dict(shape=(None, 4, 4), order='C', device='cpu', writable=False)] | None = None, instance_index: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None) -> Boxes:
        """
        The box each instance is culled by, as a query with these instances
        places it: what the scene thinks it holds.

        Parameters
        ----------
        instance_matrices : (k, 4, 4) float64, optional
          Each instance's affine transform from its mesh into the scene.
          Defaults to the identity.
        instance_index : (k,) int64, optional
          Which mesh each instance places. Defaults to each mesh once.

        Returns
        -------
        boxes : Boxes
          One 3D box per instance, in its order, holding every face it places
          (an instance of a mesh without faces: a point at its translation).

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        >>> faces = np.array([[0, 1, 2]], dtype=np.int64)
        >>> boxes = trimkit.RayScene([(vertices, faces)]).boxes()
        >>> boxes.bounds.tolist()
        [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
        """

    def intersect(self, origins: Annotated[NDArray[numpy.float64], dict(shape=(None, 3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float64], dict(shape=(3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float32], dict(shape=(None, 3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float32], dict(shape=(3), order='C', device='cpu', writable=False)], directions: Annotated[NDArray[numpy.float64], dict(shape=(None, 3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float64], dict(shape=(3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float32], dict(shape=(None, 3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float32], dict(shape=(3), order='C', device='cpu', writable=False)], instance_matrices: Annotated[NDArray[numpy.float64], dict(shape=(None, 4, 4), order='C', device='cpu', writable=False)] | None = None, instance_index: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None, *, maximum_hits: int | numpy.integer | None = None) -> tuple[NDArray[numpy.int64], NDArray[numpy.int64], NDArray[numpy.int64], NDArray[numpy.float64]]:
        """
        Where each ray crosses the scene's surface, nearest first, from either side.

        Parameters
        ----------
        origins : (r, 3) or (3,) float64 or float32
          Where each ray starts, or where every ray starts.
        directions : (r, 3) or (3,) float64 or float32
          Each ray's direction, or every ray's, which need not be unit length.
        instance_matrices : (k, 4, 4) float64, optional
          Each instance's affine transform from its mesh into the scene.
          Defaults to the identity.
        instance_index : (k,) int64, optional
          Which mesh each instance places. Defaults to each mesh once.
        maximum_hits : int, optional
          The most hits to report per ray, nearest first, which bounds the work
          at that many traversals per ray: 1 is the nearest hit of each ray.
          Defaults to every hit.

        Returns
        -------
        rays : (h,) int64
          Ray of each hit, one row per hit, sorted by ray and then distance.
          A ray through a shared edge or vertex crosses the surface once there
          and gets one hit, so a closed mesh is crossed an odd number of times
          from inside and an even number from outside, whatever the ray's
          direction. Two surfaces closer together than about 1e-12 of the hit's
          distance or of the scene's farthest coordinate, whichever is more, count
          once; past a thousand times the scene, closer than a few ulps of the
          ray's origin or the hit.
        instances : (h,) int64
          Instance of each hit.
        faces : (h,) int64
          Face of each hit in its instance's mesh.
        distances : (h,) float64
          Distance from the ray's origin to each hit.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        >>> faces = np.array([[0, 1, 2]], dtype=np.int64)
        >>> scene = trimkit.RayScene([(vertices, faces)])
        >>> origins, directions = np.array([[0.2, 0.2, 1.0]]), np.array([[0.0, 0.0, -1.0]])
        >>> rays, instances, faces, distances = scene.intersect(origins, directions)
        >>> rays.tolist(), instances.tolist(), faces.tolist(), distances.tolist()
        ([0], [0], [0], [1.0])
        """

    def intersect_any(self, origins: Annotated[NDArray[numpy.float64], dict(shape=(None, 3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float64], dict(shape=(3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float32], dict(shape=(None, 3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float32], dict(shape=(3), order='C', device='cpu', writable=False)], directions: Annotated[NDArray[numpy.float64], dict(shape=(None, 3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float64], dict(shape=(3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float32], dict(shape=(None, 3), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float32], dict(shape=(3), order='C', device='cpu', writable=False)], instance_matrices: Annotated[NDArray[numpy.float64], dict(shape=(None, 4, 4), order='C', device='cpu', writable=False)] | None = None, instance_index: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None) -> NDArray[numpy.bool_]:
        """
        Whether each ray hits anything, stopping at the first triangle found.

        Parameters
        ----------
        origins : (r, 3) or (3,) float64 or float32
          Where each ray starts, or where every ray starts.
        directions : (r, 3) or (3,) float64 or float32
          Each ray's direction, or every ray's, which need not be unit length.
        instance_matrices : (k, 4, 4) float64, optional
          Each instance's affine transform from its mesh into the scene.
          Defaults to the identity.
        instance_index : (k,) int64, optional
          Which mesh each instance places. Defaults to each mesh once.

        Returns
        -------
        hits : (r,) bool
          True for every ray that hits a triangle.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        >>> faces = np.array([[0, 1, 2]], dtype=np.int64)
        >>> scene = trimkit.RayScene([(vertices, faces)])
        >>> origins, directions = np.array([[0.2, 0.2, 1.0]]), np.array([[0.0, 0.0, -1.0]])
        >>> hits = scene.intersect_any(origins, directions)
        >>> hits.tolist()
        [True]
        """

class Boxes:
    """
    Axis-aligned boxes built into a BVH for overlap and nearest queries: a
    static, numpy-native replacement for a bulk-loaded R-tree.

    Parameters
    ----------
    boxes : (n, 2d) or (n, 2, d) float64
      Each box's minimum and maximum corner, in 2 or 3 dimensions: flat,
      (min..., max...), or as two corners. Copied into the tree the object
      owns, so the boxes can't change under it.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> tree = trimkit.Boxes(np.array([[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]]))
    >>> len(tree)
    2
    """

    def __init__(self, boxes: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float64], dict(shape=(None, 2, None), order='C', device='cpu', writable=False)]) -> None: ...

    def __reduce__(self) -> tuple:
        """
        Pickle as its constructor's arguments, by name: anything built from them is built again on load.

        Returns
        -------
        reduced : tuple
          Its constructor with those arguments bound, as pickle and copy call it.
        """

    def __len__(self) -> int:
        """
        How many boxes it holds.

        Returns
        -------
        count : int
          The number of boxes it holds.
        """

    @property
    def bounds(self) -> NDArray[numpy.float64]:
        """
        The box around every box.

        Returns
        -------
        bounds : (2, d) float64
          The minimum and maximum corner over every box, or +inf then -inf
          with no boxes.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> tree = trimkit.Boxes(np.array([[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]]))
        >>> bounds = tree.bounds
        >>> bounds.tolist()
        [[0.0, 0.0], [3.0, 3.0]]
        """

    def boxes(self) -> NDArray[numpy.float64]:
        """
        Every box's two corners, with exactly the values given.

        Returns
        -------
        boxes : (n, 2, d) float64
          Each box's minimum and maximum corner, a fresh copy.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> tree = trimkit.Boxes(np.array([[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]]))
        >>> boxes = tree.boxes()
        >>> boxes.shape
        (2, 2, 2)
        """

    def intersection(self, queries: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float64], dict(shape=(None, 2, None), order='C', device='cpu', writable=False)]) -> NDArray[numpy.int64]:
        """
        Every box overlapping one query box or each of many, touching included.

        A superset of an R-tree's `intersection`: one query box, flat as
        (min..., max...) or as its two corners, answers the boxes it overlaps,
        and a batch of either answers every overlap at once.

        Parameters
        ----------
        queries : (2d,), (2, d), (m, 2d) or (m, 2, d) float64
          One query's or each query's minimum and maximum corner, in the
          boxes' dimension d: flat, (min..., max...), or as two corners.

        Returns
        -------
        hits : (n,) or (k, 2) int64
          For one query, every box it overlaps, ascending. For many,
          rows of [query, box] for every overlap, sorted by query and
          then box.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> tree = trimkit.Boxes(np.array([[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]]))
        >>> hits = tree.intersection(np.array([0.5, 0.5, 2.5, 2.5]))
        >>> hits.tolist()
        [0, 1]
        >>> tree.intersection(np.array([[[0.5, 0.5], [2.5, 2.5]]])).tolist()
        [[0, 0], [0, 1]]
        """

    def nearest(self, queries: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float64], dict(shape=(None, 2, None), order='C', device='cpu', writable=False)], *, maximum_hits: int | numpy.integer = 1) -> tuple[NDArray[numpy.int64], NDArray[numpy.float64]]:
        """
        The nearest boxes to one query box or each of many, nearest first.

        A point is a query box with equal corners, and a box overlapping or
        touching a query is at distance 0. Each query gets exactly
        `maximum_hits` boxes, or every box when there are fewer. Of boxes at
        the same distance, the lowest index comes first.

        Parameters
        ----------
        queries : (2d,), (2, d), (m, 2d) or (m, 2, d) float64
          One query's or each query's minimum and maximum corner, in the
          boxes' dimension d: flat, (min..., max...), or as two corners.
        maximum_hits : int, default 1
          How many of the nearest boxes to answer per query, at least 1.

        Returns
        -------
        hits : (n,) or (k, 2) int64
          For one query, its nearest boxes. For many, rows of [query, box],
          sorted by query, then distance, then box.
        distances : (n,) or (k,) float64
          The distance from each hit's query to its box. On each axis the gap
          is how far apart they are, or 0 where they overlap. The distance is
          the square root of the squared gaps summed in axis order, the same
          float64 numpy computes. A gap under about 1e-162 squares to 0, so
          boxes that close but apart are at distance 0 too.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> tree = trimkit.Boxes(np.array([[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]]))
        >>> hits, distances = tree.nearest(np.array([4.0, 3.0, 4.0, 3.0]), maximum_hits=2)
        >>> hits.tolist(), distances.tolist()
        ([1, 0], [1.0, 3.605551275463989])
        """

class TriangulateEngine(enum.IntEnum):
    """
    How `triangulate` fills a polygon.

    Attributes
    ----------
    EARCUT
      mapbox/earcut.hpp's ear clipping, the default: fastest on convex rings, and never refuses a ring.
    CDT
      CDT's constrained Delaunay triangulation: tiles exactly with any holes, is faster on long concave rings, and refuses rings whose edges cross.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    >>> vertices, faces = trimkit.triangulate(square, engine=trimkit.TriangulateEngine.CDT)
    >>> faces.shape
    (2, 3)
    """

    EARCUT = 0
    """
    mapbox/earcut.hpp's ear clipping, the default: fastest on convex rings, and never refuses a ring.
    """

    CDT = 1
    """
    CDT's constrained Delaunay triangulation: tiles exactly with any holes, is faster on long concave rings, and refuses rings whose edges cross.
    """

def triangulate(exterior: Annotated[NDArray[numpy.float64], dict(shape=(None, 2), order='C', device='cpu', writable=False)], interiors: Sequence[Annotated[NDArray[numpy.float64], dict(shape=(None, 2), order='C', device='cpu', writable=False)]] = (), *, engine: TriangulateEngine | None = None) -> tuple[NDArray[numpy.float64], NDArray[numpy.int64]]:
    """
    Triangulate a polygon with holes.

    Parameters
    ----------
    exterior : (n, 2) float64
      The polygon's outer ring, as shapely's `exterior.coords`. A repeated
      closing vertex is fine.
    interiors : sequence of (n_i, 2) float64
      Each hole's ring, as shapely's `interiors[i].coords`.
    engine : None or TriangulateEngine
      EARCUT, the default, is fastest on convex rings and never refuses a
      ring, but can leave out or overlap area with many holes. CDT is a
      constrained Delaunay triangulation: it tiles the polygon exactly with
      any holes, in either winding, and raises ValueError where ring edges
      cross.

    Returns
    -------
    vertices : (N, 2) float64
      Every ring stacked in order, the exterior then each interior.
    faces : (t, 3) int64
      Counter-clockwise triangles indexing `vertices`. Of exactly equal
      vertices, such as a repeated closing vertex, only the first is used.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> exterior = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    >>> vertices, faces = trimkit.triangulate(exterior)
    >>> faces.tolist()
    [[2, 3, 0], [2, 0, 1]]
    """

def decompose(vertices: Annotated[NDArray[numpy.float64], dict(shape=(None, 3), order='C', device='cpu', writable=False)], faces: Annotated[NDArray[numpy.int64], dict(shape=(None, 3), order='C', device='cpu', writable=False)], *, maximum_hulls: int | numpy.integer = 64, maximum_vertices: int | numpy.integer = 64, resolution: int | numpy.integer = 400000, maximum_error: float | numpy.floating = 1.0) -> list[Mesh]:
    """
    Decompose a closed triangle mesh into approximately convex hulls.

    Parameters
    ----------
    vertices : (n, 3) float64
      Mesh vertices.
    faces : (m, 3) int64
      Triangle indices into `vertices`, a closed surface: one with holes
      comes out hollow.
    maximum_hulls : int
      The most hulls to return.
    maximum_vertices : int
      The most vertices in each hull.
    resolution : int
      How finely to sample the mesh, in voxels: raise it for thin features.
    maximum_error : float
      Stop splitting a hull once its volume is within this percent of what it
      covers, from 0 to 100.

    Returns
    -------
    hulls : list of Mesh
      One closed convex (vertices, faces) per hull, as `RayScene` and
      `CollisionScene` take them: empty for input with no volume.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> vertices = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
    >>> faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
    ...                   [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int64)
    >>> hulls = trimkit.decompose(vertices, faces, maximum_hulls=1)
    >>> vertices, faces = hulls[0]
    >>> len(hulls), len(vertices), len(faces)
    (1, 8, 12)
    """

def parametrize(vertices: Annotated[NDArray[numpy.float64], dict(shape=(None, 3), order='C', device='cpu', writable=False)], faces: Annotated[NDArray[numpy.int64], dict(shape=(None, 3), order='C', device='cpu', writable=False)]) -> tuple[NDArray[numpy.int64], NDArray[numpy.int64], NDArray[numpy.float64]]:
    """
    Cut a mesh into charts and pack them into a UV atlas.

    Parameters
    ----------
    vertices : (n, 3) float64
      Mesh vertices.
    faces : (m, 3) int64
      Triangle indices into `vertices`.

    Returns
    -------
    vertex_sources : (k,) int64
      The input vertex each output vertex came from.
    faces : (m, 3) int64
      Triangles indexing the output vertices.
    uv : (k, 2) float64
      Texture coordinates in the unit square.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    >>> faces = np.array([[0, 1, 2]], dtype=np.int64)
    >>> vertex_sources, faces, uv = trimkit.parametrize(vertices, faces)
    >>> vertex_sources.tolist(), uv.shape
    ([0, 1, 2], (3, 2))
    """

def simplify(vertices: Annotated[NDArray[numpy.float64], dict(shape=(None, 3), order='C', device='cpu', writable=False)], faces: Annotated[NDArray[numpy.int64], dict(shape=(None, 3), order='C', device='cpu', writable=False)], face_count: int | numpy.integer, *, maximum_error: float | numpy.floating = float('inf'), lock_border: bool | numpy.bool_ = False) -> tuple[NDArray[numpy.float64], NDArray[numpy.int64], NDArray[numpy.int64]]:
    """
    Collapse edges by quadric error until at most `face_count` faces remain.

    Parameters
    ----------
    vertices : (n, 3) float64
      Mesh vertices, merged: edges only collapse across shared vertices, so an
      unmerged triangle soup comes back unchanged.
    faces : (m, 3) int64
      Triangle indices into `vertices`.
    face_count : int
      Stop once at most this many faces remain. Topology can stop it sooner,
      leaving more faces than asked for.
    maximum_error : float
      Stop before the surface moves farther than this, in the units of
      `vertices`. The default stops only on `face_count`.
    lock_border : bool
      Keep every vertex on an open boundary edge.

    Returns
    -------
    vertices : (k, 3) float64
      The output vertices.
    faces : (t, 3) int64
      Triangles indexing the output vertices.
    vertex_sources : (k,) int64
      The input vertex each output vertex is, or -1 for one that is new, so
      per-vertex attributes carry over by index. Today none is new: the
      output vertices are exactly `vertices[vertex_sources]`.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    >>> faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
    >>> vertices, faces, vertex_sources = trimkit.simplify(vertices, faces, 4)
    >>> len(faces), sorted(vertex_sources.tolist())
    (4, [0, 1, 2, 3])
    """

class CollisionResult:
    """
    What a collision or distance query found: one row per pair of
    instances, or per contact of a pair, as `CollisionScene.collides` and
    `CollisionScene.distances` return it.

    Every row names its pair of instances. A query that measured them also
    fills each row's faces, signed distance, witness points and normal, and
    each of those is None when it didn't, as `collides` without
    `return_distance`: an answer not computed is never a placeholder.

    Parameters
    ----------
    pairs : (c, 2) int64
      The instances of each row.
    faces : (c, 2) int64, optional
      The face of each instance's mesh the row is at, or -1 for a convex
      solid, which has no face to name.
    distances : (c,) float64, optional
      The signed distance between the pair at the row, negative by how deep
      they overlap.
    points : (c, 2, 3) float64, optional
      The witness point on each instance, in the scene: closest when apart,
      deepest when overlapping.
    normals : (c, 3) float64, optional
      The unit direction from the first instance toward the second along
      which the distance is measured.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> result = trimkit.CollisionResult(np.array([[0, 1]], dtype=np.int64))
    >>> len(result), result.distances is None
    (1, True)
    """

    def __init__(self, pairs: Annotated[NDArray[numpy.int64], dict(shape=(None, 2), order='C', device='cpu', writable=False)], faces: Annotated[NDArray[numpy.int64], dict(shape=(None, 2), order='C', device='cpu', writable=False)] | None = None, distances: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None, points: Annotated[NDArray[numpy.float64], dict(shape=(None, 2, 3), order='C', device='cpu', writable=False)] | None = None, normals: Annotated[NDArray[numpy.float64], dict(shape=(None, 3), order='C', device='cpu', writable=False)] | None = None) -> None: ...

    def __reduce__(self) -> tuple:
        """
        Pickle as its constructor's arguments, by name: anything built from them is built again on load.

        Returns
        -------
        reduced : tuple
          Its constructor with those arguments bound, as pickle and copy call it.
        """

    def __len__(self) -> int:
        """
        How many rows it holds.

        Returns
        -------
        count : int
          The number of rows it holds: pairs, or contacts.
        """

    @property
    def pairs(self) -> NDArray[numpy.int64]:
        """
        The instances of each row.

        Returns
        -------
        pairs : (c, 2) int64
          Each row's pair of instances, first then second.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        >>> triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
        >>> scene = trimkit.CollisionScene([(vertices, triangles)], convex=True)
        >>> placed = np.tile(np.eye(4), (2, 1, 1))
        >>> placed[1, 0, 3] = 0.5
        >>> result = scene.collides(placed, np.zeros(2, dtype=np.int64), return_distance=True)
        >>> pairs = result.pairs
        >>> pairs.tolist()
        [[0, 1]]
        """

    @property
    def faces(self) -> NDArray[numpy.int64] | None:
        """
        The face of each instance's mesh each row is at, or None.

        Returns
        -------
        faces : (c, 2) int64 or None
          Each row's face of each instance's mesh, -1 for a convex solid; None
          when the query measured nothing.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        >>> triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
        >>> scene = trimkit.CollisionScene([(vertices, triangles)], convex=True)
        >>> placed = np.tile(np.eye(4), (2, 1, 1))
        >>> placed[1, 0, 3] = 0.5
        >>> result = scene.collides(placed, np.zeros(2, dtype=np.int64), return_distance=True)
        >>> faces = result.faces
        >>> faces.tolist()
        [[-1, -1]]
        """

    @property
    def distances(self) -> NDArray[numpy.float64] | None:
        """
        The signed distance of each row, or None.

        Returns
        -------
        distances : (c,) float64 or None
          Each row's signed distance, negative by how deep the pair overlaps;
          None when the query measured nothing.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        >>> triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
        >>> scene = trimkit.CollisionScene([(vertices, triangles)], convex=True)
        >>> placed = np.tile(np.eye(4), (2, 1, 1))
        >>> placed[1, 0, 3] = 0.5
        >>> result = scene.collides(placed, np.zeros(2, dtype=np.int64), return_distance=True)
        >>> distances = result.distances
        >>> bool(distances[0] < 0.0)
        True
        """

    @property
    def points(self) -> NDArray[numpy.float64] | None:
        """
        The witness point on each instance of each row, or None.

        Returns
        -------
        points : (c, 2, 3) float64 or None
          Each row's witness point on each instance, in the scene; None when
          the query measured nothing.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        >>> triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
        >>> scene = trimkit.CollisionScene([(vertices, triangles)], convex=True)
        >>> placed = np.tile(np.eye(4), (2, 1, 1))
        >>> placed[1, 0, 3] = 0.5
        >>> result = scene.collides(placed, np.zeros(2, dtype=np.int64), return_distance=True)
        >>> points = result.points
        >>> points.shape
        (1, 2, 3)
        """

    @property
    def normals(self) -> NDArray[numpy.float64] | None:
        """
        The unit normal of each row, or None.

        Returns
        -------
        normals : (c, 3) float64 or None
          Each row's unit direction from the first instance toward the second;
          None when the query measured nothing.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        >>> triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
        >>> scene = trimkit.CollisionScene([(vertices, triangles)], convex=True)
        >>> placed = np.tile(np.eye(4), (2, 1, 1))
        >>> placed[1, 0, 3] = 0.5
        >>> result = scene.collides(placed, np.zeros(2, dtype=np.int64), return_distance=True)
        >>> normals = result.normals
        >>> bool(np.isclose(np.linalg.norm(normals[0]), 1.0))
        True
        """

class CollisionScene:
    """
    Meshes to place and query against each other. A scene never changes:
    each query names its own instances, so threads may share one.

    Every query takes its instances (which mesh, placed where) and the pairs
    of them to test, all optional, so a bare `scene.collides()` asks about the
    scene as built: each mesh once, where it is, every pair. A robot passes its
    links' transforms and the pairs of links not joined to each other.

    `pairs` names exactly the pairs to test, which is how anything is left
    out: a robot's ignored links, obstacles against each other. A path is one
    query: N poses of L links are N * L instances, each pose's pairs named
    (`pairs=None` would pair a link with itself at another pose), and the
    pairs barely change from call to call, so build them once. Distances over
    every pair are O(k**2) in memory. For gradients, use convex meshes: two
    surfaces are 0 apart with no normal once they touch.

    A convex mesh is tested as a solid and any other mesh as a surface, in
    every pair: a mesh inside a convex one touches it, and a distance is
    negative only when a convex solid is penetrated.

    Parameters
    ----------
    meshes : sequence of Mesh
      The meshes to place, each a (vertices, faces) pair of (n, 3) float64
      vertices and (m, 3) int64 triangle indices into them. Copied once
      into coal's own storage, which the scene owns, so a mesh can never
      change under the threads sharing the scene.
    convex : bool or (n,) bool, optional
      Which meshes to measure as convex solids, such as convex hulls:
      all of them or none, or a mask of which. Not checked: a mesh that
      isn't convex gives wrong distances, never a crash. Defaults to
      False.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    >>> faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
    >>> scene = trimkit.CollisionScene([(vertices, faces)], convex=True)
    >>> len(scene)
    1
    """

    def __init__(self, meshes: Sequence[Mesh], convex: bool | numpy.bool_ | Annotated[NDArray[numpy.bool_], dict(shape=(None,), order='C', device='cpu', writable=False)] = False) -> None: ...

    def __reduce__(self) -> tuple:
        """
        Pickle as its constructor's arguments, by name: anything built from them is built again on load.

        Returns
        -------
        reduced : tuple
          Its constructor with those arguments bound, as pickle and copy call it.
        """

    def __len__(self) -> int:
        """
        How many meshes the scene was built from.

        Returns
        -------
        count : int
          The number of meshes the scene was built from.
        """

    def boxes(self, instance_matrices: Annotated[NDArray[numpy.float64], dict(shape=(None, 4, 4), order='C', device='cpu', writable=False)] | None = None, instance_index: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None) -> Boxes:
        """
        The box each instance is culled by, as a query with these instances
        places it: what the scene thinks it holds.

        Parameters
        ----------
        instance_matrices : (k, 4, 4) float64, optional
          Each instance's rigid transform from its mesh into the scene.
          Defaults to the identity.
        instance_index : (k,) int64, optional
          Which mesh each instance places. Defaults to each mesh once.

        Returns
        -------
        boxes : Boxes
          One 3D box per instance, in its order, holding every face it places
          (an instance of a mesh without faces: a point at its translation).

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        >>> faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
        >>> scene = trimkit.CollisionScene([(vertices, faces)], convex=True)
        >>> placed = np.tile(np.eye(4), (2, 1, 1))
        >>> boxes = scene.boxes()
        >>> boxes.bounds.tolist()
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
        """

    def collides(self, instance_matrices: Annotated[NDArray[numpy.float64], dict(shape=(None, 4, 4), order='C', device='cpu', writable=False)] | None = None, instance_index: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None, *, pairs: Annotated[NDArray[numpy.int64], dict(shape=(None, 2), order='C', device='cpu', writable=False)] | None = None, margin: float | numpy.floating = 0.0, return_distance: bool | numpy.bool_ = False, maximum_contacts: int | numpy.integer = 1) -> CollisionResult:
        """
        The pairs of instances that touch, and optionally where.

        Parameters
        ----------
        instance_matrices : (k, 4, 4) float64, optional
          Each instance's rigid transform from its mesh into the scene.
          Defaults to the identity.
        instance_index : (k,) int64, optional
          Which mesh each instance places. Defaults to each mesh once.
        pairs : (p, 2) int64, optional
          The pairs of instances to test. Defaults to every pair, found by
          their bounding boxes.
        margin : float
          Also count pairs closer than this.
        return_distance : bool
          Also measure where each touching pair touches: one row per contact,
          with its faces, signed distance, witness points and normal. Without
          it only the pairs are found, as fast as the test allows.
        maximum_contacts : int
          With `return_distance`, the most contacts to report per pair, which
          bounds the work: 1 is the deepest a convex pair has, and a mesh's
          first found. At least 1.

        Returns
        -------
        result : CollisionResult
          Each pair of instances that touches or overlaps: rows of `pairs` in
          its order, or by default each touching i < j in ascending order, and
          with `return_distance` one row per contact of each. Its other fields
          are None without `return_distance`. Empty when nothing touches.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        >>> faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
        >>> scene = trimkit.CollisionScene([(vertices, faces)], convex=True)
        >>> placed = np.tile(np.eye(4), (2, 1, 1))
        >>> placed[1, 0, 3] = 0.5
        >>> result = scene.collides(placed, np.zeros(2, dtype=np.int64))
        >>> result.pairs.tolist(), result.distances is None
        ([[0, 1]], True)
        """

    def distances(self, instance_matrices: Annotated[NDArray[numpy.float64], dict(shape=(None, 4, 4), order='C', device='cpu', writable=False)] | None = None, instance_index: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None, *, pairs: Annotated[NDArray[numpy.int64], dict(shape=(None, 2), order='C', device='cpu', writable=False)] | None = None, upper_bound: float | numpy.floating = float('inf')) -> CollisionResult:
        """
        The distance between each pair of instances, and where it is.

        Parameters
        ----------
        instance_matrices : (k, 4, 4) float64, optional
          Each instance's rigid transform from its mesh into the scene.
          Defaults to the identity.
        instance_index : (k,) int64, optional
          Which mesh each instance places. Defaults to each mesh once.
        pairs : (p, 2) int64, optional
          The pairs of instances to measure. Defaults to every pair, in the
          order of `numpy.triu_indices(k, 1)`.
        upper_bound : float
          Pairs farther apart than this are infinitely far, with no points or
          normal, and are measured only as far as it takes to tell.

        Returns
        -------
        result : CollisionResult
          One row per pair, every field filled. A pair with a convex mesh has a
          signed distance, negative by how deep it reaches into the solid; two
          surfaces are 0 once their triangles touch, with a NaN normal. A pair
          farther than `upper_bound` is infinitely far, with -1 faces and NaN
          points and normal.

        Examples
        --------
        >>> import numpy as np
        >>> import trimkit
        >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        >>> faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
        >>> scene = trimkit.CollisionScene([(vertices, faces)], convex=True)
        >>> placed = np.tile(np.eye(4), (2, 1, 1))
        >>> placed[1, 0, 3] = 2.0
        >>> result = scene.distances(placed, np.zeros(2, dtype=np.int64))
        >>> result.distances.tolist(), result.normals.tolist()
        ([1.0], [[1.0, 0.0, 0.0]])
        """

def contour(voxels: Annotated[NDArray[numpy.int64], dict(shape=(None, None), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.bool_], dict(shape=(None, None, None), order='C', device='cpu', writable=False)] | Annotated[NDArray[numpy.float64], dict(shape=(None, None, None), order='C', device='cpu', writable=False)], *, weights: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)] | None = None, threshold: float | numpy.floating = 0.5) -> tuple[NDArray[numpy.float64], NDArray[numpy.int64], NDArray[numpy.int64]]:
    """
    The closed surface of a set of voxels, as rows or as a volume.

    A voxel is an integer index and is centered on it. It is inside when it
    weighs more than `threshold`, and space no voxel covers weighs 0, so the
    surface is closed whatever the input: every edge is in exactly two faces.
    The surface passes between each inside voxel and each outside voxel beside
    it, where the weight interpolated between them is `threshold`. Inside
    voxels that share only an edge or a corner are kept apart.

    Parameters
    ----------
    voxels : (n, 3) or (n, 4) int64, or (X, Y, Z) bool or float64
      Rows of a voxel index `x, y, z`, with four columns followed by a length
      of at least 1: that many voxels extending along +Z. Rows can be in any
      order, and no two may hold the same voxel. Or a volume, whose element
      `[x, y, z]` is voxel `x, y, z`: a bool volume weighs 1 where it is true,
      and a float64 volume holds each voxel's weight.
    weights : (n,) float64, optional
      For rows only: the weight of every voxel in each row. The default is 1,
      which with the default `threshold` puts each crossing halfway.
    threshold : float
      A voxel is inside when it weighs more than this, at least 0 so that
      empty space is outside.

    Returns
    -------
    vertices : (k, 3) float64
      One vertex per crossing, in index space.
    faces : (m, 3) int64
      Triangles indexing `vertices`, wound counter-clockwise seen from outside.
    vertex_sources : (k,) int64
      The input element holding the inside voxel of each vertex's crossing:
      its row, or its index into the flattened volume, so per-voxel attributes
      carry over by index.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> runs = np.array([[0, 0, 0, 1]], dtype=np.int64)
    >>> vertices, faces, vertex_sources = trimkit.contour(runs)
    >>> len(vertices), len(faces), vertex_sources.tolist()
    (6, 8, [0, 0, 0, 0, 0, 0])
    >>> volume = np.zeros((3, 3, 3), dtype=bool)
    >>> volume[1, 1, 1] = True
    >>> vertices, faces, vertex_sources = trimkit.contour(volume)
    >>> len(faces), set(vertex_sources.tolist())
    (8, {13})
    """
