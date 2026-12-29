"""
Reading and writing data formats: glTF's compression and SVG paths.

Attributes
----------
DracoKind : enum.IntEnum
  What a draco attribute holds, as `draco_encode` takes it.
MeshoptMode : enum.IntEnum
  How a meshopt bufferView is encoded: the extension's `mode`.
MeshoptFilter : enum.IntEnum
  What a meshopt bufferView's bytes are filtered by: the extension's `filter`.
SvgKind : enum.IntEnum
  What drew an SvgSegment, its `kind` field.
SvgSegment : numpy.dtype
  One segment of an SVG path, as `svg_parse` returns them and
  `svg_string` takes them.

Examples
--------
>>> import trimkit
>>> trimkit.exchange.svg_parse("M 0 0 L 1 1")[1].dtype == trimkit.exchange.SvgSegment
True
"""

from collections.abc import Sequence
import enum
from typing import Annotated

import numpy
import numpy.dtypes
import numpy.typing
from numpy.typing import NDArray


class DracoKind(enum.IntEnum):
    """
    What a draco attribute holds, as `draco_encode` takes it.

    Attributes
    ----------
    POSITION
      Vertex positions: float ones quantized to 14 bits by default.
    NORMAL
      Vertex normals: float ones quantized to 10 bits by default.
    TEXCOORD
      Texture coordinates: float ones quantized to 12 bits by default.
    COLOR
      Vertex colors: float ones quantized to 10 bits by default.
    GENERIC
      Anything else, stored losslessly by default.

    Examples
    --------
    >>> import numpy as np
    >>> from trimkit import exchange
    >>> kinds = np.array([exchange.DracoKind.POSITION, exchange.DracoKind.NORMAL], dtype=np.int64)
    >>> kinds.tolist()
    [0, 1]
    """

    POSITION = 0
    """Vertex positions: float ones quantized to 14 bits by default."""

    NORMAL = 1
    """Vertex normals: float ones quantized to 10 bits by default."""

    TEXCOORD = 2
    """Texture coordinates: float ones quantized to 12 bits by default."""

    COLOR = 3
    """Vertex colors: float ones quantized to 10 bits by default."""

    GENERIC = 4
    """Anything else, stored losslessly by default."""

class MeshoptMode(enum.IntEnum):
    """
    How a meshopt bufferView is encoded: the extension's `mode`, by the same name.

    Attributes
    ----------
    ATTRIBUTES
      Vertex attributes: a byteStride that is a multiple of 4, up to 256.
    TRIANGLES
      Triangle indices: a count that is a multiple of 3, a byteStride of 2 or 4.
    INDICES
      Any other indices: a byteStride of 2 or 4.

    Examples
    --------
    >>> import numpy as np
    >>> from trimkit import exchange
    >>> modes = np.array([exchange.MeshoptMode.ATTRIBUTES, exchange.MeshoptMode.TRIANGLES], dtype=np.int64)
    >>> modes.tolist()
    [0, 1]
    """

    ATTRIBUTES = 0
    """Vertex attributes: a byteStride that is a multiple of 4, up to 256."""

    TRIANGLES = 1
    """
    Triangle indices: a count that is a multiple of 3, a byteStride of 2 or 4.
    """

    INDICES = 2
    """Any other indices: a byteStride of 2 or 4."""

class MeshoptFilter(enum.IntEnum):
    """
    What a meshopt bufferView's bytes are filtered by: the extension's `filter`, by the same name.

    Attributes
    ----------
    NONE
      The bytes as the codec decodes them.
    OCTAHEDRAL
      Unit vectors as signed normalized 8 or 16 bit xyzw: a byteStride of 4 or 8.
    QUATERNION
      Unit quaternions as signed normalized 16 bit xyzw: a byteStride of 8.
    EXPONENTIAL
      float32 values from an exponent and a 24 bit mantissa: a byteStride that is a multiple of 4.
    COLOR
      RGBA colors from YCoCg, normalized 8 or 16 bit: a byteStride of 4 or 8 (KHR_meshopt_compression).

    Examples
    --------
    >>> import numpy as np
    >>> from trimkit import exchange
    >>> mode, octahedral = exchange.MeshoptMode.ATTRIBUTES, exchange.MeshoptFilter.OCTAHEDRAL
    >>> layouts = np.array([[100, 8, mode, octahedral]], dtype=np.int64)
    >>> layouts.tolist()
    [[100, 8, 0, 1]]
    """

    NONE = 0
    """The bytes as the codec decodes them."""

    OCTAHEDRAL = 1
    """
    Unit vectors as signed normalized 8 or 16 bit xyzw: a byteStride of 4 or 8.
    """

    QUATERNION = 2
    """Unit quaternions as signed normalized 16 bit xyzw: a byteStride of 8."""

    EXPONENTIAL = 3
    """
    float32 values from an exponent and a 24 bit mantissa: a byteStride that is a multiple of 4.
    """

    COLOR = 4
    """
    RGBA colors from YCoCg, normalized 8 or 16 bit: a byteStride of 4 or 8 (KHR_meshopt_compression).
    """

def draco_encode(faces: Annotated[NDArray[numpy.int64], dict(shape=(None, 3), order='C', device='cpu', writable=False)], attributes: Sequence[NDArray], kinds: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)], *, quantization_bits: int | numpy.integer | None = None) -> bytes:
    """
    Compress a glTF triangle primitive, keeping vertex order.

    Parameters
    ----------
    faces : (f, 3) int64
      Triangles indexing the attribute rows.
    attributes : sequence of (n,) or (n, c) arrays
      One array per glTF attribute, each a glTF component type. Draco
      attribute i is attributes[i], which is what the extension's
      `attributes` JSON maps each glTF name to. Integers must fit int32, with
      `max - min` at most `2**31 - 2`.
    kinds : (k,) int64
      Each attribute's `DracoKind`: POSITION, NORMAL, TEXCOORD, COLOR or
      GENERIC for anything else.
    quantization_bits : int, optional
      What every float attribute is rounded onto, across its extent: a position
      moves at most `extent * 2**-(bits + 1)`, so this is how much precision
      survives. 0 stores them losslessly, up to 24, where a step is float32's
      own precision at the top of the extent. By default each kind's own:
      POSITION 14, NORMAL 10, TEXCOORD 12 and COLOR 10 bits, GENERIC lossless.
      Other attributes are never rounded.

    Returns
    -------
    buffer : bytes
      The draco buffer for the extension's `bufferView`.

    Notes
    -----
    Encoded by draco in the same sandbox as `draco_decode`'s: a crash there
    raises RuntimeError, and a mesh past its 4 GB MemoryError.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    >>> faces = np.array([[0, 1, 2]], dtype=np.int64)
    >>> kinds = np.array([trimkit.exchange.DracoKind.POSITION], dtype=np.int64)
    >>> buffer = trimkit.exchange.draco_encode(faces, [vertices.astype(np.float32)], kinds)
    >>> type(buffer).__name__
    'bytes'
    """

def draco_decode(buffers: Sequence[bytes | memoryview | Annotated[NDArray[numpy.uint8], dict(shape=(None,), order='C', device='cpu', writable=False)]]) -> list[tuple[NDArray[numpy.int64], dict[int, NDArray]]]:
    """
    Decompress glTF draco buffers, every one at once.

    Parameters
    ----------
    buffers : sequence of bytes, memoryview or (n,) uint8
      The contents of each primitive's extension `bufferView`.

    Returns
    -------
    meshes : list of (faces, attributes)
      One per buffer, in order. `faces` is (f, 3) int64, triangles indexing
      the attribute rows. `attributes` is every attribute the buffer holds, by
      its draco unique id, which the extension's `attributes` JSON maps each
      glTF name to: an (n,) or (n, c) array of the type draco stored.

    Notes
    -----
    Every buffer is decoded by draco compiled to WebAssembly and run inside
    this process (a sandbox, as Firefox runs its riskier libraries), each in
    an instance of its own on every core: whatever a damaged or hostile
    buffer makes draco do, it does in that instance's memory, which holds
    nothing else, and it can't reach a file, the network or anything of
    Python's. The lowest buffer that fails is the one raised: ValueError if
    it isn't a mesh, RuntimeError if draco crashed, and MemoryError for one
    that declares more than the memory available, or than the sandbox's 4
    GB. A buffer of a few bytes can really hold millions of points. Only
    draco bitstream 2.2, glTF's, decodes.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    >>> faces = np.array([[0, 1, 2]], dtype=np.int64)
    >>> kinds = np.array([trimkit.exchange.DracoKind.POSITION], dtype=np.int64)
    >>> buffer = trimkit.exchange.draco_encode(faces, [vertices.astype(np.float32)], kinds)
    >>> meshes = trimkit.exchange.draco_decode([buffer])
    >>> faces, attributes = meshes[0]
    >>> faces.tolist(), attributes[0].tolist()
    ([[0, 1, 2]], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    """

def meshopt_decode(buffers: Sequence[bytes | memoryview | Annotated[NDArray[numpy.uint8], dict(shape=(None,), order='C', device='cpu', writable=False)]], layouts: Annotated[NDArray[numpy.int64], dict(shape=(None, 4), order='C', device='cpu', writable=False)]) -> list[NDArray[numpy.uint8]]:
    """
    Decompress glTF meshopt bufferViews, every one at once.

    Parameters
    ----------
    buffers : sequence of bytes, memoryview or (n,) uint8
      Each bufferView's compressed bytes: the extension's `buffer`,
      `byteOffset` and `byteLength`.
    layouts : (n, 4) int64
      One row per buffer, the extension's own values: `count`, `byteStride`,
      `mode` as a `MeshoptMode` and `filter` as a `MeshoptFilter`.

    Returns
    -------
    views : list of (count, byteStride) uint8
      Each bufferView decoded and its filter undone: what its accessors read,
      as they would an uncompressed bufferView's bytes.

    Notes
    -----
    Reads EXT_meshopt_compression and KHR_meshopt_compression, whose COLOR
    filter and vertex codec version 1 it adds. Every layout is checked
    against the extension's rules before any bytes are read, and the lowest
    that breaks one raises ValueError. Then every buffer is decoded on every
    core by meshoptimizer's own decoders, which were written for untrusted
    files and run as normal code: the lowest buffer that isn't its layout's
    stream raises ValueError, and one that needs more memory than there is
    MemoryError. OCTAHEDRAL, QUATERNION and 8-bit COLOR may differ in the
    last unit between machines, as their SIMD code rounds differently.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> rows = np.arange(24, dtype=np.uint8).reshape(2, 12)
    >>> mode = trimkit.exchange.MeshoptMode.ATTRIBUTES
    >>> [buffer] = trimkit.exchange.meshopt_encode([rows], np.array([mode], dtype=np.int64))
    >>> layouts = np.array([[2, 12, mode, trimkit.exchange.MeshoptFilter.NONE]], dtype=np.int64)
    >>> views = trimkit.exchange.meshopt_decode([buffer], layouts)
    >>> bool((views[0] == rows).all())
    True
    """

def meshopt_encode(views: Sequence[Annotated[NDArray[numpy.uint8], dict(shape=(None, None), order='C', device='cpu', writable=False)]], modes: Annotated[NDArray[numpy.int64], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> list[bytes]:
    """
    Compress glTF bufferViews with meshopt, every one at once.

    Parameters
    ----------
    views : sequence of (count, byteStride) uint8
      Each bufferView's bytes, a row per element.
    modes : (n,) int64
      Each one's `MeshoptMode`. ATTRIBUTES takes a byteStride that is a
      multiple of 4, up to 256; TRIANGLES and INDICES take indices of 2 or 4
      bytes, and TRIANGLES a count that is a multiple of 3. INDICES with a
      jump of 2**30 or more between neighbours, and TRIANGLES with an index of
      2**32 - 1, raise ValueError: the codec can't hold them.

    Returns
    -------
    buffers : list of bytes
      Each view compressed, unfiltered, for the extension's `buffer`:
      attributes at vertex codec version 0, as EXT_meshopt_compression
      requires. Attributes and INDICES decode to exactly the same bytes;
      TRIANGLES to the same triangles in the same order, each of which may
      start at a different vertex.

    Notes
    -----
    Encoded on every core by meshoptimizer's own encoders.

    Examples
    --------
    >>> import numpy as np
    >>> import trimkit
    >>> indices = np.array([0, 1, 2, 2, 1, 3], dtype=np.uint16).view(np.uint8).reshape(6, 2)
    >>> mode = trimkit.exchange.MeshoptMode.TRIANGLES
    >>> buffers = trimkit.exchange.meshopt_encode([indices], np.array([mode], dtype=np.int64))
    >>> layouts = np.array([[6, 2, mode, trimkit.exchange.MeshoptFilter.NONE]], dtype=np.int64)
    >>> views = trimkit.exchange.meshopt_decode(buffers, layouts)
    >>> views[0].view(np.uint16).reshape(-1, 3).shape
    (2, 3)
    """

class SvgKind(enum.IntEnum):
    """
    What drew an SvgSegment, its `kind` field.

    Attributes
    ----------
    LINE
      A straight line: points start, -1, -1, end. The L, H, V and Z commands.
    QUADRATIC
      A quadratic Bezier curve: points start, control, -1, end. Q and T.
    CUBIC
      A cubic Bezier curve: points start, control, control, end. C and S.
    ARC
      A circular arc of at most 120 degrees: points start, the point halfway along it, -1, end, and kind_data its center. A with equal radii.
    CONIC
      An elliptical arc of at most 120 degrees, an exact rational quadratic Bezier: points start, control, -1, end, and kind_data its weight, then 0. A with unequal radii.

    Examples
    --------
    >>> from trimkit import exchange
    >>> vertices, segments = exchange.svg_parse("M 0 0 L 1 0 Q 2 0 2 1")
    >>> [exchange.SvgKind(kind).name for kind in segments["kind"]]
    ['LINE', 'QUADRATIC']
    """

    LINE = 0
    """
    A straight line: points start, -1, -1, end. The L, H, V and Z commands.
    """

    QUADRATIC = 1
    """A quadratic Bezier curve: points start, control, -1, end. Q and T."""

    CUBIC = 2
    """A cubic Bezier curve: points start, control, control, end. C and S."""

    ARC = 3
    """
    A circular arc of at most 120 degrees: points start, the point halfway along it, -1, end, and kind_data its center. A with equal radii.
    """

    CONIC = 4
    """
    An elliptical arc of at most 120 degrees, an exact rational quadratic Bezier: points start, control, -1, end, and kind_data its weight, then 0. A with unequal radii.
    """

SvgSegment: numpy.dtypes.VoidDType = ...

def svg_parse(path: str) -> tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.void]]:
    """
    Parse SVG path data into vertices and one record per segment.

    Parameters
    ----------
    path : str
      The `d` attribute of an SVG `<path>`.

    Returns
    -------
    vertices : (n, 2) float64
      Every point a segment names, once, in path order and absolute
      coordinates: on-curve points, and Bezier and conic control points,
      never an arc's center.
    segments : (m,) SvgSegment
      `kind` is an `SvgKind`. `points` are vertex indices: start, then a
      control (quadratic, conic), a cubic's first control or an arc's
      halfway point, then a cubic's second control, then end; -1 where
      the kind has none. `kind_data` is what the kind needs beyond its
      points: an arc's center, the same for every piece of one SVG arc; a
      conic's weight, then 0; zeros for any other kind. A segment starts on
      the vertex the last one ended on, unless it starts a new subpath. A
      line that ends on its subpath's first vertex, without starting there,
      closes it (`Z`).

    Notes
    -----
    Arcs are split into pieces of at most 120 degrees. Equal radii make
    `ARC` pieces: start, the point halfway along, end, the three-point form
    of a circular arc. Unequal radii make `CONIC` pieces: start, control
    (where the tangents meet), end and a weight w, the rational quadratic
    Bezier (S (1-t)^2 + 2 w C t (1-t) + E t^2) / ((1-t)^2 + 2 w t (1-t) +
    t^2). That is exactly the ellipse, and an affine transform of the
    vertices transforms it exactly. Its middle is (S + 2wC + E) / (2 + 2w).

    Accepts the SVG 2 path grammar and three things it doesn't: commas
    anywhere whitespace may be, signed arc radii and rotation, and numbers
    ending in a point ("1."). Malformed data returns everything before the
    first bad token, as SVG renders it: that includes a command whose
    coordinates overflow, from a relative step or a reflected control
    point. Arcs with a zero radius are lines, and so are arcs that can't
    be described in normal doubles within +-1e30, center included. Every
    number and coordinate is within +-1e30, like every trimkit input: a
    number past it ends the path. The output is at most 43 bytes per byte
    of path data.

    Examples
    --------
    >>> import trimkit
    >>> vertices, segments = trimkit.exchange.svg_parse("M 0 0 L 1 1")
    >>> vertices.tolist(), segments["kind"].tolist(), segments["points"].tolist()
    ([[0.0, 0.0], [1.0, 1.0]], [0], [[0, -1, -1, 1]])
    """

def svg_string(vertices: numpy.typing.NDArray[numpy.float64], segments: numpy.typing.NDArray[numpy.void], *, digits: int = 8) -> str:
    """
    Write vertices and segments back as SVG path data, the inverse of `svg_parse`.

    Parameters
    ----------
    vertices : (n, 2) float64
      Points the segments index.
    segments : (m,) SvgSegment
      Segments as `svg_parse` returns them, or built by hand. Only the
      points and `kind_data` a kind uses are read: an arc's center is not,
      as its three points say where its circle is.
    digits : int
      The most significant digits a number is written with, 1 to 17: 8
      keeps a coordinate near 1000 to within 5e-5. Each number is its shortest
      decimal that reads back as the same double, rounded half away from
      zero, so 17 round trips every double exactly.

    Returns
    -------
    path : str
      Absolute path data, independent of locale. Arcs and conics are `A`
      commands of at most 120 degrees: a longer one, built by hand, is
      split. At 17 digits, parsing it gives back every line and Bezier, and
      every segment's start and end, bit for bit, for anything `svg_parse`
      returned; an arc's halfway point and center, and a conic's control and
      weight, within rounding.

    Examples
    --------
    >>> import trimkit
    >>> path = trimkit.exchange.svg_string(*trimkit.exchange.svg_parse("M 0 0 L 1 1 Z"))
    >>> path
    'M0 0 L1 1 Z'
    """
