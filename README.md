# trimkit
 
`trimkit` is an experimental packaging effort to make a single MIT-compatible `abi3` package bundling a subset of stable, lightweight C/C++ [trimesh](https://github.com/mikedh/trimesh) dependencies. This is *not* a mesh library: it is a single "kit" for functional questions a mesh library might ask. It provides bindings to mature, stable implementations of iterative algorithms that are not vectorizable and untenably slow in Python, like quadric edge collapse, collisions, marching cubes, and ray checks. Hopefully it is easier to maintain and lock down than the previous one-Python-package-per-project, and it saves 100MiB+ for every `trimesh[easy,recommend]` install. Install with:

```
pip install trimkit
```

It's small (~2MB wheels!), fast, and has simple and strict `numpy`-only interfaces for users who know exactly what they want. The idea is that `f(numpy) -> numpy` interfaces to well proven and mostly unchanging C/C++ implementations are likely to age better than other options. It isn't `trimesh` specific in any way, and the only dependency is `numpy`. Meshes are accepted as `numpy` arrays of `(n, 3) float64` vertices and `(m, 3) int64` faces.


### Motivation

There have been many bindings to mostly the same underlying implementations of polygon tessellation ([a](https://pypi.org/project/triangle/) [b](https://pypi.org/project/mapbox-earcut/) [c](https://pypi.org/project/earcutx/)), embree ([a](https://github.com/scopatz/pyembree) [b](https://pypi.org/project/pyembree/) [c](https://pypi.org/project/embreex/) [d](https://pypi.org/project/embree/) [e](https://pypi.org/project/raybender/)), FCL ([a](https://pypi.org/project/python-fcl) [b](https://pypi.org/project/fclx/) [c](https://github.com/jf---/python-fcl) [d](https://github.com/benureau/python-fcl)), quadric edge collapse ([a](https://pypi.org/project/open3d/) [b](https://pypi.org/project/fast-simplification/)), VHACD ([a](https://pypi.org/project/pyVHACD/) [b](https://pypi.org/project/vhacdx/)), and draco ([a](https://pypi.org/project/pydracogltf/) [b](https://pypi.org/project/DracoPy/) [c](https://pypi.org/project/dracox/)) over the years. It would be nice to stop having to rotate when a binding stops releasing and there's a new Python to support.

The regularly scheduled GitHub Actions compromise and overall threat environment has made the zoo less attractive to maintain. With half a dozen packages there's half-a-dozen places we might have not pinned something; this is an attempt to lint, fuzz, and lock down in one place.

Most of the Python packaging ecosystem churn has finally stabilized into `cibuildwheel`, `nanobind`, and `abi3`. The geometry implementations used here are also mostly stable, and `trimesh` currently calls one or more package options that bind them to Python. `trimkit` offers lowest common denominator interfaces to [coal](https://github.com/coal-library/coal) for collision detection, [tinybvh](https://github.com/jbikker/tinybvh) for ray checks and AABB queries, [earcut.hpp](https://github.com/mapbox/earcut.hpp) for polygon tessellation, [VHACD](https://github.com/kmammou/v-hacd) for convex decomposition, [meshoptimizer](https://github.com/zeux/meshoptimizer) for mesh simplification, [xatlas](https://github.com/jpcy/xatlas) for UV atlases, [draco](https://github.com/google/draco) for buffer compression, and a hand rolled SVG path string to buffer parser.

Implementations that are new to the trimesh dependency tree are `tinybvh`, `coal`, `meshoptimizer`, the SVG path string parser, and the marching cubes implementation. `tinybvh` is the biggest change, and was picked because it looks well written, benchmarks look good, packaging embree has been a continuous source of pain, and it also provides an `rtree` alternative that benchmarks about 10x faster on `numpy` arrays. `coal` is an actively maintained fork of the flexible collision library (currently used by trimesh as `python-fcl`), that has more accurate convex distances. `meshoptimizer` is well-regarded, small, and easier to package than `open3d` or `fast-simplification`.

### Example


```python
import trimkit
import numpy as np

# a tetrahedron
vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)

# place 2 tetrahedrons
instance_matrices = np.tile(np.eye(4), (2, 1, 1))
# translate the second one 0.5 units from the origin
instance_matrices[1, 0, 3] = 0.5
# the instance will be 2 copies of mesh `0`
instance_index = np.zeros(2, dtype=np.int64)

# the constructor takes numpy arrays
rays = trimkit.RayScene([(vertices, faces)])

# ray queries also take numpy arrays
origin, direction = np.array([-1.0, 0.2, 0.2]), np.array([1.0, 0.0, 0.0])
# the scene instancing is per-query
ray, instance, face, distance = rays.intersect(
     origin, direction, instance_matrices, instance_index)

# the same constructor arguments work for collisions!
# convex can be per-mesh or every mesh
# if you're using trimesh you probably want this as:
# [m.is_convex for m in meshes]
# if you say it is, but it isn't, it won't break, just the
# returned queries will be wrong 
solids = trimkit.CollisionScene([(vertices, faces)], convex=True)
# which pairs touch, and with `return_distance` where: faces, distances, points, normals
touching = solids.collides(instance_matrices, instance_index).pairs
contacts = solids.collides(instance_matrices, instance_index, return_distance=True)
# every pair's signed distance, witness points, normal and closest faces
measured = solids.distances(instance_matrices, instance_index)
distances, points, normals = measured.distances, measured.points, measured.normals
```

### Packaging

This is a bundle of nice carefully picked upstream libraries, packaged into a simple unified numpy interface. It currently includes:

<!-- packaging:start -->
<!-- generated by `uv run scripts generate` from trimkit.toml: don't edit -->

| part | upstream | license |
|---|---|---|
| `bvh` | [jbikker/tinybvh](https://github.com/jbikker/tinybvh/tree/c9be3103cc9693b456b0a0353927c11cac7d710f), [KhronosGroup/Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers/tree/b26454f3ccd67e704117a39295fa13935fd3804c) | MIT, Apache-2.0 OR MIT |
| `triangulate` | [mapbox/earcut.hpp](https://github.com/mapbox/earcut.hpp/tree/2fbafada15dbe5350c606426e17111b91a964e55), [artem-ogre/CDT](https://github.com/artem-ogre/CDT/tree/d66c2024ea3d7f06dca22bcbea93a8d5211ef5fb) | ISC, MPL-2.0 |
| `vhacd` | [kmammou/v-hacd](https://github.com/kmammou/v-hacd/tree/f900e42361491f525262d4825e758845e4969897) | BSD-3-Clause |
| `xatlas` | [jpcy/xatlas](https://github.com/jpcy/xatlas/tree/f700c7790aaa030e794b52ba7791a05c085faf0c) | MIT |
| `draco` | [google/draco](https://github.com/google/draco/tree/d6c1acf366a9c8745e6f1e96d94c2ddcad279e21) | Apache-2.0 |
| `svg` | [fastfloat/fast_float](https://github.com/fastfloat/fast_float/tree/8ec59686a1430867ba609c2777ca15143dd81003), [jk-jeon/dragonbox](https://github.com/jk-jeon/dragonbox/tree/beeeef91cf6fef89a4d4ba5e95d47ca64ccb3a44) | MIT OR Apache-2.0 OR BSL-1.0, Apache-2.0 WITH LLVM-exception OR BSL-1.0 |
| `meshoptimizer` | [zeux/meshoptimizer](https://github.com/zeux/meshoptimizer/tree/67a14bf4845963b35b67f857234ab3baf62260d9) | MIT |
| `sandbox` | [WebAssembly/wabt](https://github.com/WebAssembly/wabt/tree/ff0ef7e0009402740c805a9744c09b05be063e48), [simd-everywhere/simde](https://github.com/simd-everywhere/simde/tree/71fd833d9666141edcd1d3c109a80e228303d8d7) | Apache-2.0, MIT |
| `collision` | [coal-library/coal](https://github.com/coal-library/coal/tree/83cdaa6addd580c11dadd2299476e6f08aece2f4), [libeigen/eigen](https://gitlab.com/libeigen/eigen/-/tree/f6db5ea201198eb747bd9e34f7a3d8dfc4da308e) | BSD-3-Clause, MPL-2.0 |
| `allocator`, `contour` | none: ours | MIT |
| every part | [wjakob/nanobind](https://github.com/wjakob/nanobind/tree/68480a9e6883bb1bf65e1925423321e2a89d07f9), [Tessil/robin-map](https://github.com/Tessil/robin-map/tree/4ec1bf19c6a96125ea22062f38c2cf5b958e448e) | BSD-3-Clause, MIT |
<!-- packaging:end -->

`trimkit` uses a Python script to construct a `ninja` build file from a declarative `TOML` index, then builds with `clang` and `lld`. `ninja` and `clang` are really nice and this lets us not use `cmake`. This runs `clang` with profile-guided-optimization and tries to get everything it can out of performance and bundle size.

This builds `abi3` wheels on `python >= 312`, for Windows, Mac, and Linux. Linux has 4 (`glibc`/`MUSL`,`x86_64`/`aarch64`),  Mac has 2 (`x86_64`/`arm`), and Windows has 3 (`x86_64`/`arm`/`x86`), or 9 wheels per release. It also releases an `sdist` that is tested on free-threaded builds, and will release `abi3t` wheels when `nanobind` supports it cleanly. As a policy there will never be per-Python releases; this is an `abi3` packaging effort.


### API Design Choices

This does not and will never load meshes, parse XML, or support anything that isn't a tight data operation. For example: this parses SVG path strings into numpy arrays fast; it does not parse the XML holding the path strings. It sits below `trimesh` or similar libraries in the Python ecosystem.

- Functions take numpy arrays, don't play precision games, and are biased toward uniformity: everything comes in and goes out as `float64` or `int64`.
- Generic names: functions (outside `trimkit.exchange`) are intended to be doors to the question class, not implementation specific. For example VHACD is the convex decomposition algorithm, but the function is called `decompose`. And if someone vibes the perfect header-only convex decomposition algorithm, we would add an `engine: None | DecomposeAlgorithm = None` argument.
- Honest about work in constructors: why not merge `CollisionScene` and `RayScene`? Well they both have expensive acceleration structures, are different under the hood, and are different classes of question.
- Scene instancing is per-query, NOT saved in scene state. Rather than the usual stateful "scene.set_instances", queries are `CollisionScene.distances(instance_matrices, instance_index)`. The caller passes instances on every query; the scene holds only the per-mesh acceleration structures.

## AI Preferences

- The build system, lints, packaging, hardening, optimizing: AI go wild. Generally try to make it faster, smaller, more tested, cleaner.
- API: never expand without permission.
- Geometry: these algorithms were mostly written by domain experts and have been run by millions of users. The standard of proof is extremely high for any change. Start with multiple failing tests, an absolutely solid root cause, a THIN fix that doesn't require new subsystems, and is justified from multiple angles and multiple cases, including performance data. And present the case coherently to a user: do not make changes to this without an explicit go-ahead, with success criteria established before implementing including failing tests; and a plan on how the change is going to be 50 lines or less to hot geometry code. 

Basically: `nanobind` and the underlying geometry header should be doing 99% of the work. The main exceptions to this are these vibed out pieces of core logic:
- `parallel.hpp`
  - This provides a multicore `map`. In rust `rayon::par_iter.map` is incredible. But this project is a C/C++ binding, and I couldn't find a thin "multiplatform rayon but for C++". This is the piece that is both most suspicious from a system design perspective, but also the most important for performance. Claude produced a TLA+ spec for this, and is checking against it. But if you were going to deep review one thing it should be the header, the TLA+ specification, and the hardness of the asserts in the GenMC and scheduler tests. 
- `svgpath.hpp`
  - This is very easy to do in a C++ loop, and extremely slow in Python. The SVG path string is the lowest-common-denominator of 2D curve representation, and this parses it to and from three flat numpy arrays: vertices, a kind per segment, and their vertex indices.
- `contour.hpp`
  - Marching cubes is a simple algorithm, `scikit-image` is great but it's quite heavy and was used in trimesh ONLY for marching cubes. Also this way we can support sparse, run-length, and dense voxels with one function signature, reducing call complexity from Python. Basically voxels in Python can be pure `numpy`: `(n, 3) int` for sparse voxels, `(n, 4) int` for sparse voxel runs (the last column is the run length along the Z column), and full `(n, m, p) bool` dense voxel matrices. 
- the tinybvh vulkan ray query
  - This adds a `use_gpu: bool` argument to rays. I did it because `tinybvh` is still doing most of the work, and because GPU rays are so much faster. On my machine the check is 150x faster, but readback/overhead brings it to only a 2x win. But the future is GPU and this can probably be improved, with the same API, and gives a nice Vulkan-only foundation. A lot of the slowness is because I insisted on float64 rays. Trimesh has had years and years of "the ray check was wrong" issues, which are pretty much all "float32 has a ULP of around 1e-7 for normalized coordinates which really isn't that small in the scheme of things." This pipeline does an f32 pass with an f64 refine which is only a 20% performance hit over pure f32. And the tests insist on bit-identical results to the CPU path.


## // Claude Slop

Everything below this line is LLM output.

## Benchmarks

<!-- bench:start -->
<!-- generated by `uv run check/bench/benchmarks.py --write`: don't edit -->

trimkit is at least 10% faster at 10 of these 12 tasks than the package it replaces, by up to 320x. Measured on 2026-12-29, on an Intel Core i9-14900K with 32 threads. Both sides got the same input, and each time is the middle one of 5 separate runs.

| task | `trimkit.` | compared with | input | theirs, ms | trimkit, ms | speedup |
|---|---|---|---|---|---|---|
| find the nearest box | `Boxes.nearest` | `rtree` | 100k boxes, 20k points | 388 | 1.2 | 320x |
| read an SVG path | `exchange.svg_parse` | `svg.path` | 60k commands | 235 | 3.6 | 65x |
| voxels to a surface | `contour` | `scikit-image` | a ball of 14M voxels | 257 | 5.8 | 44x |
| find overlapping boxes | `Boxes` | `rtree` | build 100k boxes, query 20k | 479 | 50.1 | 9.6x |
| find colliding pairs | `CollisionScene.collides` | `python-fcl` | 200 spheres, 309 pairs touching | 2.2 | 0.41 | 5.4x |
| find what each ray hits | `RayScene.intersect` | `embreex` | 1M rays, 82k faces | 206 | 55.9 | 3.7x |
| simplify a mesh | `simplify` | `fast-simplification` | 82k faces to 8k | 27.8 | 9.9 | 2.8x |
| compress a mesh with draco | `exchange.draco_encode` | `DracoPy` | 82k faces | 10.5 | 6.0 | 1.8x |
| split into convex hulls | `decompose` | `vhacdx` | a torus | 1,019 | 841 | 1.2x |
| make a UV atlas | `parametrize` | `xatlas` | 5k faces | 219 | 188 | 1.2x |
| triangulate a polygon | `triangulate` | `mapbox-earcut` | 200k vertices | 2,146 | 2,118 | 1.0x |
| decompress a draco mesh | `exchange.draco_decode` | `DracoPy` | 82k faces | 3.0 | 4.8 | 0.6x |

MuJoCo 4.2.0 is a robot simulator with its own fast collision code. This is the time to check three robots against themselves, with each link as its convex hull (the shape with its dents filled in). Both get many poses at once and may use every core, and MuJoCo is called from C. trimkit is at least 10% faster at all 6 queries, by up to 2.7x:

| robot | query | pairs of links | MuJoCo, µs a pose | trimkit, µs a pose | speedup |
|---|---|---|---|---|---|
| panda | `CollisionScene.collides` | 42 | 0.37 | 0.14 | 2.7x |
| panda | `CollisionScene.distances` | 42 | 2.1 | 1.7 | 1.2x |
| g1 | `CollisionScene.collides` | 438 | 4.8 | 1.8 | 2.6x |
| g1 | `CollisionScene.distances` | 438 | 30.0 | 23.7 | 1.3x |
| talos | `CollisionScene.collides` | 1,242 | 4.7 | 2.9 | 1.6x |
| talos | `CollisionScene.distances` | 1,242 | 47.5 | 43.1 | 1.1x |

Rays can also run on a graphics card (GPU). Sending rays to the card takes longer than tracing them, so the card only wins on big batches. This is the time to find the nearest hit of each ray, on an NVIDIA GeForce RTX 5070, in a real machine part of 377k faces:

| rays | CPU, ms | GPU, ms | speedup |
|---|---|---|---|
| 10,000 | 0.21 | 0.48 | 0.4x |
| 99,856 | 1.3 | 0.84 | 1.6x |
| 1,000,000 | 11.9 | 4.5 | 2.7x |
| 4,000,000 | 53.7 | 19.4 | 2.8x |

Checking all 2,556 pairs of the 72 parts in that same model for collisions takes 0.28 ms.

trimkit also takes less disk space than the packages it replaces:

| install | without trimkit, MiB | with trimkit, MiB | saved, MiB |
|---|---|---|---|
| `trimesh[easy]` | 323 | 278 | 45 |
| `trimesh[easy,recommend]` | 580 | 457 | 123 |
<!-- bench:end -->

The draco, `decompose`, `parametrize` and `triangulate` rows run the same C++ library on both sides. How we sped up collisions by studying MuJoCo, a robot simulator, is in [these notes](check/bench/collision/mujoco.coal.notes.md).

To repeat all of this on your own checkout, run the two commands at the top of `check/bench/benchmarks.py`. They build the wheel, then measure it.

<!-- api:start -->
<!-- generated by `uv run scripts generate` from the docstrings: don't edit -->

## API

| `trimkit.` | what it is |
|---|---|
| `RayScene` | Meshes, each built once into a double precision BVH, and the only thing rays are cast against.<br>`scene = trimkit.RayScene([(vertices, faces)])` |
| `RayScene.boxes` | The box each instance is culled by, as a query with these instances places it: what the scene thinks it holds.<br>`boxes = trimkit.RayScene([(vertices, faces)]).boxes()` |
| `RayScene.intersect` | Where each ray crosses the scene's surface, nearest first, from either side.<br>`rays, instances, faces, distances = scene.intersect(origins, directions)` |
| `RayScene.intersect_any` | Whether each ray hits anything, stopping at the first triangle found.<br>`hits = scene.intersect_any(origins, directions)` |
| `Boxes` | Axis-aligned boxes built into a BVH for overlap and nearest queries: a static, numpy-native replacement for a bulk-loaded R-tree.<br>`tree = trimkit.Boxes(np.array([[[0.0, 0.0], [1.0, 1.0]], [[2.0, 2.0], [3.0, 3.0]]]))` |
| `Boxes.boxes` | Every box's two corners, with exactly the values given.<br>`boxes = tree.boxes()` |
| `Boxes.intersection` | Every box overlapping one query box or each of many, touching included.<br>`hits = tree.intersection(np.array([0.5, 0.5, 2.5, 2.5]))` |
| `Boxes.nearest` | The nearest boxes to one query box or each of many, nearest first.<br>`hits, distances = tree.nearest(np.array([4.0, 3.0, 4.0, 3.0]), maximum_hits=2)` |
| `triangulate` | Triangulate a polygon with holes.<br>`vertices, faces = trimkit.triangulate(exterior)` |
| `decompose` | Decompose a closed triangle mesh into approximately convex hulls.<br>`hulls = trimkit.decompose(vertices, faces, maximum_hulls=1)` |
| `parametrize` | Cut a mesh into charts and pack them into a UV atlas.<br>`vertex_sources, faces, uv = trimkit.parametrize(vertices, faces)` |
| `simplify` | Collapse edges by quadric error until at most `face_count` faces remain.<br>`vertices, faces, vertex_sources = trimkit.simplify(vertices, faces, 4)` |
| `CollisionResult` | What a collision or distance query found: one row per pair of instances, or per contact of a pair, as `CollisionScene.collides` and `CollisionScene.distances` return it.<br>`result = trimkit.CollisionResult(np.array([[0, 1]], dtype=np.int64))` |
| `CollisionScene` | Meshes to place and query against each other. A scene never changes: each query names its own instances, so threads may share one.<br>`scene = trimkit.CollisionScene([(vertices, faces)], convex=True)` |
| `CollisionScene.boxes` | The box each instance is culled by, as a query with these instances places it: what the scene thinks it holds.<br>`boxes = scene.boxes()` |
| `CollisionScene.collides` | The pairs of instances that touch, and optionally where.<br>`result = scene.collides(placed, np.zeros(2, dtype=np.int64))` |
| `CollisionScene.distances` | The distance between each pair of instances, and where it is.<br>`result = scene.distances(placed, np.zeros(2, dtype=np.int64))` |
| `contour` | The closed surface of a set of voxels, as rows or as a volume.<br>`vertices, faces, vertex_sources = trimkit.contour(runs)` |
| `exchange.draco_encode` | Compress a glTF triangle primitive, keeping vertex order.<br>`buffer = trimkit.exchange.draco_encode(faces, [vertices.astype(np.float32)], kinds)` |
| `exchange.draco_decode` | Decompress glTF draco buffers, every one at once.<br>`meshes = trimkit.exchange.draco_decode([buffer])` |
| `exchange.meshopt_decode` | Decompress glTF meshopt bufferViews, every one at once.<br>`views = trimkit.exchange.meshopt_decode([buffer], layouts)` |
| `exchange.meshopt_encode` | Compress glTF bufferViews with meshopt, every one at once.<br>`buffers = trimkit.exchange.meshopt_encode([indices], np.array([mode], dtype=np.int64))` |
| `exchange.svg_parse` | Parse SVG path data into vertices and one record per segment.<br>`vertices, segments = trimkit.exchange.svg_parse("M 0 0 L 1 1")` |
| `exchange.svg_string` | Write vertices and segments back as SVG path data, the inverse of `svg_parse`.<br>`path = trimkit.exchange.svg_string(*trimkit.exchange.svg_parse("M 0 0 L 1 1 Z"))` |
<!-- api:end -->

A scene or `Boxes` builds a BVH once: a tree of boxes that lets a query skip most of a mesh. The [reference](https://trimesh.github.io/trimkit/api/) lists every argument, option and result field, and so does Python's `help(trimkit.RayScene.intersect)`.

What happens to an array depends on its type:

| you pass | what happens |
|---|---|
| the documented type, in one unbroken block of memory | used without a copy, except indices and a scene's meshes |
| the documented type, stored any other way | copied once |
| a list, or 32-bit numbers | converted once, with a `UserWarning` |
| a type that would lose values | `TypeError` |
| a bad value, such as NaN or a number past 1e30 | `ValueError` |

Results are always new arrays. If you name the rows, such as the pairs for `distances`, you get one answer for each. Otherwise you get one row for each thing found.

A scene never changes once built, so threads can share it. Every function lets other Python threads run while it works.

Scenes can be pickled, which is how Python saves an object or sends it to another process. A pickle holds only what you gave the constructor, so loading it builds the tree again.

### Rust, TypeScript and WebAssembly

The same C++ is a Rust crate, an npm package, and a WebAssembly file that runs without Python. Names match Python's, in camelCase in TypeScript.

For Rust, run `cargo add trimkit`. Building it needs clang 19 to 22, or Xcode's clang on macOS. [`examples/boxes.rs`](examples/boxes.rs):

```rust
use trimkit::Boxes;
use trimkit::nalgebra::Point2;

fn main() -> trimkit::Result<()> {
    // two 2D boxes, each its lowest then its highest corner, built into a tree once
    let tree =
        Boxes::new(&[[Point2::new(0.0, 0.0), Point2::new(1.0, 1.0)], [Point2::new(2.0, 2.0), Point2::new(3.0, 3.0)]])?;
    let overlapping = tree.intersection(&[Point2::new(0.5, 0.5), Point2::new(2.5, 2.5)])?;
    // a point is a box with no size
    let point = Point2::new(3.5, 3.0);
    let nearest = tree.nearest(&[point, point], 1)?;
    println!("overlapping {overlapping:?}, nearest {} at {}", nearest[0].index, nearest[0].distance);
    Ok(())
}
```

For TypeScript, in a browser or Node, run `npm install @trimesh/trimkit`. [`examples/boxes.ts`](examples/boxes.ts):

```ts
import { Boxes, load } from "@trimesh/trimkit";

await load();
// two 2D boxes, each its lowest then its highest corner, built into a tree once
using tree = new Boxes([0, 0, 1, 1, 2, 2, 3, 3], 2);
const overlapping = tree.intersection([0.5, 0.5, 2.5, 2.5]);
// a point is a box with no size
const nearest = tree.nearest([3.5, 3, 3.5, 3]);
console.log(`overlapping [${overlapping.join(", ")}], nearest ${nearest.boxes[0]} at ${nearest.distances[0]}`);
```

| | Python | Rust | TypeScript and `trimkit.wasm` |
|---|---|---|---|
| arrays | numpy | `nalgebra` points and matrices, `[usize; 3]` faces | flat arrays, as three.js keeps them |
| cores used | all | all | one |
| `use_gpu=True` | yes | no | no |
| compression calls take | a list of buffers | one buffer | one buffer |
| freeing a scene | automatic | automatic | `using` or `drop()` |

On one core, `trimkit.wasm` took 1.0 to 1.4 times as long as Python at four tasks on 2026-12-01, and 2.8 times as long to build a `RayScene`. It needs Chrome 137, Firefox 131, Safari 18.4, Node 24, or anything newer. To call it from another language, follow the comment at the top of [`src/door.cpp`](src/door.cpp).

### How it works

GPU rays: `RayScene(meshes, use_gpu=True)` uses Vulkan, a standard way to run code on a graphics card. The card must support 64-bit floats, which Apple's generally don't. If there is no usable card, you get one warning and the CPU does the work. Answers are the same bytes either way, and [`check/verify/gpu.md`](check/verify/gpu.md) explains why.

The draco sandbox: draco is Google's mesh compression library, and its decoder has a long history of memory bugs. A bad file could use one to take over the program that opens it. So trimkit compiles draco to WebAssembly and then back to C, which can only touch its own block of memory. A file that crashes draco raises `RuntimeError`, and Python keeps running. [`src/sandbox/sandbox.cpp`](src/sandbox/sandbox.cpp) has the details.

The thread pool: big jobs are split across all the cores the process may use. Small ones stay on one thread, because waking another costs more than it saves. We wrote the pool so the wheel needs no threading library, and so it still works after `fork`, the way Python's `multiprocessing` can copy a running process. [`src/parallel.hpp`](src/parallel.hpp) explains how it works and how it is checked.

### Building and development

If there is no wheel for your machine, `pip` builds from source. That needs clang 19 or newer and the lld linker. To work on trimkit you need only Docker and uv, since builds run in a container:

```
uv run scripts lint        # fast checks, nothing compiled
uv run scripts test        # build and run the tests
uv run scripts fuzz        # feed random inputs to every function, looking for crashes
uv run scripts bench       # time the thread pool
uv run scripts generate    # update the type stubs and the tables in this file
uv run scripts update      # move every dependency to a newer version
uv run scripts check       # everything: run this before a push
```

On GitHub, each push to main is linted, built and tested, then published if its version is new. Fuzzing and the other slow checks run once a week. A test on a big-endian machine, which stores numbers in the opposite byte order, runs once a month.

The source of every C++ library is copied into `vendor/`, so a build downloads none of them. [`trimkit.toml`](trimkit.toml) records the exact commit and a fingerprint of each. Our changes to them are marked in the code and saved in `vendor/patches/`, each with its reason. `check` fails if any of this doesn't match. Python tools are locked by hash, and a new release must be a week old before we use it.

### Licensing

trimkit is MIT, and most libraries in it have licenses as loose. Eigen and CDT use MPL-2.0, which asks only that changes to their own files be shared, and we make none. The wheel includes every license and a list of what is inside it.
