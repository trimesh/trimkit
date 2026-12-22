# @trimesh/trimkit

[trimkit](https://github.com/trimesh/trimkit) as one WebAssembly module, for
browsers, bundlers and Node: rays and boxes (tinybvh), collisions and
distances (coal), convex decomposition (V-HACD), simplification and glTF
compression (meshoptimizer, draco), UV atlases (xatlas), polygon triangulation
(earcut, CDT), marching cubes and SVG path data.

```ts
import { Boxes, load } from "@trimesh/trimkit";

await load();
using tree = new Boxes([0, 0, 1, 1, 2, 2, 3, 3], 2);
tree.intersection([0.5, 0.5, 2.5, 2.5]); // Uint32Array [0, 1]
```

Every name is the Python package's, in camelCase. Arrays are flat, as three.js
holds them: coordinates as any array of numbers, such as a
`BufferAttribute.array`, indices as any array of integers, such as a
`BufferGeometry.index.array`, and matrices column-major, as `Matrix4.elements`
is, or as `Matrix4`s. Answers are `Float64Array`s, and `Uint32Array`s of
indices, or `Int32Array`s where -1 means none.

`load()` finds `trimkit.wasm` beside the package's own files, which bundlers
copy by its `new URL(..., import.meta.url)`; give it the module's URL or bytes
to load it from elsewhere. It needs WebAssembly exception handling: Chrome 137,
Firefox 131, Safari 18.4, or Node 24 and later. Scenes and trees hold memory in
the module until dropped: `using` drops them at the end of a block, `drop()`
at once, and otherwise they go when collected.

The package is MIT licensed, and compiles in code under the licenses in its
`licenses/` directory, all permissive; Eigen's MPL-2.0 files are unmodified.
