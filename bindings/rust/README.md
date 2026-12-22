# trimkit

Rust bindings to [trimkit](https://github.com/trimesh/trimkit): rays and boxes
(tinybvh), collisions and distances (coal), convex decomposition (V-HACD),
simplification and glTF compression (meshoptimizer, draco), UV atlases
(xatlas), polygon triangulation (earcut, CDT), marching cubes and SVG path
data. The C++ is compiled into the crate, and runs on every core.

```rust
use trimkit::Boxes;
use trimkit::nalgebra::Point2;

let tree = Boxes::new(&[
    [Point2::new(0.0, 0.0), Point2::new(1.0, 1.0)],
    [Point2::new(2.0, 2.0), Point2::new(3.0, 3.0)],
])?;
assert_eq!(tree.intersection(&[Point2::new(0.5, 0.5), Point2::new(2.5, 2.5)])?, [0, 1]);
# Ok::<(), trimkit::Error>(())
```

Points and vectors are nalgebra's, re-exported as `trimkit::nalgebra`, faces
are `[usize; 3]`, and every function is the Python package's of the same name.
Answers are plain `Vec`s, of structs where a row has several fields, such as
`RayHit` and `CollisionContact`.

Building needs clang 19 to 22, or Xcode's clang 16 to 17: name another in `CXX`
and `CC`. A call runs some of its work on the calling thread, so the deepest
(`decompose`, `parametrize`) want a stack of 2 MiB, which the main thread and
`std::thread`'s default have.

The crate is MIT licensed, and compiles in code under the licenses in its
`licenses/` directory, all permissive; Eigen's MPL-2.0 files are unmodified.
