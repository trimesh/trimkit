# trimkit

`trimkit` is an experimental packaging effort to make a single MIT-compatible package bundling a subset of stable, lightweight C/C++ [trimesh](https://github.com/mikedh/trimesh) dependencies. This is *not* a mesh library: it is a single "kit" for functional questions a mesh library might ask. It provides bindings to mature, stable implementations of iterative algorithms that are not vectorizable and untenably slow in Python, like quadric edge collapse, collisions, marching cubes, and ray checks.

The Rust interface is `nalgebra` based, here's an example:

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

`trimkit` offers lowest common denominator interfaces to [coal](https://github.com/coal-library/coal) for collision detection, [tinybvh](https://github.com/jbikker/tinybvh) for ray checks and AABB queries, [earcut.hpp](https://github.com/mapbox/earcut.hpp) for polygon tessellation, [VHACD](https://github.com/kmammou/v-hacd) for convex decomposition, [meshoptimizer](https://github.com/zeux/meshoptimizer) for mesh simplification, [xatlas](https://github.com/jpcy/xatlas) for UV atlases, [draco](https://github.com/google/draco) for buffer compression, and a hand rolled SVG path string to buffer parser.
