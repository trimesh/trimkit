// Which of two boxes a query box overlaps, and which box is nearest a point.
// cargo run --example boxes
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
