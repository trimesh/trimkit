// Which of two boxes a query box overlaps, and which box is nearest a point.
// node examples/boxes.ts
import { Boxes, load } from "@trimesh/trimkit";

await load();
// two 2D boxes, each its lowest then its highest corner, built into a tree once
using tree = new Boxes([0, 0, 1, 1, 2, 2, 3, 3], 2);
const overlapping = tree.intersection([0.5, 0.5, 2.5, 2.5]);
// a point is a box with no size
const nearest = tree.nearest([3.5, 3, 3.5, 3]);
console.log(`overlapping [${overlapping.join(", ")}], nearest ${nearest.boxes[0]} at ${nearest.distances[0]}`);
