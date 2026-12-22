// What the TypeScript package adds to trimkit.wasm: three.js's column-major
// matrices sent as the door's rows, any indices as int64, each answer read
// back as TypedArrays, objects freed, and the door's refusals as errors. What
// the door answers is held to the Python package by check/wasm/test_wasm.py.
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  Boxes,
  CollisionScene,
  RayScene,
  TrimkitError,
  contour,
  exchange,
  load,
  triangulate,
  version,
} from "@trimesh/trimkit";

await load();

const tetrahedron = { vertices: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1], faces: [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3] };
// a translation, column-major as three.js's Matrix4.elements holds it
const moved = (x: number) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1];

test("the version is the module's", () => {
  assert.match(version(), /^\d+\.\d+\.\d+/);
});

test("an instance is placed by a column-major matrix, flat or as three.js's", () => {
  using scene = new RayScene([tetrahedron]);
  for (const matrices of [moved(5), [{ elements: moved(5) }]]) {
    const hits = scene.intersect([5.2, 0.2, 2], [0, 0, -1], { instances: { matrices, index: [0] } });
    assert.deepEqual(hits.rays, Uint32Array.of(0, 0));
    assert.ok(Math.abs(hits.distances[0] - 1.4) < 1e-12 && Math.abs(hits.distances[1] - 2) < 1e-12);
  }
  const bounds = scene.boxes({ matrices: moved(5), index: Uint32Array.of(0) }).bounds();
  assert.deepEqual(bounds, Float64Array.of(5, 0, 0, 6, 1, 1));
});

test("a refusal is an error with Python's reason", () => {
  for (const faces of [[0, 1, 4], Int32Array.of(0, 1, -1)])
    assert.throws(
      () => new RayScene([{ vertices: tetrahedron.vertices, faces }]),
      (error: TrimkitError) => {
        assert.equal(error.kind, "InvalidArgument");
        return /out of range/.test(error.message);
      },
    );
  assert.throws(() => new RayScene([{ vertices: tetrahedron.vertices, faces: [0, 1, 2.5] }]), /2.5 is not an index/);
});

test("an object is freed at the end of its block, and refuses calls after", () => {
  let kept: Boxes;
  {
    using boxes = new Boxes([0, 0, 0, 1, 1, 1]);
    assert.equal(boxes.length, 1);
    kept = boxes;
  }
  assert.throws(() => kept.length, /dropped/);
  kept.drop();
});

test("boxes come back as given, and the nearest of each query", () => {
  const given = [0, 0, 1, 1, 2, 2, 3, 3];
  using boxes = new Boxes(given, 2);
  assert.deepEqual(boxes.boxes(), Float64Array.from(given));
  assert.deepEqual(boxes.intersectionMany(given), Uint32Array.of(0, 0, 1, 1));
  const { hits, distances } = boxes.nearestMany([3.5, 3, 3.5, 3], 2);
  assert.deepEqual(hits, Uint32Array.of(0, 1, 0, 0));
  assert.equal(distances[0], 0.5);
});

test("a convex pair touches, and where", () => {
  using scene = new CollisionScene([tetrahedron], { convex: true });
  const instances = { matrices: [...moved(0), ...moved(0.5)], index: [0, 0] };
  const found = scene.collides({ instances, returnDistance: true });
  assert.deepEqual(found.pairs, Uint32Array.of(0, 1));
  assert.deepEqual(found.faces, Int32Array.of(-1, -1));
  assert.ok(found.distances![0] < 0);
  assert.equal(scene.collides({ instances: { ...instances, matrices: [...moved(0), ...moved(2)] } }).pairs.length, 0);
});

test("a polygon and a voxel are surfaces", () => {
  const { vertices, faces } = triangulate([0, 0, 4, 0, 4, 4, 0, 4], [[1, 1, 1, 3, 3, 3, 3, 1]], { engine: 1 });
  assert.equal(vertices.length, 16);
  assert.equal(faces.length % 3, 0);
  const surface = contour({ occupancy: [true], shape: [1, 1, 1] });
  assert.deepEqual(contour({ rows: [0, 0, 0] }).faces, surface.faces);
});

test("draco, meshopt and SVG give back what they were given", () => {
  const positions = Float32Array.from(tetrahedron.vertices);
  const attributes = [{ kind: exchange.DracoKind.POSITION, values: positions, width: 3 }];
  const decoded = exchange.dracoDecode(exchange.dracoEncode(tetrahedron.faces, attributes, { quantizationBits: 0 }));
  assert.deepEqual(decoded.faces, Uint32Array.from(tetrahedron.faces));
  assert.deepEqual(decoded.attributes[0].values, positions);
  const view = Uint8Array.from({ length: 64 }, (_, i) => i);
  const packed = exchange.meshoptEncode(view, 8, exchange.MeshoptMode.ATTRIBUTES);
  assert.deepEqual(exchange.meshoptDecode(packed, 8, 8, exchange.MeshoptMode.ATTRIBUTES), view);
  const path = exchange.svgParse("M 0 0 L 1 0 Q 2 0 2 1");
  assert.deepEqual(path.points, Int32Array.of(0, -1, -1, 1, 1, 2, -1, 3));
  assert.deepEqual(exchange.svgParse(exchange.svgString(path, 17)), path);
});
