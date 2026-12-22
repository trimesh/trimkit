// rays.py's field of 64 spinning shapes, in TypeScript: three BVHs, and one
// `intersect` call a frame with the shapes where they are then. The docs page
// draws `render` every frame; run by Node, it traces one frame and says how fast.
// node examples/rays.ts
import { type MeshArrays, RayScene, contour, load } from "@trimesh/trimkit";
import { Matrix4, Vector3 } from "three";

const SIDE = 8;
// each mesh's color: bone, and the tori hot
const [BONE, HOT] = [Uint8Array.of(216, 208, 194), Uint8Array.of(224, 40, 122)];

// a shape about a metre across from its signed distance, by marching cubes
function shape(distance: (p: Vector3) => number): MeshArrays {
  const [N, p] = [32, new Vector3()];
  const at = (i: number) => (i + 0.5) / N - 0.5;
  const sample = (i: number) => -distance(p.set(at(Math.floor(i / N / N)), at(Math.floor(i / N) % N), at(i % N)));
  const field = Float64Array.from({ length: N ** 3 }, (_, i) => sample(i));
  const { vertices, faces } = contour({ field, shape: [N, N, N] }, 0);
  return { vertices: vertices.map(at), faces };
}

const index = Uint32Array.from({ length: SIDE * SIDE }, (_, i) => i % 3);
let shapes: MeshArrays[], scene: RayScene;

/** Load trimkit.wasm, and build a sphere, a torus and a cube into BVHs once: before `render`. */
export async function setup() {
  await load();
  shapes = [
    shape((p) => p.length() - 0.38),
    shape((p) => Math.hypot(Math.hypot(p.x, p.y) - 0.3, p.z) - 0.12),
    shape((p) => Math.max(Math.abs(p.x), Math.abs(p.y), Math.abs(p.z)) - 0.275),
  ];
  scene = new RayScene(shapes);
}

/** One frame at `seconds`, seen from `eye`, as RGBA into `pixels`: how long `intersect` took, and how many rays hit. */
export function render(pixels: Uint8ClampedArray, width: number, height: number, seconds: number, eye: Vector3) {
  // the field: 8 x 8 shapes a metre apart, each turned about its own axis at its own rate
  const matrices = Array.from({ length: SIDE * SIDE }, (_, i) => {
    const axis = new Vector3(Math.sin(i), Math.cos(i), 0.5).normalize();
    const turn = new Matrix4().makeRotationAxis(axis, (0.5 + 0.3 * (i % 5)) * seconds);
    return turn.setPosition((i % SIDE) - 3.5, Math.floor(i / SIDE) - 3.5, 0);
  });
  // a pinhole camera looking at the origin, z up, 40 degrees tall: one ray per pixel
  const forward = eye.clone().negate().normalize();
  const right = new Vector3().crossVectors(forward, new Vector3(0, 0, 1)).normalize();
  const [f, r, u] = [forward, right, new Vector3().crossVectors(right, forward)].map((v) => v.toArray());
  const scale = Math.tan(Math.PI / 9) / height;
  const directions = new Float64Array(3 * width * height);
  for (let p = 0; p < width * height; p++) {
    const [x, y] = [scale * (2 * (p % width) + 1 - width), scale * (height - 2 * Math.floor(p / width) - 1)];
    for (const k of [0, 1, 2]) directions[3 * p + k] = f[k] + x * r[k] + y * u[k];
  }

  const tic = performance.now();
  const hits = scene.intersect(eye.toArray(), directions, { instances: { matrices, index }, maximumHits: 1 });
  const ms = performance.now() - tic;

  // each hit face's normal, turned by its instance, lit from up and to the left
  const light = new Vector3(-1, -1, 2).normalize();
  const [a, b, c] = [new Vector3(), new Vector3(), new Vector3()];
  for (let p = 0; p < width * height; p++) pixels.set([13, 12, 11, 255], 4 * p);
  hits.rays.forEach((ray, k) => {
    const instance = hits.instances[k];
    const { vertices, faces } = shapes[index[instance]];
    [a, b, c].forEach((v, corner) => v.fromArray(vertices, 3 * faces[3 * hits.faces[k] + corner]));
    const normal = b.sub(a).cross(c.sub(a)).transformDirection(matrices[instance]);
    const lit = 0.25 + 0.75 * Math.min(Math.max(normal.dot(light), 0), 1);
    pixels.set(
      (index[instance] === 1 ? HOT : BONE).map((color) => color * lit),
      4 * ray,
    );
  });
  return { ms, hits: hits.rays.length };
}

// run by Node: one frame of 960 x 540 one second in, from where rays.py looks
if (import.meta.main) {
  setup().then(() => {
    const [width, height] = [960, 540];
    const { ms } = render(new Uint8ClampedArray(4 * width * height), width, height, 1, new Vector3(0, -7.5, 6));
    const n = (x: number) => x.toLocaleString("en");
    const [rays, faces] = [width * height, shapes.reduce((sum, s) => sum + s.faces.length / 3, 0)];
    const speed = `${ms.toFixed(1)} ms: ${(rays / ms / 1e3).toFixed(1)} M rays/s`;
    console.log(`${n(rays)} rays against ${index.length} instances of ${n(faces)} faces in ${speed}`);
  });
}
