// The rays demo: examples/rays.py's field of 64 spinning shapes, traced in this page on trimkit.wasm. Each
// mesh's BVH is built once; every frame is one `intersect` call with the shapes where they are now.
// #region boilerplate: imports, and the field and camera as examples/rays.py makes them
import { Matrix4, Vector3 } from "three";
import { RayScene, Trimkit } from "../../trimkit.ts";

export interface Stats {
  ms: number;
  rays: number;
  hits: number;
}
const SIDE = 8,
  WIDTH = 640,
  HEIGHT = 360;
// every shape's transform at `seconds` (row-major) and which mesh it places: rays.py's `field`
function field(seconds: number) {
  const matrices = new Float64Array(16 * SIDE * SIDE),
    index = BigInt64Array.from({ length: SIDE * SIDE }, (_, i) => BigInt(i % 3));
  for (let i = 0; i < SIDE * SIDE; i++) {
    const axis = new Vector3(Math.sin(i), Math.cos(i), 0.5).normalize();
    const turn = new Matrix4().makeRotationAxis(axis, (0.5 + 0.3 * (i % 5)) * seconds);
    turn.setPosition((i % SIDE) - (SIDE - 1) / 2, Math.floor(i / SIDE) - (SIDE - 1) / 2, 0);
    matrices.set(turn.transpose().elements, 16 * i);
  }
  return { matrices, index };
}
// a pinhole camera at `eye` looking at the origin, z up, one ray per pixel: rays.py's `camera`
function camera(eye: Vector3, fov = 40) {
  const forward = eye.clone().negate().normalize(),
    right = forward
      .clone()
      .cross(new Vector3(0, 0, 1))
      .normalize(),
    up = right.clone().cross(forward),
    scale = Math.tan((fov * Math.PI) / 360);
  const directions = new Float64Array(3 * WIDTH * HEIGHT);
  for (let v = 0; v < HEIGHT; v++)
    for (let u = 0; u < WIDTH; u++) {
      const x = ((2 * (u + 0.5)) / WIDTH - 1) * scale * (WIDTH / HEIGHT),
        y = (1 - (2 * (v + 0.5)) / HEIGHT) * scale;
      forward
        .clone()
        .addScaledVector(right, x)
        .addScaledVector(up, y)
        .toArray(directions, 3 * (WIDTH * v + u));
    }
  return directions;
}
// #endregion

// `data` is what examples/rays.py recorded: each shape's vertices, faces and face normals
export async function mount(
  canvas: HTMLCanvasElement,
  report: (stats: Stats) => void,
  data: { meshes: { vertices: number[]; faces: number[]; normals: number[] }[] },
) {
  const trimkit = await Trimkit.load(new URL("../../generated/trimkit.wasm", import.meta.url));
  // the three shapes, each built into its BVH once
  const meshes = data.meshes.map((m) => ({
    vertices: Float64Array.from(m.vertices),
    faces: BigInt64Array.from(m.faces, BigInt),
  }));
  const scene = new RayScene(trimkit, meshes);

  // #region boilerplate: drag to orbit, and the picture
  let azimuth = 0,
    from: number | undefined,
    paused = false;
  canvas.addEventListener("pointerdown", (e) => ((from = e.clientX), canvas.setPointerCapture(e.pointerId)));
  canvas.addEventListener(
    "pointermove",
    (e) => from !== undefined && ((azimuth -= (e.clientX - from) / 150), (from = e.clientX)),
  );
  canvas.addEventListener("pointerup", () => (from = undefined));
  ((canvas.width = WIDTH), (canvas.height = HEIGHT));
  const context = canvas.getContext("2d")!,
    image = context.createImageData(WIDTH, HEIGHT),
    born = performance.now();
  const light = new Vector3(-1, -1, 2).normalize(),
    normal = new Vector3();
  // #endregion

  const frame = () => {
    if (paused) return void requestAnimationFrame(frame);
    const { matrices, index } = field(1 + (performance.now() - born) / 1000);
    const eye = new Vector3(7.5 * Math.sin(azimuth), -7.5 * Math.cos(azimuth), 6);
    // every pixel's ray against every shape where it is now, nearest hit only: one trimkit call
    const tic = performance.now();
    const { rays, instances, faces } = scene.intersect(
      Float64Array.of(eye.x, eye.y, eye.z),
      camera(eye),
      matrices,
      index,
      1,
    );
    const ms = performance.now() - tic;

    // #region boilerplate: shade each hit by its face's normal turned by its shape, as rays.py does
    const turns = Array.from({ length: SIDE * SIDE }, (_, i) => new Matrix4().fromArray(matrices, 16 * i).transpose());
    const pixels = new Uint32Array(image.data.buffer).fill(0xff0b0c0d); // the page's ink, as little-endian RGBA
    for (let s = 0; s < rays.length; s++) {
      const i = Number(instances[s]),
        mesh = Number(index[i]);
      normal.fromArray(data.meshes[mesh].normals, 3 * Number(faces[s])).transformDirection(turns[i]);
      const lit = 0.25 + 0.75 * Math.min(Math.max(normal.dot(light), 0), 1);
      const [r, g, b] = mesh === 1 ? [224, 40, 122] : [216, 208, 194];
      pixels[Number(rays[s])] = 0xff000000 | ((b * lit) << 16) | ((g * lit) << 8) | (r * lit);
    }
    context.putImageData(image, 0, 0);
    report({ ms, rays: WIDTH * HEIGHT, hits: rays.length });
    requestAnimationFrame(frame);
    // #endregion
  };
  requestAnimationFrame(frame);
  return (pause: boolean) => void (paused = pause);
}
