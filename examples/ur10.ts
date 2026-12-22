// ur10.py's planner, live: whenever the block or the start is put somewhere new, a path is planned from scratch, by
// Gauss-Newton on one `collides` call a step over every waypoint. The arm drives only a path checked clear at twenty
// times as many, and stops the moment what it was planned around moves. More calls let the block fall and slide.
// The docs page runs `mount`; run by Node, it plans once and says how fast.
// node examples/ur10.ts
import { CollisionScene, type CollisionResult, type Mesh, load } from "@trimesh/trimkit";
// #region boilerplate: the arm and the page in three.js, and a linear solver
import * as THREE from "three";
import { DragControls } from "three/addons/controls/DragControls.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { Matrix4, Object3D, Vector3 } from "three";

/** What docs/record.py wrote of ur10.py's scene: matrices are row-major, and `weights` the spline's, a row a waypoint. */
export interface Recording {
  links: string[];
  // each joint: its parent and child links, which angle turns it (-1 for none), its origin and its axis
  chain: [parent: number, child: number, joint: number, origin: number[], axis: [number, number, number]][];
  hulls: { vertices: number[]; faces: number[] }[];
  mesh_link: number[];
  // which joints move each mesh
  moved: number[][];
  pairs: [number, number][];
  limits: [number, number][];
  tool: number;
  block: number;
  start: number[];
  goal: number[];
  grip: number[];
  weights: number[];
  // and at twenty times as many
  checks: number[];
  bend: number[];
}

const sum = (count: number, f: (i: number) => number) =>
  Array.from({ length: count }, (_, i) => f(i)).reduce((a, b) => a + b, 0);
const position = (matrix: Matrix4) => new Vector3().setFromMatrixPosition(matrix);

// the arm as three.js objects, each link under the last: its scene graph is the forward kinematics
function assemble(data: Recording) {
  const links = data.links.map((name) => Object.assign(new Object3D(), { name }));
  const joints: { link: Object3D; axis: Vector3 }[] = [];
  const place = (object: Object3D, rows: number[]) => object.applyMatrix4(new Matrix4().fromArray(rows).transpose());
  for (const [parent, child, joint, rows, axis] of data.chain) {
    const origin = new Object3D().add(links[child]);
    place(origin, rows);
    links[parent].add(origin);
    if (joint >= 0) joints[joint] = { link: links[child], axis: new Vector3(...axis) };
  }
  const grip = new Object3D();
  place(grip, data.grip);
  links[data.tool].add(grip);
  // the arm at `angles` and the block at `block`: every mesh's matrix, the fingers', and each joint's origin and axis
  const pose = (angles: number[], block: Vector3) => {
    joints.forEach(({ link, axis }, j) => link.quaternion.setFromAxisAngle(axis, angles[j]));
    links[0].updateMatrixWorld(true);
    const meshes = data.mesh_link.map((l) => links[l].matrixWorld.clone());
    meshes[data.block].makeTranslation(block);
    const origins = joints.map(({ link }) => position(link.matrixWorld));
    const axes = joints.map(({ link, axis }) => axis.clone().transformDirection(link.matrixWorld));
    return { meshes, fingers: grip.matrixWorld.clone(), origins, axes };
  };
  return { links, pose };
}

// x making H x = -g, for a symmetric positive definite H, by Gauss-Seidel: no entry past `most`
function solve(H: Float64Array[], g: Float64Array, most: number) {
  const x = new Float64Array(g.length);
  for (let sweep = 0; sweep < 50; sweep++)
    H.forEach((row, i) => {
      const rest = row.reduce((total, h, k) => total + h * x[k], g[i]) - row[i] * x[i];
      x[i] = THREE.MathUtils.clamp(-rest / row[i], -most, most);
    });
  return x;
}

// the page: ur10.py's glTF on the arm, the path as a line, and two things to drag
async function stage(canvas: HTMLCanvasElement, film: string, links: Object3D[], block: Vector3, start: Vector3) {
  const { scene, cameras } = await new GLTFLoader().loadAsync(film);
  for (const link of links) for (const mesh of [...(scene.getObjectByName(link.name)?.children ?? [])]) link.add(mesh);
  scene.getObjectByName("path")!.removeFromParent();
  const cube = scene.getObjectByName("block") as THREE.Mesh;
  cube.geometry.center();
  const glow = { color: 0xe0287a, emissive: 0xe0287a, emissiveIntensity: 0.6, transparent: true, opacity: 0.55 };
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.05, 32, 16), new THREE.MeshStandardMaterial(glow));
  ball.position.copy(start);
  const line = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ vertexColors: true }));
  line.frustumCulled = false;
  scene.add(links[0], ball, line, new THREE.HemisphereLight(0xfff4e8, 0x1a1418, 3));

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  const camera = cameras[0] as THREE.PerspectiveCamera;
  camera.up.set(0, 0, 1);
  // where the block is being dragged to, which it chases and may not reach
  const hand = { at: undefined as Vector3 | undefined, dragging: false };
  const drag = new DragControls([cube, ball], camera, canvas);
  const orbit = new OrbitControls(camera, canvas);
  orbit.target.set(0.5, 0, 0.4);
  drag.addEventListener("dragstart", () => ((orbit.enabled = false), (hand.dragging = true)));
  drag.addEventListener(
    "drag",
    ({ object }) => void (object === cube ? (hand.at = cube.position.clone()) : start.copy(ball.position)),
  );
  drag.addEventListener("dragend", () => ((orbit.enabled = true), (hand.at = undefined), (hand.dragging = false)));

  const draw = (path: Vector3[], clear: boolean[]) => {
    line.visible = path.length > 0;
    line.geometry.dispose();
    line.geometry = new THREE.BufferGeometry().setFromPoints(path);
    const colors = clear.flatMap((c) => (c ? [0.85, 0.81, 0.74] : [0.88, 0.16, 0.48]));
    line.geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    cube.position.copy(block);
    const { clientWidth: width, clientHeight: height } = canvas;
    if (canvas.width !== Math.floor(width * devicePixelRatio)) {
      renderer.setPixelRatio(devicePixelRatio);
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    }
    orbit.update();
    renderer.render(scene, camera);
  };
  return { renderer, hand, draw };
}
// #endregion

const CLEARANCE = 0.025; // metres every pair should stay apart
const LEAST = 0.005; // and must: the arm is never 4 mm from where a checked waypoint has it
const SMOOTHING = 1e-4; // how much the path's bending weighs against that

/** A path checked clear: the arm's angles and the fingers at each of 2001 waypoints, and how near anything came. */
export interface Plan {
  angles: number[][];
  path: Vector3[];
  clearance: number[];
  steps: number;
  pairs: number;
  ms: number;
}

/** The arm, the block at `block`, and where the fingers set off from, `start`: move either, then `plan` again. */
export async function setup(data: Recording) {
  await load();
  const arm = assemble(data);
  // the block's hull about its own center, so its matrix is where it is
  const { vertices } = data.hulls[data.block];
  const block = new THREE.Box3().setFromArray(vertices).getCenter(new Vector3());
  const hulls: Mesh[] = [...data.hulls];
  hulls[data.block] = { ...data.hulls[data.block], vertices: vertices.map((v, i) => v - block.getComponent(i % 3)) };
  const scene = new CollisionScene(hulls, { convex: true });
  const start = position(arm.pose(data.start, block).fingers);

  // rows of the spline's weights, a waypoint each, whose meshes are all instances of the one scene
  const count = hulls.length;
  const along = (weights: number[]) => {
    const rows = Array.from({ length: weights.length / 6 }, (_, w) => weights.slice(6 * w, 6 * w + 6));
    const index = rows.flatMap(() => hulls.map((_, i) => i));
    return { rows, index, pairs: rows.flatMap((_, w) => data.pairs.flat().map((i) => i + w * count)) };
  };
  const [coarse, fine] = [along(data.weights), along(data.checks)];
  // every pair within `margin` anywhere along the spline of `controls`, 6 points of 6 joint angles, from one call
  const measure = ({ rows, index, pairs }: typeof coarse, controls: Float64Array, margin: number) => {
    const angles = rows.map((row) => data.start.map((_, j) => sum(6, (c) => row[c] * controls[6 * c + j])));
    const poses = angles.map((q) => arm.pose(q, block));
    const instances = { matrices: poses.flatMap((pose) => pose.meshes), index };
    const near = scene.collides({ instances, pairs, margin, returnDistance: true }) as Required<CollisionResult>;
    const clearance = rows.map(() => margin);
    near.distances.forEach((distance, s) => {
      const w = Math.floor(near.pairs[2 * s] / count);
      clearance[w] = Math.min(clearance[w], distance);
    });
    const path = poses.map(({ fingers }) => position(fingers));
    const off = Math.max(path[0].distanceTo(start), path.at(-1)!.distanceTo(block));
    return { angles, poses, near, clearance, path, off };
  };

  // one step of `controls` toward every pair `margin` apart, with the fingers at the start and around the block
  function step(controls: Float64Array, margin: number) {
    const { poses, near, path } = measure(coarse, controls, margin);

    // least squares, as its normal equations: how much the path bends, and a little damping
    const stiffness = (i: number, k: number) =>
      i % 6 === k % 6 ? SMOOTHING * data.bend[6 * Math.floor(i / 6) + Math.floor(k / 6)] : 0;
    const H = Array.from(controls, (_, i) => controls.map((_, k) => stiffness(i, k) + (i === k ? 0.003 : 0)));
    const g = controls.map((_, i) => sum(36, (k) => stiffness(i, k) * controls[k]));
    // and each `error` at waypoint `w`, which joint j turning changes by `slope(j)`
    const fit = (w: number, error: number, slope: (j: number) => number) => {
      const slopes = data.start.map((_, j) => slope(j));
      const row = controls.map((_, i) => coarse.rows[w][Math.floor(i / 6)] * slopes[i % 6]);
      row.forEach((a, i) => a && ((g[i] += a * error), row.forEach((b, k) => (H[i][k] += a * b))));
    };
    // how fast `point` moves as joint j turns, at waypoint w
    const speed = (w: number, point: Vector3, j: number) =>
      poses[w].axes[j].clone().cross(point.clone().sub(poses[w].origins[j]));

    // every pair nearer than the margin, moved apart along its normal
    near.distances.forEach((distance, s) => {
      const w = Math.floor(near.pairs[2 * s] / count);
      const normal = new Vector3().fromArray(near.normals, 3 * s);
      const along = [0, 1].map((side) => {
        const point = new Vector3().fromArray(near.points, 6 * s + 3 * side);
        return (j: number) => data.moved[near.pairs[2 * s + side] % count][j] && speed(w, point, j).dot(normal);
      });
      fit(w, margin - distance, (j) => along[0](j) - along[1](j));
    });
    // the fingers at the start and around the block, closing along y
    for (const [w, goal] of [
      [0, start],
      [100, block],
    ] as const) {
      const off = path[w].clone().sub(goal);
      const closing = new Vector3(0, 1, 0).transformDirection(poses[w].fingers);
      for (const k of [0, 1, 2]) {
        fit(w, 10 * off.getComponent(k), (j) => 10 * speed(w, path[w], j).getComponent(k));
        fit(
          w,
          0.2 * (closing.getComponent(k) - +(k === 1)),
          (j) => 0.2 * poses[w].axes[j].clone().cross(closing).getComponent(k),
        );
      }
    }
    const change = solve(H, g, 0.2);
    return controls.map((q, i) => THREE.MathUtils.clamp(q + change[i], ...data.limits[i % 6]));
  }

  /**
   * A path to the block planned from scratch, never from an older path, a step each `next()`: from a straight line,
   * and if that ends up stuck inside something, from others bowed by lifting or lowering the arm on the way.
   */
  function* plan(): Generator<undefined, Plan | undefined> {
    const tic = performance.now();
    let steps = 0;
    for (const bow of [0, -0.8, 0.8, -1.6]) {
      let controls = Float64Array.from({ length: 36 }, (_, i) => {
        const [c, j] = [Math.floor(i / 6), i % 6];
        return THREE.MathUtils.lerp(data.start[j], data.goal[j], c / 5) + (j === 1 && c > 0 && c < 5 ? bow : 0);
      });
      for (const margin of [1.1 * CLEARANCE, 1.4 * CLEARANCE]) {
        for (let k = 0; k < 20; k++, steps++) {
          controls = step(controls, margin);
          yield;
        }
        // every step was a guess: what counts is this one check of the whole path
        const { angles, path, clearance, off } = measure(fine, controls, CLEARANCE);
        if (off < 0.002 && Math.min(...clearance) >= LEAST)
          return { angles, path, clearance, steps, pairs: coarse.pairs.length / 2, ms: performance.now() - tic };
      }
    }
    return undefined;
  }

  const beside = hulls.flatMap((_, i) => (i === data.block ? [] : [i, data.block]));
  const velocity = new Vector3();
  /** Let the block fall for `dt` seconds, or chase `hand`, pushed out of whatever it is in. */
  function fall(meshes: Matrix4[], dt: number, hand?: Vector3) {
    if (hand) velocity.subVectors(hand, block).divideScalar(0.05).clampLength(0, 2);
    else velocity.z -= 9.81 * dt;
    block.addScaledVector(velocity, dt);
    if (block.z < 0.075) (velocity.setZ(0), block.setZ(0.075)); // the floor, half the block's height below it
    meshes[data.block].setPosition(block);
    const instances = { matrices: meshes, index: hulls.map((_, i) => i) };
    const touching = scene.collides({ instances, pairs: beside, returnDistance: true }) as Required<CollisionResult>;
    touching.distances.forEach((distance, s) => {
      const normal = new Vector3().fromArray(touching.normals, 3 * s);
      block.addScaledVector(normal, -distance);
      velocity.addScaledVector(normal, Math.max(0, -velocity.dot(normal))).multiplyScalar(0.98);
    });
  }
  return { arm, block, start, plan, fall };
}

/** Run it in `canvas`, reporting the plan, or that there is none, and answer how to pause it. */
export async function mount(
  canvas: HTMLCanvasElement,
  report: (status: string, plan?: Plan) => void,
  data: Recording,
  film: string,
) {
  const { arm, block, start, plan, fall } = await setup(data);
  const { renderer, hand, draw } = await stage(canvas, film, arm.links, block, start);
  let [time, last, paused, asked] = [0, 0, false, false];
  let [planned, search, angles] = [
    undefined as Plan | undefined,
    undefined as ReturnType<typeof plan> | undefined,
    data.start,
  ];
  const [forBlock, forStart, before] = [new Vector3(), new Vector3(), new Vector3()];
  renderer.setAnimationLoop((now) => {
    const dt = Math.min((now - last) / 1000, 1 / 30);
    last = now;
    if (paused) return;
    before.copy(block);
    const { meshes } = arm.pose(angles, block);
    for (let k = 0; k < 4; k++) fall(meshes, dt / 4, hand.at);
    // a path is only for where the block and the start were: once either moves, the arm stops where it is
    if (block.distanceTo(forBlock) > 1e-3 || start.distanceTo(forStart) > 1e-3)
      [planned, search, asked] = [undefined, undefined, false];
    // and once both are let go and still, plan again
    if (!asked && !hand.dragging && block.distanceTo(before) < 1e-5) {
      (forBlock.copy(block), forStart.copy(start));
      [search, asked] = [plan(), true];
    }
    // a step of that a frame, and drive what it finds from its start
    const found = search?.next();
    if (found?.done) [planned, search, time] = [found.value || undefined, undefined, 0];
    // there and back in three seconds each way, only ever at waypoints that were checked
    if (planned) angles = planned.angles[Math.round(THREE.MathUtils.pingpong(((time += dt) * 2000) / 3, 2000))];
    arm.pose(angles, block);
    draw(planned?.path ?? [], planned?.clearance.map((c) => c >= CLEARANCE) ?? []);
    report(planned ? "driving" : search ? "planning" : asked ? "no clear path" : "stopped", planned);
  });
  return (pause: boolean) => void (paused = pause);
}

// run by Node: plan once
if (import.meta.main) {
  const file = globalThis.process.getBuiltinModule("node:fs").readFileSync("docs/assets/ur10.json", "utf8");
  setup(JSON.parse(file)).then(({ plan }) => {
    const search = plan();
    let found = search.next();
    while (!found.done) found = search.next();
    const planned = found.value;
    if (!planned) throw new Error("no clear path");
    const { ms, steps, pairs, clearance } = planned;
    const checked = `${clearance.length} waypoints checked ${(Math.min(...clearance) * 1e3).toFixed(1)} mm clear`;
    console.log(
      `planned in ${ms.toFixed(0)} ms: ${steps} steps of ${pairs.toLocaleString("en")} pairs, then ${checked}`,
    );
  });
}
