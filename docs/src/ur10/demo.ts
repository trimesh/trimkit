// The UR10 demo: examples/ur10.py's plan played in three.js, and trimkit.wasm checking the block against
// everything else every physics step, so it falls, slides and gets knocked about. In 2 MB.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CollisionScene, Trimkit } from "../trimkit.ts";
import { decode, type Plan, type Raw } from "./recording.ts";
import recording from "url:../../assets/ur10.json";
import film from "url:../../assets/ur10.glb";

export interface Stats {
  plan: Plan["stats"];
  status: string;
  queries: number;
  contacts: number;
}

// starts the planner's worker, when this demo plans: without it the arm plays Python's plan
let replanner: ((raw: Raw, wasm: URL) => (moved: THREE.Matrix4) => Promise<Plan | string | undefined>) | undefined;
// Replanning: delete these two lines and the arm plays Python's recorded plan.
import { replanner as replanning } from "./replan.ts";
replanner = replanning;

export async function mount(canvas: HTMLCanvasElement, report: (stats: Stats) => void) {
  const wasm = new URL("../generated/trimkit.wasm", import.meta.url);
  const [raw, glb, trimkit] = await Promise.all([
    fetch(recording).then((r) => r.json() as Promise<Raw>),
    new GLTFLoader().loadAsync(film),
    Trimkit.load(wasm),
  ]);
  const data = decode(raw),
    replan = replanner?.(raw, wasm),
    L = data.links.length,
    m = data.hulls.length;
  // the glTF Python recorded: its meshes, materials, light and camera, and its path, swapped for ours
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  const camera = glb.cameras[0] as THREE.PerspectiveCamera,
    controls = new OrbitControls((camera.up.set(0, 0, 1), camera), canvas);
  const scene = glb.scene.add(new THREE.HemisphereLight(0xfff4e8, 0x1a1418, 1.5)),
    block = scene.getObjectByName("block")!;
  const nodes = data.links.map((name) => scene.getObjectByName(name)),
    path = new THREE.Line();
  (scene.getObjectByName("path")?.removeFromParent(), scene.add(path));
  controls.target.set(0.5, 0, 0.4);
  let plan = data.plan,
    status = "Python's plan",
    jumped = true;
  const show = (next: Plan, by: string) => {
    ((plan = next), (jumped = true), (status = by));
    // the fingers' path, bone where clear and magenta under the clearance
    path.geometry.setAttribute("position", new THREE.BufferAttribute(next.path, 3));
    const colors = Array.from(next.clearance, (d) => (d < data.clearance ? [0.88, 0.16, 0.48] : [0.85, 0.81, 0.74]));
    path.geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors.flat(), 3));
    path.material = new THREE.LineBasicMaterial({ vertexColors: true });
  };
  show(plan, status);

  // the block measured against every other hull: trimkit's collision scene of them all
  const physics = new CollisionScene(trimkit, data.hulls, true);
  const pairs = BigInt64Array.from(
    data.hulls.flatMap((_, i) => (i === data.block ? [] : [BigInt(i), BigInt(data.block)])),
  );
  const floor = -Math.min(...data.hulls[data.block].vertices.filter((_, k) => k % 3 === 2)); // how far it may drop
  const at = new THREE.Vector3(),
    velocity = new THREE.Vector3(),
    aim = new THREE.Vector3(),
    grab = new THREE.Vector3();
  const matrices = new Float64Array(16 * m),
    previous = new Float64Array(16 * m);
  const pose = (array: ArrayLike<number>, i: number) => new THREE.Matrix4().fromArray(array, i).transpose();
  let dragging = false,
    frozen = false,
    planning = false,
    still = 0,
    queries = 0,
    contacts = 0,
    time = 0,
    last = 0;

  // drag it across a plane at the height it was grabbed, a little lifted
  const ray = new THREE.Raycaster(),
    plane = new THREE.Plane(new THREE.Vector3(0, 0, 1));
  const point = (e: PointerEvent) =>
    ray.setFromCamera(
      new THREE.Vector2((e.offsetX / canvas.clientWidth) * 2 - 1, 1 - (e.offsetY / canvas.clientHeight) * 2),
      camera,
    );
  canvas.addEventListener("pointerdown", (e) => {
    const hit = (point(e), ray.intersectObject(block)[0]);
    if (!hit) return;
    ((dragging = true), (controls.enabled = false), (frozen = !!replan), (status = "dragging"));
    plane.constant = -(hit.point.z + 0.03);
    (grab.subVectors(hit.point, at), aim.copy(at).setZ(at.z + 0.03), canvas.setPointerCapture(e.pointerId));
  });
  canvas.addEventListener(
    "pointermove",
    (e) => dragging && (point(e), ray.ray.intersectPlane(plane, aim)) && aim.sub(grab),
  );
  canvas.addEventListener("pointerup", () => (dragging = false) || (controls.enabled = true));

  let paused = false;
  renderer.setAnimationLoop((now) => {
    if (paused) return void (last = 0);
    const dt = 1 / 240,
      steps = last ? Math.min(16, Math.round((now - last) / 1000 / dt)) : 0;
    ((last = now), (time += frozen ? 0 : steps * dt));
    // the arm there and back along the plan, each link's node and each hull placed from its link's pose
    const phase = (time / 3) % 2,
      w = Math.round((phase < 1 ? phase : 2 - phase) * 100);
    nodes.forEach(
      (node, l) => node && ((node.matrixAutoUpdate = false), node.matrix.copy(pose(plan.poses, 16 * (L * w + l)))),
    );
    previous.set(matrices);
    data.mesh_link.forEach((l, i) => matrices.set(plan.poses.subarray(16 * (L * w + l), 16 * (L * w + l + 1)), 16 * i));
    if (jumped) (previous.set(matrices), (jumped = false)); // a new plan teleports the arm: no velocity in that
    for (let k = 0; k < steps; k++) {
      // toward the pointer, or falling, then each contact clips the velocity; the walls last, so they win a pinch
      if (dragging) velocity.subVectors(aim, at).divideScalar(0.05).clampLength(0, 2);
      else velocity.z -= 9.81 * dt;
      matrices.set(new THREE.Matrix4().makeTranslation(at).transpose().elements, 16 * data.block);
      const found = physics.collides(matrices, null, pairs, 0.02, true);
      const moving = (s: number) => Number(data.mesh_link[Number(found.pairs[2 * s])] !== data.mesh_link[data.block]);
      const order = [...found.distances.keys()].sort((a, b) => moving(b) - moving(a));
      ((queries += 1), (contacts = order.length));
      for (let pass = 0; pass < 4; pass++)
        for (const s of order) {
          // the other side's velocity where it touches, from its pose last frame and this one
          const n = new THREE.Vector3().fromArray(found.normals, 3 * s),
            p = new THREE.Vector3().fromArray(found.points, 6 * s);
          const i = 16 * Number(found.pairs[2 * s]),
            moved = pose(matrices, i).multiply(pose(previous, i).invert());
          const least =
            p
              .clone()
              .applyMatrix4(moved)
              .sub(p)
              .divideScalar(steps * dt)
              .dot(n) -
            (found.distances[s] - 0.0005) / dt;
          if (velocity.dot(n) < least) velocity.addScaledVector(n, least - velocity.dot(n)).multiplyScalar(0.98);
        }
      if (at.z + velocity.z * dt < floor) velocity.z = (floor - at.z) / dt;
      at.addScaledVector(velocity, dt);
    }
    block.position.copy(at);
    // still for a moment after a drag: plan to grip it where it is
    still = velocity.length() < 0.001 && !dragging ? still + steps * dt : 0;
    if (frozen && still > 0.2 && replan && !planning) {
      ((planning = true), (status = "replanning"));
      replan(new THREE.Matrix4().makeTranslation(at)).then((next) => {
        if (next !== undefined)
          ((frozen = false), typeof next === "string" ? (status = next) : ((time = 0), show(next, "planned here")));
        planning = false; // undefined: dragged again since, and that plan follows
      });
    }
    report({ plan: plan.stats, status, queries, contacts });
    if (canvas.width !== Math.round(canvas.clientWidth * devicePixelRatio)) {
      (renderer.setPixelRatio(devicePixelRatio), renderer.setSize(canvas.clientWidth, canvas.clientHeight, false));
      ((camera.aspect = canvas.clientWidth / canvas.clientHeight), camera.updateProjectionMatrix());
    }
    (controls.update(), renderer.render(scene, camera));
  });
  // stop and start, as when another tab shows
  return (pause: boolean) => void (paused = pause);
}
