// Replanning for the UR10 demo: examples/ur10.py's planner, bending a cubic spline until every pair is
// clear, with one trimkit.wasm `collides` call an evaluation. The spline's weights, the chain, the hulls
// and the pairs are Python's, as data. It runs in its own worker: `replanner` starts this file as one.
import { Matrix4, Vector3 } from "three";
import { CollisionScene, Trimkit } from "../trimkit.ts";
import { decode, type Plan, type Raw, type Recording } from "./recording.ts";

type Vector = Float64Array<ArrayBufferLike>;
type Objective = (x: Vector) => [number, Vector];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => Array.from(a).reduce((s, v, i) => s + v * b[i], 0);
const axpy = (y: Vector, a: number, x: Vector) => y.forEach((_, i) => (y[i] += a * x[i]));
const position = (m: Matrix4) => new Vector3().setFromMatrixPosition(m);

// every link's pose at joint angles `q`, down the chain as the URDF writes it
export function forward(data: Recording, q: ArrayLike<number>): Matrix4[] {
  const poses = data.links.map(() => new Matrix4());
  for (const { parent, child, joint, origin, axis } of data.chain) {
    poses[child].multiplyMatrices(poses[parent], origin);
    if (joint >= 0) poses[child].multiply(new Matrix4().makeRotationAxis(axis, q[joint]));
  }
  return poses;
}

// bounded L-BFGS: projected steps along the two-loop direction, Armijo backtracking, scipy's exits
export function minimize(f: Objective, start: Vector, lower: Vector, upper: Vector, done = () => false) {
  const clip = (x: ArrayLike<number>) => Float64Array.from(x, (v, i) => Math.min(upper[i], Math.max(lower[i], v)));
  let x = clip(start),
    [value, gradient] = f(x),
    evaluations = 1;
  const memory: [Vector, Vector][] = []; // the last steps, and how each turned the gradient
  while (evaluations < 400 && !done()) {
    const d = Float64Array.from(gradient),
      alphas: number[] = [];
    for (let k = memory.length - 1; k >= 0; k--)
      axpy(d, -(alphas[k] = dot(memory[k][0], d) / dot(...memory[k])), memory[k][1]);
    const [s, y] = memory.at(-1) ?? [gradient, gradient];
    d.forEach((v, i) => (d[i] = v * (memory.length ? dot(s, y) / dot(y, y) : 1 / Math.sqrt(dot(y, y)))));
    memory.forEach(([s, y], k) => axpy(d, alphas[k] - dot(y, d) / dot(y, s), s));
    // backtrack along it, projected into the bounds, until the value drops enough (Armijo)
    let length = 1,
      next = x,
      nextValue = Infinity,
      nextGradient = gradient;
    for (; length > 1e-8; length /= 2) {
      (([nextValue, nextGradient] = f((next = clip(x.map((v, i) => v - length * d[i]))))), evaluations++);
      const enough =
        value +
        1e-4 *
          dot(
            gradient,
            next.map((v, i) => v - x[i]),
          );
      if (nextValue <= enough) break;
    }
    if (nextValue > value) break;
    const step = next.map((v, i) => v - x[i]),
      turn = nextGradient.map((v, i) => v - gradient[i]);
    if (dot(step, turn) > 1e-12 && memory.push([step, turn]) > 10) memory.shift();
    const drop = value - nextValue;
    [x, value, gradient] = [next, nextValue, nextGradient];
    if (drop <= 2.2e-9 * Math.max(Math.abs(value), 1)) break;
    if (clip(x.map((v, i) => v - gradient[i])).every((v, i) => Math.abs(v - x[i]) <= 1e-5)) break;
  }
  return { x, evaluations };
}

// The planner for `data`'s scene: `plan(moved)` bends a path from the start to a goal gripping the
// block where `moved` carried it, or says why there is none
export function planner(data: Recording, trimkit: Trimkit) {
  const m = data.hulls.length,
    J = data.start.length,
    C = data.weights.length / 101;
  const scene = new CollisionScene(trimkit, data.hulls, true);
  const axes = data.chain
    .filter((j) => j.joint >= 0)
    .sort((a, b) => a.joint - b.joint)
    .map((j) => j.axis);
  const bound = (k: number, n: number) => Float64Array.from({ length: n * J }, (_, i) => data.limits[i % J][k]);
  // every waypoint's meshes as instances, and the pairs measured at each, offset by waypoint
  const batches = new Map<number, { index: BigInt64Array; pairs: BigInt64Array }>();
  const batch = (n: number) =>
    batches.get(n) ??
    batches
      .set(n, {
        index: BigInt64Array.from({ length: n * m }, (_, i) => BigInt(i % m)),
        pairs: BigInt64Array.from(
          Array.from({ length: n }, (_, w) => data.pairs.flat().map((i) => BigInt(i + w * m))).flat(),
        ),
      })
      .get(n)!;
  // joint angles at each row of `weights`, along the spline of C control points `points`
  const along = (weights: number[], points: Vector) =>
    Float64Array.from({ length: (weights.length / C) * J }, (_, i) =>
      dot(
        weights.slice(C * Math.floor(i / J), C * Math.floor(i / J) + C),
        points.filter((_, k) => k % J === i % J),
      ),
    );
  // every link's pose at each waypoint, and the pairs within `within` there, the block where `moved` put it
  function measure(angles: Vector, moved: Matrix4, within: number) {
    const poses = Array.from({ length: angles.length / J }, (_, w) => forward(data, angles.subarray(J * w, J * w + J)));
    const matrices = Float64Array.from(
      poses.flatMap((links) =>
        data.mesh_link.flatMap((l, i) => (i === data.block ? moved : links[l]).clone().transpose().elements),
      ),
    );
    return {
      poses,
      found: scene.collides(matrices, batch(poses.length).index, batch(poses.length).pairs, within, true),
    };
  }
  // the squared shortfall in clearance plus the bending, and its gradient, as ur10.py's `cost`
  let clear = false;
  function cost(free: Vector, goal: Vector, moved: Matrix4, target: number): [number, Vector] {
    const points = Float64Array.of(...data.start, ...free, ...goal),
      gradient = new Float64Array(C * J);
    const { poses, found } = measure(along(data.weights, points), moved, target);
    let value = 0;
    found.distances.forEach((distance, s) => {
      const [first, second] = [Number(found.pairs[2 * s]), Number(found.pairs[2 * s + 1])],
        w = Math.floor(first / m);
      const shortfall = Math.max(target - distance, 0),
        normal = new Vector3().fromArray(found.normals, 3 * s);
      value += shortfall ** 2;
      axes.forEach((axis, j) => {
        // how fast each side's closest point moves along the normal as joint j turns: (p - o) . (n x a)
        const pose = poses[w][data.joint_link[j]],
          turn = normal.clone().cross(axis.clone().transformDirection(pose));
        const side = (k: number, mesh: number) =>
          data.moved[mesh % m][j] *
          new Vector3()
            .fromArray(found.points, 6 * s + 3 * k)
            .sub(position(pose))
            .dot(turn);
        const slope = side(1, second) - side(0, first);
        for (let c = 0; c < C; c++) gradient[J * c + j] -= data.weights[C * w + c] * shortfall * slope;
      });
    });
    clear = value === 0;
    for (let i = 0; i < C * J; i++) {
      const bent = dot(
        data.bend.slice(C * Math.floor(i / J), C * Math.floor(i / J) + C),
        points.filter((_, k) => k % J === i % J),
      );
      ((gradient[i] += data.smoothing * bent), (value += data.smoothing * bent * points[i]));
    }
    return [0.5 * value, gradient.subarray(J, J * (C - 1))];
  }
  // Joint angles with the fingers' center at the block's and closing across it as at the goal, from any
  // side that keeps them so (the front, or above when it lies low): by the same minimizer, on Jᵀe
  const held = forward(data, data.goal)[data.tool].clone().multiply(data.grip);
  function reach(moved: Matrix4, seed: Vector) {
    const center = position(moved.clone().multiply(held)),
      y = new Vector3(0, 1, 0);
    const error = (q: Vector) => {
      const poses = forward(data, q),
        fingers = poses[data.tool].clone().multiply(data.grip);
      const closing = y.clone().transformDirection(fingers);
      return {
        poses,
        closing,
        point: position(fingers),
        off: center.clone().sub(position(fingers)),
        aside: y.clone().sub(closing),
      };
    };
    const f = (q: Vector): [number, Vector] => {
      const { poses, closing, point, off, aside } = error(q);
      const gradient = Float64Array.from(axes, (axis, j) => {
        const pose = poses[data.joint_link[j]],
          a = axis.clone().transformDirection(pose);
        return (
          -a
            .clone()
            .cross(point.clone().sub(position(pose)))
            .dot(off) -
          0.04 * a.clone().cross(closing).dot(aside)
        );
      });
      return [0.5 * (off.lengthSq() + 0.04 * aside.lengthSq()), gradient];
    };
    const q = minimize(f, seed, bound(0, 1), bound(1, 1)).x,
      { off, aside } = error(q);
    return off.length() < 1e-3 && aside.length() < 1e-2 ? q : undefined;
  }
  let goal: Vector = Float64Array.from(data.goal);
  return (moved: Matrix4): Plan | string => {
    const tic = performance.now(),
      reached = reach(moved, goal);
    if (!reached) return "out of reach";
    // a goal touching anything has no path; one merely closer than the clearance gets one round, as no
    // round can move its fixed end, and its dense check says how close
    const near = measure(reached, moved, data.clearance).found.distances;
    if (near.some((d) => d <= 0)) return "no grasp clear of the cubby";
    goal = reached;
    const ends = (free: Vector) => Float64Array.of(...data.start, ...free, ...goal);
    let free: Vector = Float64Array.from(
      { length: (C - 2) * J },
      (_, i) => data.start[i % J] + ((Math.floor(i / J) + 1) / (C - 1)) * (goal[i % J] - data.start[i % J]),
    );
    let target = 1.1 * data.clearance,
      rounds = 0,
      evaluations = 0,
      best = { checked: -Infinity, free };
    while (rounds++ < (near.length ? 1 : 5)) {
      const solved = minimize(
        (x) => cost(x, goal, moved, target),
        free,
        bound(0, C - 2),
        bound(1, C - 2),
        () => clear,
      );
      ((evaluations += solved.evaluations), (free = solved.x));
      const checked = Math.min(
        Infinity,
        ...measure(along(data.checks, ends(free)), moved, data.clearance).found.distances,
      );
      if (checked > best.checked) best = { checked, free };
      if (checked >= data.clearance) break;
      target += 2 * (data.clearance - checked);
    }
    if (best.checked <= 0) return "no clear path from here";
    // the plan as the demo plays it, as Python's is recorded: link poses, the fingers' path, each waypoint's clearance
    const { poses, found } = measure(along(data.weights, ends(best.free)), moved, 0.1),
      clearance = new Float32Array(101).fill(0.1);
    found.distances.forEach(
      (d, s) =>
        (clearance[Math.floor(Number(found.pairs[2 * s]) / m)] = Math.min(
          clearance[Math.floor(Number(found.pairs[2 * s]) / m)],
          d,
        )),
    );
    return {
      poses: Float32Array.from(poses.flatMap((links) => links.flatMap((pose) => pose.clone().transpose().elements))),
      path: Float32Array.from(
        poses.flatMap((links) => position(links[data.tool].clone().multiply(data.grip)).toArray()),
      ),
      clearance,
      stats: {
        ms: performance.now() - tic,
        evaluations,
        rounds: Math.min(rounds, 5),
        pairs: 101 * data.pairs.length,
        checked: best.checked,
      },
    };
  };
}

// Start this file as a worker planning for `raw`: an answer is `undefined` once a newer request replaced its own
export function replanner(raw: Raw, wasm: URL) {
  const worker = new Worker(new URL("./replan.ts", import.meta.url), { type: "module" });
  const waiting = new Map<number, (plan: Plan | string | undefined) => void>();
  let latest = 0;
  worker.onmessage = ({ data: { id, answer } }) => (
    waiting.get(id)!(id === latest ? answer : undefined),
    waiting.delete(id)
  );
  worker.postMessage({ raw, wasm: wasm.href });
  return (moved: Matrix4) =>
    new Promise<Plan | string | undefined>(
      (resolve) => (waiting.set(++latest, resolve), worker.postMessage({ id: latest, moved: moved.elements })),
    );
}

// the worker's side: plan the latest request, skipping any a newer one replaced
if (typeof (globalThis as any).WorkerGlobalScope !== "undefined") {
  let plan: Promise<(moved: Matrix4) => Plan | string>,
    latest = 0;
  onmessage = async ({ data }: MessageEvent) => {
    if (data.raw) return void (plan = Trimkit.load(data.wasm).then((trimkit) => planner(decode(data.raw), trimkit)));
    latest = data.id;
    await new Promise((resolve) => setTimeout(resolve));
    postMessage({
      id: data.id,
      answer: data.id === latest ? (await plan)(new Matrix4().fromArray(data.moved)) : undefined,
    });
  };
}
