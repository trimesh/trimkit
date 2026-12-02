// replan.ts against what Python recorded: `npm test`, Node running TypeScript as it is
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { Matrix4 } from "three";
import { Trimkit } from "../../trimkit.ts";
import { decode } from "./recording.ts";
import { forward, minimize, planner } from "./replan.ts";

const data = decode(JSON.parse(readFileSync(new URL("../../../assets/ur10.json", import.meta.url), "utf8")));
const trimkit = await Trimkit.load(readFileSync(new URL("../../generated/trimkit.wasm", import.meta.url)));
// every link's pose row-major, as Python writes them
const rows = (q: ArrayLike<number>) => forward(data, q).flatMap((pose) => pose.clone().transpose().elements);

test("forward kinematics are sympy's, rotation and all", () => {
  data.reference.angles.forEach((q, k) => {
    const poses = rows(q),
      expected = data.reference.poses.slice(k * poses.length, (k + 1) * poses.length);
    poses.forEach((v, i) =>
      assert.ok(Math.abs(v - expected[i]) < 1e-12, `pose ${k} entry ${i}: ${v} for ${expected[i]}`),
    );
  });
});

test("minimize stops on an active bound", () => {
  // (x - 3)^2 + (y + 1)^2 inside [0, 2] x [0, 2]: the corner (2, 0)
  const f = (x: Float64Array): [number, Float64Array] => [
    (x[0] - 3) ** 2 + (x[1] + 1) ** 2,
    Float64Array.of(2 * (x[0] - 3), 2 * (x[1] + 1)),
  ];
  assert.deepEqual([...minimize(f, Float64Array.of(1, 1), Float64Array.of(0, 0), Float64Array.of(2, 2)).x], [2, 0]);
});

// the plan for the block carried by `moved`: clear on twenty times as many waypoints, the fingers ending where `shift` put them
function plans(moved: Matrix4, shift: number[]) {
  const plan = planner(data, trimkit)(moved);
  assert.ok(typeof plan === "object", `no plan: ${plan}`);
  assert.ok(plan.stats.checked! >= data.clearance, `checked ${plan.stats.checked}`);
  const recorded = data.plan.path.slice(300, 303),
    reached = plan.path.slice(300, 303);
  shift.forEach((d, k) =>
    assert.ok(Math.abs(reached[k] - recorded[k] - d) < 1e-3, `axis ${k}: ${reached[k]} for ${recorded[k] + d}`),
  );
  console.log(
    `planned in ${plan.stats.ms.toFixed(0)} ms: ${plan.stats.evaluations} evaluations of ${plan.stats.pairs} pairs over ${plan.stats.rounds} rounds`,
  );
}

test("the block where Python left it plans clear, ending where Python's did", () => plans(new Matrix4(), [0, 0, 0]));

test("a block slid 5 cm along the cubby is gripped where it went", () =>
  plans(new Matrix4().makeTranslation(0, 0.05, 0), [0, 0.05, 0]));
