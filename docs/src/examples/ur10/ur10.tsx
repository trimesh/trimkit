// The UR10 example: Python's plan, recorded, beside the same planner live on trimkit.wasm
import { render } from "preact";
import { Example, type Cell } from "../example";
import { mount, type Stats } from "./demo";
import recording from "url:../../../assets/ur10.json";

const image = new URL("../../../assets/ur10.webp", import.meta.url).href;
const glb = new URL("../../../assets/ur10.glb", import.meta.url).href;

// the planner's numbers, and the block's queries a second over the last half second
function counter() {
  let last = { queries: 0, at: performance.now() },
    rate = 0;
  return (s: Stats): Cell[] => {
    const now = performance.now();
    if (now - last.at > 500)
      ((rate = ((s.queries - last.queries) * 1000) / (now - last.at)), (last = { queries: s.queries, at: now }));
    const plan = s.plan,
      checked = plan.checked == null || plan.checked === Infinity ? "clear" : `${(plan.checked * 1e3).toFixed(1)} mm`;
    return [
      ["plan", `${plan.ms.toFixed(0)} ms`, true],
      ["evaluations", `${plan.evaluations}`],
      ["pairs / s", `${((plan.evaluations * plan.pairs) / plan.ms / 1e3).toFixed(1)} M`, true],
      ["dense check", checked],
      ["block queries / s", rate.toFixed(0)],
      ["contacts", `${s.contacts}`, s.contacts > 0],
      ["status", s.status],
    ];
  };
}

render(
  <Example
    title="A UR10e, a cubby, and a block"
    subtitle="Planning as scipy on a B-spline, with one batched collision query an evaluation."
    live={{
      mount: (canvas, report) => {
        const cells = counter();
        return mount(canvas, (s) => report(cells(s)));
      },
      hint: "drag the block or the start · orbit with the rest",
      caption: (
        <>
          The planner and the block's physics in this page: <code>demo.ts</code> plays a plan and drops the block, and{" "}
          <code>replan.ts</code> plans anew whenever it, or the start, moves. The fingers' path is bone where it is
          clear and magenta where it comes within 25 mm.
        </>
      ),
      sources: ["ur10/demo.ts", "ur10/replan.ts"],
    }}
    recorded={{
      image,
      output: fetch(recording)
        .then((r) => r.json())
        .then((d) => d.output),
      caption: (
        <>
          Recorded by trimesh's{" "}
          <a href="https://github.com/mikedh/trimesh/tree/feat/pyg">
            <code>feat/pyg</code>
          </a>{" "}
          branch: one <code>Animation</code> keying every link at each waypoint, then{" "}
          <code>scene.export("ur10.glb")</code> and <code>scene.render("ur10.webp")</code>. The{" "}
          <a href={glb} download="ur10.glb">
            glTF
          </a>{" "}
          plays in three.js and Blender as it is.
        </>
      ),
      source: "ur10.py",
      install: "pip install trimkit robot_descriptions xacrodoc yourdfpy sympy scipy",
    }}
  >
    <p>
      The arm swings from one side into a cubby until its fingers close around the block. Its path is a clamped cubic
      spline in joint space, its ends fixed, which L-BFGS bends until every pair of meshes is 25 mm apart at 101
      waypoints. Each evaluation is one <code>CollisionScene.collides</code> call over every waypoint at once: 14,342
      pairs, with their distances, witness points and normals, which give the gradient directly.
    </p>
    <span class="note">
      The gradient is how fast each closest point moves along its normal as each joint turns:{" "}
      <code>(p − o) · (n × a)</code>, for a joint at <code>o</code> turning about <code>a</code>.
    </span>
    <p>
      <b>WASM</b> runs that planner in this page. Drag the block and it falls and slides against everything else, from a{" "}
      <code>collides</code> call every physics step; drag the sphere to start somewhere else. When things settle, the
      arm plans again. <b>Python</b> is <code>examples/ur10.py</code> as it ran.
    </p>
    <p class="credit">
      The arm is Universal Robots' UR10e description (BSD-3-Clause), and the gripper the Robotiq 2F-85 from
      a-price/robotiq_arg85_description (BSD): both as <code>robot_descriptions</code> fetches them.
    </p>
  </Example>,
  document.getElementById("root")!,
);
