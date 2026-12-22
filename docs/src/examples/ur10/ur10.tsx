// The UR10 example: examples/ur10.ts planning live, beside Python's plan, recorded
import { render } from "preact";
import { Markdown } from "../../components";
import site from "../../generated/site.json";
import { mount, type Plan } from "../../generated/ur10.ts";
import { Example, type Cell } from "../example";

const glb = new URL("../../../assets/ur10.glb", import.meta.url).href;

const cells = (status: string, plan?: Plan): Cell[] => [
  ["the arm", status, status === "driving"],
  ["planned in", plan ? `${plan.ms.toFixed(0)} ms` : "–"],
  ["steps", plan ? `${plan.steps}` : "–"],
  ["checked clearance", plan ? `${(Math.min(...plan.clearance) * 1e3).toFixed(1)} mm` : "–"],
];

render(
  <Example
    name="ur10"
    live={{
      mount: (canvas, report, recording) => mount(canvas, (...now) => report(cells(...now)), recording, glb),
      hint: "drag the block or the start, orbit with the rest",
      caption: (
        <>
          The page runs <code>examples/ur10.ts</code>. Moving the block or the start stops the arm, and once they are
          still it plans again from scratch: one <code>CollisionScene.collides</code> call over 101 waypoints a step,
          then one over 2001 to check. It drives only a path that passes, drawn magenta where it is within 25 mm.
        </>
      ),
    }}
    caption={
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
    }
    needs={{ py: "robot_descriptions xacrodoc yourdfpy sympy scipy", ts: "three" }}
  >
    <Markdown text={site.intros.ur10} />
    <p class="credit">
      The arm is Universal Robots' UR10e description (BSD-3-Clause), and the gripper the Robotiq 2F-85 from
      a-price/robotiq_arg85_description (BSD): both as <code>robot_descriptions</code> fetches them.
    </p>
  </Example>,
  document.getElementById("root")!,
);
