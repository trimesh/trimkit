// The UR10 example: Python's plan, recorded
import { render } from "preact";
import { Markdown } from "../../components";
import site from "../../generated/site.json";
import { Example } from "../example";

const glb = new URL("../../../assets/ur10.glb", import.meta.url).href;

render(
  <Example
    name="ur10"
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
    needs={{ py: "robot_descriptions xacrodoc yourdfpy sympy scipy" }}
  >
    <Markdown text={site.intros.ur10} />
    <p class="credit">
      The arm is Universal Robots' UR10e description (BSD-3-Clause), and the gripper the Robotiq 2F-85 from
      a-price/robotiq_arg85_description (BSD): both as <code>robot_descriptions</code> fetches them.
    </p>
  </Example>,
  document.getElementById("root")!,
);
