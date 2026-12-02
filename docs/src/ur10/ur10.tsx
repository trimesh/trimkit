// The UR10 example: Python's plan, recorded, beside the same planner live on trimkit.wasm
import { signal } from "@preact/signals";
import { render } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { Code, Layout, Tabs } from "../components";
import site from "../generated/site.json";
import { mount, type Stats } from "./demo";
import recording from "url:../../assets/ur10.json";

const webp = new URL("../../assets/ur10.webp", import.meta.url).href;
const glb = new URL("../../assets/ur10.glb", import.meta.url).href;
const recorded = fetch(recording).then((r) => r.json());
const stats = signal<Stats | undefined>(undefined);
let paused: ((pause: boolean) => void) | undefined;

// the live demo, or where the browser can't run it, what Python recorded
function Live() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [failed, setFailed] = useState<string>();
  useEffect(() => {
    mount(canvas.current!, (s) => (stats.value = s))
      .then((pause) => (paused = pause))
      .catch((error) => setFailed(String(error)));
  }, []);
  if (failed)
    return (
      <>
        <img src={webp} alt="The UR10's plan, recorded" />
        <p class="note">
          This browser can't run trimkit.wasm ({failed}): it needs WebAssembly exception handling, in Chrome 137,
          Firefox 131 or Safari 18.4 and later. This is the plan Python recorded.
        </p>
      </>
    );
  return (
    <>
      <div class="stage">
        <canvas ref={canvas} />
        <span class="hint">drag the block · orbit with the rest</span>
      </div>
      <Panel />
    </>
  );
}

// what the planner and the physics just did
function Panel() {
  const [rate, setRate] = useState(0);
  const last = useRef({ queries: 0, at: performance.now() });
  useEffect(() => {
    const tick = setInterval(() => {
      const now = performance.now(),
        queries = stats.value?.queries ?? 0;
      setRate(((queries - last.current.queries) * 1000) / (now - last.current.at));
      last.current = { queries, at: now };
    }, 500);
    return () => clearInterval(tick);
  }, []);
  const s = stats.value,
    plan = s?.plan;
  // null from Python, Infinity from here: nothing came within the clearance at all
  const checked =
    plan?.checked == null || plan.checked === Infinity ? "clear" : `${(plan.checked * 1e3).toFixed(1)} mm`;
  const cells: [string, string, boolean?][] = [
    ["plan", plan ? `${plan.ms.toFixed(0)} ms` : "…", true],
    ["evaluations", plan ? `${plan.evaluations}` : "…"],
    ["pairs / s", plan?.pairs ? `${((plan.evaluations * plan.pairs) / plan.ms / 1e3).toFixed(1)} M` : "…", true],
    ["dense check", plan ? checked : "…"],
    ["block queries / s", rate.toFixed(0)],
    ["contacts", `${s?.contacts ?? 0}`, (s?.contacts ?? 0) > 0],
    ["module", `${(site.wasm_bytes / 1e6).toFixed(1)} MB`],
    ["status", s?.status ?? "loading"],
  ];
  return (
    <div class="stats">
      {cells.map(([name, value, hot]) => (
        <div>
          <b class={hot ? "hot" : ""}>{value}</b>
          <span>{name}</span>
        </div>
      ))}
    </div>
  );
}

function Recorded() {
  const [output, setOutput] = useState("");
  useEffect(() => void recorded.then((data) => setOutput(data.output)), []);
  return (
    <>
      <img src={webp} alt="The UR10's plan, recorded" />
      <pre>{output}</pre>
    </>
  );
}

function Example() {
  const [tab, setTab] = useState("WASM");
  const show = (name: string) => (setTab(name), paused?.(name !== "WASM"));
  return (
    <Layout root="../" here="ur10/">
      <h1>A UR10e, a cubby, and a block</h1>
      <p class="subtitle">Planning as scipy on a B-spline, with one batched collision query an evaluation.</p>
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
        <b>WASM</b> runs that planner in this page, on trimkit.wasm. Drag the block: it falls and slides against
        everything else, from a <code>collides</code> call every physics step, and when it settles the arm plans to grip
        it where it landed. <b>Python</b> is <code>examples/ur10.py</code> itself, as it ran.
      </p>
      <figure class="wide">
        <Tabs
          initial="WASM"
          onShow={show}
          tabs={[
            ["WASM", () => <Live />],
            ["Python", () => <Recorded />],
          ]}
        />
        <figcaption>
          {tab === "WASM" ? (
            <>
              The planner and the block's physics in this page: <code>demo.ts</code> plays a plan and drops the block,
              and <code>replan.ts</code> plans anew. The tool's path is bone where it is clear and magenta where it
              comes within 25 mm.
            </>
          ) : (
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
          )}
        </figcaption>
      </figure>
      {tab === "WASM" ? (
        <>
          <h2>
            <code>demo.ts</code>
          </h2>
          <span class="note">Delete the two marked lines and the arm plays Python's plan: nothing else changes.</span>
          <Code code={site.sources["demo.ts"]} language="typescript" />
          <h2>
            <code>replan.ts</code>
          </h2>
          <Code code={site.sources["replan.ts"]} language="typescript" />
        </>
      ) : (
        <>
          <h2>
            <code>examples/ur10.py</code>
          </h2>
          <Code code="pip install trimkit robot_descriptions xacrodoc yourdfpy sympy scipy" language="bash" />
          <Code code={site.sources["ur10.py"]} language="python" />
        </>
      )}
      <p class="note">
        The arm is Universal Robots' UR10e description (BSD-3-Clause), and the gripper the Robotiq 2F-85 from
        a-price/robotiq_arg85_description (BSD): both as <code>robot_descriptions</code> fetches them.
      </p>
    </Layout>
  );
}

render(<Example />, document.getElementById("root")!);
