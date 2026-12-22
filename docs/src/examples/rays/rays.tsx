// The rays example: a field of spinning shapes traced live on trimkit.wasm, beside the frame Python traced
import { render } from "preact";
import { Example, type Cell } from "../example";
import { mount, type Stats } from "./demo";

const cells = (s: Stats): Cell[] => [
  ["intersect", `${s.ms.toFixed(1)} ms`, true],
  ["rays / s", `${(s.rays / s.ms / 1e3).toFixed(1)} M`, true],
  ["rays", s.rays.toLocaleString()],
  ["hits", s.hits.toLocaleString()],
];

render(
  <Example
    name="rays"
    live={{
      mount: (canvas, report) => mount(canvas, (s) => report(cells(s))),
      hint: "drag to orbit",
      caption: (
        <>
          Every pixel's ray against 64 shapes, each spinning about its own axis: the page runs{" "}
          <code>examples/rays.ts</code>'s <code>render</code> in a worker every frame, one{" "}
          <code>RayScene.intersect</code> call with the shapes where they are now.
        </>
      ),
    }}
    caption={
      <>
        <code>examples/rays.py</code> traces the same field one second in, at 960 by 540, on every core.
      </>
    }
    needs={{ py: "trimesh pillow", ts: "three" }}
  >
    <p>
      A <code>RayScene</code> builds each mesh's BVH once, and every query places its own instances: which mesh, and
      where. Nothing is stored between queries, so there is no scene to update when things move. Animating 64 shapes
      costs only the next query's matrices.
    </p>
    <span class="note">
      Instances sit under a top-level BVH built from exactly the arrays a query passes, and a scene remembers the last
      one, so asking again with the same arrays costs only comparing them.
    </span>
    <p>
      <b>TypeScript</b> traces the field in this page on trimkit.wasm, one ray per pixel, every frame. The other tabs
      show the frame <code>examples/rays.py</code> traced. The TypeScript and Rust make the same shapes with{" "}
      <code>contour</code> rather than trimesh's primitives, so their face counts differ.
    </p>
  </Example>,
  document.getElementById("root")!,
);
