// The rays example: a field of spinning shapes traced live on trimkit.wasm, beside the frame Python traced
import { render } from "preact";
import { Example, type Cell } from "../example";
import { mount, type Stats } from "./demo";
import recording from "url:../../../assets/rays.json";

const image = new URL("../../../assets/rays.png", import.meta.url).href;
const cells = (s: Stats): Cell[] => [
  ["intersect", `${s.ms.toFixed(1)} ms`, true],
  ["rays / s", `${(s.rays / s.ms / 1e3).toFixed(1)} M`, true],
  ["rays", s.rays.toLocaleString()],
  ["hits", s.hits.toLocaleString()],
];

render(
  <Example
    title="Rays, and a field of spinning shapes"
    subtitle="Three BVHs built once, and one intersect call a frame wherever the shapes are."
    live={{
      mount: (canvas, report) => mount(canvas, (s) => report(cells(s))),
      hint: "drag to orbit",
      caption: (
        <>
          Every pixel's ray against 64 shapes, each spinning about its own axis: <code>demo.ts</code> calls{" "}
          <code>RayScene.intersect</code> once a frame with the shapes where they are now, and shades each hit by its
          face's normal.
        </>
      ),
      sources: ["rays/demo.ts"],
    }}
    recorded={{
      image,
      output: fetch(recording)
        .then((r) => r.json())
        .then((d) => d.output),
      caption: (
        <>
          <code>examples/rays.py</code> traces the same field one second in, at 960 by 540, on every core.
        </>
      ),
      source: "rays.py",
      install: "pip install trimkit trimesh pillow",
    }}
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
      <b>WASM</b> traces the field in this page, one ray per pixel, every frame. <b>Python</b> is{" "}
      <code>examples/rays.py</code> as it ran.
    </p>
  </Example>,
  document.getElementById("root")!,
);
