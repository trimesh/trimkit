// The examples: each a Python script in examples/, and the same thing live on trimkit.wasm
import { render } from "preact";
import { Layout } from "../components";

const EXAMPLES = [
  {
    path: "ur10/",
    image: new URL("../../assets/ur10.webp", import.meta.url).href,
    title: "A UR10e, a cubby, and a block",
    text: "Motion planning as scipy on a B-spline, one batched collides call an evaluation. Live: drag the block and the arm plans again.",
  },
  {
    path: "rays/",
    image: new URL("../../assets/rays.png", import.meta.url).href,
    title: "Rays, and a field of spinning shapes",
    text: "Three BVHs built once, then one intersect call a frame wherever 64 spinning shapes are. Live: a ray tracer in the page.",
  },
];

render(
  <Layout root="../" here="examples/">
    <h1>Examples</h1>
    <p class="subtitle">
      Each is a Python script in examples/, and the same thing running in this page on trimkit.wasm.
    </p>
    {EXAMPLES.map((example) => (
      <figure>
        <a href={example.path}>
          <img src={example.image} alt={example.title} />
        </a>
        <figcaption>
          <a href={example.path}>{example.title}</a>. {example.text}
        </figcaption>
      </figure>
    ))}
  </Layout>,
  document.getElementById("root")!,
);
