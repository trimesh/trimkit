// The examples: each a Python script in examples/, and the same thing live on trimkit.wasm
import { render } from "preact";
import { Layout } from "../components";
import { EXAMPLES } from "./example";

render(
  <Layout here="examples/">
    <h1>Examples</h1>
    <p class="subtitle">
      Each is a Python script in examples/, and the same thing running in this page on trimkit.wasm.
    </p>
    {Object.entries(EXAMPLES).map(([name, example]) => (
      <figure>
        <a href={`${name}/`}>
          <img src={example.image} alt={example.title} />
        </a>
        <figcaption>
          <a href={`${name}/`}>{example.title}</a>. {example.blurb}
        </figcaption>
      </figure>
    ))}
  </Layout>,
  document.getElementById("root")!,
);
