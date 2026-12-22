// The examples: each a script in examples/, in Python and as much else as it is written in
import { render } from "preact";
import { Layout } from "../components";
import { EXAMPLES } from "./example";

render(
  <Layout here="examples/">
    <h1>Examples</h1>
    <p class="subtitle">
      Each is a script in examples/, in Python, and in TypeScript and Rust where it is written in them too.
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
