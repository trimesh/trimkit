// The front page: the README as its author wrote it, and the UR10 beside it
import { render } from "preact";
import { Layout, Markdown } from "./components";
import site from "./generated/site.json";

const webp = new URL("../assets/ur10.webp", import.meta.url).href;
// the README's own words, its title set as the page's, and the figure after its first section
const [opening, rest] = site.readme.replace(/^# trimkit\s*/, "").split(/(?=^### Motivation)/m);

function Front() {
  return (
    <Layout here="">
      <h1>
        trim<span class="kit">kit</span>
      </h1>
      <Markdown text={opening} />
      <figure class="wide">
        <a href="examples/ur10/">
          <img src={webp} alt="A UR10e arm reaching into a cubby around a block" />
        </a>
        <figcaption>
          A UR10e plans into a cubby with one <code>CollisionScene.collides</code> call an evaluation. The{" "}
          <a href="examples/">examples</a> run live in the browser too, on trimkit.wasm.
        </figcaption>
      </figure>
      <Markdown text={rest} />
    </Layout>
  );
}

render(<Front />, document.getElementById("root")!);
