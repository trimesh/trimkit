// The front page: the README as its author wrote it, what every name does, and every library bound
import { render } from "preact";
import { Layout, Markdown } from "./components";
import site from "./generated/site.json";

const webp = new URL("../assets/ur10.webp", import.meta.url).href;
// the README's own words, its title set as the page's, and the figure after its first section
const [opening, rest] = site.readme.replace(/^# trimkit\s*/, "").split(/(?=^### Motivation)/m);

function Front() {
  return (
    <Layout root="" here="">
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
      <h2>What it does</h2>
      <table>
        <tbody>
          {site.modules.flatMap((module) =>
            module.entries
              .filter((entry) => entry.kind !== "method" && entry.kind !== "property")
              .map((entry) => (
                <tr>
                  <td>
                    <a href={`api/#${entry.name}`}>
                      <code>{entry.name}</code>
                    </a>
                  </td>
                  <td>{entry.summary}</td>
                </tr>
              )),
          )}
        </tbody>
      </table>
      <h2>References</h2>
      <p>Every library is vendored at a pinned commit, built from source, and fuzzed where trimkit binds it.</p>
      <table>
        <thead>
          <tr>
            <th>library</th>
            <th>bound by</th>
            <th>license</th>
            <th>commit</th>
          </tr>
        </thead>
        <tbody>
          {site.upstreams.map((upstream) => (
            <tr>
              <td>
                <a href={upstream.url}>{upstream.repo}</a>
              </td>
              <td>{upstream.parts.join(", ") || "every part"}</td>
              <td>{upstream.license}</td>
              <td>
                <a href={`${upstream.url}/tree/${upstream.commit}`}>
                  <code>{upstream.commit.slice(0, 7)}</code>
                </a>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Layout>
  );
}

render(<Front />, document.getElementById("root")!);
