// The abstract: what trimkit is, from its module docstring, and what it does, from every name's
import { render } from "preact";
import { Code, Layout, Prose } from "./components";
import site from "./generated/site.json";

const webp = new URL("../assets/ur10.webp", import.meta.url).href;
const [main] = site.modules;
// a numpydoc docstring's text before its first section
const abstract = main.doc.split(/\n\w[\w ]*\n-+\n/)[0];
const built = main.doc.split("Built from:")[1]?.trim().replace(/\.$/, "").split(", ") ?? [];

function Abstract() {
  return (
    <Layout root="" here="">
      <h1>
        trim<em>kit</em>
      </h1>
      <p class="subtitle">
        Collisions, rays, triangulation, decomposition, atlases, simplification, compression and SVG paths: from Python,
        or from a {(site.wasm_bytes / 1e6).toFixed(1)} MB WebAssembly module.
      </p>
      <div class="abstract">
        <span class="label">Abstract</span>
        <Prose text={abstract} />
      </div>
      <h2>Install</h2>
      <Code code="pip install trimkit" language="bash" />
      <span class="note">
        One stable-ABI wheel per platform, for every CPython from 3.12 on. Its only dependency is numpy.
      </span>
      <figure class="wide">
        <a href="ur10/">
          <img src={webp} alt="A UR10e arm reaching into a cubby around a block" />
        </a>
        <figcaption>
          A UR10e plans into a cubby in 30 ms with one <code>CollisionScene.collides</code> call an evaluation. The{" "}
          <a href="ur10/">example</a> runs live in the browser too, on trimkit.wasm.
        </figcaption>
      </figure>
      <h2>What it does</h2>
      <table>
        <tbody>
          {site.modules.flatMap((module) =>
            module.entries
              .filter((entry) => !entry.name.includes(".") || entry.name.startsWith("exchange."))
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
      <p class="references">
        Every library is vendored at a pinned commit, built from source, and fuzzed where we bind it:{" "}
        {built.map((name, i) => (
          <>
            {i > 0 && ", "}
            <code>{name}</code>
          </>
        ))}
        .
      </p>
    </Layout>
  );
}

render(<Abstract />, document.getElementById("root")!);
