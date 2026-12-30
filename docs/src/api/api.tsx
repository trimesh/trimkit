// The reference: every public name as the stubs document it, then the C door TypeScript and Rust call
import { render } from "preact";
import { ApiEntry, Code, Layout, Markdown, Sources } from "../components";
import site from "../generated/site.json";

function Reference() {
  return (
    <Layout here="api/">
      <h1>Reference</h1>
      <p class="subtitle">
        Every public name, from the docstrings its stubs carry. Every example here runs in the test suite.
      </p>
      {site.modules.map((module) => (
        <>
          <h2>
            <code>{module.name}</code>
          </h2>
          <Markdown text={module.doc} />
          {module.entries.map((entry) => (
            <ApiEntry entry={entry} />
          ))}
        </>
      ))}
      <h2>TypeScript and Rust</h2>
      <p>
        The same library from TypeScript, as <code>trimkit.wasm</code>, one {(site.wasm_bytes / 1e6).toFixed(1)} MB
        WebAssembly module, and from Rust, compiled into the crate: each name is Python's, in camelCase in TypeScript.
        The <a href="https://github.com/trimesh/trimkit#rust-typescript-and-webassembly">README</a> says where each runs
        and what it costs. The same few lines in each:
      </p>
      <Sources name="boxes" />
      <p>
        Both call trimkit's C door, <code>src/door.cpp</code>, whose own description follows.
      </p>
      <Markdown text={site.wasm.header} />
      {site.wasm.exports.map((e) => (
        <section class="entry" id={e.name}>
          <Code code={e.signature} language="cpp" />
          <Markdown text={e.doc} />
        </section>
      ))}
    </Layout>
  );
}

render(<Reference />, document.getElementById("root")!);
