// The reference: every public name as the stubs document it, then trimkit.wasm's exports
import { render } from "preact";
import { ApiEntry, Code, Layout, Markdown } from "../components";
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
      <h2>WebAssembly</h2>
      <p>
        <code>trimkit.wasm</code> is the same library as one {(site.wasm_bytes / 1e6).toFixed(1)} MB module, for hosts
        with no Python: the <a href="../">README</a> says where it runs and what it costs.
      </p>
      <p>
        The whole thing, from Node: <code>examples/boxes.mjs</code>
      </p>
      <Code code={site.sources["boxes.mjs"]} language="javascript" />
      <p>
        What follows is <code>src/wasm.cpp</code>'s own description.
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
