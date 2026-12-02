// The reference: every public name as the stubs document it, then trimkit.wasm's exports
import { render } from "preact";
import { ApiEntry, Code, Layout, Prose } from "../components";
import site from "../generated/site.json";

const section = (doc: string) => doc.split(/\n\w[\w ]*\n-+\n/)[0];

function Reference() {
  return (
    <Layout root="../" here="api/">
      <h1>Reference</h1>
      <p class="subtitle">
        Every public name, from the docstrings its stubs carry. Every example here runs in the test suite.
      </p>
      {site.modules.map((module) => (
        <>
          <h2>
            <code>{module.name}</code>
          </h2>
          <Prose text={section(module.doc)} />
          {module.entries.map((entry) => (
            <ApiEntry entry={entry} />
          ))}
        </>
      ))}
      <h2>WebAssembly</h2>
      <p>
        <code>trimkit.wasm</code> is the same library as one {(site.wasm_bytes / 1e6).toFixed(1)} MB module, for hosts
        with no Python: a page, or any program that embeds a WebAssembly runtime. What follows is{" "}
        <code>src/wasm.cpp</code>'s own description.
      </p>
      <Prose text={site.wasm.header.split("\n").slice(1).join("\n")} />
      {site.wasm.exports.map((e) => (
        <section class="entry" id={e.name}>
          <Code code={e.signature} language="cpp" />
          <Prose text={e.doc} />
        </section>
      ))}
    </Layout>
  );
}

render(<Reference />, document.getElementById("root")!);
