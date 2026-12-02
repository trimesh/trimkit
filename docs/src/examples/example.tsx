// What every example page is: its words, then one figure with a `WASM` tab running it live on trimkit.wasm
// beside a `Python` tab of what examples/*.py made, then the source of whichever shows
import type { ComponentChildren } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { Code, Layout, Source, Tabs } from "../components";
import site from "../generated/site.json";

export type Cell = [name: string, value: string, hot?: boolean];
export interface Live {
  // run the demo in `canvas`, reporting through `report`, and answer how to pause it
  mount: (canvas: HTMLCanvasElement, report: (cells: Cell[]) => void) => Promise<(pause: boolean) => void>;
  hint: string;
  caption: ComponentChildren;
  sources: (keyof typeof site.sources)[];
}
export interface Recorded {
  image: string;
  output: Promise<string>;
  caption: ComponentChildren;
  source: keyof typeof site.sources;
  install: string;
}

// the live demo and its numbers, or where the browser can't run it, what Python recorded
function Running({
  live,
  recorded,
  onPause,
}: {
  live: Live;
  recorded: Recorded;
  onPause: (pause: (p: boolean) => void) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [cells, setCells] = useState<Cell[]>([]);
  const [failed, setFailed] = useState<string>();
  useEffect(() => {
    live
      .mount(canvas.current!, setCells)
      .then(onPause)
      .catch((error) => setFailed(String(error)));
  }, []);
  if (failed)
    return (
      <>
        <img src={recorded.image} alt="what Python recorded" />
        <p class="note">
          This browser can't run trimkit.wasm ({failed}): it needs WebAssembly exception handling, in Chrome 137,
          Firefox 131 or Safari 18.4 and later. This is what Python recorded.
        </p>
      </>
    );
  return (
    <>
      <div class="stage">
        <canvas ref={canvas} />
        <span class="hint">{live.hint}</span>
      </div>
      <div class="stats">
        {cells.map(([name, value, hot]) => (
          <div>
            <b class={hot ? "hot" : ""}>{value}</b>
            <span>{name}</span>
          </div>
        ))}
      </div>
    </>
  );
}

function Output({ recorded }: { recorded: Recorded }) {
  const [output, setOutput] = useState("");
  useEffect(() => void recorded.output.then(setOutput), []);
  return (
    <>
      <img src={recorded.image} alt="what Python recorded" />
      <pre>{output}</pre>
    </>
  );
}

export function Example(props: {
  title: string;
  subtitle: string;
  children: ComponentChildren;
  live: Live;
  recorded: Recorded;
}) {
  const [tab, setTab] = useState("WASM");
  const pause = useRef<(pause: boolean) => void>();
  const { live, recorded } = props;
  return (
    <Layout root="../../" here="examples/">
      <h1>{props.title}</h1>
      <p class="subtitle">{props.subtitle}</p>
      {props.children}
      <figure class="wide">
        <Tabs
          initial="WASM"
          onShow={(name) => (setTab(name), pause.current?.(name !== "WASM"))}
          tabs={[
            ["WASM", () => <Running live={live} recorded={recorded} onPause={(p) => (pause.current = p)} />],
            ["Python", () => <Output recorded={recorded} />],
          ]}
        />
        <figcaption>{tab === "WASM" ? live.caption : recorded.caption}</figcaption>
      </figure>
      {tab === "WASM" ? (
        live.sources.map((name) => (
          <>
            <h3>
              <code>{name}</code>
            </h3>
            <Source code={site.sources[name]} language="typescript" />
          </>
        ))
      ) : (
        <>
          <h3>
            <code>examples/{recorded.source}</code>
          </h3>
          <Code code={recorded.install} language="bash" />
          <Code code={site.sources[recorded.source]} language="python" />
        </>
      )}
    </Layout>
  );
}
