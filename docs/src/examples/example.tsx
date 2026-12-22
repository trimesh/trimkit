// What every example page is: its words, then one figure of what examples/*.py made, beside a `WASM` tab
// running it live on trimkit.wasm where there is one, then its source in every language it is written in
import type { ComponentChildren } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { Layout, Sources, Tabs } from "../components";
import ur10 from "url:../../assets/ur10.json";
import rays from "url:../../assets/rays.json";

// every example: its title, a line on it, the picture Python made and the json docs/record.py wrote
export const EXAMPLES = {
  ur10: {
    title: "A UR10e, a cubby, and a block",
    blurb: "Motion planning as scipy on a B-spline, one batched collides call an evaluation, recorded as a glTF.",
    image: new URL("../../assets/ur10.webp", import.meta.url).href,
    recording: ur10,
  },
  rays: {
    title: "Rays, and a field of spinning shapes",
    blurb:
      "Three BVHs built once, then one intersect call a frame wherever 64 spinning shapes are. Live: a ray tracer in the page.",
    image: new URL("../../assets/rays.png", import.meta.url).href,
    recording: rays,
  },
};

export type Cell = [name: string, value: string, hot?: boolean];
export interface Live {
  // run the demo in `canvas`, reporting through `report`, and answer how to pause it
  mount: (canvas: HTMLCanvasElement, report: (cells: Cell[]) => void) => Promise<(pause: boolean) => void>;
  hint: string;
  caption: ComponentChildren;
}

// what Python made: its picture, and what it printed
function Output({ image, recording }: { image: string; recording: Promise<any> }) {
  const [output, setOutput] = useState("");
  useEffect(() => void recording.then((data) => setOutput(data.output)), []);
  return (
    <>
      <img src={image} alt="what Python recorded" />
      <pre>{output}</pre>
    </>
  );
}

// the live demo and its numbers, or where the browser can't run it, what Python recorded
function Running({
  live,
  image,
  recording,
  onPause,
}: {
  live: Live;
  image: string;
  recording: Promise<any>;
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
        <p class="note">
          This browser can't run trimkit.wasm ({failed}): it needs WebAssembly exception handling, in Chrome 137,
          Firefox 131 or Safari 18.4 and later. This is what Python recorded.
        </p>
        <Output image={image} recording={recording} />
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

export function Example(props: {
  name: keyof typeof EXAMPLES;
  children: ComponentChildren;
  live?: Live;
  // what Python's figure is
  caption: ComponentChildren;
  // what each language's file imports beside trimkit, by its extension
  needs?: { [extension: string]: string };
}) {
  const { title, blurb, image, recording: url } = EXAMPLES[props.name];
  const { live } = props;
  // the recording, fetched once for both tabs
  const [recording] = useState(() => fetch(url).then((r) => r.json()));
  const [tab, setTab] = useState(live ? "WASM" : "Python");
  const pause = useRef<(pause: boolean) => void>(undefined);
  const recorded = () => <Output image={image} recording={recording} />;
  return (
    <Layout here={`examples/${props.name}/`}>
      <h1>{title}</h1>
      <p class="subtitle">{blurb}</p>
      {props.children}
      <figure class="wide">
        {live ? (
          <Tabs
            shown={tab}
            onShow={(name) => (setTab(name), pause.current?.(name !== "WASM"))}
            tabs={[
              [
                "WASM",
                () => <Running live={live} image={image} recording={recording} onPause={(p) => (pause.current = p)} />,
              ],
              ["Python", recorded],
            ]}
          />
        ) : (
          recorded()
        )}
        <figcaption>{live && tab === "WASM" ? live.caption : props.caption}</figcaption>
      </figure>
      <Sources name={props.name} needs={props.needs} />
    </Layout>
  );
}
