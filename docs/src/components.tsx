// What every page shares: the masthead and footer, code, tabs, figures, and
// one API entry as the reference shows it
import "@fontsource-variable/source-serif-4/opsz.css";
import "@fontsource-variable/source-serif-4/opsz-italic.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./site.scss";
import hljs from "highlight.js/lib/core";
import bash from "highlight.js/lib/languages/bash";
import cpp from "highlight.js/lib/languages/cpp";
import python from "highlight.js/lib/languages/python";
import rust from "highlight.js/lib/languages/rust";
import typescript from "highlight.js/lib/languages/typescript";
import { marked } from "marked";
import type { ComponentChildren } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import site from "./generated/site.json";

hljs.registerLanguage("python", python);
hljs.registerLanguage("typescript", typescript);
hljs.registerLanguage("bash", bash);
hljs.registerLanguage("cpp", cpp);
hljs.registerLanguage("rust", rust);

const logo = new URL("./logo.svg", import.meta.url).href;
type Entry = (typeof site.modules)[number]["entries"][number];

const PAGES = [
  ["", "README"],
  ["api/", "Reference"],
  ["examples/", "Examples"],
] as const;

// a page of the site at `here`, its path from the top, the masthead marking the section it is in
export function Layout({ here, children }: { here: string; children: ComponentChildren }) {
  const root = "../".repeat(here.split("/").length - 1),
    section = here.replace(/\/.*/, "/");
  return (
    <div class="page">
      <header class="masthead">
        <img class="mark" src={logo} alt="" />
        <a class="name" href={root || "./"}>
          trimkit
        </a>
        <nav>
          {PAGES.map(([path, name]) => (
            <a href={root + path || "./"} aria-current={path === section ? "page" : undefined}>
              {name}
            </a>
          ))}
          <a class="github" href="https://github.com/trimesh/trimkit">
            GitHub
          </a>
        </nav>
      </header>
      {children}
      <footer>
        trimkit {site.version} · MIT · <a href="https://github.com/trimesh/trimkit">github.com/trimesh/trimkit</a>
      </footer>
    </div>
  );
}

export function Code({ code, language }: { code: string; language: string }) {
  return (
    <pre>
      <code class="hljs" dangerouslySetInnerHTML={{ __html: hljs.highlight(code.trimEnd(), { language }).value }} />
    </pre>
  );
}

// tabs whose panels all stay mounted, the hidden ones only hidden, each made
// the first time it shows
export function Tabs({
  tabs,
  shown,
  onShow,
}: {
  tabs: [string, () => ComponentChildren][];
  shown: string;
  onShow: (name: string) => void;
}) {
  const made = useRef(new Set<string>()).current.add(shown);
  return (
    <>
      <div class="tabs" role="tablist">
        {tabs.map(([name]) => (
          <button role="tab" aria-selected={name === shown} onClick={() => onShow(name)}>
            {name}
          </button>
        ))}
      </div>
      {tabs.map(([name, panel]) => made.has(name) && <div hidden={name !== shown}>{panel()}</div>)}
    </>
  );
}

// one name of the API: its signature, prose, parameters, returns and examples
export function ApiEntry({ entry }: { entry: Entry }) {
  // the call as Python spells it: defaults written out, a `*` before the keyword-only
  const args = (entry.signature ?? []).map((a) => a.name + (a.default ? `=${a.default}` : ""));
  const keywords = (entry.signature ?? []).findIndex((a) => a.keyword);
  if (keywords >= 0) args.splice(keywords, 0, "*");
  const call = entry.signature ? `(${args.join(", ")})` : "";
  const list = (title: string, items: { name: string; type: string; text: string }[]) =>
    items.length > 0 && (
      <>
        <div class="label">{title}</div>
        <dl>
          {items.map((item) => (
            <>
              <dt>
                <code>{item.name}</code>
              </dt>
              <dd>
                <span class="type">{item.type}</span> {item.text}
              </dd>
            </>
          ))}
        </dl>
      </>
    );
  return (
    <section class="entry" id={entry.name}>
      <div class="signature">
        <span class="kind">{entry.kind}</span>
        <span class="name">{entry.name}</span>
        {call}
      </div>
      <Markdown text={entry.doc} />
      {list("Parameters", entry.parameters)}
      {list("Returns", entry.returns)}
      {list("Members", entry.members)}
      {entry.examples && <Code code={entry.examples.replace(/^ {0,4}/gm, "")} language="python" />}
    </section>
  );
}

// each language an example is written in: its extension, its tab, its highlighting, and how to get trimkit for it
const LANGUAGES = [
  ["py", "Python", "python", "pip install trimkit"],
  ["ts", "TypeScript", "typescript", "npm install @trimesh/trimkit"],
  ["rs", "Rust", "rust", "cargo add trimkit"],
] as const;

// an example's source, the one `// #region boilerplate: what` it may have folded shut under its name
function Source({ code, language }: { code: string; language: string }) {
  const [before, what, folded, after] = code.split(/^\/\/ #region ([^\n]*)\n([\s\S]*?)^\/\/ #endregion\n/m);
  if (folded === undefined) return <Code code={code} language={language} />;
  return (
    <>
      <Code code={before} language={language} />
      <details class="fold">
        <summary>
          {what} ({folded.trimEnd().split("\n").length} lines)
        </summary>
        <Code code={folded} language={language} />
      </details>
      <Code code={after.replace(/^\n+/, "")} language={language} />
    </>
  );
}

// examples/`name` in every language it is written in, a tab each: its figure, if the page has one, then what it
// needs (`needs` names what else a language's file imports, beside trimkit) and its source
export function Sources({
  name,
  needs = {},
  first = "py",
  figure,
  onShow,
}: {
  name: string;
  needs?: { [extension: string]: string };
  first?: string;
  figure?: (extension: string) => ComponentChildren;
  onShow?: (extension: string) => void;
}) {
  const sources: { [file: string]: string } = site.sources;
  const written = LANGUAGES.filter(([extension]) => `${name}.${extension}` in sources);
  const [shown, setShown] = useState(first);
  return (
    <Tabs
      shown={written.find(([extension]) => extension === shown)![1]}
      onShow={(tab) => {
        const [extension] = written.find(([, title]) => title === tab)!;
        setShown(extension);
        onShow?.(extension);
      }}
      tabs={written.map(([extension, tab, language, install]) => [
        tab,
        () => (
          <>
            {figure?.(extension)}
            <Code code={[install, needs[extension]].filter(Boolean).join(" ")} language="bash" />
            <h3>
              <code>
                examples/{name}.{extension}
              </code>
            </h3>
            <Source code={sources[`${name}.${extension}`]} language={language} />
          </>
        ),
      ])}
    />
  );
}

// markdown as written, its code blocks highlighted
export function Markdown({ text }: { text: string }) {
  const element = useRef<HTMLDivElement>(null);
  useEffect(
    () => element.current!.querySelectorAll("pre code").forEach((code) => hljs.highlightElement(code as HTMLElement)),
    [text],
  );
  return (
    <div ref={element} class="markdown" dangerouslySetInnerHTML={{ __html: marked.parse(text, { async: false }) }} />
  );
}
