// What every page shares: the masthead and footer, code, tabs, figures, and
// one API entry as the reference shows it
import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/400-italic.css";
import "@fontsource/newsreader/500.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./site.scss";
import hljs from "highlight.js/lib/core";
import bash from "highlight.js/lib/languages/bash";
import cpp from "highlight.js/lib/languages/cpp";
import python from "highlight.js/lib/languages/python";
import typescript from "highlight.js/lib/languages/typescript";
import { marked } from "marked";
import type { ComponentChildren } from "preact";
import { useEffect, useRef, useState } from "preact/hooks";
import site from "./generated/site.json";

hljs.registerLanguage("python", python);
hljs.registerLanguage("typescript", typescript);
hljs.registerLanguage("bash", bash);
hljs.registerLanguage("cpp", cpp);

const logo = new URL("./logo.svg", import.meta.url).href;
export const version = site.version;
export type Entry = (typeof site.modules)[number]["entries"][number];

const PAGES = [
  ["", "README"],
  ["api/", "Reference"],
  ["examples/", "Examples"],
] as const;

// a page of the site, `root` the way back to its top
export function Layout({ root, here, children }: { root: string; here: string; children: ComponentChildren }) {
  return (
    <div class="page">
      <header class="masthead">
        <img class="mark" src={logo} alt="" />
        <a class="name" href={root || "./"}>
          trimkit
        </a>
        <nav>
          {PAGES.map(([path, name]) => (
            <a href={root + path || "./"} aria-current={path === here ? "page" : undefined}>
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
        trimkit {version} · MIT · <a href="https://github.com/trimesh/trimkit">github.com/trimesh/trimkit</a>
      </footer>
    </div>
  );
}

// docstring prose: paragraphs and `- ` lists, with `code` set as code
const inline = (text: string) =>
  text.split(/`([^`]+)`/).map((part, i) => (i % 2 ? <code>{part}</code> : part.replace(/\s+/g, " ")));
export function Prose({ text }: { text: string }) {
  return (
    <>
      {text
        .split(/\n\s*\n/)
        .filter((p) => p.trim())
        .map((paragraph) =>
          /^\s*- /.test(paragraph) ? (
            <ul>
              {paragraph
                .split(/^\s*- /m)
                .filter((item) => item.trim())
                .map((item) => (
                  <li>{inline(item)}</li>
                ))}
            </ul>
          ) : (
            <p>{inline(paragraph)}</p>
          ),
        )}
    </>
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
  initial,
  onShow,
}: {
  tabs: [string, () => ComponentChildren][];
  initial: string;
  onShow?: (name: string) => void;
}) {
  const [shown, setShown] = useState(initial);
  const [made, setMade] = useState([initial]);
  const show = (name: string) => (setShown(name), setMade([...new Set([...made, name])]), onShow?.(name));
  return (
    <>
      <div class="tabs" role="tablist">
        {tabs.map(([name]) => (
          <button role="tab" aria-selected={name === shown} onClick={() => show(name)}>
            {name}
          </button>
        ))}
      </div>
      {tabs.map(([name, panel]) => made.includes(name) && <div hidden={name !== shown}>{panel()}</div>)}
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
      <Prose text={entry.doc} />
      {list("Parameters", entry.parameters)}
      {list("Returns", entry.returns)}
      {"members" in entry &&
        list(
          "Members",
          (entry.members as { name: string; text: string }[]).map((m) => ({ ...m, type: "" })),
        )}
      {entry.examples && <Code code={entry.examples.replace(/^ {0,4}/gm, "")} language="python" />}
    </section>
  );
}

// source as a reader sees it: each `// #region boilerplate: what` folded shut under its name, the rest open
export function Source({ code, language }: { code: string; language: string }) {
  const parts = code.split(/^[ \t]*\/\/ #region ([^\n]*)\n([\s\S]*?)^[ \t]*\/\/ #endregion\n/m);
  return (
    <>
      {parts.map((part, i) =>
        i % 3 === 0 ? (
          part.trim() && <Code code={part.replace(/^\n+/, "")} language={language} />
        ) : i % 3 === 2 ? (
          <details class="fold">
            <summary>
              {parts[i - 1]} · {part.trimEnd().split("\n").length} lines
            </summary>
            <Code code={part} language={language} />
          </details>
        ) : null,
      )}
    </>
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
