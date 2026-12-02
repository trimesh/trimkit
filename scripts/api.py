"""
Render the public API from the generated stubs into README.md, between the
`<!-- api:start -->` and `<!-- api:end -->` markers.

The stubs are generated from the compiled extension by `nanobind.stubgen`, so
the C++ bindings stay the one description of the API: this only reformats
them, as one table of every public name with its docstring's summary over the
call its numpydoc `Examples` section makes, or an enum's members. Every
callable's docstring must have `Parameters` matching its signature, a `Returns`
section and an `Examples` section assigning exactly those names, or rendering
fails.

`write` rewrites the README block (`uv run scripts generate`), and `check`
fails if it is stale (`uv run scripts stubs`).

Standard library only.
"""

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

from builder import ROOT, load, pyproject

STUBS = ROOT / "src" / "trimkit"
WASM = ROOT / "src" / "wasm.cpp"
DOCS = ROOT / "docs"
# each example the docs record, by what they recorded of it (docs/record.py)
EXAMPLES = {DOCS / "assets" / f"{name}.json": ROOT / "examples" / f"{name}.py" for name in ("ur10", "rays")}
# the README's own words, above the line its generated part starts at
OWN_WORDS = "## // Claude Slop"
README = ROOT / "README.md"
START, END = "<!-- api:start -->", "<!-- api:end -->"


def sections(doc: str) -> dict[str, str]:
    # a numpydoc docstring's sections by title, the summary under ""
    parts = re.split(r"^(\w[\w ]*)\n-+\n", doc, flags=re.M)
    return {"": parts[0], **dict(zip(parts[1::2], parts[2::2], strict=True))}


def items(text: str) -> list[dict[str, str]]:
    # a numpydoc list: `name : type` lines, each over its indented description
    found: list[dict[str, str]] = []
    for line in text.splitlines():
        if line and not line[0].isspace():
            name, _, kind = line.partition(" :")
            found.append({"name": name.strip(), "type": kind.strip(), "text": ""})
        elif found and line.strip():
            found[-1]["text"] = (found[-1]["text"] + " " + line.strip()).strip()
    return found


def returns(doc: str, name: str) -> str:
    """
    The result names from a numpydoc `Returns` section, as `a, b, c`: every
    documented callable must name what it returns.
    """
    if "Returns" not in sections(doc):
        raise ValueError(f"{name}: its docstring has no Returns section")
    names = [item["name"] for item in items(sections(doc)["Returns"])]
    if not names:
        raise ValueError(f"{name}: its Returns section names nothing")
    return ", ".join(names)


def check_parameters(function: ast.FunctionDef, doc: str, name: str) -> None:
    """
    The numpydoc `Parameters` section names exactly the signature's arguments,
    in order: the docs and the binding can't drift apart.
    """
    arguments = function.args
    expected = [a.arg for a in [*arguments.args, *arguments.kwonlyargs] if a.arg != "self"]
    documented = [item["name"] for item in items(sections(doc).get("Parameters", ""))]
    if documented != expected:
        raise ValueError(f"{name}: its docstring documents {documented} but its signature takes {expected}")


def check_documented(
    function: ast.FunctionDef, name: str, constructor: bool, documentation: str | None = None
) -> None:
    # Parameters match the signature, and all but a constructor name what they
    # return, which their example assigns: doctests run it, so the names can't drift
    doc = (documentation if constructor else ast.get_docstring(function)) or ""
    check_parameters(function, doc, name)
    if not constructor:
        documented = returns(doc, name)
        if not example(doc, name).startswith(f"{documented} = "):
            raise ValueError(f"{name}: its example must assign `{documented} = `, what Returns names")


def first_line(doc: str | None) -> str:
    # the summary paragraph, however it wraps
    return " ".join((doc or "").strip().split("\n\n")[0].split())


def example(doc: str, name: str) -> str:
    """
    The call an `Examples` section makes: its first `>>>` line calling `name`
    (a method or property by its own name), else its first naming it. Every
    public callable has one.
    """
    match = re.search(r"Examples\n-+\n(.*)", doc, re.S)
    lines = [line[4:] for line in (match[1] if match else "").splitlines() if line.startswith(">>> ")]
    own = re.escape(name.rsplit(".", 1)[-1])
    named = [c for c in lines if re.search(rf"\b{own}\(", c)] or [
        c for c in lines if re.search(rf"\b{own}\b", c)
    ]
    if not named:
        raise ValueError(f"{name}: its docstring has no Examples section calling it")
    return named[0]


def attributes(doc: str) -> dict[str, str]:
    # a numpydoc Attributes section: each name and its description, one line
    return {item["name"]: item["text"] for item in items(sections(doc).get("Attributes", ""))}


def row(name: str, summary: str, detail: str) -> str:
    return f"| `{name}` | {summary}<br>`{detail}` |"


def signature(function: ast.FunctionDef) -> list[dict]:
    # each argument by name, its default as written, and whether it's keyword-only
    arguments = function.args
    positional = [a for a in arguments.args if a.arg != "self"]
    defaults = [None] * (len(positional) - len(arguments.defaults)) + list(arguments.defaults)
    return [
        {"name": a.arg, "default": None if d is None else ast.unparse(d), "keyword": keyword}
        for keyword, pairs in (
            (False, zip(positional, defaults, strict=True)),
            (True, zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)),
        )
        for a, d in pairs
    ]


def entry(name: str, kind: str, doc: str, detail: str, function: ast.FunctionDef | None = None) -> dict:
    # one public name: what the README's row shows (summary, detail), and the
    # rest of its docstring as the site shows it
    parts = sections(doc)
    return {
        "name": name,
        "kind": kind,
        "summary": first_line(doc),
        "detail": detail,
        "doc": parts[""].strip(),
        "signature": signature(function) if function else None,
        "parameters": items(parts.get("Parameters", "")),
        "returns": items(parts.get("Returns", "")),
        "examples": parts.get("Examples", "").strip(),
    }


def entries(path, prefix: str) -> list[dict]:
    # every callable, method, enum and described name a stub file holds, checked
    tree = ast.parse(path.read_text())
    module = ast.get_docstring(tree) or ""
    found = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            doc = ast.get_docstring(node) or ""
            check_documented(node, node.name, False)
            found.append(entry(prefix + node.name, "function", doc, example(doc, node.name), node))
        elif isinstance(node, ast.ClassDef) and any(ast.unparse(b).endswith("IntEnum") for b in node.bases):
            doc = ast.get_docstring(node) or ""
            members = [n.targets[0].id for n in node.body if isinstance(n, ast.Assign)]
            members += [n.target.id for n in node.body if isinstance(n, ast.AnnAssign)]
            found.append(entry(prefix + node.name, "enum", doc, ", ".join(members)))
            found[-1]["members"] = [{"name": m, "text": attributes(doc).get(m, "")} for m in members]
        elif isinstance(node, ast.ClassDef):
            doc = ast.get_docstring(node) or ""
            init = next(
                (n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None
            )
            if init:
                check_documented(init, node.name, True, doc)
            found.append(entry(prefix + node.name, "class", doc, example(doc, node.name), init))
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and not method.name.startswith("_"):
                    name = f"{node.name}.{method.name}"
                    method_doc = ast.get_docstring(method) or ""
                    check_documented(method, name, False)
                    kind = (
                        "property"
                        if any(ast.unparse(d) == "property" for d in method.decorator_list)
                        else "method"
                    )
                    found.append(entry(prefix + name, kind, method_doc, example(method_doc, name), method))
    # names that are no callable, which the module's Attributes section describes:
    # all but the submodule and the classes already above
    classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    for name, text in attributes(module).items():
        if name != "exchange" and name not in classes:
            found.append(entry(prefix + name, "attribute", text, example(module, name)))
    return found


def render() -> str:
    lines = ["| `trimkit.` | what it is |", "|---|---|"]
    for found in entries(STUBS / "__init__.pyi", "") + entries(STUBS / "exchange.pyi", "exchange."):
        lines.append(row(found["name"], found["summary"], found["detail"]))
    return "\n".join(lines) + "\n"


def block() -> str:
    note = "<!-- generated by `uv run scripts generate` from the docstrings: don't edit -->"
    return f"{START}\n{note}\n\n## API\n\n{render()}{END}"


def updated(text: str) -> str:
    if START not in text or END not in text:
        raise ValueError(f"README.md has no {START} ... {END} markers")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    return before + block() + after


def write() -> None:
    README.write_text(updated(README.read_text()))


def check() -> None:
    text = README.read_text()
    if updated(text) != text:
        sys.exit("README.md's API summary is stale: run `uv run scripts generate`")


def wasm_exports() -> dict:
    """
    trimkit.wasm's contract and exports as src/wasm.cpp documents them: its
    header comment, and each export's C signature under the comment above
    it. An export with no comment fails.
    """
    text = WASM.read_text()
    header = "\n".join(line[3:] for line in text.split("\n#include", 1)[0].splitlines())
    exports = []
    for match in re.finditer(r"((?:^//[^\n]*\n)*)^TRIMKIT_WASM_EXPORT\((\w+)\)\s*([^{]*?)\s*\{", text, re.M):
        comment = [line[3:] for line in match[1].splitlines() if not line.startswith(("// --", "// NOLINT"))]
        if not comment:
            raise ValueError(f"src/wasm.cpp: export {match[2]} has no comment above it")
        exports.append({"name": match[2], "signature": " ".join(match[3].split()), "doc": " ".join(comment)})
    return {"header": header, "exports": exports}


def check_recorded() -> None:
    # the docs' recordings are of the examples as they are now: one changed
    # since is recorded again (`python docs/record.py`)
    for recorded, example in EXAMPLES.items():
        if json.loads(recorded.read_text())["sha256"] != hashlib.sha256(example.read_bytes()).hexdigest():
            stale = f"{recorded.relative_to(ROOT)} records an older {example.relative_to(ROOT)}"
            sys.exit(f"{stale}: run docs/record.py")


def site(directory: Path, module: Path) -> None:
    """
    Everything the docs site shows of the code, as `directory/site.json`:
    the README's own words, each module's docstring and entries, trimkit.wasm's
    exports and size (`module`), every library it binds, and the examples'
    sources, read as the page shows them.
    """
    check_recorded()
    modules = [
        {
            "name": name,
            "doc": ast.get_docstring(ast.parse(path.read_text())) or "",
            "entries": entries(path, prefix),
        }
        for name, path, prefix in (
            ("trimkit", STUBS / "__init__.pyi", ""),
            ("trimkit.exchange", STUBS / "exchange.pyi", "exchange."),
        )
    ]
    demos = DOCS / "src" / "examples"
    sources = {example.name: example.read_text() for example in EXAMPLES.values()}
    sources |= {path.relative_to(demos).as_posix(): path.read_text() for path in sorted(demos.glob("*/*.ts"))}
    # each library compiled in, with the parts that bind it
    manifest = load()
    upstreams = [
        {
            "name": upstream.name,
            "repo": upstream.repo,
            "url": f"https://{upstream.host}/{upstream.repo}",
            "commit": upstream.commit,
            "license": upstream.spdx,
            "parts": [part.name for part in manifest.parts.values() if upstream in part.upstreams],
        }
        for upstream in manifest.compiled_in
    ]
    data = {
        "version": pyproject()["project"]["version"],
        "readme": README.read_text().split(OWN_WORDS)[0],
        "upstreams": upstreams,
        "modules": modules,
        "wasm": wasm_exports(),
        "wasm_bytes": module.stat().st_size,
        "sources": sources,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "site.json").write_text(json.dumps(data, indent=1))
