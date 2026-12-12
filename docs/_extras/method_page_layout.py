"""Present generated method Markdown in scientific reading order."""

from __future__ import annotations

import itertools
import json
import re
from functools import cache
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt
from method_param_docs import lookup
from method_science_updates import current_science

REPO = Path(__file__).resolve().parents[2]
SOURCE = "https://github.com/GBeurier/nirs4all-methods/blob/main/"
MARKDOWN = MarkdownIt()
STATUS = {
    "equivalent": "Equivalent",
    "equivalent-on-domain": "Equivalent on a declared domain",
    "known-divergence": "Known divergence",
    "unqualified": "Unqualified",
}


def _sections(source: str) -> dict[str, str]:
    """Use block boundaries so headings inside code and HTML stay verbatim."""
    lines = source.splitlines()
    tokens = MARKDOWN.parse(source)
    headings = [
        (token.map[0], token.map[1], inline.content)
        for token, inline in itertools.pairwise(tokens)
        if token.type == "heading_open"
    ]
    sections = {}
    for (_, start, name), (end, _, _) in zip(
        headings, [*headings[1:], (len(lines), 0, "")], strict=True
    ):
        if lines[start - 1].startswith("# "):
            name = "Title"
        body = "\n".join(lines[start:end]).strip()
        body = re.split(r"\n(?:---\s*\n\s*)?_See also_:", "\n" + body, maxsplit=1)[
            0
        ].strip()
        sections[name] = body
    return sections


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def _aliases(*titles: str) -> str:
    return "\n".join(f'<span id="{_slug(title)}"></span>' for title in titles)


def _parameter_table(method: dict, page: str, original: str) -> str:
    role = method.get("estimator") or {}
    params = role.get("params") or method.get("params") or []
    if not params:
        return original or "This operation has no declared tuning parameters."
    existing = {}
    for row in original.splitlines():
        if match := re.match(r"^\|\s*`([^`]+)`\s*\|.*?\|.*?\|\s*(.*?)\s*\|$", row):
            name, note = match.groups()
            if note not in {
                "current public binding signature",
                "registry benchmark cell value",
            }:
                existing[name] = note
    rows = ["| Parameter | Type | Default | Scientific meaning |", "|---|---|---|---|"]
    for param in params:
        name = param["name"]
        default = (
            json.dumps(param["default"], ensure_ascii=False)
            if "default" in param
            else ("optional" if param.get("optional") else "required")
        )
        note = (
            param.get("description")
            or param.get("notes")
            or existing.get(name)
            or lookup(page, name)
        )
        qualifiers = []
        choices = param.get("choices") or param.get("values")
        if isinstance(choices, str):
            choices = [value.strip() for value in choices.strip("[]").split(",")]
        if choices:
            qualifiers.append("Values: " + ", ".join(f"`{value}`" for value in choices))
        for key, label in (("min", "Minimum"), ("max", "Maximum")):
            if key in param:
                qualifiers.append(f"{label} `{param[key]}`")
        meaning = " ".join(filter(None, (note, ". ".join(qualifiers))))
        meaning = meaning.replace("\n", " ").replace("|", r"\|")
        rows.append(
            f"| `{name}` | `{param['type']}` | `{default}` | {meaning or '—'} |"
        )
    return "\n".join(rows)


def _implementation_references(
    method: dict, declaration: dict, divergences: list[dict]
) -> str:
    primary = declaration.get("primary")
    references = (method.get("parity") or {}).get("references") or []
    lines = []
    for item in ([primary] if primary else []) + declaration.get("secondaries", []):
        name = item["implementation"]
        status = (
            item["basis"].replace("-", " ").capitalize()
            if item is primary
            else STATUS[item["status"]]
        )
        role = "Primary" if item is primary else "Secondary"
        version = f" · {item['version']}" if item.get("version") else ""
        notes = [
            item[key]
            for key in ("domain", "divergence", "note", "provenance")
            if item.get(key)
        ]
        lines.append(
            f"- **{role}** · {name}{version} ({item['language']}) · {status}"
            + (f"\n  \n  {' '.join(notes)}" if notes else "")
        )
    if not primary:
        lines.insert(
            0,
            declaration.get("no_reference")
            or "A primary reference has yet to be declared.",
        )
    if references:
        lines.extend(["", "#### Catalogue implementation records", ""])
        if isinstance(references, str):
            references = [references]
        for ref in references:
            if isinstance(ref, str):
                lines.append(f"- {ref}")
                continue
            library = ref["library"]
            if (url := ref.get("doi_or_url")) and url.startswith(
                ("http://", "https://")
            ):
                library = f"[{library}]({url})"
            version = f" {ref['version']}" if ref.get("version") else ""
            function = f" · `{ref['function']}`" if ref.get("function") else ""
            lines.append(f"- {library}{version}{function}")
    if divergences:
        identifier = method["method_id"]
        lines.extend(
            [
                "",
                "#### Divergence register",
                "",
                f'<p><a href="../divergence-register.html#{escape(identifier)}">All entries for this method</a></p>',
                "",
            ]
        )
        for entry in divergences:
            implementation = entry["implementation"]
            label = escape(f"{implementation['package']} · {entry['aspect']}")
            link = f'<a href="../divergence-register.html#{escape(entry["id"])}">{label}</a>'
            options = entry["native_compatibility"]
            text = (
                ", ".join(
                    f"`{key} = {json.dumps(value, ensure_ascii=False)}`"
                    for key, value in options.items()
                )
                if options
                else "No native compatibility option recorded."
            )
            lines.append(f"- {link} · {text}")
    return "\n".join(lines)


@cache
def _javascript_roles() -> dict[str, str]:
    source = (REPO / "bindings/js/src/estimatorRolesGenerated.ts").read_text(
        encoding="utf-8"
    )
    pairs = re.findall(r'NativeMethod\.register\("([^"]+)",\s*(\w+)\);', source)
    return dict(pairs)


@cache
def _header_declarations(header: str) -> dict[str, str]:
    source = (REPO / header).read_text(encoding="utf-8")
    return {
        match[1]: "\n".join(line.rstrip() for line in match[0].splitlines())
        for match in re.finditer(r"\bN4M_API\s+\w+\s+\**(n4m_\w+)\s*\([^;]*\);", source)
    }


def _api_additions(method: dict) -> str:
    role = method.get("estimator") or {}
    kind = role.get("kind")
    surface = method.get("c_surface")
    symbols = list(
        surface if isinstance(surface, list) else method.get("abi_symbols") or []
    )
    headers = list(method.get("headers") or [])
    if kind == "procedure":
        symbols.append("n4m_procedure_run")
    elif kind == "estimator":
        symbols.extend(["n4m_estimator_create", "n4m_estimator_fit"])
        roles = role.get("roles", "")
        if "transformer" in roles:
            symbols.append("n4m_estimator_transform")
        if "predictor" in roles:
            symbols.append("n4m_estimator_predict")
    if kind in {"estimator", "procedure"}:
        headers.append("cpp/include/n4m/estimator.h")
    declarations = {
        symbol: declaration
        for header in dict.fromkeys(headers)
        for symbol, declaration in _header_declarations(header).items()
    }
    c_api = "\n\n".join(
        declarations[symbol]
        for symbol in dict.fromkeys(symbols)
        if symbol in declarations
    )
    lines = []
    if c_api:
        lines.extend(["### C signatures", "", "```c", c_api, "```", ""])
        if kind in {"estimator", "procedure"}:
            lines.append(
                f"[Generic estimator and procedure headers]({SOURCE}cpp/include/n4m/estimator.h).\n"
            )
    if kind == "estimator":
        lines.extend(
            [
                (
                    "[R](../bindings/r.md) estimator: `n4m_constructor(method_id)(...)`, then "
                    "`n4m_estimator_fit(object, X, y = NULL, ...)`."
                ),
                "",
            ]
        )
    if kind == "procedure":
        lines.extend(
            [
                "[R](../bindings/r.md) procedure: `n4m_run(object, X, y = NULL, ...)`.",
                "",
                (
                    "[MATLAB / Octave](../bindings/matlab.md) procedure: "
                    "`n4m.procedure(method_id, X, params, reference, Y, aux, outputFormat)`."
                ),
                "",
            ]
        )
    lines.extend(["### JavaScript / WebAssembly", ""])
    if js_class := _javascript_roles().get(method["method_id"]):
        usage = f"new {js_class}(params)"
        if kind == "estimator":
            usage += ".fit(X, y?, inputs?)"
        elif kind == "procedure":
            usage += ".run(X, y?, inputs?)"
        lines.append(
            f"[`{usage}`]({SOURCE}bindings/js/src/estimatorRolesGenerated.ts) · "
            "[JavaScript binding guide](../bindings/js.md)."
        )
    else:
        lines.append(
            "[JavaScript binding guide](../bindings/js.md) lists the available entry points."
        )
    return "\n".join(lines)


def _principle_and_math(principle: str) -> tuple[str, str]:
    """Move equation-bearing paragraphs or lift their inline formulas verbatim."""
    if not principle:
        return "", ""
    split = re.search(r"\n\n(?=\$\$|\\begin\{)", principle)
    if split:
        start = split.start()
        prefix = principle[:start]
        if re.search(r"(?m)^[-*] ", prefix) or prefix.endswith((":", ",")):
            start = principle.find("\n\n")
        return principle[:start], principle[start:].lstrip()
    equations = re.findall(r"(?<!\$)\$(?!\$)([^$\n]*[=\\][^$\n]*)\$(?!\$)", principle)
    return principle, "\n\n".join(
        f"$$\n{equation}\n$$" for equation in dict.fromkeys(equations)
    )


def layout_method(
    source: str, entry: dict, method: dict, declaration: dict, divergences: list[dict]
) -> tuple[str, list[str]]:
    sections = _sections(source)
    release_source = current_science(method, sections)
    raw_description = sections.pop("Description", "")
    description = raw_description.split("\n\n", 1)[0]
    description_details = raw_description[len(description) :].strip()
    use = sections.pop("Appropriate uses", "")
    purpose = description or re.split(r"(?<=\.)\s+(?=[A-Z])", use, maxsplit=1)[0]
    if purpose and purpose[-1] not in ".!?":
        purpose += "."
    principle, mathematics = _principle_and_math(
        sections.pop("Mathematical principle", "")
    )
    paper = sections.pop("Bibliographic source", "")
    if not paper:
        paper = "\n\n".join(method.get("publications") or [])
    parameters = _parameter_table(method, entry["page"], sections.pop("Parameters", ""))
    api = sections.pop("API and bindings", "") or sections.pop("API surface", "")
    api, _, registry = api.partition("**Registry parity references**")
    if registry:
        registry = (
            "### Registry comparison profiles\n\n**Registry parity references**"
            + registry
        )
    qualification = sections.pop("Qualification", "")
    limits = sections.pop("Limits and validation", "")
    catalog_note = sections.pop("Catalog note", "")
    implementation = sections.pop("Implementation", "")
    provenance = sections.pop("Sources and provenance", "")
    generic_api = sections.pop("Generated generic procedure bindings", "")
    for heading in ("Title", "Explanations", "Benchmarks"):
        sections.pop(heading, None)
    missing = [
        field
        for field, value in (
            ("purpose", purpose),
            ("use cases", use),
            ("principle", principle),
            ("references", paper),
        )
        if not value
    ]
    return "\n\n".join(
        filter(
            None,
            [
                f"# {entry['name']}",
                _aliases("Description"),
                purpose,
                "## When to use",
                _aliases("Appropriate uses"),
                use,
                limits,
                "## Principle",
                _aliases("Explanations", "Mathematical principle"),
                principle,
                "## Mathematics",
                mathematics
                or "The mathematical procedure is described in the [principle](#principle).",
                "## Parameters",
                parameters,
                catalog_note,
                "## References and implementations",
                _aliases(
                    "Bibliographic source", "Implementation", "Sources and provenance"
                ),
                paper,
                "### Published and other reference implementations",
                _implementation_references(method, declaration, divergences),
                implementation,
                provenance,
                release_source,
                "## API",
                _aliases("API and bindings", "API surface"),
                api.strip(),
                generic_api,
                _api_additions(method),
                description_details,
                registry,
                "## Validation",
                _aliases("Benchmarks"),
                ("### Qualification\n\n" + qualification) if qualification else "",
                *[
                    f"### {heading}\n\n{body}"
                    for heading, body in sections.items()
                    if body
                ],
            ],
        )
    ) + "\n", missing
