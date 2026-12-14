"""Present generated method Markdown in scientific reading order."""

from __future__ import annotations

import itertools
import json
import re
from functools import cache
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt
from method_article import article, parameter_notes, parameter_table
from sdk_campaign import self_reference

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


def compatibility_options(entry: dict) -> dict:
    """Translate historical witness settings to current estimator controls."""
    options = entry["native_compatibility"] or {}
    if entry["id"] == "ga-leardi-stock-backward-frequency":
        return {"procedure": "hybrid_stepwise", **{k: v for k, v in options.items() if k != "profile"}}
    return options


def _preset_table(method: dict) -> str:
    presets = (method.get("estimator") or {}).get("presets", [])
    if not presets:
        return ""
    rows = [
        '<span id="presets"></span>',
        "",
        "### Reference presets",
        "",
        "Defaults follow the paper where it specifies a rule. With `preset=none`, "
        "the parameter table gives the native conventions. A preset fixes package rules "
        "and can supply other defaults. Values equal to the catalogue default count as unset. "
        "Other explicit values override package defaults. Conflicts with fixed rules are refused.",
        "",
        "| Preset | Reference | Fixed options | Package defaults |",
        "|---|---|---|---|",
    ]
    for preset in presets:
        fixed, defaults = (preset[key].strip("[]") or "—" for key in ("fixed", "defaults"))
        rows.append(f"| `{preset['id']}` | {preset['reference']} | `{fixed}` | `{defaults}` |")
    return "\n".join(rows)


def _implementation_references(
    method: dict, declaration: dict, divergences: list[dict]
) -> str:
    primary = declaration.get("primary")
    references = (method.get("parity") or {}).get("references") or []
    lines = []
    primaries = ([primary] if primary else []) + declaration.get("additional_primaries", [])
    for item in primaries + declaration.get("secondaries", []):
        name = item["implementation"]
        if self_reference(item["id"], name):
            continue
        status = (
            item["basis"].replace("-", " ").capitalize()
            if item in primaries
            else STATUS[item["status"]]
        )
        role = "Primary" if item in primaries else "Secondary"
        if item.get("modes") == ["cli"]:
            role += " · CLI-only"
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
            if self_reference(ref if isinstance(ref, str) else ref["library"]):
                continue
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
            options = compatibility_options(entry)
            assignments = []
            for key, value in (options or {}).items():
                alternatives = value["one_of"] if isinstance(value, dict) else [value]
                assignments.append(
                    " or ".join(
                        f"`{key} = {json.dumps(choice, ensure_ascii=False)}`"
                        for choice in alternatives
                    )
                )
            text = ", ".join(assignments) or "No native compatibility option recorded."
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


# The nirs4all SDK is never an independent reference: drop its secondary
# bullets and the catalogue sentences that name it as one.
_SELF_SECONDARY = re.compile(r"^- Secondary: nirs4all\b.*\n(?:  .*\n)*", re.MULTILINE)
_SELF_SENTENCE = re.compile(r"(?:(?<=\. )|^)(?:(?!\. )[^\n])*?\bnirs4all \d+(?:\.\d+)+\b[^\n]*?\.(?: |$)", re.MULTILINE)


def _without_self_references(text: str) -> str:
    return _SELF_SENTENCE.sub("", _SELF_SECONDARY.sub("", text)).strip()


def layout_method(
    source: str, entry: dict, method: dict, declaration: dict, divergences: list[dict]
) -> tuple[str, list[str]]:
    sections = _sections(source)
    science = article(method["method_id"])
    purpose = science["purpose"]
    use = science["when_to_use"]
    principle = science["principle"]
    mathematics = science.get("mathematics", "")
    paper = science.get("references") or sections.get("Bibliographic source", "")
    if not paper:
        paper = "\n\n".join(method.get("publications") or [])
    parameters = science.get("direct_parameters") or parameter_table(
        method, science.get("parameters", {})
    )
    description = sections.get("Description", "")
    registry_note = "\n".join(
        line
        for line in description.splitlines()
        if line.startswith("> **Registry note**")
    )
    # Older checked-in Markdown retains these headings for as long as it is
    # used as the input for binding and reference sections.
    for heading in (
        "Description",
        "Appropriate uses",
        "Mathematical principle",
        "Limits and validation",
        "Purpose",
        "When to use",
        "Principle",
        "Mathematics",
        "Parameters",
        "Presets",
        "Bibliographic source",
    ):
        sections.pop(heading, None)
    api = sections.pop("API and bindings", "") or sections.pop("API surface", "")
    api, _, registry = api.partition("**Registry parity references**")
    if registry:
        registry = (
            "### Registry comparison profiles\n\n**Registry parity references**"
            + registry
        )
    qualification = _without_self_references(sections.pop("Qualification", "") + "\n")
    catalog_note = _without_self_references(
        method.get("notes", "") or sections.get("Catalog note", "")
    )
    sections.pop("Catalog note", None)
    if catalog_note.startswith("Auto-discovered"):
        catalog_note = ""
    implementation = science.get("implementation") or sections.pop("Implementation", "")
    sections.pop("Implementation", None)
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
                "## Principle",
                _aliases("Explanations", "Mathematical principle"),
                principle,
                ("## Mathematics\n\n" + mathematics) if mathematics else "",
                "## Parameters",
                parameters,
                _preset_table(method),
                "## References and implementations",
                _aliases(
                    "Bibliographic source", "Implementation", "Sources and provenance"
                ),
                paper,
                "### Published and other reference implementations",
                _implementation_references(method, declaration, divergences),
                implementation,
                provenance,
                science.get("reference_notes", ""),
                ("### Catalogue notes\n\n" + catalog_note) if catalog_note else "",
                "## API",
                _aliases("API and bindings", "API surface"),
                api.strip(),
                generic_api,
                _api_additions(method),
                science.get("interface_notes", ""),
                ("### Catalogue parameter notes\n\n" + notes)
                if (notes := parameter_notes(method))
                else "",
                "## Validation",
                _aliases("Benchmarks"),
                science.get("validation", ""),
                registry_note,
                registry,
                ("### Qualification\n\n" + qualification) if qualification else "",
                *[
                    f"### {heading}\n\n{body}"
                    for heading, body in sections.items()
                    if body
                ],
            ],
        )
    ) + "\n", missing
