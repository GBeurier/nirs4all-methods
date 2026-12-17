"""Present generated method Markdown in scientific reading order."""

from __future__ import annotations

import itertools
import json
import re
from functools import cache, partial
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt
from method_article import article, parameter_notes, parameter_table
from method_benchmark_tables import VALIDATION_SLOT
from method_examples import SOURCE, article_examples, binding_table, example_frame
from method_references import comparison_table, implementation_records

REPO = Path(__file__).resolve().parents[2]
MARKDOWN = MarkdownIt()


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
        return {
            "procedure": "hybrid_stepwise",
            **{k: v for k, v in options.items() if k != "profile"},
        }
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
        (
            "Defaults follow the paper where it specifies a rule. With `preset=none`, "
            "the parameter table gives the native conventions. A preset fixes package rules "
            "and can supply other defaults. Values equal to the catalogue default count as unset. "
            "Other explicit values override package defaults. Conflicts with fixed rules are refused."
        ),
        "",
        "| Preset | Reference | Fixed options | Package defaults |",
        "|---|---|---|---|",
    ]
    for preset in presets:
        fixed, defaults = (
            preset[key].strip("[]") or "—" for key in ("fixed", "defaults")
        )
        rows.append(
            f"| `{preset['id']}` | {preset['reference']} | `{fixed}` | `{defaults}` |"
        )
    return "\n".join(rows)


def _matching_settings(divergences: list[dict]) -> str:
    rows = []
    for entry in divergences:
        package = entry["implementation"]["package"]
        link = f"../divergence-register.html#{escape(entry['id'])}"
        assignments = []
        for key, value in compatibility_options(entry).items():
            options = value["one_of"] if isinstance(value, dict) else [value]
            values = " or ".join(
                escape(json.dumps(choice, ensure_ascii=False)) for choice in options
            )
            assignments.append(f"<code>{escape(key)} = {values}</code>")
        settings = "<br>".join(assignments) or "No matching option recorded"
        rows.append(
            f'<tr><th scope="row">{escape(package)}</th>'
            f'<td><a href="{link}">{escape(entry["aspect"])}</a></td><td>{settings}</td></tr>'
        )
    if not rows:
        return ""
    return (
        '<div class="method-scroll" tabindex="0" role="region" aria-label="Matching settings">'
        "<table><thead><tr><th>Package</th><th>Difference</th><th>Methods settings</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table></div>"
    )


@cache
def _header_declarations(header: str) -> dict[str, str]:
    source = (REPO / header).read_text(encoding="utf-8")
    return {
        match[1]: "\n".join(line.rstrip() for line in match[0].splitlines())
        for match in re.finditer(r"\bN4M_API\s+\w+\s+\**(n4m_\w+)\s*\([^;]*\);", source)
    }


def _c_interface(method: dict) -> str:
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
        for role_name, operation in (
            ("regressor", "predict"),
            ("classifier", "predict_labels"),
            ("transformer", "transform"),
            ("selector", "selected_indices"),
            ("selector", "transform"),
            ("sample_filter", "apply_mask"),
        ):
            if role_name in roles:
                symbols.append(f"n4m_estimator_{operation}")
        symbols.append("n4m_estimator_destroy")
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
    if not c_api:
        return ""
    links = " · ".join(
        f"[`{Path(h).name}`]({SOURCE}{h})" for h in dict.fromkeys(headers)
    )
    return f"Public headers · {links}\n\n```c\n{c_api}\n```"


def _html(markup: str) -> str:
    return f"```{{raw}} html\n{markup}\n```" if markup else ""


def _paper_list(text: str) -> str:
    """Keep Markdown citations intact and separate papers from background notes."""
    if text.startswith("- "):
        return text
    items = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        # Preserve initials, DOI punctuation and notes in parentheses. A few
        # records join two full author/year citations with "and".
        paragraph = " ".join(paragraph.splitlines())
        paragraph = re.sub(r"(https?://\S+)\. (?=[A-Z])", r"\1.\n", paragraph)
        parts = re.split(
            r"\n|; (?=[A-Z]|de Jong|antithetic|statsmodels|scikit-learn)"
            r"|(?<=\.) (?=Lê Cao,|The improved variant|The interventional value)"
            r"|(?:,|(?<=[0-9)])) and (?=[A-Z][^.;]{1,60} \(\d{4}\), \*)",
            paragraph,
        )
        for part in parts:
            if items and items[-1].count("(") > items[-1].count(")"):
                items[-1] += "; " + part
            elif part:
                items.append(part)
    return "\n".join(f"- {item}" for item in items)


def _details(title: str, *parts: str, expanded: bool = False) -> str:
    content = "\n\n".join(part.strip() for part in parts if part.strip())
    if not content:
        return ""
    options = ":class-container: method-detail"
    if expanded:
        options += "\n:open:"
    return f"::::{{dropdown}} {title}\n{options}\n\n{content}\n::::"


_developer = partial(_details, expanded=True)


# The nirs4all SDK is never an independent reference: drop its secondary
# bullets and the catalogue sentences that name it as one.
_SELF_SECONDARY = re.compile(r"^- Secondary: nirs4all\b.*\n(?:  .*\n)*", re.MULTILINE)
_SELF_SENTENCE = re.compile(
    r"(?:(?<=\. )|^)(?:(?!\. )[^\n])*?\bnirs4all \d+(?:\.\d+)+\b[^\n]*?\.(?: |$)",
    re.MULTILINE,
)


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
    api = sections.get("API and bindings") or sections.get("API surface", "")
    api, _, registry = api.partition("**Registry parity references**")
    signatures = [
        line.replace("Source signature:", "Python signature ·").replace(
            "**Signature:**", "**Python signature**"
        )
        for line in api.splitlines()
        if line.startswith(
            (
                "Source signature:",
                "**Signature:**",
                "**R (source-verified)",
                "**MATLAB / Octave (source-verified)",
            )
        )
    ]
    training_note = next(
        (p for p in api.split("\n\n") if p.startswith("The scikit-learn-compatible")),
        "",
    )
    qualification = _without_self_references(sections.get("Qualification", "") + "\n")
    catalog_note = _without_self_references(
        method.get("notes", "") or sections.get("Catalog note", "")
    )
    if catalog_note.startswith("Auto-discovered"):
        catalog_note = ""
    identifier = method["method_id"]
    examples = article_examples(method)
    files = [f"catalog/methods/{identifier}.yaml", *(method.get("tu") or [])]
    sources = " · ".join(f"[`{Path(path).name}`]({SOURCE}{path})" for path in files)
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
                _html(comparison_table(identifier, declaration)),
                _details("Papers and background", _paper_list(paper)),
                _details(
                    "Settings for matching other packages",
                    _html(_matching_settings(divergences)),
                ),
                "## Code examples",
                _aliases("API", "API and bindings", "API surface"),
                training_note,
                "This combination of estimators is available in Python."
                if len(examples) == 1
                else "",
                _html(example_frame(examples)),
                "## Validation",
                _aliases("Benchmarks"),
                _details(
                    "How to interpret these measurements",
                    science.get("validation", ""),
                    sections.get("Agreement at large smoothing penalties", ""),
                ),
                VALIDATION_SLOT,
                "## Developer details",
                _developer(
                    "Binding entry points and source",
                    _html(binding_table(examples)),
                    *signatures,
                    science.get("interface_notes", ""),
                ),
                _developer(
                    "Reference functions and versions",
                    _html(implementation_records(method, declaration)),
                    declaration.get("no_reference") or "",
                    science.get("reference_notes", ""),
                ),
                _developer("C interface (ABI) and public headers", _c_interface(method)),
                _developer(
                    "Implementation and source files",
                    sources,
                    science.get("implementation") or sections.get("Implementation", ""),
                    catalog_note,
                    parameter_notes(method),
                    sections.get("Sources and provenance", ""),
                ),
                _developer(
                    "Test protocols and provenance",
                    qualification,
                    registry_note,
                    registry.partition("\n")[2],
                ),
            ],
        )
    ) + "\n", missing
