"""Authored science and structured controls for catalogue method articles."""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

import yaml

ARTICLES = Path(__file__).with_name("method_articles")
SCIENCE_FIELDS = ("purpose", "when_to_use", "principle", "mathematics")
IMPLEMENTATION_TEXT = re.compile(
    r"\b(?:n4m_\w+|N4M_[A-Z0-9_]+|N4ME|(?:cpp|bindings|benchmarks|parity|catalog)/[\w/.-]+"
    r"|(?:python3?|pytest|ctest)\s+(?:-m\s+|[\w./-]+/)|rerun command)\b"
)
PLACEHOLDER = re.compile(
    r"\b(?:missing description|not documented|description pending|todo|tbd)\b",
    re.IGNORECASE,
)


def article_path(method_id: str) -> Path:
    return ARTICLES / f"{method_id.partition('.')[0]}.yaml"


@cache
def _family(path: Path) -> dict[str, dict[str, Any]]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def article(method_id: str) -> dict[str, Any]:
    """Return the maintained article record keyed by stable catalogue ID."""
    return _family(article_path(method_id))[method_id]


def parameters(method: dict) -> list[dict]:
    """Read the public role controls, or the direct controls when no role exists.

    Catalog presets add the generated `preset` enum (catalog/scripts/generate_estimator_manifest.py).
    """
    estimator = method.get("estimator") or {}
    params = estimator.get("params") or method.get("params") or []
    presets = estimator.get("presets") or []
    if presets:
        choices = ["none", *(preset["id"] for preset in presets)]
        params = [*params, {"name": "preset", "type": "enum", "choices": choices, "default": "none"}]
    return params


def default_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _unset_in_signatures(param: dict) -> bool:
    """The bindings show no value for optional parameters and for a NaN default."""
    default = param.get("default")
    return default is not None and (bool(param.get("optional")) or default_text(default) == "NaN")


def _cell(value: str) -> str:
    return " ".join(value.splitlines()).replace("|", r"\|")


def parameter_table(method: dict, meanings: dict[str, str]) -> str:
    rows = ["| Parameter | Type | Default | Scientific meaning |", "|---|---|---|---|"]
    for param in parameters(method):
        name = param["name"]
        default = param.get("default", "—")
        # The catalogue writes some arrays as text. Quote literal strings and enumeration choices.
        if "default" in param and not (isinstance(default, str) and param["type"] not in ("enum", "string")):
            default = default_text(default)
        optional = " (optional)" if param.get("optional") else ""
        if "default" not in param and not optional:
            optional = " (required)"
        note = meanings.get(name, "")
        choices = param.get("choices") or param.get("values")
        if isinstance(choices, str):
            choices = yaml.safe_load(choices)
        if choices:
            note += " Values are " + ", ".join(f"`{value}`" for value in choices) + "."
        for key in ("min", "max"):
            if key in param:
                label = "Minimum" if key == "min" else "Maximum"
                note += f" {label} `{param[key]}`."
        rows.append(
            f"| `{name}` | `{_cell(param['type'])}`{optional} | `{_cell(default)}` | {_cell(note.strip())} |"
        )
    if len(rows) == 2:
        return "This operation has no declared tuning parameters."
    if any(_unset_in_signatures(param) for param in parameters(method)):
        rows.extend([
            "",
            "A parameter that a call leaves unset (`None` in Python, `NULL` in R) takes the default of this table.",
        ])
    return "\n".join(rows)


def parameter_notes(method: dict) -> str:
    """Preserve catalogue implementation and interface annotations outside science."""
    lines = []
    for param in parameters(method):
        if note := param.get("notes"):
            lines.append(f"- `{param['name']}` — {note}")
    return "\n".join(lines)


def _words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", text.casefold()))


def _malformed_math(text: str) -> bool:
    # Paired display delimiters and standard TeX environments are enough to
    # catch truncated blocks without pretending to evaluate a LaTeX expression.
    text = re.sub(r"```[^\n]*\n.*?\n```", "", text, flags=re.DOTALL)
    blocks = re.split(r"(?m)^[ \t]*\$\$[ \t]*$", text)
    if len(blocks) % 2 == 0:
        return True
    # MyST needs block separators to avoid treating a display as inline math.
    lines = text.splitlines()
    delimiters = [index for index, line in enumerate(lines) if line.strip() == "$$"]
    for start, end in zip(delimiters[::2], delimiters[1::2], strict=True):
        if (start > 0 and lines[start - 1].strip()) or (
            end + 1 < len(lines) and lines[end + 1].strip()
        ):
            return True
    for equation in blocks[1::2]:
        body = equation.strip()
        if not body or re.fullmatch(
            r"(?:[=<>+*/|\-\s]|\\(?:leq?|geq?|approx|neq))+", body
        ):
            return True
        braces = re.sub(r"\\[{}]", "", body)
        depth = 0
        for char in braces:
            depth += (char == "{") - (char == "}")
            if depth < 0:
                return True
        if depth:
            return True
        if re.search(r"(?m)^\s*(?:[-*] |#{1,6} )", body):
            return True
    outside = "\n".join(blocks[::2])
    if len(re.findall(r"(?<!\\)\$", outside)) % 2:
        return True
    inline = re.findall(r"(?<!\\)\$([^\n$]+)(?<!\\)\$", outside)
    if any(
        re.fullmatch(r"(?:[=<>+*/|\-\s]|\\(?:leq?|geq?|approx|neq))+", part)
        for part in inline
    ):
        return True
    environments = re.findall(r"\\(begin|end)\{([^}]+)\}", text)
    stack: list[str] = []
    for boundary, name in environments:
        if boundary == "begin":
            stack.append(name)
        elif not stack or stack.pop() != name:
            return True
    return bool(stack)


def quality_issues(method: dict, title: str, record: dict) -> list[str]:
    """Audit the authored content independently of templates and site assets."""
    issues = [
        f"missing {field}" for field in SCIENCE_FIELDS[:3] if not record.get(field)
    ]
    purpose = record.get("purpose", "")
    use = record.get("when_to_use", "")
    purpose_words = _words(purpose)
    title_words = _words(title)
    first_use = re.split(r"(?<=[.!?])\s+(?=[A-Z])", use, maxsplit=1)[0]
    if purpose_words and (
        purpose_words == _words(first_use)
        or purpose_words == title_words
        or (bool(title_words) and purpose_words == (*purpose_words[:1], *title_words))
    ):
        issues.append("purpose duplicates title or first use case")
    if purpose and (
        "\n" in purpose or len(re.split(r"(?<=[.!?])\s+(?=[A-Z])", purpose)) > 1
    ):
        issues.append("purpose must be one sentence")
    math = record.get("mathematics", "")
    if record.get("quantitative") and not math:
        issues.append("missing quantitative mathematics")
    for field in SCIENCE_FIELDS:
        value = record.get(field, "")
        if IMPLEMENTATION_TEXT.search(value):
            issues.append(f"{field} contains an implementation identifier")
        if PLACEHOLDER.search(value):
            issues.append(f"{field} contains a placeholder")
        if _malformed_math(value):
            issues.append(f"{field} contains malformed mathematics")
    meanings = record.get("parameters", {})
    controls = {param["name"]: param for param in parameters(method)}
    for name in sorted(meanings.keys() - controls.keys()):
        issues.append(f"unknown parameter {name}")
    for name, param in controls.items():
        note = meanings.get(name, "")
        if not note or PLACEHOLDER.search(note):
            issues.append(f"{name} has no scientific description")
        if IMPLEMENTATION_TEXT.search(note):
            issues.append(f"{name} contains an implementation identifier")
        if _malformed_math(note):
            issues.append(f"{name} contains malformed mathematics")
        if "default" in param:
            # Compare explicit prose defaults for named parameters and parameter notes.
            claim = r"\bdefaults?\s*(?:is\s+|to\s+|=\s*)?`?([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?|true|false|null)\b"
            scoped = [
                note,
                *(
                    match.group(1)
                    for field in SCIENCE_FIELDS
                    for match in re.finditer(
                        rf"`{re.escape(name)}`([^.!?\n]*)", record.get(field, "")
                    )
                ),
            ]
            for value in (
                val.lower()
                for line in scoped
                for val in re.findall(claim, line, re.IGNORECASE)
            ):
                if isinstance(param["default"], (int, float, bool)) and (
                    (default_text(param["default"]) != value)
                    and (
                        isinstance(param["default"], bool)
                        or not re.fullmatch(r"[-+\d.e]+", value)
                        or float(value) != param["default"]
                    )
                ):
                    issues.append(f"{name} contradicts its structured default")
                    break
    return issues
