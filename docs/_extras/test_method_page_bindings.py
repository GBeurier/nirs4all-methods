"""Compare the entry points and parameter tables of the method pages with each binding.

The source checks read the bindings without loading native code. The import checks
need a library of the current ABI (``N4M_LIB_PATH``) and are skipped without one.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import math
import re
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path

import pytest
from build_methods import parse_methods_catalog
from method_article import parameters
from method_examples import article_examples
from method_examples_r_matlab import _bindings
from public_api_docs import scan_public_api

ROOT = Path(__file__).resolve().parents[2]
PAGES = sorted((ROOT / "docs/methods").glob("*.md"))
CATALOG = {m["method_id"]: m for m in parse_methods_catalog(ROOT / "catalog/methods")}
ROLES = {key: method for key, method in CATALOG.items() if method.get("estimator")}

Defaults = dict[str, object]
REQUIRED = object()


def _value(value: object) -> object:
    """Compare numbers, arrays and enumerations across notations."""
    if isinstance(value, (list, tuple)):
        return tuple(_value(item) for item in value)
    if isinstance(value, (bool, str)) or value is None or value is REQUIRED:
        return value
    return "NaN" if math.isnan(value) else float(value)


def _table(page: str) -> dict[str, tuple[str, bool]]:
    """Read name, default and the optional mark of the first parameter table."""
    head = r"^\| (?:Parameter|Name) \| Type \| Default \|.*\n\|[-|]+\n((?:\|.*\n)*)"
    row = r"^\| `\**(\w+)` \| `[^`]*`( \(optional\))?(?: \(required\))? \| `([^`]*)` \|"
    match = re.search(head, page, re.MULTILINE)
    if match is None:
        return {}
    rows = re.findall(row, match[1], re.MULTILINE)
    assert len(rows) == match[1].count("\n")
    return {name: (default, bool(optional)) for name, optional, default in rows}


def _from_source(module: str, name: str) -> Defaults:
    symbol = _api().get(module, name)
    assert symbol is not None, f"{module}.{name} is not public"
    return {
        p.name: ast.literal_eval(p.default) if p.default is not None else REQUIRED if p.required else None
        for p in symbol.parameters
    }


def _from_package(module: str, name: str) -> Defaults:
    _package()
    signature = inspect.signature(getattr(importlib.import_module(module), name))
    open_ended = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    return {
        key: p.default if p.default is not p.empty else None if p.kind in open_ended else REQUIRED
        for key, p in signature.parameters.items()
    }


@cache
def _api():
    return scan_public_api()


def _package() -> None:
    source = str(ROOT / "bindings/python/src")
    if source not in sys.path:
        sys.path.insert(0, source)
    try:
        importlib.import_module("n4m")
    except (ImportError, OSError) as error:
        pytest.skip(f"no n4m library of this ABI: {str(error).splitlines()[0]}")


@pytest.mark.parametrize("signature", [_from_source, _from_package])
def test_python_import_has_the_parameters_of_the_page(signature: Callable[[str, str], Defaults]) -> None:
    """The first import of a page accepts each parameter of its table, with its default."""
    checked, problems = 0, []
    for path in PAGES:
        page = path.read_text(encoding="utf-8")
        generated = "**Python (source-verified):**" in page
        entry = re.search(r"^```python\nfrom (n4m[\w.]*) import (\w+)$", page, re.MULTILINE)
        if not generated:
            continue
        assert entry, f"{path.name}: no Python import"
        expected, table = signature(*entry.groups()), _table(page)
        if entry[2] in {"SPXYFold", "SPXYGroupFold"}:
            # Python exposes a shorthand for a choice in the shared y_metric row.
            assert expected.pop("x_only") is False
            assert "y_metric" in table
            assert re.search(r"^\| `y_metric` .*?`x_only=True`", page, re.MULTILINE)
        if entry[2] == "moment_stack":  # passes its settings to the estimator
            expected.pop("kwargs")
            expected |= signature(entry[1], "MomentStack")
        checked += 1
        if table.keys() != expected.keys():
            problems.append(f"{path.name}: names {sorted(table.keys() ^ expected.keys())}")
        for name in table.keys() & expected.keys():
            text, optional = table[name]
            default = expected[name]
            if text in {"—", "required"}:
                same = default is None or default is REQUIRED
            else:
                shown = json.loads(text) if entry[1] == "n4m.roles" else ast.literal_eval(text)
                # The signature leaves optional parameters and NaN defaults unset.
                unset = default is None and (optional or _value(shown) == "NaN")
                same = unset or _value(default) == _value(shown)
            if not same:
                problems.append(f"{path.name}: {name} page {text} signature {default}")
    assert checked >= len(CATALOG)
    assert not problems, "\n".join(problems)


def test_python_statements_of_the_pages_import() -> None:
    """Every ``from n4m`` line and inline import of every page names something public."""
    _package()
    missing = set()
    for path in PAGES:
        for module, names in re.findall(r"from (n4m[\w.]*) import ([\w, ]+)", path.read_text(encoding="utf-8")):
            for name in re.split(r", *", names.strip()):
                if not hasattr(importlib.import_module(module), name):
                    missing.add(f"{path.name}: {module}.{name}")
    assert not missing, sorted(missing)


def _r_default(text: str | None) -> object:
    if text in {None, "NULL"}:
        return None
    if text.startswith("c("):
        return tuple(_r_default(item.strip()) for item in text[2:-1].split(",") if item.strip())
    if text in {"TRUE", "FALSE"}:
        return text == "TRUE"
    return json.loads(text) if text.startswith('"') else float(text.rstrip("L"))


def _javascript_defaults(source: str, name: str) -> Defaults:
    body = re.search(rf"^export interface {name}Params \{{\n(.*?)^\}}", source, re.MULTILINE | re.DOTALL)
    fields = re.findall(r"/\*\*(.*?)\*/\s*(\w+)\??:", body[1], re.DOTALL) if body else []
    values = {field: re.search(r"Default (.*)\.\s*$", note.strip()) for note, field in fields}
    return {field: json.loads(match[1]) if match else None for field, match in values.items()}


def test_r_and_javascript_take_the_parameters_of_the_table() -> None:
    """One table serves all languages, so R and JavaScript need the same names and defaults."""
    constructors, _, r, _ = _bindings()
    javascript = (ROOT / "bindings/js/src/estimatorRolesGenerated.ts").read_text(encoding="utf-8")
    classes = dict(re.findall(r'NativeMethod\.register\("([^"]+)",\s*(\w+)\);', javascript))
    problems = []
    for key, method in ROLES.items():
        table = {p["name"]: p for p in parameters(method)}
        sources = {
            "R": {p.name: _r_default(p.default) for p in r.get(constructors[key]).parameters},
            "JavaScript": _javascript_defaults(javascript, classes[key]),
        }
        for language, found in sources.items():
            labelled = method["estimator"]["kind"] == "estimator" and method["estimator"].get("x_required") is False
            if language == "R" and labelled:
                for fit_input in ("data", "kernels", "weights", "tables", "knot.points"):
                    assert found.pop(fit_input) is None
            if found.keys() != table.keys():
                problems.append(f"{key} {language}: names {sorted(found.keys() ^ table.keys())}")
            for name in found.keys() & table.keys():
                param = table[name]
                shown = param.get("default")
                if isinstance(shown, str) and param["type"] not in ("enum", "string"):
                    shown = json.loads(shown)
                unset = found[name] is None and (param.get("optional") or _value(shown) == "NaN")
                if not unset and _value(found[name]) != _value(shown):
                    problems.append(f"{key} {language}: {name} table {shown} binding {found[name]}")
    assert not problems, "\n".join(problems)


def test_pages_show_the_examples_of_their_method() -> None:
    """No later text pass changes a name in an example."""
    coverage = (ROOT / "docs/methods/coverage.md").read_text(encoding="utf-8")
    pages = dict(re.findall(r"^\| `([^`]+)` \| \[[^]]+\]\(([^)]+)\)", coverage, re.MULTILINE))
    assert pages.keys() == CATALOG.keys()
    changed = [
        f"{name}: {example['language']}"
        for key, name in pages.items()
        for page in [(ROOT / "docs/methods" / name).read_text(encoding="utf-8")]
        for example in article_examples(CATALOG[key])
        if example["code"] not in page or f"[`{example['declaration']}`]" not in page
    ]
    assert not changed, changed


def test_r_examples_call_exported_functions() -> None:
    """Each n4m function called in an R example is an export of the package."""
    namespace = (ROOT / "bindings/r/n4m/NAMESPACE").read_text(encoding="utf-8")
    exports = set(re.findall(r"^export\(([\w.]+)\)", namespace, re.MULTILINE))
    called = {
        name
        for method in CATALOG.values()
        for example in article_examples(method) if example["lexer"] == "r"
        for name in re.findall(r"\b(n4m_\w+)\(", example["code"])
    }
    assert called and called <= exports, called - exports


def test_example_calls_set_parameters_of_the_table() -> None:
    """The options written in each example exist, with the setter of their type in Rust."""
    for key, method in ROLES.items():
        types = {p["name"]: p["type"] for p in parameters(method)}
        code = {example["lexer"]: example["code"] for example in article_examples(method)}
        call = next(
            node for node in ast.walk(ast.parse(code["python"]))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id[0].isupper()
        )
        if method["estimator"]["kind"] == "estimator" and method["estimator"].get("x_required") is False:
            r_call = code["r"].split("fit <- ")[1].split("data =")[0]
        else:
            r_call = code["r"].split("spec <- ")[1].split("<-")[0]
        matlab = "".join(re.findall(r"params = struct\((.*?)\);", code["matlab"], re.DOTALL))
        options = re.search(r"new n4m\.\w+\((.*?)\)[.;]", code["javascript"], re.DOTALL)
        written = {
            "python": {keyword.arg for keyword in call.keywords},
            "r": set(re.findall(r"(\w+) = ", r_call)),
            "matlab": set(re.findall(r"'(\w+)',", matlab)),
            "javascript": set(re.findall(r"[{,]\s*([A-Za-z_]\w*)\s*(?=[:,}])", options[1])),
        }
        for language, names in written.items():
            assert names <= types.keys(), (key, language, names - types.keys())
        for kind, name in re.findall(r'params\.set_(\w+)\("(\w+)"', code["rust"]):
            assert types.get(name) == kind, (key, "rust", name)
        required = {p["name"] for p in parameters(method) if "default" not in p}
        for language, names in written.items():
            assert required <= names, (key, language, required - names)
