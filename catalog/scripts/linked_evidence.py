"""Index existing test links without assigning numerical verdicts."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from catalog_loader import REPO
from validation_status import independent_implementation

CPP_TESTS = Path("cpp/tests")
PYTHON_TESTS = Path("bindings/python/tests")
FIXTURES = Path("parity/fixtures")
PYTHON_ROLES = Path("bindings/python/src/n4m/roles/_generated.py")


def ctest_sources() -> dict[Path, set[str]]:
    """Resolve CTest executables to their declared test source files."""
    script = (REPO / CPP_TESTS / "CMakeLists.txt").read_text(encoding="utf-8")
    tests: dict[str, set[str]] = defaultdict(set)
    for name, executable in re.findall(
        r"\badd_test\(\s*NAME\s+(\w+)\s+COMMAND\s+(\w+)", script
    ):
        tests[executable].add(name)
    sources: dict[Path, set[str]] = defaultdict(set)
    for target, arguments in re.findall(
        r"\badd_executable\(\s*(\w+)\s+([^)]*)\)", script
    ):
        for filename in re.findall(r"\btest_\w+\.(?:cpp|c)\b", arguments):
            sources[CPP_TESTS / filename].update(tests.get(target, ()))
    return {path: names for path, names in sources.items() if names}


def python_role_ids() -> dict[str, str]:
    classes = ast.parse((REPO / PYTHON_ROLES).read_text(encoding="utf-8")).body
    return {
        cls.name: item.value.value
        for cls in classes
        if isinstance(cls, ast.ClassDef)
        for item in cls.body
        if isinstance(item, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_method_id"
            for target in item.targets
        )
        and isinstance(item.value, ast.Constant)
        and isinstance(item.value.value, str)
    }


def discovered_frozen_replays(
    methods: list[dict[str, Any]], shared_symbols: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """Link directly registered fixture tests with exactly one method owner."""
    by_symbol = {
        symbol: row["method_id"]
        for row in methods
        for symbol in row["abi_symbols"]
        if symbol not in shared_symbols
    }
    linked: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path, suites in sorted(ctest_sources().items()):
        source = (REPO / path).read_text(encoding="utf-8")
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.DOTALL)
        registered = {
            function: label
            for label, function in re.findall(
                r'\br\.run\(\s*"([^"]+)"\s*,\s*(\w+)\s*\)', code
            )
        }
        for name, body in re.findall(r"(?ms)^void\s+(\w+)\(\)\s*\{(.*?)^\}", code):
            if name not in registered:
                continue
            filenames = re.findall(r'\bload_fixture\(\s*"([\w.]+\.json)"', body)
            owners = {
                by_symbol[symbol]
                for symbol in re.findall(r"\b(n4m_[a-z0-9_]+)\s*\(", body)
                if symbol in by_symbol
            }
            if len(owners) != 1 or len(filenames) != 1:
                continue
            fixture_path = FIXTURES / filenames[0]
            raw = (REPO / fixture_path).read_bytes()
            data = json.loads(raw)
            linked[owners.pop()].append(
                {
                    "kind": "frozen_replay_link",
                    "source": path.as_posix(),
                    "ctest_suites": sorted(suites),
                    "case": registered[name],
                    "fixture": fixture_path.as_posix(),
                    "fixture_sha256": hashlib.sha256(raw).hexdigest(),
                    "reference_metadata": {
                        key: value
                        for key, value in data.items()
                        if key.endswith("_version") or key in ("reference", "source")
                    },
                    "scenario_ids": [case["name"] for case in data["cases"]],
                }
            )
    attach_replay_reviews(linked)
    return dict(linked)


def attach_replay_reviews(links: dict[str, list[dict[str, Any]]]) -> None:
    """Bind reviewed independent runs to the exact fixture and discovered test."""
    manifest = json.loads(
        (REPO / FIXTURES / "reviewed_native_replays_v1.json").read_bytes()
    )
    for method, entry in manifest["methods"].items():
        matches = [
            row
            for row in links.get(method, ())
            if row["fixture_sha256"] == entry["fixture_sha256"]
            and "n4m_tests" in row["ctest_suites"]
        ]
        if len(matches) != 1:
            raise ValueError(
                f"{method}: reviewed reference fixture differs from the native test"
            )
        name = entry["generator"]
        generator = manifest["references"][name]
        implementation = independent_implementation(generator)
        if not implementation:
            raise ValueError(f"{method}: reviewed replay requires an independent implementation")
        matches[0]["review"] = {
            "id": f"reviewed_{Path(matches[0]['fixture']).stem}",
            "implementation": implementation,
            "generator": generator["generator"],
            "generator_revision": manifest["generator_revision"],
            "sdk_revision": manifest["sdk_revision"],
            "environment": entry.get("environment", generator["environment"]),
            "regenerated_sha256": entry["regenerated_sha256"],
            "max_absolute_reproduction_error": entry["max_absolute_reproduction_error"],
        }


def linked_tests(
    methods: list[dict[str, Any]], shared_symbols: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """Find registered test sources with direct references to method IDs or APIs."""
    method_ids = {row["method_id"] for row in methods}
    by_symbol = {
        symbol: row["method_id"]
        for row in methods
        for symbol in row["abi_symbols"]
        if symbol not in shared_symbols
    }
    linked: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for path, suites in sorted(ctest_sources().items()):
        text = (REPO / path).read_text(encoding="utf-8")
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.DOTALL)
        symbols = set(re.findall(r"\b(n4m_[a-z0-9_]+)\s*\(", code))
        ids = set(re.findall(r'"([a-z][a-z0-9_.]+)"', code)) & method_ids
        ids.update(by_symbol[name] for name in symbols & by_symbol.keys())
        for method_id in ids:
            linked[method_id].append(
                {
                    "source": path.as_posix(),
                    "kind": "owner_native_check",
                    "ctest_suites": sorted(suites),
                }
            )

    roles = python_role_ids()
    for path in sorted((REPO / PYTHON_TESTS).glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for case in tree.body:
            if not isinstance(case, ast.FunctionDef) or not case.name.startswith(
                "test_"
            ):
                continue
            ids = set()
            for node in ast.walk(case):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    ids.update({node.value} & method_ids)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    caller = node.func.value
                    if (
                        isinstance(caller, ast.Name)
                        and caller.id == "roles"
                        and (method_id := roles.get(node.func.attr))
                    ):
                        ids.add(method_id)
            for method_id in ids:
                linked[method_id].append(
                    {
                        "source": path.relative_to(REPO).as_posix(),
                        "kind": "owner_binding_check",
                        "pytest_case": case.name,
                    }
                )
    return dict(linked)
