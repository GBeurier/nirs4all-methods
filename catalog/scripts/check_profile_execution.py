#!/usr/bin/env python3
"""Verify the required new-method test cases in the normal PR suite receipts."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from xml.etree import ElementTree

from catalog_loader import REPO, load_methods
from linked_evidence import PYTHON_TESTS, ctest_sources
from validate import QUALIFICATION_KINDS, baseline_method_ids


def route(test: str, native_sources: dict[Path, set[str]]) -> tuple[str, str] | None:
    """Resolve a profile to a CI-collected Python test or native suite and case."""
    path_str, _, name = test.partition(":")
    path = Path(path_str)
    if path.parent in (PYTHON_TESTS, Path("benchmarks/cross_binding/tests")) and name.startswith("test_"):
        return "pytest", f"{path.stem}::{name}"
    if path not in native_sources:
        return None
    if name == "main":
        # A standalone test executable always enters its own main.
        if len(native_sources[path]) == 1 and "n4m_tests" not in native_sources[path]:
            return "ctest", next(iter(native_sources[path]))
        return None
    source = (REPO / path).read_text(encoding="utf-8")
    label = re.search(rf'\br\.run\(\s*"([^"]+)"\s*,\s*{re.escape(name)}\s*\)', source)
    if label and len(native_sources[path]) == 1:
        return "ctest", f"{next(iter(native_sources[path]))}::{label[1]}"
    return None


def required_tests() -> dict[tuple[str, str], set[str]]:
    baseline = baseline_method_ids()
    checks: dict[tuple[str, str], set[str]] = {}
    native = ctest_sources()
    for method in load_methods():
        identifier = method["method_id"]
        if identifier in baseline:
            continue
        profiles = method.get("parity", {}).get("profiles", [])
        for profile in profiles:
            if profile["kind"] not in QUALIFICATION_KINDS:
                continue
            test = profile["test"]
            execution = route(test, native)
            if execution is None:
                raise ValueError(
                    f"{identifier}: test is outside the required PR suites: {test}"
                )
            checks.setdefault(execution, set()).add(identifier)
    return checks


def passed(
    suite: str, key: str, rows: list[ElementTree.Element], methods: set[str]
) -> bool:
    head, _, name = key.partition("::")
    if suite == "pytest":
        cases = [
            row
            for row in rows
            if row.get("classname", "").split(".")[-1] == head
            and row.get("name", "").split("[", 1)[0] == name
        ]
        if key == "test_model_references::test_adapter_matches_its_declared_status":
            # The shared adapter also collects historical methods with optional
            # runtimes. Its parameter IDs start with method/reference/fixture.
            by_method = {method: [] for method in methods}
            for row in cases:
                method = row.get("name", "").partition("[")[2].partition("/")[0]
                if method in by_method:
                    by_method[method].append(row)
            if not all(by_method.values()):
                return False
            cases = [row for group in by_method.values() for row in group]
    else:
        cases = [row for row in rows if row.get("name") == head]
        if name:
            cases = [
                row
                for row in cases
                if re.search(
                    rf"\] {re.escape(name)} \.\.\. ok$",
                    row.findtext("system-out") or "",
                    flags=re.MULTILINE,
                )
            ]
    return bool(cases) and all(
        row.get("status", "run") == "run"
        and all(row.find(tag) is None for tag in ("failure", "error", "skipped"))
        for row in cases
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("ctest", "pytest"), required=True)
    parser.add_argument("--junit", type=Path, required=True)
    args = parser.parse_args()
    checks = required_tests()
    rows = list(ElementTree.parse(args.junit).iterfind(".//testcase"))
    failures = 0
    count = 0
    for (suite, key), methods in sorted(checks.items()):
        if suite != args.suite:
            continue
        count += 1
        if not passed(suite, key, rows, methods):
            failures += 1
            print(
                f"FAIL: {', '.join(sorted(methods))}: {key} missing, skipped or failed"
            )
    print(f"{count - failures}/{count} required new-method {args.suite} cases passed")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
