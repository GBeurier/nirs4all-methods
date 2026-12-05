# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Strict, scoped before/after gate of the procedure-chart host cells of two SDK release matrices.

A cell is (method, scope, binding route). The gate admits exactly the cells of the archives the sealing step reports: each
must go from ``missing`` to ``covered_by_matched_check`` with a passing verdict, through the very archive sealed for it
(path and digest). Every other cell of the matrix, every primary and reference run, every verdict and every canonical
reference must be unchanged, and the after matrix must not gain an error. Nothing here judges a number: the statuses are the
matrices' own.

usage: ``python -m benchmarks.cross_binding.diagnostic_procedure_gate BEFORE.json AFTER.json SEAL_REPORT.json PREVIEW OUT.json``
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from benchmarks.cross_binding.diagnostic_procedure_routes import ROUTES

PRIMARY_KEYS = ("path", "sha256", "role", "execution", "mode", "language", "source_archive_sha256", "cpp_pipeline_method",
                "cpp_pipeline_reference", "methods_binding_linkage")
SCOPE_KEYS = ("protocol", "verdict", "qualifying", "host", "dataset_sha256", "operation")


def cells(matrix: dict) -> dict:
    """``(method, scope, route) -> (status, verdict of the matched check, its archive)`` of a strict matrix."""
    return {(name, scope["id"], route): (cell["status"], (cell.get("matched_binding_check") or {}).get("verdict"),
                                         (cell.get("matched_binding_check") or {}).get("archive"))
            for name, entry in matrix["methods"].items() for scope in entry["scopes"]
            for route, cell in scope["bindings"].items()}


def sealed_cells(report: dict) -> dict:
    """The cells the sealing step reports, with the archive each one was sealed as."""
    cells_ = {}
    for key, entry in report["sealed"].items():
        method, scope, run_id = key.split("/")
        cells_[(method, scope, ROUTES[run_id].binding)] = entry
    return cells_


def identity_problems(before: dict, after: dict) -> list[str]:
    """Every scope present before keeps its runs, protocol, verdicts and routes; every method keeps its canonical reference."""
    problems = []
    for name, old in before["methods"].items():
        new = after["methods"].get(name)
        if new is None:
            problems.append(f"{name}: method lost")
            continue
        if old.get("canonical_reference") != new.get("canonical_reference"):
            problems.append(f"{name}: canonical reference changed")
        scopes = {scope["id"]: scope for scope in new["scopes"]}
        for scope in old["scopes"]:
            other = scopes.get(scope["id"])
            if other is None:
                problems.append(f"{name}/{scope['id']}: scope lost")
                continue
            problems += [f"{name}/{scope['id']}: {key} {scope.get(key)!r} -> {other.get(key)!r}"
                         for key in SCOPE_KEYS if scope.get(key) != other.get(key)]
            problems += [f"{name}/{scope['id']}: primary {key} changed" for key in PRIMARY_KEYS
                         if (scope.get("primary") or {}).get(key) != (other.get("primary") or {}).get(key)]
            old_ref, new_ref = scope.get("reference") or {}, other.get("reference") or {}
            if (old_ref.get("archive"), old_ref.get("verdict")) != (new_ref.get("archive"), new_ref.get("verdict")):
                problems.append(f"{name}/{scope['id']}: reference run changed")
    return problems


def gate(before: dict, after: dict, report: dict, preview: Path) -> dict:
    old, new, sealed = cells(before), cells(after), sealed_cells(report)
    changed = {key: (old[key], new.get(key)) for key in old if old[key] != new.get(key)}
    problems = [f"{key}: unexpected change {change}" for key, change in changed.items() if key not in sealed]
    for key, entry in sealed.items():
        status, verdict, archive = new.get(key, (None, None, None))
        if old.get(key, (None,))[0] != "missing" or (status, verdict) != ("covered_by_matched_check", "pass"):
            problems.append(f"{key}: sealed but {old.get(key)} -> {new.get(key)}")
        elif archive != entry["archive"]:
            problems.append(f"{key}: the matrix counts {archive}, not the sealed {entry['archive']}")
        elif hashlib.sha256((preview / entry["archive"]).read_bytes()).hexdigest() != entry["archive_sha256"]:
            problems.append(f"{key}: the staged archive is not the sealed one")
    problems += [f"{key}: cell lost" for key in old if key not in new]
    problems += identity_problems(before, after)
    problems += [f"matrix error gained: {error}" for error in sorted(set(after["errors"]) - set(before["errors"]))]
    by_route = Counter(key[2] for key in changed)
    return {"cells_before": len(old), "cells_after": len(new), "changed_cells": len(changed), "sealed_cells": len(sealed),
            "changed_by_route": dict(sorted(by_route.items())),
            "missing_before": sum(value[0] == "missing" for value in old.values()),
            "missing_after": sum(value[0] == "missing" for value in new.values()),
            "errors_before": len(before["errors"]), "errors_after": len(after["errors"]), "problems": problems}


def main(argv: list[str]) -> int:
    before, after, report = (json.loads(Path(path).read_bytes()) for path in argv[:3])
    result = gate(before, after, report, Path(argv[3]))
    Path(argv[4]).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({key: value if key != "problems" else len(value) for key, value in result.items()}))
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
