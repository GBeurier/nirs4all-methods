"""Verify an archived standalone-originals receipt and project it to one row per method.

The verifier re-reads every stored array by SHA-256, recomputes each recorded
native-versus-comparator check from the archived arrays alone (the same
``rtol = atol = 1e-12`` elementwise rule, exact for integer and string
entries and refusal codes), requires one candidate library identity across all
native operands and, when given, the expected revision and library digest.
It then writes ``standalone-originals-projection-v1.json``: per catalog ID,
whether a standalone C++ output was recorded and passed, the symbols, the
cohorts, the comparator kinds, the evidence counts, and for IDs outside the
C ABI manifest the recorded refusal and the owner API the catalog declares.

    python -m benchmarks.cross_binding.project_standalone_originals RECEIPT_DIR \
        [--revision SHA] [--library-sha256 SHA] [--out PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.run_standalone_originals import (
    ARTIFACT,
    ATOL,
    RTOL,
    SCHEMA,
)

PROJECTION = "standalone-originals-projection-v1.json"


def load(root: Path, ref: dict) -> np.ndarray:
    digest = ref["sha256"]
    if len(digest) != 64 or ref["path"] != f"arrays/{digest}.npy":
        raise ValueError(f"Invalid standalone array descriptor: {ref['path']}")
    path = root / ref["path"]
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != ref["sha256"]:
        raise ValueError(f"Array digest mismatch: {ref['path']}")
    array = np.load(path, allow_pickle=False)
    if list(array.shape) != ref["shape"] or array.dtype.str != ref["dtype"]:
        raise ValueError(f"Array metadata mismatch: {ref['path']}")
    return array


def _close(native: np.ndarray, other: np.ndarray) -> bool:
    if native.shape != other.shape:
        return False
    if native.dtype.kind != "f" and other.dtype.kind != "f":
        return bool(np.array_equal(native, other))
    a, b = native.astype(float), other.astype(float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    finite = ~np.isnan(b)
    return bool(np.all(np.abs(a[finite] - b[finite]) <= ATOL + RTOL * np.abs(b[finite])))


def _flatten(ref) -> list:
    """Array references inside a stored output value (folds hold two per fold)."""
    if isinstance(ref, dict) and "folds" in ref:
        return [item for fold in ref["folds"] for item in fold]
    if isinstance(ref, dict) and "path" in ref:
        return [ref]
    return []


def verify_cell(root: Path, cell: dict) -> list[str]:
    errors = []
    native = cell["operands"]["native_c_abi"]
    (comparison,) = cell["comparisons"]
    right_name = comparison["right"]
    right = cell["operands"][right_name]
    for ref in [r for value in cell["inputs"].values() for r in _flatten(value)]:
        load(root, ref)
    if cell["expected_refusal"]:
        expected = right["output"].get("abi_status")
        if isinstance(expected, dict):
            expected = int(load(root, expected))
        if native["runner_status"] != "refused" or native.get("abi_status") != expected:
            errors.append(f"{cell['case_id']}: refusal status differs")
        return errors
    if native["runner_status"] != "ok":
        return [f"{cell['case_id']}: native run did not succeed"]
    matched = 0
    bitwise = True
    max_abs = 0.0
    for key, ref in right["output"].items():
        # Fixture procedures name result entries bare; the mask role is apply_mask.
        outputs = native["output"]
        native_ref = outputs.get(key) or outputs.get(f"result.{key}") or (
            outputs.get("apply_mask") if key == "mask" else None)
        if native_ref is None:
            errors.append(f"{cell['case_id']}: native output {key} missing")
            continue
        if isinstance(ref, dict) and "value" in ref and "path" not in ref:
            same = native_ref.get("value") == ref["value"]
            bitwise &= same
        else:
            left_arrays = [load(root, r) for r in _flatten(native_ref)]
            right_arrays = [load(root, r) for r in _flatten(ref)]
            same = bool(left_arrays) and len(left_arrays) == len(right_arrays)
            for a, b in zip(left_arrays, right_arrays):
                if a.size == b.size:
                    a = a.reshape(b.shape)
                same &= _close(a, b)
                if a.shape != b.shape:
                    bitwise = False
                elif a.dtype.kind == "f" or b.dtype.kind == "f":
                    a, b = a.astype(float), b.astype(float)
                    bitwise &= a.tobytes() == b.tobytes()
                    finite = np.isfinite(a) & np.isfinite(b)
                    max_abs = max(max_abs, float(np.max(np.abs(a[finite] - b[finite]), initial=0.0)))
                else:
                    bitwise &= np.array_equal(a, b)
        matched += 1
        if not same:
            errors.append(f"{cell['case_id']}: {key} differs from {right_name}")
    if not matched:
        errors.append(f"{cell['case_id']}: no comparable output")
    if comparison.get("max_abs", max_abs) != max_abs or comparison.get("bitwise_identical", bitwise) != bitwise:
        errors.append(f"{cell['case_id']}: recorded comparison differs from the outputs")
    return errors


def project(root: Path, revision: str | None, library_sha256: str | None) -> dict:
    receipt = json.loads((root / ARTIFACT).read_text())
    if receipt["schema"] != SCHEMA:
        raise ValueError(f"Unexpected schema {receipt['schema']}")
    candidate = receipt["candidate"]
    errors = []
    if revision and candidate["library_revision"] != revision:
        errors.append(f"candidate revision {candidate['library_revision']} != {revision}")
    if library_sha256 and candidate["library_sha256"] != library_sha256:
        errors.append(f"candidate library {candidate['library_sha256']} != {library_sha256}")
    for cell in receipt["cells"]:
        native = cell["operands"]["native_c_abi"]
        if (native["library_revision"], native["library_sha256"], native["executable_sha256"]) != (
                candidate["library_revision"], candidate["library_sha256"],
                receipt["runner"]["executable_sha256"]):
            errors.append(f"{cell['case_id']}: native identity differs from the candidate")
        if native["language"] != "C++" or native["kind"] != "standalone_c_abi":
            errors.append(f"{cell['case_id']}: native operand is not the standalone C++ runner")
        errors += verify_cell(root, cell)
        if cell["status"] != "pass":
            errors.append(f"{cell['case_id']}: recorded status {cell['status']}")
    rows = {}
    for method, summary in receipt["methods"].items():
        cells = [c for c in receipt["cells"] if c["method"] == method]
        refusal = summary.get("manifest_refusal")
        rows[method] = {
            "standalone_cpp_output": summary["status"] == "standalone_output_pass",
            "status": summary["status"],
            "library_revision": candidate["library_revision"],
            "library_sha256": candidate["library_sha256"],
            "runner_executable_sha256": receipt["runner"]["executable_sha256"],
            "symbols": summary["symbols"],
            "cohorts": summary["cohorts"],
            "comparators": sorted({c["comparisons"][0]["right"] for c in cells}),
            "output_cells": summary["passing_output_cells"],
            "expected_refusal_cells": summary["expected_refusal_cells"],
            "all_bitwise_identical": summary["all_bitwise_identical"],
            "max_abs": summary["max_abs"],
            "owning_tests": summary["owning_tests"],
            "cases": [c["case_id"] for c in cells],
            **({"c_abi_manifest": "absent",
                "refusal": {k: refusal["runner_response"].get(k)
                            for k in ("abi_status", "operation", "message")},
                "owner_api": refusal["owner_api"],
                "catalog_abi_symbols": refusal["catalog_abi_symbols"]} if refusal else {}),
        }
    return {
        "schema": "nirs4all-methods.standalone-originals-projection.v1",
        "receipt": ARTIFACT,
        "receipt_sha256": hashlib.sha256((root / ARTIFACT).read_bytes()).hexdigest(),
        "candidate": candidate,
        "verified": not errors,
        "errors": errors,
        "tolerance": receipt["tolerance"],
        "summary": receipt["summary"],
        "methods": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt_dir", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--library-sha256")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    projection = project(args.receipt_dir, args.revision, args.library_sha256)
    out = args.out or args.receipt_dir / PROJECTION
    out.write_text(json.dumps(projection, indent=1, allow_nan=True) + "\n")
    print(json.dumps({"verified": projection["verified"], "errors": projection["errors"][:20],
                      **projection["summary"]}, indent=1))
    return 0 if projection["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
