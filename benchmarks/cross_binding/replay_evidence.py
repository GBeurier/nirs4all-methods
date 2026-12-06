"""Check one recorded comparison against its content-addressed numeric outputs."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np

from benchmarks.parity_timing._comparator import (
    align_outputs,
    reference_parity,
    selection_jaccard,
)


def read_output(root: Path, receipt: dict) -> np.ndarray:
    sha = receipt["sha256"]
    relative = f"arrays/{sha}.npy"
    if receipt["path"] != relative or not re.fullmatch(r"[a-f0-9]{64}", sha):
        raise ValueError("invalid result digest path")
    data = (root / relative).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"result digest mismatch: {sha}")
    array = np.load(io.BytesIO(data), allow_pickle=False)
    if list(array.shape) != receipt["shape"]:
        raise ValueError(f"result shape mismatch: {sha}")
    return array


def replay(root: Path, cell: dict, edge: dict) -> dict:
    key = edge.get("output") or "output"
    left = cell["operands"].get(edge["left"], {}).get(key)
    right = cell["operands"].get(edge["right"], {}).get(key)
    result = {"left": edge["left"], "right": edge["right"], "metric": edge["metric"],
              "recorded_status": edge["status"]}
    if edge["metric"] == "strict-cox-risk-set-order":
        from benchmarks.cross_binding import cox_separation

        native = cell["operands"][edge["left"]]
        if (cell["scenario"]["id"] != cox_separation.SCENARIO
                or native.get("status") != "domain_refusal"
                or cell["canonical_reference"] != edge["right"]
                or native.get("reason") != cox_separation.MESSAGE
                or native.get("versions", {}).get("native_status") != cox_separation.STATUS):
            raise ValueError("unexpected Cox separation receipt")
        return {**result, "status": "expected_refusal",
                "value": cox_separation.receipt_margin(root, cell)}
    if left is None or right is None:
        return {**result, "status": "unavailable_operand", "reason": edge.get("reason")}
    a = read_output(root, left)
    b = read_output(root, right)
    if edge["metric"] == "elementwise_allclose":
        if a.shape != b.shape:
            return {**result, "status": "invalid_output",
                    "reason": f"Output shapes differ: {a.shape} vs {b.shape}"}
        a, b = align_outputs(a, b)
        diff = np.abs(a - b)
        limit = edge["atol"] + edge["rtol"] * np.abs(b)
        if "last_column_atol" in edge:
            if b.ndim != 2 or b.shape[1] < 2:
                raise ValueError("A separate final-column tolerance requires a matrix")
            limit[:, -1] = edge["last_column_atol"] + edge["rtol"] * np.abs(b[:, -1])
        ok = bool(np.all(diff <= limit))
        return {**result, "max_absolute_delta": float(diff.max()),
                "status": "pass" if ok else "divergence"}
    if edge["metric"] == "jaccard_overlap":
        similarity = selection_jaccard(a, b)
        return {**result, "value": similarity,
                "status": "pass" if similarity >= edge["tolerance"] else "divergence"}
    if edge["metric"] == "rmse_rel" and edge.get("tolerance") is not None:
        measured = reference_parity(a, b, edge["tolerance"])
        return {**result, "value": measured.rmse_rel if math.isfinite(measured.rmse_rel) else None,
                "rmse_abs": measured.rmse_abs if math.isfinite(measured.rmse_abs) else None,
                "status": "pass" if measured.ok else "invalid_output" if measured.note else "divergence"}
    raise ValueError(f"unknown comparison policy: {edge['metric']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("scenario", help="scenario ID exactly as recorded")
    parser.add_argument("--comparison", type=int, default=0, help="zero-based comparison index")
    args = parser.parse_args()
    evidence = json.loads(args.artifact.read_bytes())
    for cell in evidence["cells"]:
        if cell.get("scenario", {}).get("id") != args.scenario:
            continue
        if not 0 <= args.comparison < len(cell["comparisons"]):
            parser.error("comparison index is outside the recorded operands")
        result = replay(args.artifact.parent, cell, cell["comparisons"][args.comparison])
        print(json.dumps(result, indent=2))
        return 0
    parser.error("scenario is absent from the artifact")


if __name__ == "__main__":
    raise SystemExit(main())
