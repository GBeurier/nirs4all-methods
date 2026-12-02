"""Check one recorded comparison against its content-addressed numeric outputs."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from benchmarks.parity_timing._comparator import align_outputs, reference_parity


def read_output(root: Path, receipt: dict) -> np.ndarray:
    sha = receipt["sha256"]
    relative = f"arrays/{sha}.npy"
    if receipt["path"] != relative or len(sha) != 64:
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
    if left is None or right is None:
        return {**result, "status": "unavailable_operand", "reason": edge.get("reason")}
    a = read_output(root, left)
    b = read_output(root, right)
    if edge["metric"] == "elementwise_allclose":
        if a.shape != b.shape:
            raise ValueError(f"expected matching axes: {a.shape} vs {b.shape}")
        a, b = align_outputs(a, b)
        diff = np.abs(a - b)
        ok = bool(np.all(diff <= edge["atol"] + edge["rtol"] * np.abs(b)))
        return {**result, "max_absolute_delta": float(diff.max()),
                "status": "pass" if ok else "divergence"}
    if edge["metric"] == "jaccard_overlap":
        a, b = align_outputs(a, b)
        if not (np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all()):
            raise ValueError("expected binary feature masks")
        union = np.count_nonzero((a != 0) | (b != 0))
        similarity = np.count_nonzero((a != 0) & (b != 0)) / union if union else 1.0
        return {**result, "value": similarity,
                "status": "pass" if similarity >= edge["tolerance"] else "divergence"}
    if edge["metric"] == "rmse_rel" and edge.get("tolerance") is not None:
        measured = reference_parity(a, b, edge["tolerance"])
        return {**result, "value": measured.rmse_rel, "rmse_abs": measured.rmse_abs,
                "status": "pass" if measured.ok else "divergence"}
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
