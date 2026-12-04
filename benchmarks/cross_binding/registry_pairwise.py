"""Diagnostic output comparisons on aligned operands of one recorded registry case."""

from functools import cache
from itertools import permutations
from math import isfinite
from pathlib import Path

from benchmarks.cross_binding.replay_evidence import read_output
from benchmarks.parity_timing._comparator import (
    NEAR_ZERO_REFERENCE_RMSE,
    align_outputs,
    reference_parity,
    rms,
    selection_jaccard,
)


def compare_third_party_outputs(root: Path, cell: dict) -> list[dict]:
    """Compute each direction independently because relative error uses the column as denominator."""
    recorded = {
        key: op["output"]
        for key, op in cell["operands"].items()
        if op.get("kind") == "external"
        and op.get("output")
        and op["status"] == "measured"
    }
    mask = cell["operation"] == "mask"

    @cache
    def output(key):
        return read_output(root, recorded[key])

    pairs = []
    for left, right in permutations(recorded, 2):
        a, b = output(left), output(right)
        try:
            a, b = align_outputs(a, b)
            if mask:
                metric, value = "Jaccard overlap", selection_jaccard(a, b)
            else:
                result = reference_parity(a, b, 0)
                metric, value = (
                    ("RMSE", result.rmse_abs)
                    if rms(b) <= NEAR_ZERO_REFERENCE_RMSE
                    else ("relative RMSE", result.rmse_rel)
                )
        except ValueError:
            continue
        if isfinite(value):
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "difference": {"value": value, "metric": metric},
                }
            )
    return pairs
