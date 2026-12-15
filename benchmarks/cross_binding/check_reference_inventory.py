"""Require the complete seven-method live registry reference inventory in PR CI."""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.orchestrator import (
    DEFAULT_SEED_BASE, load_existing_records,
)
from benchmarks.parity_timing.registry import get_method

METHODS = (
    "pls", "pcr", "recursive_pls", "ridge_pls", "gpr_pls", "bagging_pls",
    "random_subspace_pls",
)
IMPLEMENTATION = "registry_pls4all"
REFERENCE = "ref_python_scikit_learn"


def reference_backend(method: str) -> str:
    if method in {"bagging_pls", "random_subspace_pls"}:
        return "ref_python_scikit_learn_baggingregressor"
    return REFERENCE


def validate(rows: list[dict]) -> list[str]:
    """Fail missing, duplicate, unexpected, incomplete and divergent cells."""
    expected = {
        (method, get_method(method).cell_params["n_samples"],
         get_method(method).cell_params["n_features"], backend, DEFAULT_SEED_BASE,
         1, "dev-release" if backend == IMPLEMENTATION else "blas-omp")
        for method in METHODS
        for backend in (IMPLEMENTATION, reference_backend(method))
    }
    cells = Counter(
        (r["algorithm"], r["n"], r["p"], r["backend"], r["prediction_seed"],
         r["threads"], r["libp4a_build"])
        for r in rows
    )
    errors = [f"missing cell {cell}" for cell in sorted(expected - cells.keys())]
    errors += [f"unexpected cell {cell}" for cell in cells.keys() - expected]
    errors += [f"duplicate cell {cell}" for cell, count in cells.items() if count > 1]
    for row in rows:
        label = f"{row['algorithm']} {row['backend']}"
        if row.get("versions", {}).get("registry_cell") is not True:
            errors.append(f"{label}: missing --registry-cells execution receipt")
            continue
        if row.get("ok") is not True:
            errors.append(f"{label}: {row.get('reason') or 'no complete execution'}")
            continue
        try:
            path = Path(row["predictions_path"])
            values = np.load(path, allow_pickle=False)
            if not values.size or not np.isfinite(values).all():
                raise ValueError("empty or nonfinite predictions")
        except (KeyError, OSError, TypeError, ValueError) as exc:
            errors.append(f"{label}: {exc}")
            continue
        expected_reference = reference_backend(row["algorithm"])
        if row["backend"] == expected_reference:
            if row.get("versions", {}).get("reference_version") != "1.4.2":
                errors.append(f"{label}: expected scikit-learn 1.4.2")
        else:
            error = row.get("reference_parity_rmse_rel")
            tolerance = row.get("reference_parity_tolerance")
            if (row.get("reference_parity_ok") is not True
                    or row.get("reference_parity_ref") != expected_reference
                    or error is None or not math.isfinite(error)
                    or tolerance is None or not math.isfinite(tolerance)):
                errors.append(f"{label}: rmse_rel={error} tol={tolerance}; "
                              f"{row.get('reference_parity_note', '')}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    errors = validate(load_existing_records(args.csv))
    if errors:
        print("\n".join(errors))
        return 1
    print(f"PASS: {len(METHODS)} required scikit-learn comparisons")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
