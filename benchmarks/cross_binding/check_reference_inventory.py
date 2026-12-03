"""Require the complete seven-method live registry reference inventory in PR CI."""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.orchestrator import (
    DATA_DIR, DEFAULT_SEED_BASE, RELATED_REGISTRY_RNG_COMPARISONS, load_existing_records,
)
from benchmarks.parity_timing._comparator import align_outputs, rmse
from benchmarks.parity_timing.registry import get_method

METHODS = (
    "pls", "pcr", "recursive_pls", "ridge_pls", "gpr_pls", "bagging_pls",
    "random_subspace_pls",
)
IMPLEMENTATION = "registry_pls4all"
REFERENCE = "ref_python_scikit_learn"


def validate(rows: list[dict]) -> list[str]:
    """Fail missing, duplicate, unexpected, incomplete and divergent cells."""
    expected = {
        (method, get_method(method).cell_params["n_samples"],
         get_method(method).cell_params["n_features"], backend, DEFAULT_SEED_BASE,
         1, "dev-release" if backend == IMPLEMENTATION else "blas-omp")
        for method in METHODS
        for backend in (IMPLEMENTATION, REFERENCE)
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
        if row["backend"] == REFERENCE:
            if row.get("versions", {}).get("reference_version") != "1.4.2":
                errors.append(f"{label}: expected scikit-learn 1.4.2")
        else:
            error = row.get("reference_parity_rmse_rel")
            tolerance = row.get("reference_parity_tolerance")
            related = RELATED_REGISTRY_RNG_COMPARISONS.get(row["algorithm"])
            accepted = (
                row.get("reference_parity_ok") is None
                and row.get("reference_parity_note") == f"cross_check {related[0]}: {related[1]}"
                if related else row.get("reference_parity_ok") is True
            )
            if related:
                try:
                    csv = DATA_DIR / f"data_{row['n']}x{row['p']}_seed{row['prediction_seed']}.csv"
                    observed = np.loadtxt(csv, delimiter=",", skiprows=1, usecols=row["p"])
                    predicted, target = align_outputs(values, observed)
                    # On the fixed informative signal, an ensemble must
                    # improve on the best constant for these fit outputs.
                    if rmse(predicted, target) >= rmse(np.full_like(target, target.mean()), target):
                        raise ValueError("ensemble does not improve on the best constant fit")
                except (OSError, ValueError) as exc:
                    errors.append(f"{label}: {exc}")
            if (not accepted
                    or row.get("reference_parity_ref") != REFERENCE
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
    related = set(METHODS) & RELATED_REGISTRY_RNG_COMPARISONS.keys()
    print(f"PASS: {len(METHODS)} required comparisons against {REFERENCE} "
          f"({len(METHODS) - len(related)} equivalent, {len(related)} related)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
