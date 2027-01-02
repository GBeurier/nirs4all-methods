"""Replay airPLS.m lines 47–69 at 50 and 80 digits on the public spectra.

Run as python -m parity.scripts.airpls_precision_diagnostic [current-stock.json].
The optional receipt supplies Octave results only. Native outputs are computed
from the loaded library on each invocation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.conditioning_budget import (
    UNIT_ROUNDOFF,
    whittaker_condition,
)
from benchmarks.cross_binding.published_references import baselines
from benchmarks.cross_binding.published_references.scenarios import scenario_data

LAM = 4000
SCENARIOS = {
    "tall": "pls-normal-tall-v1",
    "heavy": "pcr-heavy-square-v1",
    "reflectance": "pls-reflectance-wide-v1",
}


def _solve(penalty, weights, x, mp):
    """Solve (W + penalty) z = Wx by banded Cholesky."""
    n = len(x)
    lower = [{} for _ in range(n)]
    for i in range(n):
        start = max(0, i - 2)
        for j in range(start, i + 1):
            entry = int(penalty[i, j]) + (weights[i] if i == j else 0)
            pivot = entry - sum(lower[i][k] * lower[j][k] for k in range(start, j))
            if i == j:
                if pivot <= 0:
                    raise ArithmeticError("Non-positive Cholesky pivot with at least two anchors")
                lower[i][i] = mp.sqrt(pivot)
            else:
                lower[i][j] = pivot / lower[j][j]
    z = [v * w for v, w in zip(x, weights)]
    for i in range(n):
        z[i] = (z[i] - sum(lower[i][k] * z[k] for k in range(max(0, i - 2), i))) / lower[i][i]
    for i in reversed(range(n)):
        z[i] = (z[i] - sum(lower[k][i] * z[k] for k in range(i + 1, min(n, i + 3)))) / lower[i][i]
    return z


def control(
    row: np.ndarray, digits: int, wep: float, p: float, lam: int = LAM, max_iter: int = 50, tol: str = "0.001"
) -> tuple[np.ndarray | None, int, np.ndarray]:
    """Return corrected intensities, solve count and weights of the final system."""
    from mpmath import mp

    n = row.size
    diff = np.diff(np.eye(n, dtype=np.int64), 2, axis=0)
    penalty = lam * (diff.T @ diff)
    head, tail = math.ceil(n * wep), math.floor(n - n * wep) - 1
    with mp.workdps(digits):
        x = [mp.mpf(float(v)) for v in row]
        limit = mp.mpf(tol) * sum(map(abs, x))
        w = [mp.mpf(1)] * n
        for solve in range(1, max_iter + 2):
            if sum(v > 0 for v in w) < 2:
                return None, solve, np.array(w, dtype=float)
            z = _solve(penalty, w, x, mp)
            d = [a - b for a, b in zip(x, z)]
            if sum(v > 0 for v in w) == 2:
                # The baseline passes through two anchors exactly. At any precision the sign left there is rounding.
                d = [mp.mpf(0) if v > 0 else a for a, v in zip(d, w)]
            negative = -sum(v for v in d if v < 0)
            if negative < limit or solve == max_iter + 1:
                return np.array(d, dtype=float), solve, np.array(w, dtype=float)
            w = [
                mp.exp(-solve * v / negative) if v < 0 else mp.mpf(p if i < head or i >= tail else 0)
                for i, v in enumerate(d)
            ]


def budget(row: np.ndarray, expected: np.ndarray, weights: np.ndarray) -> float:
    """Whittaker budget using the final weights of the reference recurrence."""
    kappa = whittaker_condition(weights[None, :], LAM, 2, exact=True)
    return 4 * kappa * UNIT_ROUNDOFF * max(np.abs(row).max(), np.abs(expected).max())


def _native(fit, x, wep, p):
    from n4m._errors import N4MError

    try:
        return baselines.native_baseline(
            "AirPLS", fit, x[None, :], lam=float(LAM), max_iter=50, tol=0.001, edge_fraction=wep, edge_weight=p
        )[0]
    except N4MError as exc:
        if "NUMERICAL_FAILURE" not in str(exc):
            raise
        return None


def _octave_outputs(path):
    if path is None:
        return {}
    outputs = {}
    for case in json.loads(path.read_bytes())["cases"]:
        scenario = case["scenario"]
        if scenario != "current-airpls-singular-cholesky" and not scenario.startswith("current-airpls-authors-m-lam-4000-"):
            continue
        reference = next(run for run in case["runs"]["cli"] if run["role"] == "reference")
        outputs[scenario] = np.asarray(reference["output"][0]["values"])
    return outputs


def main() -> None:
    """Print the independent controls, including every late-row error and budget."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        import mpmath
    except ImportError:
        print(json.dumps({"skipped": "Install mpmath for the airPLS precision diagnostic"}))
        return
    octave = _octave_outputs(args.receipt)
    report = {"mpmath": mpmath.__version__, "scenarios": {}}
    for key in [*SCENARIOS, "singular"]:
        singular = key == "singular"
        wep, p = (0.0, 0.0) if singular else (0.1, 0.05)
        scenario = "current-airpls-singular-cholesky" if singular else f"current-airpls-authors-m-lam-4000-{key}"
        fit, evaluate = scenario_data(SCENARIOS["tall" if singular else key])
        stock = octave.get(scenario)
        if stock is not None:
            stock = stock.reshape(len(evaluate), -1)
        rows = []
        for i, x in enumerate(evaluate):
            lo, count, _ = control(x, 50, wep, p)
            hi, solves, weights = control(x, 80, wep, p)
            if (lo is None) != (hi is None) or (not singular and (solves != count or not np.array_equal(lo, hi))):
                raise ArithmeticError(f"50 and 80 digits disagree for {key} row {i}")
            native = _native(fit, x, wep, p)
            entry = {
                "row": i, "solves": solves, "solves_50": count, "mp50_solved": lo is not None,
                "mp80_solved": hi is not None, "native_solved": native is not None,
            }
            if singular:
                if stock is not None:
                    entry["octave_solved"] = bool(stock[i, 0])
            elif native is not None and hi is not None:
                error = float(np.abs(native - hi).max())
                bound = float(budget(x, hi, weights))
                entry.update(max_abs_diff=error, budget=bound, within_budget=error <= bound)
                if stock is not None:
                    entry["octave_max_abs_diff"] = float(np.abs(stock[i] - hi).max())
            rows.append(entry)
        report["scenarios"][key] = rows
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
