# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent Whittaker control. Run with python -m benchmarks.campaign.whittaker_precision."""

import json

import numpy as np
import pybaselines
from mpmath import mp

from benchmarks.cross_binding.published_references.baselines import native_baseline
from benchmarks.cross_binding.published_references.scenarios import (
    SCENARIO_IDS,
    scenario_data,
)

CASES = {
    "arpls": ("ArPLS", {"lam": 7000}),
    "asls": ("AsLS", {"lam": 50000, "p": 0.02}),
    "iasls": ("IAsLS", {"lam": 5000, "p": 0.02, "lam_1": 1e-4}),
}


def solve(y, weights, lam, first):
    """Assemble from individual difference rows and solve by band Cholesky."""
    n = len(y)
    a = [{i: w} for i, w in enumerate(weights)]
    b = [v * w for v, w in zip(y, weights, strict=True)]
    for stencil, penalty in (([1, -2, 1], lam), ([-1, 1], first)):
        for start in range(n - len(stencil) + 1):
            for r, u in enumerate(stencil):
                i = start + r
                for c, v in enumerate(stencil):
                    j = start + c
                    if j <= i:
                        a[i][j] = a[i].get(j, 0) + penalty * u * v
                    if len(stencil) == 2:
                        b[i] += penalty * u * v * y[j]
    for i in range(n):
        for j in range(max(0, i - 2), i + 1):
            s = a[i][j] - sum(a[i][k] * a[j][k] for k in range(max(0, i - 2), j))
            a[i][j] = mp.sqrt(s) if i == j else s / a[j][j]
        b[i] = (b[i] - sum(a[i][k] * b[k] for k in range(max(0, i - 2), i))) / a[i][i]
    for i in reversed(range(n)):
        b[i] = (b[i] - sum(a[k][i] * b[k] for k in range(i + 1, min(n, i + 3)))) / a[i][
            i
        ]
    return b


def control(row, digits, *, lam, p=None, lam_1=0):
    """Recompute every weight and stopping decision at the requested precision."""
    with mp.workdps(digits):
        y = list(map(mp.mpf, row))
        w = [mp.one] * len(row)
        if p is not None:
            p = mp.mpf(p)
        if lam_1:
            v = mp.matrix([[1, i, i * i] for i in range(len(row))])
            z = v * mp.qr_solve(v, mp.matrix(y))[0]
            w = [p if value > z[i] else 1 - p for i, value in enumerate(y)]
        history = []
        for _ in range(51):
            z = solve(y, [u * u for u in w] if lam_1 else w, mp.mpf(lam), mp.mpf(lam_1))
            d = [u - v for u, v in zip(y, z, strict=True)]
            history.append(np.array(d, float))
            if p is None:
                neg = [r for r in d if r < 0]
                if len(neg) < 2:
                    break
                mean = mp.fsum(neg) / len(neg)
                sd = mp.sqrt(mp.fsum((r - mean) ** 2 for r in neg) / (len(neg) - 1))
                updated = [1 / (1 + mp.exp(2 * (r - 2 * sd + mean) / sd)) for r in d]
            else:
                updated = [p if r > 0 else 1 - p for r in d]
            if mp.norm(mp.matrix(updated) - mp.matrix(w)) < mp.mpf(1e-3) * mp.norm(w):
                break
            w = updated
        return np.stack(history)


def backward_error(y, d, previous, *, lam, p=None, lam_1=0):
    """Check the final equilibrium using weights from this solver's previous iterate."""
    if p is None:
        neg = previous[previous < 0]
        sd = neg.std(ddof=1)
        w = 1 / (1 + np.exp(2 * (previous - 2 * sd + neg.mean()) / sd))
    else:
        w = np.where(previous > 0, p, 1 - p)
        if lam_1:
            w = w * w
    diff = np.diff(np.eye(y.size), axis=0)
    d2 = np.diff(diff, axis=0)
    roughness = lam * (d2.T @ d2)
    fidelity = np.diag(w) + lam_1 * (diff.T @ diff)
    a = roughness + fidelity
    z = y - d
    # Evaluate by applying differences before multiplying by lambda.
    residual = lam * (d2.T @ (d2 @ z)) - fidelity @ d
    return np.linalg.norm(residual, np.inf) / (
        np.linalg.norm(a, np.inf) * np.linalg.norm(z, np.inf)
        + np.linalg.norm(fidelity @ y, np.inf)
    )


def main() -> None:
    for method, (role, opts) in CASES.items():
        for scenario in SCENARIO_IDS:
            fit, x = scenario_data(scenario)
            native = native_baseline(role, fit, x, **opts)
            reference = []
            exact = []
            counts = []
            errors = []
            for row in x:
                history = control(row, 80, **opts)
                np.testing.assert_array_equal(history, control(row, 50, **opts))
                baseline, info = getattr(pybaselines.Baseline(), method)(row, **opts)
                count = len(history)
                assert len(info["tol_history"]) == count
                counts.append(count)
                exact.append(history[-1])
                reference.append(row - baseline)
                # Re-enter the public role at each iteration limit. Confirm the
                # same trajectory and that no earlier solve was returned.
                last_native = last_stock = None
                for k, expected in enumerate(history):
                    # Some roles require max_iter >= 1. Force the first
                    # solve to stop by its weight criterion in that case.
                    limit = {"max_iter": k} if k else {"max_iter": 1, "tol": 1e6}
                    result = native_baseline(role, fit, row[None, :], **limit, **opts)[
                        0
                    ]
                    stock = (
                        row
                        - getattr(pybaselines.Baseline(), method)(
                            row, max_iter=k, **opts
                        )[0]
                    )
                    for current in (result, stock):
                        np.testing.assert_allclose(current, expected, rtol=0, atol=1e-8)
                    if k:
                        errors.extend(
                            [
                                backward_error(row, result, last_native, **opts),
                                backward_error(row, stock, last_stock, **opts),
                            ]
                        )
                    last_native, last_stock = result, stock
                np.testing.assert_array_equal(result, native[len(counts) - 1])
            assert max(errors) < 1e-14
            print(
                json.dumps(
                    {
                        "method": method,
                        "scenario": scenario,
                        "solves": counts,
                        "max_backward_error": max(errors),
                        "pybaselines": pybaselines.__version__,
                        "native_error": np.max(np.abs(native - exact)),
                        "stock_error": np.max(np.abs(np.subtract(reference, exact))),
                        "delta": np.max(np.abs(native - reference)),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
