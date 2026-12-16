"""Recompute the full-rank specProc PDS comparison with high-precision local QR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mpmath as mp
import numpy as np


def control(x, y, digits, *, query=None, radius=1):
    """Fit full-rank local least squares by QR and evaluate the requested rows."""
    if query is None:
        query = x
    # At full local rank, alpha=0, SIMPLS and local least squares
    # have the same fitted values. Include a separate intercept at each band.
    with mp.workdps(digits):
        out = np.empty_like(query)
        for k in range(x.shape[1]):
            window = slice(max(0, k - radius), k + radius + 1)
            block = x[:, window]
            design = mp.matrix(np.column_stack((np.ones(len(x)), block)).tolist())
            coefficients, _ = mp.qr_solve(design, mp.matrix(y[:, k].tolist()))
            evaluation = mp.matrix(np.column_stack((np.ones(len(query)), query[:, window])).tolist())
            out[:, k] = [float(t) for t in evaluation * coefficients]
        return out


def prediction_jacobian(x, y, query, radius):
    """Differentiate the held-out prediction with respect to X, Y and the query."""
    n, p = x.shape
    m = len(query)
    dx = np.zeros((m, p, n, p))
    dy = np.zeros_like(dx)
    dq = np.zeros((m, p, m, p))
    for k in range(p):
        window = slice(max(0, k - radius), k + radius + 1)
        a = np.column_stack((np.ones(n), x[:, window]))
        w = np.column_stack((np.ones(m), query[:, window]))
        inverse = np.linalg.pinv(a)
        beta = inverse @ y[:, k]
        residual = y[:, k] - a @ beta
        h = w @ inverse
        # The design perturbation changes both the residual and its projection.
        dx[:, k, :, window] = (
            residual[None, :, None] * (h @ inverse.T)[:, None, 1:]
            - h[:, :, None] * beta[1:]
        )
        dy[:, k, :, k] = h
        dq[:, k, :, window] = np.eye(m)[:, :, None] * beta[1:]
    return np.hstack([block.reshape(query.size, -1) for block in (dx, dy, dq)])


def compare(cli, sdk):
    from project_sdk import load
    from sdk_runner import matrix

    label = "reflectance-current-stock"
    row = next(
        r
        for r in json.loads((cli / "raw" / (label + ".json")).read_bytes())["cases"]
        if r["scenario"] == "current-reflectance-pds"
    )
    native, stock = (np.array(r["output"][0]["values"]) for r in row["runs"]["cli"])
    pair = next(
        r
        for r in load(sdk / "pairs" / (label + ".references"))
        if r["scenario"] == row["scenario"]
    )
    key = pair["steps"][0]["key"]
    task = next(t for t in load(sdk / "pairs" / (label + ".tasks")) if t["key"] == key)
    observed = next(o for o in load(sdk / "hosts" / (label + ".r")) if o["key"] == key)
    request = task["request"]
    if (
        pair["fixture_sha256"] != row["fixture_sha256"]
        or request != row["host_replay"][0]["request"]
        or request["params"] != {"window_size": 3}
    ):
        raise ValueError("PDS request differs")
    inputs = request["inputs"]
    x, y = matrix(inputs["X"]), matrix(inputs["X_target"])
    np.testing.assert_array_equal(x, matrix(request["eval"]["X"]))
    np.testing.assert_array_equal(native, observed["output"]["transform"])
    np.testing.assert_array_equal(stock, pair["output"][0]["values"])
    values = control(x, y, 80)
    np.testing.assert_array_equal(values, control(x, y, 50))
    print(
        "fixture",
        row["fixture_sha256"],
        "mpmath",
        mp.__version__,
        x.shape,
        "50 and 80 digits round identically",
    )
    for label, arm in [("Methods", native), ("specProc", stock)]:
        error = np.abs(arm - values)
        ratio = error / (1e-12 + 1e-10 * abs(values))
        print(
            label,
            "max absolute",
            error.max(),
            "max ratio",
            ratio.max(),
            "above budget",
            np.count_nonzero(ratio > 1),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("sdk", type=Path)
    args = parser.parse_args()
    compare(args.cli, args.sdk)
