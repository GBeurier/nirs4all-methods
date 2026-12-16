# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Check PRESS, WVC and enPLS against decimal PLS1 on the recorded operands.

Run with the CLI and SDK roots. This is a precision witness, never a reference
adapter. Both precisions start from the exact binary64 input numbers.
"""

from __future__ import annotations

import argparse
import json
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

PRESS = "compat-r-pls-simpls-loo-reflectance-40x60-seed21-k4"
WVC = "compat-r-plsvarsel-wvc-pls-reflectance-40x120-seed21-"
ENPLS = "s16a-enpls_fs-531"
DECIMAL = np.frompyfunc(Decimal.from_float, 1, 1)


def standardized(x):
    residual = x - x.mean(axis=0)
    return residual / np.sqrt((residual**2).sum(axis=0) / (len(x) - 1))


def components(x, y, rank):
    """Use direct PLS1 deflation, independent of SIMPLS and kernel PLS."""
    for _ in range(rank):
        w = x.T @ y
        w /= np.sqrt(w @ w)
        if w[np.abs(w).argmax()].real < 0:
            w = -w
        t = x @ w
        p = x.T @ t / (t @ t)
        q = y @ t / (t @ t)
        yield w, p, q
        x = x - np.outer(t, p)
        y = y - t * q


def press(x, y, rank):
    """Recenter and refit on each training set, deflating the held-out row separately."""
    sums = np.zeros(rank, dtype=object)
    for i in range(len(x)):
        train = np.arange(len(x)) != i
        x_mean, y_mean = x[train].mean(axis=0), y[train].mean()
        row, error = x[i] - x_mean, y[i] - y_mean
        fit = components(x[train] - x_mean, y[train] - y_mean, rank)
        for a, (w, p, q) in enumerate(fit):
            score = row @ w
            error -= score * q
            sums[a] += error**2
            row -= score * p
    return {
        "press_per_component": np.asarray(
            sums, complex if np.iscomplexobj(x) else float
        )
    }


def enpls(x, y, samples, ranks):
    """Condition on the draw records and component counts common to both arms."""
    coefficients = []
    for idx, rank in zip(samples, ranks, strict=True):
        response = y[idx] - y[idx].mean()
        basis = []
        b = np.zeros(x.shape[1], dtype=x.dtype)
        for w, p, q in components(standardized(x[idx]), response, int(rank)):
            # Apply (I - w1 p1') ... (I - w_{a-1} p_{a-1}') to w_a,
            # yielding the score direction on the original standardized design.
            direction = w
            for u, v in reversed(basis):
                direction = direction - u * (v @ direction)
            b += direction * q
            basis.append((w, p))
        coefficients.append(b)
    return {"coefficients_by_run": np.asarray(coefficients, dtype=x.dtype).ravel()}


def _enpls_outputs(x, y, samples, ranks):
    """Keep the sign branch of abs(mean) fixed under complex steps."""
    coefficients = enpls(x, y, samples, ranks)["coefficients_by_run"]
    matrix = coefficients.reshape(len(samples), -1)
    mean = matrix.mean(axis=0)
    sd = np.sqrt(((matrix - mean) ** 2).sum(axis=0) / (len(samples) - 1))
    importance = np.where(mean.real < 0, -mean, mean) / sd
    return {"coefficients": coefficients, "importance": importance}


def enpls_control(x, y, samples, ranks, native, stock):
    """Differentiate the direct PLS1 and importance maps at fixed draws and ranks."""
    from benchmarks.campaign.rounding_controls import sensitivity

    with localcontext() as ctx:
        ctx.prec = 50
        first = _enpls_outputs(DECIMAL(x), DECIMAL(y), samples, ranks)
        ctx.prec = 80
        exact = _enpls_outputs(DECIMAL(x), DECIMAL(y), samples, ranks)
        targets = {key: value.astype(float) for key, value in exact.items()}
        errors = {}
        for key, target in targets.items():
            np.testing.assert_array_equal(first[key].astype(float), target)
            errors[key] = [
                (DECIMAL(arm[key].ravel()) - exact[key]).astype(float)
                for arm in (native, stock)
            ]

    # Complex steps avoid subtracting two almost equal binary64 solutions.
    data = np.concatenate((x.ravel(), y))
    jac = {key: np.empty((value.size, data.size)) for key, value in targets.items()}
    for j in range(data.size):
        perturbed = data.astype(complex)
        perturbed[j] += 1e-20j
        values = _enpls_outputs(
            perturbed[: x.size].reshape(x.shape), perturbed[x.size :], samples, ranks
        )
        for key, value in values.items():
            jac[key][:, j] = value.imag / 1e-20
    controls = {}
    for key, target in targets.items():
        kappa, backward = sensitivity(jac[key], data, target, errors[key][0])
        forward = [float(np.linalg.norm(e) / np.linalg.norm(target)) for e in errors[key]]
        controls[key] = target, (kappa, backward, *forward)
    return controls


def wvc(x, y, rank):
    # Keep the stock uncentered response. Its mean cancels in exact arithmetic.
    weights, loadings, _ = zip(*components(standardized(x), y, rank), strict=True)
    return {
        "weights_w": np.asarray(weights, complex if np.iscomplexobj(x) else float).T,
        "loadings_p": np.asarray(loadings, complex if np.iscomplexobj(x) else float).T,
    }


def residual_controls(x, y, rank, *, leave_one_out, native, stock):
    """Check PLS1 residual outputs against fold-local or calibration controls."""
    from benchmarks.campaign.rounding_controls import paired_control

    solve = press if leave_one_out else wvc
    with localcontext() as ctx:
        ctx.prec = 50
        first = solve(DECIMAL(x), DECIMAL(y), rank)
        ctx.prec = 80
        targets = solve(DECIMAL(x), DECIMAL(y), rank)
    data = np.concatenate((x.ravel(), y))
    jac = {key: np.empty((value.size, data.size)) for key, value in targets.items()}
    for j in range(data.size):
        perturbed = data.astype(complex)
        perturbed[j] += 1e-20j
        values = solve(perturbed[: x.size].reshape(x.shape), perturbed[x.size :], rank)
        for key, value in values.items():
            jac[key][:, j] = value.imag.ravel() / 1e-20
    results = {}
    for key, target in targets.items():
        np.testing.assert_array_equal(first[key], target)
        np.testing.assert_allclose(native[key], target, atol=1e-12, rtol=1e-12)
        results[key] = paired_control(data, target, jac[key], native[key], stock[key])
    return results


def check_sdk(sdk, row, native, stock):
    """Only PRESS exposes the failing fields on both CLI and SDK."""
    from project_sdk import load
    from sdk_runner import matrix

    pair = next(
        r
        for r in load(sdk / "pairs/partial-outputs.references")
        if r["scenario"] == PRESS
    )
    (step,) = pair["steps"]
    task = next(
        r for r in load(sdk / "pairs/partial-outputs.tasks") if r["key"] == step["key"]
    )
    observed = next(
        r for r in load(sdk / "hosts/partial-outputs.r") if r["key"] == step["key"]
    )
    if (
        pair["fixture_sha256"] != row["fixture_sha256"]
        or task["request"] != row["host_replay"][0]["request"]
        or observed["operand_sha256"] != step["operand_sha256"]
    ):
        raise ValueError("PRESS SDK input differs from CLI")
    metric = "press_per_component"
    np.testing.assert_array_equal(native[metric], np.ravel(observed["output"][metric]))
    np.testing.assert_array_equal(stock[metric], pair["output"][0]["values"])
    values = task["request"]["inputs"]
    return matrix(values["X"]), matrix(values["Y"]).ravel()


def compare(cli: Path, sdk: Path) -> None:
    from measure import fixture

    from benchmarks.cross_binding.model_references.partial_outputs import reflectance

    rows = {
        row["scenario"]: row
        for lane in ("partial-outputs", "s16-r")
        for row in json.loads((cli / "raw" / (lane + ".json")).read_bytes())["cases"]
    }
    for scenario in (PRESS, ENPLS, WVC + "k3-normalize1", WVC + "k5-normalize0"):
        row = rows[scenario]
        native, stock = (
            {v["name"]: np.asarray(v["values"]) for v in run["output"]}
            for run in row["runs"]["cli"]
        )
        params = row["parameters"]
        if scenario == PRESS:
            x, y = check_sdk(sdk, row, native, stock)
            control, args = press, (params["max_components"],)
        elif scenario == ENPLS:
            rng = np.random.default_rng(5155)
            x = rng.normal(size=(42, 8)) * np.arange(1, 9)
            y = 2 * x[:, 1] - x[:, 4] + 0.7 * x[:, 0] + 0.45 * rng.normal(size=len(x))
            ranks = native["n_components_by_run"]
            np.testing.assert_array_equal(ranks, stock["n_components_by_run"])
            # enpls.fs draws all MC training sets before any CV permutations.
            control, args = enpls, (row["draw_records"][: params["n_runs"]], ranks)
        else:
            x, y, _ = reflectance(40, 120)
            control, args = wvc, (params["n_components"],)
        if fixture(x, y) != row["fixture_sha256"]:
            raise ValueError(f"{scenario} input digest mismatch")
        with localcontext() as ctx:
            ctx.prec = 50
            first = control(DECIMAL(x), DECIMAL(y), *args)
            ctx.prec = 80
            second = control(DECIMAL(x), DECIMAL(y), *args)
        print(scenario, row["fixture_sha256"])
        for metric, truth in second.items():
            truth = truth.astype(float)
            np.testing.assert_array_equal(first[metric].astype(float), truth)
            print(metric, "50 and 80 digits round identically")
            for label, arm in (("Methods", native), ("R", stock)):
                error = np.abs(arm[metric] - truth)
                ratio = error / (1e-12 + 1e-10 * np.abs(truth))
                print(
                    label,
                    "max absolute",
                    error.max(),
                    "max ratio",
                    ratio.max(),
                    "above budget",
                    np.count_nonzero(ratio > 1),
                )
            np.testing.assert_allclose(native[metric], truth, rtol=1e-10, atol=1e-12)
            if np.allclose(stock[metric], truth, rtol=1e-10, atol=1e-12):
                raise ValueError(
                    f"{scenario} {metric} stock discrepancy not reproduced"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("sdk", type=Path)
    args = parser.parse_args()
    compare(args.cli, args.sdk)
