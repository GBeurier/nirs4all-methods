# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent 50/80-digit controls for the disputed latent-model comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from mpmath import mp

from benchmarks.campaign.sdk_runner import matrix
from benchmarks.cross_binding.model_references.partial_outputs import (
    reflectance,
    spectra,
)


def centered(x):
    return x - mp.ones(x.rows, 1) * (mp.ones(1, x.rows) * x / x.rows)


def prediction(request):
    """Use direct holdout deflation, independent of the fitted coefficient path."""
    inputs = request["inputs"]
    params = request["params"]
    x, y = (mp.matrix(matrix(inputs[name]).tolist()) for name in ("X", "Y"))
    test = mp.matrix(matrix(request["eval"]["X"]).tolist())
    out = mp.ones(test.rows, y.rows) * y / y.rows
    y = centered(y)
    if request["method_id"] == "models.pls.kernel":
        # Column-centered Gram predictors, PLS2 by the two-response eigenproblem.
        def gram(rows):
            return ((rows * x.T) * params["gamma"]).apply(
                lambda value: mp.tanh(value + params["coef0"])
            )

        train = gram(x)
        test = gram(test) - mp.ones(test.rows, x.rows) * train / x.rows
        x = centered(train)
        target = None
    else:
        # Paper DI-PLS. A target with nonzero projected score is deflated.
        target = mp.matrix(matrix(inputs["X_target"]).tolist())
        test -= mp.ones(test.rows, target.rows) * target / target.rows
        x, target = centered(x), centered(target)
    for _ in range(params["n_components"]):
        cross = x.T * y
        if target is None:
            w = cross * mp.eigsy(cross.T * cross)[1][:, y.cols - 1]
        else:
            cov = x.T * x / x.rows - target.T * target / target.rows
            values, vectors = mp.eigsy(cov)
            penalty = vectors * mp.diag([abs(v) for v in values]) * vectors.T
            w = mp.lu_solve(
                mp.fdot(y, y) * mp.eye(x.cols) + params.get("di_lambda", 1.0) * penalty,
                cross,
            )
            projected = target * w
            target -= projected * (projected.T * target / mp.fdot(projected, projected))
        score, query = x * w, test * w
        p = score.T * x / mp.fdot(score, score)
        b = score.T * y / mp.fdot(score, score)
        out += query * b
        test -= query * p
        x -= score * p
        y -= score * b
    return np.array(out.tolist(), float)


def ols(x, y):
    """OLS exhausts the fitted response, leaving no second direction."""
    x, y = centered(mp.matrix(x.tolist())), centered(mp.matrix(y.tolist()))
    if x.rows > x.cols:
        beta = mp.qr_solve(x, y)[0]
    else:
        # The centered, full row-contrast design has null space span(1) in
        # sample space. Fix the multiplier's mean to get the minimum-norm fit.
        beta = x.T * mp.lu_solve(x * x.T + mp.ones(x.rows, x.rows), y)
    if mp.norm(x.T * (y - x * beta)) > mp.sqrt(mp.eps):
        raise ValueError("OLS projection did not exhaust the fitted response")
    return np.array((beta / mp.norm(beta)).tolist(), float)


def continuum_bound(x, y, directions, component, gamma):
    """Bound J over the full feasible sphere for gamma >= 1 in feature space.

    For unit u with score variance q, Cauchy in the positive definite
    metric A bounds J by b' A^-1 b (gamma*rho + (1-gamma)*q) q^(gamma-1).
    The scalar factor is maximized at q=rho. Cholesky verifies positivity.
    """
    x, y = centered(mp.matrix(x.tolist())), centered(mp.matrix(y.tolist()))
    c = mp.matrix(directions.tolist())
    gram = x.T * x
    projector = mp.eye(x.cols)
    if component:
        constraints = gram * c[:, :component]
        projector -= constraints * (constraints.T * constraints) ** -1 * constraints.T
    w = projector * c[:, component]
    w /= mp.norm(w)
    if mp.norm(w - c[:, component]) > 1e-12:
        raise ValueError("Infeasible continuum direction")
    rho = mp.fdot(w, gram * w)
    b = projector * (x.T * y)
    metric = gamma * rho * mp.eye(x.cols) + (1 - gamma) * projector * gram * projector
    upper = mp.fdot(b, mp.cholesky_solve(metric, b)) * rho**gamma
    value = mp.fdot(b, w) ** 2 * rho ** (gamma - 1)
    return np.array([value, upper], float)


def stationarity(x, y, directions, alpha):
    """Infer rho by QR on the feature-space KKT equations for direction three."""
    x, y = centered(mp.matrix(x.tolist())), centered(mp.matrix(y.tolist()))
    c = mp.matrix(directions.tolist())
    z = c[:, 2]
    gamma = mp.mpf(alpha) / (1 - mp.mpf(alpha))
    gram = x.T * (x * c)
    basis = mp.matrix(x.cols, 4)
    basis[:, 0] = gamma * z
    basis[:, 1] = x.T * y
    basis[:, 2:] = gram[:, :2]
    coeff, error = mp.qr_solve(basis, (gamma - 1) * gram[:, 2])
    rho = coeff[0]
    return np.array(
        [
            rho,
            abs(mp.fdot(z, gram[:, 2]) - rho),
            error,
            abs(mp.norm(z) - 1),
            abs(mp.fdot(z, gram[:, 0])),
            abs(mp.fdot(z, gram[:, 1])),
        ],
        float,
    )


def control(fn, *args):
    with mp.workdps(50):
        low = fn(*args)
    with mp.workdps(80):
        high = fn(*args)
    np.testing.assert_array_equal(low, high)
    return high


def sigmoid_control(request, native, stock):
    """Measure both arms against PLS2 and differentiate the two-response fit."""
    from benchmarks.campaign.rounding_controls import paired_control

    params = request["params"]
    x, y = (matrix(request["inputs"][key]) for key in ("X", "Y"))
    query = matrix(request["eval"]["X"])
    expected = control(prediction, request)

    def fit(data):
        # Keep the dominant eigenvector branch analytic under complex steps.
        train = data[: x.size].reshape(x.shape)
        target = data[x.size : x.size + y.size].reshape(y.shape)
        test = data[x.size + y.size :].reshape(query.shape)
        dots = np.vstack((train, test)) @ train.T
        gram = -2 / (1 + np.exp(2 * (params["gamma"] * dots + params["coef0"])))
        gram -= gram[: len(train)].mean(axis=0)
        h, z = np.split(gram, [len(train)])
        out = np.tile(target.mean(axis=0), (len(test), 1))
        residual = target - target.mean(axis=0)
        for _ in range(params["n_components"]):
            cross = h.T @ residual
            (a, b), (_, d) = cross.T @ cross
            w = cross @ [a - d + np.sqrt((a - d) ** 2 + 4 * b**2), 2 * b]
            score, holdout = h @ w, z @ w
            loading = (score @ h) / (score @ score)
            coef = (score @ residual) / (score @ score)
            out += np.outer(holdout, coef)
            residual -= np.outer(score, coef)
            h -= np.outer(score, loading)
            z -= np.outer(holdout, loading)
        return out

    data = np.concatenate((x.ravel(), y.ravel(), query.ravel()))
    np.testing.assert_allclose(fit(data), expected, atol=1e-12, rtol=1e-12)
    jacobian = np.empty((expected.size, data.size))
    for j in range(data.size):
        perturbed = data.astype(complex)
        perturbed[j] += 1e-24j
        jacobian[:, j] = fit(perturbed).imag.ravel() / 1e-24

    return paired_control(data, expected, jacobian, native, stock)


def check(arm, observed, expected):
    error = abs(observed - expected)
    ratio = error / (1e-12 + 1e-10 * abs(expected))
    print(arm, "max absolute", error.max(), "max ratio", ratio.max())
    if arm == "Methods":
        np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=1e-10)


def cli_outputs(row):
    print(row["scenario"], row["fixture_sha256"])
    return {
        label: np.asarray(
            next(r for r in row["runs"]["cli"] if r["role"] == role)["output"][0][
                "values"
            ]
        )
        for label, role in (("Methods", "native"), ("reference", "reference"))
    }


def check_prediction(sdk, lane, row):
    from project_sdk import load

    arms = cli_outputs(row)
    pair = next(
        r
        for r in load(sdk / "pairs" / f"{lane}.references")
        if r["scenario"] == row["scenario"]
    )
    (step,) = pair["steps"]
    task = next(
        r for r in load(sdk / "pairs" / f"{lane}.tasks") if r["key"] == step["key"]
    )
    host = next(
        r
        for r in load(sdk / "hosts" / f"{lane}.{pair['sdk']}")
        if r["key"] == step["key"]
    )
    request = row.get("native_request") or row["host_replay"][0]["request"]
    if (
        pair["fixture_sha256"] != row["fixture_sha256"]
        or task["request"] != request
        or host["operand_sha256"] != step["operand_sha256"]
    ):
        raise ValueError("The SDK inputs differ from the CLI")
    np.testing.assert_array_equal(arms["Methods"], host["output"]["predict"])
    np.testing.assert_array_equal(arms["reference"], pair["output"][0]["values"])
    expected = control(prediction, request)
    for label, observed in arms.items():
        check(label, observed, expected)


def compare(cli: Path, sdk: Path):
    from measure import fixture

    def cases(lane):
        return json.loads((cli / "raw" / f"{lane}.json").read_bytes())["cases"]

    for lane, names in (
        ("s17a", ["seed-91-sigmoid-k2", "seed-91-sigmoid-k3"]),
        ("compat-models-dipls", ["seed342"]),
    ):
        rows = cases(lane)
        for name in names:
            (row,) = [r for r in rows if name in r["scenario"]]
            check_prediction(sdk, lane, row)

    for width in (8, 60, 120):
        if width == 8:
            x, y, _ = spectra(121, 45, 8, k=4, noise=0.3)
        else:
            x, y, _ = reflectance(40, width)
            x = x[:, np.linspace(0, width - 1, 60, dtype=int)]
        rows = {
            (r["parameters"]["n_components"], r["parameters"]["alpha"]): r
            for r in cases(
                "reflectance-partial-outputs" if width == 120 else "partial-outputs"
            )
            if r["method"] == "models.regularized.continuum_regression"
            and r["fixture_sha256"] == fixture(x, y)
        }
        direction = control(ols, x, y)
        for k in (2, 3):
            arms = cli_outputs(rows[k, 0.0])
            if arms["Methods"].shape != (x.shape[1], k) or arms["reference"].shape != (
                x.shape[1],
                k,
            ):
                raise ValueError("Unexpected OLS dimensions")
            for label, observed in arms.items():
                col = observed[:, :1]
                check(label, col * np.sign((direction * col).sum()), direction)
            scores = x @ arms["reference"]
            print("reference |corr(t1, t2)|", abs(np.corrcoef(scores.T)[0, 1]))

        for alpha in {8: (), 60: (0.9,), 120: (0.75, 0.9)}[width]:
            for label, observed in cli_outputs(rows[3, alpha]).items():
                stats = control(stationarity, x, y, observed, alpha)
                print(label, "rho, root error, KKT, norm, orthogonality", *stats)
                if label == "Methods":
                    if stats[1] > 1e-8:
                        raise ValueError("Root exceeds the declared stopping tolerance")
                    np.testing.assert_allclose(stats[2:], 0, atol=1e-12, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("sdk", type=Path)
    args = parser.parse_args()
    compare(args.cli, args.sdk)
