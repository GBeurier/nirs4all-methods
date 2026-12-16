# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay published kernel PLS and regression metric implementations."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from n4m.roles import KernelPLS, KernelRosipalTrejo, RegressionMetrics

ATOL, RTOL = 1e-12, 1e-10
R_DRIVER = Path(__file__).with_name("conventions_published.R")


def _r_reference(operation, package, *parameters, data):
    rscript = os.environ.get("N4M_RSCRIPT") or shutil.which("Rscript")
    if not rscript:
        pytest.skip("Rscript is unavailable")
    result = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(R_DRIVER),
            operation,
            package,
            *map(str, parameters),
        ],
        input=json.dumps(data),
        text=True,
        capture_output=True,
        check=False,
        timeout=60,
    )
    if result.returncode == 77:
        pytest.skip(f"R package {package} is unavailable")
    result.check_returncode()
    return json.loads(result.stdout)


def _assert_parity(actual, reference, label):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(reference, dtype=float)
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)
    finite = np.isfinite(expected)
    diff = abs(actual[finite] - expected[finite])
    relative = diff / np.maximum(abs(expected[finite]), np.finfo(float).tiny)
    print(
        f"{label}: max_abs={np.max(diff, initial=0):.6g} "
        f"max_rel={np.max(relative, initial=0):.6g}"
    )


@pytest.mark.parametrize("package", ["rchemo", "bigPLSR"])
@pytest.mark.parametrize(
    ("kernel", "outputs", "components"),
    [
        ("linear", 1, 1),
        ("linear", 2, 2),
        ("rbf", 1, 3),
        ("rbf", 2, 1),
        ("rbf", 2, 3),
        ("polynomial", 2, 2),
    ],
)
def test_rosipal_trejo_against_published_packages(package, kernel, outputs, components):
    rng = np.random.default_rng(5157)
    x = rng.normal(size=(28, 4))
    y = np.column_stack((x[:, 0] + x[:, 1] ** 2, x[:, 2] - x[:, 3] * x[:, 1]))
    y = y[:, :outputs]
    held_out = rng.normal(size=(7, 4))
    gamma, coef0, degree = 0.21, 0.65, 2
    reference = _r_reference(
        "kernel",
        package,
        kernel,
        components,
        gamma,
        coef0,
        degree,
        data={"X": x.tolist(), "y": y.tolist(), "test": held_out.tolist()},
    )
    options = {
        "n_components": components,
        "kernel": kernel,
        "gamma": gamma,
        "coef0": coef0,
        "degree": degree,
    }
    if package == "bigPLSR":
        options["deflation"] = "response_only"
    model = KernelRosipalTrejo(**options).fit(x, y)
    actual = model.predict(held_out).reshape(-1, outputs)
    _assert_parity(actual, reference, f"{package} {kernel}/{outputs}/{components}")
    if os.getenv("N4M_FAMILY_INPUTS") and package == "rchemo" and kernel == "linear" and outputs == 2:
        from benchmarks.cross_binding.family_primaries import record

        record("models.pls.kernel_rosipal_trejo", reference)
    restored = KernelRosipalTrejo.from_n4me(model.to_n4me(allow_training_rows=True))
    np.testing.assert_array_equal(
        restored.predict(held_out).reshape(-1, outputs), actual
    )
    if kernel == "rbf" and outputs == 2 and components == 3:
        if package == "bigPLSR":
            options["deflation"] = "bilateral"
            bilateral = KernelRosipalTrejo(**options).fit(x, y).predict(held_out)
            print(
                f"bigPLSR default-profile delta: {np.max(abs(bilateral - actual)):.6g}"
            )
            assert np.max(abs(bilateral - actual)) > 1e-3
        else:
            previous = KernelPLS(**options).fit(x, y).predict(held_out)
            assert np.max(abs(previous - actual)) > 1e-3


@pytest.mark.parametrize(
    ("package", "mapping"),
    [
        ("stats", {"sd": "sd", "sep": "sep", "rpd": "rpd"}),
        ("yardstick", {"rpd_rmse": "rpd", "rpiq_rmse": "rpiq", "r2_correlation": "r2"}),
        ("chillR", {"rpd_rmse": "rpd", "rpiq_rmse": "rpiq", "rmse": "rmsep"}),
        (
            "rchemo",
            {"rpd_rmse_population": "rpd", "sep_population": "sep", "rmse": "rmsep"},
        ),
        (
            "mdatools",
            {"rpd_sep_population": "rpd", "sep_population": "sep", "rmse": "rmsep"},
        ),
        ("valmetrics", {"rpd_rmse": "rpd"}),
        ("modelskill", {"rpd_rmse": "rpd", "rpiq_rmse": "rpiq", "sep": "sep"}),
        ("caret", {"r2_correlation": "r2", "rmse": "rmsep", "mae": "mae"}),
    ],
)
def test_regression_metrics_published_conventions(package, mapping):
    truth = np.array([1.0, 3.0, 8.0, 11.0, 15.0])
    pred = np.array([2.5, 2.0, 8.75, 12.5, 18.0])
    metrics = RegressionMetrics(conventions="extended").run(pred[:, None], truth)
    reference = _r_reference(
        "metrics", package, data={"y": truth.tolist(), "pred": pred.tolist()}
    )
    for native, external in mapping.items():
        _assert_parity(metrics[native], reference[external], f"{package} {external}")
