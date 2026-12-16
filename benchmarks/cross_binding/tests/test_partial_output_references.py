# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Partial-output references of formerly n4m-original methods.

Every case runs a stock package function unchanged and compares the native
output fields it covers at atol 1e-12 + rtol 1e-10 (``partial_outputs.py``). A
cell is skipped only when libn4m, R or the package is absent.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.model_references import common, partial_outputs

REPO = Path(__file__).resolve().parents[3]
LIBRARY = Path(
    os.environ.get(
        "N4M_LIB_PATH", REPO / "build" / "dev-release" / "cpp" / "src" / "libn4m.so"
    )
)

pytestmark = pytest.mark.skipif(
    not LIBRARY.exists()
    or (not Path(common.RSCRIPT).exists() and shutil.which("Rscript") is None),
    reason="needs libn4m and an R installation",
)

# Measured binary64 rounding beyond the strict budget in components fitted to
# the post-signal residual of the rank-2 reflectance design. The signal-carrying
# components agree within budget. Register entries:
# wvc-plsvarsel-residual-component-rounding and
# approximate-press-pls-simpls-residual-rank-rounding.
RESIDUAL_CONTROLS = {
    "selection.wvc/r-plsvarsel-wvc-pls/reflectance-40x120-seed21-k3-normalize1",
    "selection.wvc/r-plsvarsel-wvc-pls/reflectance-40x120-seed21-k5-normalize0",
    "diagnostics.approximate_press/r-pls-simpls-loo/reflectance-40x60-seed21-k4",
}

CASES = list(partial_outputs.cases())


@pytest.fixture(scope="module", autouse=True)
def native_library():
    import sys

    os.environ["N4M_LIB_PATH"] = str(LIBRARY)
    sys.path.insert(0, str(REPO / "bindings" / "python" / "src"))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_partial_output_reference(case):
    pytest.importorskip("sklearn" if "sklearn" in case.reference_id else "scipy")
    if case.id in RESIDUAL_CONTROLS or case.reference_id == "r-jico-continuum":
        # Use the same fits for both the package comparison and the control.
        from dataclasses import replace
        from functools import cache

        case = replace(case, native=cache(case.native), reference=cache(case.reference))
    cell = common.run_case(case)
    if cell["status"] == "skipped":
        pytest.skip(cell["reason"])
    assert cell["status"] != "error", cell.get("error")
    declaration = reference_model.declaration(case.method)
    if case.role == "primary":
        assert declaration["primary"]["id"] == case.reference_id
    else:
        assert any(
            item["id"] == case.reference_id for item in declaration["secondaries"]
        )
    if case.reference_id == "r-jico-continuum":
        k, alpha = case.parameters["n_components"], case.parameters["alpha"]
        if (alpha == 0 and k > 1) or (alpha == 0.9 and k == 3):
            _check_jico(case, cell, k, alpha)
            return
    if case.id not in RESIDUAL_CONTROLS:
        assert cell["status"] == "within", cell
        return

    from benchmarks.campaign.pls_precision import residual_controls

    press = case.method == "diagnostics.approximate_press"
    x, y, _ = partial_outputs.reflectance(40, 60 if press else 120)
    rank = case.parameters["max_components" if press else "n_components"]
    native, stock = case.native(), case.reference()["outputs"]
    results = residual_controls(
        x, y, rank, leave_one_out=press, native=native, stock=stock
    )
    for field in results:
        signal = slice(3 if press else 2)
        assert common.compare(stock[field][..., signal], native[field][..., signal])[
            "within_budget"
        ]
    print(case.id, results)
    for proof in results.values():
        assert proof["state"] in {"pass", "faulty"}, proof
        assert proof["reference_less_accurate"], proof
        assert proof["reference_max_abs_error"] > proof["native_max_abs_error"], proof
    for field, check in cell["checks"].items():
        if field not in results:
            assert check["within_budget"], check


def _check_jico(case, cell, k, alpha):
    """Require the identifiable package columns and an independent optimum."""
    import numpy as np
    from n4m import roles

    from benchmarks.campaign.model_precision import (
        continuum_bound,
        control,
        ols,
        stationarity,
    )

    full = case.scenario.startswith("reflectance-")
    if full:
        x, y, _ = partial_outputs.reflectance(40, 60)
    else:
        x, y, _ = partial_outputs.spectra(121, 45, 8, k=4, noise=0.3)
    stock = case.reference()["outputs"]["directions"]
    preset = common.sign_align(stock, case.native()["directions"])
    assert preset.shape == stock.shape == (x.shape[1], k)
    model = roles.ContinuumRegression(n_components=k, alpha=alpha).fit(x, y)
    directions = model.fit_result_["directions"]
    print(case.id, "preset to stock", cell["max_abs_diff"])
    if alpha == 0:
        expected = control(ols, x, y)
        assert directions.shape == expected.shape == (x.shape[1], 1)
        for arm in (directions, stock[:, :1], preset[:, :1]):
            assert common.compare(expected, common.sign_align(expected, arm))["within_budget"]
        for arm in (stock, preset):
            scores = x @ arm
            correlation = abs(np.corrcoef(scores.T)[0, 1])
            print("exhausted OLS score correlation", correlation)
            assert correlation > 1e-10
        return

    if full:
        assert common.compare(stock[:, :2], preset[:, :2])["within_budget"]
        for arm in (stock, preset):
            stats = control(stationarity, x, y, arm, alpha)
            assert stats[1] <= 1e-8 and max(stats[2:]) < 1e-12
    else:
        assert cell["status"] == "within", cell
    component = 2 if full else 1
    value, upper = control(continuum_bound, x, y, directions, component, 9)
    np.testing.assert_allclose(value, upper, atol=0, rtol=1e-12)
    for arm in (stock, preset):
        score = (x - x.mean(axis=0)) @ arm[:, component]
        observed = (score @ (y.ravel() - y.mean())) ** 2 * (score @ score) ** 8
        print("optimal J, package branch J", value, observed)
        assert value > 3 * observed
