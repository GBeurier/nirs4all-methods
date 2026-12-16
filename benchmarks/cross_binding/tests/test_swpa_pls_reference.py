# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import os
from pathlib import Path

import numpy as np
import pytest
from n4m.roles import method_class

from benchmarks.cross_binding.selector_references.recorded_r_selector import (
    ReferenceUnavailable,
    run,
)


@pytest.mark.parametrize(
    ("seed", "n_runs", "n_components", "window", "alpha"),
    [(271, 30, 3, 5, 0.05), (793, 95, 1, 6, 0.05), (31, 3, 2, 3, 0.05)],
)
def test_swpa_pls_live_reference(
    tmp_path: Path, seed: int, n_runs: int, n_components: int, window: int, alpha: float
) -> None:
    rng = np.random.default_rng(5155)
    x = rng.normal(size=(44, 8))
    y = 2 * x[:, 1] - x[:, 4] + 0.7 * x[:, 0] + 0.45 * rng.normal(size=len(x))
    options = {
        "ncomp": n_components,
        "N": n_runs,
        "Qv": window,
        "ratio": 0.75,
        "SPA.threshold": alpha,
    }
    try:
        reference = run("swpa_pls", "plsVarSel", x, y, options, seed, tmp_path)
    except ReferenceUnavailable as error:
        pytest.skip(str(error))
    selector = method_class("selection.swpa_pls")
    fitted = selector(
        n_components=n_components,
        n_runs=n_runs,
        window_size=window,
        ratio=0.75,
        alpha=alpha,
        preset="plsvarsel",
    ).fit(x, y, draws=reference["draws"])
    result = fitted.fit_result_
    if os.getenv("N4M_FAMILY_INPUTS") and seed == 271:
        from benchmarks.cross_binding.family_primaries import record

        record("selection.swpa_pls", reference["selected"])
    np.testing.assert_array_equal(fitted.selected_indices_, reference["selected"])
    np.testing.assert_array_equal(result["window_membership"], reference["membership"])
    np.testing.assert_array_equal(
        result["n_components_by_run"].ravel(), reference["components"]
    )
    for actual, expected in (
        (result["p_values"].ravel(), reference["p_values"]),
        (result["baseline_errors"], reference["baseline"]),
        (result["permuted_errors"], reference["permuted"]),
    ):
        error = np.abs(actual - expected)
        print(
            f"swpa {seed}/{n_runs}/{window} {error.max():.17g} "
            f"{np.max(error / np.maximum(np.abs(expected), 1e-300)):.17g}"
        )
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)


def test_swpa_seed_and_paper_selection() -> None:
    rng = np.random.default_rng(83)
    x = rng.normal(size=(64, 5))
    y = 4 * x[:, 1] + rng.normal(size=len(x)) / 5
    cls = method_class("selection.swpa_pls")
    options = {"n_runs": 100, "n_components": 1, "window_size": 5, "seed": 41}
    first, second = (cls(**options).fit(x, y) for _ in range(2))
    np.testing.assert_array_equal(first.selected_indices_, second.selected_indices_)
    np.testing.assert_array_equal(
        first.fit_result_["p_values"], second.fit_result_["p_values"]
    )
    assert 1 in first.selected_indices_
