# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

from pathlib import Path

import numpy as np
import pytest
from n4m.roles import method_class

from benchmarks.cross_binding.selector_references.recorded_r_selector import (
    ReferenceUnavailable,
    run,
)


@pytest.mark.parametrize(
    ("n_runs", "ratio", "n_components", "threshold", "seed"),
    [(10, 0.75, 3, None, 271), (17, 0.65, 2, 0.0, 51), (6, 0.85, 4, 25.0, 23)],
)
def test_mc_uve_plsvarsel_live_reference(
    tmp_path: Path,
    n_runs: int,
    ratio: float,
    n_components: int,
    threshold: float | None,
    seed: int,
) -> None:
    rng = np.random.default_rng(5155)
    x = rng.normal(size=(44, 8))
    y = 2 * x[:, 1] - x[:, 4] + 0.7 * x[:, 0] + 0.45 * rng.normal(size=len(x))
    options = {"ncomp": n_components, "N": n_runs, "ratio": ratio}
    if threshold is not None:
        options["MCUVE.threshold"] = threshold
    try:
        reference = run("mc_uve_plsvarsel", "plsVarSel", x, y, options, seed, tmp_path)
    except ReferenceUnavailable as error:
        pytest.skip(str(error))
    cls = method_class("selection.uve")
    fitted = cls(
        profile="plsvarsel",
        min_features=-1,
        n_components=n_components,
        n_runs=n_runs,
        ratio=ratio,
        stability_threshold=-1.0 if threshold is None else threshold,
    ).fit(x, y, draws=reference["draws"])
    result = fitted.fit_result_
    np.testing.assert_array_equal(fitted.selected_indices_, reference["selected"])
    np.testing.assert_array_equal(
        result["raw_selected_indices"],
        np.flatnonzero(
            np.asarray(reference["reliability"][: x.shape[1]]) > reference["threshold"]
        ),
    )
    actual = np.r_[
        result["real_stability_scores"].ravel(),
        result["noise_stability_scores"].ravel(),
        result["noise_threshold"],
    ]
    expected = np.asarray(reference["reliability"] + [reference["threshold"]])
    error = np.abs(actual - expected)
    print(
        f"MC-UVE {seed}/{n_runs}/{ratio} {error.max():.17g} "
        f"{np.max(error / np.maximum(np.abs(expected), 1e-300)):.17g}"
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)
