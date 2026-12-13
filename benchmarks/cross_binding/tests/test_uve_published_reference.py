# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import json

import numpy as np
import pytest
from n4m.roles._base import method_class

from benchmarks.cross_binding.qualify_draws_published import (
    SkipCell,
    band_data,
    numeric_check,
)
from benchmarks.cross_binding.stochastic_diagnostic_references import run_draw_reference


@pytest.mark.parametrize(("seed", "n_components"), [(400, 3), (405, 2), (410, 2)])
def test_plsvarsel_raw_and_completed_uve(seed, n_components):
    x, y = band_data(seed, 30, 20)
    try:
        reference = run_draw_reference(
            "uve.R",
            {
                "x": x.ravel().tolist(),
                "y": y.tolist(),
                "seed": seed,
                "n_components": n_components,
            },
        )
    except SkipCell as exc:
        pytest.skip(str(exc))
    expected = reference["result"]
    constructor = method_class("selection.uve")
    for minimum, key in [(0, "raw_selected_indices"), (-1, "selected_indices")]:
        model = constructor(
            n_components=n_components, profile="plsvarsel", min_features=minimum
        )
        model.fit(x, y, draws=reference["records"])
        np.testing.assert_array_equal(
            np.sort(model.selected_indices_), np.sort(expected[key])
        )
        fit = model.fit_result_
        np.testing.assert_array_equal(
            np.sort(fit["raw_selected_indices"]),
            np.sort(expected["raw_selected_indices"]),
        )
        checks = {
            field: numeric_check(expected[field], fit[field])
            for field in (
                "real_stability_scores",
                "noise_stability_scores",
                "noise_threshold",
            )
        }
        print(
            json.dumps(
                {
                    "method": "uve",
                    "seed": seed,
                    "min_features": minimum,
                    "raw_count": len(expected["raw_selected_indices"]),
                    "version": reference["version"],
                    "checks": checks,
                }
            )
        )
        assert all(check["within_tolerance"] for check in checks.values()), checks


def test_native_uve_preserves_empty_raw_support_after_completion():
    constructor = method_class("selection.uve")
    rng = np.random.default_rng(16)
    x = rng.normal(size=(24, 10))
    y = rng.normal(size=24)
    draws = [rng.random(x.shape).ravel()]
    # The paper-faithful default keeps the raw support; min_features=-1 completes it.
    raw = constructor().fit(x, y, draws=draws)
    completed = constructor(min_features=-1).fit(x, y, draws=draws)
    assert raw.fit_result_["raw_selected_indices"].size == 0
    assert raw.selected_indices_.size == 0
    assert raw.transform(x).shape == (len(x), 0)
    restored = constructor.from_n4me(raw.to_n4me())
    assert restored.selected_indices_.size == 0
    assert restored.transform(x).shape == (len(x), 0)
    assert completed.fit_result_["raw_selected_indices"].size == 0
    assert completed.selected_indices_.size == 2
    assert completed.fit_result_["selected_count"] == 2
