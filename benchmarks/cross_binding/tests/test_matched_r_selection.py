"""Check the selection rules around the independently fitted R latent models."""

import numpy as np
import pls4all
import pytest

from benchmarks.cross_binding.qualification_scenarios import Scenario, generate
from benchmarks.parity_timing.registry import R_PACKAGE_VERSIONS, get_method

pytestmark = pytest.mark.skipif("pls" not in R_PACKAGE_VERSIONS, reason="R pls is unavailable")


@pytest.mark.parametrize(
    "method_name, n, p, configuration",
    [
        ("bipls_select", 57, 17, {"n_components": 2, "interval_width": 4, "min_intervals": 2}),
        ("bipls_select", 41, 29, {"n_components": 3, "interval_width": 6, "min_intervals": 3}),
        ("bve_select", 57, 17, {"n_components": 2, "n_steps": 3, "min_features": 5}),
        ("bve_select", 41, 29, {"n_components": 3, "n_steps": 15, "min_features": 6}),
        ("shaving_select", 57, 17, {"n_components": 2, "n_steps": 3, "min_features": 2,
                                    "shave_fraction": 0.1}),
        ("shaving_select", 41, 29, {"n_components": 3, "n_steps": 10, "min_features": 6,
                                    "shave_fraction": 0.75}),
        ("variable_select_sr", 57, 17, {"n_components": 1, "top_k": 4}),
        ("variable_select_sr", 41, 29, {"n_components": 3, "top_k": 9}),
        ("wvc_select", 57, 17, {"n_components": 3, "top_k": 5, "normalize": True}),
        ("wvc_select", 41, 29, {"n_components": 3, "top_k": 5, "normalize": False}),
        ("wvc_threshold_select", 57, 17, {"n_components": 2, "min_selected": 1,
                                          "threshold_factor": 1.2, "normalize": True}),
        ("wvc_threshold_select", 41, 29, {"n_components": 3, "min_selected": 4,
                                          "threshold_factor": 0.5, "score_threshold": 1e6,
                                          "normalize": False}),
    ],
)
def test_r_selection_masks_on_matched_policies(method_name, n, p, configuration):
    method = get_method(method_name)
    scenario = Scenario(method_name, method_name, n, p, 1, configuration["n_components"],
                        "student_t", seed=1729 + p)
    inputs = generate(scenario)
    x, y = inputs["x_train"], inputs["y_train"]
    reference = method.r_reference(**configuration)
    reference.fit(x, y)
    expected = reference.predict(x)
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        ctx.num_threads = 1
        cfg.scale_x = cfg.scale_y = False
        with method.pls4all_fn(ctx, cfg, x, y, **configuration) as fitted:
            actual = fitted.matrix("mask").copy()
    np.testing.assert_array_equal(actual, expected)
    if configuration.get("score_threshold") == 1e6:
        assert np.count_nonzero(actual) == configuration["min_selected"]
