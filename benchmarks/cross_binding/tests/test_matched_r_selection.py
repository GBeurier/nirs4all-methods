"""Check the selection rules around the independently fitted R latent models."""

import numpy as np
import pls4all
import pytest

from benchmarks.cross_binding.qualification_scenarios import Scenario, generate
from benchmarks.parity_timing.registry import (
    R_PACKAGE_VERSIONS,
    _PlsCoefRankReference,
    _SelectivityRatioPlsReference,
    _VipKernelRankReference,
    _WvcScoresPlsReference,
    get_method,
)

# The underlying score calculations remain regression witnesses after retirement as references.
HISTORICAL_WITNESSES = {
    "variable_select_coef": _PlsCoefRankReference,
    "variable_select_sr": _SelectivityRatioPlsReference,
    "variable_select_vip": _VipKernelRankReference,
    "wvc_select": _WvcScoresPlsReference,
}


@pytest.mark.skipif("pls" not in R_PACKAGE_VERSIONS, reason="R pls is unavailable")
@pytest.mark.parametrize(
    "method_name, n, p, configuration",
    [
        ("variable_select_coef", 52, 18, {"n_components": 3, "top_k": 5, "n_targets": 2}),
        ("variable_select_coef", 54, 14, {"n_components": 2, "top_k": 7}),
        ("variable_select_vip", 52, 18, {"n_components": 3, "top_k": 5, "n_targets": 2}),
        ("variable_select_vip", 54, 14, {"n_components": 2, "top_k": 7}),
        ("variable_select_sr", 57, 17, {"n_components": 1, "top_k": 4}),
        ("variable_select_sr", 41, 29, {"n_components": 3, "top_k": 9}),
        ("wvc_select", 57, 17, {"n_components": 3, "top_k": 5, "normalize": True}),
        ("wvc_select", 41, 29, {"n_components": 3, "top_k": 5, "normalize": False}),
    ],
)
def test_historical_ports_match_r_on_the_named_witnesses(method_name, n, p, configuration):
    method = get_method(method_name)
    scenario = Scenario(method_name, method_name, n, p, configuration.get("n_targets", 1),
                        configuration["n_components"],
                        "student_t", seed=1729 + p)
    inputs = generate(scenario)
    x, y = inputs["x_train"], inputs["y_train"]
    reference = HISTORICAL_WITNESSES[method_name](**{
        key: value for key, value in configuration.items() if key != "n_targets"
    })
    reference.fit(x, y)
    expected = reference.predict(x)
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        ctx.num_threads = 1
        cfg.scale_x = cfg.scale_y = False
        with method.pls4all_fn(ctx, cfg, x, y, **configuration) as fitted:
            actual = fitted.matrix("mask").copy()
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "n, p, configuration, selected",
    [
        (57, 17, {"n_components": 3, "n_permutations": 19, "alpha": 0.05,
                  "randomization_seed": 13}, [2, 3, 4, 8]),
        (41, 29, {"n_components": 2, "n_permutations": 29, "alpha": 0.1,
                  "randomization_seed": 27, "n_targets": 2}, [0, 4, 10]),
    ],
)
def test_randomization_seeded_mask(n, p, configuration, selected):
    # Native 1.7.0 uses one continuous SplitMix64 stream across permutations.
    # The published null-calibration check is independent of these seed replays.
    method = get_method("randomization_select")
    scenario = Scenario(method.name, method.name, n, p, configuration.get("n_targets", 1),
                        configuration["n_components"], "student_t", seed=1729 + p)
    inputs = generate(scenario)
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        ctx.num_threads = 1
        cfg.scale_x = cfg.scale_y = False
        with method.pls4all_fn(ctx, cfg, inputs["x_train"], inputs["y_train"], **configuration) as fitted:
            actual = fitted.matrix("mask").copy()
    expected = np.zeros((1, p))
    expected[0, selected] = 1
    np.testing.assert_array_equal(actual, expected)
