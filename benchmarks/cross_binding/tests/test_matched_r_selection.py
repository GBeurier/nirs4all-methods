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
        ("spa_select", 58, 18, {"n_components": 2, "top_k": 8, "n_targets": 2}),
        ("spa_select", 51, 14, {"n_components": 3, "top_k": 5}),
        ("rep_select", 57, 14, {"n_components": 2, "n_steps": 10, "min_features": 6,
                                "remove_count": 3, "n_targets": 2}),
        ("rep_select", 54, 18, {"n_components": 3, "n_steps": 4, "min_features": 5,
                                "remove_count": 2}),
        ("ipw_select", 52, 18, {"n_components": 3, "n_iterations": 5, "top_k": 6,
                                "damping": 0.1, "weight_floor": 0.9, "n_targets": 2}),
        ("ipw_select", 51, 14, {"n_components": 3, "n_iterations": 3, "top_k": 4,
                                "damping": 0.7, "weight_floor": 0.01}),
        ("st_select", 52, 18, {"n_components": 3, "thresholds": [0.0, 0.2, 1.0], "min_selected": 5,
                               "n_targets": 2}),
        ("st_select", 51, 14, {"n_components": 2, "thresholds": [0.75, 0.6, 0.95], "min_selected": 4}),
        ("t2_select", 52, 18, {"n_components": 3, "alpha_thresholds": [0.08, 0.5, 0.01],
                               "min_selected": 4, "n_targets": 2}),
        ("t2_select", 51, 14, {"n_components": 3, "alpha_thresholds": [0.001, 0.002],
                               "min_selected": 5}),
        ("scars_select", 58, 18, {"n_components": 2, "n_iterations": 5, "min_features": 4,
                                  "sample_fraction": 0.6, "seed": 37, "n_targets": 2}),
        ("scars_select", 53, 14, {"n_components": 3, "n_iterations": 1, "min_features": 3,
                                  "sample_fraction": 0.8, "seed": 23}),
        ("iriv_select", 49, 9, {"n_components": 2, "max_rounds": 2, "fold": 4,
                               "seed": 0, "n_targets": 2}),
        ("iriv_select", 45, 13, {"n_components": 3, "max_rounds": 2, "fold": 3, "seed": 19}),
        ("irf_select", 58, 18, {"n_components": 3, "n_iterations": 18, "window_size": 2,
                               "initial_intervals": 1, "top_k": 8, "seed": 0, "n_targets": 2}),
        ("irf_select", 52, 18, {"n_components": 3, "n_iterations": 14, "window_size": 5,
                               "initial_intervals": 7, "top_k": 4, "seed": 23}),
        ("vip_spa_select", 58, 18, {"n_components": 3, "vip_threshold": 0.3, "top_k": 7,
                                   "n_targets": 2}),
        ("vip_spa_select", 52, 18, {"n_components": 2, "vip_threshold": 10.0, "top_k": 4}),
        ("vissa_select", 52, 18, {"n_components": 3, "n_iterations": 5, "n_submodels": 35,
                                  "ratio_kept": 0.1, "threshold": 0.65, "floor_probability": 0.05,
                                  "seed": 17, "n_targets": 2}),
        ("vissa_select", 43, 16, {"n_components": 2, "n_iterations": 6, "n_submodels": 24,
                                  "ratio_kept": 0.2, "threshold": 0.49, "floor_probability": 0.2,
                                  "seed": 13}),
        ("random_frog_select", 58, 18, {"n_components": 2, "n_iterations": 19,
                                       "initial_size": 5, "min_size": 3, "max_size": 6,
                                       "top_k": 8, "seed": 5, "n_targets": 2}),
        ("random_frog_select", 52, 18, {"n_components": 3, "n_iterations": 11,
                                       "initial_size": 5, "min_size": 5, "max_size": 5,
                                       "top_k": 6, "seed": 41}),
        ("ga_select", 53, 12, {"n_components": 2, "n_generations": 6, "population_size": 5,
                               "min_features": 2, "max_features": 8, "mutation_rate": 1.0,
                               "seed": 13, "n_targets": 2}),
        ("ga_select", 47, 21, {"n_components": 3, "n_generations": 4, "population_size": 9,
                               "min_features": 5, "max_features": 9, "mutation_rate": 0.0,
                               "seed": 23}),
        ("pso_select", 43, 9, {"n_components": 5, "n_swarm": 3, "n_iterations": 4,
                               "w": 0.0, "c1": 0.0, "c2": 1.5, "v_max": 0.5, "seed": 7}),
        ("pso_select", 47, 21, {"n_components": 2, "n_swarm": 4, "n_iterations": 7,
                                "w": 0.8, "c1": 1.3, "c2": 1.5, "v_max": 4, "seed": 11,
                                "n_targets": 2}),
        ("cars_select", 52, 23, {"n_components": 2, "n_iterations": 1, "min_features": 6}),
        ("cars_select", 47, 21, {"n_components": 3, "n_iterations": 7,
                                 "min_features": 4, "n_targets": 2}),
        ("stability_select", 58, 18, {"n_components": 2, "top_k": 5, "n_targets": 2}),
        ("stability_select", 42, 16, {"n_components": 3, "top_k": 7}),
        ("uve_select", 59, 19, {"n_components": 3, "noise_features": 2,
                                "noise_seed": (1 << 64) - 2, "n_targets": 2}),
        ("uve_select", 41, 12, {"n_components": 2, "noise_features": 6, "noise_seed": 13}),
        ("emcuve_select", 55, 16, {"n_components": 2, "noise_features": 2, "noise_seed": 13,
                                   "n_ensembles": 3, "vote_threshold": 1.0}),
        ("emcuve_select", 41, 12, {"n_components": 2, "noise_features": 6, "noise_seed": 19,
                                   "n_ensembles": 4, "vote_threshold": 0.25, "n_targets": 2}),
        ("randomization_select", 57, 17, {"n_components": 3, "n_permutations": 19,
                                          "alpha": 0.05, "randomization_seed": 13}),
        ("randomization_select", 41, 29, {"n_components": 2, "n_permutations": 29,
                                          "alpha": 0.1, "randomization_seed": 27, "n_targets": 2}),
        ("variable_select_coef", 52, 18, {"n_components": 3, "top_k": 5, "n_targets": 2}),
        ("variable_select_coef", 54, 14, {"n_components": 2, "top_k": 7}),
        ("variable_select_vip", 52, 18, {"n_components": 3, "top_k": 5, "n_targets": 2}),
        ("variable_select_vip", 54, 14, {"n_components": 2, "top_k": 7}),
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
    scenario = Scenario(method_name, method_name, n, p, configuration.get("n_targets", 1),
                        configuration["n_components"],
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
