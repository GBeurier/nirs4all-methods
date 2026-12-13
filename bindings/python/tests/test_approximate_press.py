"""Regression for a leave-one-out fold with no estimable latent direction."""

import numpy as np
import pls4all


def test_two_rows_use_the_held_out_error_of_the_training_mean():
    x = np.array([[1.0], [3.0]])
    y = np.array([[5.0], [8.0]])
    with (
        pls4all.Context() as ctx,
        pls4all.Config() as cfg,
        pls4all.approximate_press_compute(ctx, cfg, x, y, max_components=1) as result,
    ):
        np.testing.assert_array_equal(result.matrix("press_per_component"), [[18.0]])
        np.testing.assert_array_equal(result.matrix("rmse_per_component"), [[3.0]])
        assert result.scalar("selected_n_components_d") == 1.0
