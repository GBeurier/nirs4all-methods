# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Closed-form checks for selectors without a verified published selector."""

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError


def test_st_select_unshrunk_orthogonal_single_component():
    x = np.tile([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], (6, 1))
    y = 2.0 + 3.0 * x[:, 0]
    fit = roles.ST(n_components=1, shrink=[0.0], n_segments=3, seed=2).fit(x, y)
    np.testing.assert_array_equal(fit.selected_indices_, [0])
    np.testing.assert_allclose(
        fit.fit_result_["coefficients"].ravel(), [3.0, 0.0], atol=1e-12
    )


@pytest.mark.parametrize("normalize", [False, True])
def test_wvc_top_k_single_component(normalize):
    x = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    y = 3.0 * x[:, 0] - 4.0 * x[:, 1]
    fit = roles.WVC(top_k=1, n_components=1, normalize=normalize).fit(x, y)
    score = np.array([0.75, 1.0]) if normalize else np.sqrt(2) * np.array([0.6, 0.8])
    np.testing.assert_allclose(
        fit.fit_result_["final_scores"].ravel(), score, atol=1e-12
    )
    np.testing.assert_array_equal(fit.selected_indices_, [1])


def test_wvc_cumulative_scores_cover_every_component():
    x = np.random.default_rng(126).normal(size=(30, 8))
    result = roles.WVC(n_components=3, top_k=3).fit(x, x[:, 2] - x[:, 7]).fit_result_
    assert result["wvc_scores"].shape == (x.shape[1], 3)
    np.testing.assert_array_equal(result["wvc_scores"][:, -1], result["final_scores"].ravel())


@pytest.mark.parametrize(
    ("selector", "options"),
    [(roles.WVC, {"top_k": 3}), (roles.WVCThreshold, {"threshold": 0.0})],
)
def test_wvc_response_offset_cannot_drive_residual_components(selector, options):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(32, 12))
    # Both the shift and the mean of these integer responses are exactly representable.
    y = rng.integers(-32, 33, len(x)).astype(float)
    expected, shifted = (
        selector(n_components=4, **options).fit(x, y + offset)
        for offset in (0.0, 2.0**20)
    )
    np.testing.assert_array_equal(expected.selected_indices_, shifted.selected_indices_)
    for field in ("weights_w", "loadings_p", "y_loadings_q", "wvc_scores"):
        np.testing.assert_array_equal(expected.fit_result_[field], shifted.fit_result_[field])


def test_wvc_threshold_names_the_rejected_component():
    x = np.random.default_rng(42).normal(size=(30, 6))
    with pytest.raises(N4MError, match="threshold 10 zeroes every weight of component 1"):
        roles.WVCThreshold(n_components=1, threshold=10.0).fit(x, x[:, 0] + x[:, 1])


def test_ipw_keeps_the_strongest_feature_when_threshold_excludes_all():
    x = np.random.default_rng(42).normal(size=(30, 6))
    fit = roles.IPW(n_iterations=1, threshold=0.99, n_components=1).fit(x, x[:, 0])
    assert fit.fit_result_["early_stop"] == 1
    np.testing.assert_array_equal(fit.selected_indices_, [0])


def test_mcuve_recorded_row_permutations_follow_sample_order():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(30, 6))
    y = x[:, 0] + x[:, 1]
    noise = rng.random(x.shape)
    rows = [rng.permutation(len(x)) for _ in range(5)]

    def scores(order, permutations):
        draws = [noise[order].ravel(order="F"), *permutations]
        model = roles.UVE(n_components=2, resampling="monte_carlo", n_runs=5)
        return model.fit(x[order], y[order], draws=draws).fit_result_["real_stability_scores"]

    reverse = np.arange(len(x))[::-1]
    np.testing.assert_array_equal(
        scores(np.arange(len(x)), rows), scores(reverse, [reverse[row] for row in rows])
    )


def test_mcuve_chooses_components_by_leave_one_out_press():
    """The stability equals that of scikit-learn fits, one for each component count."""
    cross_decomposition = pytest.importorskip("sklearn.cross_decomposition")
    rng = np.random.default_rng(5)
    x = rng.normal(size=(24, 6)) @ np.diag([5, 4, 3, 2, 1, 1])
    y = x @ [0.1, 0.2, 0, 1, 2, 0] + 3.0 * rng.normal(size=24)
    noise = rng.random(x.shape)
    rows = [rng.permutation(24) for _ in range(4)]
    z = np.hstack([x, noise])

    def fit(k, train):
        model = cross_decomposition.PLSRegression(n_components=k, scale=False)
        return model.fit(z[train], y[train])

    chosen, coefficients = [], []
    for permutation in rows:
        train = permutation[:18]
        press = [
            sum(
                (y[i] - fit(k, train[train != i]).predict(z[[i]]).item()) ** 2
                for i in train
            )
            for k in range(1, 5)
        ]
        chosen.append(int(np.argmin(press)) + 1)
        coefficients.append(fit(chosen[-1], train).coef_.ravel())
    assert len(set(chosen)) > 1
    stability = np.abs(
        np.mean(coefficients, axis=0) / np.std(coefficients, axis=0, ddof=1)
    )

    model = roles.UVE(
        n_components=4, resampling="monte_carlo", n_runs=4, noise_scale=1.0
    )
    result = model.fit(x, y, draws=[noise.ravel(order="F"), *rows]).fit_result_
    scores = [result["real_stability_scores"], result["noise_stability_scores"]]
    np.testing.assert_allclose(np.ravel(scores), stability, rtol=1e-9)


@pytest.mark.parametrize(
    ("selector", "options"),
    [
        ("BVE", {}),
        ("CARS", {"n_runs": 10}),
        ("CARS", {"n_runs": 10, "lv_rule": "minimum"}),
        ("GA", {"autoscaling": "raw"}),
        ("GA", {"autoscaling": "center"}),
        ("IPW", {}),
        ("IRF", {"n_components": 2, "window_size": 3, "initial_intervals": 3, "n_iterations": 20}),
        ("IRIV", {}),
        ("REP", {}),
        ("RandomFrog", {"n_components": 2, "n_iterations": 20, "top_k": 3}),
        ("ST", {}),
        ("Shaving", {"comp_type": "CV"}),
        ("Shaving", {"comp_type": "max"}),
        ("SiPLS", {}),
        ("Stability", {"top_k": 3}),
        ("T2", {}),
        ("VISSA", {"n_submodels": 60}),
    ],
)
def test_one_row_with_another_target_value_is_refused(selector, options):
    """An inner fold without that row has a constant target: every error is NaN."""
    x = np.random.default_rng(0).normal(size=(20, 12))
    y = np.r_[np.zeros(19), 1.0]
    with pytest.raises(N4MError, match="constant within an inner training fold"):
        getattr(roles, selector)(**options).fit(x, y)


@pytest.mark.parametrize(
    ("selector", "options"),
    [
        ("BVE", {}),
        ("IPW", {}),
        ("REP", {}),
        ("ST", {}),
        ("Shaving", {}),
        ("T2", {}),
        ("BiPLS", {"n_intervals": 3}),
        ("CARS", {}),
        ("IRF", {"n_iterations": 20, "window_size": 4, "initial_intervals": 2}),
        ("RandomFrog", {"n_components": 2, "n_iterations": 20, "top_k": 3, "cv": 5}),
        ("SCARS", {"n_loops": 5, "n_monte_carlo": 10, "sample_ratio": 0.8}),
        ("SiPLS", {"interval_width": 4}),
        ("Stability", {"n_runs": 50, "top_k": 3}),
        ("VISSA", {"n_submodels": 60}),
        ("VISSA", {"n_submodels": 60, "pretreatment": "autoscaling"}),
    ],
)
def test_rounding_of_a_constant_fold_mean_is_not_fitted(selector, options):
    """The mean of rows equal to 0.1 is not exactly 0.1; pls and plsVarSel give NaN."""
    x = np.random.default_rng(0).normal(size=(20, 12))
    y = np.r_[np.full(19, 0.1), 0.3]
    with pytest.raises(N4MError, match="constant within an inner training fold|non-finite"):
        getattr(roles, selector)(**options).fit(x, y)
