# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import numpy as np
import pls4all
import pytest
from n4m.feature_selection.wrapper import EMCUVE
from n4m.roles import EMCUVE as Emcuve
from pls4all.sklearn import EMCUVESelector


def data_and_draws():
    rng = np.random.default_rng(1284)
    x = rng.normal(size=(28, 8))
    y = 2 * x[:, 0] - x[:, 3] + rng.normal(size=len(x)) / 5
    draws = [
        [
            *(np.sort(rng.choice(len(x), 19, replace=False)) for _ in range(12)),
            rng.random(x.size),
        ]
        for _ in range(3)
    ]
    return x, y, draws


def test_emcuve_members_vote_on_their_own_calibration_subsets():
    x, y, draws = data_and_draws()
    options = {"sample_size": 19, "n_runs": 12, "n_components": 2}
    single = [
        Emcuve(**options, n_ensembles=1).fit(x, y, draws=records).fit_result_
        for records in draws
    ]
    combined = [record for member in draws for record in member]
    ensemble = Emcuve(**options, n_ensembles=3, vote_threshold=2 / 3)
    result = ensemble.fit(x, y, draws=combined).fit_result_
    frequencies = np.mean([r["vote_frequencies"] for r in single], axis=0)
    np.testing.assert_array_equal(result["vote_frequencies"], frequencies)
    np.testing.assert_allclose(
        result["mean_real_stability_scores"],
        np.mean([r["mean_real_stability_scores"] for r in single], axis=0),
        rtol=1e-14,
    )
    np.testing.assert_array_equal(
        result["noise_thresholds"].ravel(),
        [r["noise_thresholds"].item() for r in single],
    )
    np.testing.assert_array_equal(
        np.sort(ensemble.selected_indices_),
        np.flatnonzero(frequencies.ravel() >= 2 / 3),
    )
    np.testing.assert_array_equal(
        ensemble.fit(x, y, draws=combined).fit_result_["noise_thresholds"],
        result["noise_thresholds"],
    )
    changed = Emcuve(**options, n_ensembles=1).fit(
        x, y, draws=[*draws[1][:-1], draws[0][-1]]
    )
    assert not np.allclose(
        changed.fit_result_["mean_real_stability_scores"],
        single[0]["mean_real_stability_scores"],
    )


def test_emcuve_scale_and_positive_vote_limit():
    x, y, draws = data_and_draws()
    options = {
        "sample_size": 19,
        "n_runs": 12,
        "n_ensembles": 1,
        "vote_threshold": 1e-12,
    }
    model = Emcuve(**options).fit(x, y, draws=draws[0])
    scaled = Emcuve(**options, noise_scale=1e-13).fit(3 * x, 2 * y, draws=draws[0])
    np.testing.assert_array_equal(model.selected_indices_, scaled.selected_indices_)
    for key in ("mean_real_stability_scores", "noise_thresholds"):
        np.testing.assert_allclose(
            model.fit_result_[key], scaled.fit_result_[key], atol=1e-12, rtol=1e-10
        )
    np.testing.assert_array_equal(
        np.sort(model.selected_indices_),
        np.flatnonzero(model.fit_result_["vote_frequencies"]),
    )
    # Zero reliability in the artificial block exercises equality at the cutoff.
    model.fit(x, y, draws=[*draws[0][:-1], np.zeros(x.size)])
    np.testing.assert_array_equal(
        np.sort(model.selected_indices_), np.arange(x.shape[1])
    )


def test_emcuve_literal_cutoff_and_empty_support():
    x, y, draws = data_and_draws()
    minus_y = (y.max() - y) / np.ptp(y)
    noise = np.column_stack((minus_y, 0.6 * minus_y + 0.4 * draws[0][-1][: len(y)]))
    records = [*draws[0][:-1], noise.ravel()]
    options = {
        "sample_size": 19,
        "n_runs": 12,
        "n_components": 1,
        "n_ensembles": 1,
        "noise_features": 2,
        "noise_scale": 50,
    }
    literal = Emcuve(**options).fit(x, y, draws=records)
    alternate = Emcuve(**options, threshold_mode="max_abs").fit(x, y, draws=records)
    assert literal.fit_result_["noise_thresholds"].item() < (
        alternate.fit_result_["noise_thresholds"].item()
    )
    assert set(literal.selected_indices_) > set(alternate.selected_indices_)
    assert alternate.selected_indices_.size == 0
    assert alternate.transform(x).shape == (len(x), 0)
    assert Emcuve.from_n4me(alternate.to_n4me()).selected_indices_.size == 0


@pytest.mark.parametrize("threshold_mode", [0, 1])
def test_emcuve_seeded_direct_and_generic_binding_agree(threshold_mode):
    x, y, _ = data_and_draws()
    options = {"sample_size": 19, "n_runs": 12, "noise_seed": 421, "n_ensembles": 3}
    model = Emcuve(
        **options, threshold_mode=("abs_max", "max_abs")[threshold_mode]
    ).fit(x, y)
    direct = EMCUVE(**options, threshold_mode=threshold_mode).fit(x, y)
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        cfg.n_components = 2
        cfg.solver = pls4all.Solver.SIMPLS
        with pls4all.emcuve_select(
            ctx, cfg, x, y, **options, threshold_mode=threshold_mode
        ) as fit:
            np.testing.assert_array_equal(
                fit.vector_int64("selected_indices"), model.selected_indices_
            )
            for field in (
                "mean_real_stability_scores",
                "vote_frequencies",
                "noise_thresholds",
            ):
                np.testing.assert_array_equal(
                    fit.matrix(field), model.fit_result_[field]
                )
    legacy_binding = EMCUVESelector(**options, threshold_mode=threshold_mode).fit(x, y)
    for wrapper in (direct, legacy_binding):
        np.testing.assert_array_equal(
            wrapper.selected_indices_, model.selected_indices_
        )
        np.testing.assert_array_equal(
            wrapper.scores_, model.fit_result_["mean_real_stability_scores"].ravel()
        )


def test_emcuve_draw_validation():
    x, y, draws = data_and_draws()
    model = Emcuve(sample_size=19, n_runs=12, n_ensembles=1)
    for records in (
        draws[0][:-1],
        [*draws[0], np.array([0.0])],
        [np.zeros(19), *draws[0][1:]],
        [np.arange(19) + len(x), *draws[0][1:]],
        [*draws[0][:-1], 2 * np.ones(x.size)],
    ):
        with pytest.raises(RuntimeError, match="draw|calibration subset"):
            model.fit(x, y, draws=records)
    for params in ({"sample_size": 29}, {"sample_size": 2}, {"vote_threshold": 0.0}):
        with pytest.raises(RuntimeError, match="sample_size|vote_threshold"):
            Emcuve(**params).fit(x, y)
