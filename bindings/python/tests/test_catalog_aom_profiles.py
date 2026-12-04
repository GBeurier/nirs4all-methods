# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent fold-local calibration witnesses for restricted AOM profiles."""

import numpy as np
import pytest
import sklearn
from _reference_measurements import absolute_error, record_reference
from n4m.compose import aom_superblock
from n4m.ensemble import MomentStack
from n4m.model_selection import aom_search
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge


@pytest.fixture
def calibration():
    rng = np.random.default_rng(413)
    x = rng.normal(size=(28, 12)) + 2.0
    y = 5.0 + x[:, 2] - 2 * x[:, 3] + rng.normal(size=len(x)) / 5
    folds = np.arange(len(x), dtype=np.int32) % 4
    return x, y, folds


def _check_foldwise_reference(calibration, result, reference):
    x, y, folds = calibration
    expected = np.empty_like(y)
    for fold in range(4):
        train = folds != fold
        model = clone(reference).fit(x[train], y[train])
        expected[~train] = model.predict(x[~train]).ravel()
    np.testing.assert_array_equal(result["fold_ids"], folds)
    np.testing.assert_allclose(
        result["oof_predictions"].ravel(), expected, rtol=2e-8, atol=2e-8
    )
    holdout = x[:5] + np.linspace(-1.0, 1.0, x.shape[1])
    expected_final = clone(reference).fit(x, y).predict(holdout)
    actual_final = holdout @ result["input_coefficients"] + result["intercept"]
    np.testing.assert_allclose(
        actual_final.ravel(), expected_final.ravel(), rtol=2e-8, atol=2e-8
    )


def test_global_ridge_identity_operator_matches_independent_fold_fits(calibration):
    x, y, folds = calibration
    result = aom_search.aom_ridge_global(
        x,
        y,
        operators=["identity"],
        cv=4,
        fold_ids=folds,
        ridge_lambdas=[0.25],
        center_x=True,
        scale_x=False,
        center_y=True,
    )
    assert result["selected_operator_kind"] == 0
    _check_foldwise_reference(calibration, result, Ridge(alpha=0.25, solver="svd"))


def test_chain_sweep_identity_operator_matches_independent_fold_fits(calibration):
    x, y, folds = calibration
    result = aom_search.aom_chain_sweep_run(
        x,
        y,
        [["identity"]],
        cv=4,
        fold_ids=folds,
        ridge_lambdas=[0.25],
        center_x=True,
        scale_x=False,
        center_y=True,
    )
    assert result["n_chains"] == 1
    _check_foldwise_reference(calibration, result, Ridge(alpha=0.25, solver="svd"))


@pytest.mark.parametrize("shape", [(40, 8), (18, 18), (12, 24)])
@pytest.mark.parametrize("design", ["normal", "student", "reflectance"])
@pytest.mark.parametrize(("head", "parameter"), [("ridge", 0.02), ("ridge", 0.7), ("pls", 1), ("pls", 3)])
def test_chain_fixed_fit_held_out_predictions(shape, design, head, parameter):
    rng = np.random.default_rng(413)
    rows, features = shape
    wavelength = np.linspace(0.0, 1.0, features)
    if design == "normal":
        population = rng.normal(size=(rows + 5, features))
    elif design == "student":
        population = 25.0 + rng.standard_t(3, size=(rows + 5, features)) * 0.01
    else:
        bands = np.exp(-((wavelength - np.array([[0.3], [0.7]])) / 0.12) ** 2)
        population = 0.6 - rng.uniform(0.01, 0.2, size=(rows + 5, 2)) @ bands
        population += rng.normal(0.0, 0.002, size=population.shape)
    x, query = population[:rows], population[rows:]
    y = 2.0 * x[:, 2] - 3.0 * x[:, 3] + rng.normal(0.0, 0.01, size=rows)

    # Compute the zero-padded correlation with [-1/2, 0, 1/2] directly.
    padded = np.pad(population, ((0, 0), (1, 1)))
    derivative = (padded[:, 2:] - padded[:, :-2]) / 2.0
    oracle = (Ridge(alpha=parameter, solver="svd") if head == "ridge"
              else PLSRegression(n_components=parameter, scale=False))
    oracle.fit(derivative[:rows], y)
    result = aom_search.aom_chain_fixed_fit_run(
        x, y, [("finite_difference", (1,))], head=head, param=parameter,
        center_x=True, scale_x=False, center_y=True, scale_y=False,
    )
    got = query @ result["input_coefficients"] + result["intercept"]
    expected = oracle.predict(derivative[rows:])
    np.testing.assert_allclose(got.ravel(), expected.ravel(), atol=2e-8, rtol=2e-8)
    assert result["oof_predictions"].size == result["fold_ids"].size == 0


def test_superblock_ridge_single_unscaled_block_matches_fold_fits(calibration):
    x, y, folds = calibration
    result = aom_superblock.aom_ridge_superblock(
        x,
        y,
        operators=["identity"],
        cv=4,
        fold_ids=folds,
        alpha=0.25,
        block_scaling="none",
    )
    assert result["n_operators"] == 1
    _check_foldwise_reference(calibration, result, Ridge(alpha=0.25, solver="svd"))


def test_mkl_superblock_single_unscaled_block_matches_fold_fits(calibration):
    x, y, folds = calibration
    result = aom_superblock.aom_ridge_mkl_superblock(
        x,
        y,
        operators=["identity"],
        cv=4,
        fold_ids=folds,
        alpha=0.25,
        block_scaling="none",
        mkl_top_k=1,
    )
    _check_foldwise_reference(calibration, result, Ridge(alpha=0.25, solver="svd"))


def test_active_superblock_single_unscaled_block_matches_fold_fits(calibration):
    x, y, folds = calibration
    result = aom_superblock.aom_ridge_active_superblock(
        x,
        y,
        operators=["identity"],
        cv=4,
        fold_ids=folds,
        alpha=0.25,
        block_scaling="none",
        active_top_m=1,
    )
    _check_foldwise_reference(calibration, result, Ridge(alpha=0.25, solver="svd"))


def test_preset_sweep_selects_identity_for_planted_raw_linear_response(calibration):
    x, y, folds = calibration
    result = aom_search.aom_sweep_run(
        x,
        y,
        profile="compact",
        cv=4,
        fold_ids=folds,
        ridge_lambdas=[0.25],
        center_x=True,
        scale_x=False,
        center_y=True,
    )
    selected = int(result["selected_chain_id"])
    lo, hi = result["chain_offsets"][selected : selected + 2]
    np.testing.assert_array_equal(result["op_kinds"][lo:hi], [0])
    _check_foldwise_reference(calibration, result, Ridge(alpha=0.25, solver="svd"))


def test_pls_superblock_identity_matches_unscaled_pls1_fold_fits(calibration):
    x, y, folds = calibration
    result = aom_superblock.aom_pls_superblock(
        x,
        y,
        operators=["identity"],
        cv=4,
        fold_ids=folds,
        n_components=1,
        block_scaling="none",
    )
    _check_foldwise_reference(
        calibration, result, PLSRegression(n_components=1, scale=False)
    )


def test_ridge_pls_superblock_zero_penalty_matches_pls1_fold_fits(calibration):
    x, y, folds = calibration
    result = aom_superblock.aom_ridge_pls_superblock(
        x,
        y,
        operators=["identity"],
        cv=4,
        fold_ids=folds,
        n_components=1,
        ridge_lambda=0.0,
        block_scaling="none",
    )
    _check_foldwise_reference(
        calibration, result, PLSRegression(n_components=1, scale=False)
    )


def test_moment_stack_matches_independent_foldwise_bases_and_oof_meta_fit(
    calibration, record_property
):
    x, y, folds = calibration
    fitted = MomentStack(
        base_models=("ridge", "pls"),
        cv=4,
        fold_ids=folds,
        inner_cv=3,
        ridge_alpha=0.25,
        meta_alpha=0.01,
        n_components=1,
        scale_x=False,
    ).fit(x, y)
    references = (
        Ridge(alpha=0.25, solver="svd"),
        PLSRegression(n_components=1, scale=False),
    )
    expected_oof = np.empty((len(x), len(references)))
    for column, reference in enumerate(references):
        for fold in range(4):
            train = folds != fold
            model = clone(reference).fit(x[train], y[train])
            expected_oof[~train, column] = model.predict(x[~train]).ravel()
    np.testing.assert_allclose(
        fitted.base_oof_predictions_, expected_oof, rtol=2e-8, atol=2e-8
    )

    query = x[:5] + np.linspace(-1.0, 1.0, x.shape[1])
    bases = np.column_stack(
        [model.fit(x, y).predict(query).ravel() for model in references]
    )
    expected = Ridge(alpha=0.01, solver="svd").fit(expected_oof, y).predict(bases)
    predicted = fitted.predict(query)
    np.testing.assert_allclose(predicted, expected, atol=2e-8, rtol=2e-8)
    record_reference(
        record_property,
        "Four-fold ridge and PLS stack with five held-out queries",
        x,
        "scikit-learn Ridge(solver='svd') and PLSRegression(scale=False)",
        sklearn.__version__,
        [
            *absolute_error(
                "Ridge base OOF absolute error",
                fitted.base_oof_predictions_[:, 0],
                expected_oof[:, 0],
                2e-8 + 2e-8 * np.abs(expected_oof[:, 0]),
            ),
            *absolute_error(
                "PLS base OOF absolute error",
                fitted.base_oof_predictions_[:, 1],
                expected_oof[:, 1],
                2e-8 + 2e-8 * np.abs(expected_oof[:, 1]),
            ),
            *absolute_error(
                "Stack held-out prediction absolute error",
                predicted,
                expected,
                2e-8 + 2e-8 * np.abs(expected),
            ),
        ],
        seed=413,
    )


def _zero_padded_difference(x):
    padded = np.pad(x, ((0, 0), (1, 1)))
    return (padded[:, 2:] - padded[:, :-2]) / 2


def _aom_witness_data(rows, features, seed=413):
    generator = np.random.default_rng(seed)
    x = generator.normal(size=(rows, features)) * np.linspace(0.2, 1.4, features)
    y = 5 * x[:, 2] - 3 * x[:, 3] + generator.normal(size=rows) / 5
    folds = np.arange(rows, dtype=np.int32) % 4
    return x, y, folds


def _mean_fold_rmse(x, y, folds, n_components):
    scores = []
    for fold in np.unique(folds):
        train = folds != fold
        reference = PLSRegression(n_components=n_components, scale=False).fit(
            x[train], y[train]
        )
        predicted = reference.predict(x[~train]).ravel()
        scores.append(np.sqrt(np.mean((predicted - y[~train]) ** 2)))
    return np.mean(scores)


@pytest.mark.parametrize(("rows", "features"), [(32, 12), (16, 24)])
def test_aom_preprocessing_gates_match_independent_operator_outputs(rows, features):
    x, _, _ = _aom_witness_data(rows, features)
    operators = ["identity", ("finite_difference", [1])]
    difference = _zero_padded_difference(x)
    for mode, expected, weights in [
        ("hard", x, [[1.0, 0.0]]),
        ("soft", (x + difference) / 2, [[0.5, 0.5]]),
    ]:
        result = aom_search.aom_preprocess(x, operators=operators, gating_mode=mode)
        np.testing.assert_array_equal(result["weights"], weights)
        np.testing.assert_allclose(
            result["operator_outputs"].reshape(2, rows, features),
            [x, difference],
            rtol=0,
            atol=1e-14,
        )
        np.testing.assert_allclose(result["transformed"], expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize(("rows", "features"), [(32, 12), (16, 24)])
def test_global_aom_selects_the_minimum_of_independent_validation_grid(rows, features):
    x, y, folds = _aom_witness_data(rows, features)
    operators = ["identity", ("finite_difference", [1])]
    result = aom_search.aom_global_select(
        x,
        y,
        operators=operators,
        max_components=2,
        cv=4,
        fold_ids=folds,
        scale_x=False,
        scale_y=False,
    )
    transformed = [x, _zero_padded_difference(x)]
    expected = np.array(
        [
            [_mean_fold_rmse(design, y, folds, n) for n in (1, 2)]
            for design in transformed
        ]
    )
    op_index, component_index = np.unravel_index(expected.argmin(), expected.shape)
    actual_refit = result["predictions"].ravel()
    expected_refit = (
        PLSRegression(n_components=component_index + 1, scale=False)
        .fit(transformed[op_index], y)
        .predict(transformed[op_index])
        .ravel()
    )
    assert result["selected_operator_index"] == op_index
    assert result["selected_n_components"] == component_index + 1
    np.testing.assert_allclose(result["rmse_curves"], expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual_refit, expected_refit, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(("rows", "features", "seed"), [(32, 12, 401), (16, 24, 402)])
def test_pop_pls_uses_paired_validation_predictions_for_single_target(
    rows, features, seed
):
    x, y, folds = _aom_witness_data(rows, features, seed)
    # For one component, the POP adjoint update for each operator is exactly
    # the input-space map of one-component PLS fitted in that operator space.
    operators = ["identity", ("finite_difference", [1])]
    result = aom_search.aom_per_component_select(
        x,
        y,
        operators=operators,
        max_components=1,
        cv=4,
        fold_ids=folds,
        scale_x=False,
        scale_y=False,
    )
    transformed = [x, _zero_padded_difference(x)]
    scores = np.array([_mean_fold_rmse(design, y, folds, 1) for design in transformed])
    selected = scores.argmin()
    expected_refit = (
        PLSRegression(n_components=1, scale=False)
        .fit(transformed[selected], y)
        .predict(transformed[selected])
        .ravel()
    )
    np.testing.assert_array_equal(result["selected_operator_indices"], [selected])
    np.testing.assert_allclose(
        result["component_scores"][0], scores, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        result["prefix_scores"], scores[[selected]], rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        result["predictions"].ravel(), expected_refit, rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("profile", ["moment_stack", "linear_ridge_stack"])
def test_fixed_stack_roles_portable_recipes(profile):
    import json
    from pathlib import Path

    from n4m.ensemble import LinearRidgeStackRegressor
    from n4m.roles import AOMChainSweep
    from n4m.roles import Ridge as NativeRidge

    recipe_path = Path(__file__).parents[3] / f"parity/fixtures/{profile}_fixed_roles_v1.json"
    fixture = json.loads(recipe_path.read_text(encoding="utf-8"))
    x = np.asarray(fixture["x_train"])
    y = np.asarray(fixture["y_train"])
    query = np.asarray(fixture["x_test"])
    folds = np.asarray(fixture["fold_ids"], dtype=np.int32)
    models = [
        AOMChainSweep(**base["params"]).fit(x, y, fold_ids=folds)
        for base in fixture["base_models"]
    ]
    diagnostics = [base.fit_result_ for base in models]
    for result in diagnostics:
        np.testing.assert_array_equal(result["fold_ids"], folds)
    oof = np.column_stack([result["oof_predictions"] for result in diagnostics])
    bases = np.column_stack([base.predict(query) for base in models])
    meta = NativeRidge(**fixture["meta_model"]["params"]).fit(oof, y)
    predictions = meta.predict(bases)
    if profile == "moment_stack":
        fitted = MomentStack(
            base_models=("ridge", "pls"), cv=4, fold_ids=folds, inner_cv=3,
            ridge_alpha=0.25, meta_alpha=0.01, n_components=1, scale_x=False,
        ).fit(x, y)
        wrapper_oof = fitted.base_oof_predictions_
    else:
        fitted = LinearRidgeStackRegressor(
            operators=("identity", ("finite_difference", (1,))), cv=4, fold_ids=folds,
            inner_cv=3, alphas=(0.25,), meta_alphas=(0.01,),
        ).fit(x, y)
        wrapper_oof = fitted.oof_predictions_
    np.testing.assert_allclose(wrapper_oof, oof, rtol=2e-8, atol=2e-8)
    np.testing.assert_allclose(fitted.predict(query), predictions, rtol=2e-8, atol=2e-8)
    for name, actual in (
        ("oof_predictions", oof), ("base_predictions", bases), ("predictions", predictions),
    ):
        expected = np.asarray(fixture[name])
        np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=2e-8)
        print(f"python {name} {np.max(np.abs(actual - expected)):.17e}")


def test_score_only_chain_role_returns_only_candidate_observations(calibration):
    from n4m.roles import AomChainScores

    x, y, _ = calibration
    folds = np.arange(len(x), dtype=np.int32) % 3
    strengths = [0.125, 1.0]
    result = AomChainScores(
        chain_offsets=[0, 1], op_kinds=[0], param_offsets=[0, 0],
        chain_params=[], ridge_lambdas=strengths, scale_x=False, scale_y=False,
    ).run(x, y, fold_ids=folds)
    expected_scores = []
    for alpha in strengths:
        residuals = np.empty_like(y)
        for fold in range(3):
            train = folds != fold
            x_train, y_train = x[train], y[train]
            x_mean, y_mean = x_train.mean(axis=0), y_train.mean()
            centered = x_train - x_mean
            coef = np.linalg.solve(
                centered.T @ centered + alpha * np.eye(x.shape[1]),
                centered.T @ (y_train - y_mean),
            )
            residuals[~train] = y[~train] - ((x[~train] - x_mean) @ coef + y_mean)
        expected_scores.append(np.sqrt(np.mean(np.square(residuals))))
    np.testing.assert_array_equal(result["candidate_scores"][:, 3], strengths)
    np.testing.assert_allclose(result["candidate_scores"][:, 4], expected_scores, rtol=0, atol=1e-10)
    assert result["score_only"] == 1
    assert result["predictions"].size == result["oof_predictions"].size == result["input_coefficients"].size == 0


def test_score_only_two_chain_role_matches_foldwise_ridge(record_property):
    from benchmarks.cross_binding.sdk_diagnostic_supplements import (
        aom_score_cases,
        score_aom_candidates,
    )

    for profile in aom_score_cases():
        expected = score_aom_candidates(profile.inputs, profile.parameters, reference=True)
        actual = score_aom_candidates(profile.inputs, profile.parameters, reference=False)
        for field in ("candidate_indices", "ridge_lambdas", "score_only", "fitted_elements"):
            np.testing.assert_array_equal(actual[field], expected[field], err_msg=field)
        tolerance = profile.tolerance["atol"]
        np.testing.assert_allclose(actual["cv_rmse"], expected["cv_rmse"], rtol=0, atol=tolerance)
        record_reference(
            record_property, profile.label, profile.inputs["X"], profile.implementation,
            np.__version__, absolute_error("Candidate CV RMSE", actual["cv_rmse"],
                                           expected["cv_rmse"], tolerance),
        )
