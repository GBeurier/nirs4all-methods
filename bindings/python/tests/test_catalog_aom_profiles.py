# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent fold-local calibration witnesses for restricted AOM profiles."""

import numpy as np
import pytest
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


def test_moment_stack_matches_independent_foldwise_bases_and_oof_meta_fit(calibration):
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
    np.testing.assert_allclose(fitted.predict(query), expected, atol=2e-8, rtol=2e-8)
