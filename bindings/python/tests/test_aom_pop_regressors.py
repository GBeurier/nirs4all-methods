# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""AOM-PLS and POP-PLS regressors, and AOM ridge, against their plain models."""

import numpy as np
import pytest
from n4m import roles
from n4m.model_selection.aom_search import AOMPLSRegressor, POPPLSRegressor
from sklearn.base import clone, is_regressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import PredefinedSplit

BOTH = pytest.mark.parametrize(
    "cls", [AOMPLSRegressor, POPPLSRegressor], ids=["AOMPLSRegressor", "POPPLSRegressor"]
)
OPERATORS = ["identity", ("savgol_smooth", [5, 2])]
IDENTITY = {"op_kinds": [0], "param_offsets": [0, 0], "op_params": []}


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(48, 24))
    y = 1.8 * x[:, 0] - 0.7 * x[:, 3] + 0.4 * x[:, 7] + rng.normal(scale=0.02, size=48)
    return x, y, np.arange(48, dtype=np.int32) % 4, rng.normal(size=(9, 24))


def simpls(x, y, components):
    """De Jong 1993, for one or several centred responses."""
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - x_mean, y - y_mean
    cross = xc.T @ yc
    weights, slopes, basis = [], [], []
    for _ in range(components):
        weight = np.linalg.svd(cross, full_matrices=False)[0][:, 0]
        score = xc @ weight
        weight, score = weight / np.linalg.norm(score), score / np.linalg.norm(score)
        vector = xc.T @ score
        for _repeat in range(2):
            for previous in basis:
                vector = vector - previous * (previous @ vector)
        vector /= np.linalg.norm(vector)
        cross = cross - np.outer(vector, vector @ cross)
        weights.append(weight)
        slopes.append(yc.T @ score)
        basis.append(vector)
    coefficients = np.transpose(weights) @ np.array(slopes)
    return lambda query: y_mean + (query - x_mean) @ coefficients


@BOTH
@pytest.mark.parametrize("multioutput", [False, True])
def test_one_identity_operator_is_plain_pls(cls, multioutput, data):
    """The count minimises the fold error, and the refit is SIMPLS on all rows."""
    x, y, folds, query = data
    y = np.column_stack((y, -0.5 * y + x[:, 2])) if multioutput else y
    table = y.reshape(48, -1)
    model = cls(max_components=4, operators=["identity"], cv=4, fold_ids=folds).fit(x, y)
    errors = []
    for count in range(1, 5):
        rmse = []
        for train, held in PredefinedSplit(folds).split():
            predicted = simpls(x[train], table[train], count)(x[held])
            rmse.append(np.sqrt(np.mean((predicted - table[held]) ** 2)))
        errors.append(np.mean(rmse))
    assert model.selected_n_components_ == np.argmin(errors) + 1
    np.testing.assert_allclose(model.result_["best_score"], min(errors), rtol=1e-10, atol=0)
    predictions = model.predict(query)
    assert predictions.shape == (9, *y.shape[1:])
    assert model.result_["input_coefficients"].shape == (24, table.shape[1])
    expected = simpls(x, table, model.selected_n_components_)(query)
    np.testing.assert_allclose(predictions.reshape(9, -1), expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("ratio", [0.7, 0.975, 0.999])
def test_close_singular_values_give_the_leading_direction(ratio):
    """X'Y has the singular values 1, ratio and 0.5."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 40))
    x -= x.mean(axis=0)
    left = np.linalg.qr(rng.normal(size=(40, 3)))[0]
    right = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    y = np.linalg.pinv(x.T) @ (left * [1, ratio, 0.5]) @ right.T
    folds = np.arange(60) % 4
    model = roles.POPPLS(max_components=1, **IDENTITY).fit(x, y, fold_ids=folds)
    expected = simpls(x, y, 1)(x)
    np.testing.assert_allclose(model.predict(x), expected, rtol=0, atol=1e-11 * np.abs(y).max())


@BOTH
def test_input_coefficients_reproduce_the_training_fit(cls, data):
    x, y, folds, _ = data
    model = cls(max_components=4, operators=OPERATORS, cv=4, fold_ids=folds, scale_x=False)
    assert model.fit(x, y) is model
    np.testing.assert_allclose(
        model.predict(x), np.ravel(model.result_["predictions"]), rtol=1e-10, atol=1e-10
    )
    assert model.n_features_in_ == 24
    assert model.result_["input_coefficients"].shape == (24, 1)
    assert 1 <= model.selected_n_components_ <= 4
    report = model.get_diagnostics()
    assert report["n_operators"] == 2
    if cls is AOMPLSRegressor:
        assert report["selected_operator_index"] in {0, 1}
    else:
        selected = report["selected_operator_indices"]
        assert selected.shape == (model.selected_n_components_,)
        assert set(selected.tolist()) <= {0, 1}


@BOTH
def test_two_fits_are_identical(cls, data):
    x, y, folds, _ = data
    options = {"max_components": 3, "operators": ["identity", ("detrend_poly", [1])], "cv": 4, "fold_ids": folds}
    first, second = cls(**options).fit(x, y), cls(**options).fit(x, y)
    np.testing.assert_array_equal(first.predict(x), second.predict(x))
    np.testing.assert_array_equal(first.coef_, second.coef_)


@BOTH
def test_scikit_learn_contract(cls):
    model = cls(max_components=4, operators=OPERATORS, cv=4, scale_x=False)
    assert is_regressor(model)
    copy = clone(model)
    assert copy is not model
    assert copy.get_params() == model.get_params()


@BOTH
def test_wrong_folds_columns_and_operators_are_refused(cls, data):
    x, y, folds, _ = data
    with pytest.raises(ValueError, match="fold_ids length"):
        cls(cv=4, fold_ids=np.arange(8)).fit(x, y)
    with pytest.raises(ValueError, match="different number of features"):
        cls(cv=4, fold_ids=folds).fit(x, y).predict(x[:, :-1])
    with pytest.raises(ValueError, match="unknown AOM strict operator"):
        cls(operators=["not_an_operator"], cv=4, fold_ids=folds).fit(x, y)


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("multioutput", [False, True])
def test_kernel_ridge_with_one_identity_block_is_ridge(center, multioutput):
    rng = np.random.default_rng(5)
    x, query = rng.normal(size=(30, 5)) + 8, rng.normal(size=(6, 5)) + 8
    y = x[:, 0] - 0.5 * x[:, 2] + 0.2 * rng.normal(size=30)
    y = np.c_[y, 2 * y + 0.1 * x[:, 3]] if multioutput else y
    model = roles.AOMRidgeMKLSuperblock(
        **IDENTITY, alphas=[0.1, 1.0, 10.0], cv=3, block_scaling="trace",
        weight_strategy="uniform", center_x=center, center_y=center,
    ).fit(x, y)
    # The trace scaling multiplies the kernel by this factor.
    factor = len(x) / np.sum((x - x.mean(axis=0) if center else x) ** 2)
    alpha = float(model.fit_result_["selected_alpha"]) / factor
    expected = Ridge(alpha=alpha, fit_intercept=center).fit(x, y).predict(query)
    np.testing.assert_allclose(
        model.predict(query).reshape(expected.shape), expected, rtol=0, atol=1e-9
    )
    if center:
        shifted = clone(model).fit(x + 17, y).predict(query + 17)
        np.testing.assert_allclose(shifted, model.predict(query), rtol=0, atol=1e-9)
