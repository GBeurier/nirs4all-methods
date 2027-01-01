# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent reference calculations for finite AOM banks and campaigns."""

from itertools import product

import numpy as np
import pytest
from n4m.ensemble import aom_operator_pls_stack, aom_ridge_blender
from n4m.model_selection import aom_campaign, aom_search
from scipy.ndimage import correlate1d
from scipy.optimize import minimize
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

IDENTITY = (("identity", ()),)
DIFFERENCE = (("finite_difference", (1.0,)),)


@pytest.fixture(params=[(28, 12, 4), (34, 15, 3)])
def calibration(request):
    rows, cols, cv = request.param
    rng = np.random.default_rng(rows + 391)
    x = rng.normal(size=(rows + 5, cols)) * np.linspace(0.6, 1.5, cols) + 1
    y = 0.4 + 0.3 * x[:rows, 0] + x[:rows, 4] - 1.5 * x[:rows, 7]
    y += rng.normal(0, 0.1, size=rows)
    folds = (np.arange(rows) % cv).astype(np.int32)
    return x[:rows], x[rows:], y, folds


def _check(actual, expected, tolerance=2e-8):
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)


def _derivative(x):
    return correlate1d(x, [-0.5, 0, 0.5], mode="constant")


def _compact_bank(x):
    axis = np.linspace(-1, 1, x.shape[1])
    detrended = []
    for degree in (1, 2):
        terms = np.polynomial.polynomial.polyvander(axis, degree)
        basis, _ = np.linalg.qr(terms)
        detrended.append(x - (x @ basis) @ basis.T)
    smooth5 = savgol_filter(x, 5, 2, mode="constant")
    gap = np.zeros(11)
    gap[[0, -1]] = [-0.1, 0.1]
    norris = np.convolve(np.ones(5) / 5, gap)
    return (
        x,
        *detrended,
        smooth5,
        savgol_filter(x, 7, 2, mode="constant"),
        savgol_filter(x, 7, 2, deriv=1, mode="constant"),
        savgol_filter(x, 11, 2, deriv=2, mode="constant"),
        correlate1d(x, norris, mode="constant"),
        _derivative(x),
        savgol_filter(detrended[0], 7, 2, deriv=1, mode="constant"),
        correlate1d(detrended[0], norris, mode="constant"),
        _derivative(smooth5),
    )


def _cv_indices(folds):
    return [(folds != fold, folds == fold) for fold in np.unique(folds)]


def _cv_predictions(x, y, splits, fit):
    oof = np.empty_like(y)
    rmse = []
    for train, valid in splits:
        oof[valid] = fit(x[train], y[train]).predict(x[valid]).reshape(-1)
        rmse.append(np.sqrt(np.mean((oof[valid] - y[valid]) ** 2)))
    return oof, np.array(rmse)


def _ridge(x, y, alpha):
    return Ridge(alpha=alpha, solver="svd").fit(x, y)


def _simple_chain(x, chain):
    if chain == IDENTITY:
        return x
    assert chain == DIFFERENCE
    return _derivative(x)


def _chain_key(chain):
    return tuple((name, tuple(params)) for name, params in chain)


def _check_campaign(calibration, report, candidates):
    x, _, y, folds = calibration
    expected = {}
    for chain, head, param in candidates:
        z = _simple_chain(x, chain)
        if head == "ridge":

            def fit(x, y, alpha=param):
                return _ridge(x, y, alpha)
        else:

            def fit(x, y, components=int(param)):
                return PLSRegression(n_components=components, scale=False).fit(x, y)

        oof, _ = _cv_predictions(z, y, _cv_indices(folds), fit)
        expected[(chain, head, param)] = (
            oof,
            np.sqrt(np.mean((oof - y) ** 2)),
            fit(z, y).predict(z),
        )
    rows = report["rows"]
    assert {
        (_chain_key(row["chain"]), row["head"], row["param"]) for row in rows
    } == set(expected)
    for row in rows:
        key = _chain_key(row["chain"]), row["head"], row["param"]
        oof, mean_score, full = expected[key]
        _check(row["oof_predictions"].ravel(), oof)
        _check(row["refit_cv_rmse"], mean_score)
        _check(row["train_predictions"].ravel(), full.ravel())
    best = report["best"]
    assert (_chain_key(best["chain"]), best["head"], best["param"]) == min(
        expected, key=lambda key: expected[key][1]
    )


def test_screen_refit_external_fold_oracles(calibration):
    x, _, y, folds = calibration
    lambdas = (0.25, 3.0)
    report = aom_campaign.aom_moment_screen_refit_campaign(
        x,
        y,
        chains=[IDENTITY, DIFFERENCE],
        cv=int(folds.max()) + 1,
        fold_ids=folds,
        ridge_lambdas=lambdas,
        pls_components=(1,),
        top_k=6,
        refit_top_k=6,
        center_x=True,
        scale_x=False,
        center_y=True,
        scale_y=False,
        return_predictions=True,
    )
    candidates = [
        (chain, "ridge", alpha)
        for chain, alpha in product((IDENTITY, DIFFERENCE), lambdas)
    ]
    candidates += [(chain, "pls", 1) for chain in (IDENTITY, DIFFERENCE)]
    _check_campaign(calibration, report, candidates)


def test_staged_campaign_external_fold_oracles(calibration):
    x, query, y, folds = calibration
    report = aom_campaign.aom_staged_chain_campaign(
        x,
        y,
        stages=[
            {
                "name": "initial",
                "profile": "lab",
                "heads": ("ridge",),
                "ridge_lambdas": (0.3,),
            },
            {
                "name": "expanded",
                "profile": "lab",
                "heads": ("ridge", "pls"),
                "ridge_lambdas": (0.3, 5.0),
            },
        ],
        cv=int(folds.max()) + 1,
        fold_ids=folds,
        families={
            "identity": ["identity"],
            "finite_difference": [("finite_difference", (1,))],
        },
        templates=[("identity",), ("finite_difference",)],
        pls_components=(1,),
        top_k=6,
        refit_top_k=6,
        center_x=True,
        scale_x=False,
        center_y=True,
        scale_y=False,
        return_predictions=True,
        impact=False,
        rank_diagnostics=False,
        X_audit=query,
        y_audit=np.full(len(query), 999),
    )
    candidates = [
        (chain, "ridge", alpha)
        for chain, alpha in product((IDENTITY, DIFFERENCE), (0.3, 5.0))
    ]
    candidates += [(chain, "pls", 1) for chain in (IDENTITY, DIFFERENCE)]
    assert report["n_stages"] == 2
    assert report["audit"]["audit_only"]
    _check_campaign(calibration, report, candidates)


def test_chain_ridge_pls_external_fold_oracle(calibration):
    x, query, y, folds = calibration
    penalties = (0.0, 0.6)
    count = (1, 2)
    result = aom_search.aom_chain_ridge_pls(
        x,
        y,
        chains=[IDENTITY, DIFFERENCE],
        ridge_lambdas=penalties,
        pls_components=count,
        cv=int(folds.max()) + 1,
        fold_ids=folds,
    )

    def predict(train, ytrain, valid, components, penalty):
        # Ridge PLS: PLS1 on the centred data with sqrt(penalty) I rows
        # appended to X and zero rows to y. The augmented design is not
        # centred again (scikit-learn would re-centre it), so the PLS1 is
        # written out: NIPALS weights X'y, regression deflation.
        x_mean, y_mean = train.mean(axis=0), ytrain.mean()
        x_work = np.vstack(
            (train - x_mean, np.sqrt(penalty) * np.eye(train.shape[1]))
        )
        y_work = np.r_[ytrain - y_mean, np.zeros(train.shape[1])]
        weights, loadings, y_loadings = [], [], []
        for _ in range(components):
            w = x_work.T @ y_work
            w /= np.linalg.norm(w)
            t = x_work @ w
            p = x_work.T @ t / (t @ t)
            c = (y_work @ t) / (t @ t)
            x_work = x_work - np.outer(t, p)
            y_work = y_work - c * t
            weights.append(w)
            loadings.append(p)
            y_loadings.append(c)
        w_mat, p_mat = np.array(weights).T, np.array(loadings).T
        coef = w_mat @ np.linalg.solve(p_mat.T @ w_mat, np.array(y_loadings))
        return (valid - x_mean) @ coef + y_mean

    grid = list(product(range(2), count, penalties))
    all_oof = []
    all_scores = []
    for chain, components, penalty in grid:
        prepared = x if chain == 0 else _derivative(x)
        oof = np.empty_like(y)
        for train, valid in _cv_indices(folds):
            oof[valid] = predict(
                prepared[train], y[train], prepared[valid], components, penalty
            )
        all_oof.append(oof)
        all_scores.append(np.sqrt(np.mean((oof - y) ** 2)))
    _check(result["candidate_scores"][:, 4], all_scores)
    winner = int(np.argmin(all_scores))
    assert result["selected_candidate_id"] == winner
    _check(result["oof_predictions"].ravel(), all_oof[winner])
    chain, components, penalty = grid[winner]
    prepared = x if chain == 0 else _derivative(x)
    valid = query if chain == 0 else _derivative(query)
    expected = predict(prepared, y, valid, components, penalty)
    _check(
        (query @ result["input_coefficients"] + result["intercept"]).ravel(), expected
    )


def test_robust_hpo_compact_bank_external_oracle(calibration):
    x, query, y, folds = calibration
    cv = int(folds.max()) + 1
    result = aom_search.aom_robust_hpo(
        x, y, profile="compact", cv=cv, heads=("ridge", "pls")
    )
    bank = _compact_bank(x)
    splits = list(KFold(n_splits=cv).split(x))
    scores = []
    metadata = [
        (chain, head, param)
        for chain in range(len(bank))
        for head, values in ((0, (1e-4, 1e-2, 1, 100)), (1, (2, 4, 8)))
        for param in values
    ]
    np.testing.assert_array_equal(result["candidate_scores"][:, :3], metadata)

    def fitted(model_x, model_y, head, param):
        if head == 0:
            return _ridge(model_x, model_y, param)
        return PLSRegression(n_components=int(param), scale=False).fit(model_x, model_y)

    for chain, head, param in metadata:
        _, fold_losses = _cv_predictions(
            bank[chain],
            y,
            splits,
            lambda x, y, head=head, param=param: fitted(x, y, head, param),
        )
        scores.append(fold_losses.mean())
    _check(result["candidate_scores"][:, 3], scores)
    chain, head, param = metadata[np.argmin(scores)]
    assert (
        result["selected_chain_id"],
        result["selected_head_id"],
        result["selected_param"],
    ) == (chain, head, param)
    expected = fitted(bank[chain], y, head, param).predict(_compact_bank(query)[chain])
    _check(
        (query @ result["input_coefficients"] + result["intercept"]).ravel(),
        expected.ravel(),
    )


def _stack_prediction(bank, train, valid, y, n_components, alpha):
    training_scores = []
    validation_scores = []
    for view in bank:
        scaler = StandardScaler().fit(view[train])
        transformed = scaler.transform(view[train])
        pls = PLSRegression(n_components=n_components, scale=False).fit(
            transformed, y[train]
        )
        training_scores.append(pls.transform(transformed))
        validation_scores.append(pls.transform(scaler.transform(view[valid])))
    train_matrix = np.column_stack(training_scores)
    ridge = _ridge(train_matrix, y[train], alpha)
    return ridge.predict(train_matrix), ridge.predict(
        np.column_stack(validation_scores)
    )


def test_operator_pls_stack_compact_external_oracle(calibration):
    x, query, y, folds = calibration
    bank = _compact_bank(np.vstack((x, query)))
    components, alphas = (1, 2), (0.25, 2)
    result = aom_operator_pls_stack(
        x,
        y,
        profile="compact",
        cv=int(folds.max()) + 1,
        fold_ids=folds,
        components=components,
        alphas=alphas,
        std_penalty=0.15,
        gap_penalty=0.3,
    )
    grid = list(product(components, alphas))
    oofs = []
    expected = []
    for count, alpha in grid:
        fold_losses, train_losses = [], []
        oof = np.empty_like(y)
        for train, valid in _cv_indices(folds):
            train_pred, valid_pred = _stack_prediction(
                bank,
                np.flatnonzero(train),
                np.flatnonzero(valid),
                y,
                count,
                alpha,
            )
            fold_losses.append(np.sqrt(np.mean((valid_pred - y[valid]) ** 2)))
            train_losses.append(np.sqrt(np.mean((train_pred - y[train]) ** 2)))
            oof[valid] = valid_pred
        mean = np.mean(fold_losses)
        std = np.std(fold_losses, ddof=1)
        rank = mean + 0.15 * std + 0.3 * max(0, mean - np.mean(train_losses))
        expected.append(rank)
        oofs.append(oof)
    _check(result["candidate_scores"][:, 6], expected)
    best = int(np.argmin(expected))
    assert result["selected_spec_id"] == best
    _check(result["oof_predictions"].ravel(), oofs[best])
    _, prediction = _stack_prediction(
        bank,
        np.arange(len(x)),
        np.arange(len(x), len(x) + len(query)),
        y,
        *grid[best],
    )
    _check(
        (query @ result["input_coefficients"] + result["input_intercept"]).ravel(),
        prediction,
    )


def test_ridge_blender_compact_external_oracle(calibration):
    x, query, y, folds = calibration
    lambdas, penalty = (0.25, 2), 25.0
    result = aom_ridge_blender(
        x,
        y,
        profile="compact",
        cv=int(folds.max()) + 1,
        fold_ids=folds,
        ridge_lambdas=lambdas,
        regularizer=penalty,
        center_x=True,
        scale_x=False,
        center_y=True,
        scale_y=False,
    )
    oof, predictions = [], []
    for view, query_view in zip(_compact_bank(x), _compact_bank(query)):
        for alpha in lambdas:
            base_oof, _ = _cv_predictions(
                view,
                y,
                _cv_indices(folds),
                lambda x, y, alpha=alpha: _ridge(x, y, alpha),
            )
            oof.append(base_oof)
            predictions.append(_ridge(view, y, alpha).predict(query_view))
    z = np.column_stack(oof)
    _check(result["oof_candidate_predictions"], z)
    uniform = np.full(z.shape[1], 1 / z.shape[1])
    # The regularizer is relative to the variance of the response.
    penalty *= np.var(y)

    def objective(weights):
        return 0.5 * (
            np.sum((z @ weights - y) ** 2) + penalty * np.sum((weights - uniform) ** 2)
        )

    def gradient(weights):
        return z.T @ (z @ weights - y) + penalty * (weights - uniform)

    oracle = minimize(
        objective,
        uniform,
        method="SLSQP",
        jac=gradient,
        bounds=[(0, 1)] * len(uniform),
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": np.ones_like}],
        options={"ftol": 1e-12},
    )
    assert oracle.success, oracle.message
    weights = result["weights"].ravel()
    _check(objective(weights), oracle.fun)
    _check(weights, oracle.x, 3e-7)
    _check(result["oof_predictions"].ravel(), z @ oracle.x, 3e-7)
    expected = np.column_stack(predictions) @ oracle.x
    _check(
        (query @ result["input_coefficients"] + result["intercept"]).ravel(),
        expected,
        3e-7,
    )
