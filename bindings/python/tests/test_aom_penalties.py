"""Independent score-space ridge, trace alignment and fold selection checks."""

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError

IDENTITY = {"op_kinds": [0], "param_offsets": [0, 0], "op_params": []}
BANK = {"op_kinds": [0, 7], "param_offsets": [0, 0, 1], "op_params": [1.0]}


def sample():
    rng = np.random.default_rng(349)
    x = rng.normal(size=(28, 8))
    return x, x[:, 2] + rng.normal(size=len(x)), rng.normal(size=(4, 8))


@pytest.mark.parametrize("relative", [True, False])
@pytest.mark.parametrize("rho", [0.0, 0.5, 1.0])
def test_score_space_ridge(relative, rho):
    pls = pytest.importorskip("sklearn.cross_decomposition")
    x, y, z = sample()
    model = roles.AOMRidgePLSSuperblock(
        **IDENTITY,
        pls_components=[3],
        ridge_lambdas=[0.8],
        block_scaling="none",
        ridge_space="scores",
        per_component_penalty=rho,
        ridge_alpha_mode="relative_to_score_variance" if relative else "absolute",
    ).fit(x, y)
    ref = pls.PLSRegression(3, scale=False).fit(x, y)
    t = ref.transform(x)
    g = t.T @ t
    lam = 0.8 * (np.median(g.diagonal()) if relative else 1.0)
    beta = np.linalg.solve(
        g + np.diag(lam * np.arange(1, 4) ** rho), t.T @ (y - y.mean())
    )
    expected = ref.transform(z) @ beta + y.mean()
    np.testing.assert_allclose(model.predict(z).ravel(), expected, atol=1e-11, rtol=0)


@pytest.mark.parametrize("manual", [False, True])
def test_calibration_kernels(manual):
    x, y, z = sample()
    opts = (
        {"weight_strategy": "manual", "weights": [2.0, 6.0]}
        if manual
        else {"weight_strategy": "uniform"}
    )
    model = roles.AOMRidgeMKLSuperblock(
        **BANK,
        alphas=[0.5],
        block_scaling="trace",
        identity_shrinkage=0.2,
        return_kernels=True,
        **opts,
    ).fit(x, y)
    expected = [0.4, 0.6] if manual else [0.6, 0.4]
    np.testing.assert_allclose(model.fit_result_["mkl_weights"].ravel(), expected)
    design = np.stack([np.ones(x.shape[1]), np.arange(x.shape[1])], axis=1)
    proj = np.eye(x.shape[1]) - design @ np.linalg.pinv(design)
    train = np.zeros((len(x), len(x)))
    query = np.zeros((len(z), len(x)))
    for i, transform in enumerate([np.eye(x.shape[1]), proj]):
        a = (x - x.mean(0)) @ transform
        b = (z - x.mean(0)) @ transform
        factor = len(x) / np.sum(a * a)
        kernel = a @ a.T * factor
        np.testing.assert_allclose(model.fit_result_[f"kernel_{i}"], kernel, atol=1e-12)
        train += expected[i] * kernel
        query += expected[i] * factor * (b @ a.T)
    expected_pred = y.mean() + query @ np.linalg.solve(
        train + 0.5 * np.eye(len(x)), y - y.mean()
    )
    np.testing.assert_allclose(
        model.predict(z).ravel(), expected_pred, atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(
        model.from_n4me(model.to_n4me()).predict(z).ravel(),
        expected_pred,
        atol=1e-11,
        rtol=0,
    )


def test_trace_refusal():
    x, y, _ = sample()
    with pytest.raises(N4MError):
        roles.AOMRidgeMKLSuperblock(
            **BANK, block_scaling="trace", zero_trace_threshold=1e6
        ).fit(x, y)
    with pytest.raises(N4MError):
        roles.AOMRidgeMKLSuperblock(
            **BANK, weight_strategy="manual", weights=[1, -1]
        ).fit(x, y)


def test_one_standard_error():
    x, y, _ = sample()
    folds = np.arange(len(x)) % 4
    alphas = np.array([10.0, 0.1, 100.0, 1.0])
    model = roles.AOMRidgeSuperblock(
        **IDENTITY, alphas=alphas, selection_rule="one_se", block_scaling="none"
    ).fit(x, y, fold_ids=folds)
    scores = []
    for alpha in alphas:
        losses = []
        for i in range(4):
            a, b = x[folds != i], y[folds != i]
            centered = a - a.mean(0)
            coef = np.linalg.solve(
                centered.T @ centered + alpha * np.eye(x.shape[1]),
                centered.T @ (b - b.mean()),
            )
            pred = b.mean() + (x[folds == i] - a.mean(0)) @ coef
            losses.append(np.sqrt(np.mean((pred - y[folds == i]) ** 2)))
        scores.append(losses)
    avg = np.mean(scores, axis=1)
    se = np.std(scores, axis=1, ddof=1) / 2
    np.testing.assert_allclose(model.fit_result_["mean_fold_rmse"].ravel(), avg)
    np.testing.assert_allclose(model.fit_result_["fold_standard_error"].ravel(), se)
    assert model.fit_result_["selected_alpha"] == max(
        alphas[avg <= avg.min() + se[avg.argmin()]]
    )


@pytest.mark.parametrize("shift", [-1, 0, 3])
def test_linear_operator_bank(shift):
    x, _, z = sample()
    p = x.shape[1]
    matrix = np.random.default_rng(42).normal(size=(p, p))
    chain = roles.AOMPreprocessing(
        gating_mode="compose",
        fixed_shift=shift,
        input_matrix=matrix.ravel(),
        op_kinds=[7, 16],
        param_offsets=[0, 1, 2],
        op_params=[1.0, 25.0],
    ).fit(x)
    expected = matrix @ np.eye(p, k=shift)
    basis = np.stack([np.ones(p), np.arange(p)], axis=1)
    expected = expected @ (np.eye(p) - basis @ np.linalg.pinv(basis))
    d = np.diff(np.eye(p), n=2, axis=0)
    expected = np.linalg.solve(np.eye(p) + 25 * d.T @ d, expected.T).T
    for fitted in (chain, chain.from_n4me(chain.to_n4me())):
        np.testing.assert_allclose(
            fitted.fit_result_["operator_matrix"], expected, atol=1e-12
        )
        np.testing.assert_allclose(fitted.transform(z), z @ expected, atol=1e-12)


def test_whittaker_baseline_is_initial_symmetric_solve():
    x, _, _ = sample()
    p = x.shape[1]
    d = np.diff(np.eye(p), n=2, axis=0)
    expected = x - np.linalg.solve(np.eye(p) + 40 * d.T @ d, x.T).T
    actual = roles.AsLS(lam=40, max_iter=0).fit_transform(x)
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0)
