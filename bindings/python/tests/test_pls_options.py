"""Equation and external reference checks for optional PLS profiles."""

import numpy as np
import pytest
from n4m import roles


def predict_restored(model, x):
    prediction = model.predict(x)
    restored = type(model).from_n4me(model.to_n4me(allow_training_rows=True))
    # The portable state records target count, not the Python input rank.
    expected = prediction.ravel() if prediction.shape == (len(x), 1) else prediction
    np.testing.assert_array_equal(restored.predict(x), expected)
    return prediction


@pytest.mark.parametrize("algorithm", [1, 2])
@pytest.mark.parametrize("shape", [(30, 5, 1), (24, 8, 2), (11, 27, 3), (20, 4, 8)])
def test_improved_kernel_against_ikpls(algorithm, shape):
    pls = pytest.importorskip("ikpls.numpy").PLS
    n, p, q = shape
    rng = np.random.default_rng(42)
    x, y, z = (rng.normal(size=s) for s in ((n, p), (n, q), (6, p)))
    ref = pls(
        algorithm=algorithm,
        ddof=1,
        center_X=True,
        center_Y=True,
        scale_X=True,
        scale_Y=True,
    )
    ref.fit(x, y, A=3)
    model = roles.PLSRegression(
        n_components=3, solver="kernel_algorithm", kernel_variant=f"ikpls{algorithm}"
    ).fit(x, y)
    expected = ref.predict(z, n_components=3)
    np.testing.assert_allclose(
        predict_restored(model, z).reshape(expected.shape),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("algorithm", [1, 2])
def test_one_step_kernel_equation(algorithm):
    rng = np.random.default_rng(41)
    x, y, z = (rng.normal(size=s) for s in ((14, 6), (14, 2), (5, 6)))
    model = roles.PLSRegression(
        n_components=1,
        solver="kernel_algorithm",
        kernel_variant=f"ikpls{algorithm}",
        scale_x=False,
        scale_y=False,
    ).fit(x, y)
    xc, yc = x - x.mean(0), y - y.mean(0)
    w = np.linalg.svd(xc.T @ yc, full_matrices=False)[0][:, 0]
    t = xc @ w
    expected = y.mean(0) + np.outer((z - x.mean(0)) @ w, t @ yc / (t @ t))
    np.testing.assert_allclose(predict_restored(model, z), expected, atol=1e-12)


def weighted_line(x, y, weights, z):
    design = np.column_stack((np.ones(len(x)), x))
    intercept, slope = np.linalg.solve(
        design.T @ (design * weights[:, None]), design.T @ (weights * y)
    )
    return intercept + slope * z


@pytest.mark.parametrize("weighting, constant", [("tukey", 4.685), ("huber", 1.345)])
def test_residual_reweighting(weighting, constant):
    x = np.arange(11.0)
    y = 2 * x + np.sin(x)
    y[4] += 15
    initial = weighted_line(x, y, np.ones_like(y), x)
    absolute = np.abs(y - initial)
    u = absolute / (1.4826 * np.median(absolute) * constant)
    weights = (
        np.maximum(1 - u**2, 0) ** 2 if weighting == "tukey" else 1 / np.maximum(u, 1)
    )
    for tol, expected in [(0, weighted_line(x, y, weights, x)), (1, initial)]:
        model = roles.RobustPLS(
            n_components=1, weighting=weighting, max_irls_iter=2, tol=tol
        )
        model.fit(x[:, None], y)
        np.testing.assert_allclose(
            predict_restored(model, x[:, None]).ravel(), expected, atol=1e-12
        )


def test_a_partial_robust_fit_needs_two_rounds():
    x = np.arange(9.0)[:, None]
    with pytest.raises(Exception, match="max_irls_iter >= 2"):
        roles.RobustPLS(n_components=1, max_irls_iter=1).fit(x, x[:, 0])
    model = roles.RobustPLS(n_components=1, max_irls_iter=2).fit(x, x[:, 0])
    np.testing.assert_allclose(model.predict(x).ravel(), x[:, 0], atol=1e-12)


@pytest.mark.parametrize("given, decay", [({"lambda_in_similarity": 0.4}, 0.4), ({}, 1.0),
                                          ({"lambda_in_similarity": 0.0}, 2.0)])
def test_local_decay(given, decay):
    x = np.arange(12.0)
    y = np.sin(x)
    z = np.array([3.2, 9.5])
    model = roles.LWPLS(n_components=1, n_neighbors=4, **given).fit(
        x[:, None], y
    )
    expected = []
    for query in z:
        d = np.abs(query - x)
        expected.append(
            weighted_line(x, y, np.exp(-d / np.std(d, ddof=1) / decay), query)
        )
    np.testing.assert_allclose(
        predict_restored(model, z[:, None]).ravel(), expected, atol=1e-12
    )


def test_kernel_response_scaling():
    rng = np.random.default_rng(92)
    x, y, z = (rng.normal(size=s) for s in ((21, 6), (21, 2), (4, 6)))
    y = y * [0.1, 15.0] + [10.0, 3.0]
    mean, std = y.mean(0), y.std(0, ddof=1)
    ref = roles.KernelPLS().fit(x, (y - mean) / std)
    model = roles.KernelPLS(scale_y=True).fit(x, y)
    np.testing.assert_allclose(
        predict_restored(model, z), mean + std * ref.predict(z), atol=1e-12
    )
