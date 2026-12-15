"""Cross-product weight equations and centered multi-width convolution."""

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("targets", [1, 3])
def test_penalized_cross_product(scale, targets):
    rng = np.random.default_rng(16)
    x = rng.normal(size=(64, 18))
    y = x[:, :targets] + 0.1 * rng.normal(size=(64, targets))
    z = rng.normal(size=(7, 18))
    alpha = 2.0
    model = roles.PLSRegression(
        n_components=2, scale_x=scale, scale_y=scale, sparse_alpha=alpha, tol=1e-18
    ).fit(x, y)

    def shrink(v):
        w = np.sign(v) * np.maximum(np.abs(v) - alpha, 0)
        return w / np.linalg.norm(w)

    sd = x.std(0, ddof=1) if scale else 1
    sy = y.std(0, ddof=1) if scale else 1
    training = (x - x.mean(0)) / sd
    query = (z - x.mean(0)) / sd
    response = (y - y.mean(0)) / sy
    pred = np.zeros((len(z), targets))
    for _ in range(2):
        a = training.T @ response
        c = np.eye(targets)[np.unravel_index(abs(a).argmax(), a.shape)[1]]
        for _ in range(500):
            w = shrink(a @ c)
            updated = shrink(a.T @ w)
            diff = np.linalg.norm(updated - c)
            c = updated
            if diff < 1e-9:
                break
        w = shrink(a @ c)
        t = training @ w
        p = training.T @ t / (t @ t)
        q = response.T @ t / (t @ t)
        score = query @ w
        pred += np.outer(score, q)
        training -= np.outer(t, p)
        response -= np.outer(t, q)
        query -= np.outer(score, p)
    expected = pred * sy + y.mean(0)
    np.testing.assert_allclose(
        model.predict(z).reshape(expected.shape), expected, atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(
        model.from_n4me(model.to_n4me()).predict(z).reshape(expected.shape),
        expected,
        atol=1e-9,
        rtol=0,
    )


def test_empty_sparse_direction_is_refused():
    rng = np.random.default_rng(19)
    with pytest.raises(N4MError, match="sparse_alpha"):
        roles.PLSRegression(sparse_alpha=1.0e6).fit(
            rng.normal(size=(11, 4)), rng.normal(size=11)
        )


@pytest.mark.parametrize("scale", [False, True])
def test_multiblock_standardize(scale):
    pls = pytest.importorskip("sklearn.cross_decomposition")
    rng = np.random.default_rng(19)
    x = rng.normal(size=(36, 7)) * np.arange(1, 8)
    y = x[:, :2] * [4, 0.1]
    z = x[:9] + 0.1
    model = roles.MBPLS(
        n_components=3,
        standardize=scale,
        block_weighting="none",
        tol=1.0e-16,
        max_iter=500,
    ).fit(x, y, blocks=[3, 4])
    ref = pls.PLSRegression(n_components=3, scale=scale, tol=1.0e-16).fit(x, y)
    np.testing.assert_allclose(
        model.predict(z), ref.predict(z), atol=1.0e-6, rtol=1.0e-6
    )


@pytest.mark.parametrize("mode", ["nearest", "reflect", "mirror", "constant", "wrap"])
def test_centered_supports(mode):
    ndimage = pytest.importorskip("scipy.ndimage")
    x = np.random.default_rng(43).normal(size=(9, 17))
    widths = [3, 9, 19]
    model = roles.FCKStaticTransformer(
        kernel_size=3,
        additional_kernel_sizes=widths[1:],
        alphas=[0.0, 1.5],
        sigmas=[0.7, 1.0],
        sigma=2.0,
        mode=mode,
    ).fit(x)
    blocks = []
    for alpha in [0.0, 1.5]:
        for scale in [0.7, 1.0]:
            for width in widths:
                grid = np.arange(-(width // 2), width // 2 + 1) * scale
                kernel = np.exp(-0.5 * (grid / 2.0) ** 2)
                if alpha:
                    kernel *= np.sign(grid) * (abs(grid) + 1.0e-8) ** alpha
                    kernel -= kernel.mean()
                kernel /= abs(kernel).sum() + 1.0e-8
                blocks.append(ndimage.convolve1d(x, kernel, axis=1, mode=mode))
    np.testing.assert_allclose(
        model.transform(x), np.hstack(blocks), atol=2.0e-13, rtol=0
    )
    np.testing.assert_array_equal(
        model.transform(x), model.from_n4me(model.to_n4me()).transform(x)
    )
