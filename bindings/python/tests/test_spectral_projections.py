"""Numerical controls for spectral grids and latent projections."""

import numpy as np
import pytest
from n4m import roles


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
def test_spline_shift(degree):
    scipy = pytest.importorskip("scipy.interpolate")
    x = np.arange(15.0)
    y = np.stack([np.sin(x), np.cos(x)])
    result = roles.SplineXPerturbations(
        spline_degree=degree, perturbation_range_min=0.25, perturbation_range_max=0.25
    ).augment(y)
    projected = scipy.make_interp_spline(x, y, k=degree, axis=1)(x - 0.25)
    np.testing.assert_allclose(result, projected, atol=1e-12)


@pytest.mark.parametrize("method", ["quadratic", "zero", "linear"])
@pytest.mark.parametrize("extrapolate", [True, False])
def test_irregular_grid(method, extrapolate):
    scipy = pytest.importorskip("scipy.interpolate")
    x = np.array([1.0, 1.6, 2.0, 3.8, 4.5, 6.0])
    y = np.stack([x**2, np.sin(x)])
    z = np.array([0.5, 1.0, 1.4, 1.9, 2.0, 3.2, 6.0, 7.0])
    ref = scipy.interp1d(
        x,
        y,
        kind=method if method != "linear" else "slinear",
        bounds_error=False,
        fill_value="extrapolate" if extrapolate else -1.0,
    )
    m = roles.Resampler(
        method=method, target_wavelengths=z, extrapolate=extrapolate, fill_value=-1
    )
    m.fit(y, axis=x)
    np.testing.assert_allclose(m.transform(y), ref(z), atol=1e-12)
    restored = roles.Resampler.from_n4me(m.to_n4me())
    np.testing.assert_array_equal(m.transform(y), restored.transform(y))


def test_detector_unit_alignment():
    x = np.arange(900.0, 2401.0, 5.0)
    y = (
        0.5
        + 0.3 * np.exp(-(((x - 1450) / 50) ** 2))
        + 0.2 * np.exp(-(((x - 1940) / 50) ** 2))
    )
    spectra = np.stack([y, y * 0.9])
    ref = roles.SignalTypeDetector().run(spectra, axis=x)
    for unit, axis in [("um", x / 1000), ("cm-1", 1e7 / x)]:
        result = roles.SignalTypeDetector(wavelength_unit=unit).run(spectra, axis=axis)
        assert result == ref


def test_whiten():
    sklearn = pytest.importorskip("sklearn.decomposition")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(33, 7))
    z = rng.normal(size=(4, 7))
    m = roles.FlexiblePCA(n_components=4, whiten=True, svd_solver="full").fit(x)
    ref = sklearn.PCA(n_components=4, whiten=True, svd_solver="full").fit(x)
    np.testing.assert_allclose(np.cov(m.transform(x).T), np.eye(4), atol=1e-12)
    np.testing.assert_allclose(abs(m.transform(z)), abs(ref.transform(z)), atol=1e-12)
    restored = roles.FlexiblePCA.from_n4me(m.to_n4me())
    np.testing.assert_array_equal(m.transform(z), restored.transform(z))


@pytest.mark.parametrize("orth", [0, 1, 2])
def test_opls_predictive_rank(orth):
    sklearn = pytest.importorskip("sklearn.cross_decomposition")
    rng = np.random.default_rng(123)
    x = rng.normal(size=(32, 7))
    z = rng.normal(size=(4, 7))
    y = rng.normal(size=32)
    m = roles.OPLS(
        n_components=orth + 2, pls_components=2, scale_x=False, scale_y=False
    ).fit(x, y)
    xc, zc = x - x.mean(0), z - x.mean(0)
    for _ in range(orth):
        w = xc.T @ (y - y.mean())
        w /= np.linalg.norm(w)
        t = xc @ w
        p = xc.T @ t / (t @ t)
        wo = p - w * (p @ w)
        to = xc @ wo
        po = xc.T @ to / (to @ to)
        xc -= np.outer(to, po)
        zc -= np.outer(zc @ wo, po)
    ref = sklearn.PLSRegression(n_components=2, scale=False).fit(xc, y)
    np.testing.assert_allclose(
        m.predict(z).ravel(), ref.predict(zc).ravel(), atol=1e-12
    )
    restored = roles.OPLS.from_n4me(m.to_n4me())
    np.testing.assert_array_equal(m.predict(z), restored.predict(z))
    np.testing.assert_array_equal(m.transform(z), restored.transform(z))
