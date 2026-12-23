# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Wavelet roles against PyWavelets, band by band, on the inputs the SDK tests."""

import numpy as np
import pytest
from n4m import roles

pywt = pytest.importorskip("pywt")

FAMILIES = ["haar", "db2", "db4", "sym4", "coif1"]


def shrink(x, family, mode, level, threshold):
    """VisuShrink with one noise estimate per row, from the finest details."""
    approx, *details = pywt.wavedec(x, family, mode=mode, level=level)
    sigma = np.median(np.abs(details[-1]), axis=1, keepdims=True) / 0.6745
    cutoff = sigma * np.sqrt(2 * np.log(x.shape[1]))
    details = [pywt.threshold(band, cutoff, mode=threshold) for band in details]
    return pywt.waverec([approx, *details], family, mode=mode)[:, : x.shape[1]]


@pytest.mark.parametrize("width", [127, 128])
def test_haar_matches_pywavelets(width):
    x = np.random.default_rng(42).normal(size=(20, width))
    expected = np.hstack(pywt.dwt(x, "haar", mode="periodization"))
    np.testing.assert_allclose(
        roles.Haar().fit_transform(x), expected, atol=1e-14, rtol=0
    )


def test_haar_of_a_constant_and_of_a_step():
    x = np.array([[3.0, 3.0, 3.0, 3.0], [1.0, 1.0, 5.0, 5.0], [1.0, 5.0, 1.0, 5.0]])
    root = np.sqrt(2)
    expected = np.array(
        [[3 * root, 3 * root, 0, 0], [root, 5 * root, 0, 0], [3 * root, 3 * root, -2 * root, -2 * root]]
    )
    np.testing.assert_allclose(
        roles.Haar().fit_transform(x), expected, atol=1e-14, rtol=0
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("mode", ["periodization", "reflect"])
@pytest.mark.parametrize("threshold", ["soft", "hard"])
def test_wavelet_and_denoise_match_pywavelets(family, mode, threshold):
    x = np.random.default_rng(42).normal(size=(10, 128))
    coefficients = roles.Wavelet(family=family, mode=mode).fit_transform(x)
    np.testing.assert_allclose(
        coefficients, np.hstack(pywt.dwt(x, family, mode=mode)), atol=2e-11, rtol=0
    )
    actual = roles.WaveletDenoise(
        family=family, mode=mode, level=3, threshold_mode=threshold
    ).fit_transform(x)
    np.testing.assert_allclose(
        actual, shrink(x, family, mode, 3, threshold), atol=2e-11, rtol=0
    )


@pytest.mark.parametrize("mode", ["periodization", "symmetric", "zero", "reflect"])
@pytest.mark.parametrize("family", FAMILIES)
def test_wavelet_keeps_every_coefficient_at_odd_and_narrow_widths(family, mode):
    """The two bands give the output width: it depends on the filter and on the mode.

    Symmetric rows shorter than the filter extension are left out. PyWavelets
    reflects them several times, and the native kernel reflects them once.
    """
    shortest = pywt.Wavelet(family).dec_len - 1 if mode == "symmetric" else 2
    for width in (2, 3, 5, 7, 10, 101, 511):
        if width < shortest:
            continue
        x = np.random.default_rng(width).normal(size=(3, width))
        expected = np.hstack(pywt.dwt(x, family, mode=mode))
        actual = roles.Wavelet(family=family, mode=mode).fit_transform(x)
        assert actual.shape == expected.shape
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_wavelet_pca_is_fitted_on_the_centred_training_bands():
    decomposition = pytest.importorskip("sklearn.decomposition")
    x = np.random.default_rng(42).normal(size=(50, 128))
    bands = pywt.wavedec(x, "db4", mode="symmetric", level=3)
    expected = np.hstack(
        [
            decomposition.PCA(n_components=3, whiten=True).fit(band[:40]).transform(band[40:])
            for band in bands
        ]
    )
    model = roles.WaveletPCA(
        family="db4", mode="symmetric", max_level=3, per_level=True, n_components=3, whiten=True
    ).fit(x[:40])
    # The sign of a component is arbitrary.
    np.testing.assert_allclose(
        np.abs(model.transform(x[40:])), np.abs(expected), atol=1e-10, rtol=0
    )


def spectra():
    """Two absorption bands on an offset, with noise."""
    rng = np.random.default_rng(7)
    axis = np.linspace(1000, 2500, 1200)
    bands = 0.05 * np.exp(-((axis - 1450) ** 2) / 10000) + 0.02 * np.exp(-((axis - 1930) ** 2) / 8000)
    return 0.3 + 0.1 * rng.normal(size=(20, 1)) + bands + 0.01 * rng.normal(size=(20, 1200))


@pytest.mark.parametrize(
    "x,options",
    [
        (spectra(), {"level": 5, "threshold_mode": "soft"}),
        (1000 * np.random.default_rng(1).normal(size=(10, 100)), {"level": 4}),
        (np.random.default_rng(2).normal(size=(10, 50)), {"level": 3}),
        (np.random.default_rng(3).normal(size=(1, 100)), {"level": 4}),
    ],
    ids=["spectra", "large values", "narrow", "one sample"],
)
def test_denoise_matches_pywavelets_on_edge_inputs(x, options):
    model = roles.WaveletDenoise(family="db4", **options)
    actual = model.fit_transform(x)
    # Methods stops at the deepest level that PyWavelets calls useful for the row.
    level = min(options["level"], pywt.dwt_max_level(x.shape[1], "db4"))
    expected = shrink(x, "db4", model.mode, level, model.threshold_mode)
    assert actual.shape == x.shape
    np.testing.assert_allclose(actual, expected, atol=1e-13 * np.abs(x).max(), rtol=0)
    assert np.std(actual) < np.std(x)
