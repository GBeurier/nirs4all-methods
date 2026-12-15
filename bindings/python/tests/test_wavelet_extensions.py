# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Daubechies D4 and whole-sample boundary controls."""

import numpy as np
import pytest
from n4m import roles


@pytest.mark.parametrize("width", [17, 64])
@pytest.mark.parametrize(
    "family,mode",
    [("db2", mode) for mode in ("zero", "symmetric", "reflect", "periodization")]
    + [(f, "reflect") for f in ("haar", "db4", "sym4", "coif1")],
)
def test_pywavelets_dwt(width, family, mode):
    pywt = pytest.importorskip("pywt")
    x = np.random.default_rng(42).normal(size=(4, width))
    model = roles.Wavelet(family=family, mode=mode)
    ref = np.hstack(pywt.dwt(x, family, mode=mode))
    np.testing.assert_allclose(model.fit_transform(x), ref, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("mode", ["reflect", "periodization"])
@pytest.mark.parametrize("threshold", ["soft", "hard"])
def test_multilevel_shrinkage(mode, threshold):
    pywt = pytest.importorskip("pywt")
    x = np.random.default_rng(3).normal(size=(4, 65))
    expected = []
    for row in x:
        a, *details = pywt.wavedec(row, "db2", level=2, mode=mode)
        cutoff = np.median(np.abs(details[-1])) / 0.6745 * np.sqrt(2 * np.log(row.size))
        shrunk = [a] + [pywt.threshold(d, cutoff, mode=threshold) for d in details]
        expected.append(pywt.waverec(shrunk, "db2", mode=mode)[: row.size])
    model = roles.WaveletDenoise(
        family="db2", mode=mode, level=2, threshold_mode=threshold
    )
    np.testing.assert_allclose(model.fit_transform(x), expected, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("kind", ["WaveletFeatures", "WaveletPCA", "WaveletSVD"])
def test_fitted_wavelet_roundtrip(kind):
    x = np.random.default_rng(21).normal(size=(25, 64))
    model = getattr(roles, kind)(family="db2", mode="reflect").fit(x[:20])
    restored = type(model).from_n4me(model.to_n4me())
    expected = model.transform(x[20:])
    assert np.isfinite(expected).all()
    np.testing.assert_array_equal(restored.transform(x[20:]), expected)
