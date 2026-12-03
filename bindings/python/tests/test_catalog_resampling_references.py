# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent comparisons for public cropping, discretization and resampling."""

import numpy as np
import pytest
from n4m import roles
from scipy.interpolate import interp1d
from sklearn.preprocessing import KBinsDiscretizer


@pytest.mark.parametrize("shape,start,end", [
    ((3, 7), 1, 5),
    ((5, 11), 4, -1),
    ((2, 8), 3, 25),
])
def test_crop_numpy(shape, start, end):
    rows, cols = shape
    full = (np.arange(rows * 2 * cols, dtype=np.float64).reshape(rows, 2 * cols) - 7) ** 3
    x = full[:, ::2]
    expected = x[:, start:None if end == -1 else end]
    actual = roles.CropTransformer(start=start, end=end).fit(x).transform(x)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shape,edges", [
    ((3, 6), [-4.0, -0.5, 0.0, 3.25]),
    ((2, 6), [-2.0, 1.0, 1.5]),
    ((4, 3), [0.0]),
])
def test_range_discretizer_numpy(shape, edges):
    probes = np.r_[np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf), -100, 100]
    x = np.resize(probes, shape)
    expected = np.digitize(x, edges, right=False)
    actual = roles.RangeDiscretizer(edges=edges).fit(x).transform(x)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("rows,cols,bins,strategy", [
    (19, 3, 3, "uniform"),
    (24, 5, 5, "uniform"),
    (19, 3, 4, "quantile"),
    (24, 5, 6, "quantile"),
])
def test_kbins_discretizer_sklearn(rows, cols, bins, strategy):
    rng = np.random.default_rng(rows + bins)
    train = rng.normal(size=(rows, cols))**3 + np.arange(cols)
    # Quantile fitting must discard the repeated edges of an uneven column.
    if strategy == "quantile":
        repeats = [rows // 2, rows // 4, rows - rows // 2 - rows // 4]
        train[:, 0] = np.repeat([-2.0, 1.0, 4.0], repeats)
    evaluation = np.vstack((rng.normal(size=(4, cols)), train.min(axis=0) - 1,
                            train.max(axis=0) + 1, train[0]))
    donor = KBinsDiscretizer(n_bins=bins, encode="ordinal", strategy=strategy, subsample=None)
    if strategy == "quantile":
        with pytest.warns(UserWarning, match="Bins whose width are too small"):
            donor.fit(train)
    else:
        donor.fit(train)
    # Probe right-sided assignment exactly on the donor's interior bin edges.
    evaluation = np.vstack((evaluation, [edges[1] for edges in donor.bin_edges_]))
    expected = donor.transform(evaluation)
    actual = roles.IntegerKBinsDiscretizer(n_bins=bins, strategy=strategy).fit(train).transform(evaluation)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("rows,cols,num_samples", [
    (3, 7, 17), (4, 17, 7), (2, 13, 13), (4, 9, -1),
])
def test_resample_transformer_scipy(rows, cols, num_samples):
    source = np.linspace(0.0, 1.0, cols)
    x = np.cos(np.arange(1, rows + 1)[:, None] * 4.5 * source) + source**3
    actual = roles.ResampleTransformer(num_samples=num_samples).fit(x).transform(x)
    if num_samples in {-1, cols}:
        np.testing.assert_array_equal(actual, x)
    else:
        target = np.linspace(0.0, 1.0, num_samples)
        expected = interp1d(source, x, kind="linear", axis=1, assume_sorted=True)(target)
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(actual[:, [0, -1]], x[:, [0, -1]], rtol=2e-14, atol=2e-14)
