# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent comparisons for public cropping, discretization and resampling."""

import numpy as np
import pytest
import scipy
import sklearn
from _reference_measurements import absolute_error, exact_mismatch, kbins_reference, record_reference
from n4m import N4MError, roles
from n4m.transform.resampling import IntegerKBinsDiscretizer
from scipy.interpolate import interp1d


@pytest.mark.parametrize("shape,start,end", [
    ((3, 7), 1, 5),
    ((5, 11), 4, -1),
    ((2, 8), 3, 25),
])
def test_crop_numpy(shape, start, end, record_property):
    rows, cols = shape
    full = (np.arange(rows * 2 * cols, dtype=np.float64).reshape(rows, 2 * cols) - 7) ** 3
    x = full[:, ::2]
    expected = x[:, start:None if end == -1 else end]
    actual = roles.CropTransformer(start=start, end=end).fit(x).transform(x)
    record_reference(
        record_property,
        f"Crop columns {start}:{end}",
        x,
        "NumPy column slicing",
        f"NumPy {np.__version__}",
        [exact_mismatch("unequal cropped values", actual, expected)],
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("start,end", [(5, 3), (4, 4), (8, 20), (8, -1)])
def test_crop_without_columns_is_refused(start, end):
    x = np.ones((3, 8))
    assert x[:, start : None if end == -1 else end].size == 0
    with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
        roles.CropTransformer(start=start, end=end).fit(x)


@pytest.mark.parametrize("shape,edges", [
    ((3, 6), [-4.0, -0.5, 0.0, 3.25]),
    ((2, 6), [-2.0, 1.0, 1.5]),
    ((4, 3), [0.0]),
])
def test_range_discretizer_numpy(shape, edges, record_property):
    probes = np.r_[np.nextafter(edges, -np.inf), edges, np.nextafter(edges, np.inf), -100, 100]
    x = np.resize(probes, shape)
    expected = np.digitize(x, edges, right=False)
    actual = roles.RangeDiscretizer(edges=edges).fit(x).transform(x)
    record_reference(
        record_property,
        f"Range discretization with {len(edges)} edges",
        x,
        "numpy.digitize (right=False)",
        f"NumPy {np.__version__}",
        [exact_mismatch("unequal bin assignments", actual, expected)],
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("rows,cols,bins,strategy", [
    (19, 3, 3, "uniform"),
    (24, 5, 5, "uniform"),
    (19, 3, 4, "quantile"),
    (24, 5, 6, "quantile"),
])
def test_kbins_discretizer_sklearn(rows, cols, bins, strategy, record_property):
    rng = np.random.default_rng(rows + bins)
    train = rng.normal(size=(rows, cols))**3 + np.arange(cols)
    # Quantile fitting must discard the repeated edges of an uneven column.
    if strategy == "quantile":
        repeats = [rows // 2, rows // 4, rows - rows // 2 - rows // 4]
        train[:, 0] = np.repeat([-2.0, 1.0, 4.0], repeats)
    evaluation = np.vstack((rng.normal(size=(4, cols)), train.min(axis=0) - 1,
                            train.max(axis=0) + 1, train[0]))
    donor = kbins_reference(bins, strategy)
    if strategy == "quantile":
        with pytest.warns(UserWarning, match="Bins whose width are too small"):
            donor.fit(train)
    else:
        donor.fit(train)
    # Probe right-sided assignment exactly on the donor's interior bin edges.
    evaluation = np.vstack((evaluation, [edges[1] for edges in donor.bin_edges_]))
    expected = donor.transform(evaluation)
    actual = roles.IntegerKBinsDiscretizer(n_bins=bins, strategy=strategy).fit(train).transform(evaluation)
    record_reference(
        record_property,
        f"{'linear quantile' if strategy == 'quantile' else strategy} ordinal discretization "
        f"({bins} requested bins), held-out and edge probes",
        evaluation,
        "sklearn.preprocessing.KBinsDiscretizer (ordinal, no subsampling)",
        f"scikit-learn {sklearn.__version__}; NumPy {np.__version__}",
        [exact_mismatch("unequal bin assignments", actual, expected)],
        seed=rows + bins,
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
@pytest.mark.parametrize("bins", [2, 5, 10])
def test_kbins_discretizer_constant_and_regular_columns(bins, strategy):
    x = np.column_stack((np.full(100, 5.0), np.linspace(0, 1, 100)))
    with pytest.warns(UserWarning, match="Feature 0 is constant"):
        donor = kbins_reference(bins, strategy).fit(x)
    expected = donor.transform(x)
    # One bin for the constant column, and every requested bin for the other one.
    assert [np.unique(column).size for column in expected.T] == [1, bins]
    actual = roles.IntegerKBinsDiscretizer(n_bins=bins, strategy=strategy).fit(x).transform(x)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("make", [roles.IntegerKBinsDiscretizer, IntegerKBinsDiscretizer],
                         ids=["role", "direct"])
@pytest.mark.parametrize("strategy", ["uniform", "quantile", "kmeans"])
@pytest.mark.parametrize("row", [0, 7])
def test_kbins_discretizer_refuses_nan(row, strategy, make):
    # The role class takes the name of the strategy, the direct class its number.
    value = strategy if make is roles.IntegerKBinsDiscretizer else ["uniform", "quantile", "kmeans"].index(strategy)
    clean = np.column_stack((np.linspace(0.0, 1.0, 12), np.linspace(5.0, 9.0, 12)))
    expected = kbins_reference(3, strategy).fit_transform(clean)
    model = make(n_bins=3, strategy=value).fit(clean)
    np.testing.assert_array_equal(model.transform(clean), expected)
    missing = clean.copy()
    missing[row, 1] = np.nan
    with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
        model.transform(missing)
    for bad in (np.nan, np.inf, -np.inf):
        missing[row, 1] = bad
        with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
            make(n_bins=3, strategy=value).fit(missing)


@pytest.mark.parametrize("strategy", ["uniform", "quantile", "kmeans"])
def test_kbins_discretizer_places_infinite_new_rows_in_the_extreme_bins(strategy):
    model = roles.IntegerKBinsDiscretizer(n_bins=3, strategy=strategy)
    model.fit(np.linspace(0.0, 1.0, 12)[:, None])
    assert model.transform(np.array([[-np.inf], [np.inf]])).ravel().tolist() == [0, 2]


@pytest.mark.parametrize("bins", [0, 1])
def test_kbins_discretizer_needs_two_bins(bins):
    with pytest.raises(ValueError, match="n_bins"):
        roles.IntegerKBinsDiscretizer(n_bins=bins).fit(np.arange(5.0)[:, None])


@pytest.mark.parametrize("rows,cols,num_samples", [
    (3, 7, 17), (4, 17, 7), (2, 13, 13), (4, 9, -1),
])
def test_resample_transformer_scipy(rows, cols, num_samples, record_property):
    source = np.linspace(0.0, 1.0, cols)
    x = np.cos(np.arange(1, rows + 1)[:, None] * 4.5 * source) + source**3
    actual = roles.ResampleTransformer(num_samples=num_samples).fit(x).transform(x)
    if num_samples in {-1, cols}:
        record_reference(
            record_property,
            f"Resample identity (num_samples={num_samples})",
            x,
            "NumPy input array identity",
            f"NumPy {np.__version__}",
            [exact_mismatch("unequal identity values", actual, x)],
        )
        np.testing.assert_array_equal(actual, x)
    else:
        target = np.linspace(0.0, 1.0, num_samples)
        expected = interp1d(source, x, kind="linear", axis=1, assume_sorted=True)(target)
        endpoints = x[:, [0, -1]]
        record_reference(
            record_property,
            f"Resample columns from {cols} to {num_samples}",
            x,
            "scipy.interpolate.interp1d (linear) and original endpoints",
            f"SciPy {scipy.__version__}; NumPy {np.__version__}",
            absolute_error(
                "maximum absolute interpolation error",
                actual,
                expected,
                2e-14 + 2e-14 * np.abs(expected),
            )
            + absolute_error(
                "maximum absolute endpoint error",
                actual[:, [0, -1]],
                endpoints,
                2e-14 + 2e-14 * np.abs(endpoints),
            ),
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
        np.testing.assert_allclose(actual[:, [0, -1]], x[:, [0, -1]], rtol=2e-14, atol=2e-14)
