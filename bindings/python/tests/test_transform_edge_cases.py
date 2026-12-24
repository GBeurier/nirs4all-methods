# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Edge cases of the transforms: constant columns, one row, narrow spectra, bad parameters.

The references are analytic models, NumPy, SciPy or scikit-learn. The general
values of the same methods are in ``test_catalog_preprocessing_references.py``.
"""

import numpy as np
import pytest
from scipy.interpolate import interp1d
from scipy.linalg import null_space
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from n4m import N4MError, roles

THREE_COLUMNS = np.array([[2.0, 0.0, 4.0], [8.0, 0.0, 4.0], [10.0, 0.0, 4.0]])


@pytest.fixture
def spectra():
    return np.random.default_rng(42).normal(0.5, 0.1, size=(10, 50))


# Scaling and scatter correction ---------------------------------------------


def test_snv_of_one_row():
    actual = roles.SNV().fit_transform(np.array([[1.0, 2.0, 3.0, 4.0, 5.0]]))
    np.testing.assert_allclose(actual, [np.arange(-2, 3) / np.sqrt(2)], atol=1e-15)


@pytest.mark.parametrize(
    "role",
    [
        roles.SNV(),
        roles.Normalize(),
        roles.Normalize(feature_min=0, feature_max=1),
        roles.SimpleScale(),
        roles.Derivate(),
        roles.EMSC(),
        roles.MSC(),
    ],
    ids=[
        "snv",
        "normalize",
        "normalize-range",
        "simple-scale",
        "derivate",
        "emsc",
        "msc",
    ],
)
def test_input_is_not_modified(role, spectra):
    before = spectra.copy()
    first = role.fit_transform(spectra)
    np.testing.assert_array_equal(spectra, before)
    np.testing.assert_array_equal(clone(role).fit(spectra).transform(spectra), first)
    assert np.isfinite(first).all()


@pytest.mark.parametrize(
    "role", [roles.SimpleScale(), roles.Normalize(feature_min=0, feature_max=1)]
)
def test_constant_columns_scale_new_rows_as_sklearn(role):
    held_out = np.array([[3.0, 1.0, 5.0]])
    reference = MinMaxScaler().fit(THREE_COLUMNS)
    np.testing.assert_allclose(
        role.fit_transform(THREE_COLUMNS), reference.transform(THREE_COLUMNS)
    )
    np.testing.assert_allclose(role.transform(held_out), reference.transform(held_out))


def test_normalize_refit_uses_the_current_range():
    role = roles.Normalize().set_params(feature_min=0, feature_max=1)
    np.testing.assert_allclose(
        role.fit_transform(THREE_COLUMNS), MinMaxScaler().fit_transform(THREE_COLUMNS)
    )
    role.set_params(feature_min=-1, feature_max=1)
    norms = np.linalg.norm(THREE_COLUMNS, axis=0)
    np.testing.assert_allclose(
        role.fit_transform(THREE_COLUMNS),
        THREE_COLUMNS / np.where(norms == 0, 1.0, norms),
    )


@pytest.mark.parametrize("bounds", [(0.0, 1.0), (2.0, 4.0), (-1.0, 2.0)])
def test_normalize_one_column_reaches_the_bounds(bounds):
    x = np.array([[2.0], [4.0], [8.0], [10.0]])
    role = roles.Normalize(feature_min=bounds[0], feature_max=bounds[1])
    np.testing.assert_allclose(
        role.fit_transform(x), bounds[0] + (bounds[1] - bounds[0]) * (x - 2) / 8
    )


def test_local_snv_defaults():
    x = np.random.default_rng(42).uniform(size=(20, 128))
    padded = np.pad(x, ((0, 0), (5, 5)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 11, axis=1)
    expected = (x - windows.mean(axis=2)) / windows.std(axis=2)
    np.testing.assert_allclose(roles.LSNV().fit_transform(x), expected, atol=1e-11)


def test_msc_offers_no_inverse():
    role = roles.MSC().fit(np.array([[1.0, 3.0, 2.0], [2.0, 5.0, 4.0]]))
    assert not hasattr(role, "inverse_transform")


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_emsc_recovers_the_reference_of_a_scatter_model(degree):
    """The interference has zero mean, so the training mean is the reference."""
    axis = np.linspace(-1.0, 1.0, 101)
    reference = 5.0 + np.exp(-(((axis - 0.2) / 0.15) ** 2)) + np.sin(axis * 8)
    polynomial = np.polynomial.polynomial.polyvander(axis, degree)
    offsets = np.linspace(-0.5, 0.5, 6)[:, None] * np.arange(1, degree + 2)
    training = np.linspace(0.5, 1.5, 6)[:, None] * reference + offsets @ polynomial.T
    role = roles.EMSC(degree=degree)
    corrected = role.fit_transform(training)
    np.testing.assert_allclose(
        role.transform(reference[None])[0], reference, atol=1e-14
    )
    np.testing.assert_allclose(
        corrected, np.broadcast_to(reference, corrected.shape), atol=2e-13
    )
    held_out = 1.8 * reference + np.arange(1, degree + 2) @ polynomial.T
    np.testing.assert_allclose(role.transform(held_out[None])[0], reference, atol=2e-13)


def test_emsc_equals_a_projection_on_the_baseline_complement():
    """Remove the baseline first, then find the slope of each new spectrum."""
    rng = np.random.default_rng(118)
    training = 5 + rng.normal(size=(15, 40))
    held_out = 5 + rng.normal(size=(4, 40))
    reference = training.mean(axis=0)
    polynomial = np.polynomial.polynomial.polyvander(np.linspace(-1.0, 1.0, 40), 2)
    complement = null_space(polynomial.T)
    projected = reference @ complement
    slopes = (held_out @ complement @ projected) / (projected @ projected)
    nuisance = (held_out - slopes[:, None] * reference) @ np.linalg.pinv(polynomial).T
    expected = (held_out - nuisance @ polynomial.T) / slopes[:, None]
    np.testing.assert_allclose(
        roles.EMSC().fit(training).transform(held_out), expected, rtol=1e-12, atol=1e-12
    )


# Orthogonalization ----------------------------------------------------------


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_osc_removes_one_rank_per_component_and_ignores_validation_targets(
    scale, count
):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 14))
    y = x[:, 0] + x[:, 1]
    osc = roles.OSC(n_components=count, scale=scale).fit(x[:60], y[:60])
    calibration = osc.transform(x[:60])
    assert np.linalg.matrix_rank(x[:60] - calibration, tol=1e-10) == count
    np.testing.assert_allclose(
        osc.transform(x[60:])[0], osc.transform(x[60:61])[0], atol=1e-13
    )
    np.testing.assert_allclose(osc.transform(x[:60]), calibration)
    model = make_pipeline(osc, PLSRegression(n_components=2))
    predictions = cross_val_predict(model, x, y, cv=4)
    changed = y.copy()
    changed[60:] += 1000
    np.testing.assert_allclose(
        cross_val_predict(model, x, changed, cv=4)[60:], predictions[60:]
    )


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("dependent", [True, False])
def test_epo_design_removes_a_known_interference(scale, dependent):
    nuisance = np.tile([-1.0, 1.0], 12)
    signal = np.repeat([-2.0, 0.0, 2.0], 8)
    interference = np.array([1.0, -2.0, 0.5, 0.0])
    useful = np.array([2.0, 1.0, 0.0, 3.0])
    training = 5.0 + np.outer(nuisance, interference) + np.outer(signal, useful)
    external = np.column_stack([nuisance, 2 * nuisance]) if dependent else nuisance
    basis = null_space(interference[None, :])
    projector = basis @ basis.T
    mean = training.mean(axis=0) if scale else np.zeros(4)
    expected = (training - mean) @ projector + mean
    role = roles.EPO(differences="design", scale=scale).fit(training, external)
    np.testing.assert_allclose(role.transform(training), expected, atol=2e-14)
    np.testing.assert_allclose(
        clone(role).fit_transform(training, external), expected, atol=2e-14
    )
    held_out = (5.0 + 10 * interference + 2 * useful)[None]
    corrected = role.transform(held_out)
    np.testing.assert_allclose(
        corrected, (held_out - mean) @ projector + mean, atol=3e-14
    )
    assert not np.allclose(corrected, held_out)


def test_epo_design_refuses_a_missing_or_constant_parameter():
    x = np.random.default_rng(72).normal(size=(12, 20))
    before = x.copy()
    with pytest.raises((ValueError, N4MError)):
        roles.EPO(differences="design").fit(x)
    with pytest.raises(N4MError):
        roles.EPO(differences="design").fit(x, np.ones(12))
    np.testing.assert_array_equal(x, before)


# Derivatives and filters ----------------------------------------------------


@pytest.mark.parametrize("order", [1, 2])
def test_derivate_of_parabolas_and_of_a_constant_row(order):
    axis = np.arange(20) * 0.25
    x = np.vstack([axis**2 + 10, axis**2 - 100, axis**2 + 300, np.ones(20)])
    role = roles.Derivate(order=order, delta=0.25)
    actual = role.fit_transform(x)
    np.testing.assert_allclose(
        actual, np.diff(x, n=order, axis=1) / 0.25**order, atol=1e-13
    )
    np.testing.assert_array_equal(actual[3], 0)
    np.testing.assert_allclose(role.transform(x[1:2]), actual[1:2], atol=1e-13)
    np.testing.assert_allclose(role.transform(x[::-1]), actual[::-1], atol=1e-13)


@pytest.mark.parametrize("params", [{}, {"order": 1}, {"order": 2}])
def test_gaussian_defaults(params):
    x = np.random.default_rng(42).normal(size=(20, 128))
    np.testing.assert_allclose(
        roles.Gaussian(**params).fit_transform(x),
        gaussian_filter1d(x, 1, **params),
        atol=1e-14,
    )


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("segment", [1, 5])
def test_norris_williams_gap_of_five_after_smoothing(order, segment):
    x = np.random.default_rng(42).normal(size=(20, 128))
    expected = x
    for _ in range(order):
        smooth = uniform_filter1d(expected, size=segment, axis=1, mode="nearest")
        padded = np.pad(smooth, ((0, 0), (5, 5)), mode="edge")
        expected = (padded[:, 10:] - padded[:, :-10]) / 5
    params = {"segment": segment, "gap": 5, "derivative_order": order, "delta": 0.5}
    role = roles.NorrisWilliams(formulation="smooth_then_difference", **params)
    np.testing.assert_allclose(role.fit_transform(x), expected, atol=1e-14)
    # The default formulation is another one.
    assert not np.allclose(
        roles.NorrisWilliams(**(params | {"segment": 5})).fit_transform(x), expected
    )


@pytest.mark.parametrize("params", [{"derivative_order": 3}, {"segment": 0}])
def test_norris_williams_refuses_bad_parameters(params):
    with pytest.raises(ValueError):
        roles.NorrisWilliams(**params).fit_transform(np.ones((5, 100)))


@pytest.mark.parametrize(
    "changes", [{"kernel_size": 14}, {"sigmas": [0]}, {"sigma": 0}]
)
def test_fck_refuses_bad_kernels(changes):
    params = {"alphas": [1.0], "sigmas": [1.0], "kernel_size": 15}
    with pytest.raises((ValueError, N4MError)):
        roles.FCKStaticTransformer(**(params | changes)).fit_transform(
            np.ones((4, 101))
        )


# Signal units ---------------------------------------------------------------


@pytest.mark.parametrize("percent", [False, True])
def test_absorbance_of_nonpositive_values(percent):
    """Clipping is the default. Without it the values are refused, not replaced."""
    x = np.array([[-0.2, 0.0, 0.5]]) * (100 if percent else 1)
    with pytest.raises(N4MError):
        roles.ToAbsorbance(is_percent=percent, clip_negative=False).fit_transform(x)
    np.testing.assert_allclose(
        roles.ToAbsorbance(is_percent=percent).fit_transform(x),
        [[10, 10, -np.log10(0.5)]],
    )


def test_signal_floors():
    x = np.array([[0.0, 1e-14, 1.0]])
    np.testing.assert_allclose(roles.ToAbsorbance().fit_transform(x), [[10, 10, 0]])
    np.testing.assert_allclose(
        roles.ToAbsorbance(epsilon=1e-8).fit_transform(x), [[8, 8, 0]]
    )
    np.testing.assert_allclose(
        roles.KubelkaMunk().fit_transform(x), [[5e9, 5e9, 0]], atol=1e-20
    )
    np.testing.assert_allclose(
        roles.FromKubelkaMunk().fit_transform(np.zeros((1, 3))), np.ones((1, 3))
    )


def test_kubelka_munk_keeps_a_missing_value_in_every_column():
    x = np.full((5, 5), 0.5)
    np.fill_diagonal(x, np.nan)
    np.testing.assert_array_equal(roles.KubelkaMunk().fit_transform(x), np.where(np.isnan(x), np.nan, 0.25))


@pytest.mark.parametrize("percent", [False, True])
def test_signal_conversions_and_their_inverses(percent):
    scale = 100 if percent else 1
    r = np.random.default_rng(42).uniform(0.01, 0.99, size=(20, 128))
    r[0, :4] = [1.0, 0.99, 0.1, 1e-9]
    x = r * scale
    absorbance = roles.ToAbsorbance(is_percent=percent).fit_transform(x)
    np.testing.assert_allclose(absorbance, -np.log10(r), atol=1e-14)
    np.testing.assert_allclose(
        roles.FromAbsorbance(is_percent=percent).fit_transform(absorbance),
        x,
        rtol=1e-13,
    )
    x, r = x[1:], r[1:]
    ratio = roles.KubelkaMunk(is_percent=percent).fit_transform(x)
    np.testing.assert_allclose(ratio, (1 - r) ** 2 / (2 * r), atol=1e-13)
    np.testing.assert_allclose(
        roles.FromKubelkaMunk(is_percent=percent).fit_transform(ratio), x, atol=1e-11
    )


@pytest.mark.parametrize("base", [np.e, 2, 10])
@pytest.mark.parametrize("offset,auto", [(0, True), (6, False)])
def test_log_transform_keeps_the_training_offset(base, offset, auto):
    training = np.array([[-5.0, 0.0, 5.0], [2.0, 4.0, 8.0]])
    probe = np.array([[1.0, 2.0, 3.0]])
    role = roles.LogTransform(base=base, offset=offset, auto_offset=auto).fit(training)
    expected = np.log(probe + (5 + 1e-8 if auto else offset)) / np.log(base)
    np.testing.assert_allclose(role.transform(probe), expected)
    role.transform(probe + 100)
    np.testing.assert_allclose(role.transform(probe), expected)
    np.testing.assert_allclose(
        clone(role).fit_transform(probe), np.log(probe + offset) / np.log(base)
    )


# Channels -------------------------------------------------------------------


@pytest.mark.parametrize(
    "start,end,width",
    [(0, 50, 10), (2, 8, 6), (2, 8, 10), (2, 8, 15), (2, 8, 5), (0, -1, 5)],
)
def test_crop_keeps_its_parameters_on_every_width(start, end, width):
    x = np.arange(3.0 * width).reshape(3, width)
    role = roles.CropTransformer(start=start, end=end)
    assert role.fit(x) is role
    expected = x[:, start : None if end == -1 else end]
    np.testing.assert_array_equal(role.transform(x), expected)
    np.testing.assert_array_equal(role.fit_transform(x.tolist()), expected)
    assert role.get_params() == clone(role).get_params() == {"start": start, "end": end}


def test_resampler_refuses_two_grids():
    with pytest.raises(N4MError):
        roles.Resampler(tgt_n=3, target_wavelengths=[1, 2, 3]).fit(
            np.ones((5, 4)), axis=[1, 2, 3, 4]
        )


@pytest.mark.parametrize("method", ["linear", "nearest", "cubic", "quadratic", "zero"])
def test_resampler_to_a_point_count(method):
    axis = np.linspace(1000, 2500, 30)
    x = np.random.default_rng(54).normal(size=(12, 30))
    target = np.linspace(1000, 2500, 17)
    actual = roles.Resampler(target_wavelengths=target, method=method).fit_transform(
        x, axis=axis
    )
    expected = interp1d(axis, x, kind=method)(target)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


# Bins and selectors ---------------------------------------------------------


@pytest.mark.parametrize("constant", [True, False])
def test_bin_centers_belong_to_the_ordinal_labels(constant):
    values = np.full((41, 1), 3.5) if constant else np.linspace(0, 10, 41)[:, None]
    role = clone(roles.IntegerKBinsDiscretizer(n_bins=5, return_centers=True)).fit(
        values
    )
    centers = role.fit_result_["bin_centers"].ravel()
    np.testing.assert_allclose(centers, [3.5] if constant else [1, 3, 5, 7, 9])
    np.testing.assert_array_equal(role.fit_result_["bin_offsets"], [0, len(centers)])
    labels = role.transform(values).astype(int)
    expected = np.searchsorted([2, 4, 6, 8], values, side="right")
    np.testing.assert_array_equal(labels, 0 if constant else expected)


def test_bins_follow_set_params_before_the_fit():
    role = roles.IntegerKBinsDiscretizer(return_centers=True).set_params(n_bins=2)
    x = np.arange(20.0)[:, None]
    np.testing.assert_array_equal(role.fit_transform(x), x >= 9.5)


def test_fixed_edges_have_no_outer_centers():
    role = roles.RangeDiscretizer(edges=[2, 4]).fit([[0], [6]])
    np.testing.assert_array_equal(
        role.transform([[1], [2], [4], [6]]).ravel(), [0, 1, 2, 2]
    )
    assert not hasattr(role, "inverse_transform")


CARS = {"fit_samples_ratio": 0.8, "n_variables_ratio_end": 0.1}


@pytest.mark.parametrize(
    "role",
    [
        roles.CARS(n_components=2, n_runs=10, seed=42, **CARS),
        roles.UVE(
            n_components=2,
            resampling="monte_carlo",
            n_runs=20,
            noise_seed=42,
            ratio=0.8,
            threshold_percentile=99,
            min_features=2,
        ),
    ],
    ids=["cars", "uve"],
)
def test_seeded_selector_repeats_and_restores_its_support(role):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 32))
    y = x[:, 3] * 4 + x[:, 15] + rng.normal(size=64) * 0.1
    fitted = clone(role).fit(x[:52], y[:52])
    indices = fitted.get_support(indices=True)
    assert 3 in indices and len(indices) < 32
    np.testing.assert_array_equal(indices, np.sort(fitted.selected_indices_))
    restored = roles.NativeEstimator.from_n4me(fitted.to_n4me())
    for each in (fitted, restored, clone(role).fit(x[:52], y[:52])):
        np.testing.assert_array_equal(each.transform(x[52:]), x[52:, indices])
        np.testing.assert_array_equal(each.get_support(indices=True), indices)


@pytest.mark.parametrize("target_scale", [1e-3, 1e-5, 1e-9])
def test_cars_does_not_depend_on_the_target_unit(target_scale):
    rng = np.random.default_rng(77)
    x = rng.normal(size=(48, 14))
    y = 3 * x[:, 0] + x[:, 4] + rng.normal(size=48) * 0.2
    role = roles.CARS(n_components=3, n_runs=6, n_folds=3, seed=0, **CARS)
    reference = clone(role).fit(x, y).selected_indices_
    scaled = clone(role).fit(x, y * target_scale)
    np.testing.assert_array_equal(scaled.selected_indices_, reference)
    np.testing.assert_array_equal(scaled.transform(x), x[:, np.sort(reference)])


def test_cars_refuses_a_constant_target_as_an_invalid_argument():
    x = np.random.default_rng(7).normal(size=(24, 8))
    with pytest.raises(
        N4MError, match="CARS requires a response with nonzero variance"
    ) as error:
        roles.CARS(n_components=2, n_runs=4, n_folds=3, seed=0, **CARS).fit(
            x, np.zeros(24)
        )
    assert error.value.status_name == "INVALID_ARGUMENT"
