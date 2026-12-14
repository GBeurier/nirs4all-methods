# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Numerical regressions exercised through the public Methods roles."""

import numpy as np
import pytest
from n4m import roles
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import normalize as sklearn_normalize


def test_local_snv_is_stable_under_translation_and_scaling() -> None:
    model = roles.LSNV(window=3, pad_mode="reflect")
    ramp = np.arange(5.0)[None, :]
    edge = np.sqrt(2.0)
    for step in (1e-4, 1e-6, 1e-8):
        out = model.fit_transform(1.0 + step * ramp)
        np.testing.assert_allclose(out[0, 0], -edge, rtol=1e-8, atol=0)
    expected = [[-edge, 0.0, 0.0, 0.0, edge]]
    np.testing.assert_allclose(model.fit_transform(1e8 + ramp), expected, atol=1e-14)
    for step in (1e-200, 1e-12, 1.0, 1e12, 1e200):
        for offset in (0.0, 1024.0):
            np.testing.assert_allclose(
                model.fit_transform(step * (ramp + offset)), expected, atol=1e-12
            )
    np.testing.assert_array_equal(model.fit_transform(np.full((1, 5), 1e8)), 0.0)


def test_normalize_l2_matches_sklearn_on_zero_and_constant_columns() -> None:
    x = np.array([[0.0, 2.0, 3.0], [0.0, 2.0, 4.0]])
    expected, norms = sklearn_normalize(x, axis=0, return_norm=True)
    model = roles.Normalize().fit(x)
    np.testing.assert_allclose(model.transform(x), expected, rtol=1e-14, atol=0)
    heldout = np.array([[1.0, 5.0, 6.0]])
    np.testing.assert_allclose(model.transform(heldout), heldout / norms, rtol=1e-14)


def test_normalize_range_matches_sklearn_on_constant_and_near_constant_columns() -> (
    None
):
    x = np.array([[0.0, 2.0, 3.0, 1.0], [0.0, 2.0, 4.0, np.nextafter(1.0, 2.0)]])
    heldout = np.array([[1.0, 5.0, 6.0, 2.0]])
    reference = MinMaxScaler().fit(x)
    model = roles.Normalize(feature_min=0, feature_max=1).fit(x)
    np.testing.assert_array_equal(model.transform(x), reference.transform(x))
    np.testing.assert_array_equal(
        model.transform(heldout), reference.transform(heldout)
    )


def test_simple_scale_matches_sklearn_below_constant_threshold() -> None:
    x = np.array([[1.0], [np.nextafter(1.0, 2.0)]])
    expected = MinMaxScaler().fit_transform(x)
    assert expected[1, 0] == np.finfo(float).eps
    np.testing.assert_array_equal(roles.SimpleScale().fit_transform(x), expected)


def test_local_mixup_uses_other_duplicate_and_breaks_ties_by_row_index() -> None:
    model = roles.LocalMixup(alpha=2.0, k_neighbors=1, seed=42, return_lineage=True)
    for x, partners in (
        ([[1.0, 2.0], [1.0, 2.0]], [1, 0]),
        ([[0.0], [2.0], [1.0], [3.0]], [2, 2, 0, 1]),
    ):
        y = 10.0 * np.arange(len(x))
        result = model.run(x, y)
        np.testing.assert_array_equal(result["partner_indices"], partners)
        w = result["primary_weights"].ravel()
        np.testing.assert_allclose(result["Y"].ravel(), w * y + (1 - w) * y[partners])


@pytest.mark.parametrize("fusion", [0.0, 0.05, 1.0])
def test_fused_sparse_pls_is_invariant_to_spectral_reversal(fusion: float) -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 7))
    y = rng.normal(size=40)
    heldout = rng.normal(size=(11, 7))
    params = {"n_components": 1, "l1_lambda": 0.0, "fusion_lambda": fusion}
    forward = roles.FusedSparsePLS(**params).fit(x, y)
    backward = roles.FusedSparsePLS(**params).fit(x[:, ::-1], y)
    for spectra in (x, heldout):
        np.testing.assert_allclose(
            forward.predict(spectra),
            backward.predict(spectra[:, ::-1]),
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize("n_groups", [5, 10])
def test_binned_strat_group_kfold_fills_every_fold_with_sparse_strata(
    n_groups: int,
) -> None:
    y = np.arange(n_groups, dtype=float)
    groups = 100 + np.arange(n_groups)
    model = roles.BinnedStratifiedGroupKFold()
    folds = list(model.split(y[:, None], y, groups))
    assert len(folds) == 5
    for train, test in folds:
        assert len(test) == n_groups // 5
        np.testing.assert_array_equal(train, np.setdiff1d(np.arange(n_groups), test))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([test for _, test in folds])), np.arange(n_groups)
    )


def test_package_profiles_stay_finite_on_degenerate_rows() -> None:
    # Package profiles keep their conventions on regular rows only. A constant
    # row has no detail coefficients, window spread or MAD; the packages return
    # NaN or rounding residuals there, which the register documents as defects
    # that Methods does not reproduce.
    x = np.vstack([np.linspace(1.0, 2.0, 48) ** 2, np.full(48, 0.7)])
    identity = roles.WaveletDenoise(preset="skimage", level=0)
    np.testing.assert_array_equal(identity.fit_transform(x), x)
    wavelet = roles.WaveletDenoise(preset="skimage", family="haar", level=2)
    np.testing.assert_allclose(wavelet.fit_transform(x)[1], x[1], rtol=0, atol=1e-15)
    local = roles.LSNV(preset="psnv", window=5).fit_transform(x)
    np.testing.assert_array_equal(local[1], 0.0)
    robust = roles.RNV(k=1.4826).fit_transform(x)
    assert np.all(np.isfinite(robust))
    np.testing.assert_array_equal(robust[1], 0.0)


def test_robust_snv_propagates_nan_independently_of_position() -> None:
    x = np.stack([np.roll([np.nan, 1.0, 3.0, 5.0, 7.0], i) for i in range(5)])
    for role in (
        roles.RNV(),
        roles.RNV(with_scale=False),
        roles.RNV(with_center=False),
        roles.RNV(nan_policy="propagate", zero_spread="zero"),
    ):
        assert np.isnan(role.fit_transform(x)).all()
    np.testing.assert_array_equal(roles.RNV(nonfinite_output="zero").fit_transform(x), 0.0)
    identity = roles.RNV(with_center=False, with_scale=False)
    np.testing.assert_array_equal(identity.fit_transform(x), x)


def test_robust_snv_policies_are_orthogonal() -> None:
    rng = np.random.default_rng(4)
    steps = rng.normal(scale=0.05, size=(10, 20))
    trend = np.outer(rng.uniform(0.5, 1.5, 10), np.linspace(0.0, 1.0, 20))
    x = 1.0 + np.cumsum(steps, axis=1) + trend
    missing = np.random.default_rng(2004).choice(x.size, size=10, replace=False)
    x.flat[missing] = np.nan

    omit = roles.RNV(with_center=True, nan_policy="omit").fit_transform(x)
    median = np.nanmedian(x, axis=1, keepdims=True)
    deviations = x - median
    mad = np.nanmedian(np.abs(deviations), axis=1, keepdims=True)
    np.testing.assert_array_equal(omit, deviations / (1.4826 * mad))

    constant = np.full((1, 20), 2.0)
    zero = roles.RNV(with_center=True, zero_spread="zero").fit_transform(constant)
    np.testing.assert_array_equal(zero, 0.0)

    explicit = roles.RNV(
        with_center=True, zero_spread="zero", nan_policy="omit", nonfinite_output="zero"
    ).fit_transform(x)
    preset = roles.RNV(preset="mioxpektron").fit_transform(x)
    assert np.array_equal(explicit, preset)


def test_local_snv_sample_divisor_with_padded_windows() -> None:
    x = np.arange(20.0)[None, :] ** 2
    population = roles.LSNV(window=5, ddof=0, pad_mode="edge").fit_transform(x)
    sample = roles.LSNV(window=5, ddof=1, pad_mode="edge").fit_transform(x)
    np.testing.assert_allclose(
        population[:, 2:-2], sample[:, 2:-2] * np.sqrt(5 / 4), rtol=1e-12, atol=0
    )


def test_localized_msc_exact_inverse_slope_maps_flat_windows_to_reference_mean() -> (
    None
):
    rng = np.random.default_rng(2)
    steps = rng.normal(scale=0.05, size=(12, 20))
    trend = np.outer(rng.uniform(0.5, 1.5, 12), np.linspace(0.0, 1.0, 20))
    x = 1.0 + np.cumsum(steps, axis=1) + trend
    x[[0, 3], :] = x[[0, 3], :].mean(axis=1, keepdims=True)
    reference = np.arange(20.0)
    transformed = roles.LocalizedMSC(
        window_size=5, reference=reference, slope_guard="none"
    ).fit_transform(x)
    window_means = [reference[max(0, j - 2) : j + 3].mean() for j in range(20)]
    np.testing.assert_array_equal(transformed[[0, 3], :], [window_means, window_means])
