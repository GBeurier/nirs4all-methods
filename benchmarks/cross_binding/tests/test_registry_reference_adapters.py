"""Reproduce the units and class identities of external registry adapters."""

import numpy as np
import pytest

from benchmarks.parity_timing.registry import (
    GprPlsSklearnReference,
    PlsIkplsReference,
    PlsSklearnReference,
    SparsePlsDaRReference,
    get_method,
    truth_source_metadata_for,
)


@pytest.mark.parametrize("shape", [(54, 18), (18, 54)])
def test_ikpls_matches_unscaled_pls_on_held_out_rows(shape):
    pytest.importorskip("ikpls")
    rng = np.random.default_rng(763)
    train_rows, features = shape
    spectrum = rng.standard_t(5, size=(train_rows + 9, features))
    spectrum = spectrum * np.geomspace(0.1, 10, features) + 35
    y = (spectrum[:, :4] @ np.arange(1, 5) + rng.normal(size=len(spectrum)))[:, None]
    calibration, prediction = spectrum[:train_rows], spectrum[train_rows:]
    skl, ikpls = PlsSklearnReference(3), PlsIkplsReference(3)
    skl.fit(calibration, y[:train_rows])
    ikpls.fit(calibration, y[:train_rows])
    np.testing.assert_allclose(ikpls.predict(prediction), skl.predict(prediction), rtol=1e-12, atol=1e-12)



def test_gpr_pls_reference_solves_only_the_declared_white_noise_diagonal():
    rng = np.random.default_rng(7007)
    spectrum = rng.standard_t(4, size=(60, 64))
    y = spectrum[:, :3] @ np.array([1.5, -2.0, 0.5]) + rng.normal(size=60)
    calibration, prediction = spectrum[:48], spectrum[48:]
    reference = GprPlsSklearnReference(1, length_scale=0.5, noise_level=0.02)
    reference.fit(calibration, y[:48])

    def scores(rows):
        return reference._pls.transform(rows) / reference._norms

    def rbf(left, right):
        return np.exp(-((left[:, None, :] - right[None, :, :]) ** 2).sum(-1) / (2 * 0.5**2))

    train = scores(calibration)
    covariance = rbf(train, train) + 0.02 * np.eye(len(train))
    weights = np.linalg.solve(covariance, y[:48] - y[:48].mean())
    expected = rbf(scores(prediction), train) @ weights + y[:48].mean()
    np.testing.assert_allclose(reference.predict(prediction).ravel(), expected, rtol=1e-11, atol=1e-12)


def test_ikpls_refuses_components_past_the_numerical_rank():
    pytest.importorskip("ikpls.numpy")
    rng = np.random.default_rng(74)
    spectrum = (rng.standard_normal((32, 1)) @ rng.standard_normal((1, 80))).astype(np.float32)
    y = spectrum @ rng.standard_normal((80, 1))
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="kept 1 numerically stable"):
        PlsIkplsReference(3).fit(spectrum.astype(np.float64), y)

def test_r_spls_preserves_zero_based_class_labels_on_holdout():
    from benchmarks.parity_timing.registry import _R_HAS

    if not _R_HAS.get("spls"):
        pytest.skip("R spls is required for the live class-label check")
    rng = np.random.default_rng(42)
    centers = 2 * rng.normal(size=(3, 6))
    labels = np.tile([0, 1, 2], 20)
    calibration = centers[labels] + rng.normal(scale=0.02, size=(len(labels), 6))
    expected = np.tile([2, 0, 1], 3)
    prediction = centers[expected] + rng.normal(scale=0.02, size=(len(expected), 6))
    reference = SparsePlsDaRReference(2, 0.05, 3)
    reference.fit(calibration, labels, y_labels=labels)
    np.testing.assert_array_equal(reference.predict(prediction), np.eye(3)[expected])


def test_group_sparse_pls_reference_uses_the_installed_sgpls_identity():
    from benchmarks.parity_timing.registry import R_PACKAGE_VERSIONS

    if "sgpls" not in R_PACKAGE_VERSIONS:
        pytest.skip("R sgPLS is required for the live package identity check")
    references = truth_source_metadata_for(get_method("group_sparse_pls"))
    [control] = references.values()
    assert control["role"] == "r"
    assert control["library"] == "sgPLS"
    assert control["version"] == R_PACKAGE_VERSIONS["sgpls"]
