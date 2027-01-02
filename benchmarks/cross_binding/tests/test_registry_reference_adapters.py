"""Reproduce the units and class identities of external registry adapters."""

import numpy as np
import pytest

from benchmarks.parity_timing.registry import (
    IKPLS_NUMPY_MODULES,
    GprPlsSklearnReference,
    PlsIkplsReference,
    PlsSklearnReference,
    SparsePlsDaRReference,
    get_method,
    truth_source_metadata_for,
)


pinned_ikpls = pytest.mark.skipif(
    PlsIkplsReference.library_version not in IKPLS_NUMPY_MODULES,
    reason=f"needs a pinned ikpls: {' or '.join(IKPLS_NUMPY_MODULES)}",
)


@pinned_ikpls
@pytest.mark.parametrize("shape", [(54, 18), (18, 54)])
def test_ikpls_matches_unscaled_pls_on_held_out_rows(shape):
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


@pinned_ikpls
def test_ikpls_refuses_components_past_the_numerical_rank():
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


@pytest.mark.parametrize("name", ["bagging_pls", "random_subspace_pls"])
def test_registry_replays_member_draws(name):
    from benchmarks.cross_binding.scripts.bench_registry_common import adapted_params, benchmark_inputs

    method = get_method(name)
    x = np.random.default_rng(411).normal(size=(50, 30))
    params = adapted_params(method, *x.shape, 3, registry_cell=True)
    y, extras = benchmark_inputs(method, x, x[:, 2], params, 411)
    reference = method.python_reference(**params)
    reference.fit(x, y)
    np.testing.assert_array_equal(extras["draws"], reference.draws)


def test_bipls_caps_requested_components_at_the_last_interval():
    from benchmarks.cross_binding.scripts.bench_registry_common import adapted_params

    method = get_method("bipls_select")
    assert adapted_params(method, 96, 24, 4, registry_cell=True)["n_components"] == 3
    assert adapted_params(method, 200, 40, 4, registry_cell=True)["n_components"] == 4


def test_onpls_adapter_centers_each_calibration_block():
    from benchmarks.parity_timing.registry import _OnPlsPythonReference

    x = np.random.default_rng(997).normal(size=(28, 12)) + np.arange(12)

    class CenteredEstimator:
        def __init__(self, **options):
            self.options = options

        def fit(self, blocks):
            for block in blocks:
                np.testing.assert_allclose(block.mean(axis=0), 0, atol=1e-13)
            np.testing.assert_allclose(sum(np.sum(b**2) for b in blocks), 50000)

        def predict(self, blocks):
            return blocks

    control = _OnPlsPythonReference(3, 2, [1, 1, 1])
    control._estimator = CenteredEstimator
    control.fit(x, None)
    np.testing.assert_allclose(control.predict(x), (x - x.mean(axis=0))[:, :4], rtol=3e-16)


def test_singular_wvc_registry_cell():
    """The original four-component inventory must refuse its zero third direction."""
    import pls4all
    from pls4all._errors import Pls4allError

    from benchmarks.cross_binding.orchestrator import DEFAULT_SEED_BASE

    rng = np.random.default_rng(DEFAULT_SEED_BASE)
    x = rng.standard_normal((200, 40))
    y = 2 * x[:, 2] - x[:, 5] + 0.5 * x[:, 8] + 0.05 * rng.standard_normal(200)
    with pls4all.Context() as ctx, pytest.raises(Pls4allError) as refusal:
        pls4all.wvc_threshold_select(
            ctx, x, y[:, None], n_components=4, normalize=True, threshold=0.5
        )
    assert refusal.value.status_name == "numerical failure"
    assert refusal.value.last_error == "WVC threshold 0.5 zeroes every weight of component 3"


def test_di_pls_deflates_zero_sum_target_and_uses_its_mean():
    """A centred, mirrored target has signal even when its sum is exactly zero."""
    import pls4all

    pytest.importorskip("diPLSlib")
    rng = np.random.default_rng(344)
    x = rng.normal(size=(20, 8))
    y = (x[:, 0] + 0.5 * x[:, 1] + rng.normal(size=len(x)))[:, None]
    half = rng.integers(-4, 5, size=(5, x.shape[1])).astype(float)
    target = np.concatenate((half, -half)) + 2.0
    method = get_method("di_pls")
    params = dict(n_components=3, di_lambda=1.0, X_target=target)
    oracle = method.python_reference(**params)
    oracle.fit(x, y, X_target=target)
    np.testing.assert_allclose(oracle.predict(target.mean(axis=0, keepdims=True)), y.mean(), atol=1e-12, rtol=0)
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        result = method.pls4all_fn(ctx, cfg, x, y, **params)
        try:
            actual = result.matrix(method.prediction_key).copy()
        finally:
            result.close()
    np.testing.assert_allclose(actual, oracle.predict(x), atol=1e-12, rtol=method.rmse_rel_tol)


@pytest.mark.parametrize("distribution", ["normal", "student_t", "latent_reflectance"])
def test_wide_di_pls_covariance_null_space(distribution):
    """Check all three seeds of the rank-deficient 32 by 96 DI-PLS sweep."""
    import pls4all

    pytest.importorskip("diPLSlib")
    from benchmarks.cross_binding.qualification_scenarios import generate
    from benchmarks.cross_binding.scripts.bench_registry_common import adapted_params, benchmark_inputs
    from benchmarks.cross_binding.synthetic_registry_campaign import DEFAULT_SEED, Case
    from benchmarks.parity_timing._comparator import reference_parity
    from benchmarks.parity_timing.registry import get_method

    method = get_method("di_pls")
    for seed in range(DEFAULT_SEED, DEFAULT_SEED + 3):
        case = Case("wide", distribution).scenario(seed)
        arrays = generate(case)
        x = arrays["x_train"]
        params = adapted_params(method, *x.shape, case.components, registry_cell=True)
        y, extras = benchmark_inputs(method, x, arrays["y_train"][:, 0], params, seed)
        oracle = method.python_reference(**params)
        oracle.fit(x, y, **extras)
        with pls4all.Context() as ctx, pls4all.Config() as cfg:
            cfg.center_x = cfg.center_y = True
            cfg.scale_x = cfg.scale_y = False
            result = method.pls4all_fn(ctx, cfg, x, y, **params, **extras)
            try:
                actual = result.matrix(method.prediction_key).copy()
            finally:
                result.close()
        expected = oracle.predict(x)
        assert actual.shape == expected.shape
        assert reference_parity(actual, expected, method.rmse_rel_tol).ok


def test_ga_pls_tied_frequencies_refuse_stepwise_selection():
    """Five runs leave no frequency boundary on this wide Student t design."""
    import pls4all
    from pls4all._errors import Pls4allError

    from benchmarks.cross_binding.qualification_scenarios import generate
    from benchmarks.cross_binding.scripts.bench_registry_common import adapted_params, benchmark_inputs
    from benchmarks.cross_binding.synthetic_registry_campaign import DEFAULT_SEED, Case

    method = get_method("ga_select")
    case = Case("wide", "student_t").scenario(DEFAULT_SEED)
    data = generate(case)
    x = data["x_train"]
    params = adapted_params(method, *x.shape, case.components, registry_cell=True)
    y, extras = benchmark_inputs(method, x, data["y_train"][:, 0], params, DEFAULT_SEED)
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        with pytest.raises(Pls4allError, match="every variable has the same selection frequency"):
            method.pls4all_fn(ctx, cfg, x, y, **{**params, "n_runs": 5}, **extras)
        assert params["n_runs"] == 100
        result = method.pls4all_fn(ctx, cfg, x, y, **params, **extras)
        try:
            support = result.matrix(method.prediction_key)
            assert support.shape == (1, x.shape[1])
            assert 0 < support.sum() < x.shape[1]
        finally:
            result.close()


def test_auswahl_vip_is_specific_to_the_vip_operation():
    pytest.importorskip("auswahl")
    from benchmarks.cross_binding.registry_release_evidence import iter_reference_factories

    def libraries(name):
        method = get_method(name)
        return {factory(**method.cell_params).library_name for _, factory in iter_reference_factories(method)}

    assert libraries("variable_select_vip") == {"auswahl"}
    for method in ("variable_select_coef", "variable_select_sr"):
        assert "auswahl" not in libraries(method)
    method = get_method("variable_select_vip")
    assert truth_source_metadata_for(method)["ref.python_auswahl"]["comparison"] == "exact_mask"
    reference = method.python_reference(**method.cell_params)
    x = np.random.default_rng(1234567890).standard_normal((200, 40))
    y = 2 * x[:, 2] - x[:, 5] + 0.5 * x[:, 8]
    reference.fit(x, y)
    mask = reference.predict(x).ravel()
    assert mask.sum() == 10 and mask[[2, 5, 8]].all()
    with pytest.raises(ValueError, match="one response"):
        reference.fit(x, np.column_stack((y, y)))


def test_n_pls_registry_components_match_receipt():
    from benchmarks.cross_binding.scripts.bench_registry_common import adapted_params

    method = get_method("n_pls")
    actual = adapted_params(method, 200, 48, 5, registry_cell=True)
    assert actual == method.cell_params
    assert adapted_params(method, 200, 48, 4, registry_cell=False)["n_components"] == 4


@pytest.mark.parametrize(("seed", "expected"), [
    (7, "56c83711ae448106478fbc6c17092ce6b1d6f6e2b9de3b9609abfc6652794497"),
    (11, "9584d4e20c79f94c5ef20966d361ce2f157e93b1016841fc9169eba900963983"),
])
def test_spectral_registry_inputs_replay_across_cpu_dispatch(seed, expected):
    from hashlib import sha256

    from benchmarks.cross_binding.qualify_registry_selectors import spectral_data

    x, _ = spectral_data(seed)
    assert sha256(x.astype("<f8").tobytes()).hexdigest() == expected


def test_on_pls_weak_orthogonal_signal():
    """Recover the small orthogonal signal after joint PCA deflation."""
    from n4m.roles import OnPLS

    from benchmarks.cross_binding.synthetic_registry_campaign import Case, generate

    scenario = Case("tall", "latent_reflectance").scenario(24570)
    # Quantize only this extra control so CPU-specific exp rounding cannot
    # change the high-precision input. The registry uses the original data.
    x = np.round(generate(scenario)["x_train"] * 2**24) / 2**24
    fit = OnPLS(n_joint=2, n_unique_per_block=[1, 1, 1], joint_basis="first_block").fit(x, blocks=[8, 8, 8])
    reconstruction = fit.fit_result_["block_reconstruction_0"]
    # Independent 60- and 80-digit calculations with converged loadings. Loadings
    # stopped at a change of 1e-14 move this value by 2e-11, outside the tolerance.
    assert abs(reconstruction[31, 6] - (-0.11576680442227222)) < 1e-11


def test_on_pls_two_joint_components_across_unit_sum_of_squares():
    """Cross the old stopping threshold without changing relative block weights."""
    from n4m.roles import OnPLS

    from benchmarks.cross_binding.synthetic_registry_campaign import Case, generate

    case = Case("tall", "normal", "small", scale=0.01)
    x = generate(case.scenario(24570))["x_train"]

    def fit(unit):
        model = OnPLS(n_joint=2, n_unique_per_block=[1, 1, 1], joint_basis="first_block")
        model.fit(x * unit, blocks=[8, 8, 8])
        assert model.fit_result_["n_joint_used"] == 2
        return model.fit_result_["block_reconstruction_0"] / unit, model.transform(x * unit) / unit

    reconstruction, scores = fit(1)
    # Independent 50- and 80-digit calculations at the relative stopping rule.
    assert abs(reconstruction[31, 6] - (-0.0009192739424714803)) < 1e-14
    threshold = 1 / np.linalg.norm(x - x.mean(axis=0))
    for unit in (threshold * (1 - 1e-8), threshold * (1 + 1e-8), 100):
        other, transformed = fit(unit)
        np.testing.assert_allclose(other, reconstruction, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(transformed, scores, rtol=1e-12, atol=1e-15)


def test_on_pls_raw_and_common_units_with_pinned_upstream():
    """Keep the original small-amplitude divergence observable alongside parity."""
    from benchmarks.cross_binding.model_references.common import SkipCell
    from benchmarks.cross_binding.model_references.stock_latent import upstream_onpls
    from benchmarks.cross_binding.synthetic_registry_campaign import Case, generate
    from benchmarks.parity_timing.registry import _OnPlsPythonReference

    try:
        estimators, _ = upstream_onpls()
    except SkipCell as exc:
        pytest.skip(str(exc))
    x = generate(Case("tall", "normal", "small", scale=0.01).scenario(24570))["x_train"]
    blocks = np.hsplit(x - x.mean(axis=0), 3)
    raw = estimators.OnPLS(
        pred_comp=2 * (1 - np.eye(3, dtype=int)),
        orth_comp=np.ones(3, dtype=int),
        eps=1e-14,
        max_iter=1000,
        verbose=0,
    )
    raw.fit([block.copy() for block in blocks])
    stock = raw.predict(blocks)[0]
    control = _OnPlsPythonReference(3, 2, [1, 1, 1])
    control.fit(x, None)
    aligned = control.predict(x)
    # Independent 50- and 80-digit controls for each stopping criterion.
    assert abs(stock[31, 6] - (-0.0009295177439573285)) < 1e-14
    assert abs(aligned[31, 6] - (-0.0009192739424714803)) < 1e-14
