# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Generic estimator roles (ABI 2.13): Python facade over n4m_estimator_*."""

from __future__ import annotations

import ctypes
import os
import pickle
import typing
from functools import cache
from itertools import pairwise

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from n4m import abi_version, roles
from n4m._errors import N4MError
from n4m._ffi import lib
from n4m._impl import native
from n4m._types import MethodInfoV1
from n4m.roles._base import _REGISTRY

from _n4me_compat import assert_n4me_reexport_equivalent

N_FEATURES = 12


@pytest.fixture(scope="module")
def data():
    # Two dominant latent factors carry the response, as in spectra.
    rng = np.random.default_rng(3)
    scores = rng.normal(size=(48, 2)) * np.array([3.0, 2.0])
    loadings = rng.normal(size=(2, N_FEATURES))
    X = scores @ loadings + 0.1 * rng.normal(size=(48, N_FEATURES))
    y = scores[:, 0] - 0.5 * scores[:, 1] + 0.05 * rng.normal(size=48)
    # Paired transfer methods need one target row per training row.
    X_target = (
        rng.normal(size=(36, 2)) @ loadings
        + 0.3
        + 0.1 * rng.normal(size=(36, N_FEATURES))
    )
    return X[:36], y[:36], X[36:], X_target, y[36:]


def manifest_methods() -> set[str]:
    count = ctypes.c_int32()
    assert lib.n4m_method_count(ctypes.byref(count)) == 0
    ids = set()
    for i in range(count.value):
        info = MethodInfoV1()
        info.struct_size = ctypes.sizeof(info)
        assert lib.n4m_method_info_v1(i, ctypes.addressof(info)) == 0
        ids.add(info.method_id.decode())
    return ids


# Values the test data needs: required parameters, a linear kernel for
# kernel PLS (the linear-response data), and one AOM operator list (identity,
# then a first-order detrend) for chains and operator banks alike.
REQUIRED_MODEL_PARAMS = {
    "kernel": "linear",
    "chain_offsets": (0, 1, 2),
    "stage_offsets": (0, 1, 2),
    "op_kinds": (0, 7),
    "param_offsets": (0, 0, 1),
    "chain_params": (1.0,),
    "op_params": (1.0,),
    "mode_j": 3,
    "mode_k": 4,
    "n_neighbors": 10,
    "window_size": 20,
    "n_components_per_block": (1, 1, 1),
    "n_unique_per_block": (1, 1, 1),
}


def effective(params: dict) -> dict:
    """Parameters as the native state records them: an unset seed runs as 0."""
    return {k: 0 if v is None and k.endswith("seed") else v for k, v in params.items()}


@cache
def activity(method_id):
    method = next(
        item for item in roles.manifest()["methods"] if item["method_id"] == method_id
    )
    return {
        param["name"]: param["active_when"]
        for param in method["params"]
        if param.get("active_when")
    }


def active_params(cls, params):
    return {
        key: value
        for key, value in params.items()
        if (condition := activity(cls._method_id).get(key)) is None
        or params[condition["parameter"]] in condition["values"]
    }


def reference_params(est):
    return active_params(type(est), effective(est.get_params()))


def build(cls):
    """Instance with values for the parameters its method requires."""
    if cls is roles.PLSCanonical:
        # One target, with the factor variances carrying the signal.
        return cls(n_components=1, scale_x=False, scale_y=False)
    return cls(
        **{k: v for k, v in REQUIRED_MODEL_PARAMS.items() if k in cls._param_types}
    )


# Fit input name -> n4m_fit_input_t index (n4m/estimator.h).
DATA_INPUTS = {"feature_groups": 4, "blocks": 5, "axis": 6, "X_target": 7}
AXIS = 1000.0 + 2.0 * np.arange(N_FEATURES)


def fit_kwargs(cls, X_target):
    """The data inputs the manifest declares required for ``cls``."""
    values = {
        "feature_groups": np.arange(N_FEATURES) // 4,
        "blocks": [4, 4, 4],
        "axis": AXIS,
        "X_target": X_target,
    }
    info = roles.method_info(cls._method_id)
    return {n: values[n] for n, i in DATA_INPUTS.items() if info.inputs[i] == 2}


ALL = sorted(_REGISTRY.values(), key=lambda c: c._method_id)
REGRESSORS = [c for c in ALL if issubclass(c, roles.NativeRegressor)]
SELECTORS = [c for c in ALL if issubclass(c, roles.NativeSelector)]
CLASSIFIERS = [c for c in ALL if issubclass(c, roles.NativeClassifier)]
PURE_TRANSFORMERS = [
    c
    for c in ALL
    if issubclass(c, roles.NativeTransformer)
    and not issubclass(c, roles.NativeRegressor)
]


def test_generated_classes_match_native_manifest():
    assert set(_REGISTRY) == manifest_methods()


ROLE_BIT = {
    roles.NativeTransformer: 1 << 0,
    roles.NativeRegressor: 1 << 1,
    roles.NativeClassifier: 1 << 2,
    roles.NativeSelector: 1 << 3,
    roles.NativeSampleFilter: 1 << 4,
}


@pytest.mark.parametrize("cls", ALL, ids=lambda c: c.__name__)
def test_classes_expose_exactly_their_role_interfaces(cls):
    declared = roles.method_info(cls._method_id).roles
    for base, bit in ROLE_BIT.items():
        assert issubclass(cls, base) == bool(declared & bit)
    if not issubclass(cls, (roles.NativeTransformer, roles.NativeSelector)):
        assert not hasattr(cls, "transform")
    if not issubclass(cls, (roles.NativeRegressor, roles.NativeClassifier)):
        assert not hasattr(cls, "predict")


@pytest.mark.parametrize("cls", REGRESSORS, ids=lambda c: c.__name__)
def test_fit_predict_roundtrip(cls, data):
    X, y, X_test, X_target, y_test = data
    # PLS-Cox reads (time, event): times fall with y, so the risk score rises with it.
    target = (
        np.column_stack([np.exp(-0.3 * y), np.arange(y.size) % 4 != 0])
        if cls is roles.PLSCox
        else y
    )
    if cls is roles.O2PLS:
        target = np.column_stack((y, 0.5 * y[:, None] + 0.1 * X[:, :3]))
    est = build(cls).fit(X, target, **fit_kwargs(cls, X_target))
    pred = est.predict(X_test)
    expected_shape = (X_test.shape[0], 4) if cls is roles.O2PLS else (X_test.shape[0],)
    assert pred.shape == expected_shape
    assert np.all(np.isfinite(pred))
    response = pred[:, 0] if cls is roles.O2PLS else pred
    assert np.corrcoef(response, y_test)[0, 1] > 0.9

    payload = est.to_n4me(allow_training_rows=True)
    restored = roles.NativeEstimator.from_n4me(payload)
    assert type(restored) is cls
    assert restored.get_params() == effective(est.get_params())
    np.testing.assert_array_equal(restored.predict(X_test), pred)
    assert restored.to_n4me(allow_training_rows=True) == payload
    if est.capabilities_ & (1 << 9):  # RETAINS_TRAINING_ROWS: explicit consent
        with pytest.raises(N4MError):
            est.to_n4me()

    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est)).predict(X_test), pred)
    assert clone(est).get_params() == est.get_params()
    if isinstance(est, roles.NativeTransformer):
        scores = est.transform(X_test)
        assert scores.shape[0] == X_test.shape[0]
        np.testing.assert_array_equal(restored.transform(X_test), scores)


@pytest.mark.parametrize("cls", REGRESSORS, ids=lambda c: c.__name__)
def test_unused_and_missing_inputs_are_refused(cls, data):
    X, y, _, X_target, _ = data
    with pytest.raises(N4MError, match="not used by this method"):
        # Koopman PLS reads groups: they name its time series.
        unused = "axis" if cls is roles.KoopmanPLS else "groups"
        size = X.shape[1] if unused == "axis" else X.shape[0]
        build(cls).fit(X, y, **{unused: np.arange(size)}, **fit_kwargs(cls, X_target))
    if fit_kwargs(cls, X_target):
        with pytest.raises(N4MError, match="missing required fit input"):
            build(cls).fit(X, y)


def test_sklearn_cross_validation(data):
    X, y, _, _, _ = data
    scores = cross_val_score(roles.PLSRegression(n_components=3), X, y, cv=3)
    assert np.all(scores > 0.9)


def test_invalid_parameters_are_refused(data):
    X, y, _, _, _ = data
    with pytest.raises(ValueError, match="solver"):
        roles.PLSRegression(solver="bogus").fit(X, y)
    with pytest.raises(ValueError, match="n_components"):
        roles.CPPLS(n_components=0).fit(X, y)
    with pytest.raises(N4MError, match="mode_j"):
        roles.NPLS().fit(X, y)
    with pytest.raises(N4MError):
        roles.PLSRegression().predict(X)


def affine_reference(result: dict, X: np.ndarray) -> np.ndarray:
    coef = np.asarray(result["coefficients"])
    if "intercept" in result:
        return (X @ coef + np.asarray(result["intercept"]).reshape(1, -1)).ravel()
    return (
        (X - np.asarray(result["x_mean"]).reshape(1, -1)) @ coef
        + np.asarray(result["y_mean"]).reshape(1, -1)
    ).ravel()


def test_robust_pls_mad_scaling_survives_export(data):
    X, y, X_test, _, _ = data
    X = X.copy()
    X[:-1, 0] = 3.0  # Zero MAD even though the column has nonzero variance.
    x_scale = 1.4826 * np.median(np.abs(X - np.median(X, axis=0)), axis=0)
    assert x_scale[0] == 0
    x_scale[0] = 1.0
    y_scale = 1.4826 * np.median(np.abs(y - np.median(y)))

    reference = native.robust_pls(X / x_scale, y / y_scale)
    expected = y_scale * affine_reference(reference, X_test / x_scale)
    estimator = roles.RobustPLS(scale_x=True, scale_y=True).fit(X, y)
    np.testing.assert_array_equal(estimator.fit_result_["x_scale"], x_scale[None, :])
    np.testing.assert_array_equal(estimator.fit_result_["y_scale"], [[y_scale]])
    np.testing.assert_allclose(estimator.predict(X_test), expected, atol=1e-12, rtol=1e-10)
    restored = roles.RobustPLS.from_n4me(estimator.to_n4me())
    np.testing.assert_array_equal(restored.predict(X_test), estimator.predict(X_test))


# The generic estimators reproduce the existing n4m Python entry points with
# the same (manifest) defaults.
REFERENCES = [
    (roles.CPPLS, lambda X, y, t: native.cppls(X, y)),
    (roles.RobustPLS, lambda X, y, t: native.robust_pls(X, y)),
    (roles.RidgePLS, lambda X, y, t: native.ridge_pls(X, y)),
    (roles.ECR, lambda X, y, t: native.ecr(X, y)),
    (roles.Ridge, lambda X, y, t: native.ridge(X, y)),
    (roles.DIPLS, lambda X, y, t: native.di_pls(X, y, X_target=t)),
]


@pytest.mark.parametrize(
    "cls,reference", REFERENCES, ids=lambda v: getattr(v, "__name__", "")
)
def test_matches_n4m_reference(cls, reference, data):
    X, y, X_test, X_target, _ = data
    est = cls().fit(X, y, **fit_kwargs(cls, X_target))
    expected = affine_reference(reference(X, y, X_target), X_test)
    np.testing.assert_allclose(est.predict(X_test), expected, rtol=1e-10, atol=1e-10)


@pytest.fixture(scope="module")
def paired_blocks():
    rng = np.random.default_rng(37)
    X = rng.normal(size=(60, 9)) * np.arange(1, 10) + 2
    Y = X[:48, :3] + rng.normal(size=(48, 3))
    return X[:48], Y, X[48:]


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("solver", ["nipals", "svd"])
def test_pls_canonical_reference(paired_blocks, solver, scale):
    from sklearn.cross_decomposition import PLSCanonical

    X, Y, query = paired_blocks
    ref = PLSCanonical(algorithm=solver, scale=scale).fit(X, Y)
    fit = roles.PLSCanonical(solver=solver, scale_x=scale, scale_y=scale).fit(X, Y)
    restored = roles.NativeEstimator.from_n4me(fit.to_n4me())
    for op in ("predict", "transform"):
        actual = getattr(fit, op)(query)
        expected = getattr(ref, op)(query)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)
        if os.getenv("N4M_FAMILY_INPUTS") and solver == "nipals" and scale and op == "predict":
            from benchmarks.cross_binding.family_primaries import record

            record("models.pls.pls_canonical", expected)
        assert getattr(restored, op)(query).tobytes() == actual.tobytes()


@pytest.mark.parametrize("scale", [True, False])
def test_pls_svd_reference(paired_blocks, scale):
    from sklearn.cross_decomposition import PLSSVD

    X, Y, query = paired_blocks
    ref = PLSSVD(scale=scale).fit(X, Y)
    fit = roles.PLSSVD(scale_x=scale, scale_y=scale).fit(X, Y)
    assert not hasattr(fit, "predict")
    scores = fit.transform(query)
    np.testing.assert_allclose(scores, ref.transform(query), atol=1e-12, rtol=1e-10)
    if os.getenv("N4M_FAMILY_INPUTS") and scale:
        from benchmarks.cross_binding.family_primaries import record

        record("models.pls.pls_svd", ref.transform(query))
    restored = roles.NativeEstimator.from_n4me(fit.to_n4me())
    assert restored.transform(query).tobytes() == scores.tobytes()


@pytest.mark.parametrize("cls", [roles.PLSCanonical, roles.PLSSVD])
def test_two_block_component_bound(cls, data):
    X, y, *_ = data
    with pytest.raises(N4MError, match="n_components upper bound is 1; got 2"):
        cls().fit(X, y)


def test_continuum_regression_spans_ols_pls_and_pcr(data):
    """Stone-Brooks alpha = 0 is OLS, 1/2 is PLS, and alpha -> 1 tends to PCR."""
    X, y, X_test, _, _ = data
    k = 2
    pls = roles.PLSRegression(n_components=k, scale_x=False, scale_y=False).fit(X, y).predict(X_test)
    np.testing.assert_allclose(
        roles.ContinuumRegression(n_components=k, alpha=0.5).fit(X, y).predict(X_test),
        pls, rtol=1e-10, atol=1e-10,
    )
    ols = np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)[0]
    np.testing.assert_allclose(
        roles.ContinuumRegression(n_components=1, alpha=0.0).fit(X, y).predict(X_test),
        np.c_[np.ones(len(X_test)), X_test] @ ols, rtol=1e-10, atol=1e-10,
    )
    pcr = roles.PCR(n_components=k, scale_x=False).fit(X, y).predict(X_test)
    near_pcr = roles.ContinuumRegression(n_components=k, alpha=0.999999).fit(X, y).predict(X_test)
    np.testing.assert_allclose(near_pcr, pcr, rtol=1e-3, atol=1e-3)
    with pytest.raises(N4MError):
        roles.ContinuumRegression(alpha=1.0).fit(X, y)


def test_group_pls_groups_need_not_be_contiguous(data):
    """gPLS depends on group membership only: interleaved ids give the contiguous fit."""
    X, y, X_test, _, _ = data
    p = X.shape[1]
    groups = np.arange(p) % 3
    order = np.argsort(groups, kind="stable")
    params = {"n_components": 2, "keep_groups": [2, 1]}
    interleaved = roles.GroupSparsePLS(**params).fit(X, y, feature_groups=groups)
    contiguous = roles.GroupSparsePLS(**params).fit(X[:, order], y, feature_groups=groups[order])
    np.testing.assert_allclose(
        interleaved.predict(X_test), contiguous.predict(X_test[:, order]), rtol=1e-12, atol=1e-12
    )
    with pytest.raises(N4MError):
        roles.GroupSparsePLS(n_components=3, keep_groups=[2, 1]).fit(X, y, feature_groups=groups)
    with pytest.raises(N4MError):
        roles.GroupSparsePLS(keep_groups=[4]).fit(X, y, feature_groups=groups)


def test_pcr_matches_n4m_reference(data):
    X, y, X_test, _, _ = data
    est = roles.PCR(n_components=3).fit(X, y)
    ref = native.pcr(X, y, n_components=3)
    np.testing.assert_allclose(
        est.predict(X_test), affine_reference(ref, X_test), rtol=1e-10, atol=1e-10
    )


def test_opls_role_surface():
    # The generated class mirrors the manifest: six parameters, no solver.
    assert roles.OPLS._method_id == "models.pls.opls"
    assert set(roles.OPLS._param_types) == {
        "n_components",
        "pls_components",
        "center_x",
        "scale_x",
        "center_y",
        "scale_y",
    }
    assert roles.OPLS().get_params() == {
        "n_components": 2,
        "pls_components": 1,
        "center_x": True,
        "scale_x": True,
        "center_y": True,
        "scale_y": True,
    }
    with pytest.raises(TypeError):
        roles.OPLS(solver="nipals")


def test_weighted_pls_matches_n4m_reference(data):
    X, y, X_test, _, _ = data
    weights = np.linspace(0.5, 2.0, X.shape[0])
    est = roles.WeightedPLS().fit(X, y, sample_weight=weights)
    ref = native.weighted_pls(X, y, sample_weights=weights)
    np.testing.assert_allclose(
        est.predict(X_test), affine_reference(ref, X_test), rtol=1e-10, atol=1e-10
    )
    unweighted = roles.WeightedPLS().fit(X, y)
    np.testing.assert_allclose(
        unweighted.predict(X_test),
        affine_reference(native.weighted_pls(X, y), X_test),
        rtol=1e-10,
        atol=1e-10,
    )


# Fixture outputs come from Linux x86-64; iterative kernels drift by a few ulps
# on other platforms, so replays compare at 1e-9.
REPLAY_TOL = 1e-9


def test_cross_language_fixture_states_replay():
    """The shared N4ME fixture (also replayed by R and JS) still predicts identically."""
    import base64
    import json
    from pathlib import Path

    fixture = (
        Path(__file__).resolve().parents[3]
        / "parity"
        / "fixtures"
        / "estimator_roles_n4me.json"
    )
    doc = json.loads(fixture.read_text(encoding="utf-8"))
    X_test = np.asarray(doc["x_test"])
    assert doc["abi"] == "2.15.0"
    legacy_methods = {case["method_id"] for case in doc["cases"]}
    new_methods = {
        "aom_pop.aom_chain_screen_refit",
        "aom_pop.aom_staged_chain_campaign",
        "preprocessing.scaling.standard_scale",
        "models.pls.opls",
        "models.multiblock.mb_pls_standardized_simpls",
        "preprocessing.scaling.row_l2_normalize",
        "preprocessing.scatter.vsn",
        "preprocessing.scaling.block_rms",
        "models.neural.multibranch_regressor",
        "preprocessing.signal_conversion.reflectance_from_references",
        "preprocessing.signal_conversion.from_kubelka_munk",
        "preprocessing.resampling.axis_unit_conversion",
        "preprocessing.signal_conversion.splice_correction",
        # test_synthesis_references.py compares both with SciPy and tmm.
        "preprocessing.signal_conversion.component_mixture",
        "preprocessing.signal_conversion.to_atr",
        "filters.composite",
        "preprocessing.feature_selection.spectral_encoding",
        "selection.interval_select",
        "selection.enpls_fs",
        "selection.swpa_pls",
        # Indicator heads postdate the fixture. The native classifier sweep
        # and test_indicator_heads.py check their replay and held-out scores.
        "models.classification.pls_da",
        "models.classification.opls_da",
        "models.specialized.exponential_pls",
        "models.pls.kopls",
        "models.pls.kernel_rosipal_trejo",
        "models.ensembles.componentwise_boosting",
    }
    assert legacy_methods.isdisjoint(new_methods)
    # Preserve every old fixture packet, except NorrisWilliams (explicit formulation) and
    # the 20 selectors rewritten to
    # their published algorithms in Methods 1.7.0 (ABI 2.29): their 2.15 states
    # are refused (parameters changed), so those cases were regenerated and
    # carry their own `writer_abi`. siPLS kept its parameters and its packet. StandardScale has its actual native
    # population/scientific oracle and portable-state cases in the new suite,
    # and OPLS its kernel-fixture oracle in the native models_pls suite.
    # RowL2Normalize has targeted analytic native/WASM witnesses and the constructor smoke below.
    # BlockRms is a training-fitted source scalar covered by the native role sweep;
    # it postdates this historical cross-binding state fixture.
    # MultibranchRegressor postdates the fixture; the generic regressor sweep and the native
    # multibranch probe (cpp/tests/test_multibranch_regressor.cpp) cover it.
    # The spectral conversions postdate the fixture; the native analytic contract
    # (test_estimator.cpp::test_spectral_conversions) and the external-reference
    # parity fixture (test_spectral_conversions.py) cover them.
    # The composite filter role (ABI 2.27) postdates the fixture; the native
    # test_role_pipeline.cpp::test_composite_filter proves it equals the handle API.
    # The spectral encoder role (ABI 2.28) postdates the fixture; the native
    # test_role_pipeline.cpp::test_spectral_encoder_role and the Python
    # test_spectral_encoding_role_equals_the_standalone_encoder prove it equals the
    # standalone LVSE / GCU encoders, N4ME replay included.
    # The interval selector role (ABI 2.28) postdates the fixture; the native
    # cpp/tests/test_interval_select_role.cpp and the Python
    # test_selection_interval_select_role.py prove it equals the legacy
    # Selector's kernel call, N4ME replay included.
    # Rosipal–Trejo kernel PLS has a separate native prediction and replay
    # qualification in cpp/tests/test_estimator.cpp.
    assert legacy_methods | new_methods == {
        m for m, c in _REGISTRY.items() if issubclass(c, roles.NativeEstimator)
    }
    for case in doc["cases"]:
        if case["n4me_base64"] is None:
            continue  # train-only filter without a serializable state
        payload = base64.b64decode(case["n4me_base64"])
        est = roles.NativeEstimator.from_n4me(payload)
        if "predict" in case:
            np.testing.assert_allclose(
                est.predict(X_test), case["predict"], rtol=REPLAY_TOL, atol=REPLAY_TOL
            )
        if "selected_indices" in case:
            np.testing.assert_array_equal(
                est.selected_indices_, case["selected_indices"]
            )
        if "transform" in case:
            np.testing.assert_allclose(
                est.transform(X_test),
                case["transform"],
                rtol=REPLAY_TOL,
                atol=REPLAY_TOL,
            )
        if "mask" in case:
            np.testing.assert_array_equal(
                est.get_mask(X_test, doc["y_test"]), np.asarray(case["mask"], bool)
            )
        if "classes" in case:
            np.testing.assert_array_equal(est.classes_, case["classes"])
            np.testing.assert_array_equal(est.predict(X_test), case["predict_labels"])
            np.testing.assert_allclose(
                est.decision_function(X_test),
                case["decision_function"],
                rtol=REPLAY_TOL,
                atol=REPLAY_TOL,
            )
            assert hasattr(est, "predict_proba") == ("predict_proba" in case)
            if "predict_proba" in case:
                np.testing.assert_allclose(
                    est.predict_proba(X_test),
                    case["predict_proba"],
                    rtol=REPLAY_TOL,
                    atol=REPLAY_TOL,
                )
        assert_n4me_reexport_equivalent(
            payload,
            est.to_n4me(allow_training_rows=True),
            tuple(int(v) for v in case.get("writer_abi", doc["abi"]).split(".")),
        )


# Selector role -------------------------------------------------------------

REQUIRED_SELECTOR_PARAMS = {
    "top_k": 4,
    "n_intervals": 4,
    "thresholds": [0.05, 0.1, 0.3],
    "alpha_thresholds": [0.95, 0.99],
}


def selector(cls):
    params = {
        k: v for k, v in REQUIRED_SELECTOR_PARAMS.items() if k in cls._param_types
    }
    if cls is roles.RandomFrog:
        params["initial_size"] = 6
    if cls is roles.IRF:
        # irf.m's windows of 10 and 20 initial windows exceed the 12 columns.
        params.update(window_size=3, initial_intervals=4, n_iterations=20)
    defaults = cls().get_params()
    return cls(
        **{
            k: v
            for k, v in active_params(cls, {**defaults, **params}).items()
            if k in params
        }
    )


@pytest.mark.parametrize("cls", SELECTORS, ids=lambda c: c.__name__)
def test_selector_roundtrip(cls, data):
    X, y, X_test, _, _ = data
    est = selector(cls).fit(X, y)
    idx = est.selected_indices_
    assert len(set(idx.tolist())) == idx.size > 0
    np.testing.assert_array_equal(est.get_support(indices=True), np.sort(idx))
    np.testing.assert_array_equal(est.transform(X_test), X_test[:, np.sort(idx)])
    restored = roles.NativeEstimator.from_n4me(est.to_n4me())
    assert type(restored) is cls
    np.testing.assert_array_equal(restored.selected_indices_, idx)
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(est)).transform(X_test), est.transform(X_test)
    )
    assert not hasattr(est, "predict")


def reference_selector(cls, est):
    """The n4m reference class with the same effective parameters."""
    from n4m.feature_selection import Selector, filter, ranking, wrapper

    if cls is roles.IntervalSelect:
        # The legacy surface of the fixed-window scan is the closed dispatcher,
        # whose parameter is `step` and whose plan is min(3, n // 2) folds.
        params = est.get_params()
        return Selector(
            "interval_select",
            n_components=params["n_components"],
            method_params={
                "interval_width": params["interval_width"],
                "step": params["interval_step"],
            },
        )
    ref_cls = next(
        getattr(m, cls.__name__)
        for m in (wrapper, ranking, filter)
        if hasattr(m, cls.__name__)
    )
    import inspect

    accepted = inspect.signature(ref_cls.__init__).parameters
    kwargs = {}
    for name, value in reference_params(est).items():
        if name == "cv":
            if "n_folds" in accepted:
                kwargs["n_folds"] = value
            continue
        if name == "rank_method":
            value = ("vip", "coefficient", "selectivity_ratio").index(value)
        if name == "threshold_mode":
            value = est._enum_choices[name].index(value)
        if name in {
            "min_features",
            "min_size",
            "max_size",
            "max_features",
            "min_selected",
        } and value in (0, -1):
            value = None
        if name in accepted:
            kwargs[name] = value
    return ref_cls(**kwargs)


def legacy_selectors():
    from n4m.feature_selection import filter, ranking, wrapper

    return [
        cls
        for cls in SELECTORS
        if cls is roles.IntervalSelect
        or any(hasattr(module, cls.__name__) for module in (wrapper, ranking, filter))
    ]


@pytest.mark.parametrize("cls", legacy_selectors(), ids=lambda c: c.__name__)
def test_selector_matches_n4m_reference(cls, data):
    import warnings

    X, y, _, _, _ = data
    est = selector(cls).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = reference_selector(cls, est).fit(X, y)
    if hasattr(ref, "selected_indices_"):
        np.testing.assert_array_equal(
            est.selected_indices_, np.asarray(ref.selected_indices_)
        )
    else:  # variance / correlation filters expose the columns in selection order
        np.testing.assert_array_equal(X[:, est.selected_indices_], ref.transform(X))


# Fitted transformers ------------------------------------------------------
# Each case compares the role with its n4m reference class on smooth
# synthetic spectra: train and held-out rows are bitwise equal, and the N4ME
# state round trips.

P_FITTED = 40
GRID = np.linspace(0.0, 1.0, P_FITTED)
FITTED_AXIS = 1000.0 + 2.0 * np.arange(P_FITTED)


@pytest.fixture(scope="module")
def spectra():
    rng = np.random.default_rng(7)

    def draw(n):
        shift = rng.normal(0.0, 0.03, (n, 1))
        a, b = rng.uniform(0.5, 1.5, (2, n, 1))
        return (
            1.5
            + a * np.exp(-((GRID - 0.3 - shift) ** 2) / 0.01)
            + b * np.exp(-((GRID - 0.7 - shift) ** 2) / 0.02)
            + 0.1 * GRID
            + 0.002 * rng.standard_normal((n, P_FITTED))
        )

    X, X_test = draw(40), draw(12)
    y = X[:, 10] * 2.0 - X[:, 30] + 0.01 * rng.standard_normal(40)
    X_target = 1.1 * X + 0.05 + 0.02 * np.sin(6.0 * GRID)
    return X, y, X_test, X_target, draw(1)[0], rng.uniform(0.2, 1.0, P_FITTED)


def _ref(module: str, name: str):
    import importlib

    return getattr(importlib.import_module(module), name)


AL, ST, SC = (
    "n4m.transform.alignment",
    "n4m.domain_adaptation.standardization",
    "n4m.transform.scatter",
)
FE, AUG, PRE, RES = (
    "n4m._impl.feature_extraction",
    "n4m._impl.augmentation",
    "n4m._impl.preprocessing",
    "n4m._impl.resampling",
)

# (role class, reference module, role params, reference params, fit style).
# Fit styles: "X" fits on X, "y" on (X, y), "paired" on (X, X_target), "axis"
# on the source axis. "ref"/"w" in params stand for the reference spectrum and
# the weights of the fixture.
FITTED_CASES = [
    ("CrossCorrelationAlignment", AL, {}, None, "X"),
    ("CrossCorrelationAlignment", AL, {"max_shift": 3, "reference": "ref"}, None, "X"),
    ("IcoshiftAlignment", AL, {}, None, "X"),
    ("IcoshiftAlignment", AL, {"interval_size": 10, "max_shift": 2}, None, "X"),
    ("DynamicTimeWarpingAlignment", AL, {}, None, "X"),
    ("DynamicTimeWarpingAlignment", AL, {"reference": "ref"}, None, "X"),
    ("CorrelationOptimizedWarping", AL, {}, None, "X"),
    (
        "CorrelationOptimizedWarping",
        AL,
        {"interval_size": 8, "max_shift": 2},
        None,
        "X",
    ),
    ("ScoreAugmentedProjectionStandardization", ST, {}, None, "paired"),
    (
        "ScoreAugmentedProjectionStandardization",
        ST,
        {"n_components": 3, "score_weight": 0.5, "fit_intercept": False, "ridge": 1e-3},
        None,
        "paired",
    ),
    ("DirectStandardization", ST, {"ridge": 1e-2}, None, "paired"),
    (
        "DirectStandardization",
        ST,
        {"fit_intercept": False, "ridge": 0.1},
        None,
        "paired",
    ),
    ("RobustDirectStandardization", ST, {"ridge": 1e-2}, None, "paired"),
    (
        "RobustDirectStandardization",
        ST,
        {"ridge": 0.1, "trim_quantile": 0.8, "max_iter": 5},
        None,
        "paired",
    ),
    ("PiecewiseDirectStandardization", ST, {}, None, "paired"),
    (
        "PiecewiseDirectStandardization",
        ST,
        {"window_size": 9, "fit_intercept": False, "ridge": 1e-3},
        None,
        "paired",
    ),
    ("LocalCentering", SC, {}, None, "paired"),
    ("LocalizedMSC", SC, {}, None, "X"),
    (
        "LocalizedMSC",
        SC,
        {"window_size": 7, "reference": "ref", "eps": 1e-9},
        None,
        "X",
    ),
    ("PiecewiseMSC", SC, {}, None, "X"),
    ("PiecewiseMSC", SC, {"window_size": 12, "reference": "ref"}, None, "X"),
    ("PiecewiseSNV", SC, {}, None, "X"),
    ("PiecewiseSNV", SC, {"window_size": 7, "ddof": 1, "eps": 1e-9}, None, "X"),
    ("WeightedSNV", SC, {}, None, "X"),
    ("WeightedSNV", SC, {"weights": "w", "ddof": 1}, None, "X"),
    ("VariableSortingNormalization", SC, {}, None, "X"),
    ("CorrelationWeightedSNV", SC, {}, None, "X"),
    ("CorrelationWeightedSNV", SC, {"eps": 1e-6}, None, "X"),
    ("OSC", FE, {"n_components": 1, "scale": True}, None, "y"),
    ("OSC", FE, {"n_components": 3, "scale": False}, None, "y"),
    ("FlexiblePCA", FE, {"n_components": 5.0}, None, "X"),
    ("FlexiblePCA", FE, {"n_components": 0.95}, None, "X"),
    ("FlexibleSVD", FE, {"n_components": 5.0}, None, "X"),
    ("FlexibleSVD", FE, {"n_components": 0.95}, None, "X"),
    (
        "WaveletPCA",
        AUG,
        {
            "family": "haar",
            "mode": "periodization",
            "max_level": 2,
            "n_components": 5.0,
        },
        None,
        "X",
    ),
    (
        "WaveletSVD",
        AUG,
        {"family": "db4", "mode": "symmetric", "max_level": 3, "n_components": 0.9},
        None,
        "X",
    ),
    ("IntegerKBinsDiscretizer", RES, {"n_bins": 5, "strategy": "uniform"}, None, "X"),
    ("IntegerKBinsDiscretizer", RES, {"n_bins": 4, "strategy": "quantile"}, None, "X"),
    ("RangeDiscretizer", RES, {"edges": [1.6, 1.9, 2.2, 2.6]}, None, "X"),
    (
        "FCKStaticTransformer",
        FE,
        {"kernel_size": 7, "alphas": [0.0, 0.5, 1.0], "sigmas": [1.0, 2.0]},
        None,
        "X",
    ),
    ("BaselineCenter", PRE, {}, None, "X"),
    ("LogTransform", PRE, {}, None, "X"),
    (
        "LogTransform",
        PRE,
        {"base": 10.0, "offset": 0.5, "auto_offset": False},
        None,
        "X",
    ),
    ("Derivate", PRE, {"order": 2, "delta": 0.5}, None, "X"),
    (
        "Resampler",
        RES,
        {"method": "linear", "tgt_min": 1003.0, "tgt_step": 4.0, "tgt_n": 18},
        {"method": 0, "tgt_min": 1003.0, "tgt_step": 4.0, "tgt_n": 18},
        "axis",
    ),
    (
        "Resampler",
        RES,
        {
            "method": "cubic",
            "tgt_min": 990.0,
            "tgt_step": 3.0,
            "tgt_n": 30,
            "extrapolate": True,
        },
        {
            "method": 2,
            "tgt_min": 990.0,
            "tgt_step": 3.0,
            "tgt_n": 30,
            "extrapolate": True,
        },
        "axis",
    ),
    (
        "Resampler",
        RES,
        {
            "method": "nearest",
            "tgt_min": 1003.0,
            "tgt_step": 4.0,
            "tgt_n": 18,
            "use_crop": True,
            "crop_min": 1010.0,
            "crop_max": 1060.0,
        },
        {
            "method": 1,
            "tgt_min": 1003.0,
            "tgt_step": 4.0,
            "tgt_n": 18,
            "use_crop": True,
            "crop_min": 1010.0,
            "crop_max": 1060.0,
        },
        "axis",
    ),
]
# Normalize / SimpleScale have their own test; the S4 transformers (transfer,
# OnPLS, EPO, slope/bias, interval) are checked against their references by
# the model equivalence harness, their reference APIs differing in shape.
FITTED_REFERENCE_CLASSES = {case[0] for case in FITTED_CASES} | {
    "Normalize",
    "SimpleScale",
    "BlockRms",
    "OnPLS",
    "DS",
    "PDS",
    "EPO",
    "SlopeBiasCorrection",
    "IntervalGenerator",
}


@pytest.mark.parametrize(
    "name,module,params,ref_params,style",
    FITTED_CASES,
    ids=[f"{c[0]}-{i}" for i, c in enumerate(FITTED_CASES)],
)
def test_fitted_transformer_matches_n4m_reference(
    name, module, params, ref_params, style, spectra
):
    X, y, X_test, X_target, reference, weights = spectra
    fixture = {"ref": reference, "w": weights}
    resolve = lambda p: {
        k: fixture.get(v, v) if isinstance(v, str) else v for k, v in p.items()
    }
    role = getattr(roles, name)(**resolve(params))
    ref = _ref(module, name)(
        **resolve(ref_params if ref_params is not None else params)
    )
    if style == "paired":
        role.fit(X, X_target=X_target)
        ref.fit(X, X_target)
    elif style == "axis":
        role.fit(X, axis=FITTED_AXIS)
        ref.fit(source_wavelengths=FITTED_AXIS)
    elif style == "y":
        role.fit(X, y)
        ref.fit(X, y)
    else:
        role.fit(X)
        ref.fit(X)
    for rows in (X, X_test):
        np.testing.assert_array_equal(role.transform(rows), ref.transform(rows))
    payload = role.to_n4me()
    back = roles.NativeEstimator.from_n4me(payload)
    assert type(back) is type(role) and back.to_n4me() == payload
    np.testing.assert_array_equal(back.transform(X_test), role.transform(X_test))


def test_refit_relearns_fitted_state(spectra):
    """A second fit on data of another width equals a fresh fit."""
    X, _, X_test, _, _, _ = spectra
    X2 = X_test[:, : P_FITTED - 4]
    for cls in (roles.CrossCorrelationAlignment, roles.PiecewiseMSC, roles.OSC):
        est = cls().fit(X, X[:, 0]).fit(X2, X2[:, 0])
        fresh = cls().fit(X2, X2[:, 0])
        np.testing.assert_array_equal(est.transform(X2), fresh.transform(X2))


def test_scaling_roles_apply_training_statistics(spectra):
    """Normalize and SimpleScale learn column statistics at fit.

    The stateless references recompute them per batch, so they agree on the
    training rows only; held-out rows use the training statistics.
    """
    X, _, X_test, _, _, _ = spectra
    lo, hi = X.min(axis=0), X.max(axis=0)
    for kw in ({}, {"feature_min": 0.0, "feature_max": 2.0}):
        role = roles.Normalize(**kw).fit(X)
        np.testing.assert_array_equal(
            role.transform(X), _ref(PRE, "Normalize")(**kw).fit(X).transform(X)
        )
        if kw:
            expect = kw["feature_min"] + (kw["feature_max"] - kw["feature_min"]) / (
                hi - lo
            ) * (X_test - lo)
        else:
            expect = X_test * (1.0 / np.sqrt((X * X).sum(axis=0)))
        np.testing.assert_allclose(role.transform(X_test), expect, rtol=1e-13, atol=0)
    role = roles.SimpleScale().fit(X)
    np.testing.assert_array_equal(
        role.transform(X), _ref(PRE, "SimpleScale")().fit(X).transform(X)
    )
    np.testing.assert_allclose(
        role.transform(X_test), (X_test - lo) / (hi - lo), rtol=1e-13, atol=0
    )


# Transformer role --------------------------------------------------------

TRANSFORMER_PARAMS = {
    "n_unique_per_block": [1, 1, 1],
    "start": 2,
    "end": 10,
    "num_samples": 8,
    "edges": [0.25, 0.5, 0.75],
    "kernel_size": 5,
    "alphas": [0.0, 1.0],
    "sigmas": [1.0, 2.0],
    "white_reference": [2.0] * N_FEATURES,
    "splices": [1008.0, 1016.0],
}


# cow.m refuses a segment longer than the spectrum (default interval_size 32).
# A mixture has one band or more for each column of X.
CLASS_PARAMS = {
    "PLSSVD": {"n_components": 1},
    "ComponentMixture": {
        "wavelengths": np.linspace(1000.0, 1100.0, 12),
        "band_centers": 1000.0 + 10.0 * np.arange(N_FEATURES),
        "band_sigmas": np.full(N_FEATURES, 8.0),
        "band_amplitudes": np.ones(N_FEATURES),
        "band_components": np.arange(N_FEATURES),
    },
    "CorrelationOptimizedWarping": {"interval_size": 5, "max_shift": 2},
    "NorrisWilliams": {"formulation": "smooth_then_difference"},
}


def transformer(cls):
    params = {k: v for k, v in TRANSFORMER_PARAMS.items() if k in cls._param_types}
    return cls(**params, **CLASS_PARAMS.get(cls.__name__, {}))


def positive_spectra(data):
    """Strictly positive, reflectance-like rows (valid for every conversion)."""
    X, y, X_test, X_target, _ = data
    shift = 1.0 - min(X.min(), X_test.min(), X_target.min())
    scale = lambda A: (A + shift) / (2 * shift)
    return scale(X), y, scale(X_test), scale(X_target)


@pytest.mark.parametrize("cls", PURE_TRANSFORMERS, ids=lambda c: c.__name__)
def test_transformer_roundtrip(cls, data):
    X, y, X_test, X_target = positive_spectra(data)
    est = transformer(cls).fit(X, y, **fit_kwargs(cls, X_target))
    out = est.transform(X_test)
    assert out.shape[0] == X_test.shape[0] and np.all(np.isfinite(out))
    restored = roles.NativeEstimator.from_n4me(est.to_n4me())
    assert type(restored) is cls
    np.testing.assert_array_equal(restored.transform(X_test), out)
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(est)).transform(X_test), out
    )
    assert not hasattr(est, "predict")


def reference_transformer(cls, est):
    """The n4m reference transformer class with the same parameters."""
    import importlib
    import inspect

    if cls is roles.StandardScale:
        from sklearn.preprocessing import StandardScaler

        params = est.get_params().copy()
        assert params.pop("ddof") == 0
        return StandardScaler(**params)

    if cls is roles.RowL2Normalize:
        from sklearn.preprocessing import Normalizer

        return Normalizer(norm="l2")

    for module in (
        "baseline",
        "smoothing",
        "resampling",
        "scatter",
        "signal_conversion",
        "wavelet",
    ):
        ref_cls = getattr(
            importlib.import_module(f"n4m.transform.{module}"), cls.__name__, None
        )
        if ref_cls is not None:
            break
    accepted = inspect.signature(ref_cls.__init__).parameters
    return ref_cls(**{k: v for k, v in reference_params(est).items() if k in accepted})


# Role-only methods without a legacy n4m.transform class; their external-reference
# parity lives in test_spectral_conversions.py and test_synthesis_references.py (the spectral encoder: in
# test_spectral_encoding.py, and test_role_pipeline.py against n4m.decomposition).
ROLE_ONLY_CLASSES = {
    "PLSSVD",  # Checked against scikit-learn above.
    "AxisUnitConversion",
    "ComponentMixture",
    "FromKubelkaMunk",
    "ReflectanceFromReferences",
    "SpectralEncoding",
    "SpliceCorrection",
    "ToAtr",
}


@pytest.mark.parametrize(
    "cls",
    [
        c
        for c in PURE_TRANSFORMERS
        if c.__name__ not in FITTED_REFERENCE_CLASSES
        and c.__name__ not in ROLE_ONLY_CLASSES
        and not c._method_id.startswith("aom_pop.")
    ],
    ids=lambda c: c.__name__,
)
def test_transformer_matches_n4m_reference(cls, data):
    X, y, X_test, X_target = positive_spectra(data)
    est = transformer(cls).fit(X, y, **fit_kwargs(cls, X_target))
    ref = reference_transformer(cls, est).fit(X, y)
    if cls in (roles.StandardScale, roles.RowL2Normalize):
        # Independent reference arithmetic can differ by roundoff.
        np.testing.assert_allclose(
            est.transform(X_test), ref.transform(X_test), rtol=1e-12, atol=1e-12
        )
    else:
        np.testing.assert_array_equal(est.transform(X_test), ref.transform(X_test))


def test_block_rms_uses_training_scalar_and_replays():
    """A single train-fitted scalar preserves relative values and unseen scale."""
    train = np.array([[3.0, 4.0], [0.0, 0.0]])
    unseen = np.array([[3000.0, 4000.0]])
    est = roles.BlockRms().fit(train)
    payload = est.to_n4me()
    expected = unseen / np.sqrt(np.square(train).sum() / train.shape[0])
    np.testing.assert_allclose(est.transform(unseen), expected, rtol=1e-14)
    assert est.to_n4me() == payload
    restored = roles.NativeEstimator.from_n4me(payload)
    np.testing.assert_array_equal(restored.transform(unseen), est.transform(unseen))
    np.testing.assert_array_equal(
        roles.BlockRms().fit(np.zeros_like(train)).transform(unseen), unseen
    )


# AOM / POP roles --------------------------------------------------------


def _aom_references():
    from n4m.ensemble import AOMOperatorPLSStackRegressor, AOMRidgeBlenderRegressor
    from n4m.model_selection import aom_calibration, aom_search

    chain = [("detrend_poly", [1]), ("savgol_derivative", [7, 2, 1])]
    return {
        "aom_pop.aom_sweep": ({}, aom_search.AOMSweepRegressor()),
        "aom_pop.aom_chain_sweep": (
            {
                "chain_offsets": (0, 1, 3),
                "op_kinds": (0, 7, 9),
                "param_offsets": (0, 0, 1, 4),
                "chain_params": (1.0, 7.0, 2.0, 1.0),
            },
            aom_search.AOMChainSweepRegressor(["identity", chain]),
        ),
        "aom_pop.aom_chain_fixed_fit": (
            {
                "op_kinds": (7, 9),
                "param_offsets": (0, 1, 4),
                "chain_params": (1.0, 7.0, 2.0, 1.0),
            },
            aom_search.AOMFixedCandidateRegressor(chain, fit_mode="final_only"),
        ),
        "aom_pop.ridge_global": ({}, aom_search.AOMRidgeGlobalRegressor()),
        "aom_pop.aom_pls": ({}, aom_search.AOMPLSRegressor()),
        "aom_pop.pop_pls": ({}, aom_search.POPPLSRegressor()),
        "aom_pop.robust_hpo": ({}, aom_search.AOMRobustHPOSweepRegressor()),
        "aom_pop.ridge_blender": ({}, AOMRidgeBlenderRegressor()),
        "aom_pop.operator_pls_stack": ({}, AOMOperatorPLSStackRegressor()),
        "aom_pop.calibration": ({}, aom_calibration.AOMPLSRegressor()),
    }


@pytest.mark.parametrize("method_id", sorted(_aom_references()))
def test_aom_regressor_matches_n4m_reference(method_id, data):
    """Same kernel fit as the n4m reference; new rows predicted from N4ME state."""
    X, y, X_test, _, _ = data
    params, ref = _aom_references()[method_id]
    est = roles.method_class(method_id)(**params).fit(X, y)
    ref.fit(X, y)
    for rows in (X, X_test):
        np.testing.assert_allclose(
            est.predict(rows), ref.predict(rows), rtol=1e-12, atol=1e-12
        )


def test_aom_fit_result_copies_native_utf8_and_selected_scores(data):
    X, y, *_ = data
    est = roles.method_class("aom_pop.calibration")(max_depth=2).fit(X, y)
    result = est.fit_result_
    assert result is not None
    offsets = result["chain_offsets"]
    names = result["operator_names"]
    assert "Gaussian σ2" in names
    assert result["chain_names"] == [
        " › ".join(names[start:end]) for start, end in pairwise(offsets)
    ]
    n_chains = len(result["chain_names"])
    scores = result["cv_scores"]
    branch_chain, parameter = np.unravel_index(scores.argmin(), scores.shape)
    assert result["selected_chain_index"] == branch_chain % n_chains
    assert result["selected_parameter_index"] == parameter
    assert result["selected_branch"] == result["branches"][branch_chain // n_chains]


def test_aom_preprocessing_matches_n4m_reference(data):
    from n4m.model_selection.aom_search import aom_preprocess

    X, y, X_test, _, _ = data
    for gating in ("soft", "hard"):
        est = roles.method_class("aom_pop.aom_preprocessing")(gating_mode=gating).fit(X)
        for rows in (X, X_test):
            np.testing.assert_array_equal(
                est.transform(rows),
                aom_preprocess(rows, gating_mode=gating)["transformed"],
            )


def test_linear_stack_compress_matches_n4m_reference():
    from n4m.ensemble import compress_linear_stack

    rng = np.random.default_rng(5)
    base, bias = rng.normal(size=(12, 3)), rng.normal(size=3)
    weights, meta = rng.normal(size=(3, 2)), rng.normal(size=2)
    proc = roles.method_class("aom_pop.linear_stack_compress")(
        base_intercepts=bias, meta_weights=weights.ravel(), meta_intercept=meta
    )
    out = proc.run(base)
    ref = compress_linear_stack(base, bias, weights, meta)
    np.testing.assert_array_equal(out["coefficients"], ref.coef_)
    np.testing.assert_array_equal(out["intercept"].ravel(), ref.intercept_)


# Classifier role ---------------------------------------------------------


@pytest.fixture(scope="module")
def labelled(data):
    """Three classes cut from the latent response, as string labels."""
    X, y, X_test, _, y_test = data
    cuts = np.quantile(y, [1 / 3, 2 / 3])
    names = np.array(["high", "low", "mid"])
    to_names = lambda v: names[[1, 2, 0]][np.digitize(v, cuts)]
    return X, to_names(y), X_test, to_names(y_test)


@pytest.mark.parametrize("cls", CLASSIFIERS, ids=lambda c: c.__name__)
def test_classifier_roundtrip(cls, labelled):
    X, labels, X_test, labels_test = labelled
    est = cls().fit(X, labels)
    np.testing.assert_array_equal(est.classes_, ["high", "low", "mid"])
    pred = est.predict(X_test)
    assert pred.dtype.kind == "U" and np.mean(pred == labels_test) > 0.6
    decision = est.decision_function(X_test)
    assert decision.shape == (X_test.shape[0], 3)
    np.testing.assert_array_equal(est.classes_[decision.argmax(axis=1)], pred)
    if hasattr(est, "predict_proba"):
        proba = est.predict_proba(X_test)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-12)
        np.testing.assert_array_equal(est.classes_[proba.argmax(axis=1)], pred)
    assert est.score(X, labels) > 0.6

    restored = roles.NativeEstimator.from_n4me(est.to_n4me())
    assert type(restored) is cls
    np.testing.assert_array_equal(restored.decision_function(X_test), decision)
    assert restored.to_n4me() == est.to_n4me()
    unpickled = pickle.loads(pickle.dumps(est))
    np.testing.assert_array_equal(unpickled.predict(X_test), pred)


def test_classifier_integer_labels_and_proba_capability(labelled):
    X, labels, X_test, _ = labelled
    codes = np.unique(labels, return_inverse=True)[1] * 10 + 10
    est = roles.PLSQDA().fit(X, codes)
    np.testing.assert_array_equal(est.classes_, [10, 20, 30])
    assert set(est.predict(X_test)) <= {10, 20, 30}
    assert hasattr(est, "predict_proba")
    assert not hasattr(roles.PLSLDA().fit(X, codes), "predict_proba")
    with pytest.raises(N4MError, match="labels"):
        roles.PLSLDA().fit(X, None)


def pls4all_classifier_config():
    """The PLS projection the classifier roles fit: SIMPLS, centred, unscaled."""
    import pls4all

    cfg = pls4all.Config()
    cfg.n_components = 2
    cfg.solver = pls4all.Solver.SIMPLS
    cfg.scale_x = False
    cfg.scale_y = False
    return pls4all.Context(), cfg


def test_classifiers_match_n4m_kernels(labelled):
    """In-sample scores equal the historical fit-predict kernels."""
    from pls4all import _methods as kernels

    X, labels, _, _ = labelled
    codes = np.unique(labels, return_inverse=True)[1]
    ctx, cfg = pls4all_classifier_config()
    lda = kernels.pls_lda_fit(ctx, cfg, X, codes, 3)
    np.testing.assert_array_equal(
        roles.PLSLDA().fit(X, codes).decision_function(X), lda.matrix("decision_scores")
    )
    logistic = kernels.pls_logistic_fit(ctx, cfg, X, codes, 3)
    est = roles.PLSLogistic().fit(X, codes)
    np.testing.assert_array_equal(
        est.decision_function(X), logistic.matrix("decision_scores")
    )
    np.testing.assert_array_equal(
        est.predict_proba(X), logistic.matrix("probabilities")
    )
    qda = kernels.pls_qda_fit(ctx, cfg, X, codes)
    np.testing.assert_array_equal(
        roles.PLSQDA().fit(X, codes).decision_function(X), qda.matrix("predictions")
    )
    sparse = kernels.sparse_pls_da_fit(ctx, cfg, X, codes)
    decision = roles.SparsePLSDA(sparsity_lambda=0.0).fit(X, codes).decision_function(X)
    reference = (X - sparse.matrix("x_mean")) @ sparse.matrix(
        "coefficients"
    ) + sparse.matrix("y_mean")
    np.testing.assert_allclose(decision, reference, rtol=1e-12, atol=1e-12)


def test_sparse_pls_da_refuses_components_above_selected_width(labelled):
    X, labels, _, _ = labelled
    pipeline = roles.RolePipeline(
        [
            ("filters.correlation", {"top_k": 2}),
            ("models.sparse.sparse_pls_da", {"n_components": 3}),
        ]
    )
    assert X.shape[1] > 3
    with pytest.raises(
        N4MError,
        match=rf"n_components k=3.*nfit={X.shape[0]}, p_transformed=2",
    ) as error:
        pipeline.fit(X, labels)
    assert error.value.status_name == "INVALID_ARGUMENT"


@pytest.mark.parametrize("k", [4, 5])
def test_sparse_pls_da_refuses_components_at_or_above_fit_rows(labelled, k):
    X, _, _, _ = labelled
    X = X[:4]
    labels = np.array([10, 20, 10, 20])
    pipeline = roles.RolePipeline(
        [("models.sparse.sparse_pls_da", {"n_components": k})]
    )
    with pytest.raises(
        N4MError,
        match=rf"n_components k={k}.*nfit=4, p_transformed={X.shape[1]}",
    ) as error:
        pipeline.fit(X, labels)
    assert error.value.status_name == "INVALID_ARGUMENT"


def test_sparse_pls_da_boundary_and_frozen_class_predictions(labelled):
    import json
    from pathlib import Path

    from pls4all import _methods as kernels

    X, labels, _, _ = labelled
    classes, codes = np.unique(labels, return_inverse=True)
    selected = roles.CorrelationFilter(top_k=2).fit(X, codes).transform(X)
    k = min(X.shape[0] - 1, selected.shape[1])
    assert k == selected.shape[1] == 2
    pipeline = roles.RolePipeline(
        [
            ("filters.correlation", {"top_k": 2}),
            (
                "models.sparse.sparse_pls_da",
                {"n_components": k, "sparsity_lambda": 0.0},
            ),
        ]
    ).fit(X, labels)
    ctx, cfg = pls4all_classifier_config()
    cfg.n_components = k
    sparse = kernels.sparse_pls_da_fit(ctx, cfg, selected, codes)
    reference = (selected - sparse.matrix("x_mean")) @ sparse.matrix(
        "coefficients"
    ) + sparse.matrix("y_mean")
    np.testing.assert_allclose(
        pipeline.decision_function(X), reference, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(pipeline.classes_, classes)
    np.testing.assert_array_equal(pipeline.predict(X), classes[reference.argmax(axis=1)])

    fixture = (
        Path(__file__).resolve().parents[3]
        / "parity"
        / "fixtures"
        / "estimator_roles_n4me.json"
    )
    doc = json.loads(fixture.read_text(encoding="utf-8"))
    case = next(
        c for c in doc["cases"] if c["method_id"] == "models.sparse.sparse_pls_da"
    )
    # The archived state has the default of 1.10.
    est = roles.SparsePLSDA(classifier="indicator").fit(doc["x_train"], doc["labels_train"])
    np.testing.assert_array_equal(est.classes_, case["classes"])
    np.testing.assert_array_equal(est.predict(doc["x_test"]), case["predict_labels"])


def test_pls_qda_is_quadratic_discriminant_on_scores(labelled):
    """PLSQDA equals scikit-learn QDA fitted on the PLS scores."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

    X, labels, X_test, _ = labelled
    codes = np.unique(labels, return_inverse=True)[1]
    est = roles.PLSQDA().fit(X, codes)
    pls = PLSRegression(n_components=2, scale=False).fit(X, np.eye(3)[codes])
    qda = QuadraticDiscriminantAnalysis(store_covariance=True).fit(
        pls.transform(X), codes
    )
    np.testing.assert_array_equal(
        est.predict(X_test), qda.predict(pls.transform(X_test))
    )


# Sample-filter role -------------------------------------------------------

SAMPLE_FILTER_CASES = [
    ("YOutlierFilter", {"method": "iqr", "threshold": 0.5}),
    ("YOutlierFilter", {"method": "zscore", "threshold": 1.0}),
    (
        "YOutlierFilter",
        {"method": "percentile", "lower_percentile": 10.0, "upper_percentile": 90.0},
    ),
    ("YOutlierFilter", {"method": "mad", "threshold": 1.0}),
    ("XOutlierFilter", {"method": "mahalanobis", "n_components": 3}),
    ("XOutlierFilter", {"method": "pca_residual", "n_components": 2}),
    ("XOutlierFilter", {"method": "isolation_forest", "seed": 5, "n_estimators": 20}),
    ("XOutlierFilter", {"method": "lof", "contamination": 0.2}),
    ("HighLeverageFilter", {"method": "hat", "threshold_multiplier": 1.5}),
    ("HighLeverageFilter", {"method": "pca", "n_components": 2}),
    ("HighLeverageFilter", {"absolute_threshold": 0.3}),
    ("SpectralQualityFilter", {"max_value": 3.0}),
    ("SpectralQualityFilter", {"min_value": -1.0, "min_variance": 0.5}),
]


@pytest.mark.parametrize(
    "name,params",
    SAMPLE_FILTER_CASES,
    ids=[f"{c[0]}-{i}" for i, c in enumerate(SAMPLE_FILTER_CASES)],
)
def test_sample_filter_matches_n4m_reference(name, params, data):
    """Keep masks equal the n4m reference filters on training and new rows."""
    from n4m import outlier_detection

    X, y, X_test, _, y_test = data
    role = getattr(roles, name)(**params)
    ref = getattr(outlier_detection, name)(**params)
    reads_y = name == "YOutlierFilter"
    role.fit(X, y)
    if reads_y:
        ref.fit(y)
    elif hasattr(ref, "fit"):
        ref.fit(X)
    for rows, target in ((X, y), (X_test, y_test)):
        expected = ref.apply(target if reads_y else rows)[0].astype(bool)
        np.testing.assert_array_equal(role.get_mask(rows, target), expected)
    if roles.method_info(role._method_id).capabilities & (1 << 7):
        back = roles.NativeEstimator.from_n4me(role.to_n4me())
        assert type(back) is type(role) and back.get_params() == effective(
            role.get_params()
        )
        np.testing.assert_array_equal(
            back.get_mask(X_test, y_test), role.get_mask(X_test, y_test)
        )
    else:
        with pytest.raises(N4MError):
            role.to_n4me()


def test_sample_filter_roles_and_inputs(data):
    X, y, X_test, _, _ = data
    est = roles.YOutlierFilter().fit(X, y)
    assert not hasattr(est, "transform") and not hasattr(est, "predict")
    with pytest.raises(N4MError):
        est.get_mask(X_test)  # the target filter needs y
    with pytest.raises(N4MError, match="missing required fit input"):
        roles.YOutlierFilter().fit(X)
    mask = roles.HighLeverageFilter().fit(X).get_mask(X_test)
    assert mask.dtype == bool and mask.shape == (X_test.shape[0],)
    est = pickle.loads(pickle.dumps(roles.HighLeverageFilter().fit(X)))
    np.testing.assert_array_equal(est.get_mask(X_test), mask)
    assert roles.HighLeverageFilter().get_params()["absolute_threshold"] is None


def test_public_class_lookup_token_and_tags():
    """Controllers resolve a class by method id; pipelines serialize n4m.roles.<Name>."""
    from sklearn.utils import get_tags

    import n4m.roles as public

    cls = roles.method_class("models.pls.cppls")
    assert cls is roles.CPPLS and cls.__module__ == "n4m.roles"
    assert getattr(public, cls.__qualname__) is cls
    with pytest.raises(ValueError, match="no n4m role class"):
        roles.method_class("models.pls.missing")
    assert get_tags(roles.CPPLS()).target_tags.required
    assert not get_tags(roles.SNV()).target_tags.required
    assert roles.Resampler.input_requirements()["axis"] == "required"
    assert roles.DIPLS.input_requirements()["X_target"] == "required"
    assert roles.PLSLDA.input_requirements()["labels"] == "required"


def test_conditional_input_requirements_from_the_manifest():
    """EPO's y is optional in the manifest and required for regression and design."""
    from sklearn.utils import get_tags

    rule = {"input": "y", "parameter": "differences", "values": ("regression", "design")}
    group_rule = {"input": "groups", "parameter": "differences", "values": ("groups",)}
    assert roles.input_conditions("preprocessing.orthogonalization.epo") == [rule, group_rule]
    assert roles.input_conditions("preprocessing.scatter.snv") == []
    entries = {m["method_id"]: m for m in roles.manifest()["methods"]}
    epo = entries["preprocessing.orthogonalization.epo"]
    assert epo["inputs"]["y"] == "optional"
    assert epo["required_when"] == [{**r, "values": list(r["values"])} for r in (rule, group_rule)]
    assert {key for key, entry in entries.items() if entry["required_when"]} == {
        "diagnostics.local_density",
        "diagnostics.paired_bootstrap",
        "diagnostics.permanova",
        "diagnostics.spectral_reference_qc",
        "preprocessing.orthogonalization.epo",
    }

    assert roles.EPO.input_requirements()["y"] == "optional"
    assert roles.EPO().fit_input_requirements()["y"] == "required"
    assert roles.EPO(differences="regression").fit_input_requirements()["y"] == "required"
    assert roles.EPO(differences="design").fit_input_requirements()["y"] == "required"
    assert roles.EPO(differences="groups").fit_input_requirements()["y"] == "optional"
    assert get_tags(roles.EPO()).target_tags.required
    assert not get_tags(roles.EPO(differences="groups")).target_tags.required
    assert roles.CPPLS().fit_input_requirements()["y"] == "required"

    # The core applies the same rule.
    rng = np.random.default_rng(3)
    x = rng.normal(size=(12, 6))
    with pytest.raises(N4MError, match="missing required fit input 'y'"):
        roles.EPO().fit(x)
    roles.EPO(differences="groups").fit(x, groups=np.arange(12) % 3)


# Procedures -----------------------------------------------------------------

SPLITTERS = [c for c in ALL if issubclass(c, roles.NativeSplitter)]
AUGMENTERS = [c for c in ALL if issubclass(c, roles.NativeAugmenter)]


def _procedure_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 8))
    y = X[:, 0] + 0.1 * rng.normal(size=40)
    return X, y, np.arange(40) % 20


@pytest.mark.parametrize("cls", SPLITTERS, ids=lambda c: c.__name__)
def test_splitter_matches_n4m_reference(cls):
    """Folds equal the n4m reference splitters, fold by fold."""
    import inspect

    import n4m.model_selection.splitters as reference

    X, y, groups = _procedure_data()
    needs = cls.input_requirements()
    est = cls()
    folds = list(
        est.split(
            X,
            y if needs["y"] != "none" else None,
            groups if needs["groups"] != "none" else None,
        )
    )
    assert est.get_n_splits(
        X,
        y if needs["y"] != "none" else None,
        groups if needs["groups"] != "none" else None,
    ) == len(folds)
    for train, test in folds:
        assert np.intersect1d(train, test).size == 0
        assert train.size and test.size and max(train.max(), test.max()) < X.shape[0]
    ref = getattr(reference, cls.__name__)()
    data = {
        "X": X,
        "y": y.reshape(-1, 1),
        "groups": groups,
    }  # references take y as a column
    out = ref.split(*(data[a] for a in inspect.signature(ref.split).parameters))
    ref_folds = [out] if isinstance(out, tuple) else list(out)
    assert len(ref_folds) == len(folds)
    for (a_tr, a_te), (b_tr, b_te) in zip(folds, ref_folds, strict=True):
        np.testing.assert_array_equal(a_tr, b_tr)
        np.testing.assert_array_equal(a_te, b_te)
    assert not hasattr(est, "fit") and not hasattr(est, "transform")


def test_splitter_is_a_scikit_learn_cv():
    X, y, _ = _procedure_data()
    scores = cross_val_score(
        roles.PLSRegression(n_components=2), X, y, cv=roles.SPXYFold(n_splits=4)
    )
    assert scores.shape == (4,)


@pytest.mark.parametrize("cls", AUGMENTERS, ids=lambda c: c.__name__)
def test_augmenter_is_seeded_and_shape_preserving(cls):
    X, y, _ = _procedure_data()
    X = np.abs(X) + 1.0  # positive, spectrum-like rows
    needs = cls.input_requirements()
    axis = (
        1000.0 + 150.0 * np.arange(X.shape[1]) if needs["axis"] == "required" else None
    )
    if needs["y"] == "required":  # target-mixing: (X, y) augmented together
        out, y_out = cls().augment(X, y, axis=axis)
        assert y_out.shape == y.shape and np.all(np.isfinite(y_out))
        again, y_again = cls().augment(X, y, axis=axis)
        np.testing.assert_array_equal(y_again, y_out)
    else:
        out, again = cls().augment(X, axis=axis), cls().augment(X, axis=axis)
    assert out.shape == X.shape and np.all(np.isfinite(out))
    np.testing.assert_array_equal(again, out)


@pytest.mark.parametrize(
    "cls", [roles.Mixup, roles.LocalMixup], ids=lambda c: c.__name__
)
def test_mixup_mixes_targets_with_the_draw_of_x(cls):
    X, _, _ = _procedure_data()
    X_out, y_out = cls(seed=3).augment(X, X[:, :2])
    np.testing.assert_array_equal(y_out, X_out[:, :2])
    with pytest.raises(N4MError):
        cls().augment(X)


@pytest.mark.parametrize("cls", [roles.Mixup, roles.LocalMixup])
def test_mixup_lineage_reports_the_parents_from_the_same_draw(cls):
    X, y, _ = _procedure_data()
    untraced = cls(seed=3).run(X, y)
    traced = cls(seed=3, return_lineage=True).run(X, y)
    assert set(untraced) == {"X", "Y"}
    np.testing.assert_array_equal(traced["X"], untraced["X"])
    np.testing.assert_array_equal(traced["Y"], untraced["Y"])

    partners = traced["partner_indices"]
    weights = traced["primary_weights"]
    assert partners.shape == (len(X),)
    assert np.all((partners >= 0) & (partners < len(X)))
    assert weights.shape == (len(X), 1)
    assert np.all((weights >= 0) & (weights <= 1))
    np.testing.assert_allclose(traced["X"], weights * X + (1 - weights) * X[partners], atol=1e-14)
    Y = y.reshape(-1, 1)
    np.testing.assert_allclose(traced["Y"], weights * Y + (1 - weights) * Y[partners], atol=1e-14)


def test_nanometre_augmenters_check_the_axis():
    X, _, _ = _procedure_data()
    axis = 1000.0 + 150.0 * np.arange(X.shape[1])
    assert roles.StrayLight.input_requirements()["axis"] == "none"
    for cls in (
        roles.Temperature,
        roles.Moisture,
        roles.ParticleSize,
        roles.DetectorRolloff,
        roles.EdgeArtifacts,
    ):
        assert cls.input_requirements()["axis"] == "required"
        cls().augment(X, axis=axis)
        with pytest.raises(N4MError, match="nm"):
            cls().augment(X, axis=axis[::-1])


def test_generic_procedure_returns_named_outputs():
    _, y, _ = _procedure_data()
    pred = y + 0.1
    out = roles.RegressionMetrics().run(pred.reshape(-1, 1), y)
    assert out  # every named output of the native function
    rmse = [v for k, v in out.items() if k.lower() == "rmse"]
    np.testing.assert_allclose(rmse, [0.1], rtol=1e-12)
    with pytest.raises(N4MError):
        roles.RegressionMetrics().run(pred.reshape(-1, 1))  # y is required


def test_manifest_lists_every_generated_class():
    doc = roles.manifest()
    assert doc["abi"] == ".".join(map(str, abi_version()))
    assert {m["method_id"] for m in doc["methods"]} == set(_REGISTRY)
    for m in doc["methods"]:
        assert roles.method_class(m["method_id"])._method_id == m["method_id"]


def test_type_hints_of_the_generated_classes_resolve():
    for cls in _REGISTRY.values():
        assert "_param_types" in typing.get_type_hints(cls)


def test_componentwise_boosting_centers_predictor_and_response():
    x = np.array([[2.0], [3.0], [4.0]])
    y = np.array([4.0, 6.0, 8.0])
    model = roles.ComponentwiseBoosting(mstop=1, nu=0.5).fit(x, y)
    np.testing.assert_allclose(model.predict(x).ravel(), [5.0, 6.0, 7.0], rtol=1e-14)
    with pytest.raises(N4MError, match="takes one target, the data has 2"):
        roles.ComponentwiseBoosting().fit(x, np.column_stack([y, y]))


@pytest.mark.parametrize("cls", [roles.MSC, roles.EMSC])
@pytest.mark.parametrize("value", [0.0, 0.5])
def test_scatter_correction_names_the_constant_spectrum(cls, value):
    x = np.random.default_rng(3).normal(size=(6, 12)) + np.arange(12.0)
    model = cls().fit(x)
    x[4] = value
    with pytest.raises(N4MError, match=r"MSC\.transform: row 4: .*constant spectrum cannot be corrected"):
        model.transform(x)
    if cls is roles.MSC:
        with pytest.raises(N4MError, match="MSC reference .* is constant"):
            cls().fit(np.full((6, 12), value))


def test_kernel_score_solver_and_centering():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 20))
    y = x @ (np.linspace(-1, 1, 20) / 20)
    model = roles.KernelPLS(gram_centering="column", solver="simpls").fit(x, y)
    assert np.isfinite(model.predict(x)).all()
    with pytest.raises(N4MError, match="gram_centering"):
        roles.KernelPLS(solver="pls2").fit(x, y)
    with pytest.raises(N4MError, match="center=true"):
        roles.ComponentwiseBoosting(center=False, constant_feature="intercept").fit(x, y)


def test_weighted_pls_counts_positive_weights(data):
    x, y = data[:2]
    w = np.ones(len(x))
    w[::3] = 0
    model = roles.WeightedPLS(scale_x=True).fit(x, y, sample_weight=w)
    reduced = roles.WeightedPLS(scale_x=True).fit(x[w > 0], y[w > 0])
    np.testing.assert_allclose(model.predict(x), reduced.predict(x), atol=1e-12)
    with pytest.raises(N4MError, match="too few positive"):
        roles.WeightedPLS(scale_x=True, ddof=int(w.sum())).fit(x, y, sample_weight=w)


def test_transfer_minimum_norm_defaults_and_local_pls():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(12, 4))
    x[:, 1] = x[:, 0]
    target = rng.normal(size=x.shape) + 2.0
    query = rng.normal(size=(3, 4))
    for model in (roles.DS(), roles.PDS(window_half_width=3)):
        model.fit(x, X_target=target)
        expected = query @ np.linalg.lstsq(x, target, rcond=None)[0]
        np.testing.assert_allclose(model.transform(query), expected, atol=1e-12)
    model = roles.PDS(window_half_width=0, local_model="pls", n_components=20)
    model.fit(x, X_target=target)
    assert np.isfinite(model.transform(query)).all()
    with pytest.raises(N4MError, match="two rows"):
        model.fit(x[:1], X_target=target[:1])


@pytest.mark.parametrize("with_constant_target", [False, True])
def test_continuum_direction_blocks_and_counts(with_constant_target):
    x = np.random.default_rng(433).normal(size=(45, 8))
    y = np.column_stack((x[:, 0] + x[:, 2], x[:, 3] - x[:, 6]))
    params = {}
    if with_constant_target:
        # The tolerance stop permits an exhausted target with zero directions.
        y[:, 1] = 0.0
        params["preset"] = "jico_0_1"
    fit = roles.ContinuumRegression(n_components=3, **params).fit(x, y).fit_result_
    counts = fit["direction_counts"]
    np.testing.assert_array_equal(counts, [3, 0 if with_constant_target else 3])
    directions = fit["directions"]
    assert directions.shape == (8, 6)
    for t, count in enumerate(counts):
        block = directions[:, 3 * t : 3 * (t + 1)]
        np.testing.assert_allclose(np.linalg.norm(block[:, :count], axis=0), 1.0, rtol=1e-12, atol=0)
        assert np.isnan(block[:, count:]).all()


@pytest.mark.parametrize(("n", "p", "seed"), [(30, 8, 1), (25, 10, 2)])
@pytest.mark.parametrize("center", [True, False])
def test_high_leverage_training_diagnostics_reproduce_mask(n, p, seed, center):
    rng = np.random.default_rng(seed)
    steps = rng.normal(scale=0.05, size=(n, p))
    trend = np.outer(rng.uniform(0.5, 1.5, n), np.linspace(0.0, 1.0, p))
    x = 1.0 + np.cumsum(steps, axis=1) + trend
    fitted = roles.HighLeverageFilter(center=center).fit(x)
    result = fitted.fit_result_
    assert result["leverages"].shape == (n, 1)
    np.testing.assert_array_equal(result["leverages"][:, 0] <= result["threshold"], fitted.get_mask(x))


def test_lof_thresholds_follow_the_k_distance_neighbourhood():
    grid = np.indices((3, 3)).reshape(2, -1).T.astype(float)
    paper = roles.LocalDensity(neighbourhood="k_distance", n_neighbors=4).run(grid)
    scores = paper["lof_values"].ravel()
    for cutoff in np.unique(scores):
        model = roles.XOutlierFilter(method="lof", lof_n_neighbors=4, threshold=cutoff)
        np.testing.assert_array_equal(model.fit(grid).get_mask(grid), scores < cutoff)


@pytest.mark.parametrize(("method", "options", "key"), [
    (roles.LocalDensity, {"mode": "novelty"}, "X_target"),
    (roles.SpectralReferenceQc, {"reference_mode": "supplied"}, "X_target"),
    (roles.EPO, {"differences": "groups"}, "groups"),
    (roles.Permanova, {"scheme": "stratified"}, "groups"),
    (roles.Permanova, {"scheme": "freedman_lane"}, "groups"),
])
def test_conditional_reference_and_group_inputs(method, options, key):
    assert method().fit_input_requirements()[key] == "optional"
    assert method(**options).fit_input_requirements()[key] == "required"


def test_selection_outputs(data, labelled):
    exceptions = {
        "aom_pop.aom_chain_fixed_fit": "The caller already chose the chain and head.",
        "aom_pop.aom_preprocessing": "Gating runs on transform, with no choice kept by fit.",
        "aom_pop.aom_chain_scores": "One-shot scoring procedure without a fit.",
        "utilities.sweep": "One-shot sweep procedure without a fit.",
    }
    # Some entries only exist for a particular search or scoring rule.
    variants = {
        "aom_pop.aom_chain_ridge_pls": [dict(policy="hard")],
        "aom_pop.aom_pls_da": [dict(selection="per_component")],
        "aom_pop.calibration": [dict(head="ridge", fast=True)],
        "aom_pop.ridge_mkl_superblock": [dict(selection_rule="one_se")],
        "aom_pop.ridge_superblock": [dict(selection_rule="one_se")],
        "filters.x_outlier": [dict(method="robust_mahalanobis")],
        "preprocessing.scatter.vsn": [dict(n_parameters=0, n_pairs=20, n_iterations=10)],
        "selection.bipls": [
            dict(procedure="simpls_stepwise", scoring="r2", combination_method="best", max_steps=1)
        ],
        "selection.cars": [
            dict(procedure="independent_fixed_size_chains", top_k=3),
            dict(procedure="replicate_path"),
        ],
        "selection.ga": [dict(procedure="elitist_binary")],
        "selection.interval_select": [
            dict(search="forward_stepwise", interval_width=3, scoring="r2",
                 combination_method="best", max_steps=4)
        ],
        "selection.irf": [dict(procedure="mse_chain", interval_output="greedy_disjoint")],
        "selection.random_frog": [dict(procedure="mse_chain")],
        "selection.spa": [dict(procedure="fixed_length_pls", top_k=2)],
        "selection.vip_spa": [dict(procedure="fixed_length_pls", top_k=2)],
        "selection.vissa": [dict(procedure="frequency_top_k", top_k=3)],
    }
    X, y, _, X_target, _ = data
    for method in roles.manifest()["methods"]:
        name = method["method_id"]
        outputs = method["selection_outputs"]
        assert isinstance(outputs, list), name
        params = {p["name"] for p in method["params"]}
        if "selector" in method["roles"] or params & {"op_kinds", "cv"}:
            assert outputs or name in exceptions, name
        if not outputs:
            continue
        cls = roles.method_class(name)
        target = labelled[1] if cls in CLASSIFIERS else y
        observed = set()
        for settings in [{}, *variants.get(name, [])]:
            est = selector(cls) if cls in SELECTORS else build(cls)
            est.set_params(**settings).fit(X, target, **fit_kwargs(cls, X_target))
            observed.update(est.fit_result_ or {})
        assert set(outputs) <= observed, (name, set(outputs) - observed)


def test_alignment_and_axis_requirements():
    entries = {m["method_id"]: m for m in roles.manifest()["methods"]}
    assert entries["utilities.transfer_metrics"]["target_domain_alignment"] == [
        {"alignment": "paired_rows", "parameter": "paired", "values": [True]},
        {"alignment": "independent_rows", "parameter": "paired", "values": [False]},
    ]
    assert entries["augmentation.environmental.temperature"]["axis_unit_required"] == "nm"
    for entry in entries.values():
        assert bool(entry["target_domain_alignment"]) == (entry["inputs"]["target_domain"] != "none")


@pytest.mark.parametrize(("operator", "positions"), [
    (roles.CropTransformer(start=3, end=18), np.arange(3, 18)),
    (roles.CropTransformer(start=35, end=-1), np.arange(35, 40)),
    (roles.CropTransformer(start=35, end=45), np.arange(35, 40)),
    (roles.ResampleTransformer(num_samples=20), np.linspace(0, 1, 20) * 39),
    (roles.ResampleTransformer(num_samples=-1), np.arange(40)),
    (roles.ResampleTransformer(num_samples=40), np.arange(40)),
    (roles.Derivate(order=2, delta=1.0), np.arange(38) + 1),
    (roles.Derivate(order=1, delta=2.0), np.arange(39) + 0.5),
])
def test_output_axis_positions_survive_import(operator, positions):
    x = np.arange(80, dtype=float).reshape(2, 40)
    fitted = operator.fit(x)
    state = fitted.to_n4me()
    for model in (fitted, fitted.from_n4me(state)):
        np.testing.assert_array_equal(model.fit_result_["axis_positions"], positions[None, :])
        assert model.to_n4me() == state


def test_single_column_resampling_identity_position():
    model = roles.ResampleTransformer(num_samples=-1).fit(np.ones((2, 1)))
    np.testing.assert_array_equal(model.fit_result_["axis_positions"], [[0.0]])


def test_staged_campaign_deduplicates_before_exact_ranking():
    x = np.random.default_rng(42).normal(size=(30, 8))
    y = x[:, 0] + x[:, 2]
    folds = np.arange(len(y)) % 3
    bank = dict(chain_offsets=[0, 1, 2], stage_offsets=[0, 1, 2], op_kinds=[0, 0], param_offsets=[0, 0, 0],
                heads="ridge_pls", ridge_lambdas=[0.1], pls_components=[1, 2], pls_score_mode="gcv_proxy")
    model = roles.AomStagedChainCampaign(**bank, final_rank=1).fit(x, y, fold_ids=folds)
    result = model.fit_result_
    assert result["screen_scores"].shape == (6, 5)
    assert result["exact_scores"].shape == (3, 5)
    assert result["selected_cv_rmse"] == sorted(result["exact_scores"][:, 4])[1]
    for invalid in ([0, 3], [0, 0, 2], [1, 2]):
        with pytest.raises(N4MError, match="offset"):
            roles.AomStagedChainCampaign(**dict(bank, stage_offsets=invalid)).fit(x, y, fold_ids=folds)


def test_continuum_newton_choice_is_preset_only():
    x = np.array([[3, 0], [-3, 0], [0, 1], [0, -1]], dtype=float)
    y = x[:, 1]
    for params, expected in (({}, 0.625), ({"root_stop": "tolerance"}, 0.625), ({"preset": "jico_0_1"}, 0.0)):
        estimator = roles.ContinuumRegression(n_components=1, alpha=0.75, **params)
        w = estimator.fit(x, y).fit_result_["directions"][:, 0]
        np.testing.assert_allclose(w**2, [expected, 1 - expected], atol=1e-12)
    with pytest.raises(TypeError):
        roles.ContinuumRegression(root_choice="newton")


def test_continuum_jico_singular_exhausted_scores_keep_ols_solution():
    # The first score spans y. Normalizing the post-OLS rounding residual
    # can repeat that score, so the diagnostic Gram matrix can be singular.
    x = np.vstack([np.eye(3), -np.eye(3)])
    beta = np.array([1.0, 2.0, 1.0])
    y = x @ beta
    for preset in ("none", "jico_0_1"):
        model = roles.ContinuumRegression(n_components=3, alpha=0.0, preset=preset).fit(x, y)
        fit = model.fit_result_
        np.testing.assert_allclose(fit["coefficients"].ravel(), beta, atol=1e-12, rtol=0)
        np.testing.assert_allclose(model.predict(x).ravel(), y, atol=1e-12, rtol=0)
        directions = fit["directions"]
        np.testing.assert_allclose(np.linalg.norm(directions, axis=0), 1.0, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(fit["direction_counts"], [directions.shape[1]])
        if preset == "none":
            assert directions.shape == (3, 1)


@pytest.mark.parametrize(
    "name",
    ["BaggingPLS", "BoostingPLS", "CPPLS", "FusedSparsePLS", "MIRPLS", "RandomSubspacePLS", "RobustPLS"],
)
@pytest.mark.parametrize("missing", ["X", "y"])
def test_a_missing_value_is_refused(name, missing):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 12))
    y = x[:, 0] + 0.1 * rng.normal(size=40)
    (x if missing == "X" else y)[3] = np.nan
    with pytest.raises(Exception, match="contains NaN or Inf"):
        getattr(roles, name)().fit(x, y)


def test_pls_qda_refuses_a_new_row_with_a_missing_value():
    rng = np.random.default_rng(0)
    x, labels = rng.normal(size=(60, 8)), np.repeat([0, 1, 2], 20)
    model = roles.PLSQDA(n_components=2).fit(x + labels[:, None], labels)
    x[3, 0] = np.nan
    with pytest.raises(Exception, match="contains NaN or Inf"):
        model.predict(x)


@pytest.mark.parametrize("fitted", [False, True])
@pytest.mark.parametrize(
    "former, missing",
    [
        (roles.CPPLS(), ["preset"]),
        (roles.RobustPLS(huber_k=1.345, preset="chemometrics_1_4_4"), ["centring", "preset"]),
    ],
)
def test_a_pickle_without_the_parameters_added_since_keeps_its_results(former, missing, fitted):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 12))
    y = x[:, 0] - x[:, 3] + rng.normal(0, 0.1, 30)
    expected = clone(former).fit(x, y).predict(x)
    state = (clone(former).fit(x, y) if fitted else clone(former)).__getstate__()
    model = type(former).__new__(type(former))
    model.__setstate__({name: value for name, value in state.items() if name not in missing})
    assert repr(model)
    np.testing.assert_array_equal(clone(model).fit(x, y).predict(x), expected)


def test_lwpls_accepts_its_former_default_with_nearest_rows():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 12))
    expected = roles.LWPLS(mode="knn", n_neighbors=15).fit(x, x[:, 0]).predict(x)
    model = roles.LWPLS(mode="knn", n_neighbors=15, lambda_in_similarity=0).fit(x, x[:, 0])
    np.testing.assert_array_equal(model.predict(x), expected)
    with pytest.raises(N4MError, match="inactive"):
        roles.LWPLS(mode="knn", n_neighbors=15, lambda_in_similarity=0.5).fit(x, x[:, 0])


@pytest.mark.parametrize("row", [0, 7])
@pytest.mark.parametrize(
    ("name", "params", "missing"),
    [
        ("BaselineCenter", {}, "X"),
        ("Normalize", {}, "X"),
        ("CorrelationWeightedSNV", {}, "X"),
        ("PiecewiseMSC", {}, "X"),
        ("LocalizedMSC", {}, "X"),
        ("CorrelationOptimizedWarping", {"interval_size": 4, "max_shift": 1}, "X"),
        ("CrossCorrelationAlignment", {}, "X"),
        ("DynamicTimeWarpingAlignment", {}, "X"),
        ("IcoshiftAlignment", {}, "X"),
        ("LocalCentering", {}, "X"),
        ("LocalCentering", {}, "X_target"),
        ("OSC", {}, "X"),
        ("OSC", {}, "y"),
        ("EPO", {}, "X"),
        ("EPO", {}, "y"),
        ("CorrelationFilter", {"top_k": 3}, "X"),
        ("CorrelationFilter", {"top_k": 3}, "y"),
        ("HighLeverageFilter", {}, "X"),
        ("Composite", {}, "X"),
        ("XOutlierFilter", {"method": "lof"}, "X"),
        ("LocalMixup", {}, "X"),
        ("KennardStone", {}, "X"),
        ("KMeans", {}, "X"),
        ("SPlitSplitter", {}, "X"),
        ("SPXY", {}, "X"),
        ("SPXY", {}, "y"),
        ("SPXYFold", {"y_metric": "hamming"}, "y"),
        ("SPXYGroupFold", {}, "y"),
        ("KBinsStratified", {"strategy": "quantile"}, "y"),
        ("BinnedStratifiedGroupKFold", {}, "y"),
        ("SystematicCircular", {}, "y"),
    ],
)
def test_a_fit_without_use_for_a_missing_value_refuses_it(data, name, params, missing, row):
    X, y, _, X_target, _ = data
    values = {"X": X.copy(), "y": y.copy(), "X_target": X_target.copy()}
    values[missing][row if missing == "y" else (row, 4)] = np.nan
    method = getattr(roles, name)(**params)
    pattern = ("target_domain" if missing == "X_target" else missing) + rf" contains NaN or Inf at row {row} col {0 if missing == 'y' else 4}"
    with pytest.raises(N4MError, match=pattern):
        if hasattr(method, "split"):
            groups = {"groups": np.arange(len(y)) // 2} if "Group" in name else {}
            uses_y = name not in ("KennardStone", "KMeans", "SPlitSplitter")
            list(method.split(values["X"], values["y"] if uses_y else None, **groups))
        elif hasattr(method, "augment"):
            method.augment(values["X"], values["y"])
        else:
            target = {"X_target": values["X_target"]} if name == "LocalCentering" else {}
            method.fit(values["X"], values["y"], **target)


def test_range_discretizer_refuses_a_missing_value(data):
    X = data[0].copy()
    model = roles.RangeDiscretizer(edges=[0.0, 1.0]).fit(X)
    X[0, 0] = np.inf
    assert model.transform(X)[0, 0] == 2
    X[3, 5] = np.nan
    with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
        model.transform(X)


def test_a_missing_value_that_the_method_does_not_use_is_accepted(data):
    X, y, X_new, _, _ = data
    X_nan, y_nan = X.copy(), y.copy()
    X_nan[0, 4] = y_nan[0] = np.nan
    reference = X.mean(axis=0)
    for method in (
        roles.IcoshiftAlignment(reference=reference),
        roles.LocalizedMSC(reference=reference),
        roles.BaselineCenter(),
    ):
        # y is optional for these transformers and they do not read it.
        x = X if isinstance(method, roles.BaselineCenter) else X_nan
        np.testing.assert_array_equal(
            method.fit(x, y_nan).transform(X_new), method.fit(X, y).transform(X_new)
        )
    assert roles.SimpleScale().fit(X_nan) and roles.Normalize(feature_min=0.0).fit(X_nan)
    external = {"external_parameter": np.linspace(0, 1, len(y))}
    np.testing.assert_array_equal(
        roles.EPO().fit(X, y_nan, **external).transform(X_new),
        roles.EPO().fit(X, y, **external).transform(X_new),
    )
    for splitter, a, b in (
        (roles.SPXYFold(y_metric="x_only"), (X, y_nan), (X, y)),
        (roles.SystematicCircular(seed=1), (X_nan, y), (X, y)),
    ):
        for got, expected in zip(splitter.split(*a), splitter.split(*b), strict=True):
            np.testing.assert_array_equal(got[1], expected[1])
    assert roles.Composite(with_leverage=False).fit(X_nan).get_mask(X).all()


@pytest.mark.parametrize(
    "scaler",
    [roles.StandardScale(), roles.SimpleScale(), roles.Normalize(), roles.BaselineCenter()],
)
def test_column_scalers_give_their_input_back(scaler):
    # The last column is constant: it comes back to its constant.
    X = np.array([[1.0, 200.0, 5.0], [2.0, 400.0, 5.0], [4.0, 100.0, 5.0], [3.0, 50.0, 5.0]])
    scaler.fit(X)
    for fitted in (scaler, pickle.loads(pickle.dumps(scaler))):
        back = fitted.inverse_transform(fitted.transform(X))
        np.testing.assert_allclose(back, X, rtol=1e-13)


def test_only_the_column_scalers_have_an_inverse():
    assert not hasattr(roles.SNV(), "inverse_transform")
    assert not hasattr(roles.LogTransform(), "inverse_transform")


def test_output_columns_before_a_fit():
    assert roles.SNV().output_columns(80) == ("exact", 80)
    assert roles.CropTransformer(start=2, end=12).output_columns(80) == ("exact", 10)
    assert roles.PLSRegression(n_components=5).output_columns(80) == ("exact", 5)
    assert roles.VarianceFilter(threshold=0.1).output_columns(80) == ("at_most", 80)
    assert roles.Ridge().output_columns(80) == ("unknown", None)
    assert roles.GaussianNoise().output_columns(80) == ("exact", 80)
    with pytest.raises(N4MError, match="n_components upper bound is 20; got 50"):
        roles.PLSRegression(n_components=50).output_columns(20)
