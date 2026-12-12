"""The recorder attests which callables the SDK run called, at which versions, and changes nothing else."""

import warnings
from importlib import metadata

import numpy as np
import pytest

from benchmarks.cross_binding.reference_identity_proof import (
    ATTESTATION,
    ATTESTATION_SCHEMA,
)
from benchmarks.cross_binding.sdk_execution_attestation import (
    attestation_for,
    attesting,
    canonical_declarations,
    is_declared,
    observe_sdk_run,
)

try:
    from nirs4all.pipeline.dagml.rt import RtError as _DagMlShapeRefusal
except ImportError:  # the SDK is optional for the recorder-only tests
    _DagMlShapeRefusal = Exception

# Real SDK transform runs execute through the strict DAG-ML engine, which does not yet lower the registered
# qualification observer controller. The owner gap is tracked in the DAG-ML lane receipt; this marker turns into a
# failure as soon as the SDK supports the recipe, so the tests are restored then.
DAG_ML_OBSERVER_GAP = pytest.mark.xfail(
    raises=_DagMlShapeRefusal, strict=True,
    reason="nirs4all SDK DAG-ML bridge refuses the qualification_capture_spectra observer step (unsupported_shape)",
)

LABEL = "numpy.diff"
RECIPE = {"pipeline": [{"id": "transform", "operator": LABEL, "params": {}}, {"id": "observer"}]}


def test_the_declared_callable_is_counted_wherever_it_is_called_and_everything_is_restored():
    original = np.diff
    table = {"captured before the run": np.diff, "other": np.sum}
    values = np.arange(6.0)
    with attesting({LABEL: ("numpy.diff",)}), observe_sdk_run(RECIPE, (table,)) as observed:
        assert table["captured before the run"] is not original and table["other"] is np.sum
        table["captured before the run"](values)        # a function object the harness captured before the run
        np.diff(values)                                  # a later module-attribute lookup
        assert np.array_equal(table["captured before the run"](values), original(values))   # the value is unchanged
    assert np.diff is original and table["captured before the run"] is original

    attestation = observed.attestation
    assert attestation["schema"] == ATTESTATION_SCHEMA and attestation["callables"] == {"numpy.diff": 3}
    record = attestation["packages"]["numpy"]
    assert record["version"] == metadata.version("numpy") and record["record_verified"] is True
    assert record["file_sha256"] and "file" not in record                       # no machine path is stored


def test_the_attestation_belongs_to_the_route_of_the_run_that_made_it():
    route, other = {"code": "nirs4all.explicit_legacy_engine"}, {"code": "nirs4all.explicit_legacy_engine"}
    with attesting({LABEL: ("numpy.diff",)}), observe_sdk_run(RECIPE) as observed:
        np.diff(np.arange(4.0))
    observed.attach(route)
    assert attestation_for(route)[ATTESTATION]["callables"] == {"numpy.diff": 1}
    assert attestation_for(other) == {} and attestation_for({}) == {}


def test_a_run_whose_operator_is_not_declared_records_nothing():
    with attesting({"another.label": ("numpy.diff",)}), observe_sdk_run(RECIPE) as observed:
        np.diff(np.arange(4.0))
    route = {}
    observed.attach(route)
    assert observed.attestation is None and attestation_for(route) == {}
    with observe_sdk_run(RECIPE) as outside:                    # outside ``attesting`` nothing is declared at all
        pass
    assert outside.attestation is None


def test_a_declared_callable_that_was_never_called_is_absent_so_the_proof_refuses_it():
    with attesting({LABEL: ("numpy.diff", "numpy.gradient")}), observe_sdk_run(RECIPE) as observed:
        np.diff(np.arange(4.0))
    assert observed.attestation["callables"] == {"numpy.diff": 1}


def test_a_failed_run_leaves_no_attestation_and_restores_the_callable():
    original = np.diff
    with pytest.raises(RuntimeError), attesting({LABEL: ("numpy.diff",)}), observe_sdk_run(RECIPE) as observed:
        raise RuntimeError("the SDK run failed")
    assert np.diff is original and observed.attestation is None


AUGMENTER_RECIPE = {"pipeline": [{"id": "sample-control", "operator": "sample_augmentation"},
                                 {"id": "augmenter", "operator": LABEL, "params": {"seed": 1}},
                                 {"id": "observer"}]}


def test_the_augmenter_of_a_generated_batch_is_attested_like_a_transform():
    assert not is_declared(LABEL)
    with attesting({LABEL: ("numpy.diff",)}):
        assert is_declared(LABEL) and not is_declared("another.label")
        with observe_sdk_run(AUGMENTER_RECIPE) as observed:
            np.diff(np.arange(5.0))
            np.diff(np.arange(5.0))
    assert not is_declared(LABEL)
    assert observed.attestation["callables"] == {"numpy.diff": 2}


def test_the_warnings_a_callable_raises_are_recorded_with_their_counts_and_raised_again_unchanged():
    values = np.array([1.0, 0.0, 2.0])                       # log(0): NumPy raises a RuntimeWarning on every call
    with warnings.catch_warnings(record=True) as plain:
        warnings.simplefilter("always")
        reference = np.log(values)
    text = f"RuntimeWarning: {' '.join(str(plain[0].message).split())}"
    with warnings.catch_warnings(record=True) as outside:
        warnings.simplefilter("always")
        with attesting({"numpy.log": ("numpy.log",)}), observe_sdk_run(
                {"pipeline": [{"id": "augmenter", "operator": "numpy.log"}]}) as observed:
            recorded = [np.log(values) for _ in range(3)]

    assert len(plain) == 1 and all(np.array_equal(row, reference) for row in recorded)      # not a bit changed
    assert observed.attestation["callables"] == {"numpy.log": 3}
    assert observed.attestation["warnings"] == {text: 3}
    # A caller that records warnings still sees every one of them, with the same category and message.
    assert [(item.category, str(item.message)) for item in outside] == [(RuntimeWarning, str(plain[0].message))] * 3
    assert not hasattr(np.log, "__wrapped__")                                      # the original is restored


def test_an_attested_run_without_warnings_records_an_empty_warning_table():
    with attesting({LABEL: ("numpy.diff",)}), observe_sdk_run(RECIPE) as observed:
        np.diff(np.arange(4.0))
    assert observed.attestation["warnings"] == {}


def _inputs(rng, n, tag):
    return {"sample_ids": [f"{tag}-{i}" for i in range(n)], "x": rng.normal(size=(n, 12)).astype(np.float32).tolist(),
            "x_dtype": "float32", "axis": (4100.0 + np.arange(12)).tolist(), "axis_unit": "cm-1"}


@DAG_ML_OBSERVER_GAP
def test_a_real_sdk_run_attests_its_callable_and_returns_the_same_bits(tmp_path):
    """Through ``nirs4all.run``: the savgol function the harness captured at import is the one counted."""
    pytest.importorskip("nirs4all")
    from benchmarks.cross_binding import run_transform_qualification as recorder

    rng = np.random.default_rng(20261207)
    inputs = {"fit": _inputs(rng, 6, "fit"), "evaluate": _inputs(rng, 4, "evaluate")}
    params = {"window_length": 5, "polyorder": 2, "deriv": 1, "delta": 1.3, "mode": "nearest", "cval": -0.25}
    label = "scipy.signal.savgol_filter"
    recipe = {"language": "Python", "engine": "dag-ml", "compute_dtype": "float64", "pipeline": [
        {"id": "transform", "operator": label, "params": params}, {"id": "observer", "operator": recorder.CAPTURE}]}

    plain, route_plain, _ = recorder.sdk_transform("attestation", inputs, recipe)
    with attesting({label: (label,)}):
        attested, route, elapsed = recorder.sdk_transform("attestation", inputs, recipe)
        runtime = recorder.sdk_run_runtime({"python": "x"}, route, elapsed)
    unattested_runtime = recorder.sdk_run_runtime({"python": "x"}, route_plain, 1.0)

    assert attested["values"] == plain["values"] and attested["shape"] == plain["shape"]    # not a bit changed
    assert ATTESTATION not in unattested_runtime
    block = runtime[ATTESTATION]
    assert block["callables"][label] >= 1 and set(block["callables"]) == {label}
    assert block["packages"]["scipy"]["version"] == metadata.version("scipy")
    assert block["packages"]["scipy"]["record_verified"] and block["packages"]["numpy"]["record_verified"]
    assert recorder.REFERENCE_FUNCTIONS[label] is recorder.savgol_filter                    # the table is restored


def test_a_method_is_counted_on_its_class_and_an_inherited_one_is_restored_without_a_shadow():
    from sklearn.preprocessing import KBinsDiscretizer, Normalizer

    fit, transform = vars(KBinsDiscretizer)["fit"], vars(KBinsDiscretizer)["transform"]
    assert "get_feature_names_out" in vars(KBinsDiscretizer) and "fit_transform" not in vars(KBinsDiscretizer)
    declared = ("sklearn.preprocessing.KBinsDiscretizer.fit", "sklearn.preprocessing.KBinsDiscretizer.transform",
                "sklearn.preprocessing.KBinsDiscretizer.fit_transform")
    values = np.random.default_rng(3).normal(size=(30, 4))
    with attesting({LABEL: declared}), observe_sdk_run(RECIPE) as observed:
        assert vars(KBinsDiscretizer)["fit"] is not fit
        counted = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform").fit(values).transform(values)
        KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform").fit_transform(values)
    assert vars(KBinsDiscretizer)["fit"] is fit and vars(KBinsDiscretizer)["transform"] is transform
    assert "fit_transform" not in vars(KBinsDiscretizer)                       # the inherited method leaves no shadow
    assert np.array_equal(counted, KBinsDiscretizer(n_bins=3, encode="ordinal", strategy="uniform").fit(values).transform(values))
    # fit_transform of the inherited TransformerMixin calls the class's own fit and transform again
    assert observed.attestation["callables"] == {declared[0]: 2, declared[1]: 2, declared[2]: 1}
    assert vars(Normalizer)["transform"] is Normalizer.transform


def test_the_declarations_are_the_python_claims_of_the_identity_proof_and_nothing_else():
    from benchmarks.cross_binding.reference_identity_worker import CLAIMS

    declared = canonical_declarations()
    assert declared["scipy.signal.savgol_filter"] == ("scipy.signal.savgol_filter",)
    assert declared["numpy.gradient"] == ("numpy.gradient",) and declared["numpy.diff"] == ("numpy.diff",)
    assert declared["sklearn.preprocessing.Normalizer"] == ("sklearn.preprocessing.normalize",)
    assert declared["astropy.units dimensionless to percent"] == ("astropy.units.Quantity.to_value",)
    assert declared["astropy.units dex to dimensionless"] == ("astropy.units.function.core.FunctionQuantity.to_value",)
    assert declared[MINMAX] == ("sklearn.preprocessing.MinMaxScaler.fit", "sklearn.preprocessing.MinMaxScaler.transform")
    labels = {label for claim in CLAIMS.values() if claim["language"] == "Python" for label in claim["labels"]}
    assert set(declared) == labels
    assert not {"Kubelka\u2013Munk equation (NumPy)", "Inverse Kubelka\u2013Munk equation (NumPy)"} & set(declared)   # R claims
    assert "scipy.signal.correlate" not in declared                                                                  # no claim


def test_only_the_selected_methods_are_recorded():
    from benchmarks.cross_binding import run_transform_qualification as recorder

    profiles = [recorder.TransformProfile(method, "r", {}, "b", {}, {}) for method in ("a", "b", "c")]
    assert recorder.selected_profiles(profiles) == profiles
    with recorder.selecting(["b", "c"]):
        assert [profile.method for profile in recorder.selected_profiles(profiles)] == ["b", "c"]
        with recorder.selecting(None):
            assert recorder.selected_profiles(profiles) == profiles
        assert [profile.method for profile in recorder.selected_profiles(profiles)] == ["b", "c"]
    assert recorder.selected_profiles(profiles) == profiles


def _real_run(recorder, label, params, rng):
    inputs = {"fit": _inputs(rng, 20, "fit"), "evaluate": _inputs(rng, 5, "evaluate")}
    recipe = {"language": "Python", "engine": "dag-ml", "compute_dtype": "float64", "pipeline": [
        {"id": "transform", "operator": label, "params": params}, {"id": "observer", "operator": recorder.CAPTURE}]}
    plain, _, _ = recorder.sdk_transform("attestation", inputs, recipe)
    with attesting(canonical_declarations()):
        attested, route, elapsed = recorder.sdk_transform("attestation", inputs, recipe)
        runtime = recorder.sdk_run_runtime({"python": "x"}, route, elapsed)
    assert attested["values"] == plain["values"]                                           # not a bit changed
    return runtime.get(ATTESTATION)


@DAG_ML_OBSERVER_GAP
def test_real_sdk_runs_attest_class_and_function_callables_of_the_claim_table():
    pytest.importorskip("nirs4all")
    from benchmarks.cross_binding import run_transform_qualification as recorder

    rng = np.random.default_rng(20261208)
    binned = _real_run(recorder, "sklearn.preprocessing.KBinsDiscretizer",
                       {"encode": "ordinal", "subsample": None, "n_bins": 4, "strategy": "uniform"}, rng)
    assert set(binned["callables"]) == {"sklearn.preprocessing.KBinsDiscretizer.fit",
                                        "sklearn.preprocessing.KBinsDiscretizer.transform"}
    assert binned["packages"]["scikit-learn"]["record_verified"] and binned["packages"]["numpy"]["record_verified"]
    normalized = _real_run(recorder, "sklearn.preprocessing.Normalizer", {"norm": "l2"}, rng)
    assert set(normalized["callables"]) == {"sklearn.preprocessing.normalize"}
    gradient = _real_run(recorder, "numpy.gradient", {"order": 2, "delta": 1.5, "edge_order": 2}, rng)
    assert gradient["callables"]["numpy.gradient"] == 2                                  # the second derivative calls it twice


MINMAX = "sklearn.preprocessing.MinMaxScaler (white and dark reference rows)"
FRACTIONS = np.linspace(0.05, 0.95, 12)


def _fractions(rng, n, tag):
    block = _inputs(rng, n, tag)
    block["x"] = (0.05 + 0.9 * rng.random(size=(n, 12))).astype(np.float32).tolist()
    return block


def _claim_run(recorder, label, params, rng):
    """A real nirs4all.run of a claimed reference node: its attestation and the claim's own call on the same block."""
    inputs = {"fit": _fractions(rng, 20, "fit"), "evaluate": _fractions(rng, 5, "evaluate")}
    recipe = {"language": "Python", "engine": "dag-ml", "compute_dtype": "float64", "pipeline": [
        {"id": "transform", "operator": label, "params": params}, {"id": "observer", "operator": recorder.CAPTURE}]}
    with attesting(canonical_declarations()):
        output, route, elapsed = recorder.sdk_transform("attestation", inputs, recipe)
        runtime = recorder.sdk_run_runtime({"python": "x"}, route, elapsed)
    return output, runtime[ATTESTATION], np.asarray(inputs["evaluate"]["x"], dtype=np.float32).astype(np.float64)


CLAIMED_NODES = {
    "astropy.units dimensionless to percent": ("astropy.units dimensionless to percent", {"multiplier": 100}),
    "astropy.units percent to dimensionless": ("astropy.units percent to dimensionless", {"multiplier": 0.01}),
    "astropy.units dimensionless to dex": ("astropy.units dimensionless to dex", {"is_percent": False}),
    "astropy.units dimensionless to dex (epsilon floor)": (
        "astropy.units dimensionless to dex (epsilon floor)", {"is_percent": False, "epsilon": 0.15},
    ),
    "astropy.units dex to dimensionless": ("astropy.units dex to dimensionless", {"is_percent": True}),
    MINMAX: ("sklearn.preprocessing.MinMaxScaler", {"white_reference": FRACTIONS.tolist(), "as_percent": False,
                                                     "dark_reference": (0.5 * FRACTIONS[::-1] / 10).tolist()}),
}


@DAG_ML_OBSERVER_GAP
@pytest.mark.parametrize("label", sorted(CLAIMED_NODES))
def test_a_claimed_reference_node_runs_the_claims_own_callable_inside_the_sdk_run(label):
    """The node is the third-party callable: the SDK run calls it, and its value is the claim's call on the same block."""
    pytest.importorskip("nirs4all")
    pytest.importorskip("astropy")
    from benchmarks.cross_binding import run_transform_qualification as recorder
    from benchmarks.cross_binding.reference_identity_worker import CLAIMS

    symbol, params = CLAIMED_NODES[label]
    claim = CLAIMS[symbol]
    assert claim["labels"] == (label,) and label in recorder.REFERENCE_FUNCTIONS
    output, attestation, block = _claim_run(recorder, label, params, np.random.default_rng(20261209))
    assert set(attestation["callables"]) == set(claim["trace"]) and all(count >= 1 for count in attestation["callables"].values())
    for dist in claim["dists"]:
        assert attestation["packages"][dist]["record_verified"] and attestation["packages"][dist]["version"] == metadata.version(dist)
    assert attestation["warnings"] == {}
    expected = claim["call"](None, block, params)
    # The callable computes in binary64 on the stored binary32 block; the SDK dataset stores the result as binary32.
    assert expected.dtype == np.float64 and output["dtype"] == "float32"
    assert np.array_equal(np.asarray(output["values"]), expected.astype(np.float32))       # not a bit different from the claim


def test_the_harness_keeps_no_equation_of_its_own_for_the_claimed_callables():
    """The nodes delegate to the claim table: the harness holds no second implementation of their science."""
    from benchmarks.cross_binding import run_transform_qualification as recorder
    from benchmarks.cross_binding.reference_identity_worker import CLAIMS

    labels = {"astropy.units dimensionless to percent", "astropy.units percent to dimensionless",
              "astropy.units dimensionless to dex", "astropy.units dimensionless to dex (epsilon floor)",
              "astropy.units dex to dimensionless", MINMAX}
    assert labels == set(recorder.CLAIMED_REFERENCES) <= set(recorder.REFERENCE_FUNCTIONS)
    assert labels == {label for symbol, claim in CLAIMS.items() if claim["language"] == "Python"
                      and claim["trace"][0].split(".")[0] in {"astropy"} | {"sklearn"} for label in claim["labels"]
                      if label in labels}
    assert not {"numpy.multiply", "numpy.log10", "numpy.power", "White/dark reflectance equation (NumPy)"} & set(
        recorder.REFERENCE_FUNCTIONS)


@pytest.mark.parametrize("percent", [False, True])
@pytest.mark.parametrize("epsilon", [1e-10, 0.15, 0.4])
def test_the_absorbance_adapter_floors_fractional_transmittance_before_stock_dex(percent, epsilon):
    pytest.importorskip("astropy")
    from benchmarks.cross_binding.reference_identity_worker import ASTROPY_FLOORED_ABSORBANCE, ASTROPY_RAW_ABSORBANCE, CLAIMS

    values = np.array([[epsilon / 2, epsilon, 0.5]])
    encoded = values * 100 if percent else values
    options = {"is_percent": percent, "epsilon": epsilon}
    adjusted = CLAIMS[ASTROPY_FLOORED_ABSORBANCE]["call"](None, encoded, options)
    raw = CLAIMS[ASTROPY_RAW_ABSORBANCE]["call"](None, encoded, {"is_percent": percent})
    np.testing.assert_allclose(adjusted, -np.log10([[epsilon, epsilon, 0.5]]), rtol=0, atol=1e-15)
    np.testing.assert_allclose(raw, -np.log10(values), rtol=0, atol=1e-15)
    assert raw[0, 0] > adjusted[0, 0]
