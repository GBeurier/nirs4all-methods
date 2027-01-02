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


MINMAX = "sklearn.preprocessing.MinMaxScaler (white and dark reference rows)"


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
