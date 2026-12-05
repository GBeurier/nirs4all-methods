"""The spline reference of the augmentation harness can run, and be attested, inside ``nirs4all.run``."""

from importlib import metadata

import numpy as np
import pytest

from benchmarks.cross_binding import reference_identity_worker as worker
from benchmarks.cross_binding.reference_identity_proof import (
    ATTESTATION,
    ATTESTATION_SCHEMA,
)
from benchmarks.cross_binding.sdk_execution_attestation import attesting

augmentation = pytest.importorskip("benchmarks.cross_binding.run_augmentation_qualification")
spectral = pytest.importorskip("benchmarks.cross_binding.spectral_live_evidence")

SPLINE = "scipy.interpolate.UnivariateSpline"
LABEL = "scipy_reference.SplineSmoothing"
PINNED = all(metadata.version(name) == expected for name, expected in spectral.SPLINE_REFERENCE_PACKAGES.items())
pinned_only = pytest.mark.skipif(not PINNED, reason="needs the NumPy 1.26.4 / SciPy 1.11.4 reference interpreter")


def test_the_attested_labels_are_the_labels_and_callables_of_the_proof_claim():
    assert augmentation.ATTESTED_REFERENCES == {LABEL: (SPLINE,)}
    claim = worker.CLAIMS[SPLINE]
    assert claim["labels"] == (LABEL,) and claim["trace"] == (SPLINE,)


@pytest.mark.skipif(PINNED, reason="this interpreter holds the pinned versions")
def test_an_in_process_spline_is_refused_outside_the_pinned_environment():
    with pytest.raises(RuntimeError, match="NumPy 1.26.4 and SciPy 1.11.4"):
        augmentation.spline_reference_in_process(np.ones((2, 5)))


def test_the_reference_estimator_stays_on_the_child_process_oracle_unless_the_label_is_attested():
    assert augmentation.SharedReference("m", "v", {}).in_process is False


@pinned_only
def test_the_in_process_spline_is_the_oracles_value_to_the_last_bit():
    x = np.random.default_rng(20261205).normal(size=(7, 31))
    values, _ = spectral.spline_reference(x)
    assert np.array_equal(augmentation.spline_reference_in_process(x), values)


@pinned_only
def test_a_real_sdk_run_attests_the_spline_call_per_calibration_row_and_returns_the_same_bits():
    pytest.importorskip("nirs4all")
    witness = next(item for item in augmentation.shared_witnesses([spectral.SPLINE_SMOOTHING])
                   if item.scenario.startswith("pls-reflectance-wide"))
    recipe = next(item["recipe"] for item in witness.alternatives if item["role"] == "reference")
    rows = len(witness.inputs["fit"]["x"])

    plain, plain_route, _ = augmentation.sdk_augmentation(witness.scenario, witness.inputs, recipe)
    with attesting(augmentation.ATTESTED_REFERENCES):
        attested, route, elapsed = augmentation.sdk_augmentation(witness.scenario, witness.inputs, recipe)
        runtime = augmentation.sdk_run_runtime({"python": "x"}, route, elapsed)
    unattested = augmentation.sdk_run_runtime({"python": "x"}, plain_route, 1.0)

    assert attested["values"] == plain["values"] and attested["origin_ids"] == plain["origin_ids"]   # not a bit changed
    assert ATTESTATION not in unattested
    block = runtime[ATTESTATION]
    assert block["schema"] == ATTESTATION_SCHEMA and block["callables"] == {SPLINE: rows}
    assert block["packages"]["scipy"]["version"] == "1.11.4" and block["packages"]["numpy"]["version"] == "1.26.4"
    assert block["packages"]["scipy"]["record_verified"] and block["packages"]["numpy"]["record_verified"]
    assert isinstance(block["warnings"], dict)
