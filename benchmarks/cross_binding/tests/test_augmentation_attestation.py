"""The spline reference of the augmentation harness can run, and be attested, inside ``nirs4all.run``."""


import numpy as np
import pytest

from benchmarks.cross_binding import reference_identity_worker as worker

augmentation = pytest.importorskip("benchmarks.cross_binding.run_augmentation_qualification")
spectral = pytest.importorskip("benchmarks.cross_binding.spectral_live_evidence")

SPLINE = "scipy.interpolate.UnivariateSpline"
LABEL = "scipy_reference.SplineSmoothing"


def test_the_attested_labels_are_the_labels_and_callables_of_the_proof_claim():
    assert augmentation.ATTESTED_REFERENCES == {LABEL: (SPLINE,)}
    claim = worker.CLAIMS[SPLINE]
    assert claim["labels"] == (LABEL,) and claim["trace"] == (SPLINE,)


def test_an_in_process_spline_is_refused_outside_the_pinned_environment(monkeypatch):
    monkeypatch.setattr(augmentation, "version", lambda name: "0")
    with pytest.raises(RuntimeError, match="NumPy 1.26.4 and SciPy 1.11.4"):
        augmentation.spline_reference_in_process(np.ones((2, 5)))


def test_the_reference_estimator_stays_on_the_child_process_oracle_unless_the_label_is_attested():
    assert augmentation.SharedReference("m", "v", {}).in_process is False


def test_the_in_process_spline_is_the_oracles_value_to_the_last_bit():
    x = np.random.default_rng(20261205).normal(size=(7, 31))
    values, _ = spectral.spline_reference(x)
    assert np.array_equal(augmentation.spline_reference_in_process(x), values)
