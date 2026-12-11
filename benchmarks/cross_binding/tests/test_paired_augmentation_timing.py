# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify the invariants that permit an augmentation speed ratio."""

import numpy as np
import pytest

from benchmarks.cross_binding.paired_operator_timing import (
    AUGMENTATION_PROTOCOL,
    ORDER,
    augmentation_cli_spread,
    paired_trials,
)


def test_paired_trials_warm_and_alternate_both_arms():
    order = []

    def call(arm):
        order.append(arm)
        return "observed result", 1.0

    trials = paired_trials(
        {
            "native": lambda: call("native"),
            "reference": lambda: call("reference"),
        },
        3,
    )
    assert order == ["native", "reference", "reference", "native"] * 3
    assert list(map(len, trials.values())) == [6, 6]


def test_cli_receipt_checks_the_samples_used_to_compute_each_median():
    pair = {
        "protocol": AUGMENTATION_PROTOCOL,
        "order": ORDER,
        "calls_per_sample": 20,
        "cpu_affinity": [0],
        "native_threads": 1,
        "native_call": "n4m_procedure_run",
        "native_version": "test-version",
        "reference_call": "numpy_reference.LinearDrift",
        "reference_runtime": {"numpy": "test-version"},
        "native_executable_sha256": "a" * 64,
        "native_library_sha256": "b" * 64,
        "native_revision": "c" * 40,
        "samples": 3,
        "native_ms": 3.0,
        "reference_ms": 6.0,
        "clock_samples": {
            "native": {"warmup_ms": [7.0] * 3, "samples_ms": [2.0, 3.0, 4.0]},
            "reference": {"warmup_ms": [14.0] * 3, "samples_ms": [4.0, 6.0, 8.0]},
        },
    }
    assert augmentation_cli_spread(pair) == {"native": 1.0, "reference": 2.0}
    with pytest.raises(ValueError, match="median disagrees"):
        augmentation_cli_spread({**pair, "native_ms": 4.0})
    with pytest.raises(ValueError, match="no verified matched operation protocol"):
        augmentation_cli_spread({**pair, "protocol": "legacy"})


def test_shared_reference_never_builds_the_unrelated_mixup_distance_matrix(monkeypatch):
    scipy_distance = pytest.importorskip("scipy.spatial.distance")
    pytest.importorskip("nirs4all")
    pytest.importorskip("n4m")
    from benchmarks.cross_binding.run_augmentation_qualification import (
        SharedReference,
        shared_witnesses,
    )

    def unexpected(*args, **kwargs):
        pytest.fail("A single-parent augmentation attempted to compute Mixup neighbors")

    method = "augmentation.scattering.dead_band"
    witness = next(shared_witnesses([method]))
    x = np.asarray(witness.inputs["fit"]["x"], dtype=np.float64)
    parameters = witness.alternatives[0]["recipe"]["pipeline"][1]["params"]
    reference = SharedReference(method, "batch", parameters)
    monkeypatch.setattr(scipy_distance, "cdist", unexpected)
    selected = reference.prepare(x)
    np.testing.assert_array_equal(reference.compute(selected), reference.transform(x))
