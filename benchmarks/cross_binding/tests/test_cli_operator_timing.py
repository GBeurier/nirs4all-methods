# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Operator clock boundaries and receipt merging of the paired CLI timings."""

import pytest

from benchmarks.cross_binding.diagnostic_operator_clock import OperatorClock
from benchmarks.cross_binding.remeasure_cli_pairs import (
    SCHEMA,
    digest,
    merge,
    timing_pair,
    typed_run,
)


def test_clock_keeps_only_the_requested_case_and_outermost_calls():
    clock = OperatorClock()
    inner = clock.wrap(lambda value: value + 1)
    outer = clock.wrap(lambda value: inner(value) * 2)
    start = clock.wrap(lambda value: value, starts_case=True)

    start(0)
    outer(1)  # an earlier generator scenario
    start(0)
    assert outer(2) == 6
    assert clock.calls == 2  # the case start and one outer call, not the nested one


def _receipt(library, pairs):
    return {
        "schema": SCHEMA,
        "campaign_sha256": "c" * 64,
        "native_revision": "r",
        "native_library_sha256": library,
        "methods": {"m": pairs},
    }


def _pair(fixture, native_ms):
    return {
        "fixture": fixture,
        "fixture_sha256": "f",
        "native": "cli-native",
        "reference": "cli-reference",
        "native_ms": native_ms,
    }


def test_merge_keeps_existing_pairs_and_binds_other_libraries():
    existing = _receipt("a" * 64, [_pair("one", 1.0)])
    added = _receipt("b" * 64, [_pair("one", 9.0), _pair("two", 2.0)])
    merged = merge(existing, added)["methods"]["m"]
    assert [pair["native_ms"] for pair in merged] == [1.0, 2.0]
    assert "native_library_sha256" not in merged[0]
    assert merged[1]["native_library_sha256"] == "b" * 64
    with pytest.raises(ValueError):
        merge(existing, {**added, "campaign_sha256": "d" * 64})


def test_typed_cli_timing_requires_a_reference_that_runs():
    with pytest.raises(ValueError, match="precomputed signal type and confidence"):
        typed_run((None, {"method": "utilities.signal_type_detector"}), {})


def test_timed_binding_can_reproduce_its_own_qualified_output():
    anchor, binding, reference = ({"values": [x]} for x in (1, 1 + 1e-15, 1.0))
    scope = {
        "scenario": "ridge-predictor",
        "fixture_sha256": "f",
        "runs": [
            {"id": "cpp", "mode": "cli", "role": "native", "output_sha256": digest(anchor)},
            {"id": "python", "mode": "cli", "role": "binding", "language": "Python", "output_sha256": digest(binding)},
            {"id": "ref", "mode": "cli", "role": "reference", "output_sha256": digest(reference)},
        ],
        "comparisons": [{"mode": "cli", "left": "python", "right": "cpp", "status": "pass"}],
    }
    trials = {"native": [(binding, 1.0)] * 4, "reference": [(reference, 2.0)] * 4}
    pair = timing_pair(scope, trials, binding_language="Python")
    assert pair["native_output"] == digest(anchor)
    assert pair["native_observed_output"] == digest(binding)
    assert pair["native_binding"] == "python"

    scope["comparisons"][0]["status"] = "fail"
    with pytest.raises(ValueError, match="no passing native parity comparison"):
        timing_pair(scope, trials, binding_language="Python")
