# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Operator clock boundaries and receipt merging of the paired CLI timings."""

import pytest

from benchmarks.cross_binding.diagnostic_operator_clock import OperatorClock
from benchmarks.cross_binding.remeasure_cli_pairs import SCHEMA, merge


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
