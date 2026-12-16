# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify publication rejects timing samples for another fixture or recipe."""

import gzip
import json
from hashlib import sha256

import pytest

from benchmarks.cross_binding.category_timing_receipts import SCHEMA, load_reviews
from benchmarks.cross_binding.paired_operator_timing import ORDER


def _clock(arms):
    return {
        "scope": "Prepared fit and held-out mask",
        "samples": 3,
        **{f"{arm}_ms": 2.0 for arm in arms},
        "clock_samples": {
            arm: {"warmup_ms": [7.0] * 3, "samples_ms": [1.0, 2.0, 3.0]} for arm in arms
        },
    }


@pytest.fixture
def review(tmp_path):
    key = {"method": "filters.example", "fixture": "example", "fixture_sha256": "a" * 64}
    runs = [
        {"id": "native", "mode": "cli", "role": "native", "output_sha256": "left"},
        {"id": "reference", "mode": "cli", "role": "reference", "output_sha256": "right"},
        {"id": "sdk-binding", "mode": "sdk", "role": "binding", "output_sha256": "x",
         "recipe_sha256": "first", "language": "Python", "entry_point": "nirs4all.run"},
        {"id": "sdk-reference", "mode": "sdk", "role": "reference", "output_sha256": "y",
         "recipe_sha256": "second", "language": "Python", "entry_point": "nirs4all.run"},
    ]
    campaign = gzip.compress(json.dumps({"scopes": [{
        "method": key["method"], "scenario": key["fixture"], "fixture_sha256": key["fixture_sha256"], "runs": runs,
    }]}).encode())
    sdk = b"archived-sdk-pairs"
    data = {
        "schema": SCHEMA, "category": "filters",
        "campaign_sha256": sha256(campaign).hexdigest(),
        "sdk_timings_sha256": sha256(sdk).hexdigest(),
        "cli": [{
            **key, **_clock(("native", "reference")), "native": "native", "reference": "reference",
            "native_output": "left", "reference_output": "right", "order": ORDER, "calls_per_sample": 1,
            "cpu_affinity": [0], "native_threads": 1, "native_call": "n4m_estimator_apply_mask",
            "native_version": "test", "reference_call": "independent.mask", "reference_runtime": {"python": "test"},
            "native_revision": "a" * 40, "native_library_sha256": "b" * 64, "native_executable_sha256": "c" * 64,
        }],
        "sdk": [{
            **key, "binding": "sdk-binding", "reference": "sdk-reference", "runtime": {"python": "test"},
            "executed": {
                "binding": {"recipe_sha256": "first", "output_sha256": "x"},
                "reference": {"recipe_sha256": "second", "output_sha256": "y"},
            },
            "pipeline": _clock(("binding", "reference")),
        }],
        "excluded": [],
    }

    def read():
        (tmp_path / "filters.json.gz").write_bytes(gzip.compress(json.dumps(data).encode()))
        return load_reviews(tmp_path, campaign, sdk)

    return data, read


def test_review_uses_the_raw_clocks(review):
    data, read = review
    categories, cli, sdk, _ = read()
    assert categories == {"filters"}
    assert len(cli["filters.example"]) == 1
    assert sdk["filters.example"][0]["projection"]["spread_ms"] == {"binding": 1.0, "reference": 1.0}
    data["cli"][0]["native_ms"] = 4.0
    with pytest.raises(ValueError, match="median disagrees"):
        read()


def test_review_rejects_an_sdk_recipe_substitution(review):
    data, read = review
    data["sdk"][0]["executed"]["reference"]["recipe_sha256"] = "substitute"
    with pytest.raises(ValueError, match="Different SDK, recipes or outputs"):
        read()


def test_different_reference_work_retains_absolute_sdk_clocks(review):
    data, read = review
    data["sdk"][0]["pipeline"]["reference_limit"] = "The reference exhaustively enumerates solutions."
    _, _, sdk, _ = read()
    projection = sdk["filters.example"][0]["projection"]
    assert projection["ratio"] is None
    assert projection["binding_ms"] == projection["reference_ms"] == 2.0
    assert projection["clock_samples"] == data["sdk"][0]["pipeline"]["clock_samples"]


def test_review_rejects_a_measurement_and_an_exclusion_for_the_same_fixture(review):
    data, read = review
    data["excluded"].append({**data["cli"][0], "mode": "cli", "reason": "No matched clock"})
    with pytest.raises(ValueError, match="duplicate timing disposition"):
        read()


def test_archived_qualification_work_keeps_only_absolute_clocks():
    from pathlib import Path

    from benchmarks.cross_binding.category_timing_receipts import (
        ABSOLUTE_QUALIFICATION_REFERENCES,
    )

    root = Path(__file__).resolve().parents[3] / "docs" / "benchmarks"
    _, cli, sdk, _ = load_reviews(
        root / "timing-reviews",
        (root / "anchored-campaign.json.gz").read_bytes(),
        (root / "reference-sdk-timings.json.gz").read_bytes(),
    )
    for pairs in (cli, sdk):
        assert len(pairs["preprocessing.scatter.correlation_weighted_snv"]) == 3
        assert not pairs.get("preprocessing.scatter.vsn")
    for method in ABSOLUTE_QUALIFICATION_REFERENCES:
        assert cli[method] and sdk[method]
        assert all(record["reference_limit"] for record in cli[method])
        for record in sdk[method]:
            assert record["projection"]["ratio"] is None
            if "absolute_operator" in record:
                assert record["projection"]["absolute_operator"]["ratio"] is None
