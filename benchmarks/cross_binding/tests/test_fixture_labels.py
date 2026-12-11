"""Fixture names and descriptions rest on recorded evidence and keep every identity unchanged."""
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from benchmarks.cross_binding.fixture_labels import (
    build_method,
    count_missing,
    evidence,
    match_design,
    shape_of,
)
from benchmarks.cross_binding.qualification_scenarios import ANCHOR_SCENARIOS

ROOT = Path(__file__).resolve().parents[3]
LABELS = ROOT / "docs/benchmarks/reference-fixture-labels.json.gz"
CAMPAIGN = ROOT / "docs/benchmarks/anchored-campaign.json.gz"
ANCHORS = {case.id: case for case in ANCHOR_SCENARIOS}


def dataset(fit, held=None, **extra):
    def part(rows, cols):
        return {"x": [[0.0] * cols for _ in range(rows)], "sample_ids": list(range(rows)), **extra}

    result = {"fit": part(*fit)}
    if held:
        result["evaluate"] = part(*held)
    return result


def label(method, scenario, fit, held, operation, native=None, **extra):
    scopes = {scenario: ("a" * 64, evidence(dataset(fit, held, **extra), operation))}
    return build_method(method, scopes, {scenario: native} if native else {}, ANCHORS)[scenario]


def test_shapes_come_from_either_recorded_array_form():
    assert shape_of([[1, 2, 3], [4, 5, 6]]) == (2, 3)
    assert shape_of({"dtype": "float64", "shape": [4, 1], "values": []}) == (4, 1)
    assert shape_of([1, 2, 3]) == (3,)
    assert shape_of(None) is None
    assert count_missing([[1.0, None], [None, 2.0]]) == 2


def test_anchor_design_needs_the_recorded_shape_to_agree_with_its_generator():
    ev = evidence(dataset((100, 50), (25, 50)), "spectra")
    design = match_design("pls-normal-tall-v1", ev, ANCHORS)
    assert design["kind"] == "normal" and design["seed"] == 1234567890
    # Same name, other recorded size: no generation claim at all.
    wrong = evidence(dataset((100, 51), (25, 51)), "spectra")
    assert match_design("pls-normal-tall-v1", wrong, ANCHORS) is None
    entry = label("preprocessing.scatter.snv", "pls-normal-tall-v1", (100, 51), (25, 51), "spectra")
    assert not any("Generated" in line for line in entry["data"])
    assert entry["name"].startswith("100×51")


def test_release_design_checks_regime_and_held_out_rows():
    ev = evidence(dataset((48, 12), (12, 12)), "prediction")
    assert match_design("pls-tall-student_t-seed612-v1", ev, ANCHORS)["seed"] == 612
    # A wide id on tall data is not the wide design cell.
    assert match_design("pls-wide-student_t-seed612-v1", ev, ANCHORS) is None
    # Held-out rows other than n // 4 mean the generator is not the one named.
    assert match_design("pls-tall-student_t-seed612-v1", evidence(dataset((48, 12), (7, 12)), "prediction"), ANCHORS) is None


def test_roles_follow_the_operation_and_a_fold_placeholder_is_not_shown_as_held_out():
    folds = label("splitters.kennard_stone", "normal-40x8-train3", (40, 8), (1, 8), "folds", {"n_train": 3})
    assert folds["shape"] == [["Dataset to split", "40 × 8"]]
    transform = label("preprocessing.scatter.snv", "pls-normal-tall-v1", (100, 50), (25, 50), "spectra")
    assert [row[0] for row in transform["shape"]] == ["Calibration (fit)", "Held-out (transform)"]
    model = label("models.pls.pls_regression", "pls-normal-tall-v1", (100, 50), (25, 50), None)
    assert [row[0] for row in model["shape"]] == ["Calibration (fit)", "Held-out (prediction)"]


def test_only_necessary_details_distinguish_fixtures_that_share_a_name():
    shape = evidence(dataset((100, 50), (25, 50)), "spectra")
    scopes = {
        f"pls-normal-tall-v1-center-{center}-scale-1": (f"{center}" * 64, shape) for center in (0, 1)
    }
    scopes["pcr-heavy-square-v1-center-1-scale-1"] = ("c" * 64, evidence(dataset((24, 24), (6, 24)), "spectra"))
    native = {
        "pls-normal-tall-v1-center-0-scale-1": {"with_mean": False, "with_std": True},
        "pls-normal-tall-v1-center-1-scale-1": {"with_mean": True, "with_std": True},
        "pcr-heavy-square-v1-center-1-scale-1": {"with_mean": True, "with_std": True},
    }
    names = {k: v["name"] for k, v in build_method("preprocessing.scatter.snv", scopes, native, ANCHORS).items()}
    # The other-shaped fixture needs no detail; the pair that differs only in centring needs just that one.
    assert names["pcr-heavy-square-v1-center-1-scale-1"] == "24×24 Student-t"
    assert names["pls-normal-tall-v1-center-0-scale-1"] == "100×50 Gaussian · uncentered"
    assert names["pls-normal-tall-v1-center-1-scale-1"] == "100×50 Gaussian · centered"


def test_identical_fixtures_stay_distinct_without_losing_their_identity():
    shape = evidence(dataset((9, 3)), "diagnostics")
    scopes = {"same-a": ("a" * 64, shape), "same-b": ("a" * 64, shape)}
    names = [v["name"] for v in build_method("diagnostics.group_means", scopes, {}, ANCHORS).values()]
    assert len(set(names)) == 2 and all(name.startswith("9×3") for name in names)


def test_no_purpose_is_invented_for_an_unrecognised_fixture():
    entry = label("diagnostics.group_means", "group_means-9x3", (9, 3), None, "diagnostics")
    assert entry["purpose"] == [] and entry["params"] == []
    assert entry["shape"] == [["Diagnostic input", "9 × 3"]]


@pytest.mark.skipif(not LABELS.is_file(), reason="fixture labels are not exported")
def test_exported_labels_cover_every_campaign_scope_by_exact_identity():
    labels = json.loads(gzip.decompress(LABELS.read_bytes()))["methods"]
    scopes = json.loads(gzip.decompress(CAMPAIGN.read_bytes()))["scopes"]
    assert len(scopes) == sum(len(fixtures) for fixtures in labels.values())
    for scope in scopes:
        entry = labels[scope["method"]][scope["scenario"]]
        assert entry["sha256"] == scope["fixture_sha256"]
        assert entry["shape"], f"{scope['method']} {scope['scenario']} has no recorded shape"
    for method, fixtures in labels.items():
        names = Counter(entry["name"] for entry in fixtures.values())
        assert not [name for name, count in names.items() if count > 1], f"{method} repeats a short name"
        for scenario, entry in fixtures.items():
            assert 0 < len(entry["name"]) <= 90, (method, scenario, entry["name"])
            assert re.match(r"^[\d,]+(?:×\d+)?", entry["name"]), (method, scenario, entry["name"])
