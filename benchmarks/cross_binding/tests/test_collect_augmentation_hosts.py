"""The host augmentation collector: fail-closed build naming, per-scope refusals, receipts and the binary64 record."""

import json
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest

from benchmarks.cross_binding import collect_augmentation_hosts as collector
from benchmarks.cross_binding.augmentation_host_evidence import HOSTS
from benchmarks.cross_binding.tests.test_augmentation_host_evidence import (
    GENERATED,
    LIBRARY,
    METHOD,
    REVISION,
    SCENARIO,
    _f64_digest,
    octave_record,
    python_record,
    r_record,
    rust_record,
    wasm_record,
)

SDK_COMMIT = "b" * 40
EXPECT = {"sdk_version": "0.7.0", "core_native_wasm_sha256": "1" * 64, "methods_wasm_sha256": "2" * 64,
          "methods_js_sha256": "3" * 64, "methods_version": "1.6.0+abi.2.26.0"}
ARCHIVE_BYTES = b"sealed-wasm-archive"


@pytest.fixture
def scope(tmp_path, monkeypatch):
    """A one-scope preview, a sealed WASM run, and a reader that returns the records of each archive."""
    preview = tmp_path / "preview"
    folder = preview / METHOD / SCENARIO
    folder.mkdir(parents=True)
    case = {"id": SCENARIO, "kind": "spectra", "language": "Python", "partition": "generated_calibration",
            "comparison": {"status": "pass"}, "tolerance": 5e-7, "native": f"{METHOD}/{SCENARIO}/python-binding.n4a",
            "reference": f"{METHOD}/{SCENARIO}/python-reference.n4a"}
    scenario = {"id": SCENARIO, "comparisonProtocol": collector.PROTOCOL, "native": {"referenceDelta": {"tolerance": 5e-7}}}
    (preview / "index.json").write_text(json.dumps({METHOD: {"name": METHOD, "scenarios": [scenario], "cases": [case]}}))
    runs = tmp_path / "runs" / "batch" / METHOD / SCENARIO
    runs.mkdir(parents=True)
    (runs / "wasm-sdk-binding.n4a").write_bytes(ARCHIVE_BYTES)
    state = {"native": python_record(), "reference": python_record(), "archived": wasm_record(), "peers": []}
    state["archived"]["sha256"] = sha256(ARCHIVE_BYTES).hexdigest()
    state["reference"]["sha256"] = "r" * 64

    def read(paths, sdk, node, *, wires=None, packaged_yaml=None):
        records = [state["native"], state["reference"], *state["peers"], state["archived"]]
        assert len(paths) == len(records) == len(wires)
        return records

    monkeypatch.setattr(collector, "read_archives", read)
    return {"preview": preview, "case": case, "runs": tmp_path / "runs" / "batch", "out": tmp_path / "out", "state": state}


def run(scope, **override):
    scope["out"].mkdir(exist_ok=True)
    options = {"host": HOSTS["js_wasm"], "sdk_commit": SDK_COMMIT, "library_sha256": LIBRARY, "revision": REVISION,
               "expect": dict(EXPECT), **override}
    return collector.collect(scope["preview"], [scope["runs"]], scope["out"], scope["preview"], "node", **options)


def test_a_matching_scope_is_attached_with_a_receipt_beside_a_byte_copy(scope):
    report = run(scope)
    assert [row["scenario"] for row in report["attached"]] == [SCENARIO] and report["refused"] == []
    directory = scope["out"] / METHOD / SCENARIO
    assert (directory / "wasm-sdk" / "wasm-sdk-binding.n4a").read_bytes() == ARCHIVE_BYTES
    (entry,) = json.loads((directory / "comparison-index.json").read_bytes())["cases"]
    (sealed,) = entry["runs"]
    assert sealed["wire"] == HOSTS["js_wasm"].wire and sealed["archive"] == "wasm-sdk/wasm-sdk-binding.n4a"
    (compared,) = entry["comparisons"]
    assert compared["comparison_kind"] == "sdk_generated_rows_vs_portable" and compared["max_abs_error"] == 0.0
    assert compared["left_archive_sha256"] == scope["state"]["native"]["sha256"]
    assert report["attached"][0]["float64_vs_hosts"] == {} and report["attached"][0]["cpp_max_abs"] is None


@pytest.mark.parametrize("missing", sorted(EXPECT))
def test_a_host_whose_exact_build_is_not_named_is_never_collected(scope, missing):
    expect = {key: value for key, value in EXPECT.items() if key != missing}
    with pytest.raises(ValueError, match="exact Core WASM SDK build is not named"):
        run(scope, expect=expect)
    assert not (scope["out"] / METHOD).exists()


REFUSALS = {
    "other expected commit": ({"sdk_commit": "a" * 40}, "commit differs"),
    "other Methods revision": ({"revision": "0" * 40}, "Methods build or revision differs"),
    "other Python library": ({"library_sha256": "0" * 64}, "Methods build or revision differs"),
    "other expected WebAssembly": ({"expect": {**EXPECT, "methods_wasm_sha256": "9" * 64}}, "methods_wasm_sha256 differs"),
    "other expected Core version": ({"expect": {**EXPECT, "sdk_version": "0.8.0"}}, "sdk_version differs"),
}


@pytest.mark.parametrize("label", sorted(REFUSALS))
def test_a_scope_that_does_not_match_the_named_build_gets_no_receipt(scope, label):
    options, reason = REFUSALS[label]
    report = run(scope, **options)
    assert report["attached"] == [] and len(report["refused"]) == 1 and reason in report["refused"][0]["reason"]
    assert not (scope["out"] / METHOD).exists()


def test_a_source_that_is_not_an_exact_commit_archive_gets_no_receipt(scope):
    scope["state"]["archived"]["run"]["runtime"]["sdk_source"] = "working tree"
    report = run(scope)
    assert report["attached"] == [] and "commit differs" in report["refused"][0]["reason"]


def test_a_run_that_contradicts_the_catalogs_axis_forwarding_gets_no_receipt(scope):
    for record in (scope["state"]["native"], scope["state"]["reference"], scope["state"]["archived"]):
        for part in ("fit", "evaluate"):
            record["dataset"][part]["axis_unit"] = "nm"
        record["result"]["outputs"][0]["axis_unit"] = "nm"
    scope["state"]["archived"]["result"]["observations"]["axis_forwarded"] = True  # the catalog declares no axis
    report = run(scope)
    assert report["attached"] == [] and "axis forwarding contradicts the catalog (none)" in report["refused"][0]["reason"]


def test_generated_rows_that_differ_from_the_reference_get_no_receipt(scope):
    rows = np.asarray(GENERATED, dtype=np.float64)
    rows[0, 0] += 1e-3
    scope["state"]["reference"]["result"]["outputs"][0]["values"] = rows.tolist()
    report = run(scope)
    assert report["attached"] == [] and "generated rows differ: python-reference" in report["refused"][0]["reason"]


def test_a_structurally_incompatible_run_is_listed_as_refused_not_attached(scope):
    scope["state"]["archived"]["recipe"]["definition"]["sample_augmentation"][0]["params"]["seed"] = 1
    report = run(scope)
    assert report["attached"] == [] and "parameters differ" in report["refused"][0]["reason"]


def test_a_scope_without_a_sealed_run_is_refused_and_extra_runs_are_an_error(scope):
    (scope["runs"] / METHOD / SCENARIO / "wasm-sdk-binding.n4a").unlink()
    with pytest.raises(ValueError, match="runs and indexed scopes differ"):
        run(scope)
    report = run(scope, only={(METHOD, SCENARIO)})
    assert report["refused"][0]["reason"] == "no sealed Core WASM SDK run"


def test_the_binary64_rows_of_another_host_are_recorded_separately_and_never_refuse(scope):
    receipt = scope["preview"] / METHOD / SCENARIO / "spectral-hosts.json"
    receipt.write_text(json.dumps([[f"{METHOD}/{SCENARIO}", {"id": SCENARIO, "runs": [
        {"id": "r-sdk-binding", "wire": HOSTS["r"].wire, "archive": "r-sdk/r-sdk-binding.n4a"}]}]]))
    scope["case"]["spectralHostReceipt"] = f"{METHOD}/{SCENARIO}/spectral-hosts.json"
    index = json.loads((scope["preview"] / "index.json").read_bytes())
    index[METHOD]["cases"][0] = scope["case"]
    (scope["preview"] / "index.json").write_text(json.dumps(index))
    peer = r_record()
    rows = np.asarray(GENERATED, dtype=np.float64)
    rows[1, 2] = np.nextafter(rows[1, 2], np.inf)  # one ULP in binary64, identical in binary32
    peer["result"]["outputs"][0]["values"] = rows.tolist()
    scope["state"]["peers"] = [peer]
    report = run(scope)
    assert report["refused"] == []
    (recorded,) = report["attached"][0]["float64_vs_hosts"].values()
    assert recorded == {"bit_identical": False, "max_abs": pytest.approx(4.4e-16, abs=4e-16), "cells_differing": 1,
                        "cells": 12, "binary32_identical": True}


def test_a_scope_already_holding_this_hosts_run_is_refused(scope):
    receipt = scope["preview"] / METHOD / SCENARIO / "spectral-hosts.json"
    receipt.write_text(json.dumps([[f"{METHOD}/{SCENARIO}", {"id": SCENARIO, "runs": [
        {"id": "wasm-sdk-binding", "wire": HOSTS["js_wasm"].wire, "archive": "wasm-sdk/wasm-sdk-binding.n4a"}]}]]))
    scope["case"]["spectralHostReceipt"] = f"{METHOD}/{SCENARIO}/spectral-hosts.json"
    index = json.loads((scope["preview"] / "index.json").read_bytes())
    index[METHOD]["cases"][0] = deepcopy(scope["case"])
    (scope["preview"] / "index.json").write_text(json.dumps(index))
    report = run(scope)
    assert report["attached"] == [] and "already holds a Core WASM SDK run" in report["refused"][0]["reason"]


RUST_COMMIT = "9" * 40
RUST_EXPECT = {"sdk_version": "0.7.1", "harness_source_sha256": "8" * 64, "harness_executable_sha256": "5" * 64}


def rust_run(scope, record, mode="linked", **override):
    (scope["runs"] / METHOD / SCENARIO / "wasm-sdk-binding.n4a").rename(scope["runs"] / METHOD / SCENARIO / f"core-rust-{mode}.n4a")
    scope["state"]["archived"] = record
    scope["state"]["archived"]["sha256"] = sha256(ARCHIVE_BYTES).hexdigest()
    return run(scope, **{"host": HOSTS[f"rust_{mode}"], "sdk_commit": RUST_COMMIT, "expect": dict(RUST_EXPECT), **override})


@pytest.mark.parametrize("mode", ["linked", "dynamic"])
def test_a_rust_run_that_records_its_sdk_version_and_executable_is_attached_per_linkage_mode(scope, mode):
    report = rust_run(scope, rust_record(mode), mode)
    assert [row["scenario"] for row in report["attached"]] == [SCENARIO] and report["refused"] == []
    directory = scope["out"] / METHOD / SCENARIO
    assert (directory / f"core-rust-{mode}" / f"core-rust-{mode}.n4a").read_bytes() == ARCHIVE_BYTES
    (sealed,) = json.loads((directory / "comparison-index.json").read_bytes())["cases"][0]["runs"]
    assert sealed["wire"] == HOSTS[f"rust_{mode}"].wire and sealed["id"] == f"core-rust-{mode}"


def test_a_rust_run_as_sealed_today_is_refused_for_exactly_its_two_missing_proofs(scope):
    report = rust_run(scope, rust_record(proven=False))
    assert report["attached"] == [] and not (scope["out"] / METHOD).exists()
    (refusal,) = report["refused"]
    reasons = refusal["reason"].split("; ")
    assert sorted(r for r in reasons if "differs from the expected value" in r) == [
        "Core Rust SDK (linked) runtime harness_executable_sha256 differs from the expected value",
        "Core Rust SDK (linked) runtime sdk_version differs from the expected value"]
    assert len(reasons) == 3 and "no Core SDK version is recorded" in reasons[-1]  # nothing else is wrong with the run


def test_a_rust_host_whose_exact_build_is_not_named_is_never_collected(scope):
    with pytest.raises(ValueError, match="exact Core Rust SDK \\(linked\\) build is not named"):
        rust_run(scope, rust_record(), expect={})


OCTAVE_COMMIT = "a" * 40


def octave_expect(record):
    return {key: record["run"]["runtime"][key] for key in HOSTS["octave"].expected_keys}


def octave_run(scope, record=None, **override):
    record = record or octave_record()
    (scope["runs"] / METHOD / SCENARIO / "wasm-sdk-binding.n4a").rename(scope["runs"] / METHOD / SCENARIO / "octave-dag-binding.n4a")
    scope["state"]["archived"] = record
    scope["state"]["archived"]["sha256"] = sha256(ARCHIVE_BYTES).hexdigest()
    return run(scope, **{"host": HOSTS["octave"], "sdk_commit": OCTAVE_COMMIT, "expect": octave_expect(record), **override})


def test_an_octave_run_that_names_its_library_by_sha256_alone_is_attached_beside_a_byte_copy(scope):
    report = octave_run(scope)
    assert [row["scenario"] for row in report["attached"]] == [SCENARIO] and report["refused"] == []
    directory = scope["out"] / METHOD / SCENARIO
    assert (directory / "octave-dag" / "octave-dag-binding.n4a").read_bytes() == ARCHIVE_BYTES
    (entry,) = json.loads((directory / "comparison-index.json").read_bytes())["cases"]
    (sealed,) = entry["runs"]
    assert sealed["wire"] == HOSTS["octave"].wire and sealed["id"] == "octave-dag-binding"
    assert sealed["archive"] == "octave-dag/octave-dag-binding.n4a" and sealed["runtime"]["dag_source_commit"] == OCTAVE_COMMIT
    (compared,) = entry["comparisons"]
    assert compared["right"] == "octave-dag-binding" and compared["max_abs_error"] == 0.0 and compared["right_rounded_to_binary32"]


@pytest.mark.parametrize("missing", sorted(HOSTS["octave"].expected_keys))
def test_an_octave_host_whose_exact_build_is_not_named_is_never_collected(scope, missing):
    record = octave_record()
    expect = {key: value for key, value in octave_expect(record).items() if key != missing}
    with pytest.raises(ValueError, match="exact Octave DAG-ML host build is not named"):
        octave_run(scope, record, expect=expect)
    assert not (scope["out"] / METHOD).exists()


@pytest.mark.parametrize("key", sorted(HOSTS["octave"].expected_keys))
def test_an_octave_run_that_differs_from_the_named_build_gets_no_receipt(scope, key):
    record = octave_record()
    report = octave_run(scope, record, expect={**octave_expect(record), key: "f" * 64})
    assert report["attached"] == [] and f"runtime {key} differs from the expected value" in report["refused"][0]["reason"]
    assert not (scope["out"] / METHOD).exists()


@pytest.mark.parametrize("label,options", [("other expected commit", {"sdk_commit": "b" * 40}),
                                           ("other Python library", {"library_sha256": "0" * 64}),
                                           ("other Python Methods revision", {"revision": "0" * 40})])
def test_an_octave_run_of_another_commit_or_library_gets_no_receipt(scope, label, options):
    report = octave_run(scope, **options)
    assert report["attached"] == [] and len(report["refused"]) == 1
    assert any(text in report["refused"][0]["reason"] for text in ("commit differs", "Methods build or revision differs"))


def test_an_octave_run_that_names_neither_a_methods_revision_nor_a_library_is_refused(scope):
    record = octave_record()
    del record["run"]["runtime"]["native_library_sha256"]  # the Octave host names its library by sha256 alone
    report = octave_run(scope, record, expect={key: value for key, value in octave_expect(record).items()})
    assert report["attached"] == [] and "Methods build or revision differs" in report["refused"][0]["reason"]


def test_an_octave_run_that_contradicts_the_catalogs_axis_forwarding_gets_no_receipt(scope):
    record = octave_record(axis=True)
    for held in (scope["state"]["native"], scope["state"]["reference"], record):
        for part in ("fit", "evaluate"):
            held["dataset"][part]["axis_unit"] = "nm"
        held["result"]["outputs"][0]["axis_unit"] = "nm"
    record["result"]["observations"]["augment_axis_sha256"] = _f64_digest(record["dataset"]["fit"]["axis"])
    record["result"]["observations"]["augment_axis_unit"] = "nm"
    report = octave_run(scope, record)  # the catalog declares no axis for this method
    assert report["attached"] == [] and "axis forwarding contradicts the catalog (none)" in report["refused"][0]["reason"]


def test_the_octave_binary64_rows_are_recorded_against_the_r_and_wasm_rows_and_never_refuse(scope):
    receipt = scope["preview"] / METHOD / SCENARIO / "spectral-hosts.json"
    receipt.write_text(json.dumps([[f"{METHOD}/{SCENARIO}", {"id": SCENARIO, "runs": [
        {"id": "r-sdk-binding", "wire": HOSTS["r"].wire, "archive": "r-sdk/r-sdk-binding.n4a"},
        {"id": "wasm-sdk-binding", "wire": HOSTS["js_wasm"].wire, "archive": "wasm-sdk/wasm-sdk-binding.n4a"}]}]]))
    scope["case"]["spectralHostReceipt"] = f"{METHOD}/{SCENARIO}/spectral-hosts.json"
    index = json.loads((scope["preview"] / "index.json").read_bytes())
    index[METHOD]["cases"][0] = deepcopy(scope["case"])
    (scope["preview"] / "index.json").write_text(json.dumps(index))
    shifted = wasm_record()
    rows = np.asarray(GENERATED, dtype=np.float64)
    rows[1, 2] = np.nextafter(rows[1, 2], np.inf)
    shifted["result"]["outputs"][0]["values"] = rows.tolist()
    scope["state"]["peers"] = [r_record(), shifted]
    report = octave_run(scope)
    assert report["refused"] == []
    recorded = report["attached"][0]["float64_vs_hosts"]
    assert recorded["r-sdk-binding"]["bit_identical"] is True and recorded["wasm-sdk-binding"]["bit_identical"] is False
    assert recorded["wasm-sdk-binding"]["binary32_identical"] is True
