"""A named-axis host's owner axis is compared with the reference run it was staged against."""

import copy
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import pipeline_reference_checks
from benchmarks.cross_binding.r_external_transform_evidence import ADOPTION_SCHEMA
from benchmarks.cross_binding.spectral_replay_evidence import (
    NAMED_AXIS_PROFILE,
    digest,
    named_axis_inputs,
    published_axis,
)

METHOD = "preprocessing.resampling.axis_unit_conversion"
SOURCE = "a" * 64
TOLERANCE = 5e-7
RAW = [1242.2360248447205, 1449.2753623188405, 1694.915254237288]
# One unit in the last place is within the 2e-15 relative bound the stager and the C++ comparison accept.
HOST_RAW = [float(np.nextafter(RAW[0], np.inf)), RAW[1], RAW[2]]
ROWS = [[0.5, 0.25, 0.125], [1.0, 2.0, 4.0]]
# Binary32 spacing is 2**-24 at 0.5, so an offset of 2**-30 exists only before rounding to binary32.
OFFSET = 2.0**-30
# Each host's own spelling of its owner-verified axis steps.
HOSTS = {
    "JavaScript": ("owner_fit_result", "fitAxisVerified"),
    "Octave": ("owner_fit_result", "fit_axis_verified"),
    "R": ("owner_axis", "fit_axis_verified"),
    "Rust": ("owner_fit_result", "fit_axis_verified"),
}


def partition(ids, rows):
    return {"sample_ids": ids, "x": rows, "x_dtype": "float32", "axis": [4100.0, 4800.0, 5900.0], "axis_unit": "cm-1"}


def dataset():
    return {"fit": partition(["f1", "f2"], [[0.5, 0.25, 0.125], [1.0, 2.0, 4.0]]),
            "evaluate": partition(["e1", "e2"], [[0.75, 0.5, 0.25], [8.0, 4.0, 2.0]])}


def reference_output(**changes):
    return {"name": "spectra", "sample_ids": ["e1", "e2"], "axis": published_axis(RAW), "raw_fitted_axis": RAW,
            "axis_unit": "nm", "dtype": "float32", "shape": [2, 3], "values": copy.deepcopy(ROWS), **changes}


def host_output():
    return {"name": "spectra", "sample_ids": ["e1", "e2"], "axis": list(HOST_RAW), "axis_unit": "nm",
            "shape": [2, 3], "values": [[ROWS[0][0] + OFFSET, *ROWS[0][1:]], list(ROWS[1])]}


def record(role, output, **fields):
    return {"run": {"method": METHOD, "role": role, "runtime": {}}, "recipe": {"language": "Python", "pipeline": []},
            "datasetSha256": "matched", "dataset": dataset(), "result": {"outputs": [output]}, **fields}


def host_record(language="JavaScript"):
    basis, verified = HOSTS[language]
    profile = {"input_profile": NAMED_AXIS_PROFILE} if language == "Rust" else {"inputProfile": NAMED_AXIS_PROFILE}
    host = record("binding", host_output(), recipe={"language": language, "pipeline": [], **profile})
    host["run"]["runtime"].update(
        source_archive_sha256=SOURCE, input_archive_sha256=SOURCE, axis_steps=[{"step": 0, "basis": basis, verified: True}],
        effective_input_raw_f64le_sha256={
            key: digest(value) for key, value in named_axis_inputs(dataset(), reference_output()).items()})
    return host


def check(monkeypatch, tmp_path, host, reference=None, primary=(0.0, "pass"), **case_changes):
    """Run the reference re-comparison on one host row and return that row."""
    archives = {"reference.n4a": reference or record("reference", reference_output()), "host.n4a": host}
    monkeypatch.setattr(pipeline_reference_checks, "read_archives",
                        lambda paths, *_, **__: [archives[path.name] for path in paths])
    case = {"id": "fit", "kind": "spectra", "reference": "reference.n4a", "tolerance": TOLERANCE,
            "comparison": {"metric": "Max absolute spectral difference"}, "spectralHostReceipt": "hosts.json",
            "cppNative": {"sourceArchiveSha256": SOURCE}, "variantArchives": [{"path": "host.n4a"}], **case_changes}
    scenario = {"id": "fit", "reference": {}, "canonicalReferenceOperand": "reference",
                "native": {"referenceCheck": primary[1], "referenceDelta": {
                    "metric": "Max absolute spectral difference", "value": primary[0], "tolerance": TOLERANCE}},
                "variants": [{"nativeCheck": "pass", "note": "Host."}]}
    pipeline_reference_checks.add_reference_checks(tmp_path, {METHOD: {"cases": [case], "scenarios": [scenario]}})
    return scenario["variants"][0]


@pytest.mark.parametrize("language", sorted(HOSTS))
def test_each_host_compares_its_owner_axis_at_the_reference_storage_precision(monkeypatch, tmp_path, language):
    row = check(monkeypatch, tmp_path, host_record(language))
    assert row["referenceCheck"] == "pass"
    assert row["referenceDelta"] == {"metric": "Max absolute spectral difference", "value": 0.0, "tolerance": TOLERANCE}
    assert "is within 2.27e-13 of the reference's exact axis" in row["note"]
    assert f"before rounding, max |Δ| {OFFSET:.3g}" in row["note"]
    assert "unavailable" not in row["note"]


def test_the_reference_precision_is_the_only_rounding_applied(monkeypatch, tmp_path):
    reference = record("reference", reference_output(dtype="float64"))
    row = check(monkeypatch, tmp_path, host_record(), reference=reference, tolerance=1e-12)
    assert row["referenceCheck"] == "fail"
    assert row["referenceDelta"]["value"] == OFFSET
    assert "binary32" not in row["note"]


@pytest.mark.parametrize("language", ["JavaScript", "Octave", "Rust"])
def test_positional_outputs_use_the_verified_cpp_reference_storage(monkeypatch, tmp_path, language):
    position = {"name": "component_scores", "axis": [1, 2, 3], "axis_unit": "component index",
                "axis_provenance": "One-based output order"}
    expected = reference_output(**position)
    del expected["raw_fitted_axis"]
    output = {**host_output(), **position}
    profile_key = "input_profile" if language == "Rust" else "inputProfile"
    recipe = {"language": language, "pipeline": [], profile_key: pipeline_reference_checks.POSITIONAL_PROFILE}
    host = record("binding", output, recipe=recipe)
    host["run"]["runtime"].update(source_archive_sha256=SOURCE, input_archive_sha256=SOURCE, owner_output_width=3)
    reference = record("reference", expected)
    receipt = {"sourceArchiveSha256": SOURCE,
               "comparison": {"status": "pass", "right_rounded_to_binary32": False}}

    row = check(monkeypatch, tmp_path, host, reference=reference, tolerance=0.0, cppNative=receipt)
    assert row["referenceCheck"] == "pass" and row["referenceDelta"]["value"] == 0.0
    assert f"before rounding, max |Δ| {OFFSET:.3g}" in row["note"]

    host["run"]["runtime"]["input_archive_sha256"] = "b" * 64
    row = check(monkeypatch, tmp_path, host, reference=reference, tolerance=0.0, cppNative=receipt)
    assert row["referenceCheck"] == "fail" and row["referenceDelta"]["value"] == OFFSET


def test_a_real_difference_is_measured_and_the_primary_result_is_not_copied(monkeypatch, tmp_path):
    host = host_record()
    host["result"]["outputs"][0]["values"][1][2] += 1e-5
    row = check(monkeypatch, tmp_path, host, primary=(0.0, "pass"))
    assert row["referenceCheck"] == "fail"
    # The difference is measured after rounding the host's value to the reference's binary32 storage.
    assert row["referenceDelta"]["value"] == float(np.float32(4.0 + 1e-5)) - 4.0


def output_of(host):
    return host["result"]["outputs"][0]


def runtime_of(host):
    return host["run"]["runtime"]


# Each case names one thing that makes the host a different operand: its mutation of the host and of the case.
NEGATIVES = {
    "an axis shifted by one unit": (lambda host: output_of(host)["axis"].__setitem__(0, HOST_RAW[0] + 1.0), {}),
    "an axis outside the raw tolerance at the same 12 significant digits": (
        lambda host: output_of(host)["axis"].__setitem__(1, RAW[1] + 4e-10), {}),
    "another axis unit": (lambda host: output_of(host).update(axis_unit="cm-1"), {}),
    "another row order": (lambda host: output_of(host).update(sample_ids=["e2", "e1"]), {}),
    "another output name": (lambda host: output_of(host).update(name="features"), {}),
    "another partition": (lambda host: output_of(host).update(partition="fit"), {}),
    "another source archive": (lambda host: runtime_of(host).update(source_archive_sha256="b" * 64), {}),
    "another input archive": (lambda host: runtime_of(host).update(input_archive_sha256="b" * 64), {}),
    "inputs that are not the matched dataset": (
        lambda host: runtime_of(host)["effective_input_raw_f64le_sha256"].update(axis="0" * 64), {}),
    "an axis step the owner did not verify": (
        lambda host: runtime_of(host)["axis_steps"][0].update(fitAxisVerified=False), {}),
    "no axis steps": (lambda host: runtime_of(host).update(axis_steps=[]), {}),
    "the plain spectra profile": (lambda host: host["recipe"].update(inputProfile="archived-python-sdk-spectra-v1"), {}),
    "a run that is not a binding": (lambda host: host["run"].update(role="variant"), {}),
    "no external C++ receipt": (lambda host: None, {"cppNative": None}),
    "a receipt for another source": (lambda host: None, {"cppNative": {"sourceArchiveSha256": "b" * 64}}),
}


@pytest.mark.parametrize("name", NEGATIVES)
def test_a_genuinely_different_axis_or_identity_keeps_the_comparison_unavailable(monkeypatch, tmp_path, name):
    mutate, case_changes = NEGATIVES[name]
    host = host_record()
    mutate(host)
    row = check(monkeypatch, tmp_path, host, **case_changes)
    assert "referenceCheck" not in row and "referenceDelta" not in row
    assert row["note"].endswith("Canonical comparison unavailable: the archived output rows or axes differ.")


def test_a_reference_without_an_exact_axis_gives_nothing_to_compare_the_owner_axis_with(monkeypatch, tmp_path):
    output = reference_output()
    del output["raw_fitted_axis"]
    row = check(monkeypatch, tmp_path, host_record(), reference=record("reference", output))
    assert "referenceCheck" not in row and "unavailable" in row["note"]


def test_a_host_that_already_states_the_reference_axis_takes_the_unchanged_path(monkeypatch, tmp_path):
    host = host_record()
    output_of(host)["axis"] = published_axis(RAW)
    row = check(monkeypatch, tmp_path, host)
    assert row["referenceCheck"] == "pass" and row["referenceDelta"]["value"] == OFFSET
    assert "Comparison axis" not in row["note"]


def test_a_different_dataset_is_refused_outright(monkeypatch, tmp_path):
    host = host_record()
    host["datasetSha256"] = "other"
    with pytest.raises(ValueError, match="Different method or input"):
        check(monkeypatch, tmp_path, host)


# Real archives: the staged hosts of the typed spectral cases, reread through Core. The suite never writes to them.
STAGE = os.environ.get("N4M_NAMED_AXIS_REFERENCE_STAGE")
NODE = os.environ.get("N4M_NAMED_AXIS_REFERENCE_NODE") or shutil.which("node")
needs_stage = pytest.mark.skipif(
    not (STAGE and NODE and (Path(STAGE) / "runtime/yaml/index.js").is_file()),
    reason="needs N4M_NAMED_AXIS_REFERENCE_STAGE (a staged preview with runtime/{core,yaml}) and node")


def stage_entries():
    entries = {METHOD: json.loads((Path(STAGE) / "index.json").read_bytes())[METHOD]}
    for scenario in entries[METHOD]["scenarios"]:
        scenario["canonicalReferenceOperand"] = "reference"
    return entries


@needs_stage
def test_the_real_staged_hosts_pass_against_the_astropy_reference():
    entries = stage_entries()
    pipeline_reference_checks.add_reference_checks(Path(STAGE).resolve(), entries, node=NODE)
    rows = [row for scenario in entries[METHOD]["scenarios"] for row in scenario["variants"]]
    assert len(rows) == 4 * 5
    assert {row["referenceCheck"] for row in rows} == {"pass"}
    assert {row["referenceDelta"]["metric"] for row in rows} == {"Max absolute spectral difference"}
    assert all("Comparison axis" in row["note"] and "unavailable" not in row["note"] for row in rows)


@needs_stage
def test_a_misaligned_real_octave_archive_loses_only_its_own_check(monkeypatch):
    entries, read = stage_entries(), pipeline_reference_checks.read_archives

    def misaligned(paths, *args, **kwargs):
        records = read(paths, *args, **kwargs)
        for path, item in zip(paths, records, strict=True):
            if path.name.startswith("octave") and path.parent.name == "nm-to-cm-1-density-false":
                item["result"]["outputs"][0]["axis"][2] += 1e-6
        return records

    monkeypatch.setattr(pipeline_reference_checks, "read_archives", misaligned)
    pipeline_reference_checks.add_reference_checks(Path(STAGE).resolve(), entries, node=NODE)
    checks = {scenario["id"]: [row.get("referenceCheck") for row in scenario["variants"]]
              for scenario in entries[METHOD]["scenarios"]}
    assert sum(values.count(None) for values in checks.values()) == 1
    assert checks["nm-to-cm-1-density-false"].count(None) == 1
    assert all(value in {None, "pass"} for values in checks.values() for value in values)


def adopted_reference():
    """An adopted stock R SDK run: binary64 rows on the shared axis, with the derivation record that makes it a reference."""
    output = reference_output(dtype="float64", values=[[ROWS[0][0] + OFFSET, *ROWS[0][1:]], list(ROWS[1])])
    del output["raw_fitted_axis"]
    reference = record("reference", output, recipe={"language": "R", "pipeline": []})
    reference["run"]["runtime"]["derived_from"] = {"schema": ADOPTION_SCHEMA}
    return reference


def build_variant():
    """A CPU build archive of the Python SDK: the binary32 capture of the portable rows on the reference's axis."""
    output = reference_output(dtype="float32")
    del output["raw_fitted_axis"]
    return record("variant", output)


def test_an_adopted_binary64_reference_is_compared_at_the_binary32_storage_of_the_candidate(monkeypatch, tmp_path):
    row = check(monkeypatch, tmp_path, build_variant(), reference=adopted_reference(), tolerance=1e-12)
    assert row["referenceCheck"] == "pass" and row["referenceDelta"]["value"] == 0.0
    assert f"before rounding the stock rows, max |Δ| {OFFSET:.3g}" in row["note"]


def test_a_binary64_reference_that_was_not_adopted_is_never_rounded(monkeypatch, tmp_path):
    plain = adopted_reference()
    del plain["run"]["runtime"]["derived_from"]
    row = check(monkeypatch, tmp_path, build_variant(), reference=plain, tolerance=1e-12)
    assert row["referenceCheck"] == "fail" and row["referenceDelta"]["value"] == OFFSET
    assert "binary32" not in row["note"]


def test_an_adopted_reference_does_not_hide_a_real_difference(monkeypatch, tmp_path):
    candidate = build_variant()
    candidate["result"]["outputs"][0]["values"][1][2] += 1e-5
    row = check(monkeypatch, tmp_path, candidate, reference=adopted_reference())
    assert row["referenceCheck"] == "fail" and row["referenceDelta"]["value"] > TOLERANCE
