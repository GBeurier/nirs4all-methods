"""A host that replays the binary32 SDK capture is compared with the reference at the precision both archives store.

The Python SDK stores its spectra at binary32, so the reference run, the portable SDK run and the C++ archive of a scope
hold binary32 values, while a host keeps the exact float64 result of the same input bits. Comparing the float64 values
with the stored binary32 reference measures the storage rounding (up to half a unit in the last place), not a
discrepancy of the host.
"""

import numpy as np
import pytest

from benchmarks.cross_binding import pipeline_reference_checks

METHOD = "preprocessing.signal_conversion.fraction_to_percent"
SOURCE = "a" * 64
TOLERANCE = 5e-7
METRIC = "Max absolute spectral difference"
INPUT = np.array([[0.55, 0.7, 0.93], [0.31, 0.62, 0.88]], dtype=np.float32)
# The host keeps the exact product. The reference (an astropy percentage) was stored at binary32.
EXACT = INPUT.astype(np.float64) * 100.0
STORED = EXACT.astype(np.float32).astype(np.float64)
RAW = float(np.abs(EXACT - STORED).max())
QUALIFIED = {"status": "pass", "right_rounded_to_binary32": False}


def test_the_float64_host_values_differ_from_the_stored_reference_beyond_the_tolerance():
    assert RAW > TOLERANCE


def to_binary32(values):
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def output(values, **fields):
    return {"name": "spectra", "sample_ids": ["e1", "e2"], "axis": [4100.0, 4800.0, 5900.0], "axis_unit": "cm-1",
            "values": np.asarray(values).tolist(), **fields}


def record(role, out, recipe=None, **runtime):
    return {"run": {"method": METHOD, "role": role, "runtime": runtime},
            "recipe": {"pipeline": [{"id": "test", "operator": f"n4m:{METHOD}", "params": {}}],
                       **(recipe or {"language": "Python"})},
            "datasetSha256": "matched", "result": {"outputs": [out]}}


def reference_record(dtype="float32"):
    return record("reference", output(STORED, dtype=dtype))


# Each host as its collector archives it; the replay facts differ by host, the stored precision does not.
HOSTS = {
    "R": lambda values: record("binding", output(values, dtype="float64"), {"language": "R"}, engine="nirs4all-r-sdk",
                               source_archive_sha256=SOURCE, input_archive_sha256=SOURCE),
    "Rust": lambda values: record("binding", output(values), {"language": "Rust"}, methods_binding_linkage="dynamic",
                                  spectra_axis_basis="archived", fitted_state_replay_exact=True,
                                  source_archive_sha256=SOURCE, input_archive_sha256=SOURCE),
    "Octave": lambda values: record("binding", output(values), {"language": "Octave"},
                                    engine="dag-ml-octave-role-pipeline", spectra_axis_basis="archived",
                                    typed_output={"replay": {"sha256": "b" * 64}},
                                    source_archive_sha256=SOURCE, input_archive_sha256=SOURCE),
    "JavaScript": lambda values: record("binding", output(values),
                                        {"language": "JavaScript", "inputProfile": "archived-python-sdk-spectra-v1"},
                                        engine="core-wasm-sdk", source_archive_sha256=SOURCE),
}


def receipt(role="cppNative", **changes):
    """The verified C++ pipeline receipt of the scope, in the shape of either role."""
    comparisons = ({"comparison": QUALIFIED} if role == "cppReference"
                   else {"referenceComparison": QUALIFIED, "bindingComparison": QUALIFIED})
    return {role: {"sourceArchiveSha256": SOURCE, **comparisons, **changes}}


def run(monkeypatch, tmp_path, hosts, *, reference=None, case_changes=None, native=("pass", 0.0), limit=None):
    """Recompute the reference check of each ``(archive record, row)`` host of one scope and return the rows."""
    archives = {"reference.n4a": reference or reference_record()}
    archives.update({f"host{index}.n4a": record_ for index, (record_, _) in enumerate(hosts)})
    monkeypatch.setattr(pipeline_reference_checks, "read_archives",
                        lambda paths, *_, **__: [archives[path.name] for path in paths])
    case = {"id": "fit", "kind": "spectra", "reference": "reference.n4a", "tolerance": TOLERANCE,
            "comparison": {"metric": METRIC}, "spectralHostReceipt": "hosts.json", "wasmReplay": "host0.n4a",
            **receipt(), "variantArchives": [{"path": f"host{index}.n4a"} for index in range(len(hosts))],
            **({"reviewedLimit": limit} if limit else {}), **(case_changes or {})}
    scenario = {"id": "fit", "reference": {}, "canonicalReferenceOperand": "reference",
                "native": {"referenceCheck": native[0],
                           "referenceDelta": {"metric": METRIC, "value": native[1], "tolerance": TOLERANCE}},
                "variants": [{"nativeCheck": "pass", "note": "Host.", **row} for _, row in hosts],
                **({"reviewedLimit": limit} if limit else {})}
    pipeline_reference_checks.add_reference_checks(tmp_path, {METHOD: {"cases": [case], "scenarios": [scenario]}})
    return scenario["variants"]


@pytest.mark.parametrize("role", ["cppNative", "cppReference"])
@pytest.mark.parametrize("host", sorted(HOSTS))
def test_each_host_is_compared_at_the_stored_precision_under_either_c_plus_plus_role(monkeypatch, tmp_path, host, role):
    (row,) = run(monkeypatch, tmp_path, [(HOSTS[host](EXACT), {})], case_changes={"cppNative": None, **receipt(role)})
    assert row["referenceCheck"] == "pass"
    assert row["referenceDelta"] == {"metric": METRIC, "value": 0.0, "tolerance": TOLERANCE}
    # The declared tolerance is untouched and the delta before rounding stays on the row.
    assert row["note"].startswith("Host. · Comparison uses the binary32 storage precision")
    assert f"before rounding, max |Δ| {RAW:.3g}" in row["note"]


# Each case removes one proven fact of the scope: the host is then compared as stored and keeps its real delta.
UNPROVEN = {
    "a C++ run that disagrees with the reference": (
        {"cppNative": {**receipt()["cppNative"], "referenceComparison": {**QUALIFIED, "status": "fail"}}}, {}, None),
    "a C++ run that disagrees with the primary SDK run": (
        {"cppNative": {**receipt()["cppNative"], "bindingComparison": {**QUALIFIED, "status": "fail"}}}, {}, None),
    "a C++ comparison that rounded one side": (
        {"cppNative": {**receipt()["cppNative"],
                       "referenceComparison": {**QUALIFIED, "right_rounded_to_binary32": True}}}, {}, None),
    "no C++ run of the scope": ({"cppNative": None}, {}, None),
    "a C++ run of another source archive": ({"cppNative": {**receipt()["cppNative"], "sourceArchiveSha256": "c" * 64}},
                                            {}, None),
    "a host that did not match the portable run": ({}, {"nativeCheck": "fail"}, None),
    "a reference stored at float64": ({}, {}, reference_record(dtype="float64")),
}


@pytest.mark.parametrize("host", sorted(HOSTS))
@pytest.mark.parametrize("name", UNPROVEN)
def test_rounding_needs_every_proven_operand_and_a_c_plus_plus_discrepancy_stays_visible(monkeypatch, tmp_path, name, host):
    case_changes, row, reference = UNPROVEN[name]
    record_ = HOSTS[host](EXACT)
    (checked,) = run(monkeypatch, tmp_path, [(record_, row)], case_changes=case_changes, reference=reference)
    assert checked["referenceCheck"] == "fail"
    assert checked["referenceDelta"]["value"] == RAW
    assert "binary32" not in checked["note"]


@pytest.mark.parametrize("profile, compared_at_storage_precision", [
    ("archived-python-sdk-spectra-v1", True), ("archived-python-sdk-paired-spectra-v1", True),
    ("archived-python-sdk-named-axis-spectra-v1", False), (None, False)])
def test_only_the_archived_spectra_wasm_profiles_are_compared_at_the_stored_precision(
        monkeypatch, tmp_path, profile, compared_at_storage_precision):
    """The paired profile fits the same binary32 inputs plus the target-domain rows; no other profile is admitted here."""
    record_ = HOSTS["JavaScript"](EXACT)
    if profile:
        record_["recipe"]["inputProfile"] = profile
    else:
        record_["recipe"].pop("inputProfile")
    (row,) = run(monkeypatch, tmp_path, [(record_, {})])
    assert (row["referenceCheck"], row["referenceDelta"]["value"]) == (
        ("pass", 0.0) if compared_at_storage_precision else ("fail", RAW))


def test_a_host_replaying_another_source_archive_is_compared_as_stored(monkeypatch, tmp_path):
    record_ = HOSTS["R"](EXACT)
    record_["run"]["runtime"]["source_archive_sha256"] = "d" * 64
    (row,) = run(monkeypatch, tmp_path, [(record_, {})])
    assert (row["referenceCheck"], row["referenceDelta"]["value"]) == ("fail", RAW)


@pytest.mark.parametrize("host", sorted(HOSTS))
def test_a_host_that_fails_both_baselines_keeps_its_real_delta(monkeypatch, tmp_path, host):
    """The C++ run is qualified and the reference stored at binary32, yet neither excuses a genuine difference."""
    host_values = EXACT + 1e-4
    (row,) = run(monkeypatch, tmp_path, [(HOSTS[host](host_values), {})])
    real = float(np.abs(STORED - to_binary32(host_values)).max())
    assert real > 10 * TOLERANCE
    assert row["referenceCheck"] == "fail"
    assert row["referenceDelta"] == {"metric": METRIC, "value": real, "tolerance": TOLERANCE}
    assert "reviewedReferenceLimit" not in row


def test_a_reviewed_limit_covers_only_the_failing_rows_that_matched_the_portable_run(monkeypatch, tmp_path):
    """Partial limit: the primary run fails the reference with a reviewed limit; a host inherits it only by matching."""
    limit = "The reference solver amplifies rounding on uniform spectra."
    hosts = [(HOSTS["R"](EXACT + 1e-4), {}),                              # same real difference, matched the portable run
             (HOSTS["Rust"](EXACT + 1e-4), {"nativeCheck": "fail"}),      # same difference, but did not match it
             (HOSTS["Octave"](EXACT), {})]                                # agrees with the reference
    r, rust, octave = run(monkeypatch, tmp_path, hosts, native=("fail", 1e-4), limit=limit)
    assert (r["referenceCheck"], r["reviewedReferenceLimit"]) == ("fail", limit)
    assert rust["referenceCheck"] == "fail" and "reviewedReferenceLimit" not in rust
    assert octave["referenceCheck"] == "pass" and "reviewedReferenceLimit" not in octave
    # The limit never changes a measurement: both failing rows keep their real delta.
    assert min(r["referenceDelta"]["value"], rust["referenceDelta"]["value"]) > 10 * TOLERANCE
    # Without the scenario's own limit nothing is covered.
    r, *_ = run(monkeypatch, tmp_path, hosts, native=("fail", 1e-4), case_changes={"reviewedLimit": limit})
    assert "reviewedReferenceLimit" not in r
