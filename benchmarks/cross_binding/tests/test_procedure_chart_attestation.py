"""Check the independent reading of Core Rust sealed charts on synthetic containers: no host, no Core, no Methods."""

import hashlib
import json
import struct
import zipfile

import numpy as np
import pytest

from benchmarks.cross_binding import procedure_chart_attestation as attestation

DATASET_SHA = "a" * 64
VERSION = "n4m-abi-2.28.0+methods-1.6.0+rev.f5b+lib-sha256." + "1" * 64
IDS = ["a", "b"]
X = [[1.0, -0.0], [float("nan"), 4.0]]


def expected_digest(ids, x):
    """The preimage written out byte by byte, independently of the module under test."""
    data = b"n4a.procedure-chart.effective-input.v1\0" + struct.pack("<QQ", len(x), len(x[0]))
    for sample_id in ids:
        data += struct.pack("<Q", len(sample_id.encode())) + sample_id.encode()
    for row in x:
        data += b"".join(struct.pack("<d", value) for value in row)
    return hashlib.sha256(data).hexdigest()


def write_chart(path, *, effective=None, version=VERSION, ids=IDS, dataset=DATASET_SHA, package="package:p"):
    record = {"procedure_results": [{"result_fingerprint": "result"}], "record_fingerprint": "record",
              "package_id": package, "training_sample_ids": ids,
              "input_data_identities": [{"data_content_fingerprint": dataset}]}
    members = {attestation.RECORD: record, attestation.SAMPLE_IDS: ids,
               attestation.MANIFESTS: [{"controller_version": version, "controller_id": attestation.CONTROLLER_ID}]}
    raw = {name: json.dumps(value).encode() for name, value in members.items()}
    manifest = {"schema": attestation.CONTAINER_SCHEMA,
                "members": [{"path": name, "sha256": hashlib.sha256(data).hexdigest(), "byte_length": len(data)}
                            for name, data in raw.items()],
                "artifacts": [
                    {"id": "input.dataset", "identity": {"fingerprint_profile": attestation.RAW_PROFILE, "fingerprint": dataset}},
                    {"id": "effective_input", "identity": {
                        "owner": attestation.EFFECTIVE_INPUT_OWNER, "schema": attestation.EFFECTIVE_INPUT_SCHEMA,
                        "schema_version": 1, "fingerprint_profile": attestation.EFFECTIVE_INPUT_PROFILE,
                        "fingerprint": effective or expected_digest(IDS, X)}}]}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, data in raw.items():
            archive.writestr(name, data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def attest(chart, **changes):
    facts = {"controller_version": VERSION, "controller_id": attestation.CONTROLLER_ID,
             "effective_input": expected_digest(IDS, X), "dataset_sha256": DATASET_SHA, "sample_ids": IDS,
             "package_id": "package:p", "result_fingerprint": "result", "record_fingerprint": "record", **changes}
    return attestation.attest(chart, **facts)


def test_the_effective_input_digest_is_the_documented_preimage_with_nan_and_signed_zero_kept():
    assert attestation.effective_input_digest(IDS, np.array(X)) == expected_digest(IDS, X)
    other = [[1.0, 0.0], [float("nan"), 4.0]]
    assert attestation.effective_input_digest(IDS, np.array(other)) != expected_digest(IDS, X)


def test_a_matrix_without_one_row_per_sample_id_has_no_digest():
    with pytest.raises(ValueError, match="one row per sample ID"):
        attestation.effective_input_digest(["a"], np.zeros((2, 2)))


def test_the_archived_digest_is_the_one_of_the_archived_dataset():
    dataset = {"fit": {"sample_ids": IDS, "x": {"dtype": "float64", "shape": [2, 2], "values": [1.0, 2.0, 3.0, 4.0]}}}
    assert attestation.archived_effective_input(dataset) == expected_digest(IDS, [[1.0, 2.0], [3.0, 4.0]])
    assert attestation.operands_beyond_x(dataset) == []
    assert attestation.operands_beyond_x({**dataset, "fit": {**dataset["fit"], "y": {}}, "auxiliary": {"fold_ids": {}}}) \
        == ["fold_ids", "y"]


def test_a_chart_that_carries_the_expected_facts_attests_all_six_checks(tmp_path):
    path = tmp_path / "chart.n4a"
    chart = attestation.read_chart(path, write_chart(path))
    assert len(checks := attest(chart)) == 6 and all(checks.values())


@pytest.mark.parametrize("changes, failed", [
    ({"effective_input": "0" * 64}, "chart_binds_the_effective_input"),
    ({"controller_version": "n4m-abi-2.26.0"}, "chart_signs_the_executing_runtime"),
    ({"dataset_sha256": "b" * 64}, "chart_references_the_archived_dataset"),
    ({"sample_ids": ["b", "a"]}, "chart_trains_on_the_archived_sample_ids"),
    ({"package_id": "package:other"}, "chart_is_the_scope_package"),
    ({"result_fingerprint": "other"}, "chart_carries_the_reported_results"),
])
def test_each_fact_a_chart_does_not_carry_fails_exactly_its_check(tmp_path, changes, failed):
    path = tmp_path / "chart.n4a"
    chart = attestation.read_chart(path, write_chart(path))
    assert [name for name, ok in attest(chart, **changes).items() if not ok] == [failed]


def test_a_chart_other_than_the_evidence_or_with_a_changed_member_is_refused(tmp_path):
    path = tmp_path / "chart.n4a"
    digest = write_chart(path)
    with pytest.raises(ValueError, match="not the sealed chart"):
        attestation.read_chart(path, "0" * 64)
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    entries[attestation.SAMPLE_IDS] = b'["a", "c"]'
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="differs from its manifest"):
        attestation.read_chart(path)
    assert digest
