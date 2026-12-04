"""Check that matched-route receipts are verified from their archives and projected without new comparisons."""

import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import MappingProxyType

import pytest

from benchmarks.cross_binding import matched_route_evidence, stage_spectral_sdk_preview
from benchmarks.cross_binding.matched_route_evidence import (
    edge,
    read_runs,
    verify_host_receipt,
    verify_matched_case,
)
from benchmarks.cross_binding.run_sdk_prediction_variants import compare
from benchmarks.cross_binding.stage_spectral_sdk_preview import matched_pair

METHOD = "models.pls.pcr"
CASE = "pcr-small-v1-matched-routes"
DATASET = "d" * 64
FIT_IDS, HELD_OUT = ["f1", "f2", "f3"], ["e1", "e2"]
PORTABLE = [[1.0], [2.0]]
DATASET_MEMBER = {
    "fit": {"sample_ids": FIT_IDS, "x": [[0.0, 1.0]] * 3, "y": [1.0, 2.0, 3.0], "x_dtype": "float32"},
    "evaluate": {"sample_ids": HELD_OUT, "x": [[0.0, 1.0]] * 2},
}
PYTHON = {"sdk": "nirs4all", "sdk_version": "1.4.15", "engine": "legacy", "python": "3.11.15", "numpy": "2.4.6",
          "methods_version": "1.6.0", "library_revision": "34576da4" * 5, "scikit_learn": "1.9.1"}


def record(run_id, role, language, pipeline, runtime, values, name="prediction"):
    return {
        "dataset": DATASET_MEMBER, "datasetSha256": DATASET, "sha256": f"{run_id}-sha",
        "recipe": {"language": language, "pipeline": pipeline},
        "run": {"method": METHOD, "scenario": CASE, "mode": "in-n4a", "role": role, "runtime": runtime},
        "result": {"outputs": [{"name": name, "sample_ids": HELD_OUT, "values": values}]},
    }


def prediction_case():
    portable = {**PYTHON, "build_profile": "dev-release", "backend_dispatch": []}
    blas = {**PYTHON, "build_profile": "blas-on",
            "backend_dispatch": [{"kind": "cblas", "symbol": "cblas_dgemm"}]}
    wasm = {"sdk_version": "0.5.0", "entrypoint": "N4mRolePipeline.fit", "node": "v22.21.1",
            "methods_version": "1.6.0", "methodsWasmSha256": "a" * 64}
    records = {
        "python-dev-release": record("python-dev-release", "binding", "Python",
                                     [{"operator": "n4m.roles.PCR"}], portable, PORTABLE),
        "python-blas-on": record("python-blas-on", "variant", "Python",
                                 [{"operator": "n4m.roles.PCR"}], blas, [[1.0], [2.0 + 1e-15]]),
        "python-reference": record("python-reference", "reference", "Python",
                                   [{"operator": "sklearn.decomposition.PCR"}], PYTHON, [[1.0], [2.0]]),
        "wasm-core-sdk": record("wasm-core-sdk", "binding", "JavaScript",
                                [{"class": "n4m:models.pls.pcr"}], wasm, [1.0, 2.0]),
    }
    runs = [{"id": key, "mode": "in-n4a", "role": value["run"]["role"], "runtime": value["run"]["runtime"],
             "archive": f"{CASE}/{key}.n4a"} for key, value in records.items()]
    runs.append({"id": "cpp-dev-release", "mode": "out-n4a", "role": "direct",
                 "runtime": {"build_profile": "dev-release"},
                 "outputs": [{"name": "prediction", "sample_ids": HELD_OUT, "values": PORTABLE}]})
    outputs = {key: {"outputs": value["result"]["outputs"]} for key, value in records.items()}
    outputs["cpp-dev-release"] = {"outputs": runs[-1]["outputs"]}
    column = {"outputs": [{**outputs["wasm-core-sdk"]["outputs"][0], "values": [[1.0], [2.0]]}]}
    comparisons = [
        {**compare(outputs["python-dev-release"], outputs["python-reference"], 1e-8,
                   "python-dev-release", "python-reference"), "comparison_kind": "pipeline_vs_reference"},
        {**compare(outputs["python-blas-on"], outputs["python-dev-release"], 1e-12,
                   "python-blas-on", "python-dev-release"), "comparison_kind": "pipeline_variant_vs_portable"},
        {**compare(column, outputs["python-dev-release"], 1e-12, "wasm-core-sdk", "python-dev-release"),
         "comparison_kind": "pipeline_binding_vs_portable"},
        {**compare(outputs["python-dev-release"], outputs["cpp-dev-release"], 1e-12,
                   "python-dev-release", "cpp-dev-release"), "comparison_kind": "binding_vs_standalone"},
    ]
    return {"id": CASE, "runs": runs, "comparisons": comparisons}, records


@pytest.fixture
def archives(monkeypatch):
    stored = {}

    def read(paths, sdk, node):
        return [deepcopy(stored[path.stem]) for path in paths]

    monkeypatch.setattr(matched_route_evidence, "read_archives", read)
    return stored


def test_matched_prediction_rows_come_from_the_receipt(archives, tmp_path):
    case, records = prediction_case()
    archives.update(records)
    verified = verify_matched_case(tmp_path, METHOD, case, tmp_path, "node")
    scenario, item = matched_pair(verified, METHOD, CASE)

    assert scenario["native"]["name"] == "n4m (Python SDK)"
    assert scenario["native"]["referenceDelta"]["tolerance"] == 1e-8
    assert scenario["reference"]["name"] == "scikit-learn"
    names = [(row["implementationType"], row.get("bindingRoute")) for row in scenario["variants"]]
    assert names == [("build", None), ("binding", "js_wasm")]
    assert len(item["variantArchives"]) == len(scenario["variants"])
    assert item["wasmReplay"].endswith("/wasm-core-sdk.n4a")
    assert item["comparison"]["value"] == case["comparisons"][0]["value"]
    # The standalone C++ operand stays a separate control, never a catalog row.
    assert [row["right"] for row in item["directControls"]["comparisons"]] == ["cpp-dev-release"]
    assert "Separate controls 1/1 pass" in scenario["native"]["note"]
    assert "3 fit + 2 held-out × 2 · 1 response" in scenario["label"]


def test_tampered_receipt_value_is_rejected(archives, tmp_path):
    case, records = prediction_case()
    archives.update(records)
    case["comparisons"][1]["value"] = 0.0
    with pytest.raises(ValueError, match="differs from the archived outputs"):
        verify_matched_case(tmp_path, METHOD, case, tmp_path, "node")


def test_archive_from_another_dataset_is_rejected(archives, tmp_path):
    case, records = prediction_case()
    records["python-reference"]["datasetSha256"] = "e" * 64
    archives.update(records)
    with pytest.raises(ValueError, match="different datasets"):
        verify_matched_case(tmp_path, METHOD, case, tmp_path, "node")


def test_refresh_host_keeps_the_native_receipt_and_timing(tmp_path, monkeypatch):
    preview, staging, host_root = (tmp_path / name for name in ("preview", "staging", "host"))
    source = preview / METHOD / CASE
    source.mkdir(parents=True)
    baseline = source / "python-dev-release.n4a"
    baseline.write_bytes(b"baseline")
    control = source / "cpp-native.n4a"
    control.write_bytes(b"native")
    new_host = host_root / CASE / "rust-core-dynamic-dev-release.n4a"
    new_host.parent.mkdir(parents=True)
    new_host.write_bytes(b"new host")
    run = {"mode": "in-n4a", "id": new_host.stem, "archive": f"{CASE}/{new_host.name}"}
    old = {"case": {"runs": [{"mode": "in-n4a", "archive": f"{CASE}/{baseline.name}"}]},
           "hosts": [], "replays": [], "hardware": None}
    receipt = source / stage_spectral_sdk_preview.MATCHED_RECEIPT
    receipt.write_text(json.dumps(old))
    shutil.copytree(preview, staging, copy_function=os.link)
    primary = {"native": f"{METHOD}/{CASE}/{baseline.name}", "reference": "reference", "comparison": {"value": 0.0}}
    item = {**primary, "id": CASE, "matchedReceipt": f"{METHOD}/{CASE}/{receipt.name}",
            "cppNative": {"archive": f"{METHOD}/{CASE}/{control.name}"}}
    scenario = {"id": CASE, "native": {"milliseconds": 0.27}, "variants": []}
    methods = {METHOD: {"cases": [item], "scenarios": [scenario]}}
    companion = {"id": CASE, "runs": [run],
                 "comparisons": [{"right_archive_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest()}]}
    hosts = {companion["comparisons"][0]["right_archive_sha256"]: [(host_root, METHOD, companion)]}
    new_link = {"path": f"{METHOD}/{CASE}/{new_host.name}"}
    monkeypatch.setattr(stage_spectral_sdk_preview, "verify_matched_case", lambda *args: {})
    monkeypatch.setattr(stage_spectral_sdk_preview, "project_matched",
                        lambda *args: ({"variants": [{"name": "Rust"}]}, {**primary, "variantArchives": [new_link]}))
    with ThreadPoolExecutor() as executor:
        assert stage_spectral_sdk_preview.refresh_matched_hosts(
            preview, staging, methods, hosts, tmp_path, "node", executor,
        ) == 1
    assert json.loads(receipt.read_bytes()) == old
    assert scenario["native"]["milliseconds"] == 0.27
    assert scenario["variants"] == [{"name": "Rust"}]
    assert (staging / item["cppNative"]["archive"]).read_bytes() == b"native"
    assert (staging / new_link["path"]).read_bytes() == b"new host"


def test_archived_host_stage_keeps_receipt_paths_for_multiple_cases(tmp_path, monkeypatch):
    preview, receipts = tmp_path / "preview", tmp_path / "receipts"
    cases, scenarios, hosts = [], [], {}
    for identifier in ("first", "second"):
        folder = preview / METHOD / identifier
        folder.mkdir(parents=True)
        native = folder / "python-binding.n4a"
        native.write_bytes(identifier.encode())
        host = receipts / identifier / "r-sdk-role-pipeline.n4a"
        host.parent.mkdir(parents=True)
        host.write_bytes(b"R")
        cases.append({"id": identifier, "kind": "spectra", "native": native.relative_to(preview).as_posix()})
        scenarios.append({"id": identifier})
        hosts[hashlib.sha256(native.read_bytes()).hexdigest()] = [(receipts, METHOD, {
            "id": identifier, "runs": [{"mode": "in-n4a", "id": host.stem,
                                        "archive": host.relative_to(receipts).as_posix()}],
            "comparisons": [{"left_archive_sha256": hashlib.sha256(native.read_bytes()).hexdigest()}],
        })]
    monkeypatch.setattr(stage_spectral_sdk_preview, "matched_sources", lambda *args: ([], hosts, {}))
    monkeypatch.setattr(stage_spectral_sdk_preview, "read_archives", lambda paths, sdk, node: [{} for _ in paths])
    monkeypatch.setattr(stage_spectral_sdk_preview, "spectral_host_rows",
                        lambda *args: ([{"bindingRoute": "r"}], [{"path": "binding.n4a"}]))
    methods = {METHOD: {"cases": cases, "scenarios": scenarios}}
    assert stage_spectral_sdk_preview.stage_spectral_hosts(preview, methods, [receipts], tmp_path, "node") == 2
    for case in cases:
        root = preview / METHOD / case["id"]
        assert (root / case["id"] / "r-sdk-role-pipeline.n4a").read_bytes() == b"R"
        assert case["spectralHostReceipt"] == (root / "spectral-hosts.json").relative_to(preview).as_posix()
        assert (preview / case["spectralHostReceipt"]).is_file()


def test_read_runs_reads_only_archives_that_are_not_preopened(archives, tmp_path, monkeypatch):
    case, records = prediction_case()
    archives.update(records)
    reads, stored_read = [], matched_route_evidence.read_archives

    def counting(paths, sdk, node):
        reads.append([path.stem for path in paths])
        return stored_read(paths, sdk, node)

    monkeypatch.setattr(matched_route_evidence, "read_archives", counting)
    sealed = [run["id"] for run in case["runs"] if run["mode"] == "in-n4a"]

    def key(name):
        return (tmp_path / CASE / f"{name}.n4a").resolve()

    _, fresh = read_runs(tmp_path, METHOD, case, tmp_path, "node")
    assert reads == [sealed]  # by default one Core read covers the scope

    preopened = deepcopy(records["python-reference"])
    _, mixed = read_runs(tmp_path, METHOD, case, tmp_path, "node",
                         MappingProxyType({key("python-reference"): preopened}))
    assert reads[1:] == [[name for name in sealed if name != "python-reference"]]
    assert mixed["python-reference"] is preopened and mixed["wasm-core-sdk"] == fresh["wasm-core-sdk"]

    everything = MappingProxyType({key(name): deepcopy(records[name]) for name in sealed})
    read_runs(tmp_path, METHOD, case, tmp_path, "node", everything)
    assert reads[2:] == [[]]  # nothing left for Core to read

    tampered = deepcopy(records["python-reference"])
    tampered["run"]["runtime"] = {**tampered["run"]["runtime"], "python": "0.0.0"}
    with pytest.raises(ValueError, match="archive differs from the receipt run"):
        read_runs(tmp_path, METHOD, case, tmp_path, "node", MappingProxyType({key("python-reference"): tampered}))


def test_host_receipt_hands_its_preopened_records_to_read_runs(tmp_path, monkeypatch):
    seen = []

    def stop(*args):
        seen.append(args)
        raise RuntimeError("stop")

    monkeypatch.setattr(matched_route_evidence, "read_runs", stop)
    opened = MappingProxyType({})
    with pytest.raises(RuntimeError, match="stop"):
        verify_host_receipt(tmp_path, METHOD, {}, {}, tmp_path, "node", opened)
    with pytest.raises(RuntimeError, match="stop"):
        verify_host_receipt(tmp_path, METHOD, {}, {}, tmp_path, "node")
    assert seen[0][-1] is opened and len(seen[1]) == 6


def test_primary_archive_prefers_its_preopened_record(tmp_path, monkeypatch):
    archive, fresh = tmp_path / "python-binding.n4a", []
    monkeypatch.setattr(stage_spectral_sdk_preview, "read_archive",
                        lambda path, sdk, node: fresh.append(path) or {"read": True})
    record = {"opened": True}
    read = stage_spectral_sdk_preview._read_primary
    assert read(archive, tmp_path, "node", MappingProxyType({archive.resolve(): record})) is record
    assert fresh == []
    assert read(archive, tmp_path, "node", None) == read(archive, tmp_path, "node", MappingProxyType({})) == {"read": True}
    assert fresh == [archive] * 2


def test_archived_host_stage_opens_each_case_in_one_core_read(tmp_path, monkeypatch):
    preview, receipts = tmp_path / "preview", tmp_path / "receipts"
    cases, scenarios, hosts = [], [], {}
    for identifier in ("first", "second"):
        folder = preview / METHOD / identifier
        folder.mkdir(parents=True)
        native = folder / "python-binding.n4a"
        native.write_bytes(identifier.encode())
        digest = hashlib.sha256(native.read_bytes()).hexdigest()
        (receipts / identifier).mkdir(parents=True)
        runs = []
        for name in ("r-sdk-role-pipeline", "js-wasm-role-pipeline"):
            (receipts / identifier / f"{name}.n4a").write_bytes(b"host")
            runs.append({"mode": "in-n4a", "id": name, "archive": f"{identifier}/{name}.n4a"})
        cases.append({"id": identifier, "kind": "spectra", "native": native.relative_to(preview).as_posix()})
        scenarios.append({"id": identifier})
        hosts[digest] = [(receipts, METHOD, {"id": identifier, "runs": runs,
                                             "comparisons": [{"left_archive_sha256": digest}]})]
    reads, handed = [], []

    def read(paths, sdk, node):
        reads.append(list(paths))
        return [{"archive": path.name} for path in paths]

    def verify(stage, method, item, scopes, sdk, node, opened=None):
        handed.append(opened)
        return [{"bindingRoute": "r"}], [{"path": "binding.n4a"}]

    monkeypatch.setattr(stage_spectral_sdk_preview, "matched_sources", lambda *args: ([], hosts, {}))
    monkeypatch.setattr(stage_spectral_sdk_preview, "read_archives", read)
    monkeypatch.setattr(stage_spectral_sdk_preview, "spectral_host_rows", verify)
    methods = {METHOD: {"cases": cases, "scenarios": scenarios}}
    assert stage_spectral_sdk_preview.stage_spectral_hosts(preview, methods, [receipts], tmp_path, "node") == 2
    for case, paths, opened in zip(cases, reads, handed, strict=True):
        root = preview / METHOD / case["id"]
        assert paths == [root / "python-binding.n4a", root / case["id"] / "r-sdk-role-pipeline.n4a",
                         root / case["id"] / "js-wasm-role-pipeline.n4a"]
        assert list(opened) == [path.resolve() for path in paths]
        assert [record["archive"] for record in opened.values()] == [path.name for path in paths]
        with pytest.raises(TypeError):
            opened[paths[0].resolve()] = {}


def test_spectral_pair_keeps_its_elementwise_rule(archives, tmp_path):
    spectra = [[1.0, 2.0], [3.0, 4.0]]
    native = record("python-binding-dev-release", "binding", "Python",
                    [{"operator": "n4m.roles.SavitzkyGolay"}], {**PYTHON, "build_profile": "dev-release"}, spectra,
                    name="spectra")
    reference = record("python-reference", "reference", "Python",
                       [{"operator": "scipy.signal.savgol_filter"}], {**PYTHON, "scipy": "1.17.1"},
                       [[1.0, 2.0], [3.0, 4.0 + 1e-7]], name="spectra")
    for row in (native, reference):
        row["result"]["outputs"][0].update(axis=[1, 2], axis_unit="index", dtype="float32")
    archives.update({"python-binding-dev-release": native, "python-reference": reference})
    runs = {key: {"outputs": value["result"]["outputs"]} for key, value in archives.items()}
    tolerance = {"rtol": 2.0**-23, "atol": 1e-11}
    case = {"id": CASE, "runs": [
        {"id": key, "mode": "in-n4a", "role": value["run"]["role"], "runtime": value["run"]["runtime"],
         "archive": f"{CASE}/{key}.n4a"} for key, value in archives.items()],
        "comparisons": [edge(runs, "python-binding-dev-release", "python-reference",
                             "sdk_binding_vs_sdk_reference", tolerance)]}
    verified = verify_matched_case(tmp_path, METHOD, case, tmp_path, "node")
    scenario, item = matched_pair(verified, METHOD, CASE)

    assert scenario["comparisonProtocol"] == "matched-sdk-spectra-routes-v1"
    assert "tolerance" not in scenario["native"]["referenceDelta"]
    assert item["tolerance"] == 1e-11 and item["relativeTolerance"] == 2.0**-23
    assert item["comparison"]["value"] == pytest.approx(1e-7)
    assert "elementwise" in scenario["basisNote"]
    assert stage_spectral_sdk_preview.MATCHED_PROTOCOLS["spectra"] == scenario["comparisonProtocol"]
