"""Check that matched-route receipts are verified from their archives and projected without new comparisons."""

import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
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


def test_two_wasm_archives_cannot_claim_a_cases_default_replay(archives, tmp_path):
    case, records = prediction_case()
    extra = "wasm-second-sdk"
    records[extra] = {**records["wasm-core-sdk"], "sha256": f"{extra}-sha"}
    original = next(row for row in case["runs"] if row["id"] == "wasm-core-sdk")
    case["runs"].append({**original, "id": extra, "archive": f"{CASE}/{extra}.n4a"})
    replay = next(row for row in case["comparisons"] if row["left"] == "wasm-core-sdk")
    case["comparisons"].append({**replay, "left": extra})
    archives.update(records)
    verified = verify_matched_case(tmp_path, METHOD, case, tmp_path, "node")
    with pytest.raises(ValueError, match=r"multiple archives claim the default Core WASM replay: .*wasm-second-sdk"):
        matched_pair(verified, METHOD, CASE)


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


@pytest.mark.parametrize("reference_matches", [True, False])
def test_staging_cpp_operands_requires_the_measured_archive_pair(tmp_path, reference_matches):
    raw, campaign = (tmp_path / name for name in ("raw", "campaign"))
    folder = Path(METHOD) / CASE
    native, reference, cpp = (str(folder / name) for name in ("native.n4a", "reference.n4a", "cpp.n4a"))
    (raw / folder).mkdir(parents=True)
    (campaign / folder).mkdir(parents=True)
    (raw / native).write_bytes(b"matched binding")
    (raw / reference).write_bytes(b"reference" if reference_matches else b"a different recording")
    (campaign / cpp).write_bytes(b"measured C++")
    target = {"id": CASE, "native": native, "reference": reference}
    receipt = {"archive": cpp, "sourceArchiveSha256": hashlib.sha256(b"matched binding").hexdigest(),
               "referenceArchiveSha256": hashlib.sha256(b"reference").hexdigest()}
    (campaign / "index.json").write_text(json.dumps({METHOD: {"cases": [{**target, "cppNative": receipt}]}}))
    catalog = {METHOD: {"cases": [target]}}

    if reference_matches:
        assert stage_spectral_sdk_preview.stage_cpp_pipeline_replays(raw, catalog, [campaign]) == 1
        assert target["cppNative"] == receipt and (raw / cpp).read_bytes() == b"measured C++"
    else:
        with pytest.raises(ValueError, match="reference archive changed"):
            stage_spectral_sdk_preview.stage_cpp_pipeline_replays(raw, catalog, [campaign])
        assert "cppNative" not in target and not (raw / cpp).exists()


def test_refresh_host_keeps_native_receipt_timing_and_independent_library(tmp_path, monkeypatch):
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
    primary = {"kind": "prediction", "native": f"{METHOD}/{CASE}/{baseline.name}",
               "reference": "reference", "comparison": {"value": 0.0}}
    cuda_link = {"path": f"{METHOD}/{CASE}/python-cuda-on.n4a"}
    cuda_variant = {"name": "CUDA", "implementationType": "build"}
    item = {**primary, "id": CASE, "matchedReceipt": f"{METHOD}/{CASE}/{receipt.name}",
            "cppNative": {"archive": f"{METHOD}/{CASE}/{control.name}"},
            "buildConformance": [{"archive": cuda_link["path"]}], "variantArchives": [cuda_link]}
    scenario = {"id": CASE, "native": {"milliseconds": 0.27}, "variants": [cuda_variant]}
    methods = {METHOD: {"cases": [item], "scenarios": [scenario]}}
    companion = {"id": CASE, "runs": [run],
                 "comparisons": [{"right_archive_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest()}]}
    hosts = {companion["comparisons"][0]["right_archive_sha256"]: [(host_root, METHOD, companion)]}
    new_link = {"path": f"{METHOD}/{CASE}/{new_host.name}"}
    library = {"name": "pls", "referenceCheck": "pass"}
    independent = {"name": "ikpls", "referenceCheck": "pass"}
    independent_link = {"path": f"{METHOD}/{CASE}/ikpls.n4a"}
    (staging / independent_link["path"]).write_bytes(b"independent library")
    item["libraryArchives"] = [independent_link]
    scenario["libraries"] = [independent]
    monkeypatch.setattr(stage_spectral_sdk_preview, "verify_matched_case", lambda *args: {})
    monkeypatch.setattr(stage_spectral_sdk_preview, "project_matched",
                        lambda *args: ({"variants": [{"name": "Rust"}], "libraries": [library]},
                                       {**primary, "variantArchives": [new_link], "libraryArchives": [new_link]}))

    def restore_library(stage, method, case, scenario, sdk, node):
        assert stage == staging and method == METHOD
        assert (stage / independent_link["path"]).read_bytes() == b"independent library"
        case["libraryArchives"].append(independent_link)
        scenario["libraries"].append(independent)

    monkeypatch.setattr(stage_spectral_sdk_preview, "project_matched_prediction_slots", restore_library)
    with ThreadPoolExecutor() as executor:
        assert stage_spectral_sdk_preview.refresh_matched_hosts(
            preview, staging, methods, hosts, tmp_path, "node", executor,
        ) == 1
    assert json.loads(receipt.read_bytes()) == old
    assert scenario["native"]["milliseconds"] == 0.27
    assert scenario["variants"] == [{"name": "Rust"}, cuda_variant]
    assert item["variantArchives"] == [new_link, cuda_link]
    # A refreshed host that is a third-party library run also fills the library rows and their archive links.
    assert scenario["libraries"] == [library, independent]
    assert item["libraryArchives"] == [new_link, independent_link]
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
        previous = folder / identifier / "octave-sdk.n4a"
        previous.parent.mkdir()
        previous.write_bytes(b"existing host")
        receipt = folder / "spectral-hosts.json"
        receipt.write_text(json.dumps([[folder.relative_to(preview).as_posix(), {
            "id": identifier, "runs": [{"mode": "in-n4a", "id": previous.stem, "archive": f"{identifier}/{previous.name}"}],
        }]]))
        cases.append({"id": identifier, "kind": "spectra", "native": native.relative_to(preview).as_posix(),
                      "spectralHostReceipt": receipt.relative_to(preview).as_posix()})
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
        assert paths == [root / "python-binding.n4a", root / case["id"] / "octave-sdk.n4a",
                         root / case["id"] / "r-sdk-role-pipeline.n4a",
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


def test_open_archives_are_bounded_read_once_and_immutable(tmp_path, monkeypatch):
    reads = []

    def read(paths, sdk, node):
        reads.append([path.name for path in paths])
        return [{"archive": path.name} for path in paths]

    monkeypatch.setattr(stage_spectral_sdk_preview, "read_archives", read)
    chunk = stage_spectral_sdk_preview.ARCHIVE_CHUNK
    names = [f"{index}.n4a" for index in range(2 * chunk + 1)]
    listed = [tmp_path / name for name in names] + [tmp_path / names[0], tmp_path / "other" / ".." / names[1]]
    opened = stage_spectral_sdk_preview.open_archives(listed, tmp_path, "node")
    assert [len(paths) for paths in reads] == [chunk, chunk, 1]  # bounded; a path listed twice is read once
    assert [path.name for path in opened] == names
    assert opened[(tmp_path / names[chunk]).resolve()] == {"archive": names[chunk]}
    with pytest.raises(TypeError):
        opened[tmp_path] = {}
    assert not stage_spectral_sdk_preview.open_archives([], tmp_path, "node") and len(reads) == 3  # no Core process


def spectral_record(role, operator, values=((1.0, 2.0),)):
    runtime = {"methods_version": "1.6.0", "sdk_version": "1.4.15", "python": "3.11.15", "scipy": "1.17.1"}
    output = {"name": "spectra", "axis": [1.0, 2.0], "axis_unit": "index", "sample_ids": ["a"], "shape": [1, 2],
              "values": [list(row) for row in values]}
    return {"run": {"method": METHOD, "scenario": "case", "role": role, "runtime": runtime}, "datasetSha256": DATASET,
            "recipe": {"language": "Python", "pipeline": [{"operator": operator}]}, "result": {"outputs": [output]}}


def test_spectral_pair_projects_from_preopened_records_without_another_core_read(tmp_path, monkeypatch):
    monkeypatch.setattr(stage_spectral_sdk_preview, "read_archive",
                        lambda path, *_: pytest.fail(f"{path.name} was read again"))
    directory = tmp_path / METHOD
    pair = {"binding": spectral_record("binding", "n4m.roles.SavitzkyGolay"),
            "reference": spectral_record("reference", "scipy.signal.savgol_filter")}
    opened = MappingProxyType({(directory / "case" / f"python-{role}.n4a").resolve(): record
                               for role, record in pair.items()})
    case = {"id": "case", "runs": [], "comparisons": [{"atol": 1e-9, "rtol": 0, "max_abs_error": 0.0}]}
    scenario, item = stage_spectral_sdk_preview.spectral_pair(directory, METHOD, case, tmp_path, "node", opened)
    assert item["native"] == f"{METHOD}/case/python-binding.n4a" and scenario["native"]["referenceCheck"] == "pass"
    # An archive the batch did not hold is still read, one at a time, as before.
    fresh = []
    monkeypatch.setattr(stage_spectral_sdk_preview, "read_archive", lambda path, *_: fresh.append(path.name) or pair["reference"])
    stage_spectral_sdk_preview.spectral_pair(directory, METHOD, case, tmp_path, "node", MappingProxyType(
        {(directory / "case" / "python-binding.n4a").resolve(): pair["binding"]}))
    assert fresh == ["python-reference.n4a"]


CLAIM = f"{METHOD}/case"
LIBRARY = [{"label": "lib", "path": f"{CLAIM}/lib-ref.n4a"}]


def staged_spectral_claim(tmp_path, monkeypatch, *, folder=CLAIM, archive="grp/r-sdk.n4a", third="case/lib-ref.n4a",
                          receipt_id="case", link=None):
    """A staged claim with one sealed host replay and one third-party run; returns its verifier and Core's reads."""
    (tmp_path / CLAIM).mkdir(parents=True, exist_ok=True)
    host = {"id": "host", "runs": [{"id": "r-sdk", "mode": "in-n4a", "archive": archive},
                                   {"id": "control", "mode": "out-n4a", "outputs": [{}]}]}
    receipt = {"id": receipt_id, "runs": [{"id": "lib-ref", "role": "third_party", "mode": "in-n4a", "archive": third}]}
    (tmp_path / METHOD / "comparison-index.json").write_text(json.dumps({"cases": [receipt]}))
    (tmp_path / CLAIM / "spectral-hosts.json").write_text(json.dumps([[folder, host]]))
    comparison = {"metric": "m", "value": 0.0, "status": "pass"}
    case = {"id": receipt_id, "kind": "spectra", "language": "Python", "comparison": comparison,
            "native": f"{CLAIM}/python-binding.n4a", "reference": f"{CLAIM}/python-reference.n4a",
            "libraryArchives": [{"label": "lib", "path": link or LIBRARY[0]["path"]}],
            "spectralHostReceipt": f"{CLAIM}/spectral-hosts.json", "variantArchives": [{"path": "p"}]}
    scenario = {"id": receipt_id, "variants": [{"name": "row"}], "libraries": [],
                "native": {"referenceDelta": {"value": 0.0}}}
    reads, handed = [], []

    def read(paths, sdk, node):
        reads.append(list(paths))
        return [{} for _ in paths]

    def host_rows(stage, method, item, hosts, sdk, node, opened=None):
        handed.append(opened)
        return [{"name": "row"}], [{"path": "p"}]

    def pair(directory, method, receipt, sdk, node, opened=None):
        handed.append(opened)
        return ({"native": {"referenceDelta": {"value": 0.0}}, "libraries": []},
                {"comparison": comparison, "libraryArchives": LIBRARY})

    monkeypatch.setattr(stage_spectral_sdk_preview, "read_archives", read)
    monkeypatch.setattr(stage_spectral_sdk_preview, "spectral_host_rows", host_rows)
    monkeypatch.setattr(stage_spectral_sdk_preview, "spectral_pair", pair)

    def verify():
        with ThreadPoolExecutor(max_workers=1) as executor:
            stage_spectral_sdk_preview.verify_preview_results(
                tmp_path, {METHOD: {"cases": [case], "scenarios": [scenario]}}, tmp_path, "node", executor)

    return verify, reads, handed


def test_a_spectral_claim_is_opened_by_one_core_read_and_handed_to_both_checks(tmp_path, monkeypatch):
    verify, reads, handed = staged_spectral_claim(tmp_path, monkeypatch)
    verify()
    assert reads == [[(tmp_path / path).resolve() for path in (
        f"{CLAIM}/python-binding.n4a", f"{CLAIM}/grp/r-sdk.n4a", f"{CLAIM}/python-reference.n4a",
        f"{CLAIM}/lib-ref.n4a")]]
    assert handed[0] is handed[1] and list(handed[0]) == reads[0]


@pytest.mark.parametrize(("unsafe", "refusal"), [
    ({"folder": "/elsewhere"}, "invalid build archive directory"),
    ({"folder": f"{CLAIM}/../../elsewhere"}, "invalid build archive directory"),
    ({"archive": "../elsewhere/r-sdk.n4a"}, r"archive must be <case directory>/<run id>\.n4a"),
    ({"archive": "/elsewhere/r-sdk.n4a"}, r"archive must be <case directory>/<run id>\.n4a"),
    ({"archive": "grp/other.n4a"}, r"archive must be <case directory>/<run id>\.n4a"),
    ({"third": "../elsewhere/lib-ref.n4a"}, "invalid third-party archive path"),
    ({"receipt_id": "../elsewhere"}, "Invalid filesystem identifier"),
])
def test_an_unadmitted_spectral_path_is_refused_before_any_core_read(tmp_path, monkeypatch, unsafe, refusal):
    verify, reads, handed = staged_spectral_claim(tmp_path, monkeypatch, **unsafe)
    with pytest.raises(ValueError, match=refusal):
        verify()
    assert reads == [] and handed == []  # not even the claim's admitted archives are opened


def test_a_spectral_claim_never_follows_a_catalog_link_outside_the_stage(tmp_path, monkeypatch):
    verify, reads, _ = staged_spectral_claim(tmp_path, monkeypatch, link="../../elsewhere/lib.n4a")
    with pytest.raises(ValueError, match="comparison rows differ from their archives"):
        verify()
    (opened,) = reads
    assert opened and all(path.is_relative_to(tmp_path.resolve()) for path in opened)
    assert not any(path.name == "lib.n4a" for path in opened)


def test_wasm_replay_runtime_opens_bounded_chunks_and_names_the_failing_archive(tmp_path, monkeypatch):
    assets = {"coreSdkModuleSha256": "core/src/index.js", "coreWasmModuleSha256": "core/native/nirs4all_core_wasm_native.js",
              "coreWasmSha256": "core/native/nirs4all_core_wasm_native_bg.wasm", "methodsModuleSha256": "methods/index.js",
              "methodsWasmSha256": "methods/n4m.wasm"}
    expected = {}
    for key, relative in assets.items():
        (tmp_path / "runtime" / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "runtime" / relative).write_bytes(key.encode())
        expected[key] = hashlib.sha256(key.encode()).hexdigest()
    chunk = stage_spectral_sdk_preview.ARCHIVE_CHUNK
    cases = [{"id": f"c{index}", "language": "Python", "wasmReplay": f"{METHOD}/c{index}/core-wasm-sdk.n4a"}
             for index in range(2 * chunk + 3)]
    reads = []

    def read(paths, sdk, node):
        reads.append(len(paths))
        return [{"run": {"runtime": dict(expected, **({"coreWasmSha256": "stale"} if path.parent.name == "c20" else {}))}}
                for path in paths]

    monkeypatch.setattr(stage_spectral_sdk_preview, "read_archives", read)
    catalog = {METHOD: {"cases": cases}}
    with ThreadPoolExecutor(max_workers=2) as executor, pytest.raises(
            ValueError, match=r"pcr/c20/core-wasm-sdk\.n4a: packaged WASM replay runtime differs"):
        stage_spectral_sdk_preview.verify_wasm_replay_runtime(tmp_path, catalog, tmp_path, "node", executor)
    assert sorted(reads) == [3, chunk, chunk]
