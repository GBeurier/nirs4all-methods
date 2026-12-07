import json
import os
import zipfile
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks.cross_binding import aggregate_staged_previews as aggregate
from benchmarks.cross_binding import wasm_replay_runtimes as runtimes

REVISION = "e" * 40
OLD_REVISION = "f" * 40
LIBRARY = "a" * 64
METHOD = "preprocessing.example.method"
WASM_RUNTIME = {"coreSdkModuleSha256": "1", "coreWasmModuleSha256": "2", "coreWasmSha256": "3",
                "methodsModuleSha256": "4", "methodsWasmSha256": "5"}


def package_runtime(root: Path, text: str) -> dict[str, str]:
    """Write the five assets of a packaged WASM runtime under ``root`` and return the digests a run on it records."""
    for asset in runtimes.ASSETS.values():
        (root / asset).parent.mkdir(parents=True, exist_ok=True)
        (root / asset).write_text(f"{text}:{asset}")
    return runtimes.asset_digests(root, text)


def wasm_stage(root: Path, case: str, measured: dict[str, str], **fields):
    return stage(root, case=case, language="JavaScript", runtime_dir=False,
                 binding={"run": {"runtime": {"library_revision": REVISION, **measured}}}, **fields)


def archive(path: Path, *, dataset="d1", recipe="r1", result="x1", run=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    run = {"mode": "in-n4a", "role": "binding", "runtime": {"library_revision": REVISION, "native_library_sha256": LIBRARY},
           **(run or {})}
    members = {"dataset.json": dataset, "recipe.json": recipe, "result.json": result, "run.json": json.dumps(run)}
    manifest = {"members": [{"path": name, "byte_length": len(text.encode()), "sha256": sha256(text.encode()).hexdigest()}
                            for name, text in members.items()]}
    with zipfile.ZipFile(path, "w") as container:  # a fixed entry time: two builds of one archive must be byte-identical
        for name, text in {"manifest.json": json.dumps(manifest), **members}.items():
            container.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), text)


def stage(root: Path, method=METHOD, case="c1", *, value=0.0, extra=None, binding=None, reference=None, runtime_dir=True, variants=0,
          scenario_fields=None, **fields):
    directory = root / method / case
    archive(directory / "python-binding.n4a", **(binding or {}))
    archive(directory / "python-reference.n4a", **{"run": {"role": "reference"}, **(reference or {})})
    case_row = {"id": case, "label": case, "kind": "spectra", "language": "Python", "native": f"{method}/{case}/python-binding.n4a",
                "reference": f"{method}/{case}/python-reference.n4a", "tolerance": 0.0,
                "comparison": {"metric": "m", "value": value, "status": "pass"}, **fields}
    scenario = {"id": case, "comparisonProtocol": "p-v1", "variants": [], "native": {"name": "n"}, "reference": {"name": "r"},
                **(scenario_fields or {})}
    for number in range(variants):
        archive(directory / f"host{number}.n4a", run={"role": "variant"})
        case_row.setdefault("variantArchives", []).append({"label": f"host{number}", "path": f"{method}/{case}/host{number}.n4a"})
        scenario["variants"].append({"name": f"host{number}"})
    for name, text in (extra or {}).items():
        (directory / name).write_text(text)
    index = json.loads((root / "index.json").read_text()) if (root / "index.json").exists() else {}
    entry = index.setdefault(method, {"name": method, "scenarios": [], "cases": []})
    entry["cases"].append(case_row)
    entry["scenarios"].append(scenario)
    (root / "index.json").write_text(aggregate.dump(index))
    if runtime_dir and not (root / "runtime").exists():
        (root / "runtime" / "core").mkdir(parents=True)
        (root / "runtime" / "core" / "marker.txt").write_text(root.name)
    return root


def run_merge(tmp_path, sources, **kwargs):
    loaded = [aggregate.Source(name, root) for name, root in sources]
    return aggregate.merge(loaded, kwargs.pop("runtime_from", sources[0][0]), tmp_path / "out", kwargs.pop("supersede", {}),
                           kwargs.pop("sums", {}), kwargs.pop("retire", None), kwargs.pop("reasons", None),
                           kwargs.pop("wasm_runtimes", None), kwargs.pop("link", False), kwargs.pop("adopt", None))


def test_procedure_receipt_can_only_append_routes_and_comparisons(tmp_path):
    before = tmp_path / "old" / aggregate.PROCEDURE_HOST_RECEIPT
    after = tmp_path / "new" / aggregate.PROCEDURE_HOST_RECEIPT
    before.parent.mkdir()
    after.parent.mkdir()
    old = {"id": "case", "runs": [{"id": "r-dag-binding"}], "comparisons": [{"status": "pass"}]}
    updated = {**old, "runs": [*old["runs"], {"id": "octave-dag-binding"}],
               "comparisons": [*old["comparisons"], {"status": "pass"}]}
    before.write_text(json.dumps(old))
    after.write_text(json.dumps(updated))
    assert aggregate.receipt_growth(before, after) == ["octave-dag-binding"]

    updated["comparisons"][0] = {"status": "fail"}
    after.write_text(json.dumps(updated))
    assert aggregate.receipt_growth(before, after) is None


def test_disjoint_sources_are_unioned_byte_for_byte(tmp_path):
    first = stage(tmp_path / "a", case="c1")
    second = stage(tmp_path / "b", method="other.method", case="c2")
    report, lineage = run_merge(tmp_path, [("a", first), ("b", second)])
    assert report["aggregate"]["cases"] == 2 and report["aggregate"]["cases_by_source"] == {"a": 1, "b": 1}
    assert report["overlaps"] == [] and report["decisions"] == {"identical": 0, "extension": 0, "adjudicated": 0, "retired": 0, "adopted": 0}
    out = tmp_path / "out"
    assert (out / METHOD / "c1" / "python-binding.n4a").read_bytes() == (first / METHOD / "c1" / "python-binding.n4a").read_bytes()
    assert (out / "runtime" / "core" / "marker.txt").read_text() == "a"
    checked = aggregate.verify(out, REVISION, {"portable": LIBRARY}, [OLD_REVISION], lineage)
    assert checked["ok"], checked["problems"]
    assert checked["archives"] == 4 and checked["lineage_files_checked"] == len(lineage)


def test_a_richer_later_staging_extends_the_earlier_one(tmp_path):
    first = stage(tmp_path / "a", extra={"spectral-hosts.json": "{}"})
    second = stage(tmp_path / "b", variants=2, extra={"spectral-hosts.json": '{"hosts": 2}'}, runtime_dir=False)
    second_case = json.loads((second / "index.json").read_text())[METHOD]["cases"][0]
    second_case["cppNative"] = {"archive": "x"}
    (second / "index.json").write_text(aggregate.dump({METHOD: {"name": METHOD, "scenarios": json.loads((second / "index.json").read_text())[METHOD]["scenarios"], "cases": [second_case]}}))
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)])
    (overlap,) = report["overlaps"]
    assert overlap["decision"] == "extension" and overlap["kept"] == "b" and "host0.n4a" in overlap["files_added"]
    assert json.loads((tmp_path / "out" / "index.json").read_text())[METHOD]["cases"][0]["cppNative"] == {"archive": "x"}
    assert report["aggregate"]["cases_by_source"] == {"b": 1}


def test_fold_binding_receipts_can_append_only_paired_runs_and_comparisons(tmp_path):
    primary = {"id": "python-sdk-methods", "role": "binding"}
    baseline = {"route": "r-sdk-native-split", "membership_differences": 0}
    binding = {"id": "rust-core-linked-fold-sdk", "role": "binding"}
    comparison = {"route": binding["id"], "membership_differences": 0}
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    before.write_text(json.dumps({"type": "folds", "case": {"id": "c", "runs": [primary],
                              "comparisons": [baseline]}, "hosts": []}))

    def updated(runs, comparisons):
        after.write_text(json.dumps({"type": "folds", "case": {"id": "c", "runs": runs,
                                    "comparisons": comparisons}, "hosts": []}))
        return aggregate.receipt_growth(before, after)

    assert updated([primary, binding], [baseline, comparison]) == [binding["id"]]
    assert updated([primary, binding], [baseline]) is None
    assert updated([primary, binding], [{**baseline, "membership_differences": 1}, comparison]) is None
    assert updated([primary, {**binding, "id": primary["id"]}], [baseline, {"route": primary["id"]}]) is None


def test_matched_prediction_receipt_can_add_standalone_runs(tmp_path):
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    sdk = {"id": "sdk", "role": "binding", "mode": "in-n4a"}
    reference = {"id": "reference", "role": "reference", "mode": "in-n4a"}
    original = {"left": "sdk", "right": "reference", "status": "pass"}
    runs = [sdk, reference]
    live = {"id": "live", "role": "reference", "mode": "out-n4a"}
    cpp = {"id": "cpp", "role": "direct", "mode": "out-n4a"}
    link = {"left": "reference", "right": "live"}
    direct = {"left": "cpp", "right": "live"}
    body = {"schema": "nirs4all-methods.matched-route-case.v1", "hosts": []}
    before.write_text(json.dumps({**body, "case": {"runs": runs, "comparisons": [original]}}))

    def updated(extra_runs, comparisons):
        after.write_text(json.dumps({**body, "case": {"runs": [*runs, *extra_runs], "comparisons": comparisons}}))
        return aggregate.receipt_growth(before, after)

    assert updated([live, cpp], [original, link, direct]) == ["cpp", "live"]
    assert updated([live, cpp], [original, link]) is None
    assert updated([live, cpp], [{**original, "status": "fail"}, link, direct]) is None
    assert updated([live, {**cpp, "id": "sdk"}], [original, link, direct]) is None


@pytest.mark.parametrize(("kind", "field", "filename"), [
    ("prediction", "predictionHostReceipt", "prediction-hosts.json"),
    ("selection", "selectionHostReceipt", "selection-hosts.json"),
    ("diagnostics", "diagnosticHostReceipt", "r-diagnostic-receipt.json"),
    ("diagnostics", "diagnosticProcedureHostReceipt", "dag-procedure-diagnostic-receipt.json"),
    ("retention", "retentionHostReceipt", "retention-hosts.json"),
])
def test_an_independent_host_receipt_can_extend_the_same_case(tmp_path, kind, field, filename):
    receipt = f"{METHOD}/c1/{filename}"
    first = stage(tmp_path / "a", kind=kind)
    second = stage(tmp_path / "b", kind=kind, runtime_dir=False, variants=1,
                   extra={filename: '[["scope", {}]]'}, **{field: receipt})
    report, lineage = run_merge(tmp_path, [("a", first), ("b", second)])
    assert report["overlaps"][0]["decision"] == "extension"
    assert (tmp_path / "out" / receipt).read_bytes() == (second / receipt).read_bytes()
    assert lineage[receipt]["source"] == "b"


def test_an_existing_prediction_host_receipt_cannot_disappear(tmp_path):
    receipt = f"{METHOD}/c1/prediction-hosts.json"
    first = stage(tmp_path / "a", kind="prediction", predictionHostReceipt=receipt,
                  extra={"prediction-hosts.json": '[["scope", {}]]'})
    second = stage(tmp_path / "b", kind="prediction", runtime_dir=False)
    with pytest.raises(aggregate.ConflictError, match="case field predictionHostReceipt is not preserved"):
        run_merge(tmp_path, [("a", first), ("b", second)])


@pytest.mark.parametrize("field", ["diagnosticBuilds", "partitionBuilds", "selectionBuilds"])
def test_cpu_build_receipts_extend_a_case_without_replacing_prior_evidence(tmp_path, field):
    portable = {"build": "dev-release", "comparison": {"status": "pass"}}
    accelerated = {"build": "blas-on", "comparison": {"status": "pass"}}
    first = stage(tmp_path / "a", **{field: [portable]})
    second = stage(tmp_path / "b", runtime_dir=False, **{field: [portable, accelerated]})

    report, _ = run_merge(tmp_path, [("a", first), ("b", second)])
    assert report["overlaps"][0]["decision"] == "extension"
    [retained] = json.loads((tmp_path / "out" / "index.json").read_bytes())[METHOD]["cases"]
    assert retained[field] == [portable, accelerated]
    with pytest.raises(aggregate.ConflictError, match=f"case field {field} is not preserved"):
        run_merge(tmp_path / "other", [("b", second), ("a", first)])


def test_direct_comparisons_can_be_added_to_a_matched_case(tmp_path):
    first = stage(tmp_path / "a", directControls={"operands": [], "comparisons": []})
    results = {"operands": [{"id": "cpp"}], "comparisons": [{"value": 0.0001, "status": "pass"}]}
    second = stage(tmp_path / "b", runtime_dir=False, directControls=results)
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)])
    assert report["overlaps"][0]["decision"] == "extension"
    [retained] = json.loads((tmp_path / "out" / "index.json").read_bytes())[METHOD]["cases"]
    assert retained["directControls"] == results


def test_a_direct_comparison_cannot_be_replaced_by_another_value(tmp_path):
    a = {"operands": [{"id": "cpp"}], "comparisons": [{"value": 0.0001, "status": "pass"}]}
    b = {"operands": [{"id": "cpp"}], "comparisons": [{"value": 0, "status": "pass"}]}
    first = stage(tmp_path / "a", directControls=a)
    second = stage(tmp_path / "b", runtime_dir=False, directControls=b)
    with pytest.raises(aggregate.ConflictError, match="case field directControls is not preserved"):
        run_merge(tmp_path, [("a", first), ("b", second)], supersede={f"{METHOD}/c1": "b"})


def test_an_identical_case_is_not_a_conflict(tmp_path):
    first, second = stage(tmp_path / "a"), stage(tmp_path / "b")
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)])
    assert [item["decision"] for item in report["overlaps"]] == ["identical"]


def test_competing_provenance_needs_an_explicit_adjudication(tmp_path):
    first = stage(tmp_path / "a", binding={"run": {"runtime": {"python": "3.11", "library_revision": REVISION}}})
    second = stage(tmp_path / "b", binding={"run": {"runtime": {"python": "3.14", "library_revision": REVISION}}})
    with pytest.raises(aggregate.ConflictError, match="--supersede"):
        run_merge(tmp_path, [("a", first), ("b", second)])
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)], supersede={f"{METHOD}/c1": "b"})
    (overlap,) = report["overlaps"]
    assert overlap["decision"] == "adjudicated" and overlap["kept"] == "b"
    assert overlap["differences"]["binding_files"] == ["python-binding.n4a"]


def test_adjudication_cannot_name_a_third_source_or_an_absent_pair(tmp_path):
    first = stage(tmp_path / "a", binding={"run": {"runtime": {"python": "3.11"}}})
    second = stage(tmp_path / "b", binding={"run": {"runtime": {"python": "3.14"}}})
    with pytest.raises(aggregate.ConflictError, match="neither"):
        run_merge(tmp_path, [("a", first), ("b", second)], supersede={f"{METHOD}/c1": "c"})
    separate = stage(tmp_path / "c", case="other")
    with pytest.raises(aggregate.ConflictError, match="not adjudicated"):
        run_merge(tmp_path, [("a", first), ("c", separate)], supersede={f"{METHOD}/other": "c"})


@pytest.mark.parametrize("changes", [{"dataset": "d2"}, {"recipe": "r2"}, {"result": "x2"}])
def test_a_different_dataset_recipe_or_result_is_never_adjudicated_away(tmp_path, changes):
    first = stage(tmp_path / "a")
    second = stage(tmp_path / "b", binding=changes)
    with pytest.raises(aggregate.ConflictError, match="disagree on dataset, recipe or result"):
        run_merge(tmp_path, [("a", first), ("b", second)], supersede={f"{METHOD}/c1": "b"})


def test_a_changed_scientific_claim_is_never_adjudicated_away(tmp_path):
    first = stage(tmp_path / "a", value=0.0)
    second = stage(tmp_path / "b", value=1e-3)
    with pytest.raises(aggregate.ConflictError, match="case field comparison differs"):
        run_merge(tmp_path, [("a", first), ("b", second)], supersede={f"{METHOD}/c1": "b"})


def test_recorded_source_checksums_are_enforced_before_anything_is_written(tmp_path):
    first = stage(tmp_path / "a")
    with pytest.raises(aggregate.ConflictError, match="recorded checksums"):
        run_merge(tmp_path, [("a", first)], sums={"a": {f"{METHOD}/c1/python-binding.n4a": "0" * 64}})
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.partial").exists()


def test_the_output_is_never_overwritten(tmp_path):
    first = stage(tmp_path / "a")
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        run_merge(tmp_path, [("a", first)])


def test_verify_reports_foreign_revisions_missing_files_and_forbidden_text(tmp_path):
    root = stage(tmp_path / "a", binding={"run": {"runtime": {"library_revision": OLD_REVISION}}})
    (root / METHOD / "c1" / "python-reference.n4a").unlink()
    report = aggregate.verify(root, REVISION, {}, [OLD_REVISION], None)
    assert not report["ok"]
    joined = "\n".join(report["problems"])
    assert "is not the candidate" in joined and "missing" in joined and "forbidden text" in joined
    assert report["forbidden_hits"] == {OLD_REVISION: 1}


def test_verify_reads_the_identity_each_host_records(tmp_path):
    root = stage(tmp_path / "a", binding={"run": {"runtime": {"methods_revision": OLD_REVISION, "methods_library_sha256": "b" * 64}}})
    report = aggregate.verify(root, REVISION, {"portable": LIBRARY}, [], None)
    joined = "\n".join(report["problems"])
    assert "methods_revision" in joined and "methods_library_sha256" in joined and not report["ok"]
    quiet = stage(tmp_path / "b", binding={"run": {"runtime": {}}})
    assert aggregate.verify(quiet, REVISION, {"portable": LIBRARY}, [], None)["archives_recording_no_n4m_identity"] == {"in-n4a/binding/None": 1}


def shutil_move_runtime(source: Path, target: Path):
    target.mkdir(exist_ok=True)
    for name in ("core", "methods"):
        os.replace(source / name, target / name)


def two_runtimes(tmp_path):
    """A source packaging a default runtime and one registered runtime ``second``, with a case measured on each."""
    default, second = package_runtime(tmp_path / "default", "default"), package_runtime(tmp_path / "second", "second")
    root = tmp_path / "a"
    wasm_stage(root, "c1", default)
    wasm_stage(root, "c2", second, wasmRuntime="second")
    shutil_move_runtime(tmp_path / "default", root / "runtime")
    runtimes.stage_runtimes(root, {"second": tmp_path / "second"})
    return root


def test_verify_routes_wasm_archives_with_the_owner_helper(tmp_path):
    root = two_runtimes(tmp_path)
    report = aggregate.verify(root, REVISION, {}, [], None)
    assert report["ok"], report["problems"]
    assert report["wasm_cases_by_runtime"] == {"runtime": 1, "second": 1}
    wasm_stage(root, "c3", WASM_RUNTIME)
    assert any("packaged WASM replay runtime differs from the measured runtime" in item
               for item in aggregate.verify(root, REVISION, {}, [], None)["problems"])


def test_merge_packages_the_runtimes_of_its_base_and_routes_every_wasm_archive_again(tmp_path):
    base = two_runtimes(tmp_path)
    later = wasm_stage(tmp_path / "b", "c3", runtimes.asset_digests(base / "runtimes" / "second", "second"), method="other.method")
    report, lineage = run_merge(tmp_path, [("a", base), ("b", later)])  # the later staging records no wasmRuntime
    out = tmp_path / "out"
    assert (out / "runtimes" / "second" / "core" / "src" / "index.js").is_file() and (out / "runtimes" / "index.json").is_file()
    assert report["wasm_cases_by_runtime"] == {"runtime": 1, "second": 2}
    cases = {case["id"]: case for entry in json.loads((out / "index.json").read_text()).values() for case in entry["cases"]}
    assert "wasmRuntime" not in cases["c1"] and cases["c2"]["wasmRuntime"] == cases["c3"]["wasmRuntime"] == "second"
    checked = aggregate.verify(out, REVISION, {}, [], lineage)
    assert checked["ok"], checked["problems"]


def test_a_wasm_archive_measured_on_an_unpackaged_runtime_refuses_the_merge_until_it_is_packaged(tmp_path):
    base = two_runtimes(tmp_path)
    third = package_runtime(tmp_path / "third", "third")
    later = wasm_stage(tmp_path / "b", "c3", third, method="other.method")
    with pytest.raises(aggregate.ConflictError, match="WASM replay runtimes"):
        run_merge(tmp_path, [("a", base), ("b", later)])
    assert not (tmp_path / "out").exists() and not (tmp_path / "out.partial").exists()
    report, lineage = run_merge(tmp_path, [("a", base), ("b", later)], wasm_runtimes={"third": tmp_path / "third"})
    assert report["wasm_cases_by_runtime"] == {"runtime": 1, "second": 1, "third": 1}
    assert aggregate.verify(tmp_path / "out", REVISION, {}, [], lineage)["ok"]


def test_the_derived_wasm_routing_is_not_a_conflict_between_two_stagings(tmp_path):
    base = two_runtimes(tmp_path)
    same = wasm_stage(tmp_path / "b", "c2", runtimes.asset_digests(base / "runtimes" / "second", "second"))  # routed by nobody
    report, _ = run_merge(tmp_path, [("a", base), ("b", same)])
    (overlap,) = report["overlaps"]
    assert overlap["decision"] == "identical"


def with_receipt(root: Path, *cases: str):
    (root / METHOD / "comparison-index.json").write_text(json.dumps({"method_id": METHOD, "cases": [{"id": case} for case in cases]}))
    return root


def test_a_case_with_a_matched_receipt_needs_no_comparison_receipt_beside_those_that_have_one(tmp_path):
    first = stage(tmp_path / "a", case="c1", extra={"matched-receipt.json": "{}"}, matchedReceipt=f"{METHOD}/c1/matched-receipt.json")
    with_receipt(stage(first, case="c2"), "c2")
    _, lineage = run_merge(tmp_path, [("a", first)])
    assert [case["id"] for case in json.loads((tmp_path / "out" / METHOD / "comparison-index.json").read_text())["cases"]] == ["c2"]
    assert aggregate.verify(tmp_path / "out", REVISION, {"portable": LIBRARY}, [], lineage)["ok"]


@pytest.mark.parametrize("kind", [None, "prediction"])
def test_paired_predictions_merge_beside_typed_observation_receipts(tmp_path, kind):
    prediction = stage(tmp_path / "predictions", case="c1", kind=kind)
    observations = with_receipt(stage(tmp_path / "observations", case="c2"), "c2")
    _, lineage = run_merge(tmp_path, [("prediction", prediction), ("observation", observations)])
    out = tmp_path / "out"
    indexed = json.loads((out / "index.json").read_bytes())[METHOD]["cases"]
    assert [row["id"] for row in indexed] == ["c1", "c2"]
    receipt = json.loads((out / METHOD / "comparison-index.json").read_bytes())
    assert receipt["cases"] == [{"id": "c2"}]
    assert aggregate.verify(out, REVISION, {"portable": LIBRARY}, [], lineage)["ok"]


def test_a_case_with_neither_receipt_beside_one_that_has_a_receipt_is_refused_before_anything_is_written(tmp_path):
    first = with_receipt(stage(stage(tmp_path / "a", case="c1"), case="c2"), "c1")
    with pytest.raises(aggregate.ConflictError, match="neither one nor a matched receipt"):
        run_merge(tmp_path, [("a", first)])
    assert not (tmp_path / "out.partial").exists()


def test_link_hardlinks_the_files_of_the_sources(tmp_path):
    first = stage(tmp_path / "a", extra={"note.json": "{}"})
    report, lineage = run_merge(tmp_path, [("a", first)], link=True)
    source, target = first / METHOD / "c1" / "python-binding.n4a", tmp_path / "out" / METHOD / "c1" / "python-binding.n4a"
    assert os.path.samefile(source, target) and report["files_placed"] == {"linked": 3, "copied": 0}
    assert aggregate.verify(tmp_path / "out", REVISION, {"portable": LIBRARY}, [], lineage)["ok"]


def result(*values, ids=("s1", "s2")):
    return json.dumps({"outputs": [{"name": "prediction", "sample_ids": list(ids), "values": [[value] for value in values]}],
                       "metrics": {"rmse": 1.0}})


def rerecorded(tmp_path, *, later_reference=None, later_binding=None, later_fields=None, later_scenario=None, tolerance=1e-8):
    """The same scenario twice: the later one re-recorded in another interpreter (versions and elapsed time move)."""
    claim = {"metric": "rmse_rel", "status": "pass", "left": "binding", "right": "reference", "tolerance": tolerance}
    environment = {"runtime": {"library_revision": REVISION, "python": "3.11.15", "scikit_learn": "1.9.1", "elapsed_ms": 1.0}}
    first = stage(tmp_path / "a", binding={"result": result(1.0, 2.0), "run": environment},
                  reference={"result": result(1.0, 2.0), "run": {"role": "reference", **environment}},
                  comparison={**claim, "value": 1.0e-14},
                  scenario_fields={"native": {"name": "n", "referenceDelta": 1.0e-14}, "reference": {"name": "r", "version": "1.9.1"}})
    later = {"runtime": {"library_revision": REVISION, "python": "3.11.14", "scikit_learn": "1.4.2", "elapsed_ms": 9.0}}
    second = stage(tmp_path / "b", binding={"result": result(1.0, 2.0), "run": later, **(later_binding or {})},
                   reference={"result": result(1.0, 2.0 + 1e-15), "run": {"role": "reference", **later}, **(later_reference or {})},
                   scenario_fields={"native": {"name": "n", "referenceDelta": 1.1e-14}, "reference": {"name": "r", "version": "1.4.2"},
                                    **(later_scenario or {})},
                   **{"comparison": {**claim, "value": 1.1e-14}, **(later_fields or {})})
    return first, second


def test_a_rerecorded_scenario_is_replaced_only_by_an_explicit_documented_retirement(tmp_path):
    libraries = [{"name": "multiblock", "externalWarning": True}]
    first, second = rerecorded(tmp_path, later_scenario={"libraries": libraries})
    with pytest.raises(aggregate.ConflictError):
        run_merge(tmp_path, [("a", first), ("b", second)], supersede={f"{METHOD}/c1": "b"})
    with pytest.raises(aggregate.ConflictError, match="written reason"):
        run_merge(tmp_path, [("a", first), ("b", second)], retire={f"{METHOD}/c1": "b"})
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)], retire={f"{METHOD}/c1": "b"},
                          reasons={f"{METHOD}/c1": "pinned reference runtime"})
    (overlap,) = report["overlaps"]
    assert report["decisions"]["retired"] == 1 and overlap["decision"] == "retired" and overlap["kept"] == "b"
    assert overlap["reason"] == "pinned reference runtime" and overlap["reference_result"]["max_abs_difference"] == pytest.approx(1e-15, rel=0.1)
    assert overlap["environment_changes"]["native"] == {"python": ["3.11.15", "3.11.14"], "scikit_learn": ["1.9.1", "1.4.2"]}
    assert overlap["comparison"][0]["value"] == 1.0e-14 and overlap["comparison"][1]["value"] == 1.1e-14
    assert overlap["scenario_changes"] == {"reference.version": ["1.9.1", "1.4.2"], "native.referenceDelta": [1.0e-14, 1.1e-14]}
    assert report["aggregate"]["cases_by_source"] == {"b": 1}
    out = json.loads((tmp_path / "out" / "index.json").read_bytes())
    assert out[METHOD]["scenarios"][0]["libraries"] == libraries


@pytest.mark.parametrize("change, message", [
    ({"later_binding": {"dataset": "d2"}}, "native dataset.json differs"),
    ({"later_binding": {"recipe": "r2"}}, "native recipe.json differs"),
    ({"later_binding": {"result": result(1.0, 3.0)}}, "native result.json differs"),
    ({"later_reference": {"dataset": "d2"}}, "reference dataset.json differs"),
    ({"later_reference": {"result": result(1.0, 2.1)}}, "outside the case tolerance"),
    ({"later_reference": {"result": result(1.0, 2.0, ids=("s1", "s9"))}}, "sample identities"),
    ({"later_fields": {"comparison": {"metric": "rmse_rel", "status": "fail", "left": "binding", "right": "reference",
                                      "tolerance": 1e-8, "value": 1.0}}}, "comparison claim differs"),
    ({"later_fields": {"outputKind": "other"}}, "case field outputKind differs"),
    ({"later_scenario": {"reference": {"name": "other", "version": "1.4.2"}}}, r"scenario field reference.\['name'\] differs"),
    ({"later_scenario": {"comparisonProtocol": "p-v2"}}, "comparison protocol differs"),
    ({"later_scenario": {"label": "x"}}, "scenario field label differs"),
])
def test_a_retirement_refuses_anything_but_the_same_measurement(tmp_path, change, message):
    first, second = rerecorded(tmp_path, **change)
    with pytest.raises(aggregate.ConflictError, match=message):
        run_merge(tmp_path, [("a", first), ("b", second)], retire={f"{METHOD}/c1": "b"}, reasons={f"{METHOD}/c1": "why"})


def test_a_retirement_must_name_a_real_difference_and_cannot_also_be_a_supersession(tmp_path):
    first, second = stage(tmp_path / "a"), stage(tmp_path / "b")
    with pytest.raises(aggregate.ConflictError, match="nothing to retire"):
        run_merge(tmp_path, [("a", first), ("b", second)], retire={f"{METHOD}/c1": "b"}, reasons={f"{METHOD}/c1": "why"})
    separate = stage(tmp_path / "c", case="other")
    with pytest.raises(aggregate.ConflictError, match="not retired"):
        run_merge(tmp_path, [("a", first), ("c", separate)], retire={f"{METHOD}/other": "c"}, reasons={f"{METHOD}/other": "why"})
    with pytest.raises(aggregate.ConflictError, match="both as retirement and supersession"):
        run_merge(tmp_path, [("a", first), ("b", second)], retire={f"{METHOD}/c1": "b"}, supersede={f"{METHOD}/c1": "b"})


def test_a_proof_pinned_by_a_later_staging_extends_the_case(tmp_path):
    first = stage(tmp_path / "a")
    second = with_proof(stage(tmp_path / "b", runtime_dir=False), "c1")
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)])
    (overlap,) = report["overlaps"]
    assert overlap["decision"] == "extension" and overlap["files_added"] == [] and overlap["files_changed"] == []


def test_the_decisions_file_carries_every_reason_into_the_report(tmp_path):
    first, second = rerecorded(tmp_path)
    third = stage(tmp_path / "c", method="m.other", case="c9", binding={"run": {"runtime": {"python": "3.11"}}})
    fourth = stage(tmp_path / "d", method="m.other", case="c9", binding={"run": {"runtime": {"python": "3.14"}}}, runtime_dir=False)
    decisions = tmp_path / "decisions.json"
    decisions.write_text(json.dumps([
        {"kind": "retire", "method": METHOD, "case": "c1", "source": "b", "reason": "pinned reference runtime"},
        {"kind": "supersede", "method": "m.other", "case": "c9", "source": "d", "reason": "interpreter bump"}]))
    argv = ["merge", "--runtime-from", "a", "--decisions", str(decisions), "--out", str(tmp_path / "out"),
            "--report", str(tmp_path / "report.json"), "--lineage", str(tmp_path / "lineage.json")]
    for name, root in (("a", first), ("b", second), ("c", third), ("d", fourth)):
        argv += ["--source", f"{name}={root}"]
    assert aggregate.main(argv) == 0
    overlaps = {item["method"]: item for item in json.loads((tmp_path / "report.json").read_text())["overlaps"]}
    assert overlaps[METHOD]["decision"] == "retired" and overlaps[METHOD]["reason"] == "pinned reference runtime"
    assert overlaps["m.other"]["decision"] == "adjudicated" and overlaps["m.other"]["reason"] == "interpreter bump"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"kind": "retire", "method": METHOD, "case": "c1", "source": "b"}]))
    with pytest.raises(SystemExit, match="written reason"):
        aggregate.main(["merge", "--runtime-from", "a", "--decisions", str(bad), "--out", str(tmp_path / "o2"),
                        "--report", str(tmp_path / "r2.json"), "--lineage", str(tmp_path / "l2.json"), "--source", f"a={first}"])


def with_proof(root: Path, case: str, text: str = '{"proof": 1}', *, pinned: str | None = None):
    """Pin a method-level proof file from a case, as the spectral reference-identity stager does."""
    (root / METHOD / "reference-identity.json").write_text(text)
    index = json.loads((root / "index.json").read_text())
    for row in index[METHOD]["cases"]:
        if row["id"] == case:
            row["referenceIdentity"] = {"proof": f"{METHOD}/reference-identity.json", "sha256": pinned or sha256(text.encode()).hexdigest()}
    (root / "index.json").write_text(aggregate.dump(index))
    return root


def test_the_method_level_proof_a_case_pins_is_carried_byte_for_byte(tmp_path):
    first = stage(tmp_path / "a", case="c1")
    second = with_proof(stage(tmp_path / "b", case="c1", runtime_dir=False), "c1")
    report, lineage = run_merge(tmp_path, [("a", first), ("b", second)])
    out = tmp_path / "out"
    assert (out / METHOD / "reference-identity.json").read_bytes() == (second / METHOD / "reference-identity.json").read_bytes()
    assert lineage[f"{METHOD}/reference-identity.json"]["source"] == "b"
    assert report["overlaps"][0]["decision"] == "extension"
    checked = aggregate.verify(out, REVISION, {"portable": LIBRARY}, [], lineage)
    assert checked["ok"], checked["problems"]
    (out / METHOD / "reference-identity.json").write_text("{}")
    assert any("does not match its recorded sha256" in item for item in aggregate.verify(out, REVISION, {}, [], None)["problems"])


@pytest.mark.parametrize("damage, message", [("hash", "does not match its recorded sha256"), ("path", "not a file directly under")])
def test_a_proof_that_does_not_match_its_pin_is_refused(tmp_path, damage, message):
    root = with_proof(stage(tmp_path / "a", case="c1"), "c1", pinned="0" * 64 if damage == "hash" else None)
    if damage == "path":
        index = json.loads((root / "index.json").read_text())
        index[METHOD]["cases"][0]["referenceIdentity"]["proof"] = f"{METHOD}/c1/../reference-identity.json"
        (root / "index.json").write_text(aggregate.dump(index))
    with pytest.raises(aggregate.ConflictError, match=message):
        run_merge(tmp_path, [("a", root)])


def test_one_proof_file_cannot_serve_cases_from_two_sources(tmp_path):
    first = with_proof(stage(tmp_path / "a", case="c1"), "c1", '{"proof": "first"}')
    second = with_proof(stage(tmp_path / "b", case="c2", runtime_dir=False), "c2", '{"proof": "second"}')
    with pytest.raises(aggregate.ConflictError, match="cases of one proof file come from a and b"):
        run_merge(tmp_path, [("a", first), ("b", second)])


def test_a_move_refused_while_something_holds_the_tree_is_retried(tmp_path, monkeypatch):
    partial, out = tmp_path / "x.partial", tmp_path / "x"
    partial.mkdir()
    real, calls = Path.rename, []

    def flaky(self, target):
        calls.append(self)
        if len(calls) < 3:
            raise PermissionError(13, "held")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    monkeypatch.setattr(aggregate.time, "sleep", lambda seconds: None)
    aggregate._publish(partial, out)
    assert out.is_dir() and len(calls) == 3
    stuck = tmp_path / "y.partial"
    stuck.mkdir()
    monkeypatch.setattr(Path, "rename", lambda self, target: (_ for _ in ()).throw(PermissionError(13, "held")))
    with pytest.raises(aggregate.ConflictError, match="could not be moved"):
        aggregate._publish(stuck, tmp_path / "y", attempts=2)
    assert stuck.is_dir(), "the finished tree stays for a manual move"


def test_stager_verify_reports_every_case_the_stager_refuses_and_names_its_source(tmp_path, monkeypatch):
    from benchmarks.cross_binding import stage_spectral_sdk_preview as stager

    root = stage(stage(stage(tmp_path / "a", case="c1"), case="c2"), case="c3")
    seen = []

    def refuse(stage_root, catalog, sdk, node, executor):
        ((method, entry),) = catalog.items()
        (case,) = entry["cases"]
        seen.append(case["id"])
        if case["id"] != "c1":
            raise ValueError(f"{method}/{case['id']}: staged matched rows differ from their archives")

    monkeypatch.setattr(stager, "verify_preview_results", refuse)
    monkeypatch.setattr(stager, "verify_sdk_numerical_limits", lambda *args: None)
    monkeypatch.setattr(stager, "verify_wasm_replay_runtime", lambda *args, **kwargs: {})
    lineage = {f"{METHOD}/{case}/python-binding.n4a": {"sha256": "0" * 64, "source": source}
               for case, source in (("c1", "base"), ("c2", "base"), ("c3", "diag"))}
    report = aggregate.stager_verify(root, Path("sdk.js"), "node", lineage, workers=2)
    assert sorted(seen) == ["c1", "c2", "c3"], "a failing case must not stop the others"
    assert not report["ok"] and report["cases"] == 3 and report["cases_verified"] == 1
    assert {(row["case"], row["source"]) for row in report["failures"]} == {("c2", "base"), ("c3", "diag")}
    assert report["failures_by_source"] == {"base": 1, "diag": 1} and report["verified_by_source"] == {"base": 1}
    assert all("differ from their archives" in row["error"] for row in report["failures"])


def test_stager_verify_checks_cpp_operands_even_when_primary_cases_pass(tmp_path, monkeypatch):
    from benchmarks.cross_binding import cpp_pipeline_reference_evidence as cpp_evidence
    from benchmarks.cross_binding import stage_spectral_sdk_preview as stager

    root = stage(tmp_path / "a", cppReference={"archive": f"{METHOD}/c1/cpp-sdk-reference.n4a"})
    index = (root / "index.json").read_bytes()

    def reject_cpp(preview, entries, revision, *, node):
        assert preview == root and revision is None and node == "test-node"
        assert entries[METHOD]["cases"][0]["cppReference"]
        raise ValueError(f"{METHOD}/c1: C++ run used a different SDK environment")

    monkeypatch.setattr(cpp_evidence, "apply_cpp_pipeline_runs", reject_cpp)
    monkeypatch.setattr(stager, "verify_preview_results", lambda *args: None)
    monkeypatch.setattr(stager, "verify_sdk_numerical_limits", lambda *args: None)
    monkeypatch.setattr(stager, "verify_wasm_replay_runtime", lambda *args, **kwargs: {})
    report = aggregate.stager_verify(root, Path("sdk.js"), "test-node", workers=1)
    assert not report["ok"]
    assert report["cpp_pipeline_error"] == f"ValueError: {METHOD}/c1: C++ run used a different SDK environment"
    assert (root / "index.json").read_bytes() == index


def direct_receipt_stage(tmp_path, *, tamper=None):
    """A stage whose case records a classifier's direct C++ receipt (path, digest and the comparison rows of its cli-cpp runs)."""
    receipt_rows = [{"comparison_kind": "cli_vs_reference", "left": "cli-cpp-dev-release", "right": "ref", "status": "pass", "tolerance": 1e-8},
                    {"comparison_kind": "pipeline", "left": "py-sdk", "right": "ref", "status": "pass"}]
    text = json.dumps({"cases": [{"comparisons": receipt_rows}]})
    root = stage(tmp_path / "a")
    (root / METHOD / "c1" / "native-cpp").mkdir()
    (root / METHOD / "c1" / "native-cpp" / "direct-receipt.json").write_text(text)
    controls = {"receipt": f"{METHOD}/c1/native-cpp/direct-receipt.json", "sha256": sha256(text.encode()).hexdigest(),
                "comparisons": [{key: receipt_rows[0][key] for key in aggregate.DIRECT_RECEIPT_FIELDS}]}
    index = json.loads((root / "index.json").read_text())
    index[METHOD]["cases"][0]["directControls"] = {**controls, **(tamper or {})}
    index[METHOD]["cases"][0]["wasmRuntime"] = "runtimes/core-0.5.0"
    (root / "index.json").write_text(aggregate.dump(index))
    return root


def spy_on_the_stager(monkeypatch):
    from benchmarks.cross_binding import stage_spectral_sdk_preview as stager

    seen = []
    monkeypatch.setattr(stager, "verify_preview_results", lambda stage_root, catalog, sdk, node, executor: seen.append(catalog))
    monkeypatch.setattr(stager, "verify_sdk_numerical_limits", lambda *args: None)
    monkeypatch.setattr(stager, "verify_wasm_replay_runtime", lambda *args, **kwargs: {})
    return seen


def test_the_stager_sees_neither_the_routing_nor_a_checked_direct_receipt(tmp_path, monkeypatch):
    seen = spy_on_the_stager(monkeypatch)
    report = aggregate.stager_verify(direct_receipt_stage(tmp_path), Path("sdk.js"), "node", workers=1)
    assert report["ok"], report
    ((_, entry),) = seen[0].items()
    (case,) = entry["cases"]
    assert "wasmRuntime" not in case and "directControls" not in case


@pytest.mark.parametrize("tamper, message", [
    ({"sha256": "0" * 64}, "does not match its recorded sha256"),
    ({"receipt": f"{METHOD}/c1/other.json"}, "not "),
    ({"comparisons": []}, "differ from the rows of their receipt"),
])
def test_a_direct_receipt_that_disagrees_with_its_case_fails_before_the_stager_runs(tmp_path, monkeypatch, tamper, message):
    seen = spy_on_the_stager(monkeypatch)
    report = aggregate.stager_verify(direct_receipt_stage(tmp_path, tamper=tamper), Path("sdk.js"), "node", workers=1)
    assert not report["ok"] and message in report["failures"][0]["error"] and not seen


def test_the_r_reference_direct_receipt_is_bound_to_the_adopted_logistic_scope(tmp_path):
    method = "models.classification.pls_logistic"
    case = "c1"
    path = f"{method}/{case}/native-cpp/direct-receipt-r-reference.json"
    (tmp_path / path).parent.mkdir(parents=True)
    comparison = {"comparison_kind": "direct_vs_reference", "left": "cli-cpp-dev-release",
                  "right": "r-reference", "status": "pass"}
    payload = json.dumps({"cases": [{"comparisons": [comparison]}]}).encode()
    (tmp_path / path).write_bytes(payload)
    direct = {"receipt": path, "sha256": sha256(payload).hexdigest(), "comparisons": [comparison]}
    assert aggregate.direct_receipt_error(tmp_path, method, case, direct, f"{method}/{case}/r-reference.n4a") is None
    assert "not " in aggregate.direct_receipt_error(tmp_path, method, case, direct)


def test_a_later_staging_may_add_direct_controls_but_not_change_the_ones_it_replaces(tmp_path):
    first = stage(tmp_path / "a")
    controls = {"receipt": f"{METHOD}/c1/direct-receipt.json", "sha256": "1" * 64, "comparisons": []}
    second = stage(tmp_path / "b", runtime_dir=False, directControls=controls, extra={"direct-receipt.json": "{}"})
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)])
    (overlap,) = report["overlaps"]
    assert overlap["decision"] == "extension" and overlap["files_added"] == ["direct-receipt.json"]
    changed = stage(tmp_path / "c", runtime_dir=False, directControls={**controls, "sha256": "2" * 64}, extra={"direct-receipt.json": "{}"})
    (tmp_path / "out").rename(tmp_path / "out-first")
    with pytest.raises(aggregate.ConflictError, match="directControls is not preserved"):
        run_merge(tmp_path, [("b", second), ("c", changed)])


FIT = json.dumps({"fit": {"x": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]}})


def with_library(root: Path, *, shape=(2, 3), other="a", dataset=FIT, result="x1", ambient=None):
    """A third-party library archive whose recipe states a fitted-matrix shape, registered like the selector stager does."""
    directory = root / METHOD / "c1"
    step = {"params": {"n_samples": shape[0], "n_features": shape[1], "other": other}}
    if ambient is not None:
        step["ambient_parameters"] = ambient
    recipe = json.dumps({"pipeline": [step]})
    archive(directory / "third-party.n4a", dataset=dataset, recipe=recipe, result=result)
    index = json.loads((root / "index.json").read_text())
    index[METHOD]["cases"][0]["libraryArchives"] = [{"path": f"{METHOD}/c1/third-party.n4a", "label": "third party",
                                                       "sha256": sha256((directory / "third-party.n4a").read_bytes()).hexdigest()}]
    (root / "index.json").write_text(aggregate.dump(index))
    return root


def test_a_third_party_archive_that_asserted_a_false_shape_is_replaced_only_by_an_explicit_refresh(tmp_path):
    first = with_library(stage(tmp_path / "a"), shape=(200, 40))
    second = with_library(stage(tmp_path / "b", runtime_dir=False, scenario_fields={"libraries": ["true shape"]}))
    with pytest.raises(aggregate.ConflictError, match="libraryArchives is not preserved"):
        run_merge(tmp_path, [("a", first), ("b", second)], supersede={f"{METHOD}/c1": "a"})
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)], supersede={f"{METHOD}/c1": "b"})
    (overlap,) = report["overlaps"]
    assert overlap["decision"] == "adjudicated" and overlap["kept"] == "b"
    (refresh,) = overlap["refreshed_library_archives"]
    assert refresh["recipe_shape"] == {"earlier": [("n_features", 40), ("n_samples", 200)], "later": [("n_features", 3), ("n_samples", 2)]}


def test_a_library_refresh_may_add_ambient_parameters_that_only_restate_the_recipe_parameters(tmp_path):
    first = with_library(stage(tmp_path / "a"), shape=(200, 40))
    second = with_library(stage(tmp_path / "b", runtime_dir=False, scenario_fields={"libraries": ["true shape"]}), ambient={"other": "a"})
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)], supersede={f"{METHOD}/c1": "b"})
    assert len(report["overlaps"][0]["refreshed_library_archives"]) == 1


@pytest.mark.parametrize("change, message", [
    ({"other": "b"}, "differs beyond its shape parameters"),
    ({"ambient": {"other": "z"}}, "differs beyond its shape parameters"),
    ({"ambient": {"new": 1}}, "differs beyond its shape parameters"),
    ({"result": "x2"}, "result.json differs"),
    ({"shape": (5, 3)}, "does not state the shape of its fitted matrix"),
    ({"dataset": json.dumps({"fit": {"x": [[1.0, 2.0, 3.0]]}})}, "dataset.json differs"),
])
def test_a_library_refresh_changes_nothing_but_the_stated_shape(tmp_path, change, message):
    first = with_library(stage(tmp_path / "a"), shape=(200, 40))
    second = with_library(stage(tmp_path / "b", runtime_dir=False, scenario_fields={"libraries": ["x"]}), **change)
    with pytest.raises(aggregate.ConflictError, match=message):
        run_merge(tmp_path, [("a", first), ("b", second)], supersede={f"{METHOD}/c1": "b"})


def with_libraries(root: Path, *names: str):
    """Rewrite the case of ``root`` so that its scenario lists ``names`` as third-party libraries."""
    index = json.loads((root / "index.json").read_text())
    index[METHOD]["scenarios"][0]["libraries"] = [{"name": name, "language": "R"} for name in names]
    (root / "index.json").write_text(aggregate.dump(index))
    return root


def test_a_later_staging_may_add_third_party_library_rows_to_a_scenario(tmp_path):
    first = with_libraries(stage(tmp_path / "a"), "scipy")
    second = with_libraries(stage(tmp_path / "b"), "scipy", "prospectr")
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)])
    (overlap,) = report["overlaps"]
    assert overlap["decision"] == "extension" and overlap["scenario_fields_changed"] == ["libraries"]
    kept = json.loads((tmp_path / "out" / "index.json").read_text())[METHOD]["scenarios"][0]["libraries"]
    assert [row["name"] for row in kept] == ["scipy", "prospectr"]


@pytest.mark.parametrize("later", [("prospectr",), ("scipy-other", "prospectr")])
def test_a_later_staging_that_drops_or_changes_a_library_row_is_not_an_extension(tmp_path, later):
    first = with_libraries(stage(tmp_path / "a"), "scipy")
    second = with_libraries(stage(tmp_path / "b"), *later)
    with pytest.raises(aggregate.ConflictError, match="competing provenance"):
        run_merge(tmp_path, [("a", first), ("b", second)])


def matched(groups, **other):
    return json.dumps({"schema": "s", "type": "matched", "case": "c1", "hosts": groups, "replays": [], "hardware": {}, **other})


def with_matched_receipt(root: Path, groups, **other):
    return stage(root, runtime_dir=root.name == "a", extra={"matched-receipt.json": matched(groups, **other)},
                 matchedReceipt=f"{METHOD}/c1/matched-receipt.json")


def test_a_matched_receipt_that_only_grows_is_an_extension(tmp_path):
    first = with_matched_receipt(tmp_path / "a", [{"id": "h1", "runs": [1]}, {"id": "h2", "runs": [2]}])
    second = with_matched_receipt(tmp_path / "b", [{"id": "h3", "runs": [3]}, {"id": "h2", "runs": [2]}, {"id": "h1", "runs": [1]}])
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)])
    (overlap,) = report["overlaps"]
    assert overlap["decision"] == "extension" and overlap["matched_receipt_added_hosts"] == {"matched-receipt.json": ["h3"]}


def test_a_matched_receipt_whose_groups_share_ids_grows_by_whole_groups(tmp_path):
    # one scenario id labels several groups: they are matched as whole groups, in any order, never by id
    first = with_matched_receipt(tmp_path / "a", [{"id": "h", "runs": [1]}, {"id": "h", "runs": [2]}, {"id": "r", "runs": [3]}])
    second = with_matched_receipt(tmp_path / "b", [{"id": "t", "runs": [4]}, {"id": "r", "runs": [3]}, {"id": "h", "runs": [2]},
                                                   {"id": "h", "runs": [1]}, {"id": "h", "runs": [5]}])
    report, _ = run_merge(tmp_path, [("a", first), ("b", second)])
    (overlap,) = report["overlaps"]
    assert overlap["decision"] == "extension" and overlap["matched_receipt_added_hosts"] == {"matched-receipt.json": ["h", "t"]}


@pytest.mark.parametrize("later,other", [
    ([{"id": "h1", "runs": [9]}, {"id": "h2", "runs": [2]}], {}),            # an earlier group changed
    ([{"id": "h1", "runs": [1]}], {}),                                         # an earlier group dropped
    ([{"id": "h1", "runs": [1]}, {"id": "h2", "runs": [2, 3]}], {}),          # an earlier group edited in place
    ([{"id": "h1", "runs": [1]}, {"id": "h2", "runs": [2]}, {"id": "h3", "runs": [3]}], {"hardware": {"cpu": "x"}}),  # another field moved
])
def test_a_matched_receipt_that_changes_an_earlier_group_is_not_an_extension(tmp_path, later, other):
    first = with_matched_receipt(tmp_path / "a", [{"id": "h1", "runs": [1]}, {"id": "h2", "runs": [2]}])
    second = with_matched_receipt(tmp_path / "b", later, **other)
    with pytest.raises(aggregate.ConflictError, match="competing provenance"):
        run_merge(tmp_path, [("a", first), ("b", second)])


FIELDS = [{"field": "prediction", "atol": 1e-8, "rtol": 1e-8, "passed": True}]


def adopting(tmp_path, *, later_reference=None, later_binding=None, later_fields=None, later_scenario=None, variants=0,
             later_variants=None, first_binding=None, first_reference=None):
    """An earlier staging with its reference, and a later one whose reference is another, independent measurement of the same data."""
    first = stage(tmp_path / "a", binding={"result": result(1.0, 2.0), **(first_binding or {})}, variants=variants,
                  reference={"result": result(1.0, 2.0), "recipe": "scipy", **(first_reference or {})}, classOutputs=FIELDS,
                  scenario_fields={"native": {"name": "n", "referenceCheck": "pass", "referenceDelta": 0}, "reference": {"name": "SciPy"}})
    second = stage(tmp_path / "b", binding={"result": result(1.0, 2.0), **(later_binding or first_binding or {})},
                   variants=variants if later_variants is None else later_variants, runtime_dir=False,
                   reference={"result": result(1.0, 2.0 + 1e-12), "recipe": "chain", **(later_reference or {})},
                   classOutputs=FIELDS, **(later_fields or {}),
                   scenario_fields={"native": {"name": "n", "referenceCheck": "pass", "referenceDelta": 1e-12},
                                    "reference": {"name": "R chain", "composition": {"scope": "two scopes"}},
                                    "libraries": [{"name": "SciPy"}], **(later_scenario or {})})
    return first, second


def adopt(tmp_path, first, second, reason="independent chain"):
    return run_merge(tmp_path, [("a", first), ("b", second)], adopt={f"{METHOD}/c1": "b"}, reasons={f"{METHOD}/c1": reason})


def test_an_independent_reference_is_adopted_only_by_an_explicit_checked_decision(tmp_path):
    first, second = adopting(tmp_path)
    with pytest.raises(aggregate.ConflictError, match="disagree on dataset, recipe or result digests"):
        run_merge(tmp_path, [("a", first), ("b", second)])
    with pytest.raises(aggregate.ConflictError, match="written reason"):
        run_merge(tmp_path, [("a", first), ("b", second)], adopt={f"{METHOD}/c1": "b"})
    with pytest.raises(aggregate.ConflictError, match="were not adopted"):
        run_merge(tmp_path, [("a", first)], adopt={f"{METHOD}/c1": "b"}, reasons={f"{METHOD}/c1": "r"})
    with pytest.raises(aggregate.ConflictError, match="decided twice"):
        run_merge(tmp_path, [("a", first), ("b", second)], adopt={f"{METHOD}/c1": "b"}, retire={f"{METHOD}/c1": "b"},
                  reasons={f"{METHOD}/c1": "r"})
    report, lineage = adopt(tmp_path, first, second)
    (overlap,) = report["overlaps"]
    assert overlap["decision"] == "adopted" and overlap["kept"] == "b" and report["decisions"]["adopted"] == 1
    assert overlap["earlier_reference_result"]["max_abs_difference"] == pytest.approx(1e-12) and \
        overlap["earlier_reference_result"]["declared_tolerance"] == 1e-8
    assert overlap["scenario_changes"]["reference"] == [{"name": "SciPy"}, {"name": "R chain", "composition": {"scope": "two scopes"}}]
    assert overlap["archive_sha256"]["native"][0] == overlap["archive_sha256"]["native"][1]
    assert overlap["archive_sha256"]["reference"][0] != overlap["archive_sha256"]["reference"][1]
    kept = json.loads((tmp_path / "out" / "index.json").read_text())[METHOD]["scenarios"][0]
    assert kept["reference"]["name"] == "R chain" and kept["libraries"] == [{"name": "SciPy"}]
    assert aggregate.verify(tmp_path / "out", REVISION, {"portable": LIBRARY}, [], lineage)["ok"]


@pytest.mark.parametrize("error", [None, "source digest", "spectral tolerance"])
def test_spectral_reference_and_library_exchange_roles_only_with_live_matching_replays(tmp_path, error):
    primary = {"name": "Principal", "symbol": "principal.transform", "version": "1.0", "language": "Python"}
    alternative = {"name": "Alternative", "symbol": "alternate.transform", "version": "2.0", "language": "Python"}
    scope = f"{METHOD}/c1"
    reference = f"{scope}/python-reference.n4a"
    promoted = f"{scope}/alternative.n4a"
    demoted = f"{scope}/principal.n4a"
    primary_result = result(1.0, 2.0)
    alternative_result = result(1.0, 3.0) if error == "spectral tolerance" else primary_result
    protocol = {"tolerance": 1e-8, "comparison": {"metric": "Max absolute spectral difference", "status": "pass", "value": 0.0}}
    old = stage(tmp_path / "a", reference={"recipe": "principal", "result": primary_result},
                scenario_fields={"reference": primary, "libraries": [alternative]},
                libraryArchives=[{"path": promoted, "label": "Alternative"}], **protocol)
    archive(old / promoted, recipe="alternate", result=alternative_result, run={"role": "third_party"})
    alternative_digest = aggregate.digest(old / promoted)
    new = stage(tmp_path / "b", runtime_dir=False,
                reference={"recipe": "alternate", "result": alternative_result, "run": {"role": "reference", "runtime": {
                    "source_reference_archive_sha256": "0" * 64 if error == "source digest" else alternative_digest}}},
                scenario_fields={"reference": alternative, "libraries": [primary]},
                libraryArchives=[{"path": demoted, "label": "Principal"}], **protocol)
    (new / promoted).write_bytes((old / promoted).read_bytes())
    archive(new / demoted, recipe="principal", result=primary_result, run={
        "role": "third_party", "runtime": {"source_reference_archive_sha256": aggregate.digest(old / reference)}})
    if error:
        message = "libraryArchives is not preserved" if error == "source digest" else "outside the absolute spectral tolerance"
        with pytest.raises(aggregate.ConflictError, match=message):
            adopt(tmp_path, old, new)
    else:
        report, _ = adopt(tmp_path, old, new)
        assert report["overlaps"][0]["promoted_library_archive"] == promoted


@pytest.mark.parametrize("variation,message", [
    ({"later_reference": {"result": result(1.0, 2.5)}}, "outside the declared tolerance"),
    ({"later_reference": {"dataset": "another"}}, "different datasets"),
    ({"later_binding": {"result": result(1.0, 2.0 + 1e-9)}}, "native dataset, recipe or result differs"),
    ({"later_fields": {"tolerance": 0.5}}, "case field tolerance differs"),
    ({"later_scenario": {"status": "fail"}}, "scenario field status differs"),
    ({"later_scenario": {"comparisonProtocol": "p-v2"}}, "comparison protocol differs"),
    ({"later_scenario": {"libraries": None}}, ""),
    ({"variants": 2, "later_variants": 0}, "scenario variants are not preserved|variantArchives is not preserved"),
])
def test_an_adoption_that_is_not_the_same_data_within_tolerance_is_refused(tmp_path, variation, message):
    first, second = adopting(tmp_path, **variation)
    if variation.get("later_scenario") == {"libraries": None}:
        report, _ = adopt(tmp_path, first, second)  # dropping a library the earlier staging never had is not a loss
        assert report["decisions"]["adopted"] == 1
        return
    with pytest.raises(aggregate.ConflictError, match=message):
        adopt(tmp_path, first, second)


def test_an_adoption_keeps_host_rows_and_refuses_a_primary_archive_they_no_longer_match(tmp_path):
    first, second = adopting(tmp_path, variants=1)
    report, _ = adopt(tmp_path, first, second)  # same primary archive, hosts kept: adopted
    assert report["decisions"]["adopted"] == 1
    rerecorded_binding = {"run": {"runtime": {"library_revision": REVISION, "python": "3.14"}}}
    first, second = adopting(tmp_path / "again", variants=1, later_binding={"result": result(1.0, 2.0), **rerecorded_binding})
    with pytest.raises(aggregate.ConflictError, match="re-recorded under rows bound to its digest"):
        adopt(tmp_path / "again", first, second)
    first, second = adopting(tmp_path / "free", later_binding={"result": result(1.0, 2.0), **rerecorded_binding})
    report, _ = adopt(tmp_path / "free", first, second)  # no row is bound to the primary archive: its re-recording is recorded
    assert report["overlaps"][0]["native_environment_changes"]["python"][1] == "3.14"


def test_an_adoption_may_not_lose_the_measurements_made_against_the_reference(tmp_path):
    first, second = adopting(tmp_path, first_binding=None)
    # a C++ operand measured against the earlier reference must be measured again, not dropped
    index = json.loads((first / "index.json").read_text())
    index[METHOD]["cases"][0]["cppReference"] = {"archive": "x"}
    (first / "index.json").write_text(aggregate.dump(index))
    with pytest.raises(aggregate.ConflictError, match="C\\+\\+ operand .* is lost"):
        adopt(tmp_path, first, second)
    later = json.loads((second / "index.json").read_text())
    later[METHOD]["cases"][0]["cppReference"] = {"archive": "y"}
    (second / "index.json").write_text(aggregate.dump(later))
    assert adopt(tmp_path, first, second)[0]["decisions"]["adopted"] == 1


def test_an_adoption_may_name_the_cpp_operand_cppnative_once_the_new_reference_is_canonical(tmp_path):
    first, second = adopting(tmp_path)
    index = json.loads((first / "index.json").read_text())
    index[METHOD]["cases"][0]["cppReference"] = {"archive": "x"}
    index[METHOD]["cases"][0]["directControls"] = [{"archive": "d"}]
    (first / "index.json").write_text(aggregate.dump(index))
    later = json.loads((second / "index.json").read_text())
    later[METHOD]["cases"][0]["cppNative"] = {"archive": "y"}
    (second / "index.json").write_text(aggregate.dump(later))
    # the C++ operand moved to its new name, the direct controls (a different row) were dropped: still a loss
    with pytest.raises(aggregate.ConflictError, match="directControls is lost"):
        adopt(tmp_path, first, second)
    later[METHOD]["cases"][0]["directControls"] = [{"archive": "e"}]
    (second / "index.json").write_text(aggregate.dump(later))
    assert adopt(tmp_path, first, second)[0]["decisions"]["adopted"] == 1


def diagnostic(fields, controls=None):
    """A result whose output is a set of named diagnostic fields (the form of the fANOVA and other diagnostic archives)."""
    output = {"name": "diagnostic", "kind": "diagnostic_fields", "fields": {name: {"dtype": "float64", "shape": [len(values)], "values": values}
                                                                           for name, values in fields.items()}}
    if controls:
        output["controls"] = controls
    return json.dumps({"outputs": [output], "metrics": {}})


def test_an_adoption_compares_the_named_fields_of_a_diagnostic_result_and_ignores_its_controls(tmp_path):
    earlier = {"result": diagnostic({"main": [0.5, 0.25], "trees": [16.0]})}
    later = {"result": diagnostic({"main": [0.5 + 1e-13, 0.25], "trees": [16.0], "extra": [3.0]}, controls={"design": {"cells": 12}})}
    first, second = adopting(tmp_path, first_reference=earlier, later_reference=later)
    report, _ = adopt(tmp_path, first, second)
    assert report["overlaps"][0]["earlier_reference_result"]["values_compared"] == 3


@pytest.mark.parametrize("later,message", [
    ({"main": [0.5 + 1e-3, 0.25], "trees": [16.0]}, "outside the declared tolerance"),
    ({"main": [0.5, 0.25]}, "output shape"),
    ({"main": [0.5, 0.25, 0.1], "trees": [16.0]}, "output shape"),
])
def test_an_adoption_that_moves_a_diagnostic_field_is_refused(tmp_path, later, message):
    first, second = adopting(tmp_path, first_reference={"result": diagnostic({"main": [0.5, 0.25], "trees": [16.0]})},
                             later_reference={"result": diagnostic(later)})
    with pytest.raises(aggregate.ConflictError, match=message):
        adopt(tmp_path, first, second)


def test_an_adoption_that_compares_no_number_is_refused(tmp_path):
    empty = {"result": json.dumps({"outputs": [{"name": "diagnostic", "fields": {}}], "metrics": {}})}
    first, second = adopting(tmp_path, first_reference=empty, later_reference=empty)
    with pytest.raises(aggregate.ConflictError, match="no numeric value to compare"):
        adopt(tmp_path, first, second)
