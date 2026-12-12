"""Check the diagnostic stage collector's evidence rules without running an SDK, Core or a host."""

import hashlib
import json
from io import BytesIO
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pytest

from benchmarks.cross_binding import run_diagnostic_stage as stage

REVISION = "e" * 40
LIBRARY = "1" * 64
EXPECTED = {"revision": REVISION, "sdk_revision": "3" * 40, "libraries": {"dev-release": LIBRARY}}


def tensor(values, shape):
    return {"dtype": "float64", "shape": list(shape), "values": list(values)}


def record(role="binding", **runtime):
    base = {
        "methods_revision": REVISION, "methods_library_sha256": LIBRARY, "sdk_revision": "3" * 40,
        "sdk_version": "1.4.15", "methods_build_info": "info", "sdk_source_dirty": False,
        "qualification_source_dirty": False,
    }
    return {
        "sha256": "a" * 64, "datasetSha256": "d" * 64,
        "run": {"role": role, "mode": "in-n4a", "runtime": {**base, **runtime}},
        "recipe": {"profile": stage.DIAGNOSTIC_PROFILE, "language": "Python", "engine": "legacy",
                   "pipeline": [{"entry": "diagnostics.group_means", "implementation": "NumPy group means",
                                 "parameters": {"seed": 1}}]},
    }


def test_a_fresh_pair_of_the_candidate_has_no_identity_error():
    assert stage.identity_errors(record("binding"), record("reference"), EXPECTED, "dev-release") == []


@pytest.mark.parametrize("change, fragment", [
    ({"methods_revision": "f" * 40}, "Methods revision"),
    ({"methods_library_sha256": "2" * 64}, "libn4m"),
    ({"sdk_revision": "4" * 40}, "sdk_revision"),
    ({"sdk_source_dirty": True}, "dirty"),
])
def test_a_foreign_or_dirty_run_is_an_identity_error(change, fragment):
    errors = stage.identity_errors(record("binding", **change), record("reference"), EXPECTED, "dev-release")
    assert any(fragment in error for error in errors)


def test_the_two_roles_must_share_a_dataset_a_role_and_a_build():
    other = record("reference")
    other["datasetSha256"] = "e" * 64
    other["run"]["runtime"]["sdk_version"] = "9"
    errors = stage.identity_errors(record("binding"), other, EXPECTED, "dev-release")
    assert any("different datasets" in error for error in errors)
    assert any("different SDK or libn4m" in error for error in errors)
    swapped = stage.identity_errors(record("reference"), record("binding"), EXPECTED, "dev-release")
    assert sum("archived role/mode" in error for error in swapped) == 2


def test_an_unlisted_build_has_no_library_expectation():
    foreign = record("binding", methods_library_sha256="9" * 64)
    assert stage.identity_errors(foreign, record("reference", methods_library_sha256="9" * 64), EXPECTED, "cuda-on") == []


def write_index(runs, relative, method, cases):
    root = runs / relative / method
    root.mkdir(parents=True)
    (root / "comparison-index.json").write_text(json.dumps({"method_id": method, "cases": [
        {"id": case, "runs": [], "comparisons": [{"field": "x", "status": "pass"}]} for case in cases]}))


def test_discovery_reads_each_suite_and_refuses_a_scope_sealed_twice(tmp_path):
    write_index(tmp_path, "python-sdk/extended", "diagnostics.group_means", ["a", "b"])
    write_index(tmp_path, "python-sdk-extra/analysis", "model_selection.fanova", ["f"])
    scopes = stage.discover(tmp_path)
    assert sorted(scopes) == [("diagnostics.group_means", "a"), ("diagnostics.group_means", "b"), ("model_selection.fanova", "f")]
    assert scopes[("model_selection.fanova", "f")]["build"] == "analysis-all"
    assert scopes[("diagnostics.group_means", "a")]["archives"]["reference"].name == "python-reference.n4a"
    assert sorted(stage.discover(tmp_path, {"extended"})) == [("diagnostics.group_means", "a"), ("diagnostics.group_means", "b")]
    write_index(tmp_path, "python-sdk/initial", "diagnostics.group_means", ["a"])
    with pytest.raises(ValueError, match="sealed by two suites"):
        stage.discover(tmp_path)


def test_a_scope_without_its_sealed_archives_is_refused_before_any_read(tmp_path):
    write_index(tmp_path, "python-sdk/extended", "diagnostics.group_means", ["a"])
    with pytest.raises(ValueError, match="sealed archives are missing"):
        stage.read_pairs(stage.discover(tmp_path), tmp_path / "core.js", "node")


def test_a_failed_field_is_named_in_the_comparison_status():
    assert stage.comparison_status([{"field": "a", "status": "pass"}, {"field": "b", "status": "divergence"}]) == {
        "fields": 2, "failed": ["b"], "status": "fail"}


def write_route_scope(root, *, sealed=(), refused=(), excluded=()):
    root.mkdir(parents=True)
    (root / "route-scope.json").write_text(json.dumps({
        "profile": stage.R_PROFILE, "r_sdk_revision": "r", "methods_library_sha256": LIBRARY, "scope": "R SDK",
        "refusals": [{"method": m, "case": c, "code": "r_sdk_input_validation", "message": "X must be finite",
                      "direct_binding_probe": {"computed": True}} for m, c in refused],
        "exclusions": [{"method": m, "case": c, "category": "host_value_range", "reason": "range"} for m, c in excluded]}))
    for method, case in sealed:
        folder = root / method
        folder.mkdir(exist_ok=True)
        (folder / "comparison-index.json").write_text(json.dumps({"method_id": method, "cases": [{
            "id": case, "runs": [{"id": "r-sdk-binding", "archive": f"{case}/r-sdk-binding.n4a"}],
            "comparisons": [{"field": "x", "status": "pass"}]}]}))


def test_every_scope_has_exactly_one_r_outcome_with_its_cause(tmp_path):
    write_route_scope(tmp_path / stage.R_HOST, sealed=[("m", "a")], refused=[("m", "b")], excluded=[("m", "c")])
    scopes = {("m", name): {"suite": "extended"} for name in "abcd"}
    scopes[("m", "e")] = {"suite": "cuda"}
    outcomes, header = stage.r_outcomes(tmp_path, scopes)
    assert {key[1]: row["outcome"] for key, row in outcomes.items()} == {
        "a": "sealed", "b": "sdk_refused", "c": "excluded", "d": "missing", "e": "not_in_cohort"}
    assert outcomes[("m", "a")]["archives"] == {"r-sdk-binding": "a/r-sdk-binding.n4a"}
    assert "cuda suite" in outcomes[("m", "e")]["reason"]
    assert header["profile"] == stage.R_PROFILE


def test_the_dag_accounting_names_the_category_of_the_scopes_it_covers(tmp_path):
    path = tmp_path / "accounting.json"
    path.write_text(json.dumps({"rows": [{"method": "m", "scenario": "a", "category": "not_admitted_method/x_only_inputs"}]}))
    wasm = stage.wasm_accounting(path)
    assert stage.hosts_not_measured(wasm, ("m", "a"))["js_wasm"]["dag_terminal_procedure_category"] == "not_admitted_method/x_only_inputs"
    assert "dag_terminal_procedure_category" not in stage.hosts_not_measured(wasm, ("m", "b"))["js_wasm"]
    assert set(stage.hosts_not_measured({}, ("m", "a"))) == {"js_wasm", "octave", "rust_linked", "rust_dynamic"}
    assert stage.wasm_accounting(None) == {}


def test_a_route_without_an_admitted_run_is_not_measured_and_never_unsupported():
    for host, row in stage.hosts_not_measured({}, ("m", "a")).items():
        assert row["outcome"] == "not_measured", host
        assert "not measured or admitted in this stage" in row["reason"], host
        assert "unsupported" not in json.dumps(row) and "absent" not in json.dumps(row), host


def container(members):
    manifest = {"members": [{"path": name, "sha256": hashlib.sha256(raw).hexdigest()} for name, raw in members.items()]}
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_STORED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, raw in members.items():
            archive.writestr(name, raw)
    return buffer.getvalue()


def test_exact_members_keep_negative_zero_and_refuse_a_container_core_did_not_verify(tmp_path):
    members = {"dataset.json": b'{"fit": {"x": {"values": [-0.0, 1.0]}}}', "recipe.json": b"{}", "result.json": b"{}"}
    data = container(members)
    path = tmp_path / "a.n4a"
    path.write_bytes(data)
    exact = stage.exact_members(path, {"sha256": hashlib.sha256(data).hexdigest()})
    assert np.signbit(exact["dataset"]["fit"]["x"]["values"][0])
    with pytest.raises(ValueError, match="Core verified"):
        stage.exact_members(path, {"sha256": "0" * 64})


def test_exact_members_refuse_a_member_that_differs_from_the_manifest(tmp_path):
    members = {"dataset.json": b"{}", "recipe.json": b"{}", "result.json": b"{}"}
    manifest = {"members": [{"path": name, "sha256": "0" * 64} for name in members]}
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_STORED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, raw in members.items():
            archive.writestr(name, raw)
    path = tmp_path / "a.n4a"
    path.write_bytes(buffer.getvalue())
    with pytest.raises(ValueError, match="manifest digest"):
        stage.exact_members(path, {"sha256": hashlib.sha256(buffer.getvalue()).hexdigest()})


def sealed(x, *, auxiliary=None, parameters=None, evaluate=None, y=None):
    dataset = {"fit": {"sample_ids": [str(i) for i in range(len(x))],
                       "x": tensor(np.ravel(x), np.shape(x)), **({"y": tensor(y, [len(y)])} if y is not None else {})},
               "auxiliary": {name: tensor(np.ravel(value), np.shape(value)) for name, value in (auxiliary or {}).items()}}
    if evaluate is not None:
        dataset["evaluate"] = evaluate
    return {"dataset": dataset, "recipe": {"pipeline": [{"entry": "diagnostics.correlation_test",
                                                         "parameters": parameters or {}}]}}


def scenario(arrays, root, *, inputs, parameters=None, method="diagnostics.correlation_test", name="s"):
    described = {}
    for key, value in inputs.items():
        path = f"arrays/{key}.npy"
        (root / "arrays").mkdir(exist_ok=True)
        np.save(root / path, np.asarray(value, dtype=float))
        described[key] = {"path": path}
    return {"id": name, "method": method, "inputs": described, "parameters": parameters or {}}


def test_a_scenario_is_matched_only_when_every_sealed_operand_and_parameter_is_covered(tmp_path):
    x, y = np.arange(6.0).reshape(6, 1), np.linspace(0, 1, 6)
    record_ = sealed(x, auxiliary={"target": y}, parameters={"seed": 3, "method": "pearson"})
    same = scenario(None, tmp_path, inputs={"X": x, "y": y}, parameters={"seed": 3.0, "method": "pearson"})
    assert stage.direct_scenario(record_, [same], tmp_path) is same
    other_parameters = scenario(None, tmp_path, inputs={"X": x, "y": y}, parameters={"seed": 4, "method": "pearson"})
    assert stage.direct_scenario(record_, [other_parameters], tmp_path) is None
    other_values = scenario(None, tmp_path, inputs={"X": x + 1e-15, "y": y}, parameters={"seed": 3, "method": "pearson"})
    assert stage.direct_scenario(record_, [other_values], tmp_path) is None
    missing_operand = scenario(None, tmp_path, inputs={"X": x}, parameters={"seed": 3, "method": "pearson"})
    assert stage.direct_scenario(record_, [missing_operand], tmp_path) is None


def test_a_sealed_operand_without_a_scenario_input_leaves_the_identity_unproven(tmp_path):
    x = np.arange(6.0).reshape(6, 1)
    folds = sealed(x, auxiliary={"fold_ids": np.arange(6)})
    assert stage.sealed_operands(folds["dataset"])[1] == [("auxiliary", "fold_ids")]
    assert stage.direct_scenario(folds, [scenario(None, tmp_path, inputs={"X": x})], tmp_path) is None


def test_negative_zero_is_a_different_operand(tmp_path):
    zero, negative = np.array([[0.0], [1.0]]), np.array([[-0.0], [1.0]])
    assert stage.tensor_digest(tensor(negative.ravel(), (2, 1))) != stage.tensor_digest(tensor(zero.ravel(), (2, 1)))
    record_ = sealed(negative)
    assert stage.direct_scenario(record_, [scenario(None, tmp_path, inputs={"X": zero})], tmp_path) is None
    assert stage.direct_scenario(record_, [scenario(None, tmp_path, inputs={"X": negative})], tmp_path) is not None


def test_a_scenario_of_another_method_is_never_matched(tmp_path):
    x = np.arange(4.0).reshape(4, 1)
    other = scenario(None, tmp_path, inputs={"X": x}, method="diagnostics.permanova")
    assert stage.direct_scenario(sealed(x), [other], tmp_path) is None


def output(fields):
    return {"result": {"outputs": [{"fields": {name: tensor(values, [len(values)]) for name, values in fields.items()}}]}}


def test_only_an_identical_flat_layout_proves_the_sealed_output_equals_the_standalone_cpp_output(tmp_path):
    (tmp_path / "arrays").mkdir()
    np.save(tmp_path / "arrays/n.npy", np.array([[1.0, 2.0, 3.0]]))
    native = {"native": {"output": {"path": "arrays/n.npy"}}}
    assert stage.sealed_output_link(output({"a": [1.0, 2.0], "b": [3.0]}), native, tmp_path)["status"] == "bit_identical"
    assert stage.sealed_output_link(output({"a": [3.0], "b": [1.0, 2.0]}), native, tmp_path)["status"] == "layout_unmapped"
    assert stage.sealed_output_link(output({"a": [1.0, 2.0]}), native, tmp_path)["status"] == "layout_unmapped"


def test_a_route_equals_the_sealed_binding_only_through_the_standalone_cpp_output():
    scenario_ = {"id": "s", "build": "dev-release", "native": {"output": {"sha256": "n"}},
                 "reference": {"symbol": "numpy", "packages": {"numpy": "2"}, "language": "Python", "version": "3.14"}}
    cells = {"octave": {"outcome": "pass", "vs_native": {"bitwise_identical": True}},
             "r": {"outcome": "pass", "vs_native": {"bitwise_identical": False}}}
    proven = stage.direct_row(scenario_, cells, {"status": "bit_identical"})["routes"]
    assert (proven["octave"]["equals_sealed_binding"], proven["r"]["equals_sealed_binding"]) == (True, False)
    unmapped = stage.direct_row(scenario_, cells, {"status": "layout_unmapped"})["routes"]
    assert unmapped["octave"]["equals_sealed_binding"] is None


def ledger_row(cli, mixed, pipeline, operands=0):
    row = {"published_cli": cli, "with-direct": {**mixed, "operands": {"reference": operands}}, "pipeline-only": pipeline}
    return row


def reference(version):
    return {"name": "NumPy group means", "language": "Python", "version": version}


def test_a_standalone_oracle_is_standalone_only_when_the_executed_reference_has_another_version():
    external = lambda version: {"kind": "external", "reference": reference(version)}
    split = ledger_row(external("numpy 2.5.5"), external("numpy 2.5.5"), external("numpy 1.26.4"))
    assert stage.identity_status(split) == "standalone_only_version_or_callable_split"
    same = ledger_row(external("numpy 2.5.5"), external("numpy 2.5.5"), external("numpy 2.5.5"), operands=3)
    assert stage.identity_status(same) == "same_reference_executed_in_pipeline"
    only = ledger_row({"kind": "native", "reference": {}}, external("numpy 1.26.4"), external("numpy 1.26.4"), operands=2)
    assert stage.identity_status(only) == "canonical_set_by_pipeline_reference_only"
    native = ledger_row({"kind": "native", "reference": {}}, {"kind": "native", "reference": {}}, external("numpy 1.26.4"))
    assert stage.identity_status(native) == "cli_native_reference"
    moved = ledger_row(external("numpy 2.5.5"), external("numpy 1.26.4"), external("numpy 1.26.4"), operands=1)
    assert stage.identity_status(moved) == "canonical_moved_by_pipeline_reference"


def test_the_summary_lists_each_gap_with_its_cause():
    absent = {host: {"outcome": "not_measured", "reason": "not measured"} for host in stage.N4A_HOSTS_NOT_MEASURED}
    rows = [
        {"method": "m", "case": "a", "r_sdk": {"outcome": "sealed"}, "cpp_pipeline": {"supported_by_probe": True},
         "direct_hosts": {"sealed_binding_vs_standalone_cpp": {"status": "layout_unmapped"}}, "n4a_hosts": absent},
        {"method": "m", "case": "b", "r_sdk": {"outcome": "sdk_refused", "reason": "finite"},
         "cpp_pipeline": {"supported_by_probe": False}, "direct_hosts": None, "n4a_hosts": absent},
    ]
    cases = {("m", "a"): {"cppNative": {}}}
    gaps = stage.gaps(rows, cases, {"m": {"status": "cli_native_reference"}})
    assert gaps["r_sdk"] == {"sdk_refused: finite": ["m/b"]}
    assert gaps["direct_hosts"].popitem()[1] == ["m/b"]
    assert [scopes for scopes in gaps["direct_hosts_output_link"].values()] == [["m/a"]]
    assert [scopes for scopes in gaps["cpp_native"].values()] == [["m/b"]]
    assert "no standalone C++ diagnostic fixture" in next(iter(gaps["cpp_native"]))
    assert gaps["n4a_octave"] == {"not measured": ["m/a", "m/b"]}


def test_a_plan_with_identity_errors_is_refused_and_has_no_override(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"errors": ["m/a: Methods revision is not the candidate"], "scopes": []}))
    arguments = ["stage", "--plan", str(plan), "--core-sdk", "core.js", "--out", str(tmp_path / "preview")]
    monkeypatch.setattr("sys.argv", ["run_diagnostic_stage", *arguments])
    with pytest.raises(SystemExit, match="1 identity errors"):
        stage.main()
    assert not (tmp_path / "preview").exists()
    monkeypatch.setattr("sys.argv", ["run_diagnostic_stage", *arguments, "--allow-plan-errors"])
    with pytest.raises(SystemExit) as refused:
        stage.main()
    assert refused.value.code == 2


def test_planned_roots_link_only_the_selected_methods_and_the_sealed_r_host(tmp_path):
    runs = tmp_path / "runs"
    for relative, name in (("python-sdk/extended", "m1"), ("python-sdk/extended", "m2"), ("python-sdk-extra/cuda", "m3")):
        (runs / relative / name).mkdir(parents=True)
    for name in ("m1", "m2"):
        (runs / stage.R_HOST / name).mkdir(parents=True)
    document = {"runs": str(runs), "scopes": [
        {"method": "m1", "suite": "extended", "r_sdk": {"outcome": "sealed"}},
        {"method": "m2", "suite": "extended", "r_sdk": {"outcome": "excluded"}},
        {"method": "m3", "suite": "cuda", "r_sdk": {"outcome": "not_in_cohort"}}]}
    roots, hosts = stage.link_roots(document, tmp_path / "out", {"m1", "m3"})
    assert sorted(path.name for path in roots) == ["cuda", "extended"]
    assert sorted(path.name for path in (tmp_path / "out/inputs/extended").iterdir()) == ["m1"]
    assert sorted(path.name for path in hosts.iterdir()) == ["m1"]
    _, none = stage.link_roots(document, tmp_path / "other", {"m3"})
    assert none is None


def test_a_bounded_warning_remains_visible_in_the_staged_status():
    assert stage.comparison_status([
        {"field": "beta", "status": "pass"},
        {"field": "variances", "status": "warning"},
    ]) == {"fields": 2, "failed": [], "status": "warning", "warnings": ["variances"]}
