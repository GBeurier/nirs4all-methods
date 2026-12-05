"""Check the typed diagnostic inventory join on synthetic archives, without a matrix, a host or an owner build."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import pytest

from benchmarks.cross_binding import diagnostic_typed_inventory as inventory

LIBRARY = "1" * 64


def archive(path: Path, method: str, *, auxiliary=None, fit_extra=None, dtype="float64", values=None, entry=None,
            library=LIBRARY, cuda=False) -> tuple[str, str]:
    """Write a sealed case archive; return its container digest and its dataset member digest."""
    fit = {"sample_ids": ["a", "b"], "x": {"dtype": dtype, "shape": [2, 2], "values": values or [1.0, 2.0, 3.0, 4.0]},
           **(fit_extra or {})}
    members = {
        "dataset.json": json.dumps({"fit": fit, **({"auxiliary": auxiliary} if auxiliary else {})}).encode(),
        "recipe.json": json.dumps({"pipeline": [{"entry": entry or method, "parameters": {"k": 1}}]}).encode(),
        "run.json": json.dumps({"method": method, "runtime": {
            "methods_revision": "e" * 40, "methods_library_sha256": library,
            "methods_build_info": f"n4m-build-capabilities-v1;blas=0;openmp=0;cuda={int(cuda)}"}}).encode(),
    }
    manifest = {"members": [{"path": name, "sha256": hashlib.sha256(raw).hexdigest()} for name, raw in members.items()]}
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_STORED) as container:
        container.writestr("manifest.json", json.dumps(manifest))
        for name, raw in members.items():
            container.writestr(name, raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())
    return hashlib.sha256(buffer.getvalue()).hexdigest(), hashlib.sha256(members["dataset.json"]).hexdigest()


ADMISSION = {
    "schema": inventory.ADMISSION_SCHEMA, "methods_library_sha256": LIBRARY,
    "admitted": ["n4m:utilities.hotelling_t2", "n4m:diagnostics.local_density"],
    "role_admitted": {"n4m:diagnostics.local_density": {"target_domain": "optional"},
                      "n4m:utilities.transfer_metrics": {"target_domain": "required"}},
    "methods": {
        "utilities.hotelling_t2": {"kind": "procedure", "roles": ["generic"], "required_inputs": [], "optional_inputs": []},
        "diagnostics.local_density": {"kind": "procedure", "roles": ["generic"], "required_inputs": [],
                                      "optional_inputs": ["target_domain"]},
        "utilities.transfer_metrics": {"kind": "procedure", "roles": ["generic"], "required_inputs": ["target_domain"],
                                       "optional_inputs": []},
        "utilities.moments": {"kind": "procedure", "roles": ["generic"], "required_inputs": ["y"], "optional_inputs": []},
    },
}


def case(method="utilities.hotelling_t2", **kwargs):
    path = Path(kwargs.pop("directory")) / "case.n4a"
    archive(path, method, **kwargs)
    return inventory.read_case(path)


def test_an_x_only_float64_case_of_an_admitted_procedure_is_the_raw_x_class(tmp_path):
    klass, reasons = inventory.classify("utilities.hotelling_t2", case(directory=tmp_path), ADMISSION, LIBRARY)
    assert (klass, reasons) == ("raw_x_procedure", [])


def test_an_optional_role_the_archive_used_is_a_reference_role_scope_not_a_raw_x_one(tmp_path):
    used = case("diagnostics.local_density", directory=tmp_path, auxiliary={"target_domain": {}})
    assert inventory.classify("diagnostics.local_density", used, ADMISSION, LIBRARY)[0] == "reference_role_required"
    unused = case("diagnostics.local_density", directory=tmp_path / "other")
    assert inventory.classify("diagnostics.local_density", unused, ADMISSION, LIBRARY)[0] == "raw_x_procedure"


def test_a_required_reference_role_is_a_reference_role_scope(tmp_path):
    transfer = case("utilities.transfer_metrics", directory=tmp_path, auxiliary={"target_domain": {}})
    assert inventory.classify("utilities.transfer_metrics", transfer, ADMISSION, LIBRARY)[0] == "reference_role_required"


@pytest.mark.parametrize("auxiliary, fit_extra", [({"target": {}}, None), (None, {"y": {}}), ({"target_domain": {}, "fold_ids": {}}, None)])
def test_an_operand_no_chart_routes_is_a_named_role_scope(tmp_path, auxiliary, fit_extra):
    moved = case("utilities.moments", directory=tmp_path, auxiliary=auxiliary, fit_extra=fit_extra)
    klass, reasons = inventory.classify("utilities.moments", moved, ADMISSION, LIBRARY)
    assert klass == "named_role_required" and reasons


def test_a_method_without_a_role_manifest_entry_has_no_generic_procedure(tmp_path):
    other = case("diagnostics.hdbscan", directory=tmp_path)
    assert inventory.classify("diagnostics.hdbscan", other, ADMISSION, LIBRARY)[0] == "no_generic_procedure_role"


@pytest.mark.parametrize("kwargs, fragment", [({"dtype": "float32"}, "float32"), ({"library": "2" * 64}, "another Methods library")])
def test_a_raw_case_that_a_host_could_not_reproduce_is_invalid(tmp_path, kwargs, fragment):
    klass, reasons = inventory.classify("utilities.hotelling_t2", case(directory=tmp_path, **kwargs), ADMISSION, LIBRARY)
    assert klass == "invalid_archive" and fragment in reasons[0]


def test_non_finite_matrix_entries_are_counted_not_dropped(tmp_path):
    record = case(directory=tmp_path, values=[1.0, None, "inf", 4.0])
    assert record["non_finite_values"] == 2


PROBES = {host: {capability: {"present": present, "owner": "core", "searched": "src", "files_searched": 3}
                 for capability, present in {"raw_x_chart": True, "reference_roles": False}.items()}
          for host in ("r", "js_wasm", "octave", "rust_linked", "rust_dynamic")}


def decision(route, klass, status="missing", reasons=(), r_sdk=None, probes=PROBES):
    return inventory.route_decision(route, status, klass, list(reasons), probes, r_sdk)


def test_a_host_without_a_procedure_chart_is_blocked_whatever_the_scope(tmp_path):
    chartless = {**PROBES, "rust_dynamic": {**PROBES["rust_dynamic"], "raw_x_chart": {
        **PROBES["rust_dynamic"]["raw_x_chart"], "present": False}}}
    cell = decision("rust_dynamic", "raw_x_procedure", probes=chartless)
    assert (cell["decision"], cell["blocker"]) == ("blocked", "no_host_procedure_chart")


def test_a_raw_x_scope_is_eligible_on_every_host_with_a_chart():
    routes = ("js_wasm", "octave", "r", "rust_dynamic", "rust_linked")
    assert [decision(route, "raw_x_procedure")["decision"] for route in routes] == ["eligible"] * 5


def test_a_reference_role_scope_names_the_missing_host_capability():
    cell = decision("js_wasm", "reference_role_required")
    assert cell["blocker"] == "host_binds_no_reference_role" and cell["capability"]["present"] is False


def test_the_sdk_refusal_of_the_r_cohort_travels_with_the_cell():
    cell = decision("r", "raw_x_procedure", r_sdk={"outcome": "sdk_refused", "code": "r_sdk_input_validation"})
    assert cell["r_sdk"]["code"] == "r_sdk_input_validation"


def test_a_covered_cell_and_a_cuda_sweep_scope_are_never_planned():
    assert decision("js_wasm", "raw_x_procedure", status="covered_by_matched_check")["decision"] == "not_missing"
    assert decision("js_wasm", "excluded_cuda_sweep")["decision"] == "excluded"


def matrix_for(tmp_path, scopes):
    methods = {}
    for method, case_id, container, dataset, missing in scopes:
        bindings = {route: {"status": "missing" if route in missing else "covered_by_matched_check"}
                    for route in inventory.ROUTES}
        methods.setdefault(method, {"scopes": []})["scopes"].append({
            "id": case_id, "operation": "diagnostics", "dataset_sha256": dataset,
            "primary": {"path": f"{method}/{case_id}/python-binding.n4a", "sha256": container}, "bindings": bindings})
    return {"schema": "nirs4all-methods.sdk-release-matrix.v1", "release_sha": "e" * 40, "sdk_index_sha256": "5" * 64,
            "methods": methods}


def test_the_join_refuses_a_preview_archive_the_matrix_did_not_measure(tmp_path):
    container, dataset = archive(tmp_path / "utilities.hotelling_t2/a/python-binding.n4a", "utilities.hotelling_t2")
    good = ("utilities.hotelling_t2", "a", container, dataset, {"js_wasm", "octave"})
    stale = ("utilities.hotelling_t2", "b", "0" * 64, dataset, {"js_wasm"})
    archive(tmp_path / "utilities.hotelling_t2/b/python-binding.n4a", "utilities.hotelling_t2")
    matrix = matrix_for(tmp_path, [good, stale])
    result = inventory.build_inventory(matrix, tmp_path, ADMISSION, PROBES, {}, LIBRARY)
    assert [row["scope"] for row in result["rows"]] == ["a"]
    assert any("not the one the matrix measured" in error for error in result["errors"])
    summary = inventory.summarize(result["rows"])
    assert summary["missing_cells"] == 2
    assert summary["decisions_by_route"]["js_wasm"] == {"eligible": 1}


def test_a_cuda_run_is_excluded_from_the_plan(tmp_path):
    container, dataset = archive(tmp_path / "utilities.hotelling_t2/a/python-binding.n4a", "utilities.hotelling_t2",
                                 cuda=True)
    matrix = matrix_for(tmp_path, [("utilities.hotelling_t2", "a", container, dataset, {"js_wasm"})])
    [row] = inventory.build_inventory(matrix, tmp_path, ADMISSION, PROBES, {}, LIBRARY)["rows"]
    assert row["class"] == "excluded_cuda_sweep" and row["routes"]["js_wasm"]["decision"] == "excluded"


def test_a_family_outside_the_lane_is_not_planned(tmp_path):
    container, dataset = archive(tmp_path / "aom_pop.x/a/python-binding.n4a", "aom_pop.x")
    matrix = matrix_for(tmp_path, [("aom_pop.x", "a", container, dataset, {"js_wasm"})])
    assert inventory.build_inventory(matrix, tmp_path, ADMISSION, PROBES, {}, LIBRARY)["rows"] == []


AOM_ADMISSION = {
    **ADMISSION, "admitted": [*ADMISSION["admitted"], "n4m:aom_pop.linear_ridge_grid"],
    "methods": {
        **ADMISSION["methods"],
        "aom_pop.linear_ridge_grid": {"kind": "procedure", "roles": ["generic"], "required_inputs": [], "optional_inputs": []},
        "aom_pop.aom_chain_scores": {"kind": "procedure", "roles": ["generic"], "required_inputs": ["fold_ids", "y"],
                                     "optional_inputs": []},
        "aom_pop.aom_pls": {"kind": "estimator", "roles": ["regressor"], "required_inputs": ["y"], "optional_inputs": []},
    },
}


def test_the_range_is_the_native_role_manifest_not_a_family_prefix():
    in_range = inventory.in_range
    assert in_range("aom_pop.linear_ridge_grid", AOM_ADMISSION) and in_range("aom_pop.aom_chain_scores", AOM_ADMISSION)
    assert in_range("diagnostics.hdbscan", AOM_ADMISSION) and in_range("utilities.unlisted", AOM_ADMISSION)
    assert not in_range("aom_pop.aom_pls", AOM_ADMISSION) and not in_range("aom_pop.x", AOM_ADMISSION)


def test_the_original_aom_procedures_are_planned_and_one_that_needs_operands_is_blocked(tmp_path):
    scopes = []
    for method, fit_extra in (("aom_pop.linear_ridge_grid", None), ("aom_pop.aom_chain_scores", {"y": {}, "fold_ids": {}}),
                              ("aom_pop.aom_pls", None)):
        container, dataset = archive(tmp_path / f"{method}/a/python-binding.n4a", method, fit_extra=fit_extra)
        scopes.append((method, "a", container, dataset, {"js_wasm", "rust_dynamic"}))
    result = inventory.build_inventory(matrix_for(tmp_path, scopes), tmp_path, AOM_ADMISSION, PROBES, {}, LIBRARY)
    rows = {row["method"]: row for row in result["rows"]}
    assert result["errors"] == [] and sorted(rows) == ["aom_pop.aom_chain_scores", "aom_pop.linear_ridge_grid"]
    grid = rows["aom_pop.linear_ridge_grid"]
    assert grid["class"] == "raw_x_procedure"
    assert {route: grid["routes"][route]["decision"] for route in ("js_wasm", "rust_dynamic", "octave")} == {
        "js_wasm": "eligible", "rust_dynamic": "eligible", "octave": "not_missing"}
    chain = rows["aom_pop.aom_chain_scores"]
    cell = chain["routes"]["rust_dynamic"]
    assert (chain["class"], cell["decision"], cell["blocker"]) == ("named_role_required", "blocked", "named_role_required")
    assert any("fold_ids, y" in reason for reason in chain["reasons"])
    assert inventory.summarize(result["rows"])["eligible_scopes_by_method"] == {"aom_pop.linear_ridge_grid": 1}


def test_the_cohort_entries_are_the_manifest_procedures_of_each_suite_in_the_families_asked_for():
    registries = {"extended": {("diagnostics.local_density", "a"): 1, ("aom_pop.aom_pls", "a"): 1},
                  "supplemental": {("aom_pop.linear_ridge_grid", "a"): 1, ("aom_pop.linear_ridge_grid", "b"): 1,
                                   ("aom_pop.aom_chain_scores", "a"): 1, ("diagnostics.hdbscan", "a"): 1}}
    assert inventory.cohort_entries(AOM_ADMISSION, ("aom_pop.",), registries) == {
        "extended": [], "supplemental": ["aom_pop.aom_chain_scores", "aom_pop.linear_ridge_grid"]}
    assert inventory.cohort_entries(AOM_ADMISSION, ("aom_pop.", "diagnostics."), registries)["extended"] == [
        "diagnostics.local_density"]


def test_a_probe_reports_each_match_so_the_claim_can_be_rechecked(tmp_path):
    (tmp_path / "bindings/rust").mkdir(parents=True)
    (tmp_path / "bindings/rust/lib.rs").write_text("fn a() {}\nfn run_terminal_procedure() {}\n")
    roots = {"core": tmp_path, "dag": tmp_path}
    found = inventory.probe_capabilities(roots)
    assert found["rust_linked"]["raw_x_chart"]["present"] is True
    assert found["rust_linked"]["raw_x_chart"]["first_matches"] == ["bindings/rust/lib.rs:2"]
    assert found["octave"]["raw_x_chart"]["present"] is False
