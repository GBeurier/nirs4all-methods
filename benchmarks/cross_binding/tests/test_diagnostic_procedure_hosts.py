"""Check the raw-X diagnostic procedure-host harness on synthetic values: no host, no Methods build, no Core."""

import json
import math
import sys
import types
from pathlib import Path

import pytest

from benchmarks.cross_binding import diagnostic_procedure_evidence as evidence
from benchmarks.cross_binding import run_diagnostic_procedure_hosts as hosts
from benchmarks.cross_binding.diagnostic_procedure_routes import (
    BY_BINDING,
    ENGINE,
    EXECUTION_API,
    PROFILE,
    ROUTES,
)


def fields(**named):
    return {name: {"dtype": "float64", "shape": [len(values)], "values": values} for name, values in named.items()}


def outputs(**named):
    return [{"name": name, "kind": "double_matrix", "values": [[value] for value in values]}
            for name, values in named.items()]


def install_method(monkeypatch, init):
    """A fake ``n4m.roles.method_class`` whose constructor is ``init``."""
    method = type("Method", (), {"__init__": init})
    roles = types.ModuleType("n4m.roles")
    roles.method_class = lambda name: method
    monkeypatch.setitem(sys.modules, "n4m", types.ModuleType("n4m"))
    monkeypatch.setitem(sys.modules, "n4m.roles", roles)


# ---- parameters -----------------------------------------------------------------------------------------------


def test_expectation_params_are_witnesses_not_constructor_parameters(monkeypatch):
    install_method(monkeypatch, lambda self, window=3: None)
    params, witnesses = hosts.method_params("m", {"window": 5, "expected_confidence": 0.5})
    assert params == {"window": 5} and witnesses == {"expected_confidence": 0.5}


def test_unknown_parameter_is_refused_not_dropped(monkeypatch):
    install_method(monkeypatch, lambda self, window=3: None)
    with pytest.raises(hosts.Refused, match="beta"):
        hosts.method_params("m", {"window": 5, "beta": 1, "expected_x": 0})


def test_keyword_constructor_takes_every_parameter(monkeypatch):
    install_method(monkeypatch, lambda self, **options: None)
    assert hosts.method_params("m", {"expected_x": 1, "a": 2}) == ({"expected_x": 1, "a": 2}, {})


# ---- exact values ---------------------------------------------------------------------------------------------


def test_equality_is_bitwise_for_zero_and_nan():
    assert hosts.same_value("NaN", None) and hosts.same_value(math.nan, math.nan)
    assert not hosts.same_value(0.0, -0.0)
    assert hosts.same_value("Infinity", math.inf) and not hosts.same_value("Infinity", "-Infinity")
    assert not hosts.same_value(True, 1) and hosts.same_value(2, 2.0)


def test_wire_equal_compares_structure_and_numbers_not_spelling():
    assert hosts.wire_equal({"a": [1, "NaN", {"b": 2.0}]}, {"a": [1.0, None, {"b": 2}]})
    assert not hosts.wire_equal({"a": [1, 2]}, {"a": [1]})
    assert not hosts.wire_equal({"a": 1}, {"b": 1})
    assert not hosts.wire_equal({"a": 1}, [1])


# ---- projection of the archived fields ------------------------------------------------------------------------


def test_projection_names_the_same_name_or_the_unique_equal_output():
    native = outputs(score=[1.0, 2.0], other=[3.0, 4.0])
    archived = fields(score=[1.0, 2.0], renamed=[3.0, 4.0])
    assert hosts.project_fields(native, archived) == {
        "score": {"native": "score", "basis": "same name"},
        "renamed": {"native": "other", "basis": "unique bit-equal native output"}}


def test_projection_refuses_ambiguous_unmapped_and_diverging_fields():
    twins = outputs(a=[1.0, 2.0], b=[1.0, 2.0])
    with pytest.raises(hosts.Refused, match="2 native outputs"):
        hosts.project_fields(twins, fields(renamed=[1.0, 2.0]))
    with pytest.raises(hosts.Refused, match="0 native outputs"):
        hosts.project_fields(twins, fields(renamed=[9.0, 9.0]))
    with pytest.raises(hosts.Refused, match="differs from the native output of the same name"):
        hosts.project_fields(twins, fields(a=[1.0, 2.5]))


def test_projection_treats_nan_and_signed_zero_exactly():
    native = outputs(a=[math.nan, 0.0])
    assert hosts.project_fields(native, fields(a=[None, 0.0]))["a"]["basis"] == "same name"
    with pytest.raises(hosts.Refused):
        hosts.project_fields(native, fields(a=[None, -0.0]))


def test_field_cast_is_exact_or_refused():
    native = {"name": "n", "kind": "int64_vector", "values": [3, 4]}
    assert hosts.field_from_output(native, {"dtype": "int64", "shape": [2]})["values"] == [3, 4]
    with pytest.raises(hosts.Refused, match="non-integer"):
        hosts.field_from_output({"name": "n", "kind": "double_matrix", "values": [[1.5]]}, {"dtype": "int64", "shape": [1]})
    with pytest.raises(hosts.Refused, match="cannot fill"):
        hosts.field_from_output(native, {"dtype": "int64", "shape": [3]})
    nan = hosts.field_from_output({"name": "n", "kind": "double_matrix", "values": [["NaN"], [1.0]]},
                                  {"dtype": "float64", "shape": [2]})
    assert nan["values"] == [None, 1.0]


def test_projected_output_must_equal_the_archived_fields():
    template = {"id": "o", "fields": fields(score=[1.0, 2.0])}
    projection = {"score": {"native": "score", "basis": "same name"}}
    assert hosts.project_output(template, projection, outputs(score=[1.0, 2.0]))["fields"] == template["fields"]
    with pytest.raises(hosts.Refused, match="differs from the archived"):
        hosts.project_output(template, projection, outputs(score=[1.0, 3.0]))


def test_native_values_flatten_every_typed_output():
    assert hosts.native_values({"kind": "scalar", "value": 1.0}) == [1.0]
    assert hosts.native_values({"kind": "double_matrix", "values": [[1.0, 2.0], [3.0, 4.0]]}) == [1.0, 2.0, 3.0, 4.0]
    assert hosts.native_values({"kind": "string_vector", "values": ["a"]}) == ["a"]


# ---- planning -------------------------------------------------------------------------------------------------


def test_only_missing_cells_of_the_requested_routes_are_eligible():
    row = lambda name, **routes: {"method": "m", "scope": name,
                                  "routes": {k: {"decision": v} for k, v in routes.items()}}
    inventory = {"rows": [row("a", octave="eligible", r="covered"), row("b", octave="covered", r="refused"),
                          row("c", js_wasm="eligible")]}
    assert [r["scope"] for r in hosts.eligible(inventory, ("octave", "r"))] == ["a"]
    assert [r["scope"] for r in hosts.eligible(inventory, hosts.HOST_ROUTES)] == ["a", "c"]


def test_routes_are_one_per_binding_and_named_consistently():
    assert set(BY_BINDING) == set(hosts.HOST_ROUTES) and len(ROUTES) == 3
    assert all(route.run_id.endswith("-dag-binding") for route in ROUTES.values())


# ---- sealed-archive verification and staging ------------------------------------------------------------------


def sealed(route_id="octave-dag-binding", **changes):
    route = ROUTES[route_id]
    runtime = {"route_id": route_id, "execution_api": EXECUTION_API, "dag_version": "0.7.1",
               "checks": {"fit_free": True}, "field_projection": {"score": {}}, "methods_version": "1",
               "host_description": "host", "dag_version_extra": 1, **changes.pop("runtime", {})}
    archive = {"run": {"method": "m", "scenario": "s", "role": "binding", "runtime": runtime},
               "recipe": {"language": route.language, "profile": PROFILE, "engine": ENGINE,
                          "pipeline": [{"implementation": route.implementation, "operator": "n4m:m"}]},
               "result": {"outputs": [{"fields": {"score": {}}}]},
               "datasetSha256": "d" * 64, **changes}
    return archive


def run_record(archive, route_id="octave-dag-binding"):
    return {"id": route_id, "archive": f"s/{route_id}.n4a", "mode": "in-n4a", "role": "binding",
            "runtime": archive["run"]["runtime"]}


def test_host_archive_accepts_the_matching_chart_run():
    archive = sealed()
    assert evidence.host_archive("m", "s", run_record(archive), {"datasetSha256": "d" * 64}, archive)


@pytest.mark.parametrize("changes", [
    {"datasetSha256": "e" * 64},
    {"runtime": {"checks": {"fit_free": False}}},
    {"runtime": {"checks": {}}},
    {"runtime": {"field_projection": {"other": {}}}},
    {"runtime": {"execution_api": "other"}},
])
def test_host_archive_refuses_a_run_that_disagrees_with_the_case(changes):
    archive = sealed(**changes)
    with pytest.raises(ValueError, match="disagrees"):
        evidence.host_archive("m", "s", run_record(archive), {"datasetSha256": "d" * 64}, archive)


def test_procedure_hosts_refuses_unmatched_native_binary(monkeypatch):
    baseline = sealed(sha256="primary", runtime={"methods_revision": "revision", "methods_library_sha256": "rustic",
                                                "sdk_version": "version"})
    reference = sealed(sha256="reference")
    archive = sealed(runtime={"methods_revision": "revision", "native_library_sha256": "other", "matched_python_sdk": {
        "binding_archive_sha256": "primary", "reference_archive_sha256": "reference", "methods_revision": "revision",
        "methods_library_sha256": "rustic", "python_sdk_version": "version",
    }})

    def read_batch(paths, sdk, node):
        assert paths == [Path("native"), Path("reference"), Path("s/octave-dag-binding.n4a")]
        return [baseline, reference, archive]

    monkeypatch.setattr(evidence, "read_archives", read_batch)
    case = {"kind": "diagnostics", "id": "s", "native": "native", "reference": "reference"}
    with pytest.raises(ValueError, match="ran another Methods library"):
        evidence.procedure_hosts(Path("."), Path("."), "m", case, {"id": "s", "runs": [run_record(archive)]}, None, "node")


def test_measurement_counts_fields_outside_their_tolerance():
    archive = sealed()
    row = evidence.measurement(archive, [{"status": "pass"}, {"status": "fail"}])
    assert (row["nativeCheck"], row["nativeDelta"]["value"], row["language"]) == ("fail", 1, "Octave")
    assert evidence.measurement(archive, [{"status": "pass"}])["nativeCheck"] == "pass"


def stage_fixture(tmp_path, variants):
    source, stage = tmp_path / "source", tmp_path / "stage"
    receipt = {"method_id": "m", "cases": [{"id": "s", "runs": [{"id": "octave-dag-binding",
                                                                 "archive": "s/octave-dag-binding.n4a"}],
                                            "comparisons": []}]}
    (source / "m" / "s").mkdir(parents=True)
    (source / "m" / "comparison-index.json").write_text(json.dumps(receipt))
    (source / "m" / "s" / "octave-dag-binding.n4a").write_bytes(b"sealed")
    (stage / "m" / "s").mkdir(parents=True)
    catalog = {"m": {"cases": [{"id": "s"}], "scenarios": [{"id": "s", "variants": variants}]}}
    return source, stage, catalog


def test_staging_appends_rows_behind_existing_routes_and_writes_the_receipt(tmp_path, monkeypatch):
    source, stage, catalog = stage_fixture(tmp_path, [{"implementationType": "binding", "bindingRoute": "r"}])
    row = {"name": "x", "implementationType": "binding", "bindingRoute": "octave"}
    monkeypatch.setattr(evidence, "procedure_hosts", lambda *args: ([row], [{"label": "x", "path": "m/s/o.n4a"}]))
    assert evidence.stage_procedure_hosts(source, stage, catalog, None, "node") == 1
    case, scenario = catalog["m"]["cases"][0], catalog["m"]["scenarios"][0]
    assert [v["bindingRoute"] for v in scenario["variants"]] == ["r", "octave"]
    assert case["diagnosticProcedureHostReceipt"] == "m/s/dag-procedure-diagnostic-receipt.json"
    assert (stage / "m" / "s" / "octave-dag-binding.n4a").read_bytes() == b"sealed"
    with pytest.raises(ValueError, match="already has a matched run"):
        evidence.stage_procedure_hosts(source, stage, catalog, None, "node")


def test_staging_keeps_the_existing_receipt_when_another_host_is_added(tmp_path, monkeypatch):
    source, stage, catalog = stage_fixture(tmp_path, [])
    index = source / "m" / "comparison-index.json"
    record = json.loads(index.read_bytes())
    case = record["cases"][0]
    case["comparisons"] = [{"status": "pass", "left": "octave-dag-binding"}]
    index.write_text(json.dumps(record))

    def verified_rows(directory, stage, method, case, receipt, sdk, node):
        [run] = receipt["runs"]
        route = ROUTES[run["id"]]
        return ([{"name": route.implementation, "implementationType": "binding", "bindingRoute": route.binding}],
                [{"label": route.implementation, "path": f"{method}/{run['archive']}"}])

    monkeypatch.setattr(evidence, "procedure_hosts", verified_rows)
    assert evidence.stage_procedure_hosts(source, stage, catalog, None, "node") == 1
    previous = json.loads(index.read_bytes())["cases"][0]
    [next_route] = [route for route in ROUTES.values() if route.binding == "js_wasm"]
    archive_path = f"s/{next_route.run_id}.n4a"
    case["runs"] = [{"id": next_route.run_id, "archive": archive_path}]
    case["comparisons"] = [{"status": "pass", "left": next_route.run_id}]
    (source / "m" / archive_path).write_bytes(b"second archive")
    index.write_text(json.dumps(record))

    assert evidence.stage_procedure_hosts(source, stage, catalog, None, "node") == 1
    staged_case = catalog["m"]["cases"][0]
    merged = json.loads((stage / staged_case["diagnosticProcedureHostReceipt"]).read_bytes())
    assert merged == {"id": "s", "runs": previous["runs"] + case["runs"],
                      "comparisons": previous["comparisons"] + case["comparisons"]}
    assert (stage / "m" / previous["runs"][0]["archive"]).read_bytes() == b"sealed"
    assert (stage / "m" / archive_path).read_bytes() == b"second archive"


def test_staging_never_replaces_a_route_another_run_already_covers(tmp_path, monkeypatch):
    source, stage, catalog = stage_fixture(tmp_path, [{"implementationType": "binding", "bindingRoute": "octave"}])
    monkeypatch.setattr(evidence, "procedure_hosts", lambda *args: (
        [{"name": "x", "implementationType": "binding", "bindingRoute": "octave"}], []))
    with pytest.raises(ValueError, match="already has a matched run"):
        evidence.stage_procedure_hosts(source, stage, catalog, None, "node")


def test_host_description_names_the_exact_host_version():
    assert hosts.host_description("octave", {"octave": "10.3.0"}) == "GNU Octave 10.3.0"
    assert hosts.host_description("r", {"r": "R version 4.3.3 (2024-02-29)"}) == "R version 4.3.3 (2024-02-29)"
    wasm = {"node_version": "v24.16.0", "core_revision": "ccad3b957a40b540dabf35175ffde705ecfc44eb"}
    assert hosts.host_description("js_wasm", wasm) == "Node v24.16.0 · Core JS/WASM ccad3b95"
