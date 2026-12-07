"""Check the raw-X diagnostic procedure-host harness on synthetic values: no host, no Methods build, no Core."""

import hashlib
import json
import math
import struct
import sys
import types
from pathlib import Path

import pytest

from benchmarks.cross_binding import diagnostic_procedure_evidence as evidence
from benchmarks.cross_binding import paired_procedure_results as paired
from benchmarks.cross_binding import procedure_chart_attestation as attestation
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


def test_multiblock_chart_keeps_holdout_ids_and_calibration_operands():
    from benchmarks.cross_binding.host_diagnostic_charts import (
        chart_input,
        chart_output,
    )

    dataset = {
        "fit": {"x": [[1.0, 2.0], [3.0, 4.0]], "y": [-1.0, 1.0], "sample_ids": ["fit-a", "fit-b"]},
        "evaluate": {"x": [[5.0, 6.0], [7.0, 8.0]], "sample_ids": ["query-b", "query-a"]},
    }
    step = {"operation": "heldout_predict", "blocks": [1, 1], "params": {"n_components_per_block": [1, 1]}}
    partition, ids, query, parameters = chart_input(dataset, step, "models.multiblock.so_pls")
    assert partition == "evaluate" and ids == ["query-b", "query-a"]
    assert query.tolist() == dataset["evaluate"]["x"]
    assert parameters["fit_x"] == [1.0, 2.0, 3.0, 4.0]
    assert parameters["fit_y"] == [-1.0, 1.0]
    baseline = {"name": "heldout_response_values", "sample_ids": ids, "shape": [2, 1], "values": [[0.0], [0.0]]}
    field = {"name": baseline["name"], "kind": "double_matrix", "rows": 2, "cols": 1, "values": [[1.0], [2.0]]}
    assert chart_output([field], baseline, ids)["values"] == [[1.0], [2.0]]
    with pytest.raises(ValueError, match="archived output"):
        chart_output([field], baseline, ids[::-1])
    with pytest.raises(ValueError, match="block widths"):
        chart_input(dataset, dict(step, blocks=[1, 2]), "models.multiblock.so_pls")


def test_optional_analysis_chart_keeps_calibration_and_validation_separate():
    from benchmarks.cross_binding.host_diagnostic_charts import (
        FANOVA_METHOD,
        MIXED_EFFECTS_METHOD,
        chart_input,
    )

    dataset = {
        "fit": {"sample_ids": ["fit-2", "fit-1"], "x": {"values": [2.0, 1.0], "shape": [2, 1]},
                "y": {"values": [-1.0, 0.5], "shape": [2]}},
        "evaluate": {"sample_ids": ["val-1"], "x": {"values": [0.2], "shape": [1, 1]},
                     "y": {"values": [0.7], "shape": [1]}},
        "auxiliary": {"types": {"values": [0], "shape": [1]}, "domain": {"values": [0.0, 2.0], "shape": [1, 2]}},
    }
    partition, ids, x, params = chart_input(dataset, {"entry": "fanova", "parameters": {"seed": 31}}, FANOVA_METHOD)
    assert partition == "fit" and ids == dataset["fit"]["sample_ids"]
    assert x.tolist() == [[2.0], [1.0]]
    assert params == {"fit_y": [-1.0, 0.5], "validation_x": [0.2], "validation_y": [0.7], "entry": "fanova",
                      "seed": 31, "num_trees": 16, "min_samples_leaf": 1, "max_depth": 8,
                      "types": [0], "domain": [0.0, 2.0]}

    mixed = {"fit": dataset["fit"], "auxiliary": {"group_matrix": {"values": [0, 2, 1, 3], "shape": [2, 2]}}}
    partition, ids, _, params = chart_input(mixed, {"entry": "mixed", "parameters": {"reml": 0}}, MIXED_EFFECTS_METHOD)
    assert partition == "fit" and ids == dataset["fit"]["sample_ids"]
    assert params == {"entry": "mixed", "reml": 0, "fit_y": [-1.0, 0.5], "group_matrix": [0, 2, 1, 3],
                      "group_cols": 2, "max_evaluations": 3000, "tolerance": 1e-10}


def test_paired_chart_reference_rows_use_the_verified_separate_domain():
    ids = ["fit-1", "fit-2"]
    reference_ids = ["case-target_domain-1", "case-target_domain-2"]
    source = {
        "dataset": {"fit": {"x": {"shape": [2, 3]}},
                    "auxiliary": {"target_domain": {"dtype": "float64", "shape": [2, 3]}}},
        "datasetSha256": "a" * 64, "run": {"scenario": "case", "method": "diagnostics.local_density"},
    }
    result = {"node_id": "chart:diagnostic", "role_inputs": {"y": "x", "target_domain": "x_reference"},
              "role_sample_ids": {"y": ids, "target_domain": reference_ids}}
    key = "chart:diagnostic.x_reference"
    record = {"input_data_identities": [{"requirement_key": key, "data_content_fingerprint": "a" * 64}],
              "procedure_references": [{"requirement_key": key, "sample_ids": reference_ids}]}
    assert paired.role_rows_match(record, result, source, ids)
    assert not paired.role_rows_match(record, result, source, ids[::-1])
    record["procedure_references"][0]["sample_ids"] = reference_ids[::-1]
    assert not paired.role_rows_match(record, result, source, ids)
    record["procedure_references"][0]["sample_ids"] = reference_ids
    record["input_data_identities"][0]["data_content_fingerprint"] = "b" * 64
    assert not paired.role_rows_match(record, result, source, ids)


def test_transfer_metrics_requires_an_identity_paired_target_domain():
    ids = ["fit-1", "fit-2"]
    source = {
        "dataset": {"fit": {"x": {"shape": [2, 3]}},
                    "auxiliary": {"target_domain": {"dtype": "float64", "shape": [2, 3]}}},
        "datasetSha256": "a" * 64, "run": {"scenario": "case", "method": "utilities.transfer_metrics"},
    }
    result = {"node_id": "chart:diagnostic", "role_inputs": {"paired_target_domain": "x_reference"},
              "role_sample_ids": {"paired_target_domain": ids}}
    key = "chart:diagnostic.x_reference"
    record = {"input_data_identities": [{"requirement_key": key, "data_content_fingerprint": "a" * 64}],
              "procedure_references": [{"requirement_key": key, "sample_ids": ids}]}
    assert paired.role_rows_match(record, result, source, ids)
    assert not paired.role_rows_match(record, result, source, ids[::-1])
    result["role_inputs"] = {"target_domain": "x_reference"}
    result["role_sample_ids"] = {"target_domain": ids}
    assert not paired.role_rows_match(record, result, source, ids)


def test_normalization_requires_the_archived_baseline_values_in_order():
    ids = [f"normalize_loss-exact-ratios-fit-{i}" for i in range(1, 5)]
    baselines = {"dtype": "float64", "shape": [4], "values": [2.0, 2.0, 4.0, 8.0]}
    source = {
        "dataset": {"fit": {"sample_ids": ids}, "auxiliary": {"baselines": baselines}},
        "datasetSha256": "a" * 64, "run": {"method": "model_selection.normalize_loss"},
    }
    result = {"node_id": "chart:diagnostic", "role_inputs": {"y": "x"}, "role_sample_ids": {"y": ids}}
    record = {"input_data_identities": [{
        "requirement_key": "chart:diagnostic.x",
        "data_content_fingerprint": "a" * 64,
        "target_content_fingerprint": "3c44a96fcc7170384c493be66f740ea29d798f6d020c175517cbf31b7d5fad7b",
    }]}
    assert paired.role_rows_match(record, result, source, ids)
    baselines["values"][-1] = 4.0
    assert not paired.role_rows_match(record, result, source, ids)


def test_numpy_normalization_refusal_is_derived_from_data_not_the_scenario_flag():
    from dataclasses import replace

    import numpy as np

    from benchmarks.cross_binding import sdk_diagnostic_supplements as profiles

    cases = [case for (method, _), case in profiles.profiles().items() if method == profiles.NORMALIZE]
    assert len(cases) == 4
    for case in cases:
        expected = case.parameters["invalid"]
        result = profiles.evaluate(replace(case, parameters={"invalid": not expected}), case.inputs, reference=True)
        if expected:
            assert result == {"status": 1}
        else:
            np.testing.assert_array_equal(result["loss_ratios"], [0.0, 1.5, 2.0, 0.125])


def test_refusal_proof_requires_the_actual_native_domain_error():
    from benchmarks.cross_binding.diagnostic_refusals import (
        DOMAIN_ERROR,
        refusal_status,
    )

    rust = f"runtime validation failed: libn4m InvalidArgument (1): {DOMAIN_ERROR}"
    octave = f"RuntimeError: octave adapter refused: n4m_procedure_mex: procedure_run: invalid argument ({DOMAIN_ERROR})"
    assert refusal_status("rust_dynamic", rust) == 1
    assert refusal_status("octave", octave) == 1
    assert refusal_status("r", f"RuntimeError: r adapter refused: n4m_procedure_run: invalid argument ({DOMAIN_ERROR})") == 1
    with pytest.raises(ValueError, match="native invalid-argument error"):
        refusal_status("rust_dynamic", rust.replace("(1)", "(2)"))
    with pytest.raises(ValueError, match="native invalid-argument error"):
        refusal_status("octave", f"Procedure parameter invalid: {DOMAIN_ERROR}")


def test_feature_axis_belongs_to_the_input_columns_not_its_sample_ids():
    ids = ["fit-1", "fit-2"]
    axis = {"dtype": "float64", "shape": [3], "values": [1400.0, 1450.0, 1500.0]}
    source = {
        "dataset": {"fit": {"x": {"shape": [2, 3]}}, "auxiliary": {"axis": axis}},
        "datasetSha256": "a" * 64, "run": {"method": "utilities.signal_type_detector"},
    }
    record = {"input_data_identities": [{
        "requirement_key": "chart:diagnostic.x",
        "data_content_fingerprint": "a" * 64,
    }]}
    result = {"node_id": "chart:diagnostic", "input_port": "x", "role_inputs": {"axis": "x"},
              "role_sample_ids": {}}
    assert paired.role_rows_match(record, result, source, ids)
    original = paired.axis_fingerprint(source)
    axis["values"][1] = 1460.0
    assert paired.axis_fingerprint(source) != original
    assert not paired.role_rows_match(record, {**result, "role_sample_ids": {"axis": ids}}, source, ids)
    axis["values"].pop()
    assert not paired.role_rows_match(record, result, source, ids)


def test_paired_int64_identity_binds_source_bytes_and_row_order():
    ids = ["fit-1", "fit-2"]
    integers = [9007199254740993, -9223372036854775808]
    source = {
        "dataset": {"fit": {"sample_ids": ids}},
        "recipe": {"pipeline": [{"parameters": {"labels_a": [
            {"integer_decimal": str(integers[0])}, integers[1],
        ]}}]},
        "memberSha256": {"recipe": "a" * 64},
        "run": {"method": "diagnostics.adjusted_rand_index"},
    }
    descriptor = {
        "recipe_sha256": "a" * 64, "field": "labels_a", "sample_ids": ids,
        "int64_le_sha256": hashlib.sha256(struct.pack("<2q", *integers)).hexdigest(),
    }
    fingerprint = hashlib.sha256(json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    record = {"input_data_identities": [{
        "requirement_key": "chart:diagnostic.x_labels", "data_content_fingerprint": fingerprint,
    }]}
    result = {"node_id": "chart:diagnostic", "role_inputs": {"labels": "x_labels"}}
    [identity] = paired.paired_input_identities(record, result, source, ids)
    assert identity["id"] == "labels" and identity["identity"]["fingerprint"] == fingerprint
    with pytest.raises(ValueError, match="exact archived integers"):
        paired.paired_input_identities(record, result, source, ids[::-1])
    source["recipe"]["pipeline"][0]["parameters"]["labels_a"][0] = integers[0] - 1
    with pytest.raises(ValueError, match="exact archived integers"):
        paired.paired_input_identities(record, result, source, ids)


# ---- parameters -----------------------------------------------------------------------------------------------


def test_expectation_params_are_witnesses_not_constructor_parameters(monkeypatch):
    install_method(monkeypatch, lambda self, window=3: None)
    params, witnesses = hosts.method_params("m", {"window": 5, "expected_confidence": 0.5})
    assert params == {"window": 5} and witnesses == {"expected_confidence": 0.5}


def test_unknown_parameter_is_refused_not_dropped(monkeypatch):
    install_method(monkeypatch, lambda self, window=3: None)
    with pytest.raises(hosts.Refused, match="beta"):
        hosts.method_params("m", {"window": 5, "beta": 1, "expected_x": 0})


def test_archived_hdbscan_ordinals_and_flags_use_the_owner_parameter_types():
    method = "diagnostics.hdbscan"
    assert hosts.method_params(method, {"selection_method": 0}) == ({"selection_method": "eom"}, {})
    assert hosts.method_params(method, {"selection_method": 1}) == ({"selection_method": "leaf"}, {})
    assert hosts.method_params(method, {"allow_single_cluster": 0}) == ({"allow_single_cluster": False}, {})
    assert hosts.method_params(method, {"allow_single_cluster": 1}) == ({"allow_single_cluster": True}, {})
    with pytest.raises(hosts.Refused, match="invalid archived selection_method"):
        hosts.method_params(method, {"selection_method": -1})
    with pytest.raises(hosts.Refused, match="invalid archived allow_single_cluster"):
        hosts.method_params(method, {"allow_single_cluster": 2})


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
    with pytest.raises(hosts.Refused, match="differs from native output a"):
        hosts.project_fields(twins, fields(a=[1.0, 2.5]))


def test_assignment_uses_declared_axis_names_even_when_both_axes_match():
    method = "diagnostics.linear_sum_assignment"
    archived = fields(assignment_rows=[0, 1], assignment_columns=[0, 1])
    native = outputs(row_ind=[0, 1], col_ind=[0, 1])
    mapping = hosts.project_fields(native, archived, method)
    assert {field: value["native"] for field, value in mapping.items()} == {
        "assignment_rows": "row_ind", "assignment_columns": "col_ind"}
    with pytest.raises(hosts.Refused, match="differs from native output row_ind"):
        hosts.project_fields(outputs(row_ind=[1, 0], col_ind=[0, 1]), archived, method)


def test_ranking_projects_the_declared_c_abi_columns_on_capture_and_replay():
    method = "model_selection.ranking"
    native = [
        {"name": "candidates", "kind": "double_matrix",
         "values": [[10, 0, 2.5, 3, 5, 0, 2, 1, 2, 2], [12, 0, 1.5, 3, 5, 0, 2, 1, 2, 1]]},
        {"name": "summary", "kind": "double_matrix", "values": [[3, 2, 5, 1, 0.5, 1, 1, 0, 0.48]]},
    ]
    archived = fields(average_ranks=[2.5, 1.5], friedman_statistic=[0.5], friedman_p_value=[0.48])
    mapping = hosts.project_fields(native, archived, method)
    template = {"operation": method, "fields": archived}
    assert hosts.project_output(template, mapping, native)["fields"] == archived
    with pytest.raises(hosts.Refused, match="differs from its declared C ABI column"):
        hosts.project_fields(native, {**archived, **fields(average_ranks=[2.0, 1.0])}, method)
    with pytest.raises(hosts.Refused, match="does not declare its C ABI column"):
        hosts.project_output(template, {**mapping, "friedman_p_value": {**mapping["friedman_p_value"], "column": 4}}, native)


def test_projection_treats_nan_and_signed_zero_exactly():
    native = outputs(a=[math.nan, 0.0])
    assert hosts.project_fields(native, fields(a=[None, 0.0]))["a"]["basis"] == "same name"
    with pytest.raises(hosts.Refused):
        hosts.project_fields(native, fields(a=[None, -0.0]))


def test_float_fields_accept_the_dag_infinity_spelling_with_the_same_sign():
    native = outputs(lambda_death=[1.0, "Infinity"])
    assert hosts.project_fields(native, fields(lambda_death=[1.0, "inf"]))["lambda_death"]["native"] == "lambda_death"
    with pytest.raises(hosts.Refused, match="differs from native output lambda_death"):
        hosts.project_fields(native, fields(lambda_death=[1.0, "-inf"]))


def test_field_cast_is_exact_or_refused():
    native = {"name": "n", "kind": "int64_vector", "values": [3, 4]}
    assert hosts.field_from_output(native, {"dtype": "int64", "shape": [2]})["values"] == [3, 4]
    raw = {"name": "labels", "kind": "int64_vector", "values": ["-9223372036854775808", "9223372036854775807"]}
    assert hosts.field_from_output(raw, {"dtype": "int64", "shape": [2]})["values"] == [-(2**63), 2**63 - 1]
    with pytest.raises(hosts.Refused, match="out-of-range"):
        hosts.field_from_output({**raw, "values": ["9223372036854775808"]}, {"dtype": "int64", "shape": [1]})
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


def test_paired_regression_decodes_r_squared_and_the_success_status_separately():
    expected = {"fields": fields(r_squared=[-4.0], status=[0.0])}
    projection = {"r_squared": {"status": "bit_equal", "native_output": "r2_significand"},
                  "status": {"status": "bit_equal", "native_output": "status"}}
    chart = {"phase": "REFIT", "outputs": [
        {"name": "r2_significand", "kind": "scalar", "value": -0.5},
        {"name": "r2_exponent", "kind": "scalar", "value": 3.0},
    ]}
    actual, missing = paired.project_output(expected, chart, projection, "diagnostics.regression_scores")
    assert actual == expected and not missing


def test_paired_regression_metrics_use_named_outputs_and_preserve_undefined_ratios():
    archived = fields(residual_sd=[0.0], r_squared=[1.0], relative_rmse=[0.0], rpd=[None], rpiq=[None])
    native = [{"name": name, "kind": "scalar", "value": value} for name, value in {
        "bias": 0.0, "sep": 0.0, "r2": 1.0, "nrmse": 0.0, "rmse": 0.0, "rpd": "Infinity", "rpiq": "Infinity",
    }.items()]

    projection = paired.regression_metric_projection(archived, native)

    assert [value["native_output"] for value in projection.values()] == ["sep", "r2", "nrmse", "rpd", "rpiq"]
    wrong = [{**output, "value": 0.25} if output["name"] == "sep" else output for output in native]
    with pytest.raises(ValueError, match="residual_sd, rpd"):
        paired.regression_metric_projection(archived, wrong)


def test_paired_results_measure_both_operands_without_imputing_missing_fields():
    def archive(score):
        output = {"name": "statistics", "kind": "diagnostic_fields", "operation": "fit",
                  "fields": fields(score=[score], interval=[0.0])}
        return {"run": {"method": "diagnostics.m"}, "datasetSha256": "dataset", "result": {"outputs": [output]}}

    primary, reference = archive(2.0), archive(3.0)
    projection = {"score": {"status": "bit_equal", "native_output": "estimate"},
                  "interval": {"status": "unmapped"}}

    measured = paired.field_comparisons(primary, reference, {"outputs": outputs(estimate=[2.0])}, projection, "r")

    assert measured["binding"][0]["max_absolute_error"] == 0.0
    assert measured["reference"][0]["max_absolute_error"] == 1.0
    assert measured["missingFields"] == ["interval"]
    assert not measured["complete"]
    assert len(measured["binding"]) == len(measured["reference"]) == 1
    with pytest.raises(ValueError, match="same input and fields"):
        paired.field_comparisons(primary, {**reference, "datasetSha256": "other"}, {}, projection, "r")


# ---- planning -------------------------------------------------------------------------------------------------


def test_only_missing_cells_of_the_requested_routes_are_eligible():
    row = lambda name, **routes: {"method": "m", "scope": name,
                                  "routes": {k: {"decision": v} for k, v in routes.items()}}
    inventory = {"rows": [row("a", octave="eligible", r="covered"), row("b", octave="covered", r="refused"),
                          row("c", js_wasm="eligible")]}
    assert [r["scope"] for r in hosts.eligible(inventory, ("octave", "r"))] == ["a"]
    assert [r["scope"] for r in hosts.eligible(inventory, hosts.HOST_ROUTES)] == ["a", "c"]


def test_routes_are_one_per_binding_and_named_consistently():
    assert set(BY_BINDING) == set(hosts.HOST_ROUTES) and len(ROUTES) == 5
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
    monkeypatch.setattr(evidence, "primary_dataset", lambda path, sha256: {})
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


# ---- Core Rust hosts -----------------------------------------------------------------------------------------

LIBRARY = "1" * 64
REVISION = "f5b17490b264e53e963db040f0a6e0c3d5937d4a"
SIGNED = f"n4m-abi-2.28.0+methods-1.6.0+abi.2.28.0+rev.{REVISION}+lib-sha256.{LIBRARY}"


def rust_runtime(route="rust_dynamic", **changes):
    methods = {"linkage": hosts.RUST_LINKAGE[route], "library_sha256": LIBRARY, "abi": "2.28.0", "revision": REVISION,
               "version": "1.6.0+abi.2.28.0", "controller_version": SIGNED, "source_library_path": "/lib/libn4m.so"}
    return {"linkage": hosts.RUST_LINKAGE[route], "methods": methods, "controller_version": SIGNED,
            "controller_id": attestation.CONTROLLER_ID, "driver": {"path": "/bin/driver", "sha256": "d" * 64},
            "core_crate_version": "0.7.0", "core_revision": "d0a7400", **changes}


def rust_pins(route="rust_dynamic"):
    return {"driver": Path("/bin/driver"), "driver_sha256": "d" * 64, "library": Path("/lib/libn4m.so"),
            "library_sha256": LIBRARY, "revision": REVISION, "controller_version": SIGNED}


def test_the_runtime_a_rust_driver_attests_must_be_the_pinned_one():
    hosts.check_rust_runtime("rust_dynamic", rust_pins(), rust_runtime())
    hosts.check_rust_runtime("rust_linked", rust_pins(), rust_runtime("rust_linked"))


@pytest.mark.parametrize("route, changes", [
    ("rust_linked", {}),  # a dynamic driver run for the linked route
    ("rust_dynamic", {"driver": {"path": "/bin/driver", "sha256": "e" * 64}}),
    ("rust_dynamic", {"driver": {"path": "/bin/other", "sha256": "d" * 64}}),
    ("rust_dynamic", {"controller_version": "n4m-abi-2.26.0"}),
    ("rust_dynamic", {"controller_id": "controller:other"}),
])
def test_a_rust_runtime_that_differs_from_the_pins_is_refused(route, changes):
    with pytest.raises(SystemExit, match="differs from the pins"):
        hosts.check_rust_runtime(route, rust_pins(), rust_runtime(**changes))


def test_a_rust_library_other_than_the_pinned_one_is_refused():
    runtime = rust_runtime()
    runtime["methods"] = {**runtime["methods"], "library_sha256": "2" * 64}
    with pytest.raises(SystemExit, match="library digest"):
        hosts.check_rust_runtime("rust_dynamic", rust_pins(), runtime)


def test_rust_options_take_one_value_per_rust_route():
    assert hosts.route_map(["rust_dynamic=a", "rust_linked=b"], "--x") == {"rust_dynamic": "a", "rust_linked": "b"}
    for bad in (["octave=a"], ["rust_dynamic="], ["rust_dynamic=a", "rust_dynamic=b"]):
        with pytest.raises(SystemExit):
            hosts.route_map(bad, "--x")


def test_driver_and_library_binaries_are_pinned_by_digest(tmp_path):
    driver, library = tmp_path / "driver", tmp_path / "libn4m.so"
    driver.write_bytes(b"driver"), library.write_bytes(b"library")
    args = types.SimpleNamespace(rust_driver=[f"rust_dynamic={driver}"], methods_library=library,
                                 expect_driver_sha256=[f"rust_dynamic={hosts.sha256_bytes(b'driver')}"])
    runtime = {"library_sha256": hosts.sha256_bytes(b"library"), "revision": REVISION, "controller_version": SIGNED}
    assert hosts.rust_expectations(args, "rust_dynamic", runtime)["driver"] == driver
    with pytest.raises(SystemExit, match="required"):
        hosts.rust_expectations(args, "rust_linked", runtime)
    with pytest.raises(SystemExit, match="Methods library"):
        hosts.rust_expectations(args, "rust_dynamic", {**runtime, "library_sha256": "2" * 64})
    args.expect_driver_sha256 = [f"rust_dynamic={'3' * 64}"]
    with pytest.raises(SystemExit, match="driver"):
        hosts.rust_expectations(args, "rust_dynamic", runtime)


def test_case_ids_sharing_a_sealed_chart_name_are_refused_before_any_run():
    assert hosts.sealed_name("m.a/b c") == "m.a_b_c"
    hosts.refuse_colliding_ids(["m.a/one", "m.a/two"])
    with pytest.raises(SystemExit, match="same sealed chart"):
        hosts.refuse_colliding_ids(["m.a/b c", "m.a/b_c"])


def test_the_changed_input_of_a_chart_replay_differs_by_one_bit(tmp_path):
    source, target = tmp_path / "x.f64le", tmp_path / "y.f64le"
    source.write_bytes(bytes(range(16)))
    digest = hosts.flip_one_bit(source, target)
    assert digest == hosts.sha256_bytes(target.read_bytes()) and target.read_bytes() == bytes([1, *range(1, 16)])


def test_rust_host_description_names_core_and_linkage():
    runtime = rust_runtime()
    assert hosts.host_description("rust_dynamic", runtime) == "Core Rust 0.7.0 (d0a7400) · dynamic libn4m 2.28.0"


def rust_counted(route="rust_dynamic", **changes):
    return {"methods_binding_linkage": hosts.RUST_LINKAGE[route], "native_library_sha256": LIBRARY,
            "methods_library_sha256": LIBRARY, "controller_id": attestation.CONTROLLER_ID,
            "host_runtime": rust_runtime(route), "procedure": {"controller_version": SIGNED},
            "effective_input": attestation.archived_effective_input(DATASET), **changes}


DATASET = {"fit": {"sample_ids": ["a", "b"], "x": {"dtype": "float64", "shape": [2, 2], "values": [1.0, 2.0, 3.0, 4.0]}}}
EXPECTED = {"methods_library_sha256": LIBRARY, "methods_revision": REVISION}


def test_a_rust_archive_must_attest_what_it_ran_from_its_own_sealed_dataset():
    route = BY_BINDING["rust_dynamic"]
    evidence.rust_archive("m", "s", route, rust_counted(), EXPECTED, DATASET)
    for changes in ({"methods_binding_linkage": "linked"}, {"native_library_sha256": "2" * 64},
                    {"effective_input": "0" * 64}, {"controller_id": "controller:other"},
                    {"procedure": {"controller_version": "n4m-abi-2.26.0"}}):
        with pytest.raises(ValueError, match="does not attest"):
            evidence.rust_archive("m", "s", route, rust_counted(**changes), EXPECTED, DATASET)


def test_a_rust_archive_of_a_case_with_other_operands_is_refused():
    route = BY_BINDING["rust_dynamic"]
    for other in ({"fit": {**DATASET["fit"], "y": {}}}, {**DATASET, "auxiliary": {"target_domain": {}}}):
        with pytest.raises(ValueError, match="does not attest"):
            evidence.rust_archive("m", "s", route, rust_counted(), EXPECTED, {**DATASET, **other})


def test_a_chart_package_id_leaves_room_for_the_predict_replay_id():
    longest = "diagnostics.spectral_population_events_qc", "spectral_population_events_qc-physical"
    short = hosts.chart_package_id("rust_dynamic", *longest)
    assert short == "package:dh.rust_dynamic.diagnostics.spectral_population_events_qc.spectral_population_events_qc-physical"
    assert len(f"run:{short}.predict".encode()) <= 128
    assert hosts.chart_package_id("js_wasm", "m", "s") == "package:diagnostic-hosts.js_wasm.m.s"
    with pytest.raises(SystemExit, match="exceed 128 bytes"):
        hosts.chart_package_id("rust_linked", "m" * 60, "s" * 60)


def test_a_rust_request_case_carries_no_empty_python_reference():
    case = {"id": "m/s", "python_reference": None, "python_refusal": None, "method": "m"}
    assert hosts.rust_case(case) == {"id": "m/s", "method": "m"}
    with_reference = {**case, "python_reference": {"result_fingerprint": "r"}}
    assert hosts.rust_case(with_reference)["python_reference"] == {"result_fingerprint": "r"}


def test_a_replay_runs_the_core_revision_its_own_archives_name():
    """Core Rust (d0a7400) and Core WASM (03b5391) are different revisions: one command-line value cannot label both."""
    args = types.SimpleNamespace(work=Path("w"), node="node")

    def record(revision):
        return {"run": {"runtime": {"core_revision": revision}}}

    assert hosts.archived_core_revision(args, "rust_dynamic", [record("d0a7400"), record("d0a7400")]).core_revision == "d0a7400"
    assert hosts.archived_core_revision(args, "js_wasm", [record("03b5391")]).core_revision == "03b5391"
    assert not hasattr(args, "core_revision")
    with pytest.raises(SystemExit, match="different Core revisions"):
        hosts.archived_core_revision(args, "rust_linked", [record("d0a7400"), record("03b5391")])

def test_replay_wasm_refuses_a_module_not_used_by_the_archived_runtime():
    expected = {name: "a" * 64 for name in hosts.WASM_MODULES}
    modules = {name: {"sha256": digest} for name, digest in expected.items()}
    record = {"run": {"runtime": {"host_runtime": {"modules": modules}}}}
    hosts.verify_wasm_replay_modules([record], expected)
    modules["dag_chart_host"]["sha256"] = "b" * 64
    with pytest.raises(SystemExit, match="replay module dag_chart_host sha256 differs"):
        hosts.verify_wasm_replay_modules([record], expected)
