"""Check the R SDK diagnostic cohort protocol without running SDK hosts."""

import json
import re

import numpy as np
import pytest

from benchmarks.cross_binding import diagnostic_host_evidence as evidence
from benchmarks.cross_binding import sdk_diagnostic_profiles
from benchmarks.cross_binding import sdk_diagnostic_supplements as supplements
from benchmarks.cross_binding.run_r_diagnostic_cohort import (
    DRIVER,
    ROUTED,
    SUPPLEMENTS,
    comparison,
    effective_input_audit,
    r_recipe,
    r_values,
    tensor,
    typed_output,
)

PREFLIGHT = {
    "summary", "repeatability", "noise_proxy", "grouped_snv", "neighbors_and_contrast",
    "tolerance_pairs", "factor_association", "pca_resolved", "tree_shap",
}


def driver_branches(function: str, path=DRIVER) -> set[str]:
    """Quoted switch labels of one R adapter function."""
    source = path.read_text()
    body = re.search(rf"^{function} <- function.*?^}}$", source, re.DOTALL | re.MULTILINE)
    return set(re.findall(r'^\s+"([\w.]+)" = ', body.group(0), re.MULTILINE))


def test_every_routed_operation_has_an_r_adapter_and_declared_reference():
    source = DRIVER.read_text()
    table = re.search(r"^procedure_fields <- list\((.*?)\n\n", source, re.DOTALL | re.MULTILINE)
    procedures = set(re.findall(r'^\s+"([\w.]+)" = ', table.group(1), re.MULTILINE))
    binding = driver_branches("binding_packed") | procedures | {"diagnostics.local_density"}
    preflight = driver_branches("preflight_fields") | {"tree_shap"}
    references = driver_branches("reference_packed")
    supplemental = {profile.method for profile in supplements.profiles().values()}
    assert supplemental <= set(ROUTED)
    for entry, (_, reference) in ROUTED.items():
        if entry == supplements.COX:
            recipe = r_recipe("survival", {"entry": entry, "label": "63x12", "parameters": {"n_components": 2},
                                           "comparison_tolerance": {"risk_relative_rms": 1e-6}}, "binding")
            step, = recipe["pipeline"]
            assert step["operator"] == f"n4m:{entry}"
            assert step["sdk_y"] == "fit_y" and reference is None
            assert "nirs4all_fit_role_recipe(path, fit_x, fit_y)" in source
            assert "nirs4all_r_pipeline_from_recipe(path" in source
            assert "nirs4all_predict(fitted, evaluate_x)" in source
            continue
        if entry in supplemental:
            assert entry in driver_branches("supplemental_fields", SUPPLEMENTS), entry
            assert (reference is not None) == (
                entry in driver_branches("supplemental_reference", SUPPLEMENTS)), entry
            continue
        if entry in {"fanova", "mixed"}:
            operation = "fanova" if entry == "fanova" else "mixed_effects"
            recipe = r_recipe("analysis", {"entry": entry, "label": "example", "parameters": {}}, "binding")
            step, = recipe["pipeline"]
            assert step["sdk_y"] == "fit_y" and reference is None
            assert f"n4m::{operation}(" in source
            assert "analysis_fields(node$entry, data, params)" in source
            continue
        assert entry in (preflight if entry in PREFLIGHT else binding), entry
        assert (reference is not None) == (entry in references), entry
def test_r_values_keep_missing_and_infinite_values_distinct():
    decoded = r_values([1.5, None, "inf", "-inf", 0, "-0.0"])
    assert decoded[0] == 1.5 and np.isnan(decoded[1])
    assert decoded[2] == np.inf and decoded[3] == -np.inf
    assert not np.signbit(decoded[4]) and np.signbit(decoded[5])


def test_extended_outputs_use_the_python_field_layout_and_integer_types():
    profile = sdk_diagnostic_profiles.profiles()[
        "diagnostics.pls_diagnostics", "rank-one-seed-314"
    ]
    n = len(profile.x)
    packed = [0.25] * (3 * n) + [1, 1, 5, 0]
    output = typed_output("extended", profile.method, profile.label, {"packed": packed})
    assert output["comparison_tolerance"] == profile.tolerance
    assert output["fields"]["t2"] == tensor(np.full(n, 0.25))
    assert output["fields"]["n_features"] == {"dtype": "int64", "shape": [], "values": [5]}
    with pytest.raises(AssertionError):
        typed_output("extended", profile.method, profile.label,
                     {"packed": packed[:-1] + [0.5]})


def test_supplemental_outputs_use_the_python_layout_and_keep_hdbscan_infinities():
    profile = supplements.profiles()["diagnostics.hdbscan", "pure_noise"]
    raw = {"fields": {
        "labels": {"shape": [2], "values": [-1, -1]},
        "tree_lambda_death": {"shape": [1], "values": ["inf"]},
    }}
    output = typed_output("supplemental", profile.method, profile.label, raw)
    assert output["comparison_tolerance"] == profile.tolerance
    assert output["fields"]["labels"]["dtype"] == "int64"
    assert output["fields"]["tree_lambda_death"]["values"] == ["inf"]
    with pytest.raises(ValueError, match="Infinite"):
        typed_output("supplemental", "aom_pop.linear_ridge_grid", "tall-normal",
                     {"fields": {"scale": {"shape": [], "values": ["inf"]}}})


def test_sampled_shap_bindings_compare_every_field_including_the_standard_error():
    profile = supplements.profiles()[
        "diagnostics.explain.model_agnostic", "nonlinear-sampled-permutation"
    ]

    def output(error):
        fields = {"attributions": np.ones((1, 2)), "expected": np.zeros(1),
                  "predictions": np.full(1, 2.0), "attribution_standard_error": error}
        return {"name": "diagnostic", "kind": "diagnostic_fields",
                "operation": profile.method, "comparison_tolerance": profile.tolerance,
                "fields": {key: tensor(value) for key, value in fields.items()}}

    binding = output(np.full((1, 2), 0.25))
    kind = "r_sdk_binding_vs_python_sdk_binding"
    rows = comparison(binding, binding, kind, "r", "python")
    assert {row["field"] for row in rows} >= {"attribution_standard_error"}
    assert all(row["status"] == "pass" and row["bitwise_identical_outputs"] for row in rows)
    rows = comparison(binding, output(np.full((1, 2), 0.5)), kind, "r", "python")
    assert {row["field"]: row["status"] for row in rows}[
        "attribution_standard_error"] == "divergence"
    reference = comparison(binding, output(np.zeros((1, 2))),
                           "r_sdk_binding_vs_python_sdk_reference", "r", "reference")
    assert all(row["status"] == "pass" for row in reference)


def inputs():
    return {
        "fit": {
            "sample_ids": ["a", "b", "c"],
            "x": tensor(np.array([[1.0, -0.0], [2.0, 3.0], [4.0, 5.0]]), input_data=True),
        },
        "auxiliary": {"target": tensor(np.array([0.1, 0.2, 0.3]), input_data=True)},
    }


def observed(**changes):
    return {
        "fit_ids": ["a", "b", "c"],
        "fit_feature_names": ["0", "1"],
        "fit_x": [[1.0, -0.0], [2.0, 3.0], [4.0, 5.0]],
        "fit_y": [0.1, 0.2, 0.3],
        "fitted_state_retained": False,
        **changes,
    }


def test_effective_input_audit_requires_exact_rows_identities_axis_and_target():
    assert effective_input_audit(inputs(), "target", observed())["passed"]
    failures = {
        "fit_identities_in_order": observed(fit_ids=["b", "a", "c"]),
        "fit_feature_axis_is_column_index": observed(fit_feature_names=["1", "2"]),
        "fit_rows_bitwise_equal": observed(fit_x=[[1.0, 0.0], [2.0, 3.0], [4.0, 5.0]]),
        "sdk_target_bitwise_equal": observed(fit_y=[0.0, 1.0, 2.0]),
        "no_fitted_state_retained": observed(fitted_state_retained=True),
    }
    for check, observation in failures.items():
        audit = effective_input_audit(inputs(), "target", observation)
        assert not audit["passed"] and audit[check] is False, check
    placeholder = effective_input_audit(inputs(), "row_index", observed(fit_y=[0, 1, 2]))
    assert placeholder["passed"]


def test_effective_input_audit_checks_exact_recipe_labels():
    maximum = "9223372036854775807"
    node = {"entry": "diagnostics.adjusted_rand_index",
            "parameters": {"labels_a": [{"integer_decimal": maximum}, 9], "labels_b": [0, -1]}}
    operands = {"labels_a": [maximum, "9"], "labels_b": ["0", "-1"]}
    observation = observed(fit_y=[0, 1, 2], effective_operands=operands)
    assert effective_input_audit(inputs(), "row_index", observation, node)["passed"]

    operands["labels_a"][0] = "9223372036854775808"
    audit = effective_input_audit(inputs(), "row_index", observation, node)
    assert not audit["passed"] and not audit["recipe_operands_exact"]


def test_staging_r_keeps_existing_procedure_chart_runs(tmp_path, monkeypatch):
    source, stage = tmp_path / "source", tmp_path / "stage"
    (source / "m" / "s").mkdir(parents=True)
    (stage / "m" / "s").mkdir(parents=True)
    r_archive = "s/r-sdk-binding.n4a"
    receipt = {"id": "s", "runs": [{"archive": r_archive}], "comparisons": []}
    (source / "m" / "comparison-index.json").write_text(json.dumps({"method_id": "m", "cases": [receipt]}))
    (source / "m" / r_archive).write_bytes(b"R run")
    procedure = {"bindingRoute": "octave"}
    procedure_receipt = "m/s/dag-procedure-diagnostic-receipt.json"
    procedure_archive = {"path": "m/s/octave-dag-binding.n4a"}
    scenario = {"id": "s", "variants": [procedure]}
    case = {"id": "s", "variantArchives": [procedure_archive], "diagnosticProcedureHostReceipt": procedure_receipt}
    catalog = {"m": {"cases": [case], "scenarios": [scenario]}}
    r_binding = {"bindingRoute": "r"}
    r_link = {"path": f"m/{r_archive}"}
    monkeypatch.setattr(evidence, "diagnostic_hosts", lambda *args: (
        {"variants": [r_binding], "libraries": []},
        {"variantArchives": [r_link], "libraryArchives": [], "diagnosticHostReceipt": "m/s/r-diagnostic-receipt.json"},
    ))

    evidence.stage_diagnostic_hosts(source, stage, catalog, None, "node")

    assert scenario["variants"] == [r_binding, procedure]
    assert case["variantArchives"] == [r_link, procedure_archive]
    assert case["diagnosticProcedureHostReceipt"] == procedure_receipt
    assert (stage / "m" / r_archive).read_bytes() == b"R run"
    with pytest.raises(ValueError, match="R binding route already has a matched run"):
        evidence.stage_diagnostic_hosts(source, stage, catalog, None, "node")
