"""The catalog can only receive verifiable comparisons against portable C++."""

import json

import numpy as np
import pytest

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.pipeline_qualification import MIXED_CALIBRATION
from benchmarks.cross_binding.report_anchored_campaign import (
    merge_augmentation_hosts,
    merge_composed_workflows,
    merge_r_prediction_bindings,
    project_scope,
    separate_aom_control,
    separate_r_proxy,
)


def case():
    runs = {}
    for mode in ("cli", "sdk"):
        runs[mode] = [
            {
                "id": f"{mode}-{role}",
                "role": role,
                "implementation": {
                    "reference": "pls::plsr",
                    "third_party": "sklearn.cross_decomposition.PLSRegression",
                }.get(role, role),
                "mode": mode,
                "language": {"native": "C++", "reference": "R"}.get(role, "Python"),
                "elapsed_ms": 1,
                "timing_scope": "fit and predict",
                "output": [1.0],
                "sdk_execution": {
                    "entry_point": "nirs4all.run",
                    "recipe_format": "json",
                    "recipe_sha256": "a" * 64,
                },
            }
            for role in ("native", "reference", "binding", "third_party")
        ]
    return {
        "method": "models.pls.pls_regression",
        "scenario": "tall",
        "fixture_sha256": "b" * 64,
        "revision": "c" * 40,
        "host": {"cpu_model": "test"},
        "gaps": [],
        "runs": runs,
        "comparisons": [
            {
                "mode": mode,
                "left": f"{mode}-{left}",
                "right": f"{mode}-{right}",
                "status": "pass",
                "delta": 0,
                "atol": 1e-12,
            }
            for mode in runs
            for left, right in (
                ("native", "reference"),
                ("binding", "native"),
                ("third_party", "native"),
            )
        ],
    }


def test_keeps_only_public_attestation_for_same_mode_cpp_comparisons():
    result = project_scope(case())
    assert len(result["comparisons"]) == 6
    assert all(
        "output" not in row and len(row["output_sha256"]) == 64
        for row in result["runs"]
    )
    assert (
        next(row for row in result["runs"] if row["id"] == "sdk-native")["entry_point"]
        == "nirs4all.run"
    )


@pytest.mark.parametrize(
    "clock",
    [
        "C++ operation and ordered output capture",
        "Calibration, including C++ subprocess startup and data transfer",
    ],
)
def test_native_probe_wall_time_does_not_contribute_a_ratio(clock):
    fixture = case()
    fixture["runs"]["cli"][0]["timing_scope"] = clock
    result = project_scope(fixture)
    cli = [row for row in result["comparisons"] if row["mode"] == "cli"]
    assert len(cli) == 3
    assert all(not row["timing_paired"] and row["status"] == "pass" for row in cli)
    assert all(row["timing_paired"] for row in result["comparisons"] if row["mode"] == "sdk")


@pytest.mark.parametrize("operand", ["cli-reference", "sdk-native"])
def test_binding_cannot_compare_to_a_reference_or_another_mode(operand):
    fixture = case()
    edge = next(row for row in fixture["comparisons"] if row["left"] == "cli-binding")
    edge["right"] = operand
    with pytest.raises(ValueError, match="Invalid operands for native parity"):
        project_scope(fixture)


def test_same_reference_symbol_in_another_language_is_a_different_route():
    fixture = case()
    fixture["runs"]["sdk"][1]["language"] = "Python"
    result = project_scope(fixture)
    refs = {run["id"]: run for run in result["runs"]}
    assert refs["cli-reference"]["reference_role"] == "primary"
    assert refs["sdk-reference"]["reference_role"] == "unqualified"
    assert result["requalification_modes"] == ["sdk"]


def test_composed_workflow_compares_held_out_values_and_preserves_partial_sdk(tmp_path):
    fixture = case()
    key = {name: fixture[name] for name in ("method", "scenario", "fixture_sha256")}
    portable, _, binding, _ = fixture["runs"]["cli"]
    field = {"name": "prediction", "sample_ids": ["held-out"], "values": [[0.5]]}
    portable["output"] = [field]
    binding["output"] = [{**field, "values": [[0.501]]}]
    fixture["runs"] = {"cli": [binding], "sdk": []}
    fixture["comparisons"] = []
    gaps = [{"reason": "The SDK workflow has pending routes."}]
    evidence = {**key, "runs": {"cli": [portable]}, "gaps": gaps, "tolerance": 0.01}
    receipt = tmp_path / "workflow.json"
    receipt.write_text(json.dumps([evidence]))

    merge_composed_workflows({tuple(key.values()): fixture}, receipt)

    result = project_scope(fixture)
    [edge] = result["comparisons"]
    assert edge["right"] == "cli-native"
    assert edge["delta"] == pytest.approx(0.001)
    assert edge["status"] == "pass"
    assert result["gaps"] == gaps


def test_typed_selector_names_the_r_callable_attested_by_the_r_sdk():
    fixture = case()
    fixture["method"] = "selection.iriv"
    for mode in ("cli", "sdk"):
        fixture["runs"][mode][1].update(
            implementation="_IrivPathPlsReference", language="python"
        )
    fixture["runs"]["sdk"][1]["sdk_execution"]["entry_point"] = (
        "nirs4all_r_pipeline_from_recipe / nirs4all_fit / nirs4all_predict"
    )
    # The historical callable keeps its identity without carrying a reference verdict.
    refs = [row for row in project_scope(fixture)["runs"] if row["id"].endswith("-reference")]
    assert {row["language"] for row in refs} == {"R"}
    assert {row["implementation"] for row in refs} == {
        "pls::simpls.fit (_IrivPathPlsReference)"
    }
    assert {row["reference_role"] for row in refs} == {reference_model.UNQUALIFIED}
    ids = {row["reference_id"] for row in refs}
    assert len(ids) == 1 and next(iter(ids)).startswith("unqualified-r-pls-simpls-fit-")


@pytest.mark.parametrize(
    ("symbol", "entry_point"),
    [
        ("prospectr::kenStone with canonicalized initial pair", "nirs4all.run"),
        ("twinning::twin with shared starting row", "nirs4all.run"),
        ("pkg::operator", "nirs4all::nirs4all_r_pipeline_from_recipe / nirs4all_fit"),
    ],
)
def test_reference_rows_use_the_operator_language(symbol, entry_point):
    fixture = case()
    for mode in ("cli", "sdk"):
        fixture["runs"][mode][1].update(implementation=symbol, language="python")
    fixture["runs"]["sdk"][1]["sdk_execution"]["entry_point"] = entry_point
    refs = [row for row in project_scope(fixture)["runs"] if row["id"].endswith("-reference")]
    assert {row["language"] for row in refs} == {"R"}
    assert {row["implementation"] for row in refs} == {symbol}


def test_python_proxy_is_replaced_by_independent_r_sdk_and_r_cli_measurements():
    python, genuine = case(), case()
    for mode in python["runs"]:
        [_, proxy, binding, _] = python["runs"][mode]
        proxy.update(language="Python", implementation="r_reference.PairedPLS")
        binding["id"] = f"{mode}-python-binding"
        binding["output"] = {"sample_ids": ["test-0"], "values": [[1.0]]}
        for edge in python["comparisons"]:
            if edge["left"] == f"{mode}-binding":
                edge["left"] = binding["id"]
        genuine["runs"][mode][0]["output"] = binding["output"]
        genuine["runs"][mode][1].update(language="R", implementation="pls::plsr")
    assert separate_r_proxy(python)
    merge_r_prediction_bindings(genuine, python)
    result = project_scope(genuine)
    added = [
        row for row in result["comparisons"] if row["left"].endswith("python-binding")
    ]
    assert [(row["mode"], row["right"], row["delta"]) for row in added] == [
        ("cli", "cli-native", 0),
        ("sdk", "sdk-native", 0),
    ]


def test_aom_internal_equation_has_no_external_delta():
    fixture = case()
    fixture["method"] = "aom_pop.example"
    for runs in fixture["runs"].values():
        runs[1]["implementation"] = "numpy.qualification_equation"
    separate_aom_control(fixture)
    output = project_scope(fixture)
    assert all("reference" not in edge["right"] for edge in output["comparisons"])
    assert sum(run["role"] == "control" for run in output["runs"]) == 2


def test_mixture_comparisons_preserve_binary64_and_use_recorded_sdk_storage(tmp_path):
    fixture = case()
    key = {name: fixture[name] for name in ("method", "scenario", "fixture_sha256")}
    raw = {
        "name": "spectra",
        "partition": MIXED_CALIBRATION,
        "sample_ids": ["binding-mixture"],
        "parent_ids": [["parent", "partner"]],
        "parent_weights": [[0.75, 0.25]],
        "y": [0.2],
        "axis": [1200],
        "axis_unit": "nm",
        "dtype": "float64",
        "shape": [1, 1],
        "values": [[1.07]],
    }
    fixture["runs"]["cli"][0]["output"] = {**raw, "sample_ids": ["native-mixture"]}
    fixture["runs"]["sdk"][0]["output"] = {
        **raw,
        "sample_ids": ["sdk-mixture"],
        "dtype": "float32",
        "values": [[float(np.float32(1.07))]],
    }
    rows = [
        {
            **key,
            "mode": mode,
            "binding_route": "r",
            "build": "dev-release",
            "status": "ok",
            "output": raw,
        }
        for mode in ("cli", "sdk")
    ]
    (tmp_path / "summary.json").write_text(json.dumps({"observations": rows}))
    merge_augmentation_hosts({tuple(key.values()): fixture}, tmp_path)
    matched = [
        edge for edge in fixture["comparisons"] if "-augmentation-" in edge["left"]
    ]
    assert len(matched) == 6
    assert all(edge["status"] == "pass" and edge["delta"] == 0 for edge in matched)
    assert fixture["runs"]["sdk"][-1]["output"] == raw


def test_secondary_references_are_published_as_references_without_the_verdict_relation():
    result = project_scope(case())
    secondary = [row for row in result["runs"] if row.get("reference_role") == "secondary"]
    assert {row["role"] for row in secondary} == {"reference"}
    assert not any(row["role"] == "third_party" for row in result["runs"])
    relations = {(row["left"], row["right"]): row["relation"] for row in result["comparisons"]}
    assert relations[("cli-native", "cli-reference")] == "primary"
    assert relations[("cli-binding", "cli-native")] == "binding"
    # A secondary reference is listed first and compared with portable C++.
    assert relations[("cli-third_party", "cli-native")] == "secondary"
    assert [item["role"] for item in result["references"]] == ["primary", "secondary"]
    assert result["references"][1]["status"] == "equivalent-on-domain"


def test_references_are_compared_with_each_other_at_the_equivalence_budget():
    fixture = case()
    for mode in ("cli", "sdk"):
        values = {"native": 1.0, "reference": 1.0, "binding": 1.0, "third_party": 1.0 + 1e-6}
        for run in fixture["runs"][mode]:
            run["output"] = {"values": [values[run["role"]]], "dtype": "float64"}
    result = project_scope(fixture, validate_outputs=True)
    pairs = [row for row in result["comparisons"] if row["relation"] == "reference-pair"]
    assert len(pairs) == 2
    for row in pairs:
        assert (row["left"], row["right"]) == (f"{row['mode']}-reference", f"{row['mode']}-third_party")
        assert row["status"] == "measured" and row["equivalence"] == "outside"
        assert row["delta"] == pytest.approx(1e-6)
    secondary = [row for row in result["comparisons"] if row["relation"] == "secondary"]
    assert {row["equivalence"] for row in secondary} == {"outside"}
    assert {row["consistency"] for row in secondary} == {"unchecked"}


def test_a_pending_mode_is_published_without_runs_comparisons_or_gaps():
    from benchmarks.cross_binding.report_anchored_campaign import withhold_modes

    fixture = case()
    fixture["gaps"] = [{"profile": "sdk python dev-release", "reason": "old"}, {"profile": "cli r", "reason": "kept"}]
    withhold_modes(fixture, {"sdk": "SDK update"})
    result = project_scope(fixture)
    assert {row["mode"] for row in result["runs"]} == {"cli"}
    assert {row["mode"] for row in result["comparisons"]} == {"cli"}
    assert result["gaps"] == [{"profile": "cli r", "reason": "kept"}]
