"""Check the matched augmentation cohort protocol without running SDK hosts."""

import re
from pathlib import Path

import numpy as np
from n4m import roles

from benchmarks.cross_binding.run_augmentation_cohort import (
    POSITIONAL,
    dag_audit,
    fit_scope_audit,
    matched_comparison,
    r_values,
)

R_BINDING = (
    Path(__file__).resolve().parents[3] / "bindings/r/n4m/R/augmentation_native.R"
)


def test_positional_contract_follows_the_r_binding_and_role_parameters():
    source = R_BINDING.read_text()
    kinds = re.search(
        r"\.n4m_native_augmentation_kinds <- c\((.*?)\)", source, re.DOTALL
    )
    counts = re.search(
        r"\.n4m_native_augmentation_counts <- c\((.*?)\)", source, re.DOTALL
    )
    names = re.findall(r"(\w+) = \d+L", kinds.group(1))
    arity = [int(value) for value in re.findall(r"(\d+)L", counts.group(1))]
    assert [POSITIONAL[m][0] for m in POSITIONAL] == names
    assert [len(POSITIONAL[m][1]) for m in POSITIONAL] == arity
    for method, (_, parameters) in POSITIONAL.items():
        role_params = roles.method_class(method)().get_params()
        # Generic roles extend the fixed-arity positional profiles.
        if method in {
            "augmentation.noise.gaussian_noise", "augmentation.noise.multiplicative_noise",
            "augmentation.noise.spike_noise", "augmentation.noise.hetero_noise",
            "augmentation.drift.path_length", "augmentation.spectral.band_perturb",
        }:
            assert role_params.pop("variation_scope") == "sample"
        if method == "augmentation.noise.gaussian_noise":
            assert role_params.pop("smoothing_kernel_width") == 0
        if method == "augmentation.noise.multiplicative_noise":
            assert role_params.pop("per_wavelength") is False
        if method == "augmentation.scattering.scatter_sim_msc":
            assert role_params.pop("reference") == ()
        if method == "augmentation.random.random_x_op":
            # The dedicated positional ABI predates this generic role option.
            assert role_params.pop("arithmetic") == "float64"
        if method == "augmentation.splines.spline_smoothing":
            # The positional R operation only implements the paper default.
            assert role_params.pop("preset") == "none"
        assert set(parameters) | {"seed"} == role_params.keys()


def test_enum_and_boolean_parameters_use_native_codes():
    assert r_values(
        "augmentation.spectral.channel_dropout", {"dropout_prob": 0.3, "mode": "interp"}
    ) == [0.3, 1.0]
    assert r_values(
        "augmentation.random.random_x_op",
        {"op_kind": "add", "operator_range_min": 0.2, "operator_range_max": 1.3},
    ) == [1.0, 0.2, 1.3]
    assert r_values(
        "augmentation.splines.spline_x_simplification",
        {"spline_points": 6, "uniform": True},
    ) == [6.0, 1.0]


def cohort():
    fit = {
        "sample_ids": ["a", "b", "c"],
        "x": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        "y": [0.5, 1.5, 2.5],
        "axis": [900.0, 901.5],
    }
    evaluate = {"sample_ids": ["z"], "x": [[7.0, 8.0]], "y": [3.5], "axis": fit["axis"]}
    return {"fit": fit, "evaluate": evaluate}


def r_fit(inputs):
    fit, evaluate = inputs["fit"], inputs["evaluate"]
    output = {
        "origin_ids": list(fit["sample_ids"]),
        "y": list(fit["y"]),
        "axis": list(fit["axis"]),
        "values": [[1.25, 2.0], [3.0, 4.5], [5.0, 6.0]],
    }
    observations = {
        "fitted_augmentations": 1,
        "predict_ids": list(evaluate["sample_ids"]),
        "predict_feature_names": ["900", "901.5"],
        "predict_values": [list(row) for row in evaluate["x"]],
    }
    return output, observations


def test_fit_scope_audit_rejects_augmented_or_leaked_held_out_rows():
    inputs = cohort()
    output, observations = r_fit(inputs)
    assert fit_scope_audit(inputs, output, observations)["passed"]
    augmented = {**observations, "predict_values": [[7.0, 8.25]]}
    assert not fit_scope_audit(inputs, output, augmented)["held_out_rows_unchanged"]
    leaked = {**output, "origin_ids": ["a", "b", "z"]}
    audit = fit_scope_audit(inputs, leaked, observations)
    assert not audit["learner_rows_are_calibration_cohort_in_order"]
    assert not audit["passed"]


def test_matched_comparison_requires_binary32_identity_and_origin_order():
    inputs = cohort()
    other, _ = r_fit(inputs)
    owner = {**other, "values": np.asarray(other["values"], np.float32).tolist()}
    assert matched_comparison(owner, other)["status"] == "pass"
    nudged = np.asarray(other["values"])
    nudged[1, 1] = np.nextafter(np.float32(4.5), np.float32(5))
    assert (
        matched_comparison(owner, {**other, "values": nudged.tolist()})["status"]
        == "fail"
    )
    swapped = {**other, "origin_ids": ["b", "a", "c"]}
    assert matched_comparison(owner, swapped)["status"] == "fail"


def dag_case(dag_from):
    node = {"folds": 2, "r_kind": "gaussian_noise", "r_values": [0.19], "seed": 107}
    folds = []
    for train, test in ((["a", "b"], ["c"]), (["c"], ["a", "b"])):
        local = [float(len(train) + i) for i in range(len(test))]
        leaked = [value + 0.5 for value in local]
        folds.append(
            {
                "train_ids": train,
                "validation_ids": test,
                "fold_local": local,
                "no_augmentation": [value - 1 for value in local],
                "pre_split_augmentation": leaked,
                "dag_oof": local if dag_from == "local" else leaked,
            }
        )
    observations = {
        "folds": folds,
        "oof_sample_ids": ["c", "a", "b"],
        "fit_cv_result_count": 2,
        "augmentation_wire": [
            {
                "kind": "model",
                "params": {
                    "augmentations": [
                        {"kind": "gaussian_noise", "params": 0.19, "seed": 107}
                    ]
                },
            }
        ],
    }
    return node, observations


def test_dag_audit_rejects_out_of_fold_predictions_from_pre_split_augmentation():
    inputs = cohort()
    node, observations = dag_case("local")
    audit = dag_audit(inputs, node, observations)
    assert audit["passed"] and audit["pre_split_leak_detectable"]
    node, observations = dag_case("pre_split")
    audit = dag_audit(inputs, node, observations)
    assert not audit["oof_equals_fold_local_training_only_augmentation"]
    assert not audit["passed"]


def test_dag_audit_rejects_overlapping_folds_and_changed_wire_seed():
    inputs = cohort()
    node, observations = dag_case("local")
    observations["folds"][0]["train_ids"] = ["a", "b", "c"]
    assert not dag_audit(inputs, node, observations)["folds_partition_cohort"]
    node, observations = dag_case("local")
    assert not dag_audit(inputs, {**node, "seed": 108}, observations)["passed"]
