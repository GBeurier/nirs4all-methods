# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run typed diagnostic alternatives through a registered Python SDK controller."""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import json
import os
import platform
import sys
import warnings
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nirs4all
import numpy as np
from n4m import build_info, component_analysis, explain
from n4m._ffi import lib, library_path
from n4m.metrics import preflight
from nirs4all.controllers import OperatorController, register_controller
from nirs4all.data.dataset import SpectroDataset
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding import diagnostic_external_boundaries as boundaries
from benchmarks.cross_binding import (
    live_preflight_cases,
    sdk_diagnostic_profiles,
    stock_fanova,
)
from benchmarks.cross_binding import sdk_diagnostic_supplements as supplements
from benchmarks.cross_binding.diagnostics_live_evidence import (
    INTEGER_FIELDS,
    PINS,
    cases,
    cohort_status,
    compare,
    declaration,
    encode,
    fanova_control_cases,
    mixed_cases,
    native_run,
    read_native,
    tree_cases,
    versions,
)
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_DIAGNOSTIC_OPERATOR,
    SDK_ENGINE,
    collect,
    compare_diagnostic_outputs,
    diagnostic_fields,
    read_archive,
    recipe_alternatives,
    run_sdk_strict,
    write_json,
    write_sdk_pipeline,
)
from benchmarks.cross_binding.qualify_binding_roles import capture
from benchmarks.cross_binding.qualify_predict import digest
from benchmarks.cross_binding.sdk_execution_attestation import (
    attestation_for,
    attesting,
    observe_sdk_run,
)
from benchmarks.cross_binding.spectral_estimator_probe import (
    DIAGNOSTIC_SYMBOLS,
    probe_transform,
)

NODE = "qualification_diagnostic"
BINDING = "Methods Python binding"
SCOPE = "Python SDK registered qualification controller"
MODE = "in-n4a"
REF_GENERATORS = {
    **{generator.__name__: generator for generator in live_preflight_cases.CASES},
    "pca_resolved": live_preflight_cases.pca,
    "tree_shap": tree_cases,
    # Pairs the controller's inputs with the archived design; the reference itself is the stock fANOVA (``independent``).
    "fanova": fanova_control_cases,
    "mixed": mixed_cases,
}
ROLES = {
    "tree_shap": {"fit": ("train_X", "train_Y"), "evaluate": ("X", None)},
    "fanova": {"fit": ("X", "Y"), "evaluate": ("validation_X", "validation_Y")},
    "mixed": {"fit": ("X", "Y")},
    supplements.AOM_SCORES: {"fit": ("X", "Y")},
    supplements.COX: {"fit": ("X", "Y"), "evaluate": ("evaluate_X", None)},
}
# Operations whose public entry point needs an optional compiled backend
# (analysis-fanova, analysis-mixed or analysis-all presets).
OPTIONAL_BACKENDS = {
    "fanova": (
        "N4M_WITH_RFR",
        "n4m.component_analysis.fanova",
        lib.n4m_fanova_backend_available_v1,
    ),
    "mixed": (
        "N4M_WITH_MIXEFF",
        "n4m.component_analysis.mixed_effects",
        lib.n4m_mixed_effects_backend_available_v1,
    ),
}


def tensor(value, *, input_data: bool = False) -> dict:
    array = np.asarray(value)
    flat = array.ravel().tolist()
    if array.dtype.kind == "f":
        if not input_data and np.isinf(array).any():
            raise ValueError("Infinite diagnostic array")
        flat = [
            None if np.isnan(value) else str(value) if np.isinf(value) else value
            for value in flat
        ]
    return {"dtype": array.dtype.name, "shape": list(array.shape), "values": flat}


def decode_tensor(field: dict) -> np.ndarray:
    return np.asarray(field["values"], dtype=field["dtype"]).reshape(field["shape"])


def is_cuda_sweep(entry: str, label: str) -> bool:
    return (
        entry == supplements.SWEEP
        and (entry, label) in supplements.cuda_sweep_profiles()
    )


def primary_roles(entry: str, label: str) -> dict:
    if is_cuda_sweep(entry, label):
        return {"fit": ("X", "Y")}
    return ROLES.get(entry, {"fit": ("X", None)})


def archived_inputs(identifier: str, entry: str, label: str, inputs: dict) -> dict:
    roles = primary_roles(entry, label)
    primary = {key for names in roles.values() for key in names if key is not None}
    return {
        **{
            role: {
                "sample_ids": [
                    f"{identifier}-{role}-{i + 1}" for i in range(len(inputs[x_name]))
                ],
                "x": tensor(inputs[x_name], input_data=True),
                **({"y": tensor(inputs[y_name], input_data=True)} if y_name else {}),
                **(
                    {"target_columns": ["survival_time", "event_observed"]}
                    if entry == supplements.COX and role == "fit"
                    else {}
                ),
            }
            for role, (x_name, y_name) in roles.items()
        },
        "auxiliary": {
            key: tensor(value, input_data=True)
            for key, value in inputs.items()
            if key not in primary
        },
    }


def optional_analysis(entry: str, data: dict, params: dict) -> dict:
    """Call the public fANOVA or mixed-effects entry point on the case inputs."""
    if entry == "fanova":
        return component_analysis.fanova(
            data["X"],
            data["Y"],
            data["types"],
            data["domain"],
            n_trees=16,
            min_samples_leaf=1,
            max_depth=8,
            seed=params["seed"],
            X_valid=data["validation_X"],
            y_valid=data["validation_Y"],
        )
    return component_analysis.mixed_effects(
        data["X"],
        data["Y"],
        data["group_matrix"],
        reml=bool(params["reml"]),
        tolerance=1e-10,
        max_evaluations=3000,
    )


def backend_refusal(entry: str, data: dict, params: dict) -> dict | None:
    """Return the public entry point's refusal when its backend is not compiled."""
    config = OPTIONAL_BACKENDS.get(entry)
    if config is None:
        return None
    flag, entry_point, available = config
    if available():
        return None
    result = optional_analysis(entry, data, params)
    if result["state"] != "unavailable":
        raise ValueError(
            f"{entry_point} disagrees with the compiled backend capability"
        )
    return {
        "status": "unsupported",
        "code": result["reason"],
        "entry_point": entry_point,
        "required_build_flag": flag,
    }


def binding(entry: str, data: dict, params: dict) -> dict:
    x = data["X"]
    if entry == "tree_shap":
        ensemble = explain.TreeEnsemble(
            tree_offsets=data["offsets"],
            feature=data["feature"],
            threshold=data["threshold"],
            left=data["left"],
            right=data["right"],
            cover=data["cover"],
            value=data["value"],
            n_outputs=1,
            base_offset=[params["base"]],
            tree_scale=params["scale"],
        )
        result = explain.tree_shap(x, ensemble)
        return {
            "attributions": result.attributions[:, :, 0],
            "expected": result.expected[:, 0],
            "predictions": result.predictions[:, 0],
        }
    if entry == "fanova":
        result = optional_analysis(entry, data, params)
        if result["state"] != "ready":
            raise ValueError(result)
        info = result["diagnostics"]
        return {
            "main_fractions": [row["fraction"] for row in result["feature_importance"]],
            "pair_fractions": [row["fraction"] for row in result["interactions"]],
            "informative_trees": info["informative_trees"],
            "total_variance": info["total_variance_mean"],
            "remaining_fraction": info["remaining_fraction"],
            "validation_rmse": info["validation_rmse"],
        }
    if entry == "mixed":
        result = optional_analysis(entry, data, params)
        if result["state"] != "ready":
            raise ValueError(result)
        return {
            **{
                name: result[name]
                for name in ("beta", "variances", "covariance", "standard_errors")
            },
            "log_likelihood": result["diagnostics"]["log_likelihood"],
        }
    if entry == "pca_resolved":
        result = preflight.pca(x, params["components"])
        return {
            "scores": result.scores,
            "loadings": result.loadings,
            "eigenvalues": result.eigenvalues,
            "moments": result.full_moments,
            "resolution": result.resolution,
            "unresolved": result.unresolved,
        }
    if entry == "repeatability":
        result = preflight.repeatability(
            x, data["groups"], valid_mask=data["valid"].astype(bool)
        )
        return {
            "sd": result.pooled_sd,
            "icc": result.icc,
            "counts": result.complete_groups,
            "band_status": result.status,
        }
    if entry == "summary":
        return {"summary": preflight.summary(x, valid_mask=data["valid"].astype(bool))}
    if entry == "neighbors_and_contrast":
        groups = data["groups"]
        result = preflight.nearest_neighbors(
            x, x, params["neighbors"], query_groups=groups, reference_groups=groups
        )
        return {
            "indices": result.indices,
            "distances": result.distances,
            "contrast": preflight.local_contrast(
                data["targets"],
                result.indices,
                groups=groups,
                categorical=bool(params["categorical"]),
            ),
        }
    if entry == "noise_proxy":
        result = preflight.noise_proxy(
            x, params["width"], params["degree"], valid_mask=data["valid"].astype(bool)
        )
        return {
            "noise": result.band_noise,
            "counts": result.band_counts,
            "pooled": [result.pooled, result.gain],
        }
    if entry == "grouped_snv":
        result = preflight.snv(x, groups=data["groups"], n_groups=params["n_groups"])
        return {"normalized": result.values, "rounding": result.error_bounds}
    if entry == "tolerance_pairs":
        result = preflight.pairs_within_tolerance(
            x,
            params["tolerance"],
            reference=data["reference"],
            query_groups=data["q_groups"],
            reference_groups=data["r_groups"],
            max_pairs=len(x) * len(data["reference"]),
        )
        return {
            "indices": result.indices,
            "distances": result.distances,
            "counts": [result.total_pairs, result.candidate_pairs],
            "query_flags": result.query_flags,
            "reference_flags": result.reference_flags,
        }
    if entry == "factor_association":
        result = preflight.factor_association(
            x,
            data["groups"],
            categorical=bool(params["categorical"]),
            permutations=params["permutations"],
            seed=params["seed"],
        )
        return {"statistics": result[:8], "counts": result[8:]}
    raise ValueError(f"No public Methods Python binding route for {entry}")


def independent(entry: str, label: str, data: dict, params: dict) -> dict:
    """Run the declared independent generator and verify its SDK input pairing."""
    for candidate_label, candidate_entry, source, options, result in REF_GENERATORS[
        entry
    ]():
        if (candidate_entry, candidate_label) != (entry, label):
            continue
        if data.keys() != source.keys() or params != options:
            raise ValueError(f"{entry}/{label}: independent scenario inputs differ")
        for key, array in data.items():
            np.testing.assert_array_equal(array, source[key], err_msg=key)
        # The stock package runs here, inside the SDK controller; the generator's NumPy integration is only a control.
        return stock_fanova.reference(data, params) if entry == "fanova" else result
    raise ValueError(f"Unknown independent diagnostic scenario {entry}/{label}")


def archive_parameters(value, *, decode: bool = False):
    """Keep 64-bit category labels exact through Core's JavaScript reader."""
    if isinstance(value, dict):
        if decode and value.keys() == {"integer_decimal"}:
            return int(value["integer_decimal"])
        return {
            key: archive_parameters(item, decode=decode) for key, item in value.items()
        }
    if isinstance(value, list):
        return [archive_parameters(item, decode=decode) for item in value]
    if type(value) is int and abs(value) >= 2**53 and not decode:
        return {"integer_decimal": str(value)}
    return value


def routes(label: str, entry: str, params: dict, reference: str) -> list[dict]:
    return recipe_alternatives(
        {
            "language": "Python",
            "profile": "python-sdk-diagnostics-v1",
            "engine": SDK_ENGINE,
            "scope": SCOPE,
            "pipeline": [{"id": "diagnostic", "kind": "operator"}],
        },
        "diagnostic",
        [
            {
                "id": f"python-{role}",
                "role": role,
                "implementation": {
                    "operator": NODE,
                    "implementation": implementation,
                    "parameters": archive_parameters(params),
                    "entry": entry,
                    "label": label,
                },
            }
            for role, implementation in (
                ("binding", BINDING),
                ("reference", reference),
            )
        ],
    )


def supports_native_diagnostic(entry: str, params: dict) -> bool:
    """Return whether the standalone probe implements this diagnostic profile."""
    return entry in REF_GENERATORS or (
        entry == supplements.SHAP and params.get("model") in {"three-feature", "nonlinear", "ridge"}
    )


def native_diagnostic(config: dict, entry: str, arrays: dict, params: dict) -> dict:
    """Run the standalone C ABI probe on the arrays read by the SDK controller."""
    if config.get("route", "probe") != "probe":
        raise ValueError(f"{entry}: the C++ probe was given a {config['route']} configuration")
    completed = native_run(Path(config["executable"]), entry, encode(entry, arrays, params), os.environ)
    fields = read_native(completed.stdout, config["revision"])
    shapes = config["shapes"]
    if fields.keys() != shapes.keys():
        raise ValueError(f"{entry}: C++ diagnostic fields differ from the declared result")
    return {key: value.reshape(shapes[key]) for key, value in fields.items()}


# Existing C ABI probes, kept separate by the request protocol they implement.
RAW_PROCEDURE_DIAGNOSTICS = frozenset({
    supplements.AOM_RIDGE_GRID,
    supplements.QUANTILES,
    "diagnostics.spectral_events_qc",
    "diagnostics.spectral_population_events_qc",
})
RUNNER_DIAGNOSTICS = RAW_PROCEDURE_DIAGNOSTICS | {
    supplements.AOM_SCORES, supplements.HDBSCAN, supplements.COX, supplements.NORMALIZE, supplements.SIGNAL,
}
SPECTRAL_DIAGNOSTICS = frozenset(
    method for method in DIAGNOSTIC_SYMBOLS
    if method.startswith(("diagnostics.", "model_selection.", "utilities.")) and method not in RUNNER_DIAGNOSTICS
)
HDBSCAN_ARGUMENTS = ("min_cluster_size", "min_samples", "selection_method", "allow_single_cluster")


def supports_runner_diagnostic(entry: str) -> bool:
    """Return whether the standalone role runner implements this diagnostic through public C ABI calls."""
    return entry in RUNNER_DIAGNOSTICS


def spectral_diagnostic(config: dict, profile, arrays: dict, params: dict) -> dict:
    """Run the public C ABI probe on the exact diagnostic inputs read by the SDK."""
    if profile.method not in SPECTRAL_DIAGNOSTICS or config.get("route") != "spectral_probe":
        raise ValueError(f"{profile.method}: no matching spectral probe operation")
    values, _ = probe_transform(
        Path(config["executable"]), Path(config["library"]), config["revision"], config["version"],
        profile.method, params, arrays["X"], arrays["X"], arrays.get("target"), None, False,
        target_domain=arrays.get("target_domain"),
        threads=config.get("threads") if config.get("operator_session") is not None else None,
        operator_trials=config.get("operator_trials", 0),
        operator_measurements=config.get("operator_measurements"),
        session=config.get("operator_session"),
    )
    return sdk_diagnostic_profiles.unpack(profile, values)


def runner_diagnostic(config: dict, entry: str, arrays: dict, params: dict) -> dict:
    """Run the public C calls of the standalone role runner on the arrays read by the SDK controller."""
    from benchmarks.cross_binding.run_standalone_originals import (
        mat,
        matrix_of,
        run_role_request,
    )

    if config.get("route") != "role_runner" or not supports_runner_diagnostic(entry):
        raise ValueError(f"{entry}: no standalone role runner adapter for this diagnostic")
    runner = {key: config[key] for key in ("executable", "library", "revision", "version")}
    if config.get("operator_trials"):
        runner["operator_trials"] = config["operator_trials"]
        runner["operator_measurements"] = config["operator_measurements"]
    if "operator_worker" in config:
        runner["operator_worker"] = config["operator_worker"]
    if entry in RAW_PROCEDURE_DIAGNOSTICS:
        if arrays.keys() != {"X"}:
            raise ValueError(f"{entry}: raw procedure expects only the archived spectra")
        result = run_role_request(runner, {
            "id": entry, "op": "procedure", "method_id": entry,
            "inputs": {"X": mat(arrays["X"])}, "params": params,
        }, allow_non_finite=True)["result"]
        fields = {}
        for name, shape in config["shapes"].items():
            if name not in result:
                raise ValueError(f"{entry}: native procedure did not emit {name}")
            field = result[name]
            if field["kind"] == "double_matrix":
                values = matrix_of(field["value"])
                if len(shape) == 1 and 1 in values.shape:
                    values = values.reshape(-1)
            elif field["kind"] in {"scalar", "int_vector", "int64_vector"}:
                values = np.asarray(field["value"])
            else:
                raise ValueError(f"{entry}: unsupported native result kind {field['kind']} for {name}")
            if list(values.shape) != shape:
                raise ValueError(f"{entry}: native field {name} has shape {list(values.shape)}, expected {shape}")
            fields[name] = values
        return fields
    elif entry == supplements.AOM_SCORES:
        if set(arrays) != {"X", "Y", "fold_ids"}:
            raise ValueError(f"{entry}: candidate scoring needs spectra, targets and explicit fold IDs")
        result = run_role_request(runner, {
            "id": entry, "op": "procedure", "method_id": entry, "params": params,
            "inputs": {"X": mat(arrays["X"]), "Y": mat(arrays["Y"]), "fold_ids": arrays["fold_ids"].tolist()},
        })["result"]
        fields = supplements.aom_score_fields(
            matrix_of(result["candidate_scores"]["value"]),
            result["score_only"]["value"],
            sum(matrix_of(result[name]["value"]).size for name in supplements.AOM_FITTED_FIELDS),
        )
    elif entry == supplements.HDBSCAN:
        if set(params) != set(HDBSCAN_ARGUMENTS):
            raise ValueError(f"{entry}: archived HDBSCAN parameters differ from the C ABI arguments")
        result = run_role_request(runner, {
            "id": entry, "op": "hdbscan", "method_id": entry, "inputs": {"X": mat(arrays["X"])},
            "params": {name: params[name] for name in HDBSCAN_ARGUMENTS},
        })
        fields = {
            "labels": result["labels"], "membership": result["membership"],
            "outlier_scores": result["outlier_scores"], "persistence": result["persistence"],
            **{f"tree_{name}": result[f"tree_{name}"]
               for name in ("parent", "size", "label", "lambda_birth", "lambda_death", "stability")},
        }
    elif entry == supplements.NORMALIZE:
        from n4m._types import Status

        expected = Status.ERR_INVALID_ARGUMENT if params["invalid"] else None
        result = run_role_request(runner, {
            "id": entry, "op": "normalize_loss", "method_id": entry,
            "values": arrays["X"].tolist(), "baselines": arrays["baselines"].tolist(),
        }, expected_refusal=expected)
        fields = result if expected is not None else {"loss_ratios": result["normalized"]}
    elif entry == supplements.SIGNAL:
        inputs = {"X": mat(arrays["X"])}
        if "axis" in arrays:
            inputs["axis"] = arrays["axis"].tolist()
        result = run_role_request(runner, {
            "id": entry, "op": "procedure", "method_id": entry, "inputs": inputs,
            "params": {"confidence_threshold": params["confidence_threshold"]},
        }, allow_non_finite=True)
        fields = {name: result["result"][name]["value"] for name in ("signal_type", "confidence")}
    else:
        result = run_role_request(runner, {
            "id": entry, "op": "fit", "method_id": entry, "params": params,
            "inputs": {"X": mat(arrays["X"]), "Y": mat(arrays["Y"])},
            "eval": {"X": mat(arrays["evaluate_X"])}, "roles": ["predict"],
        })
        fields = {"linear_risk": result["predict"]["data"]}
    shapes = config["shapes"]
    if fields.keys() != shapes.keys():
        raise ValueError(f"{entry}: C++ diagnostic fields differ from the declared result")
    return {key: np.asarray(value, dtype=np.int64 if key in supplements.INTEGER_FIELDS else np.float64).reshape(shapes[key])
            for key, value in fields.items()}


def evaluate_diagnostic(node, arrays, partitions, *, native=None):
    """Evaluate the archived diagnostic inputs without a pipeline scheduler."""
    entry, label = node["entry"], node["label"]
    params = archive_parameters(node["parameters"], decode=True)
    implementation = node["implementation"]
    extra = {}
    integer_fields = INTEGER_FIELDS
    if implementation in boundaries.BOUNDARY_CALLS and implementation in boundaries.PROFILES.get(entry, {}).get(label, ()):
        profile = sdk_diagnostic_profiles.profiles()[entry, label]
        if params != profile.parameters:
            raise ValueError(f"{entry}/{label}: archived stock comparison parameters differ")
        for name, expected in profile.inputs.items():
            np.testing.assert_array_equal(arrays[name], expected, err_msg=name)
        output, extra = boundaries.python_call(implementation, arrays, params)
        integer_fields = boundaries.INT_FIELDS
    elif entry in REF_GENERATORS:
        if node["operator"] == CPP_DIAGNOSTIC_OPERATOR:
            output = native_diagnostic(native, entry, arrays, params)
        elif implementation == BINDING:
            output = binding(entry, arrays, params)
        elif implementation == declaration(entry)[3]:
            output = independent(entry, label, arrays, params)
            if entry == "fanova":
                extra["controls"] = stock_fanova.controls(arrays, params, output)
                stock_fanova.check_controls(extra["controls"])
        else:
            raise ValueError(
                f"Unsupported diagnostic implementation {implementation}"
            )
    else:
        if entry == supplements.COX:
            group = supplements
            profile, _ = supplements.cox_profiles()[entry, label]
            extra["field_sample_ids"] = {
                "linear_risk": partitions["evaluate"]["sample_ids"]
            }
        elif is_cuda_sweep(entry, label):
            group = supplements
            profile = supplements.cuda_sweep_profiles()[entry, label]
        else:
            group = (
                supplements
                if (entry, label) in supplements.profiles()
                else sdk_diagnostic_profiles
            )
            profile = group.profiles()[entry, label]
        is_cpp = node["operator"] == CPP_DIAGNOSTIC_OPERATOR
        implementations = {"Methods C++"} if is_cpp else {BINDING, profile.implementation}
        alternate_shap = None
        if entry == supplements.SHAP:
            if label.startswith("three-feature-"):
                alternate_shap = supplements.ANALYTIC_SHAP_REFERENCE
            elif label == "additive-permutation":
                alternate_shap = supplements.PERMUTATION_SHAP_REFERENCE
        if alternate_shap and not is_cpp:
            implementations.add(alternate_shap)
        if params != profile.parameters or implementation not in implementations:
            raise ValueError(
                f"{entry}/{label}: archived diagnostic parameters or implementation differ"
            )
        if is_cpp and native.get("route") == "role_runner":
            output = runner_diagnostic(native, entry, arrays, params)
        elif is_cpp and native.get("route") == "spectral_probe":
            output = spectral_diagnostic(native, profile, arrays, params)
        elif is_cpp:
            if not supports_native_diagnostic(entry, params):
                raise ValueError(f"{entry}/{label}: no standalone C++ diagnostic fixture")
            output = native_diagnostic(native, entry, arrays, {"n_permutations": 10, "seed": 0, **params})
        elif alternate_shap and implementation == alternate_shap:
            for name, expected in profile.inputs.items():
                np.testing.assert_array_equal(arrays[name], expected, err_msg=name)
            output = supplements.shap_outputs(profile, arrays, True, exact_reference=False)
        elif node.get("reference_runtime") == "current-sdk":
            if group is not sdk_diagnostic_profiles or implementation == BINDING:
                raise ValueError(f"{entry}/{label}: no stock reference in the current SDK runtime")
            output = group.evaluate(profile, arrays, True, current_sdk_runtime=True)
        else:
            output = group.evaluate(profile, arrays, implementation != BINDING)
        integer_fields = group.INTEGER_FIELDS
        extra["comparison_tolerance"] = profile.tolerance
    if entry == "mixed":
        from parity.generate_mixed_effects_reference import convergence

        extra["convergence"] = convergence(
            arrays["X"], arrays["Y"], arrays["group_matrix"], params["reml"], output
        )
        if implementation == declaration(entry)[3]:
            # The live call checks these against the versions R returned.
            extra["reference_versions"] = versions(entry)
    fields = {}
    for key, value in output.items():
        array = np.asarray(value, dtype=np.float64)
        if key in integer_fields:
            integers = array.astype(np.int64)
            np.testing.assert_array_equal(array, integers, err_msg=key)
            array = integers
        fields[key] = tensor(array, input_data=entry == supplements.HDBSCAN)
    return {
        "name": "diagnostic",
        "kind": "diagnostic_fields",
        "operation": entry,
        "fields": fields,
        **extra,
    }


@register_controller
class DiagnosticController(OperatorController):
    captured = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == NODE

    @classmethod
    def use_multi_source(cls):
        return True

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        config = step_info.original_step[NODE]
        node = json.loads(config["node"])
        auxiliary, contract = config["auxiliary"], config["data"]
        entry, label = node["entry"], node["label"]
        arrays = {key: decode_tensor(value) for key, value in auxiliary.items()}
        for role, (x_name, y_name) in primary_roles(entry, label).items():
            partition = "train" if role == "fit" else "test"
            selector = context.with_partition(partition).selector
            expected = contract[role]
            rows = dataset.metadata(
                selector, columns=["sample_id", "qualification_x", "qualification_y"]
            )
            if rows["sample_id"].to_list() != expected["sample_ids"]:
                raise ValueError(
                    f"{entry}/{label}: SDK {role} sample identities differ"
                )
            for name, field in ((x_name, "x"), (y_name, "y")):
                if name is None:
                    continue
                stored = expected[field]
                values = [json.loads(value) for value in rows[f"qualification_{field}"]]
                arrays[name] = np.asarray(values, dtype=stored["dtype"]).reshape(
                    stored["shape"]
                )
                np.testing.assert_array_equal(
                    arrays[name], decode_tensor(stored), err_msg=name
                )
        type(self).captured = evaluate_diagnostic(node, arrays, contract, native=config.get("native"))
        return context, None


def is_stock_reference(node: dict) -> bool:
    return node["entry"] == "fanova" and node["implementation"] == stock_fanova.LABEL


def sdk_run(inputs: dict, recipe: dict, *, native: dict | None = None) -> tuple[dict, dict, float]:
    [node] = recipe["pipeline"]
    if (
        recipe["scope"] != SCOPE
        or node["operator"] != (CPP_DIAGNOSTIC_OPERATOR if native is not None else NODE)
    ):
        raise ValueError("Unsupported diagnostic SDK recipe")
    entry = node["entry"]
    dataset = SpectroDataset(f"{entry}-{node['label']}")
    roles = primary_roles(entry, node["label"])
    for role in roles:
        block = inputs[role]
        raw = decode_tensor(block["x"])
        x = raw.reshape(len(raw), -1)
        partition = "train" if role == "fit" else "test"
        dataset.add_samples(
            np.where(np.abs(x) <= np.finfo(np.float32).max, x, 0),
            indexes={"partition": partition},
            header_unit="index",
        )
        # A target is required by the SDK even for operations without a target input.
        if "y" in block:
            y = decode_tensor(block["y"])
        elif entry == supplements.COX:
            y = np.full((len(raw), 2), np.nan)
        else:
            y = np.arange(len(raw), dtype=float)
        dataset.add_targets(y)
        # SpectroDataset stores ordinary feature values in binary32. Preserve
        # qualification precision in sample-aligned SDK metadata.
        row_x = [
            json.dumps(tensor(row, input_data=True)["values"], allow_nan=False)
            for row in x
        ]
        row_y = [
            json.dumps(tensor(row, input_data=True)["values"], allow_nan=False)
            for row in y
        ]
        metadata = np.column_stack((block["sample_ids"], row_x, row_y))
        dataset.add_metadata(
            metadata, ["sample_id", "qualification_x", "qualification_y"]
        )
    config = {
        "node": json.dumps(node, allow_nan=False),
        "auxiliary": inputs["auxiliary"],
        "data": {role: inputs[role] for role in roles},
    }
    if native is not None:
        config["native"] = native
    DiagnosticController.captured = None
    # The recorder counts the stock fANOVA calls while the SDK runs, for the reference role only.
    stock = is_stock_reference(node)
    if stock:
        stock_fanova.load()      # the recorder resolves the declared callables before the SDK imports them
    declared = {NODE: stock_fanova.CALLABLES} if stock else {}
    if call := boundaries.CALLS.get(node["implementation"]):
        declared[NODE] = (call,)
    with (
        attesting(declared),
        observe_sdk_run(recipe) as observed,
        TemporaryDirectory() as work,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        path = Path(work) / "pipeline.json"
        execution = write_sdk_pipeline(path, [{NODE: config}])
        start = perf_counter()
        _, receipt = run_sdk_strict(
            str(path),
            dataset,
            engine=recipe["engine"],
            workspace_path=work,
            save_artifacts=False,
            save_charts=False,
            refit=False,
            verbose=0,
        )
        elapsed = (perf_counter() - start) * 1000
    if (
        any(warning.category.__name__ == "LegacyEngineUsageWarning" for warning in caught)
        or DiagnosticController.captured is None
    ):
        raise ValueError(f"{entry}: the SDK did not run the diagnostic extension")
    route = {**receipt, "sdk_execution": execution}
    observed.attach(route)
    return DiagnosticController.captured, route, elapsed


def runtime() -> dict:
    sdk_path = Path(nirs4all.__file__).resolve().parents[1]
    library = Path(library_path()).resolve()
    return {
        "python": platform.python_version(),
        "sdk": "nirs4all",
        "sdk_version": nirs4all.__version__,
        "entrypoint": "nirs4all.run",
        "sdk_revision": capture(["git", "-C", str(sdk_path), "rev-parse", "HEAD"]),
        "sdk_source_dirty": bool(
            capture(["git", "-C", str(sdk_path), "status", "--porcelain"])
        ),
        "qualification_revision": capture(["git", "rev-parse", "HEAD"]),
        "qualification_source_dirty": bool(capture(["git", "status", "--porcelain"])),
        "methods_revision": ctypes.string_at(lib.n4m_get_git_revision()).decode(),
        "methods_version": ctypes.string_at(lib.n4m_get_version_string()).decode(),
        "methods_library_sha256": digest(library.read_bytes()),
        "methods_build_info": build_info(),
        # build_info() omits these compile-time backends; record them so an
        # analysis build is never mistaken for the default library.
        "methods_optional_backends": {
            flag: bool(available()) for flag, _, available in OPTIONAL_BACKENDS.values()
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "scope": SCOPE,
        "input_transport": "Sample-aligned SDK metadata with exact typed arrays",
    }


def suite_cases(suite: str, selected: set[str]):
    if suite == "survival":
        for (entry, label), (item, _) in supplements.cox_profiles().items():
            if not selected or entry in selected:
                yield (
                    label,
                    entry,
                    entry,
                    item.inputs,
                    item.parameters,
                    item.implementation,
                    item.reference_versions,
                )
        return
    if suite in {"supplemental", "cuda-sweep"}:
        profiles = (
            supplements.cuda_sweep_profiles()
            if suite == "cuda-sweep"
            else supplements.profiles()
        )
        for (entry, label), item in profiles.items():
            if not selected or entry in selected:
                yield (
                    label,
                    entry,
                    entry,
                    item.inputs,
                    item.parameters,
                    item.implementation,
                    item.reference_versions,
                )
        return
    if suite == "extended":
        for (entry, label), item in sdk_diagnostic_profiles.profiles().items():
            if not selected or entry in selected:
                yield (
                    label,
                    entry,
                    entry,
                    item.inputs,
                    item.parameters,
                    item.implementation,
                    {name: PINS[name] for name in item.packages},
                )
    else:
        for label, entry, arrays, params, _ in cases(
            selected, with_mixed_reference=False, with_fanova_reference=False
        ):
            # The public Python pca function selects the resolved ABI entry.
            if entry != "pca":
                method, _, _, reference, *_ = declaration(entry)
                yield label, entry, method, arrays, params, reference, versions(entry)


def collect_all(
    out: Path, core_sdk: Path, node: str, selected: set[str], suite: str
) -> int:
    out.mkdir(parents=True, exist_ok=False)
    base_runtime = runtime()
    grouped = defaultdict(list)
    unsupported = []
    for (
        label,
        entry,
        method,
        arrays,
        params,
        reference,
        reference_versions,
    ) in suite_cases(suite, selected):
        identifier = f"{entry.rsplit('.', 1)[-1]}-{label}"
        refusal = backend_refusal(entry, arrays, params)
        if refusal is not None:
            unsupported.append(
                {"method": method, "operation": entry, "case": identifier, **refusal}
            )
            print(method, identifier, refusal["code"], flush=True)
            continue
        inputs = archived_inputs(identifier, entry, label, arrays)
        runs = []
        for route in routes(label, entry, params, reference):
            output, engine, elapsed = sdk_run(inputs, route["recipe"])
            runs.append(
                {
                    **route,
                    "mode": MODE,
                    "outputs": [output],
                    "runtime": {
                        **base_runtime,
                        "route": engine,
                        "execution_engine": engine["engine"],
                        "elapsed_ms": elapsed,
                        "reference_versions": reference_versions,
                        **attestation_for(engine),
                        **(
                            {"reference_identity": stock_fanova.identity()}
                            if entry == "fanova" and route["role"] == "reference"
                            else {}
                        ),
                        **(
                            {"reference_language": "R"}
                            if entry in {supplements.COX, "mixed"}
                            else {}
                        ),
                        "timing_scope": "One nirs4all.run call through the registered diagnostic controller",
                    },
                }
            )
        if entry == "mixed":
            actual, expected = (run["outputs"][0] for run in runs)
            checks = compare(
                entry, diagnostic_fields(actual), diagnostic_fields(expected), label=label,
                convergence_evidence={"native": actual["convergence"], "reference": expected["convergence"]},
            )
            checks = [
                {**edge, "left": "python_sdk_binding", "right": "python_sdk_independent_reference"}
                for edge in checks
            ]
        else:
            checks = compare_diagnostic_outputs(runs[0]["outputs"][0], runs[1]["outputs"][0])
        grouped[method].append(
            {"id": identifier, "inputs": inputs, "runs": runs, "comparisons": checks}
        )
        print(
            method,
            identifier,
            cohort_status(checks),
            flush=True,
        )
    for method, records in grouped.items():
        collect(
            {"method_id": method, "cases": records},
            "diagnostic",
            out / method,
            core_sdk,
            node,
        )
    write_json(
        out / "route-scope.json",
        {
            "scope": SCOPE,
            "python_sdk_engine": SDK_ENGINE,
            "archive": "Core V1 qualification receipt replayed via the installed Python SDK extension",
            **{
                key: base_runtime[key]
                for key in (
                    "methods_revision",
                    "methods_library_sha256",
                    "methods_optional_backends",
                )
            },
            "unsupported": unsupported
            + (
                []
                if suite != "initial" or selected and "pca" not in selected
                else [
                    {
                        "method": "diagnostics.preflight_qualification",
                        "operation": "pca",
                        "status": "unsupported",
                        "code": "python_binding_uses_resolved_pca_abi",
                    }
                ]
            ),
        },
    )
    return int(
        any(
            row["status"] not in {"pass", "warning"}
            for records in grouped.values()
            for case in records
            for row in case["comparisons"]
        )
    )


def replay(path: Path, core_sdk: Path, node: str) -> dict:
    archive = read_archive(path, core_sdk, node)
    run = archive["run"]
    [saved] = archive["result"]["outputs"]
    fresh, _, _ = sdk_run(archive["dataset"], archive["recipe"])
    actual, expected = diagnostic_fields(fresh), diagnostic_fields(saved)
    identical = actual.keys() == expected.keys() and all(
        a.dtype == expected[key].dtype
        and np.array_equal(a, expected[key], equal_nan=True)
        for key, a in actual.items()
    )
    if not identical:
        raise ValueError(f"{path}: SDK replay differs from saved fields")
    return {
        **{key: run[key] for key in ("method", "scenario", "role")},
        "archive_sha256": archive["sha256"],
        "passed": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument("--replay", type=Path, action="append")
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--entry", action="append", default=[])
    parser.add_argument(
        "--suite",
        choices=["initial", "extended", "supplemental", "survival", "cuda-sweep"],
        default="initial",
    )
    args = parser.parse_args()
    if args.suite == "initial":
        available = set(REF_GENERATORS)
    elif args.suite == "survival":
        available = {supplements.COX}
    elif args.suite == "cuda-sweep":
        available = {supplements.SWEEP}
    else:
        profiles = (
            supplements.profiles()
            if args.suite == "supplemental"
            else sdk_diagnostic_profiles.profiles()
        )
        available = {entry for entry, _ in profiles}
    if set(args.entry) - available:
        parser.error(f"Unknown operation selection in the {args.suite} suite")
    expected = dict(supplements.CUDA_SWEEP_PINS if args.suite == "cuda-sweep" else PINS)
    if not args.replay:
        selected = set(args.entry) or available
        unsupported = {
            entry
            for entry, (_, _, enabled) in OPTIONAL_BACKENDS.items()
            if not enabled()
        }
        selected -= unsupported
        if selected == {supplements.HDBSCAN}:
            expected = supplements.reference_pins()
        elif not selected:
            expected.clear()
        elif selected == {"mixed"}:
            expected = versions("mixed")
    # The R subprocess records and checks its own versions.
    for name in ("R", "lme4"):
        expected.pop(name, None)
    try:
        installed = {key: importlib.metadata.version(key) for key in expected}
    except importlib.metadata.PackageNotFoundError as error:
        parser.error(f"Missing pinned reference package {error.name!r}")
    if installed != expected:
        parser.error(f"Pinned references differ: {installed}")
    with threadpool_limits(limits=1):
        if args.replay:
            print(
                json.dumps(
                    [replay(path, args.core_sdk, args.node) for path in args.replay],
                    indent=2,
                )
            )
            return 0
        return collect_all(
            args.out, args.core_sdk, args.node, set(args.entry), args.suite
        )


if __name__ == "__main__":
    raise SystemExit(main())
