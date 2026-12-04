# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Match Methods training-only augmentation across SDK hosts on one cohort.

The cohort reuses every seeded witness of ``run_augmentation_qualification``
for the 22 augmentations that ``n4m_augmentation_run`` dispatches. These are
the only augmentations the nirs4all R SDK accepts. Each case runs:

* ``python-sdk-methods`` (binding, owner): the nirs4all Python SDK runs
  ``sample_augmentation`` with the ``n4m.roles`` augmenter and records the
  generated calibration rows, their origin IDs and targets.
* ``python-sdk-reference`` (reference): the same SDK recipe with the
  independent NumPy/SciPy equation. It draws from NumPy PCG64 with the same
  seed and draw order, so it is a matched replay at the existing ``5e-7``
  binary32 tolerance. Spline smoothing is deterministic.
* ``r-sdk-fit`` (binding): the nirs4all R SDK fits a pipeline with the same
  ``nirs4all_native_augmentation`` (positional values and seed) and a capture
  controller. The learner must receive the augmented calibration rows in
  cohort order with their own IDs, targets and feature names, and prediction
  must receive the held-out rows unchanged. Rounded to the Python SDK's
  binary32 storage, the R rows must equal the owner rows exactly.
* ``r-sdk-dag-cv`` (binding): ``nirs4all_dag_cv_refit_predict`` runs DAG-ML CV
  with PLS and the augmentation. Each fold's out-of-fold predictions must
  equal a fold-local R SDK refit on the DAG's training rows exactly. The
  runner also reports a no-augmentation and a pre-split augmentation variant,
  which a leaking route would match instead.

Core seals the matched runs and the DAG fold-scope runs as two collections
per method. ``--replay`` reruns each archived route in a fresh process and
requires its recorded outputs exactly. The host availability record lists
the R SDK refusal for every other augmentation, the Core Python refusal and
the R SDK exports for sample filters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from n4m import roles

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.run_augmentation_qualification import (
    compare_augmentation,
    sdk_augmentation,
    shared_witnesses,
    starter_witnesses,
)
from benchmarks.cross_binding.run_transform_qualification import (
    runtime_versions,
    sdk_run_runtime,
)

PROFILE = "sdk-augmentation-cohort-v1"
DRIVER = Path(__file__).with_name("run_augmentation_cohort.R")
CATALOG = Path(__file__).resolve().parents[2] / "catalog" / "methods"
REFERENCE_TOLERANCE = 5e-7
# R kind and positional order of n4m_augmentation_run, as in kAugmentations
# (cpp/src/core/estimator/procedures.cpp).
POSITIONAL = {
    "augmentation.noise.gaussian_noise": ("gaussian_noise", ("sigma",)),
    "augmentation.noise.multiplicative_noise": (
        "multiplicative_noise",
        ("sigma_gain",),
    ),
    "augmentation.noise.spike_noise": (
        "spike_noise",
        ("n_spikes_min", "n_spikes_max", "amplitude_min", "amplitude_max"),
    ),
    "augmentation.noise.hetero_noise": (
        "hetero_noise",
        ("noise_base", "noise_signal_dep"),
    ),
    "augmentation.drift.linear_drift": (
        "linear_drift",
        ("offset_min", "offset_max", "slope_min", "slope_max"),
    ),
    "augmentation.drift.path_length": (
        "path_length",
        ("path_length_std", "min_path_length"),
    ),
    "augmentation.spectral.band_perturb": (
        "band_perturb",
        ("n_bands", "bw_lo", "bw_hi", "gain_lo", "gain_hi", "offset_lo", "offset_hi"),
    ),
    "augmentation.spectral.band_mask": (
        "band_mask",
        ("n_bands_lo", "n_bands_hi", "bw_lo", "bw_hi", "mode"),
    ),
    "augmentation.spectral.channel_dropout": (
        "channel_dropout",
        ("dropout_prob", "mode"),
    ),
    "augmentation.spectral.gauss_jitter": (
        "gauss_jitter",
        ("sigma_lo", "sigma_hi", "kernel_width"),
    ),
    "augmentation.spectral.unsharp_mask": (
        "unsharp_mask",
        ("amount_lo", "amount_hi", "sigma", "kernel_width"),
    ),
    "augmentation.spectral.local_clip": (
        "local_clip",
        ("n_regions", "width_lo", "width_hi"),
    ),
    "augmentation.random.rotate_translate": (
        "rotate_translate",
        ("p_range", "y_factor"),
    ),
    "augmentation.random.random_x_op": (
        "random_x_op",
        ("op_kind", "operator_range_min", "operator_range_max"),
    ),
    "augmentation.scattering.scatter_sim_msc": (
        "scatter_sim_msc",
        ("a_low", "a_high", "b_low", "b_high"),
    ),
    "augmentation.scattering.dead_band": (
        "dead_band",
        (
            "n_bands",
            "width_low",
            "width_high",
            "noise_std",
            "probability",
            "variation_scope",
        ),
    ),
    "augmentation.scattering.batch_effect": (
        "batch_effect",
        ("offset_std", "slope_std", "gain_std", "variation_scope"),
    ),
    "augmentation.splines.spline_smoothing": ("spline_smoothing", ()),
    "augmentation.splines.spline_x_perturbations": (
        "spline_x_perturb",
        (
            "spline_degree",
            "perturbation_density",
            "perturbation_range_min",
            "perturbation_range_max",
        ),
    ),
    "augmentation.splines.spline_y_perturbations": (
        "spline_y_perturb",
        ("spline_points", "perturbation_intensity"),
    ),
    "augmentation.splines.spline_x_simplification": (
        "spline_x_simplify",
        ("spline_points", "uniform"),
    ),
    "augmentation.splines.spline_curve_simplification": (
        "spline_curve_simplify",
        ("spline_points", "uniform"),
    ),
}
DAG = {
    "folds": 3,
    "learner": {"learner": "nirs4all_pls", "n_components": 2, "root_seed": 1},
}


def r_values(method: str, params: dict) -> list[float]:
    """Positional n4m values of a named role configuration (enum = choice index)."""
    factory = roles.method_class(method)
    effective = factory(**params).get_params()
    values = []
    for name in POSITIONAL[method][1]:
        value, kind = effective[name], factory._param_types[name]
        if kind == "enum":
            value = factory._enum_choices[name].index(value)
        values.append(float(value))
    return values


def cohort_witnesses(methods: list[str]):
    """The seeded qualification witnesses of the R-dispatchable augmentations."""
    selected = methods or list(POSITIONAL)
    for witness in starter_witnesses():
        if witness.method in selected:
            yield witness
    yield from shared_witnesses(selected)


def r_recipe(method: str, params: dict, workflow: str) -> dict:
    kind, _ = POSITIONAL[method]
    node = {
        "id": "augmenter",
        "kind": "train_augmentation",
        "host": "nirs4all-r-sdk",
        "method": method,
        "operator": "nirs4all::nirs4all_native_augmentation",
        "params": params,
        "r_kind": kind,
        "r_values": r_values(method, params),
        "seed": params["seed"],
        "workflow": workflow,
    }
    if workflow == "fit_predict":
        observer = {
            "id": "observe",
            "kind": "learner_input_observer",
            "operator": "nirs4all::nirs4all_fit+nirs4all_predict capture controller",
        }
    else:
        node |= DAG
        observer = {
            "id": "observe",
            "kind": "fold_contract_observer",
            "operator": "nirs4all::nirs4all_dag_cv_refit_predict",
        }
    return {
        "language": "r",
        "profile": PROFILE,
        "comparison_scope": "matched",
        "pipeline": [node, observer],
    }


def run_r(r: dict, inputs: dict, routes: list[dict]) -> dict:
    with TemporaryDirectory(prefix="augmentation-cohort-r-") as directory:
        plan, dataset = Path(directory) / "plan.json", Path(directory) / "dataset.json"
        write_json(
            plan, [{"id": route["id"], "recipe": route["recipe"]} for route in routes]
        )
        write_json(dataset, inputs)
        output = subprocess.check_output(
            [r["rscript"], "--vanilla", str(DRIVER), str(plan), str(dataset)],
            text=True,
            env=r["env"],
        )
    result = json.loads(output)
    if [run["id"] for run in result["runs"]] != [route["id"] for route in routes]:
        raise ValueError("The R driver returned different routes")
    return result


def r_generated(inputs: dict, raw: dict) -> dict:
    """Express the R learner rows as generated calibration records."""
    fit_ids = inputs["fit"]["sample_ids"]
    origins = raw["origin_ids"]
    position = {sample: index for index, sample in enumerate(fit_ids)}
    values = np.asarray(raw["values"], dtype=np.float64)
    return {
        "name": "spectra",
        "partition": "generated_calibration",
        "sample_ids": [f"{origin}#r-augmented" for origin in origins],
        "origin_ids": origins,
        "origin_sample_indices": [position[origin] for origin in origins],
        "axis": [float(name) for name in raw["feature_names"]],
        "axis_unit": None,
        "dtype": "float64",
        "shape": list(values.shape),
        "y": raw["y"],
        "values": raw["values"],
    }


def fit_scope_audit(inputs: dict, output: dict, observations: dict) -> dict:
    """R learner saw the calibration cohort only; prediction saw held-out rows unchanged."""
    fit, evaluate = inputs["fit"], inputs["evaluate"]
    checks = {
        "learner_rows_are_calibration_cohort_in_order": output["origin_ids"]
        == fit["sample_ids"],
        "learner_targets_follow_origins": output["y"] == fit["y"],
        "feature_names_follow_axis": output["axis"] == fit["axis"],
        "one_augmentation_in_fitted_recipe": observations["fitted_augmentations"] == 1,
        "prediction_ids_are_held_out_cohort": observations["predict_ids"]
        == evaluate["sample_ids"],
        "prediction_features_follow_axis": [
            float(name) for name in observations["predict_feature_names"]
        ]
        == evaluate["axis"],
        "held_out_rows_unchanged": observations["predict_values"] == evaluate["x"],
    }
    return {**checks, "passed": all(checks.values())}


def matched_comparison(owner: dict, other: dict) -> dict:
    """R float64 rows rounded to the owner's binary32 storage must be identical."""
    ordered = other["origin_ids"] == owner["origin_ids"]
    targets = other["y"] == owner["y"]
    axis = other["axis"] == owner["axis"]
    left = np.asarray(owner["values"], dtype=np.float32)
    right = np.asarray(other["values"], dtype=np.float64)
    shape = left.shape == right.shape
    rounded = shape and np.array_equal(left, right.astype(np.float32))
    return {
        "name": "Owner Python SDK vs R SDK learner rows (binary32 storage)",
        "route": "r-sdk-fit",
        "origin_order_equal": ordered,
        "targets_equal": targets,
        "axis_equal": axis,
        "shape_equal": shape,
        "atol": 0.0,
        "binary32_differences": int(
            np.count_nonzero(left != right.astype(np.float32)) if shape else -1
        ),
        "max_abs_error_float64_vs_binary32": float(np.max(np.abs(left - right)))
        if shape
        else None,
        "status": "pass" if ordered and targets and axis and rounded else "fail",
    }


def dag_output(inputs: dict, observations: dict) -> dict:
    ids = inputs["fit"]["sample_ids"]
    predictions = {}
    for fold in observations["folds"]:
        predictions.update(zip(fold["validation_ids"], fold["dag_oof"], strict=True))
    return {
        "name": "oof_predictions",
        "input_partition": "fit",
        "sample_ids": ids,
        "values": [predictions[sample] for sample in ids],
    }


def dag_audit(inputs: dict, node: dict, observations: dict) -> dict:
    """Fold partitions, training-only augmentation and leak detectability."""
    ids = inputs["fit"]["sample_ids"]
    validated = Counter()
    partitions = True
    maxima = {"no_augmentation": 0.0, "pre_split_augmentation": 0.0}
    local_differences = 0
    for fold in observations["folds"]:
        train, test = set(fold["train_ids"]), set(fold["validation_ids"])
        partitions &= not train & test and train | test == set(ids)
        validated.update(fold["validation_ids"])
        dag = np.asarray(fold["dag_oof"])
        local_differences += int(
            np.count_nonzero(dag != np.asarray(fold["fold_local"]))
        )
        for name, value in maxima.items():
            maxima[name] = max(
                value, float(np.max(np.abs(dag - np.asarray(fold[name]))))
            )
    (model,) = [
        step for step in observations["augmentation_wire"] if step["kind"] == "model"
    ]
    (wire,) = model["params"]["augmentations"]
    wire_values = (
        wire["params"] if isinstance(wire["params"], list) else [wire["params"]]
    )
    checks = {
        "folds_partition_cohort": partitions,
        "each_sample_validated_once": validated == Counter(ids),
        "oof_covers_cohort": sorted(observations["oof_sample_ids"]) == sorted(ids),
        "fit_cv_results_per_fold": observations["fit_cv_result_count"]
        == len(observations["folds"])
        == node["folds"],
        "dag_wire_matches_recipe": (wire["kind"], wire_values, wire["seed"])
        == (node["r_kind"], node["r_values"], node["seed"]),
        "oof_equals_fold_local_training_only_augmentation": local_differences == 0,
    }
    return {
        **checks,
        "fold_local_value_differences": local_differences,
        "max_abs_vs_no_augmentation": maxima["no_augmentation"],
        "max_abs_vs_pre_split_augmentation": maxima["pre_split_augmentation"],
        "augmentation_observable": maxima["no_augmentation"] > 0,
        "pre_split_leak_detectable": maxima["pre_split_augmentation"] > 0,
        "passed": all(checks.values()),
    }


def r_settings(args: argparse.Namespace) -> dict:
    cli_version = subprocess.check_output([str(args.dag_cli), "--version"], text=True)
    env = os.environ | {
        "LD_PRELOAD": str(args.native_library),
        "R_LIBS": args.r_libs,
        "N4M_QUALIFICATION_R_NATIVE_LIBRARY": str(args.native_library),
        "N4M_QUALIFICATION_DAG_CLI": str(args.dag_cli),
    }
    return {
        "rscript": args.rscript,
        "env": env,
        "provenance": {
            "r_sdk_revision": args.r_sdk_revision,
            "r_libs": args.r_libs,
            "dag_ml_cli_version": cli_version.strip(),
            "dag_ml_cli_sha256": hashlib.sha256(args.dag_cli.read_bytes()).hexdigest(),
            "r_driver_sha256": hashlib.sha256(DRIVER.read_bytes()).hexdigest(),
        },
    }


def r_record(route: dict, run: dict, settings: dict, outputs: list[dict], audit: dict):
    return {
        "id": route["id"],
        "mode": "in-n4a",
        "role": "binding",
        "recipe": route["recipe"],
        "outputs": outputs,
        "runtime": {
            **run["runtime"],
            **settings["r"]["provenance"],
            "observations": run["observations"],
            "fit_scope_audit": audit,
        },
        "metrics": {"elapsed_ms": run["runtime"]["elapsed_ms"]},
    }


def run_case(witness, settings: dict, native: dict, sdk: dict) -> tuple[dict, dict]:
    """Return the matched case and the DAG fold-scope case of one witness."""
    inputs = witness.inputs
    records, comparisons = [], []
    for planned in witness.alternatives:
        output, receipt, elapsed = sdk_augmentation(
            witness.scenario, inputs, planned["recipe"]
        )
        binding = planned["role"] == "binding"
        versions = native if binding else witness.reference_versions
        records.append(
            {
                **planned,
                "id": "python-sdk-methods" if binding else "python-sdk-reference",
                "mode": "in-n4a",
                "outputs": [output],
                "runtime": {
                    **sdk_run_runtime({**sdk, **versions}, receipt, elapsed),
                    "seed": witness.seed,
                    "fit_scope_audit": {
                        "passed": True,
                        "enforced_by": "sdk_augmentation: base and held-out rows, "
                        "IDs and targets unchanged; generated origins are the "
                        "calibration IDs; targets follow origins",
                    },
                },
            }
        )
    reference, owner = (record["outputs"][0] for record in records)
    comparisons.append(
        compare_augmentation(
            owner,
            reference,
            "Owner Methods vs independent seeded equation",
            REFERENCE_TOLERANCE,
            record_failure=True,
        )
    )
    params = witness.alternatives[1]["recipe"]["pipeline"][1]["params"]
    routes = [
        {"id": "r-sdk-fit", "recipe": r_recipe(witness.method, params, "fit_predict")},
        {
            "id": "r-sdk-dag-cv",
            "recipe": r_recipe(witness.method, params, "dag_cv_refit_predict"),
        },
    ]
    fit_run, dag_run = run_r(settings["r"], inputs, routes)["runs"]
    (raw,) = fit_run["outputs"]
    generated = r_generated(inputs, raw)
    fit_audit = fit_scope_audit(inputs, generated, fit_run["observations"])
    records.append(r_record(routes[0], fit_run, settings, [generated], fit_audit))
    comparisons.append(
        {**matched_comparison(owner, generated), "fit_scope_audit": fit_audit["passed"]}
    )
    node = routes[1]["recipe"]["pipeline"][0]
    audit = dag_audit(inputs, node, dag_run["observations"])
    oof = dag_output(inputs, dag_run["observations"])
    fold_scope = {
        "id": witness.scenario,
        "inputs": inputs,
        "runs": [r_record(routes[1], dag_run, settings, [oof], audit)],
        "comparisons": [
            {
                "name": "R SDK DAG-ML OOF vs fold-local training-only augmentation",
                "route": "r-sdk-dag-cv",
                "atol": 0.0,
                **audit,
                "status": "pass" if audit["passed"] else "fail",
            }
        ],
    }
    matched = {
        "id": witness.scenario,
        "inputs": inputs,
        "runs": records,
        "comparisons": comparisons,
    }
    return matched, fold_scope


def host_availability(settings: dict) -> dict:
    """Live refusals of the routes this cohort cannot execute."""
    covered = set(POSITIONAL)
    others = sorted(
        path.stem
        for path in CATALOG.glob("augmentation.*.yaml")
        if path.stem not in covered
    )
    route = {
        "id": "r-sdk-capabilities",
        "recipe": {
            "pipeline": [
                {
                    "workflow": "host_capabilities",
                    "kinds": [method.rsplit(".", 1)[1] for method in others],
                }
            ]
        },
    }
    # The driver loads a dataset for every plan; this probe does not use it.
    unused = {"sample_ids": ["unused"], "x": [[0.0]], "y": [0.0], "axis": [1.0]}
    (run,) = run_r(settings["r"], {"fit": unused, "evaluate": unused}, [route])["runs"]
    from nirs4all_core import run_portable_pipeline

    definition = {
        "name": "augmentation-cohort-core-probe",
        "pipeline": [
            {
                "train_augmentation": {
                    "class": "n4m.NativeXAugmentation",
                    "params": {"kind": "gaussian_noise", "values": [0.19], "seed": 107},
                }
            },
            {
                "model": {
                    "class": "sklearn.cross_decomposition.PLSRegression",
                    "params": {"n_components": 1},
                }
            },
        ],
    }
    rng = np.random.default_rng(107)
    try:
        run_portable_pipeline(
            definition, {"X": rng.normal(size=(12, 5)), "y": rng.normal(size=12)}
        )
        core = {"refused": False, "message": None}
    except ValueError as error:
        core = {"refused": True, "message": str(error)}
    return {
        "r_sdk": {
            "unsupported_methods": dict(
                zip(others, run["observations"]["refusals"], strict=True)
            ),
            "filter_exports": run["observations"]["filter_exports"],
            "augmentation_exports": run["observations"]["augmentation_exports"],
            **run["runtime"],
            **settings["r"]["provenance"],
        },
        "core_python_portable": {
            "nirs4all_core_version": version("nirs4all-core"),
            "train_augmentation": core,
        },
        "core_js_wasm": (
            "Core JS 0.5.0 loadPipelineDefinition only validates and normalizes "
            "train_augmentation; it exposes no portable pipeline executor, so no "
            "WASM SDK route runs it. Methods WASM augmentNative is a standalone binding."
        ),
    }


def experiment(args: argparse.Namespace) -> int:
    library = Path(os.environ["N4M_LIB_PATH"]).resolve()
    if library != args.native_library.resolve():
        raise SystemExit("N4M_LIB_PATH and --native-library must name the same library")
    native, sdk = runtime_versions(library)
    native["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    settings = {"r": r_settings(args)}
    args.out.mkdir(parents=True, exist_ok=False)
    matched, fold_scope = {}, {}
    for witness in cohort_witnesses(args.method):
        left, right = run_case(witness, settings, native, sdk)
        matched.setdefault(witness.method, []).append(left)
        fold_scope.setdefault(witness.method, []).append(right)
        statuses = [c["status"] for c in left["comparisons"] + right["comparisons"]]
        print(f"{witness.method}/{witness.scenario}: {statuses}", flush=True)
    summary = []
    for method, cases_by_witness in matched.items():
        (args.out / method).mkdir()
        for name, cases in (
            ("matched", cases_by_witness),
            ("fold-scope", fold_scope[method]),
        ):
            collect(
                {"method_id": method, "cases": cases},
                "augmenter",
                args.out / method / name,
                args.core_sdk,
                args.node,
            )
            for case in cases:
                for comparison in case["comparisons"]:
                    summary.append(
                        {
                            "method": method,
                            "scenario": case["id"],
                            "collection": name,
                            "comparison": comparison.get("name")
                            or comparison.get("comparison"),
                            "status": comparison["status"],
                        }
                    )
    write_json(args.out / "host-availability.json", host_availability(settings))
    write_json(args.out / "augmentation-cohort.json", summary)
    return int(any(row["status"] != "pass" for row in summary))


def replay(args: argparse.Namespace) -> int:
    settings = {"r": r_settings(args)}
    report = []
    for archive in args.replay:
        archived = read_archive(archive, args.core_sdk, args.node)
        recipe, inputs = archived["recipe"], archived["dataset"]
        saved = archived["result"]["outputs"]
        if recipe["language"] == "r":
            if recipe.get("profile") != PROFILE:
                raise ValueError("Unsupported augmentation cohort recipe")
            route = {"id": archive.stem, "recipe": recipe}
            (run,) = run_r(settings["r"], inputs, [route])["runs"]
            node = recipe["pipeline"][0]
            if node["workflow"] == "fit_predict":
                fresh = [r_generated(inputs, run["outputs"][0])]
                audit = fit_scope_audit(inputs, fresh[0], run["observations"])
            else:
                fresh = [dag_output(inputs, run["observations"])]
                audit = dag_audit(inputs, node, run["observations"])
        else:
            output, _, _ = sdk_augmentation(archived["run"]["scenario"], inputs, recipe)
            fresh, audit = [output], {"passed": True}
        report.append(
            {
                "archive": str(archive),
                "archive_sha256": archived["sha256"],
                "exact_replay": fresh == saved,
                "fit_scope_audit": audit["passed"],
            }
        )
    print(json.dumps(report, indent=2))
    return int(
        not all(row["exact_replay"] and row["fit_scope_audit"] for row in report)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--rscript", required=True)
    parser.add_argument(
        "--r-libs", required=True, help="R library path with nirs4all, n4m, dagml"
    )
    parser.add_argument("--r-sdk-revision", required=True)
    parser.add_argument("--native-library", required=True, type=Path)
    parser.add_argument("--dag-cli", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--method", choices=sorted(POSITIONAL), action="append", default=[]
    )
    parser.add_argument("--replay", type=Path, action="append")
    args = parser.parse_args()
    if args.replay:
        return replay(args)
    if args.out is None:
        parser.error("--out is required for new experiments")
    return experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
