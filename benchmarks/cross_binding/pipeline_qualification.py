"""Build paired SDK recipes and collect measured pipeline comparison runs."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import struct
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

OWNER = "nirs4all-methods"
MODES = {"in-n4a", "out-n4a"}


def splitter_group_sha256(groups) -> str:
    """Identify ordered group membership independently of the SDK's group codes."""
    codes = {}
    digest = hashlib.sha256()
    for group in groups:
        digest.update(struct.pack("<q", codes.setdefault(group, len(codes))))
    return digest.hexdigest()


NODE_STRUCTURE = ("id", "kind", "inputs")
CPP_REFERENCE_OPERATOR = "n4m_cpp.standalone_fit_transform"
CPP_EXTERNAL_PARAMETER_CONTROLLER = "qualification_external_parameter"
CPP_ENCODER_CONTROLLER = "qualification_in_memory_encoding"
ENCODER_METHOD = "preprocessing.feature_selection.spectral_encoding"
ENCODER_KINDS = {"n4m.decomposition.LVSE": 0, "n4m.decomposition.GCU": 1}
LVSE_REFERENCE = "numpy.linalg.svd (LVSE)"
GCU_REFERENCE = "sklearn.decomposition.NMF (GCU)"
CPP_DOMAIN_CONTROLLERS = {"qualification_paired_calibration", "qualification_axis_conversion",
                          CPP_EXTERNAL_PARAMETER_CONTROLLER, CPP_ENCODER_CONTROLLER}
CPP_AUGMENTATION_OPERATOR = "n4m_cpp.standalone_augment"
CPP_MULTIBLOCK_OPERATOR = "n4m_cpp.standalone_observe_multiblock"
# (method, sealed SDK operator, operation) of the multiblock observations a C++ run reproduces through one generic owner
# observer: OnPLS reconstruction, SO-PLS calibration fit results, and SO-PLS held-out prediction.
CPP_MULTIBLOCK_OBSERVATIONS = frozenset({
    ("models.multiblock.on_pls", "pls4all.on_pls_fit", "block_reconstruction_0"),
    ("models.multiblock.so_pls", "pls4all.so_pls_fit", "calibration_fitted"),
    ("models.multiblock.so_pls", "n4m.roles.SOPLS", "heldout_predict"),
})
CPP_PREDICTION_OPERATOR = "n4m_cpp.standalone_fit_predict"
CPP_CLASSIFICATION_OPERATOR = "n4m_cpp.standalone_fit_classify"
CPP_SELECTION_ENTRYPOINT = "nirs4all_cpp_selection_pipeline"
CPP_SELECTION_OPERATOR = "n4m_cpp.standalone_fit_selection"
CPP_FOLDS_OPERATOR = "n4m_cpp.standalone_split"
CPP_RETENTION_OPERATOR = "n4m_cpp.standalone_filter"
CPP_DIAGNOSTIC_OPERATOR = "n4m_cpp.standalone_diagnostic"
CPP_RIDGE_STACK_OPERATOR = "n4m_cpp.dag_linear_ridge_stack"
CPP_REFERENCE_BASIS = "native-cpp-pipeline-reference"


CPP_METHOD_BASIS = "native-cpp-pipeline-method"


def _is_cpp_pipeline_run(recipe, run, role, basis, index, node_id, operator, *, n_steps=2, builds=("dev-release",)):
    pipeline = recipe.get("pipeline", [])
    runtime = run.get("runtime", {})
    if len(pipeline) != n_steps:
        return False
    step = pipeline[index]
    return (
        step.get("id") == node_id
        and step.get("operator", step.get("call")) == operator and step.get("method") == run.get("method")
        and run.get("mode") == "in-n4a" and run.get("role") == role
        and runtime.get("evidence_basis") == basis and runtime.get("implementation_language") == "C++"
        and runtime.get("build_profile") in builds and bool(runtime.get("native_probe_sha256"))
    )


def is_cpp_pipeline_reference(recipe, run):
    return (
        any(_is_cpp_pipeline_run(recipe, run, "reference", CPP_REFERENCE_BASIS, 0, node, CPP_REFERENCE_OPERATOR)
            for node in ("transform", "domain-transform"))
        or _is_cpp_pipeline_run(recipe, run, "reference", CPP_REFERENCE_BASIS, 1, "augmenter",
                                CPP_AUGMENTATION_OPERATOR, n_steps=3)
        or _is_cpp_pipeline_run(recipe, run, "reference", CPP_REFERENCE_BASIS, 0, "observer",
                                CPP_MULTIBLOCK_OPERATOR, n_steps=1)
        or _is_cpp_pipeline_run(recipe, run, "reference", CPP_REFERENCE_BASIS, 1, "learner", CPP_PREDICTION_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "reference", CPP_REFERENCE_BASIS, 1, "learner", CPP_RIDGE_STACK_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "reference", CPP_REFERENCE_BASIS, 1, "test", CPP_CLASSIFICATION_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "reference", CPP_REFERENCE_BASIS, 0, "test", CPP_SELECTION_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "reference", CPP_REFERENCE_BASIS, 0, "test", CPP_FOLDS_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "reference", CPP_REFERENCE_BASIS, 0, "diagnostic",
                                CPP_DIAGNOSTIC_OPERATOR, n_steps=1, builds=("dev-release", "analysis-all"))
    )


def is_cpp_pipeline_method(recipe, run):
    return (
        _is_cpp_pipeline_run(recipe, run, "methods", CPP_METHOD_BASIS, 0, "transform", CPP_REFERENCE_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "methods", CPP_METHOD_BASIS, 0, "domain-transform", CPP_REFERENCE_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "methods", CPP_METHOD_BASIS, 1, "augmenter",
                                CPP_AUGMENTATION_OPERATOR, n_steps=3)
        or _is_cpp_pipeline_run(recipe, run, "methods", CPP_METHOD_BASIS, 0, "observer",
                                CPP_MULTIBLOCK_OPERATOR, n_steps=1)
        or _is_cpp_pipeline_run(recipe, run, "methods", CPP_METHOD_BASIS, 1, "learner", CPP_PREDICTION_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "methods", CPP_METHOD_BASIS, 1, "test", CPP_CLASSIFICATION_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "methods", CPP_METHOD_BASIS, 0, "test", CPP_SELECTION_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "methods", CPP_METHOD_BASIS, 0, "test", CPP_FOLDS_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "methods", CPP_METHOD_BASIS, 0, "test", CPP_RETENTION_OPERATOR)
        or _is_cpp_pipeline_run(recipe, run, "methods", CPP_METHOD_BASIS, 0, "diagnostic",
                                CPP_DIAGNOSTIC_OPERATOR, n_steps=1, builds=("dev-release", "analysis-all"))
        or is_cpp_selection_pipeline(recipe, run)
    )


def is_cpp_selection_pipeline(recipe, run):
    pipeline = recipe.get("pipeline", [])
    runtime = run.get("runtime", {})
    if len(pipeline) != 2 or recipe.get("language") != "R":
        return False
    model = pipeline[1]
    steps = model.get("steps", [])
    return (
        model.get("id") == "model" and model.get("entrypoint") == CPP_SELECTION_ENTRYPOINT
        and len(steps) == 2 and steps[0].get("class") == f"n4m:{run.get('method')}"
        and steps[1].get("class") == "n4m:models.pls.pls_regression"
        and run.get("role") == "methods" and run.get("mode") == "in-n4a"
        and runtime.get("evidence_basis") == CPP_METHOD_BASIS and runtime.get("implementation_language") == "C++"
        and runtime.get("build_profile") == "dev-release" and bool(runtime.get("native_probe_sha256"))
    )


def prediction_runtime_identity(runtime):
    """Read the identity fields of a Python SDK prediction receipt."""
    if runtime.get("sdk") != "nirs4all.run":
        return runtime
    return {
        **runtime,
        "sdk": "nirs4all",
        "sdk_git_commit": runtime.get("sdk_source_revision"),
        "library_revision": runtime.get("methods_revision"),
        "native_library_sha256": runtime.get("methods_library_sha256"),
    }


def raw_f64le_sha256(values: Any) -> str:
    """Hash the row-major little-endian binary64 values used by a run."""
    import numpy as np

    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def write_sdk_pipeline(path: Path, steps: list) -> dict[str, str]:
    """Write the actual Python SDK recipe and record its bytes for the run receipt."""
    from nirs4all.pipeline.config.component_serialization import serialize_component

    text = json.dumps(serialize_component(steps), allow_nan=False)
    encoded = text.encode("utf-8")
    path.write_bytes(encoded)
    return {
        "entry_point": "nirs4all.run",
        "recipe_format": "json",
        "recipe": text,
        "recipe_sha256": hashlib.sha256(encoded).hexdigest(),
    }


# ``in-n4a`` is actual DAG-ML execution through an SDK (parity/SCIENTIFIC_QUALIFICATION.md). The Python SDK attests the
# backend that ran in ``RunResult.execution_engine``; only these engines may be sealed as ``in-n4a`` evidence.
SDK_ENGINE = "dag-ml"
IN_N4A_SDK_ENGINES = frozenset({"dag-ml", "native"})


def run_sdk_strict(pipeline, dataset, *, engine: str = SDK_ENGINE, **options):
    """Run ``nirs4all.run`` on the strict execution profile and attest the engine that executed it.

    The strict profile refuses the legacy orchestrator, the dual oracle and fallback before any input is read. An owner
    refusal propagates unchanged: the harness never retries a recipe through another engine.

    Returns:
        The SDK result and its engine receipt ``{"engine", "lane", "execution_profile"}``.
    """
    import nirs4all
    from nirs4all.pipeline.engine import resolve_engine

    if engine not in IN_N4A_SDK_ENGINES:
        raise ValueError(f"in-n4a SDK runs execute through {sorted(IN_N4A_SDK_ENGINES)}, not {engine!r}")
    selected = resolve_engine(engine, execution_profile="strict", allow_fallback=False)
    result = nirs4all.run(pipeline, dataset, engine=selected, allow_fallback=False, **options)
    observed = getattr(result, "execution_engine", None)
    if observed != selected:
        raise ValueError(f"nirs4all.run executed through {observed!r}, not the requested strict {selected!r} engine")
    return result, {"engine": observed, "lane": getattr(result, "execution_lane", None), "execution_profile": "strict"}


def strict_sdk_route_refusal(runtime: dict, receipt_key: str) -> str | None:
    """Why a Python SDK runtime does not prove a strict DAG-ML or native ``nirs4all.run`` execution, or None."""
    receipt = runtime.get(receipt_key) or {}
    engine = runtime.get("execution_engine")
    if (runtime.get("entrypoint") != "nirs4all.run" or runtime.get("sdk") != "nirs4all"
            or engine not in IN_N4A_SDK_ENGINES or receipt.get("engine") != engine
            or receipt.get("execution_profile") != "strict"):
        return "the run is not a strict DAG-ML or native execution entered through nirs4all.run"
    return None


def is_python_sdk_runtime(runtime: dict) -> bool:
    """Whether a run's runtime records an execution through the Python SDK ``nirs4all.run``."""
    return runtime.get("entrypoint") == "nirs4all.run" or runtime.get("sdk") in {"nirs4all", "nirs4all.run"}


def require_in_n4a_engine(run: dict, where: str) -> None:
    """Refuse an ``in-n4a`` Python SDK run that did not record a DAG-ML or native execution.

    A run whose runtime carries only the strict receipt of :func:`run_sdk_strict` (as ``engine_receipt`` or
    ``route``) records that receipt's engine as its ``execution_engine``.
    """
    runtime = run.get("runtime") or {}
    if run.get("mode") == "in-n4a" and is_python_sdk_runtime(runtime):
        if "execution_engine" not in runtime:
            receipt = runtime.get("engine_receipt") or runtime.get("route") or {}
            if receipt.get("execution_profile") == "strict" and receipt.get("engine") in IN_N4A_SDK_ENGINES:
                runtime["execution_engine"] = receipt["engine"]
        engine = runtime.get("execution_engine")
        if engine not in IN_N4A_SDK_ENGINES:
            raise ValueError(
                f"{where}: an in-n4a SDK run must execute through DAG-ML or native, "
                f"but its recorded execution_engine is {engine!r}"
            )


def read_archive(archive: Path, core_sdk: Path, node: str) -> dict:
    """Read typed qualification records after Core verifies the archived members."""
    (record,) = read_archives([archive], core_sdk, node)
    return record


METHODS_WIRE = "nirs4all-methods.pipeline-qualification"
R_AUGMENTATION_WIRE = "nirs4all-r.sample-augmentation-qualification"
WASM_AUGMENTATION_WIRE = "nirs4all.wasm-sample-augmentation-qualification"
DAG_CLASSIFICATION_WIRE = "dag-ml.host-classification-qualification"
RUST_AUGMENTATION_WIRE = "nirs4all-core.rust-sample-augmentation-qualification"
OCTAVE_AUGMENTATION_WIRE = "dag-ml.octave-sample-augmentation-qualification"
# Supervised two-parent mixtures (Mixup, LocalMixup) are sealed by each owner under a wire of their own: the Core JS/WASM
# and Core Rust hosts share one, the R SDK and the Octave DAG-ML controller each have theirs.
CORE_MIXTURE_WIRE = "nirs4all-core.sample-mixture-qualification"
R_MIXTURE_WIRE = "nirs4all-r.supervised-mixture-qualification"
OCTAVE_MIXTURE_WIRE = "dag-ml.octave-supervised-mixture-qualification"
R_EXTERNAL_TRANSFORM_WIRE = "nirs4all-r.external-transform-qualification"
# The Core Rust and GNU Octave DAG-ML SDK fold routes (Methods splitter folds signed by DAG-ML) seal their runs under the
# wire of their own owner; both linkage modes of the Rust host share one.
CORE_FOLD_WIRE = "nirs4all-core.sdk-fold-qualification"
DAG_FOLD_WIRE = "dag-ml.host-fold-qualification"
QUALIFICATION_WIRES = frozenset({
    METHODS_WIRE, R_AUGMENTATION_WIRE, WASM_AUGMENTATION_WIRE, DAG_CLASSIFICATION_WIRE,
    RUST_AUGMENTATION_WIRE, OCTAVE_AUGMENTATION_WIRE, CORE_MIXTURE_WIRE, R_MIXTURE_WIRE, OCTAVE_MIXTURE_WIRE,
    R_EXTERNAL_TRANSFORM_WIRE, CORE_FOLD_WIRE, DAG_FOLD_WIRE,
})


def read_archives(archives: list[Path], core_sdk: Path, node: str, *, packaged_yaml: Path | None = None,
                  wires: list[str] | None = None) -> list[dict]:
    """Verify the archives of one qualification case in a single Core process.

    ``wires`` names, per archive, the content-type family its owner sealed it under. Every archive
    is Methods-sealed unless its wire is given, and an archive sealed under another wire is refused.
    """
    if not archives:
        return []
    wires = list(wires) if wires is not None else [METHODS_WIRE] * len(archives)
    if len(wires) != len(archives) or not QUALIFICATION_WIRES >= set(wires):
        raise ValueError("Every archive needs one known qualification wire")
    reader = r"""
        import { readFile } from "node:fs/promises";
        import { register } from "node:module";
        import { pathToFileURL } from "node:url";
        const [readerPath, sdkPath, yamlPath, wiresJson, ...archivePaths] = process.argv.slice(1);
        const wires = JSON.parse(wiresJson);
        if (yamlPath) {
            const yaml = JSON.stringify(pathToFileURL(yamlPath).href);
            const loader = `export function resolve(name, context, next) {
                return next(name === "yaml" ? ${yaml} : name, context);
            }`;
            register("data:text/javascript," + encodeURIComponent(loader));
        }
        const { readEvidence } = await import(pathToFileURL(readerPath));
        const { openN4aContainer } = await import(pathToFileURL(sdkPath));
        for (const [index, archivePath] of archivePaths.entries()) {
            try {
                console.log(JSON.stringify(
                    await readEvidence(openN4aContainer, await readFile(archivePath), wires[index])));
            } catch (error) {
                throw new Error(`${archivePath}: ${error.message}`, { cause: error });
            }
        }
    """
    output = subprocess.check_output([
        node, "--input-type=module", "-e", reader,
        str(Path(__file__).with_name("pipeline_archive_evidence.mjs").resolve()),
        str(core_sdk.resolve()), str(packaged_yaml.resolve()) if packaged_yaml else "", json.dumps(wires),
        *(str(archive.resolve()) for archive in archives),
    ], text=True)
    return [json.loads(line) for line in output.rstrip("\n").split("\n")]


def path_key(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"Invalid filesystem identifier {value!r}")
    return value


def node_position(recipe: dict, tested_node: str) -> int:
    pipeline = recipe["pipeline"]
    matches = [
        index for index, node in enumerate(pipeline)
        if node.get("id") == tested_node
    ]
    if not matches and tested_node.isascii() and tested_node.isdecimal():
        index = int(tested_node)
        if index < len(pipeline) and all("id" not in node for node in pipeline):
            return index
    if len(matches) != 1:
        raise ValueError(f"Expected one tested node {tested_node!r} in the recipe")
    return matches[0]


def recipe_alternatives(template: dict, tested_node: str, alternatives: list[dict]) -> list[dict]:
    """Duplicate one language's recipe and replace only the tested implementation."""
    if not template.get("language") or not alternatives:
        raise ValueError("The plan requires a pipeline language and at least one alternative")
    position = node_position(template, tested_node)
    structure = {
        key: template["pipeline"][position][key]
        for key in NODE_STRUCTURE if key in template["pipeline"][position]
    }
    identifiers = set()
    recipes = []
    for variant in alternatives:
        identifier = path_key(variant["id"])
        if identifier in identifiers:
            raise ValueError(f"Duplicate pipeline alternative {identifier!r}")
        identifiers.add(identifier)
        implementation = copy.deepcopy(variant["implementation"])
        for key in NODE_STRUCTURE:
            if key in implementation and (key not in structure or implementation[key] != structure[key]):
                raise ValueError(f"Alternative {identifier!r} changes the tested node's {key}")
        recipe = copy.deepcopy(template)
        recipe["pipeline"][position] = {**implementation, **structure}
        recipes.append({"id": identifier, "role": variant["role"], "recipe": recipe})
    return recipes


def graph_shape(recipe: dict, tested_node: str) -> dict:
    position = node_position(recipe, tested_node)
    graph = copy.deepcopy(recipe)
    graph["pipeline"][position] = {
        key: graph["pipeline"][position][key]
        for key in NODE_STRUCTURE if key in graph["pipeline"][position]
    }
    return graph


def diagnostic_fields(output: dict) -> dict:
    """Decode named JSON tensors. Null is reserved for unavailable floating values."""
    import numpy as np

    if output["kind"] != "diagnostic_fields" or not output["fields"]:
        raise ValueError("Expected a nonempty diagnostic field collection")
    fields = {}
    for name, field in output["fields"].items():
        dtype = np.dtype(field["dtype"])
        shape = field["shape"]
        values = field["values"]
        if (dtype.kind not in "biuf" or any(type(n) is not int or n < 0 for n in shape)
                or len(values) != math.prod(shape)
                or any(value is None for value in values) and dtype.kind != "f"):
            raise ValueError(f"{name}: invalid diagnostic tensor")
        if dtype.kind == "b" and any(type(value) is not bool for value in values):
            raise ValueError(f"{name}: expected exact JSON booleans")
        if dtype.kind in "iu":
            allowed = np.iinfo(dtype)
            if any(type(value) is not int or not allowed.min <= value <= allowed.max for value in values):
                raise ValueError(f"{name}: expected exact JSON integers in the declared dtype range")
        if dtype.kind == "f" and any(
            value is not None and type(value) not in {int, float}
            and not (output["operation"] == "diagnostics.hdbscan" and value in ("inf", "-inf"))
            for value in values
        ):
            raise ValueError(f"{name}: expected JSON floating point values or nulls")
        array = np.asarray(values, dtype=dtype).reshape(shape)
        if np.isinf(array).any() and output["operation"] != "diagnostics.hdbscan":
            raise ValueError(f"{name}: infinite diagnostic value")
        fields[name] = array
    return fields


def compare_diagnostic_outputs(left: dict, right: dict, *, label: str | None = None) -> list[dict]:
    from benchmarks.cross_binding.diagnostics_live_evidence import compare, versions

    if any(left[key] != right[key] for key in ("name", "kind", "operation")):
        raise ValueError("Compared diagnostics have different identities")
    actual, reference = diagnostic_fields(left), diagnostic_fields(right)
    if actual.keys() != reference.keys() or any(
        field.shape != reference[name].shape or field.dtype != reference[name].dtype
        for name, field in actual.items()
    ):
        raise ValueError("Compared diagnostics have different field types or dimensions")
    sample_ids = left.get("field_sample_ids")
    if sample_ids != right.get("field_sample_ids"):
        raise ValueError("Compared diagnostics have different sample identities")
    tolerance = left.get("comparison_tolerance")
    if tolerance != right.get("comparison_tolerance"):
        raise ValueError("Compared diagnostics have different tolerances")
    if left["operation"] == "models.heads.pls_cox":
        from benchmarks.parity_timing._comparator import reference_parity, rms

        ids = sample_ids["linear_risk"]
        a, b = actual["linear_risk"], reference["linear_risk"]
        if actual.keys() != {"linear_risk"} or len(ids) != len(a) or len(set(ids)) != len(ids):
            raise ValueError("Expected one linear risk for each distinct held-out row")
        parity = reference_parity(a, b, tolerance["risk_relative_rms"])
        near_zero = rms(b) <= 1e-9
        edges = [{
            "metric": "absolute_rms" if near_zero else "relative_rms",
            "field": "Linear risk score RMS difference" if near_zero else "Linear risk score relative RMS difference",
            "atol": 1e-9 if near_zero else 0.0,
            "rtol": 0.0 if near_zero else parity.tolerance,
            "measured_difference": parity.rmse_abs if near_zero else parity.rmse_rel,
            "max_absolute_error": float(abs(a - b).max()),
            "status": "pass" if parity.ok else "divergence",
        }]
    elif left["operation"] == "diagnostics.hdbscan":
        from benchmarks.cross_binding.sdk_diagnostic_supplements import hdbscan_checks

        edges = hdbscan_checks(actual, reference)
    elif tolerance is None:
        evidence = None
        if left["operation"] == "mixed" and right.get("reference_versions") == versions("mixed"):
            evidence = {"native": left.get("convergence"), "reference": right.get("convergence")}
        edges = compare(left["operation"], actual, reference, label=label, convergence_evidence=evidence)
    else:
        import numpy as np

        standard_error = None
        if left["operation"] == "diagnostics.explain.model_agnostic" and "attribution_standard_error" in actual:
            standard_error = actual.pop("attribution_standard_error")
            if (
                standard_error.shape != actual["attributions"].shape
                or not np.isfinite(standard_error).all() or np.any(standard_error < 0)
                or np.any(reference.pop("attribution_standard_error") != 0)
            ):
                raise ValueError("Invalid sampled or exact attribution uncertainty")
        default = {key: tolerance[key] for key in ("atol", "rtol")}
        overrides = tolerance.get("field_overrides", {})
        if set(overrides) - actual.keys():
            raise ValueError("Unknown field in diagnostic tolerance override")
        edges = []
        for field in sorted(actual):
            a, b = actual[field], reference[field]
            exact = a.dtype.kind in "biu"
            thresholds = {"atol": 0.0, "rtol": 0.0} if exact else overrides.get(field, default)
            if set(thresholds) != {"atol", "rtol"} or any(
                not math.isfinite(value) or value < 0 for value in thresholds.values()
            ):
                raise ValueError("Invalid diagnostic tolerance")
            present = np.isfinite(a) & np.isfinite(b)
            delta = np.abs(a[present] - b[present]).max(initial=0)
            passed = (np.array_equal(a, b) if exact
                      else np.allclose(a, b, equal_nan=True, **thresholds))
            metric = "elementwise_allclose"
            comparison = {}
            if field == "attributions" and standard_error is not None:
                metric = "elementwise_monte_carlo_error"
                thresholds = {"atol": 1e-9, "rtol": 0.0}
                comparison["standard_error_multiplier"] = 5.0
                passed = np.all(np.abs(a - b) <= 5.0 * standard_error + thresholds["atol"])
            edges.append({
                "metric": metric, "field": field, **thresholds, **comparison,
                "max_absolute_error": float(delta), "status": "pass" if passed else "divergence",
            })
    return [
        {**edge, "left": "python_sdk_binding", "right": "python_sdk_independent_reference"}
        for edge in edges
    ]


def output_coordinates(run: dict) -> dict:
    """Identify each output's input partition and spectral coordinates."""
    return {
        output["name"]: (
            {name: field["shape"] for name, field in output["fields"].items()}
            if output.get("kind") == "diagnostic_fields"
            else (
                output.get("partition", output.get("input_partition", "evaluate")),
                output.get("axis"), output.get("axis_unit"),
            )
        )
        for output in run["outputs"]
    }


MIXED_CALIBRATION = "generated_calibration_mixture"
# Observer of the SDK sample_augmentation supervised-mixture recipe (sdk_mixture_route).
SDK_MIXTURE_CAPTURE = "qualification_capture_sdk_mixture"
MIXTURE_VALUE_TOLERANCE = 5e-7
# Methods whose owner draws every row's second parent from one full permutation of the
# batch (global Mixup: Fisher-Yates in cpp/src/core/augmentation/mixup/mixup.c). A
# permutation has fixed points, so a row mixed with itself is legitimate output there.
# LocalMixup takes its partner from the k nearest neighbours excluding the row itself, and
# any other mixture is a pair of distinct rows. The browser verifier repeats this set as
# ``FULL_PERMUTATION_MIXTURES`` in pipeline_archive_evidence.mjs; a test keeps them equal.
FULL_PERMUTATION_MIXTURES = frozenset({"augmentation.mixup.mixup"})


def validate_mixed_calibration(output: dict, inputs: dict, method_id: str | None = None) -> None:
    """Verify that both parents of each mixed SDK record are calibration rows.

    The two parents must be distinct rows, unless ``method_id`` names a method of
    ``FULL_PERMUTATION_MIXTURES``. For those a row may be its own second parent, as a fixed
    point of the owner's permutation, and the second parents must then be each calibration
    row exactly once. Such a row is checked like any other: its own spectrum and target must
    equal the convex combination of that single parent with itself.
    """
    permutation = method_id in FULL_PERMUTATION_MIXTURES
    fit, evaluate = inputs["fit"], inputs["evaluate"]
    fit_ids = set(fit["sample_ids"])
    ids = output["sample_ids"]
    rows = dict(zip(fit["sample_ids"], zip(fit["x"], fit["y"], strict=True), strict=True))
    parents = output["parent_ids"]
    if (
        output["name"] != "spectra"
        or output["partition"] != MIXED_CALIBRATION
        or "input_partition" in output
        or len(ids) != len(fit_ids)
        or len(set(ids)) != len(ids)
        or bool(set(ids) & (fit_ids | set(evaluate["sample_ids"])))
        or output["axis"] != fit["axis"]
        or output["axis_unit"] != fit["axis_unit"]
        or {pair[0] for pair in parents if len(pair) == 2} != fit_ids
    ):
        raise ValueError("Invalid generated mixture partition or anchor identities")
    for pair, weights, target, spectrum, sid in zip(
        parents, output["parent_weights"], output["y"], output["values"], ids, strict=True
    ):
        if (len(pair) != 2 or (pair[0] == pair[1] and not permutation)
                or any(parent not in fit_ids for parent in pair)
                or len(weights) != 2 or not all(0 < weight < 1 for weight in weights)
                or not math.isclose(sum(weights), 1, abs_tol=1e-14, rel_tol=0)):
            raise ValueError(f"{sid}: invalid mixture parents or convex weights")
        ((x0, y0), (x1, y1)), (a, b) = [rows[parent] for parent in pair], weights
        expected = [a * left + b * right for left, right in zip(x0, x1, strict=True)]
        if (not math.isclose(target, a * y0 + b * y1, abs_tol=MIXTURE_VALUE_TOLERANCE, rel_tol=0)
                or any(not math.isclose(got, wanted, abs_tol=MIXTURE_VALUE_TOLERANCE, rel_tol=0)
                       for got, wanted in zip(spectrum, expected, strict=True))):
            raise ValueError(f"{sid}: mixed values disagree with the recorded parents and weights")
    if permutation and Counter(pair[1] for pair in parents) != Counter(fit["sample_ids"]):
        raise ValueError(
            "The second parents of a mixture drawn from a full permutation must be each calibration row exactly once"
        )


def verify_case(
    case: dict, tested_node: str, language_nodes: dict[str, str] | None = None,
    method_id: str | None = None,
) -> None:
    """Check that saved runs share inputs, output identities and graph scope.

    ``method_id`` is the method the case qualifies. Only the mixed-calibration contract reads it.
    """
    expected = case["inputs"].get("evaluate", {}).get("sample_ids", [])
    fit_ids = case["inputs"]["fit"]["sample_ids"]
    typed = all(
        output.get("kind") == "diagnostic_fields"
        for run in case["runs"] for output in run["outputs"]
    )
    if (not expected and not typed) or len(set(expected)) != len(expected) or set(expected) & set(fit_ids):
        raise ValueError(f"{case['id']}: invalid evaluation identities or fit/evaluation overlap")
    if len(set(fit_ids)) != len(fit_ids):
        raise ValueError(f"{case['id']}: duplicate fit identities")
    if not case["runs"]:
        raise ValueError(f"{case['id']}: no recorded runs")
    scopes: dict[tuple[str, str], list[dict]] = defaultdict(list)
    generated_identity = {}
    for run in case["runs"]:
        mode, language = run["mode"], run["recipe"]["language"]
        if mode not in MODES or not language:
            raise ValueError(f"{case['id']}: unsupported execution mode or language")
        require_in_n4a_engine(run, f"{case['id']}/{run['role']}")
        scopes[mode, language].append(run)
        names = set()
        for output in run["outputs"]:
            if output.get("kind") == "diagnostic_fields":
                name = output["name"]
                if not typed or name in names or "sample_ids" in output:
                    raise ValueError(f"{case['id']}: invalid diagnostic output identity")
                fields = diagnostic_fields(output)
                for key, ids in output.get("field_sample_ids", {}).items():
                    if ids != expected or fields[key].shape != (len(ids),):
                        raise ValueError(f"{case['id']}: sampled output does not match the held-out rows")
                names.add(name)
                continue
            name, ids, values = output["name"], output["sample_ids"], output["values"]
            if output.get("partition") == MIXED_CALIBRATION:
                validate_mixed_calibration(output, case["inputs"], method_id=method_id)
                invalid_partition = False
            elif output.get("partition") == "generated_calibration":
                origins = output["origin_ids"]
                references = output["origin_sample_indices"]
                identity = list(zip(ids, origins, references, strict=True))
                invalid_partition = (
                    name != "spectra"
                    or not ids
                    or "input_partition" in output
                    or bool(set(ids) & (set(fit_ids) | set(expected)))
                    or any(
                        type(index) is not int or not 0 <= index < len(fit_ids)
                        or fit_ids[index] != origin
                        or case["inputs"]["fit"]["y"][index] != target
                        for origin, index, target in zip(origins, references, output["y"], strict=True)
                    )
                    or len(output["y"]) != len(ids)
                    or generated_identity.setdefault((mode, language, name), identity) != identity
                )
            else:
                partition = output.get("input_partition", "evaluate")
                output_ids = fit_ids if partition == "fit" else expected
                invalid_partition = (
                    "partition" in output or partition not in {"fit", "evaluate"} or set(ids) != set(output_ids)
                )
            if name in names or len(ids) != len(values) or len(set(ids)) != len(ids) or invalid_partition:
                raise ValueError(f"{case['id']}/{mode}/{run['role']}: invalid {name!r} outputs")
            names.add(name)
        if not names:
            raise ValueError(f"{case['id']}/{mode}/{run['role']}: missing detailed outputs")
    for (mode, language), runs in scopes.items():
        selector = (language_nodes or {}).get(language, tested_node)
        first = graph_shape(runs[0]["recipe"], selector)
        if any(graph_shape(run["recipe"], selector) != first for run in runs[1:]):
            raise ValueError(f"{case['id']}/{mode}/{language}: recipe differs outside {selector!r}")
        coordinates = output_coordinates(runs[0])
        if any(output_coordinates(run) != coordinates for run in runs[1:]):
            raise ValueError(f"{case['id']}/{mode}/{language}: result names, partitions, axes or axis units differ")


def compare_fold_outputs(observed: list[dict], expected: list[dict]) -> dict:
    """Compare exact membership and report order differences separately."""
    if len(observed) != len(expected):
        raise ValueError("Fold counts differ")
    membership_differences = order_differences = 0
    for left, right in zip(observed, expected, strict=True):
        if left["name"] != right["name"] or any(
            output["input_partition"] != "fit" for output in (left, right)
        ):
            raise ValueError("Fold names or candidate partitions differ")
        lhs = dict(zip(left["sample_ids"], left["values"], strict=True))
        rhs = dict(zip(right["sample_ids"], right["values"], strict=True))
        if (
            lhs.keys() != rhs.keys()
            or len(lhs) != len(left["sample_ids"])
            or len(rhs) != len(right["sample_ids"])
        ):
            raise ValueError("Fold sample identities differ or repeat")
        membership_differences += sum(
            (rank > 0) != (rhs[key] > 0) for key, rank in lhs.items()
        )
        order_differences += sum(rank != rhs[key] for key, rank in lhs.items())
    return {
        "membership_differences": membership_differences,
        "order_differences": order_differences,
        "passed": membership_differences == 0,
    }


def compare_selection(left: dict, right: dict) -> dict:
    if left["sample_ids"] != right["sample_ids"]:
        raise ValueError("Selection outputs have different evaluation identities")
    changed = sorted(set(left["selected_columns"]) ^ set(right["selected_columns"]))
    return {
        "different_columns": changed,
        "membership_differences": len(changed),
        "passed": not changed,
    }


def compare_retention(left: dict, right: dict) -> dict:
    if left["sample_ids"] != right["sample_ids"]:
        raise ValueError(
            "Exclusion results have different calibration candidate identities"
        )
    changed = [
        identifier
        for identifier, a, b in zip(
            left["sample_ids"], left["values"], right["values"], strict=True
        )
        if a != b
    ]
    return {
        "different_ids": changed,
        "membership_differences": len(changed),
        "passed": not changed,
    }


def compare_classification(left: list[dict], right: list[dict], tolerance: float) -> list[dict]:
    """Compare labels and any declared raw per-class output separately."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid classification tolerance")
    result = []
    for a, b in zip(left, right, strict=True):
        field = a["name"]
        if any(a[key] != b[key] for key in ("name", "sample_ids", "classes")):
            raise ValueError("Class output field, sample IDs or class order differs")
        classes = a["classes"]
        if len(set(classes)) != len(classes) or not classes:
            raise ValueError("Invalid classification class order")
        values_a, values_b = a["values"], b["values"]
        if len(values_a) != len(a["sample_ids"]) or len(values_b) != len(b["sample_ids"]):
            raise ValueError("Class output row count differs from the evaluation cohort")
        if field == "prediction_labels":
            if not set(values_a + values_b).issubset(classes):
                raise ValueError("Predicted class is absent from the archived class order")
            difference = sum(x != y for x, y in zip(values_a, values_b, strict=True))
            result.append({"field": field, "different_labels": difference, "passed": difference == 0})
            continue
        if field not in {"prediction_probabilities", "decision_scores"}:
            raise ValueError(f"Unknown classification field {field}")
        for row in values_a + values_b:
            if len(row) != len(classes) or not all(math.isfinite(value) for value in row):
                raise ValueError(f"Invalid {field} row")
            if field == "prediction_probabilities" and (
                any(value < 0 or value > 1 for value in row)
                or not math.isclose(sum(row), 1.0, abs_tol=1e-12, rel_tol=0)
            ):
                raise ValueError("Class probabilities do not normalize row-wise")
        pairs = [(x, y) for row_a, row_b in zip(values_a, values_b, strict=True)
                 for x, y in zip(row_a, row_b, strict=True)]
        result.append({
            "field": field,
            "maximum_absolute_difference": max(abs(x - y) for x, y in pairs),
            "atol": tolerance, "rtol": tolerance,
            "passed": all(abs(x - y) <= tolerance + tolerance * abs(y) for x, y in pairs),
        })
    return result


def classification_check(
    left: dict, right: dict, tolerance: float, left_id: str, right_id: str
) -> dict:
    """Compare every field of ``right`` with the field of the same name in ``left``."""
    by_name = {output["name"]: output for output in left["outputs"]}
    missing = [output["name"] for output in right["outputs"] if output["name"] not in by_name]
    if missing:
        raise ValueError(f"{left_id} has no {', '.join(missing)} output")
    outputs = [by_name[output["name"]] for output in right["outputs"]]
    fields = compare_classification(outputs, right["outputs"], tolerance)
    numeric = [field["maximum_absolute_difference"] for field in fields if "atol" in field]
    return {
        "left": left_id,
        "right": right_id,
        "fields": fields,
        "tolerance": tolerance,
        "max_absolute_difference": max(numeric, default=0.0),
        "status": "pass" if all(field["passed"] for field in fields) else "fail",
    }


def describe_classification(check: dict) -> str:
    """The per-field outcome of a classification check in words."""
    parts = []
    for field in check["fields"]:
        parts.append(f"{field['different_labels']} different labels" if "different_labels" in field
                     else f"{field['field'].replace('_', ' ')} max |Δ| {field['maximum_absolute_difference']:.3g}")
    return ", ".join(parts)


def classification_delta(check: dict, observation: str | None = None) -> dict:
    """Display the declared numeric field when there is one, with labels in the full check."""
    metrics = {"decision_scores": "Max absolute decision-score difference",
               "prediction_probabilities": "Max absolute probability difference"}
    fields = check["fields"]
    for field in fields:
        name = field["field"]
        if name in metrics and observation in (None, name):
            return {"metric": metrics[name], "value": field["maximum_absolute_difference"], "tolerance": field["atol"]}
    labels = next(field for field in fields if field["field"] == "prediction_labels")
    return {"metric": "Different predicted class labels", "value": labels["different_labels"], "tolerance": 0}


def archive_members(directory: Path, method: str, case: dict, run: dict, route: str) -> list[dict]:
    directory.mkdir(parents=True)
    records = {
        "dataset": case["inputs"],
        "recipe": run["recipe"],
        "run": {
            "method": method, "scenario": case["id"], "mode": run["mode"],
            "role": run["role"], "runtime": run["runtime"],
        },
        "result": {"outputs": run["outputs"], "metrics": run.get("metrics", {})},
    }
    members, artifacts = [], []
    for kind, record in records.items():
        member = f"{kind}.json"
        source = directory / member
        write_json(source, record)
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        content = f"{OWNER}.pipeline-qualification.{kind}"
        members.append({"path": member, "byte_length": len(data), "sha256": digest})
        artifacts.append({
            "id": kind, "kind": kind, "owner": OWNER,
            "content_type": {"id": content, "version": 1},
            "identity": {
                "owner": OWNER, "schema": content, "schema_version": 1,
                "fingerprint_profile": "sha256.raw.v1", "fingerprint": digest,
            },
            "storage": {"kind": "embedded", "root_member": member, "member_paths": [member]},
            "requirements": None,
        })
    write_json(directory / "manifest.json", {
        "schema": "nirs4all.n4a.container.v1", "schema_version": 1,
        "minimum_reader_version": 1, "container_id": f"{method}:{case['id']}:{route}",
        "physical_profile": "zip-stored.v1", "required_features": [],
        "members": members, "artifacts": artifacts, "links": [], "entrypoints": [],
    })
    return members


def collect(
    results: dict, tested_node: str, output: Path, sdk: Path, node: str,
    language_nodes: dict[str, str] | None = None,
    *,
    archive_direct: bool = False,
) -> None:
    """Verify results and seal the recorded execution mode with Core."""
    method = path_key(results["method_id"])
    if output.exists():
        raise FileExistsError(output)
    cases = results["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Expected distinct scenario IDs")
    with TemporaryDirectory(prefix="pipeline-qualification-", dir=output.parent) as temp:
        stage = Path(temp)
        published = stage / "output"
        jobs = []
        index = []
        for case in cases:
            verify_case(case, tested_node, language_nodes, method_id=method)
            scenario = path_key(case["id"])
            routes = []
            identifiers = set()
            for run in case["runs"]:
                language = run["recipe"]["language"]
                language = {"C++": "cpp", "JS/WASM": "js-wasm"}.get(language, language)
                route = path_key(run.get("id", f"{language}-{run['role']}"))
                mode = run["mode"]
                if (mode, route) in identifiers:
                    raise ValueError(f"{scenario}/{mode}: duplicate route {route!r}")
                identifiers.add((mode, route))
                recorded = {"id": route, "mode": mode, "role": run["role"], "runtime": run["runtime"]}
                if mode == "out-n4a":
                    recorded.update(recipe=run["recipe"], outputs=run["outputs"], metrics=run.get("metrics", {}))
                if mode == "in-n4a" or archive_direct:
                    folder = Path(scenario) if mode == "in-n4a" else Path(scenario) / "standalone"
                    location = folder / f"{route}.n4a"
                    directory = stage / folder / route
                    members = archive_members(directory, method, case, run, route)
                    jobs.append({
                        "manifest": str(directory / "manifest.json"),
                        "members": [
                            {"path": member["path"], "file": str(directory / member["path"])}
                            for member in members
                        ],
                        "output": str(published / location),
                        "receipt": str(published / location.with_suffix(".receipt.json")),
                    })
                    recorded["archive"] = location.as_posix()
                routes.append(recorded)
            index.append({"id": scenario, "runs": routes, "comparisons": case.get("comparisons", [])})
        if not jobs:
            raise ValueError("No pipeline runs to archive")
        script = Path(__file__).with_name("pipeline_archive.mjs")
        job_file = stage / "jobs.json"
        write_json(job_file, jobs)
        subprocess.run([node, str(script), str(sdk.resolve()), str(job_file)], check=True)
        write_json(published / "comparison-index.json", {"method_id": method, "cases": index})
        if output.exists():
            raise FileExistsError(output)
        published.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Replace a single pipeline node per alternative")
    plan.add_argument("--template", required=True, type=Path)
    plan.add_argument("--alternatives", required=True, type=Path)
    archive = commands.add_parser("archive", help="Collect both modes and archive pipeline results")
    archive.add_argument("--results", required=True, type=Path)
    archive.add_argument("--core-sdk", required=True, type=Path, help="Local nirs4all JS SDK entry module")
    archive.add_argument("--node", default="node", help="Node.js executable")
    archive.add_argument("--tested-node-for", action="append", default=[], metavar="LANGUAGE=NODE",
                         help="Override the tested node selector for one SDK language")
    for command in (plan, archive):
        command.add_argument("--tested-node", required=True)
        command.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        recipes = recipe_alternatives(
            json.loads(args.template.read_bytes()), args.tested_node,
            json.loads(args.alternatives.read_bytes()),
        )
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(recipes, file, ensure_ascii=False, allow_nan=False, indent=2)
            file.write("\n")
    else:
        language_nodes = {}
        for override in args.tested_node_for:
            language, separator, selector = override.partition("=")
            if not separator or not language or not selector or language in language_nodes:
                parser.error("--tested-node-for must supply distinct LANGUAGE=NODE mappings")
            language_nodes[language] = selector
        collect(json.loads(args.results.read_bytes()), args.tested_node, args.out,
                args.core_sdk, args.node, language_nodes)


if __name__ == "__main__":
    main()
