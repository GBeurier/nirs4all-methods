"""Add verified paired spectral archives to an existing local SDK preview."""

import argparse
import json
import math
import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import MappingProxyType
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding import run_r_calibration_transfer as r_calibration
from benchmarks.cross_binding import (
    stack_host_evidence,
    stock_prediction_reference,
    wasm_replay_runtimes,
)
from benchmarks.cross_binding.adopt_reference_chain import (
    LOGISTIC,
    verified_reference_chain,
)
from benchmarks.cross_binding.adopt_reference_chain import (
    RUN_ID as CHAIN_RUN_ID,
)
from benchmarks.cross_binding.augmentation_host_evidence import (
    GENERATED_PARTITION,
    HOSTS_BY_RUN,
    augmentation_host_row,
    verify_augmentation_host_run,
)
from benchmarks.cross_binding.build_conformance import (
    FIELD as CONFORMANCE,
)
from benchmarks.cross_binding.build_conformance import (
    PROFILE as CONFORMANCE_PROFILE,
)
from benchmarks.cross_binding.build_conformance import (
    REPLAY,
    build_row,
    conformance_row,
    replay_identity,
    require_same_scope,
    rows_agree,
)
from benchmarks.cross_binding.classification_library_evidence import (
    RECEIPT as CLASSIFICATION_LIBRARY_RECEIPT,
)
from benchmarks.cross_binding.classification_library_evidence import (
    stage_libraries,
    staged_library_rows,
)
from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    stage_cpp_pipeline_replays,
    staged_cpp_reference,
)
from benchmarks.cross_binding.diagnostic_external_boundaries import (
    FIELD as DIAGNOSTIC_BOUNDARIES,
)
from benchmarks.cross_binding.diagnostic_external_boundaries import (
    library_rows as diagnostic_boundary_rows,
)
from benchmarks.cross_binding.diagnostic_host_evidence import (
    RECEIPT as DIAGNOSTIC_HOST_RECEIPT,
)
from benchmarks.cross_binding.diagnostic_host_evidence import (
    diagnostic_hosts,
    diagnostic_reference_measurement,
    require_same_diagnostic_experiment,
    stage_diagnostic_hosts,
)
from benchmarks.cross_binding.diagnostic_live_cases import (
    SO_PLS,
    SO_PLS_HOLDOUT_CONTROL,
    SO_PLS_R_CALIBRATION,
    SO_PLS_R_PREDICT,
    SO_PLS_R_PREDICT_OPERATOR,
)
from benchmarks.cross_binding.diagnostic_procedure_evidence import (
    RECEIPT as PROCEDURE_HOST_RECEIPT,
)
from benchmarks.cross_binding.diagnostic_procedure_evidence import (
    procedure_hosts,
    stage_procedure_hosts,
)
from benchmarks.cross_binding.hosted_reference import (
    PROFILE,
    alternative_identity,
    alternative_row,
    reference_identity,
    score_check,
)
from benchmarks.cross_binding.hosted_reference import refusal as hosted_refusal
from benchmarks.cross_binding.matched_classification_evidence import (
    expose_discriminant_reference,
    expose_port_control,
)
from benchmarks.cross_binding.matched_route_evidence import (
    CONTROL_KINDS,
    DIRECT_BASELINE_KINDS,
    GENERATED_ROWS_KIND,
    LIBRARY_KINDS,
    PORTABLE_KINDS,
    PRIMARY_KINDS,
    RECORDED_ONLY_KINDS,
    edge,
    sealed_runs,
    verify_host_receipt,
    verify_matched_case,
)
from benchmarks.cross_binding.matched_selection_evidence import (
    project_selection_case,
    verify_selection_case,
)
from benchmarks.cross_binding.matched_typed_evidence import (
    TYPED_CASES as FOLD_AND_GENERATED_CASES,
)
from benchmarks.cross_binding.matched_typed_evidence import (
    is_generated_control,
)
from benchmarks.cross_binding.mdatools_monitoring import FIELD as MDATOOLS_MONITORING
from benchmarks.cross_binding.mdatools_monitoring import (
    library_rows as mdatools_monitoring_rows,
)
from benchmarks.cross_binding.method_operations import OPERATIONS
from benchmarks.cross_binding.pipeline_qualification import (
    IN_N4A_SDK_ENGINES,
    METHODS_WIRE,
    MIXED_CALIBRATION,
    compare_classification,
    compare_diagnostic_outputs,
    compare_fold_outputs,
    compare_retention,
    compare_selection,
    diagnostic_fields,
    graph_shape,
    path_key,
    prediction_runtime_identity,
    read_archive,
    read_archives,
    validate_mixed_calibration,
    write_json,
)
from benchmarks.cross_binding.prediction_library_evidence import (
    project_matched_prediction_slots,
)
from benchmarks.cross_binding.r_external_transform_evidence import (
    ADOPTED_ROUTE,
    library_row,
    reference_operand,
    verify_adopted_reference,
    verify_external_reference_archive,
)
from benchmarks.cross_binding.retention import publication as retention_publication
from benchmarks.cross_binding.row_inputs import run_row_input_hosts as row_input_hosts
from benchmarks.cross_binding.run_sdk_prediction_variants import (
    BUILDS,
    PORTABLE,
    require_build,
    variant_display,
)
from benchmarks.cross_binding.run_sdk_prediction_variants import (
    compare as compare_build_outputs,
)
from benchmarks.cross_binding.sdk_cpu_build_evidence import stage_sdk_cpu_builds
from benchmarks.cross_binding.sdk_recipes import RECIPES
from benchmarks.cross_binding.spectral_replay_evidence import POSITIONAL_PROFILE
from benchmarks.cross_binding.stack_sdk_evidence import (
    METHOD_NAMES as STACK_METHOD_NAMES,
)
from benchmarks.cross_binding.stack_sdk_evidence import stack_pair
from benchmarks.cross_binding.validation_limits import SDK_LIMITS
from benchmarks.cross_binding.wrapped_reference import expose_wrapped_reference
from benchmarks.parity_timing._comparator import align_outputs, reference_parity, rmse

CPP_SDK_REFERENCE = "cpp-sdk-reference"
REFERENCE_PACKAGES = {
    "OnPLS": ("OnPLS", "OnPLS"),
    "multiblock": ("R multiblock", "multiblock"),
    "astropy": ("Astropy", "astropy"),
    "numpy": ("NumPy", "numpy"),
    "octave": ("Authors’ BEADS toolbox", "beads_toolbox"),
    "pybaselines": ("pybaselines", "pybaselines"),
    "pywt": ("PyWavelets", "PyWavelets"),
    "scipy": ("SciPy", "scipy"),
    "specdal": ("specdal", "specdal"),
    "sklearn": ("scikit-learn", "scikit_learn"),
}
TIMING_FIELDS = {"milliseconds", "timingScope", "statistic", "samples", "timingComparable"}
# (reference operator, observation) -> (symbol, version template over the run's recorded versions). The multiblock
# observation driver runs these operators through the same live reference functions (diagnostic_live_cases), so the
# sealed rows carry their identities: R calibration fitted values, and an analytical NumPy held-out control.
OBSERVATION_REFERENCES = {
    ("multiblock.sopls", "calibration_fitted"): (SO_PLS_R_CALIBRATION, "R {R}; multiblock {multiblock}"),
    ("numpy.sopls_holdout", "heldout_predict"): (SO_PLS_HOLDOUT_CONTROL, "numpy {numpy}"),
}
# The entry point of a JavaScript SDK run: the present one, and the one of the archives sealed before Core 0.11.
WASM_ENTRYPOINTS = {"run", "N4mRolePipeline.fit"}


def library_rows_match(expected, published):
    """Verify archive-derived fields and allow later timings on previously untimed rows."""
    if len(expected) != len(published):
        return False
    for archived, displayed in zip(expected, published, strict=True):
        extra_timing = TIMING_FIELDS - archived.keys()
        if archived != {key: value for key, value in displayed.items() if key not in extra_timing}:
            return False
    return True


def library_archive(method, identifier, run):
    """The route and method-relative path a third-party spectral run must keep."""
    route = path_key(run["id"])
    archive = f"{identifier}/{route}.n4a"
    if run["mode"] != "in-n4a" or run["archive"] != archive:
        raise ValueError(f"{method}/{identifier}: invalid third-party archive path")
    return route, archive


def sopls_stock_warning(observed, binding, comparison):
    """Recompute the discrepancy between the stock fitted and predicted calibration values."""
    step, = observed["recipe"]["pipeline"]
    binding_step, = binding["recipe"]["pipeline"]
    output, = observed["result"]["outputs"]
    fit_ids = observed["dataset"]["fit"]["sample_ids"]
    source = output["stock_calibration"]
    predicted, fitted = (np.asarray(source[key], dtype=np.float64) for key in ("predicted", "fitted"))
    shape = (len(fit_ids), output["shape"][1])
    if (step["operation"] != "heldout_predict" or binding_step["operation"] != "heldout_predict"
            or any(step[key] != binding_step[key] for key in ("blocks", "params"))
            or output["name"] != "heldout_response_values" or output["input_partition"] != "evaluate"
            or source["sample_ids"] != fit_ids or predicted.shape != shape or fitted.shape != shape
            or not np.isfinite(predicted).all() or not np.isfinite(fitted).all()):
        raise ValueError("Invalid stock SO-PLS calibration observations")
    delta = float(np.max(np.abs(predicted - fitted)))
    if delta != comparison["stock_calibration_delta"]:
        raise ValueError("Stock SO-PLS calibration delta disagrees with archive outputs")
    if delta <= comparison["atol"]:
        return None
    return (
        "Compared with the portable n4m fit and prediction on the same held-out rows. "
        f"On its own calibration rows, predict.sopls differs from fit$fitted by up to {delta:.4g} "
        "for the same fit and component slice. See OnPLS and SO-PLS observations in the methodology."
    )


def spectral_libraries(directory, method, identifier, case, reference, sdk, node, opened=None, *, binding=None):
    """Verify third-party spectral runs against the same external target."""
    libraries, links = [], []
    for run in case.get("runs", []):
        if run["role"] != "third_party":
            continue
        route, archive = library_archive(method, identifier, run)
        observed = _read_primary(directory / archive, sdk, node, opened)
        node_spec = observed["recipe"]["pipeline"][0]
        symbol = node_spec["operator"]
        stock_sopls = method == SO_PLS and symbol == SO_PLS_R_PREDICT_OPERATOR
        comparison_record = binding if stock_sopls else reference
        tested_node = "observer" if stock_sopls else "transform"
        r_sdk = observed["recipe"]["language"] == "R"
        if (
            (observed["run"]["method"], observed["run"]["scenario"], observed["run"]["role"])
            != (method, identifier, "third_party")
            or observed["datasetSha256"] != reference["datasetSha256"]
            or (stock_sopls and (r_sdk or binding is None))
            or (not r_sdk and graph_shape(observed["recipe"], tested_node)
                != graph_shape(comparison_record["recipe"], tested_node))
        ):
            raise ValueError(f"{method}/{identifier}: unrelated third-party run")
        calibration_r = r_sdk and route == r_calibration.ROUTE
        if calibration_r:
            r_calibration.verify_archive(observed, reference, binding, route)
        elif r_sdk:
            # An R SDK run is another language's graph: its structure and identity are checked, not equated to Python's.
            verify_external_reference_archive(observed, reference, route=route, binding=binding)
        elif route == "python-sdk-spectral-library":
            from benchmarks.cross_binding.run_python_spectral_libraries import (
                verify_archive,
            )

            verify_archive(observed, reference, binding)
        (left,), (right,) = (record["result"]["outputs"] for record in (observed, comparison_record))
        if any(left.get(key) != right.get(key) for key in ("name", "axis", "axis_unit", "sample_ids", "shape")):
            raise ValueError(f"{method}/{identifier}: third-party coordinates differ")
        left_values, right_values = align_outputs(left["values"], right["values"])
        (comparison,) = (
            row for row in case["comparisons"]
            if (row.get("left"), row.get("right")) == (route, "python-binding" if stock_sopls else "python-reference")
        )
        if r_sdk:
            # The reference stores binary32 rows: the binary64 R rows are rounded to that storage, as the record declares.
            if comparison.get("left_rounded_to_binary32") is not True or (left["dtype"], right["dtype"]) != ("float64", "float32"):
                raise ValueError(f"{method}/{identifier}: R rows must be compared at the binary32 storage of the reference")
            left_values = left_values.astype(np.float32).astype(np.float64)
        difference = float(np.max(np.abs(left_values - right_values)))
        tolerance = comparison["atol"]
        passed = difference <= tolerance
        if (comparison["rtol"] != 0 or difference != comparison["max_abs_error"]
                or not math.isfinite(tolerance) or tolerance < 0
                or comparison["status"] != ("pass" if passed else "fail")):
            raise ValueError(f"{method}/{identifier}: third-party verdict disagrees with archive outputs")
        warning = sopls_stock_warning(observed, binding, comparison) if stock_sopls else comparison.get("external_note")
        warning = None if passed else warning
        if r_sdk:
            if calibration_r:
                libraries.append({
                    "name": "base", "symbol": symbol, "version": observed["run"]["runtime"]["R"],
                    "language": "R", "status": "measured", "referenceCheck": "pass" if passed else "fail",
                    "referenceDelta": {"metric": "Max absolute spectral difference", "value": difference,
                                       "tolerance": tolerance},
                    "note": "Base R augmented QR on the same paired calibration rows. "
                            "Compared at the reference archive’s binary32 precision.",
                })
            else:
                libraries.append(library_row(observed, difference, tolerance, passed, warning))
            links.append({"label": f"{libraries[-1]['name']} R SDK archive", "path": f"{method}/{archive}"})
            continue
        package, version_key = REFERENCE_PACKAGES[symbol.split(".", 1)[0]]
        runtime = observed["run"]["runtime"]
        library = {
            "name": "multiblock" if stock_sopls else package, "symbol": SO_PLS_R_PREDICT if stock_sopls else symbol,
            "version": f"R {runtime['R']}; multiblock {runtime[version_key]}" if stock_sopls else runtime[version_key],
            "language": "R" if stock_sopls else observed["recipe"]["language"], "status": "measured",
            "referenceDelta": {"metric": "Max absolute response difference" if stock_sopls else "Max absolute spectral difference",
                               "value": difference, "tolerance": tolerance},
            "referenceCheck": "pass" if passed else "informational" if warning else "fail",
            "externalWarning": bool(warning),
            "note": warning or f"Compared against the external reference using {node_spec['params']}.",
        }
        if stock_sopls:
            library["executionHost"] = observed["recipe"]["language"]
        libraries.append(library)
        links.append({"label": f"{package} SDK archive", "path": f"{method}/{archive}"})
    return libraries, links


def control_library(operand, control, stock_values, case, label):
    """The analytical control that an adopted stock reference leaves beside it, compared with the stock rows it was replaced by."""
    (promoted,) = (row for row in case["comparisons"]
                   if (row.get("left"), row.get("right")) == (ADOPTED_ROUTE, "python-reference"))
    difference = float(np.max(np.abs(np.asarray(stock_values, dtype=np.float64)
                                     - np.asarray(control["values"], dtype=np.float64))))
    if difference != promoted["max_abs_error"] or promoted["rtol"] != 0:
        raise ValueError(f"{case['id']}: the recorded stock-versus-control difference disagrees with the archives")
    passed = difference <= promoted["atol"]
    return {**operand, "referenceCheck": "pass" if passed else "fail", "analyticalControl": True, "externalWarning": False,
            "referenceDelta": {"metric": label, "value": difference, "tolerance": promoted["atol"]},
            "note": "Analytical control kept beside the stock reference: the closed-form equation in NumPy, whose sealed rows the "
                    "stock R run was measured against before it became the case's reference."}


def pair_archives(directory, case):
    """The case identifier, the archive of each pair role, and whether a WASM run replaces the binding."""
    identifier = path_key(case["id"])
    archives = {role: directory / identifier / f"python-{role}.n4a"
                for role in ("reference", "binding")}
    wasm = any(run["id"] == "javascript-binding" for run in case["runs"])
    if wasm:
        archives["binding"] = directory / identifier / "javascript-binding.n4a"
    # Without an exact stock external, a supervised mixture is paired with n4m C++ executed in the
    # same SDK recipe, its canonical native reference, sealed next to the binding run.
    if any(run["id"] == CPP_SDK_REFERENCE and run["mode"] == "in-n4a" for run in case["runs"]):
        archives["reference"] = directory / identifier / f"{CPP_SDK_REFERENCE}.n4a"
    # An adopted stock reference (a sealed R SDK execution promoted to the reference role) is the case's reference
    # operand; the Python run stays beside it as the analytical control.
    if any(run["id"] == ADOPTED_ROUTE and run["mode"] == "in-n4a" and run["role"] == "reference" for run in case["runs"]):
        archives = {"control": archives["reference"], **archives, "reference": directory / identifier / f"{ADOPTED_ROUTE}.n4a"}
    return identifier, archives, wasm


def spectral_pair(directory, method, case, sdk, node, opened=None):
    """Project one spectral case; ``opened`` maps resolved archive paths to records Core already verified."""
    identifier, archives, wasm = pair_archives(directory, case)
    operands = {}
    records = {}
    adopted = "control" in archives
    for operand, archive in archives.items():
        # The control is the Python reference run sealed under its own role.
        role = "reference" if operand == "control" else operand
        evidence = _read_primary(archive, sdk, node, opened)
        if (evidence["run"]["method"], evidence["run"]["scenario"], evidence["run"]["role"]) != (method, identifier, role):
            raise ValueError(f"{method}/{identifier}: unmatched {role} archive")
        (output,) = evidence["result"]["outputs"]
        if output["name"] not in {
            "spectra", "component_scores", "wavelet_coefficients", "wavelet_features",
            "filter_bank_features", "positional_features", "ordinal_bin_indices", "block_reconstruction",
            "calibration_fitted_values", "heldout_response_values", "oof_base_predictions",
        }:
            raise ValueError(f"{method}/{identifier}: expected an observed feature matrix")
        partition = output.get("input_partition")
        if partition is not None and (partition not in {"fit", "evaluate"}
                or output["sample_ids"] != evidence["dataset"][partition]["sample_ids"]):
            raise ValueError(f"{method}/{identifier}: invalid observation partition")
        if adopted and operand == "reference":
            records[operand] = (evidence, output)  # verified against the control below
            continue
        generated = output.get("partition") in {"generated_calibration", MIXED_CALIBRATION}
        if generated:
            (step,) = (node for node in evidence["recipe"]["pipeline"] if node["id"] == "augmenter")
            operator = step["operator"]
            symbol = step.get("reference_symbol", operator)
            if output["partition"] == MIXED_CALIBRATION:
                validate_mixed_calibration(output, evidence["dataset"], method_id=method)
            else:
                fit = evidence["dataset"]["fit"]
                fit_ids = fit["sample_ids"]
                indices = output["origin_sample_indices"]
                if (len(output["origin_ids"]) != len(output["sample_ids"]) or
                        sorted(output["origin_ids"]) != sorted(fit_ids) or
                        any(type(index) is not int or not 0 <= index < len(fit_ids) for index in indices) or
                        output["origin_ids"] != [fit_ids[index] for index in indices] or
                        output["y"] != [fit["y"][index] for index in indices]):
                    raise ValueError(f"{method}/{identifier}: invalid calibration origins")
        else:
            step = evidence["recipe"]["pipeline"][0]
            operator = symbol = step["class"] if wasm and role == "binding" else step["operator"]
        runtime = evidence["run"]["runtime"]
        if role == "reference" and archive.name == f"{CPP_SDK_REFERENCE}.n4a":
            if output.get("partition") != MIXED_CALIBRATION:
                raise ValueError(f"{method}/{identifier}: only supervised mixtures stage a C++ SDK reference")
            records[operand] = (evidence, output)  # its operand is verified against the binding run below
            continue
        if wasm and role == "binding":
            if evidence["recipe"]["language"] != "JavaScript" or runtime.get("entrypoint") not in WASM_ENTRYPOINTS:
                raise ValueError(f"{method}/{identifier}: invalid WASM binding route")
            operands[operand] = {
                "name": "n4m (Core WASM SDK)", "symbol": symbol, "version": runtime["methods_version"],
                "language": "JavaScript", "status": "measured",
                "note": f"Core {runtime['sdk_version']} · {runtime['entrypoint']}",
            }
            records[operand] = (evidence, output)
            continue
        if (generated and operator.startswith("numpy_reference.")) or operator.startswith("NumPy "):
            module = "numpy"
        elif operator == "BEADS toolbox.beads":
            module = "octave"
        elif generated and operator.startswith("scipy_reference.") or operator == "nirs4all.operators.transforms.Resampler":
            module = "scipy"
        else:
            module = "numpy" if operator.endswith(" (NumPy)") else operator.split(".", 1)[0]
        if role == "reference":
            if module not in REFERENCE_PACKAGES:
                raise ValueError(f"{method}/{identifier}: reference must identify an independent package")
            package, version_key = REFERENCE_PACKAGES[module]
        else:
            package, version_key = "n4m (Python SDK)", "methods_version"
        version = runtime[version_key]
        if generated and role == "reference" and module == "scipy":
            package = "NumPy and SciPy"
            version = f"{runtime['numpy']} / {version}"
        language = {"octave": "Octave", "multiblock": "R"}.get(module, "Python")
        operands[operand] = {
            "name": package, "symbol": symbol,
            "version": version, "language": language, "status": "measured",
            "note": "Independent scientific reference" if wasm else
            f"nirs4all {runtime['sdk_version']} · Python {runtime['python']}",
        }
        if role == "reference" and not generated:
            if observed := OBSERVATION_REFERENCES.get((operator, step.get("operation"))):
                symbol, version = observed
                operands[operand].update(symbol=symbol, version=version.format(**runtime))
            # Name the SciPy callable behind the audited SDK wrapper only when this archive proves it.
            expose_wrapped_reference(operands[operand], evidence["recipe"], runtime)
        records[operand] = (evidence, output)
    left_record, left = records["binding"]
    right_record, right = records["reference"]
    cpp_reference = None
    control_record = None
    if adopted:
        control_record, _ = records["control"]
        verify_adopted_reference(right_record, control_record, binding=records["binding"][0])
        operands["reference"] = reference_operand(right_record)
    if "reference" not in operands:
        operands["reference"], cpp_reference = staged_cpp_reference(
            method, {"id": identifier, "kind": "spectra"}, left_record, right_record)
    if (left_record["datasetSha256"] != right_record["datasetSha256"] or
            (left.get("partition") != MIXED_CALIBRATION and left["sample_ids"] != right["sample_ids"]) or
            any(left.get(key) != right.get(key) for key in (
                "name", "axis", "axis_unit", "shape", "partition",
                "origin_ids", "origin_sample_indices", "parent_ids", "input_partition",
            ))):
        raise ValueError(f"{method}/{identifier}: incompatible archived spectra")
    comparisons = case["comparisons"]
    if len(comparisons) == 1:
        (comparison,) = comparisons
    else:
        right_id = CPP_SDK_REFERENCE if cpp_reference else ADOPTED_ROUTE if adopted else "python-reference"
        (comparison,) = (
            item for item in comparisons
            if (item.get("left"), item.get("right")) == ("python-binding", right_id)
        )
    if left.get("partition") == MIXED_CALIBRATION:
        mixed_max = {
            field: float(np.max(np.abs(np.asarray(left[key]) - right[key])))
            for key, field in (("y", "max_target_error"), ("parent_weights", "max_weight_error"))
        }
        if any(value != comparison[field] or value > comparison["atol"]
               for field, value in mixed_max.items()):
            raise ValueError(f"{method}/{identifier}: invalid mixed target or parent weight comparison")
    elif left.get("y") != right.get("y"):
        raise ValueError(f"{method}/{identifier}: incompatible archived targets")
    if "raw_fitted_axis" in left or "raw_fitted_axis" in right:
        raw = list(zip(left["raw_fitted_axis"], right["raw_fitted_axis"], strict=True))
        if (len(raw) != len(left["axis"]) or
                any(not math.isclose(a, b, rel_tol=2e-15, abs_tol=0) for a, b in raw) or
                max(abs(a - b) for a, b in raw) != comparison["max_raw_axis_error"]):
            raise ValueError(f"{method}/{identifier}: invalid fitted-axis comparison")
    if comparison["rtol"] != 0:
        raise ValueError(f"{method}/{identifier}: unsupported absolute comparison profile")
    right_values = right["values"]
    if adopted:
        # The promoted stock rows are binary64 and the Methods operand stores binary32: they are rounded to that storage.
        if comparison.get("right_rounded_to_binary32") is not True or (left["dtype"], right["dtype"]) != ("float32", "float64"):
            raise ValueError(f"{method}/{identifier}: stock rows must be compared at the binary32 storage of the Methods operand")
        right_values = np.asarray(right_values, dtype=np.float64).astype(np.float32).astype(np.float64).tolist()
    difference = max(abs(a - b) for row_a, row_b in zip(left["values"], right_values, strict=True)
                     for a, b in zip(row_a, row_b, strict=True))
    tolerance = comparison["atol"]
    if not math.isclose(difference, comparison["max_abs_error"], rel_tol=0, abs_tol=0):
        raise ValueError(f"{method}/{identifier}: recorded difference disagrees with archive outputs")
    exploratory = comparison.get("exploratory", False)
    check = "informational" if exploratory else ("pass" if difference <= tolerance else "fail")
    label = "Max absolute spectral difference" if left["name"] == "spectra" else "Max absolute feature difference"
    delta = {"metric": label, "value": difference}
    if not exploratory:
        delta["tolerance"] = tolerance
    operands["binding"].update(referenceCheck=check,
                                referenceDelta=delta)
    generated = left.get("partition") in {"generated_calibration", MIXED_CALIBRATION}
    if left.get("partition") == MIXED_CALIBRATION:
        protocol = "python-sdk-generated-mixture-v1"
        basis_note = "Compare joint spectra and target mixtures by generated row and both calibration parent IDs."
    elif generated:
        protocol = "python-sdk-generated-calibration-v1"
        basis_note = "Compare each generated calibration spectrum and inherited target by its recorded SDK row and origin IDs."
    elif left.get("input_partition") == "fit":
        protocol = "python-sdk-calibration-output-v1"
        basis_note = "Compare the observed calibration values by sample ID and reported output columns."
    elif left["name"] != "spectra":
        protocol = "python-sdk-feature-output-v1"
        basis_note = "Compare all held-out outputs in declared order by sample ID and non-physical feature index."
    else:
        protocol = "python-sdk-spectra-v1"
        basis_note = "Compare all held-out values on the same recorded axis and ordered sample IDs."
    if wasm:
        protocol = "core-wasm-sdk-spectra-v1"
    if exploratory:
        protocol += "-exploratory"
    libraries, library_archives = spectral_libraries(
        directory, method, identifier, case, control_record or right_record, sdk, node, opened, binding=records["binding"][0])
    if adopted:
        libraries.insert(0, control_library(operands["control"], records["control"][1], right_values, case, label))
        library_archives.insert(0, {"label": "NumPy control archive", "path": f"{method}/{identifier}/{archives['control'].name}"})
    scenario = {"id": identifier, "label": identifier, "comparisonProtocol": protocol,
                "status": check, "reference": operands["reference"], "native": operands["binding"],
                "libraries": libraries, "variants": [],
                "basisNote": comparison.get(
                    "basis_note",
                    basis_note,
                )}
    item = {"id": identifier, "label": identifier, "kind": "spectra",
            "language": "JavaScript" if wasm else "Python",
            "comparison": {"metric": label, "value": difference, "status": check},
            "exploratory": exploratory, **{
                field: f"{method}/{identifier}/{archives[role].name}"
                for field, role in (("native", "binding"), ("reference", "reference"))
            }}
    if not exploratory:
        item["tolerance"] = tolerance
    if generated:
        item["partition"] = left["partition"]
    if left["name"] != "spectra":
        item["outputKind"] = left["name"]
    if "input_partition" in left:
        item["inputPartition"] = left["input_partition"]
    if library_archives:
        item["libraryArchives"] = library_archives
    if cpp_reference:
        item["cppReference"] = {**cpp_reference, "archive": item["reference"]}
    return scenario, item


def _spectral_run_without_elapsed(run):
    return {**run, "runtime": {key: value for key, value in run["runtime"].items() if key != "elapsed_ms"}}


def _require_same_spectral_recording(method, identifier, previous, current, previous_dir, current_dir, sdk, node):
    """Keep one baseline when two profiles executed the same scientific case."""
    def receipt(case):
        return {**case, "runs": [_spectral_run_without_elapsed(run) for run in case["runs"]]}

    def archive_names(directory):
        return sorted(path.name for path in directory.glob("*.n4a"))

    label = f"{method}/{identifier}"
    names = archive_names(previous_dir)
    if not names or names != archive_names(current_dir) or receipt(previous) != receipt(current):
        raise ValueError(f"{label}: different recordings share a spectral case ID")
    paths = [directory / name for directory in (previous_dir, current_dir) for name in names]
    records = read_archives(paths, sdk, node)
    for left, right in zip(records[:len(names)], records[len(names):], strict=True):
        if (any(left[key] != right[key] for key in ("datasetSha256", "recipe", "result"))
                or _spectral_run_without_elapsed(left["run"]) != _spectral_run_without_elapsed(right["run"])):
            raise ValueError(f"{label}: shared spectral case ID has different archived evidence")


FOLD_METHOD_NAMES = {
    "splitters.binned_strat_group_kfold": "Binned stratified grouped K-fold",
    "splitters.split_splitter": "SPlit data twinning",
    "splitters.spxy_g_fold": "SPXY group fold",
    "splitters.kbins_stratified": "KBins stratified split",
    "splitters.kennard_stone": "Kennard–Stone",
    "splitters.kmeans": "KMeans splitting",
    "splitters.spxy": "SPXY",
    "splitters.spxy_fold": "SPXY folds",
    "splitters.systematic_circular": "Systematic circular split",
}


def fold_pair(directory, method, case, sdk, node):
    """Project a verified pair of SDK fold archives into the comparison catalog."""
    identifier = path_key(case["id"])
    records, operands, paths = {}, {}, {}
    for role, field in (("binding", "native"), ("reference", "reference")):
        filename = f"python-{role}.n4a"
        record = read_archive(directory / identifier / filename, sdk, node)
        if (record["run"]["method"], record["run"]["scenario"], record["run"]["role"]) != (method, identifier, role):
            raise ValueError(f"{method}/{identifier}: unmatched {role} archive")
        records[role] = record
        paths[field] = f"{method}/{identifier}/{filename}"
        runtime = record["run"]["runtime"]
        versions = runtime.get("reference_versions", {})
        if role == "binding":
            name, release = "n4m (Python SDK)", runtime["methods_version"]
        else:
            package = next(key for key in ("prospectr", "twinning", "scikit-learn", "scipy", "numpy") if key in versions)
            name, release = {"numpy": "NumPy", "scipy": "SciPy"}.get(package, package), versions[package]
        operands[field] = {
            "name": name, "symbol": record["recipe"]["pipeline"][0]["operator"],
            "version": release, "language": "R" if role == "reference" and "R" in versions else "Python",
            "status": "measured",
            "note": f"nirs4all {runtime['sdk_version']} · Python {runtime['python']}",
        }

    binding, reference = records["binding"], records["reference"]
    if binding["datasetSha256"] != reference["datasetSha256"]:
        raise ValueError(f"{method}/{identifier}: splitter inputs differ")
    scope = binding["recipe"]["comparison_scope"]
    if scope != reference["recipe"]["comparison_scope"]:
        raise ValueError(f"{method}/{identifier}: splitter comparison scopes differ")
    outcome = compare_fold_outputs(binding["result"]["outputs"], reference["result"]["outputs"])
    (comparison,) = case["comparisons"]
    if any(comparison[key] != value for key, value in outcome.items()):
        raise ValueError(f"{method}/{identifier}: fold comparison disagrees with archive outputs")

    exploratory = scope == "exploratory_default_quantile"
    note = ("The verdict uses train/validation membership by candidate sample ID. "
            f"Within-fold order differences: {outcome['order_differences']}.")
    if exploratory:
        note += " Exploratory scikit-learn default uses averaged inverted CDF quantiles. Methods uses linear percentiles."
    check = "informational" if exploratory else ("pass" if outcome["passed"] else "fail")
    metric = "Different fold memberships"
    difference = outcome["membership_differences"]
    delta = {"metric": metric, "value": difference}
    if not exploratory:
        delta["tolerance"] = 0
    operands["native"].update(referenceCheck=check, referenceDelta=delta)
    protocol = "python-sdk-fold-membership-v1"
    if exploratory:
        protocol += "-exploratory-default-quantile"
        operands["native"]["note"] += f" · {note}"
    scenario = {
        "id": identifier, "label": identifier, "comparisonProtocol": protocol,
        "status": check, **operands, "libraries": [], "variants": [], "basisNote": note,
    }
    item = {
        "id": identifier, "label": identifier, "kind": "folds", "language": "Python",
        "comparison": {"metric": metric, "value": difference, "status": check},
        "orderDifferences": outcome["order_differences"], "exploratory": exploratory,
        **paths,
    }
    if not exploratory:
        item["tolerance"] = 0
    return scenario, item


def selection_output(record, context):
    """Check selected columns and axis against the archived held-out data."""
    (output,) = record["result"]["outputs"]
    block = record["dataset"]["evaluate"]
    columns = output["selected_columns"]
    if (output["name"] != "selected-spectra" or output["sample_ids"] != block["sample_ids"]
            or not columns or columns != sorted(set(columns))
            or any(not isinstance(col, int) or col < 0 or col >= len(block["axis"]) for col in columns)
            or output["selected_axis_unit"] != block["axis_unit"]
            or output["selected_axis"] != [block["axis"][col] for col in columns]
            or output["values"] != [[row[col] for col in columns] for row in block["x"]]):
        raise ValueError(f"{context}: invalid held-out spectral projection")
    return output


def selection_libraries(directory, method, case, reference, sdk, node):
    """Third-party rows of one case. Language, package and version are read from each archive's execution receipt."""
    identifier = path_key(case["id"])
    context = f"{method}/{identifier}"
    rows, links, comparisons = [], [], []
    for run in case.get("runs", []):
        if run["role"] != "third_party":
            continue
        alternative = run["runtime"]["alternative"]
        route = f"python-third-party-{alternative}"
        filename = f"{route}.n4a"
        if run["id"] != route or run["archive"] != f"{identifier}/{filename}":
            raise ValueError(f"{context}: unmatched alternate selector path")
        record = read_archive(directory / identifier / filename, sdk, node)
        metadata = record["run"]
        runtime = metadata["runtime"]
        recipe = record["recipe"]
        step = recipe["pipeline"][0]
        identity = alternative_identity(method, recipe, runtime)
        if identity is None:
            raise ValueError(f"{context}: {hosted_refusal(recipe, runtime, 'third_party', method)}")
        if ((metadata["method"], metadata["scenario"], metadata["role"]) != (method, identifier, "third_party")
                or runtime != run["runtime"]
                or record["datasetSha256"] != reference["datasetSha256"]
                or recipe["profile"] != reference["recipe"]["profile"]
                or graph_shape(recipe, "test") != graph_shape(reference["recipe"], "test")
                or (step["method"], step["operand"], step["alternative"], step["operator"])
                != (method, "third_party", alternative, identity["symbol"])):
            raise ValueError(f"{context}: unmatched alternate selector archive")
        output = selection_output(record, context)
        difference = compare_selection(output, reference["result"]["outputs"][0])
        # A stock score ranked by the harness carries its scores: the receipt must agree with both archived selections.
        check = score_check(
            identity["scoreReceipt"], output["selected_columns"], reference["result"]["outputs"][0]["selected_columns"]
        ) if "scoreReceipt" in identity else None
        rows.append(alternative_row(identity, difference["membership_differences"], check))
        links.append({
            "path": f"{method}/{identifier}/{filename}", "label": f"{identity['name']} SDK archive",
            "sha256": record["sha256"],
        })
        comparisons.append({"route": route, "status": "informational", "different_columns": difference["different_columns"]})
    if len({row["symbol"] for row in rows}) != len(rows):
        raise ValueError(f"{context}: duplicate alternate selector")
    return rows, links, comparisons


def selection_pair(directory, method, case, sdk, node):
    """Project verified held-out feature selections into the preview catalog."""
    identifier = path_key(case["id"])
    records, outputs, operands, paths = {}, {}, {}, {}
    for role, field in (("binding", "native"), ("reference", "reference")):
        filename = f"python-{role}.n4a"
        record = read_archive(directory / identifier / filename, sdk, node)
        if (record["run"]["method"], record["run"]["scenario"], record["run"]["role"]) != (method, identifier, role):
            raise ValueError(f"{method}/{identifier}: unmatched {role} archive")
        output = selection_output(record, f"{method}/{identifier}")
        records[role] = record
        outputs[role] = output
        paths[field] = f"{method}/{identifier}/{filename}"
        runtime = record["run"]["runtime"]
        recipe = record["recipe"]
        symbol = recipe["pipeline"][0]["operator"]
        if role == "binding":
            operands[field] = {
                "name": "n4m (Python SDK)", "symbol": symbol, "version": runtime["methods_version"],
                "language": "Python", "status": "measured",
                "note": f"nirs4all {runtime['sdk_version']} · Python {runtime['python']}",
            }
        elif recipe["profile"] == PROFILE:
            # An R adapter hosted by the Python SDK: the identity is the R package the receipt proves, not the host.
            identity = reference_identity(recipe, runtime)
            if identity is None:
                raise ValueError(f"{method}/{identifier}: {hosted_refusal(recipe, runtime)}")
            operands[field] = {**{key: value for key, value in identity.items() if key != "statement"}, "status": "measured"}
        else:
            # An in-process Python library: the receipt names the package and its installed version.
            versions = runtime["reference_versions"]
            package = "scipy" if "scipy" in versions else "scikit-learn"
            operands[field] = {
                "name": "SciPy" if package == "scipy" else package, "symbol": symbol,
                "version": versions[package], "language": "Python", "status": "measured",
                "note": f"nirs4all {runtime['sdk_version']} · Python {runtime['python']}",
            }

    if records["binding"]["datasetSha256"] != records["reference"]["datasetSha256"]:
        raise ValueError(f"{method}/{identifier}: selector inputs differ")
    profile = records["binding"]["recipe"]["profile"]
    if profile != records["reference"]["recipe"]["profile"]:
        raise ValueError(f"{method}/{identifier}: selector comparison profiles differ")
    outcome = compare_selection(outputs["binding"], outputs["reference"])
    libraries, library_archives, library_comparisons = selection_libraries(
        directory, method, case, records["reference"], sdk, node
    )
    if case["comparisons"] != [outcome, *library_comparisons]:
        raise ValueError(f"{method}/{identifier}: selector comparison disagrees with archive outputs")
    check = "pass" if outcome["passed"] else "fail"
    metric = "Different selected columns"
    difference = outcome["membership_differences"]
    operands["native"].update(referenceCheck=check,
                              referenceDelta={"metric": metric, "value": difference, "tolerance": 0})
    scenario = {
        "id": identifier, "label": identifier, "comparisonProtocol": profile,
        "status": check, **operands, "libraries": libraries, "variants": [],
        "basisNote": "Fit on calibration rows, then compare selected columns and held-out projection by sample ID.",
    }
    item = {
        "id": identifier, "label": identifier, "kind": "selection", "language": "Python",
        "comparison": {"metric": metric, "value": difference, "status": check}, "tolerance": 0, **paths,
    }
    if library_archives:
        item["libraryArchives"] = library_archives
    return scenario, item


def extend_selection_archives(staged, source, previous, incoming):
    """Append fresh stock alternatives to a selector receipt without replacing its measured routes."""
    identifier = incoming["id"]
    runs, comparisons = previous["runs"], previous["comparisons"]
    added = incoming["runs"][len(runs):]
    if (previous != {**incoming, "runs": incoming["runs"][:len(runs)],
                    "comparisons": incoming["comparisons"][:len(comparisons)]}
            or any(run["role"] != "third_party" for run in added)
            or len(incoming["comparisons"]) != len(comparisons) + len(added)):
        raise ValueError(f"{identifier}: the selector extension changes an existing comparison")
    for run in runs:
        relative = run["archive"]
        if sha256((staged / relative).read_bytes()).digest() != sha256((source / relative).read_bytes()).digest():
            raise ValueError(f"{identifier}: the selector extension changes {relative}")
    for run in added:
        relative = run["archive"]
        with (source / relative).open("rb") as archive, (staged / relative).open("xb") as target:
            shutil.copyfileobj(archive, target)


def retention_pair(directory, method, case, sdk, node):
    """Project verified calibration masks and retained identities into the preview catalog."""
    identifier = path_key(case["id"])
    records, outputs, operands, paths = {}, {}, {}, {}
    for role, field in (("binding", "native"), ("reference", "reference")):
        filename = f"python-{role}.n4a"
        record = read_archive(directory / identifier / filename, sdk, node)
        if (record["run"]["method"], record["run"]["scenario"], record["run"]["role"]) != (method, identifier, role):
            raise ValueError(f"{method}/{identifier}: unmatched {role} archive")
        (output,) = record["result"]["outputs"]
        candidates = record["dataset"]["fit"]["sample_ids"]
        if (output["name"] != "calibration-keep-mask" or output["input_partition"] != "fit"
                or output["sample_ids"] != candidates or len(output["values"]) != len(candidates)
                or not all(type(keep) is bool for keep in output["values"])
                or output["retained_ids"] != [key for key, keep in zip(candidates, output["values"], strict=True) if keep]):
            raise ValueError(f"{method}/{identifier}: invalid calibration mask")
        records[role] = record
        outputs[role] = output
        paths[field] = f"{method}/{identifier}/{filename}"
        runtime = record["run"]["runtime"]
        if role == "binding":
            name, release = "n4m (Python SDK)", runtime["methods_version"]
        else:
            name, release = "NumPy", runtime["reference_versions"]["numpy"]
            if method == "filters.y_outlier":
                name = "NumPy and SciPy"
                release += f" / {runtime['reference_versions']['scipy']}"
        operands[field] = {
            "name": name, "symbol": record["recipe"]["pipeline"][0]["operator"],
            "version": release, "language": "Python", "status": "measured",
            "note": f"nirs4all {runtime['sdk_version']} · Python {runtime['python']}",
        }

    if records["binding"]["datasetSha256"] != records["reference"]["datasetSha256"]:
        raise ValueError(f"{method}/{identifier}: filter inputs differ")
    outcome = compare_retention(outputs["binding"], outputs["reference"])
    (comparison,) = case["comparisons"]
    if comparison != outcome:
        raise ValueError(f"{method}/{identifier}: calibration mask comparison disagrees with archive outputs")
    check = "pass" if outcome["passed"] else "fail"
    metric = "Different retained sample assignments"
    difference = outcome["membership_differences"]
    operands["native"].update(referenceCheck=check,
                              referenceDelta={"metric": metric, "value": difference, "tolerance": 0})
    scenario = {
        "id": identifier, "label": identifier, "comparisonProtocol": "python-sdk-calibration-exclusion-v1",
        "status": check, **operands, "libraries": [], "variants": [],
        "basisNote": "Compare the SDK's retained calibration sample IDs and exact keep masks.",
    }
    item = {
        "id": identifier, "label": identifier, "kind": "retention", "language": "Python",
        "comparison": {"metric": metric, "value": difference, "status": check}, "tolerance": 0, **paths,
    }
    return scenario, item


R_PREDICTIONS = {
    "CPPLS": ("pls", "cppls"), "SparseSIMPLS": ("spls", "spls"), "OPLS": ("ropls", "opls"),
    "BaggingPLS": ("pls", "simpls.fit"), "RandomSubspacePLS": ("pls", "simpls.fit"),
    "BoostingPLS": ("pls", "simpls.fit"), "StandardizedMBPLS": ("multiblock", "mbpls"),
    "MIRPLS": ("pls", "simpls.fit"), "PLSGLM": ("plsRglm", "plsRglm"),
    "FusedSparsePLS": ("pls", "simpls.fit"), "GroupSparsePLS": ("sgPLS", "gPLS"),
    "RobustPLS": ("chemometrics", "prm"), "MeanFilledSIMPLS": ("pls", "plsr"),
}


def prediction_operand(record, role):
    """Use the verified recipe and runtime to identify a measured prediction operand."""
    recipe = record["recipe"]
    node = recipe["pipeline"][-1]
    runtime = record["run"]["runtime"]
    if "call" in node:
        name, version = node["library"], node["library_version"]
        if runtime.get("library") != name or runtime.get("library_version") != version:
            raise ValueError(f"Recorded prediction library differs from the declared call {node['call']!r}")
        return {"name": name, "symbol": node["call"], "version": version, "language": recipe["language"],
                "status": "measured", "note": f"{runtime['sdk']} {runtime['sdk_version']} · {recipe['language']} {runtime['language_version']}"}
    if role == "native" and recipe["language"] == "JavaScript":
        if runtime.get("entrypoint") not in WASM_ENTRYPOINTS or "class" not in node:
            raise ValueError("Invalid Core WASM prediction route")
        return {"name": "n4m (Core WASM SDK)", "symbol": node["class"], "language": "JavaScript",
                "status": "measured", "version": runtime["methods_version"],
                "note": f"Core {runtime['sdk_version']} · {runtime['entrypoint']}"}
    symbol = node["operator"]
    prefix, _, operator = symbol.rpartition(".")
    language = recipe["language"]
    staged_control = (
        symbol == "dag_ml.execute_staged_selection_json"
        and record["run"]["method"] in {"aom_pop.aom_chain_screen_refit", "aom_pop.aom_staged_chain_campaign"}
        and node.get("qualification_route") == "standalone-owner-conformance"
        and runtime.get("entrypoint") == symbol
    )
    if role == "native" or runtime.get("evidence_basis") == "standalone-owner-conformance" or staged_control:
        name = "n4m (Python SDK)" if role == "native" else "Standalone Methods control"
        if staged_control:
            name = "Standalone DAG and Methods control"
        version = runtime["methods_version"]
    elif prefix == "r_reference":
        name, operator = R_PREDICTIONS[operator]
        version, language = runtime["r_latent_reference"][name], "R"
    elif prefix == "kernlab_pls_reference":
        name, operator, language = "kernlab and pls", "kernelMatrix + plsr", "R"
        versions = runtime["r_kernel_reference"]
        version = f"kernlab {versions['kernlab']} / pls {versions['pls']}"
    elif prefix == "octave_reference" and operator == "ECR":
        name, operator, language = "libPLS", "ecr", "Octave"
        version = f"1.95 / Octave {runtime['octave']}"
    elif prefix == "diplslib":
        name, version = "diPLSlib", runtime["diplslib"]
    elif prefix in {"numpy", "numpy_reference"}:
        name, version = "NumPy", runtime["numpy"]
    elif prefix.startswith("sklearn"):
        name, version = "scikit-learn", runtime["scikit_learn"]
    else:
        raise ValueError(f"Unidentified prediction reference {symbol!r}")
    return {"name": name, "symbol": operator, "version": version, "language": language,
            "status": "measured", "note": f"Recorded recipe operator {symbol}"}


def verify_prediction_pair(source, method, case, scenario, sdk, node):
    label = f"{method}/{case['id']}"
    paths = [Path(case[role]) for role in ("native", "reference")]
    if (any(path.is_absolute() or path.suffix != ".n4a" or path.parts[0] != method
            or ".." in path.parts for path in paths) or paths[0].parent != paths[1].parent):
        raise ValueError(f"Invalid prediction archive paths for {label}")
    opened = open_archives([source / path for path in paths], sdk, node)
    native, reference = (opened[(source / path).resolve()] for path in paths)
    archive_scenario = case.get("archiveScenario", case["id"])
    if (any((record["run"]["method"], record["run"]["scenario"]) != (method, archive_scenario)
            for record in (native, reference)) or native["datasetSha256"] != reference["datasetSha256"]
            or native["run"]["role"] not in {"binding", "methods"} or reference["run"]["role"] != "reference"):
        raise ValueError(f"Mismatched paired prediction archives for {label}")
    evaluation = native["dataset"]["evaluate"]
    predictions = []
    for role, record in (("native", native), ("reference", reference)):
        (output,) = record["result"]["outputs"]
        if output["name"] != "prediction" or output["sample_ids"] != evaluation["sample_ids"]:
            raise ValueError(f"{label}: incompatible ordered prediction outputs")
        values, observed = align_outputs(output["values"], evaluation["y"])
        score = scenario[role].get("score")
        if score and (score["metric"] != "Held-out RMSE" or
                      not math.isclose(score["value"], rmse(values, observed), rel_tol=1e-12, abs_tol=0)):
            raise ValueError(f"{label}: held-out score does not match the archive")
        predictions.append(values)
    left, right = align_outputs(*predictions)
    maximum = float(np.max(np.abs(left - right)))
    comparison = case["comparison"]
    tolerance = case["tolerance"]
    if comparison["metric"] == "rmse_rel":
        metric = "Relative RMSE"
        replay = reference_parity(left, right, tolerance)
        value, passed = replay.rmse_rel, replay.ok
    elif comparison["metric"] == "max_abs":
        metric = "Maximum absolute error"
        value, passed = maximum, maximum <= tolerance
    else:
        raise ValueError(f"{label}: unsupported prediction comparison metric")
    delta = scenario["native"]["referenceDelta"]
    status = "pass" if passed else "fail"
    if (not math.isclose(value, comparison["value"], rel_tol=1e-12, abs_tol=0)
            or not math.isclose(value, delta["value"], rel_tol=1e-12, abs_tol=0)
            or maximum != comparison["max_absolute_difference"]
            or comparison["status"] != status or scenario.get("status", status) != status
            or scenario["native"]["referenceCheck"] != status
            or not math.isfinite(tolerance) or tolerance < 0
            or tolerance != comparison["tolerance"] or tolerance != delta["tolerance"]):
        raise ValueError(f"{label}: prediction verdict or measurements do not match the archives")
    scenario["status"] = status
    delta["metric"] = metric
    for role, record in (("native", native), ("reference", reference)):
        scenario[role].update(prediction_operand(record, role))
    from benchmarks.cross_binding.prediction_library_evidence import (
        prediction_libraries,
    )

    libraries, links = prediction_libraries(source, method, paths[0].parent, reference, sdk, node, case=case)
    if not library_rows_match(libraries, scenario.get("libraries", [])) or links != case.get("libraryArchives", []):
        raise ValueError(f"{label}: third-party prediction rows differ from their archives")
    if libraries and graph_shape(native["recipe"], "learner") != graph_shape(reference["recipe"], "learner"):
        raise ValueError(f"{label}: native and reference recipes differ outside the tested learner")
    verify_prediction_variants(source, paths[0].parent, native, case, scenario, sdk, node)
    return paths[0].parent, archive_scenario


def _build_variants(case, scenario):
    """Split the build rows and archive links from the host rows a later host staging appended to them."""
    rows, links = scenario.get("variants", []), case.get("variantArchives", [])
    if len(rows) != len(links):
        return rows, links  # unpaired: the build comparison below refuses them as recorded
    pairs = [(row, link) for row, link in zip(rows, links, strict=True) if row.get("implementationType") != "binding"]
    return [row for row, _ in pairs], [link for _, link in pairs]


def verify_prediction_variants(source, directory, portable, case, scenario, sdk, node):
    """Verify every build archive beside a prediction primary against it.

    A build archive of a prediction pair pins the portable archive's build and variant tolerance. An
    archive replay (``archive-replay-v1``) replays a primary sealed earlier: it names the primary by
    SHA-256, keeps its owner and SDK identity (read with `replay_identity`) and compares at the
    profile's tolerance, so the primary pins nothing.
    """
    runtime = portable["run"]["runtime"]
    tolerance = runtime.get("variant_tolerance")
    recorded_rows, recorded_links = _build_variants(case, scenario)
    if tolerance is None and not (recorded_links or recorded_rows or CONFORMANCE in case):
        return
    present = [(build, directory / f"python-{build}.n4a") for build in BUILDS if build != PORTABLE]
    present = [(build, path) for build, path in present if (source / path).is_file()]
    opened = open_archives([source / path for _, path in present], sdk, node)
    replays = {build: opened[(source / path).resolve()]["run"]["runtime"].get(CONFORMANCE_PROFILE) == REPLAY
               for build, path in present}
    if not (present and all(replays.values())):
        require_build(runtime, PORTABLE)
        if (runtime["build_profile"] != PORTABLE or not isinstance(tolerance, (int, float))
                or not math.isfinite(tolerance) or tolerance < 0):
            raise ValueError(f"{directory}: invalid portable build or variant tolerance")
    rows, links, conformance = [], [], []
    fingerprints = {replay_identity(runtime)["native_library_sha256"]}
    for build, path in present:
        candidate = opened[(source / path).resolve()]
        run = candidate["run"]
        build_runtime = run["runtime"]
        require_build(build_runtime, build)
        device = build_runtime.get("cuda_device")
        if build == "cuda-on" and replays[build] and not device:
            raise ValueError(f"{path}: CUDA archive replay requires a physical device identity")
        if device and (
            build != "cuda-on"
            or build_runtime["cuda_visible_devices"] != device["uuid"]
            or (not replays[build] and not run["scenario"].endswith(f"-device-{device['index']}"))
            or not re.fullmatch(r"[0-9]+\.[0-9]+", device["compute_capability"])
        ):
            raise ValueError(f"{path}: invalid CUDA device identity")
        fingerprint = build_runtime["native_library_sha256"]
        try:
            require_same_scope(build, candidate, portable)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from None
        if fingerprint in fingerprints or not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
            raise ValueError(f"{path}: build archive differs in its input, recipe or runtime")
        fingerprints.add(fingerprint)
        calls = build_runtime["backend_dispatch"]
        if calls and (
            not re.fullmatch(r"[a-f0-9]{64}", build_runtime["auditor_sha256"])
            or any(not re.fullmatch(r"[a-f0-9]{64}", call["provider_sha256"]) for call in calls)
        ):
            raise ValueError(f"{path}: dispatch receipt lacks a provider or witness fingerprint")
        try:
            if replays[build]:
                row = build_row(build, path.as_posix(), candidate, portable)
            else:
                check = compare_build_outputs(candidate["result"], portable["result"], tolerance, build, PORTABLE)
                row = conformance_row(build, path.as_posix(), candidate["sha256"], portable["sha256"], check)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from None
        # Every present build archive is verified; only observed dispatch or a failure is displayed.
        conformance.append(row)
        shown = variant_display(build_runtime, row["comparison"])
        if shown:
            rows.append(shown)
            links.append({"label": f"{shown['name']} SDK archive", "path": path.as_posix()})
    # Independent campaigns can append CUDA and CPU rows in either order. The
    # displayed measured row must still agree with its own archive link.
    if (len(recorded_rows) != len(recorded_links)
            or sorted(zip(rows, links, strict=True), key=lambda pair: pair[1]["path"])
            != sorted(zip(recorded_rows, recorded_links, strict=True), key=lambda pair: pair[1]["path"])):
        raise ValueError(f"{directory}: variant rows or archive links disagree with the recorded runs")
    if CONFORMANCE in case and not rows_agree(conformance, case[CONFORMANCE]):
        raise ValueError(f"{directory}: build conformance records disagree with the archived builds")


CLASSIFICATION_NAMES = {
    "models.classification.pls_lda": "PLS-LDA",
    "models.classification.pls_qda": "PLS-QDA",
    "models.classification.pls_logistic": "PLS logistic",
    "models.sparse.sparse_pls_da": "Sparse PLS-DA",
}


def classification_pair(directory, method, case, sdk, node):
    """Project verified SDK class labels and the named matching output into the catalog."""
    identifier = path_key(case["id"])
    records, operands, paths = {}, {}, {}
    for role, field in (("binding", "native"), ("reference", "reference")):
        filename = f"python-{role}.n4a"
        record = read_archive(directory / identifier / filename, sdk, node)
        if (record["run"]["method"], record["run"]["scenario"], record["run"]["role"]) != (method, identifier, role):
            raise ValueError(f"{method}/{identifier}: unmatched {role} archive")
        records[role] = record
        paths[field] = f"{method}/{identifier}/{filename}"
        runtime = record["run"]["runtime"]
        versions = runtime.get("reference_versions", {})
        if role == "binding":
            name, release = "n4m (Python SDK)", runtime["methods_version"]
        elif "R" in versions:
            name, release = "R pls and MASS", f"{versions['pls']} / {versions['MASS']}"
        elif "scipy" in versions:
            name, release = "SciPy", versions["scipy"]
        else:
            name, release = "NumPy", versions["numpy"]
        operands[field] = {
            "name": name, "symbol": record["recipe"]["pipeline"][-1]["operator"],
            "version": release, "language": "R" if role == "reference" and "R" in versions else "Python",
            "status": "measured", "note": f"nirs4all {runtime['sdk_version']} · Python {runtime['python']}",
        }
        if role == "reference":
            expose_discriminant_reference(operands[field], method, record["recipe"], runtime)
            expose_port_control(operands[field], method, record["recipe"])

    binding, reference = records["binding"], records["reference"]
    if binding["datasetSha256"] != reference["datasetSha256"]:
        raise ValueError(f"{method}/{identifier}: classifier inputs differ")
    ids = binding["dataset"]["evaluate"]["sample_ids"]
    classes = binding["dataset"]["classes"]
    left, right = (row["result"]["outputs"] for row in (binding, reference))
    if (len(left) not in {1, 2} or left[0]["name"] != "prediction_labels"
            or any(output["sample_ids"] != ids or output["classes"] != classes for output in left)):
        raise ValueError(f"{method}/{identifier}: invalid classifier output identity")
    tolerance = case["comparisons"][-1].get("atol", 0)
    outcome = compare_classification(left, right, tolerance)
    if outcome != case["comparisons"]:
        raise ValueError(f"{method}/{identifier}: classification comparisons disagree with archive outputs")
    check = "pass" if all(item["passed"] for item in outcome) else "fail"
    metric = "Different predicted class labels"
    difference = outcome[0]["different_labels"]
    operands["native"].update(referenceCheck=check,
                              referenceDelta={"metric": metric, "value": difference, "tolerance": 0})
    if len(outcome) == 2:
        observation = outcome[1]["field"].replace("_", " ")
        delta = outcome[1]["maximum_absolute_difference"]
        operands["native"]["note"] += (
            f" · Maximum absolute {observation} difference {delta:.6g} (tolerance {tolerance:.6g})"
        )
    scenario = {
        "id": identifier, "label": identifier, "comparisonProtocol": "python-sdk-classification-v1",
        "status": check, **operands, "libraries": [], "variants": [],
        "basisNote": "Compare held-out class labels and any declared per-class output in the recorded class order.",
    }
    item = {
        "id": identifier, "label": identifier, "kind": "classification", "language": "Python",
        "comparison": {"metric": metric, "value": difference, "status": check},
        "classOutputs": outcome, "tolerance": 0, **paths,
    }
    return scenario, item


def reproject_classification_reference(stage, method, case, indexed, projected, sdk, node):
    """Reapply an adopted reference after verifying the original classifier projection."""
    if method == LOGISTIC and case["reference"] == f"{method}/{case['id']}/{CHAIN_RUN_ID}.n4a":
        receipt = case.get("cppNative") or {}
        cpp = f"{method}/{case['id']}/native-cpp/cpp-sdk-method.n4a"
        if receipt.get("archive") != cpp:
            raise ValueError(f"{method}/{case['id']}: missing matching C++ archive for the adopted classifier reference")
        verified_reference_chain(stage, indexed, projected, stage / case["reference"], stage / cpp,
                                 sdk, node, cpp_receipt=receipt)


DIAGNOSTIC_METHOD_NAMES = {
    "aom_pop.aom_chain_scores": "AOM explicit-chain batch scores",
    "aom_pop.linear_ridge_grid": "Linear Ridge grid preparation",
    "models.heads.pls_cox": "PLS-Cox",
    "diagnostics.explain.model_agnostic": "Model-agnostic explanations",
    "diagnostics.hdbscan": "HDBSCAN",
    "model_selection.normalize_loss": "Loss normalization",
    "utilities.finite_column_quantiles": "Finite column quantiles",
    "utilities.signal_type_detector": "Signal type detector",
    "diagnostics.explain.tree_shap": "TreeSHAP",
    "diagnostics.preflight_qualification": "Preflight qualification",
    "model_selection.fanova": "Functional ANOVA",
    "model_selection.mixed_effects": "Mixed effects",
}
DIAGNOSTIC_PROFILE = "python-sdk-diagnostics-v1"


def diagnostic_pair(directory, method, case, sdk, node):
    """Project verified named arrays from the same Python SDK extension recipe."""
    identifier = path_key(case["id"])
    records, operands, paths, digests = {}, {}, {}, {}
    for role, field in (("binding", "native"), ("reference", "reference")):
        filename = f"python-{role}.n4a"
        record = read_archive(directory / identifier / filename, sdk, node)
        if ((record["run"]["method"], record["run"]["scenario"], record["run"]["role"])
                != (method, identifier, role)
                or record["recipe"]["profile"] != DIAGNOSTIC_PROFILE
                or record["recipe"]["language"] != "Python"
                or record["recipe"]["engine"] not in IN_N4A_SDK_ENGINES):
            raise ValueError(f"{method}/{identifier}: unmatched {role} diagnostic archive")
        records[role] = record
        paths[field] = f"{method}/{identifier}/{filename}"
        digests[field] = record["sha256"]
        if role == "reference":
            operands[field] = diagnostic_reference_measurement(record)
            continue
        runtime = record["run"]["runtime"]
        [operator] = record["recipe"]["pipeline"]
        operands[field] = {
            "name": operator["implementation"],
            "symbol": operator["operator"],
            "version": runtime["methods_version"],
            "language": "Python",
            "status": "measured",
            "note": f"nirs4all {runtime['sdk_version']} · registered diagnostic controller",
        }
    binding, reference = records["binding"], records["reference"]
    if binding["datasetSha256"] != reference["datasetSha256"]:
        raise ValueError(f"{method}/{identifier}: diagnostic test inputs differ")
    [left], [right] = (record["result"]["outputs"] for record in (binding, reference))
    if method == "models.heads.pls_cox":
        dataset = binding["dataset"]
        ids = dataset["evaluate"]["sample_ids"]
        if (
            dataset["fit"]["target_columns"] != ["survival_time", "event_observed"]
            or "y" in dataset["evaluate"]
            or left.get("field_sample_ids") != {"linear_risk": ids}
            or right.get("field_sample_ids") != {"linear_risk": ids}
        ):
            raise ValueError(f"{method}/{identifier}: invalid survival or risk axes")
    outcome = compare_diagnostic_outputs(left, right)
    if outcome != case["comparisons"]:
        raise ValueError(f"{method}/{identifier}: diagnostic checks differ from archive outputs")
    difference = sum(row["status"] != "pass" for row in outcome)
    check = "fail" if difference else "pass"
    expected_refusal = (method == "model_selection.normalize_loss"
                        and set(left["fields"]) == set(right["fields"]) == {"status"})
    metric, tolerance = "Diagnostic fields outside their tolerance", 0
    if expected_refusal:
        metric = "Refusal status mismatches"
    elif method == "models.heads.pls_cox":
        (risk,) = outcome
        metric, difference, tolerance = risk["field"], risk["measured_difference"], risk["rtol"]
    elif method == "aom_pop.aom_chain_scores":
        score = next(row for row in outcome if row["field"] == "cv_rmse")
        metric, difference, tolerance = "Maximum absolute CV RMSE difference", score["max_absolute_error"], score["atol"]
    elif method == "aom_pop.linear_ridge_grid":
        actual, expected = (diagnostic_fields(record)["alphas"] for record in (left, right))
        grid = next(row for row in outcome if row["field"] == "alphas")
        metric, difference, tolerance = "Maximum relative Ridge strength difference", float((abs(actual - expected) / expected).max()), grid["rtol"]
    operands["native"]["referenceCheck"] = check
    if expected_refusal:
        operands["native"]["outcome"] = "expected_refusal"
    else:
        operands["native"]["referenceDelta"] = {"metric": metric, "value": difference, "tolerance": tolerance}
    scenario = {
        "id": identifier, "label": identifier, "comparisonProtocol": DIAGNOSTIC_PROFILE,
        "status": check, **operands, "libraries": [], "variants": [],
        "basisNote": (
            "Both alternatives fit observed survival time and event indicators on the calibration rows. "
            "The comparison uses only paired linear risk scores on the same held-out rows."
            if method == "models.heads.pls_cox"
            else "Both alternatives ran through a registered Python SDK controller. "
                 "Each field uses its declared comparison and tolerance."
        ),
    }
    if method == "aom_pop.aom_chain_scores":
        scenario["evidenceBasis"] = "analytical-witness"
        scenario["basisNote"] = (
            "Independent centered Ridge fits on each supplied calibration fold control the two "
            "explicit chains and both candidate strengths. Candidate identities and empty fitted "
            "outputs are checked exactly in both SDK alternatives."
        )
    elif method == "aom_pop.linear_ridge_grid":
        scenario["evidenceBasis"] = "analytical-witness"
        scenario["basisNote"] = (
            "The independent population-variance formula checks the raw training trace, its "
            "positive floor and all fifty Ridge strengths in their declared order."
        )
    elif expected_refusal:
        scenario["basisNote"] = (
            "This input checks the loss domain. A passing result means the native method and "
            "the independent NumPy check both reject it as an invalid argument."
        )
    item = {
        "id": identifier, "label": identifier, "kind": "diagnostics", "language": "Python",
        "comparison": {"metric": metric, "value": difference, "status": check},
        "diagnosticFields": outcome, "archiveSha256": digests, "tolerance": tolerance, **paths,
    }
    return scenario, item


def stage_predictions(source, stage, catalog, sdk, node):
    methods = json.loads((source / "index.json").read_bytes())
    for key, entry in methods.items():
        method = path_key(key)
        target = catalog.setdefault(method, {"name": entry["name"], "scenarios": [], "cases": []})
        existing_ids = {case["id"] for case in target["cases"]}
        scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
        if len(scenarios) != len(entry["scenarios"]) or set(scenarios) != {case["id"] for case in entry["cases"]}:
            raise ValueError(f"{method}: prediction archive index has inconsistent scenarios")
        for case in entry["cases"]:
            if case["id"] in existing_ids or case.get("kind") not in {None, "prediction"}:
                raise ValueError(f"Invalid or duplicate prediction scenario for {method}/{case['id']}")
            directories, archive_scenario = verify_prediction_pair(source, method, case, scenarios[case["id"]], sdk, node)
            shutil.copytree(source / directories, stage / directories)
            target["cases"].append({**case, "archiveScenario": archive_scenario})
            existing_ids.add(case["id"])
        target["scenarios"].extend(entry["scenarios"])


def verify_preview_results(stage, catalog, sdk, node, executor):
    def has_observation_builds(case):
        return case.get("kind") in {"spectra", "stack"} and case.get(CONFORMANCE) and "matchedReceipt" not in case

    def needs_receipt(case):
        kind = case.get("kind")
        if kind in {None, "prediction"}:
            return False
        return (kind in {"classification", "diagnostics", "stack"} or bool(case.get("libraryArchives"))
                or stack_host_evidence.FIELD in case
                or "diagnosticProcedureHostReceipt" in case
                or (kind == "spectra" and case.get("language") == "JavaScript"))

    def claims():
        for method, entry in catalog.items():
            indexed = {scenario["id"]: scenario for scenario in entry["scenarios"]}
            receipts = {}
            if any((needs_receipt(case) or "spectralHostReceipt" in case or "selectionHostReceipt" in case)
                   and "matchedReceipt" not in case
                   for case in entry["cases"]):
                receipt = json.loads((stage / method / "comparison-index.json").read_bytes())
                receipts = {case["id"]: case for case in receipt["cases"]}
            for case in entry["cases"]:
                if ("matchedReceipt" in case or "spectralHostReceipt" in case or "selectionHostReceipt" in case
                        or retention_publication.FIELD in case
                        or case.get("kind") in {None, "prediction"} or needs_receipt(case)
                        or has_observation_builds(case)):
                    yield method, case, indexed[case["id"]], receipts.get(case["id"])

    def verify(claim):
        method, case, scenario, receipt = claim
        opened = None  # one Core process opens everything this claim reads, then the checks below run on its records
        if has_observation_builds(case):
            path = Path(case["native"])
            primary = open_archives([stage / path], sdk, node)[(stage / path).resolve()]
            verify_prediction_variants(stage, path.parent, primary, case, scenario, sdk, node)
        if stack_host_evidence.FIELD in case:
            rows, links = stack_host_evidence.stack_host_rows(stage, method, case, sdk, node)
            paths = {link["path"] for link in links}
            attached = [(row, link) for row, link in zip(scenario["variants"], case["variantArchives"], strict=True)
                        if link["path"] in paths]
            if attached != list(zip(rows, links, strict=True)):
                raise ValueError(f"{method}/{case['id']}: stack host rows differ from their archives")
            case, scenario = _without_variant_archives(case, scenario, paths)
        if case.get("kind") == "spectra" and (relative := case.get("diagnosticProcedureHostReceipt")):
            expected = f"{method}/{case['id']}/{PROCEDURE_HOST_RECEIPT}"
            if relative != expected:
                raise ValueError(f"{method}/{case['id']}: invalid observation receipt path")
            receipt_hosts = json.loads((stage / relative).read_bytes())
            rows, links = procedure_hosts(stage / method, stage, method, case, receipt_hosts, sdk, node)
            paths = {link["path"] for link in links}
            attached = [(row, link) for row, link in zip(scenario["variants"], case["variantArchives"], strict=True)
                        if link["path"] in paths]
            if attached != list(zip(rows, links, strict=True)):
                raise ValueError(f"{method}/{case['id']}: observation rows differ from their archives")
        if relative := case.get("predictionHostReceipt"):
            expected = (Path(case["native"]).parent / "prediction-hosts.json").as_posix()
            if relative != expected:
                raise ValueError(f"{method}/{case['id']}: invalid prediction host receipt path")
            hosts = json.loads((stage / relative).read_bytes())
            rows, links = archived_prediction_host_rows(stage, method, case, hosts, sdk, node)
            if any(row not in scenario["variants"] for row in rows) or any(
                link not in case["variantArchives"] for link in links
            ):
                raise ValueError(f"{method}/{case['id']}: archived prediction host rows differ from their archives")
        if retention_publication.FIELD in case:
            rows, links = retention_publication.retention_host_rows(stage, case, sdk, node)
            if any(row not in scenario["variants"] for row in rows) or any(
                link not in case["variantArchives"] for link in links
            ):
                raise ValueError(f"{method}/{case['id']}: retention host rows differ from their archives")
            return
        if relative := case.get("selectionHostReceipt"):
            expected = (Path(case["native"]).parent / "selection-hosts.json").as_posix()
            if relative != expected:
                raise ValueError(f"{method}/{case['id']}: invalid selection host receipt path")
            hosts = json.loads((stage / relative).read_bytes())
            opened = open_archives(spectral_archives(stage, method, case, None, hosts), sdk, node)
            rows, links = selection_host_rows(stage, method, case, hosts, sdk, node, opened)
            if any(row not in scenario["variants"] for row in rows) or any(
                link not in case["variantArchives"] for link in links
            ):
                raise ValueError(f"{method}/{case['id']}: selection host rows differ from their archives")
        if relative := case.get("spectralHostReceipt"):
            expected = (Path(case["native"]).parent / "spectral-hosts.json").as_posix()
            if relative != expected:
                raise ValueError(f"{method}/{case['id']}: invalid spectral host receipt path")
            hosts = json.loads((stage / relative).read_bytes())
            wires = host_wires(stage, method, case, hosts)
            pair = None if case.get("matchedReceipt") else receipt
            opened = open_archives(spectral_archives(stage, method, case, pair, hosts), sdk, node, wires)
            rows, links = spectral_host_rows(stage, method, case, hosts, sdk, node, opened)
            staged = zip(scenario["variants"], case["variantArchives"], strict=True)
            attached_paths = {link["path"] for link in links}
            if case.get("matchedReceipt"):
                staged = (item for item in staged if item[1]["path"] in attached_paths)
            elif has_observation_builds(case):
                staged = (item for item in staged if item[0].get("implementationType") != "build")
            if list(staged) != list(zip(rows, links, strict=True)):
                raise ValueError(f"{method}/{case['id']}: spectral host rows differ from their archives")
            (wasm,) = _wasm_replay_links(stage, rows, links, wires) or [None]
            if wasm != case.get("wasmReplay"):
                raise ValueError(f"{method}/{case['id']}: mismatched WASM replay archive")
            if case.get("matchedReceipt"):
                case, scenario = _without_variant_archives(case, scenario, attached_paths)
        if "matchedReceipt" in case:
            verify_staged_matched(stage, method, case, scenario, sdk, node)
            return
        if case.get("kind") in {None, "prediction"}:
            verify_prediction_pair(stage, method, case, scenario, sdk, node)
            return
        if receipt is None and has_observation_builds(case) and not needs_receipt(case):
            return  # the scale/output comparison ran when this observation was staged
        if receipt is None:
            raise ValueError(f"{method}/{case['id']}: missing original comparison receipt")
        if case["kind"] == "classification":
            verified, verified_case = classification_pair(stage / method, method, receipt, sdk, node)
            reproject_classification_reference(stage, method, case, verified_case, verified, sdk, node)
            if relative := case.get("classificationLibraryReceipt"):
                expected = f"{method}/{case['id']}/{CLASSIFICATION_LIBRARY_RECEIPT}"
                if relative != expected:
                    raise ValueError(f"{method}/{case['id']}: invalid classifier library receipt path")
                controls = json.loads((stage / relative).read_bytes())
                rows, links = staged_library_rows(stage, method, case, controls, sdk, node)
                verified["libraries"].extend(rows)
                verified_case["libraryArchives"] = [*verified_case.get("libraryArchives", []), *links]
                if not library_rows_match(verified["libraries"], scenario["libraries"]):
                    raise ValueError(f"{method}/{case['id']}: staged classifier library rows differ from their archives")
                verified["libraries"] = scenario["libraries"]  # locally measured timings may augment library rows
            if (any(case.get(key) != value for key, value in verified_case.items())
                    or scientific_fields(verified) != scientific_fields(scenario)):
                raise ValueError(f"{method}/{case['id']}: staged classification rows differ from their archives")
            return
        if case.get("kind") == "stack":
            verified_scenario, verified_case = stack_pair(stage / method, method, receipt, sdk, node)
            compared = scenario
            if has_observation_builds(case):
                compared = {**scenario, "variants": [row for row in scenario["variants"]
                                                     if row.get("implementationType") != "build"]}
            scenario_matches = all(
                ({key: value for key, value in compared[field].items() if key not in TIMING_FIELDS}
                 if field in {"native", "reference"} else compared[field]) == expected
                for field, expected in verified_scenario.items()
            )
            if not scenario_matches or any(case[key] != value for key, value in verified_case.items()):
                raise ValueError(f"{method}/{case['id']}: stack measurements differ from their archives")
            return
        if case.get("kind") != "diagnostics":
            if case.get("kind") == "selection":
                verified, verified_case = selection_pair(stage / method, method, receipt, sdk, node)
            else:
                opened = opened or open_archives(spectral_archives(stage, method, case, receipt), sdk, node)
                verified, verified_case = spectral_pair(stage / method, method, receipt, sdk, node, opened)
            if (verified_case["comparison"] != case["comparison"]
                    or verified["native"]["referenceDelta"] != scenario["native"]["referenceDelta"]
                    or not library_rows_match(verified["libraries"], scenario["libraries"])
                    or verified_case.get("libraryArchives", []) != case.get("libraryArchives", [])):
                raise ValueError(f"{method}/{case['id']}: comparison rows differ from their archives")
            return
        verified_scenario, verified_case = diagnostic_pair(stage / method, method, receipt, sdk, node)
        if any(case[key] != verified_case[key] for key in ("diagnosticFields", "archiveSha256", "native", "reference")):
            raise ValueError(f"{method}/{case['id']}: staged diagnostic claim differs from its archives")
        if host_path := case.get("diagnosticHostReceipt"):
            if host_path != f"{method}/{case['id']}/{DIAGNOSTIC_HOST_RECEIPT}":
                raise ValueError(f"{method}/{case['id']}: invalid R diagnostic receipt path")
            recorded_host = json.loads((stage / host_path).read_bytes())
            rows, links = diagnostic_hosts(stage / method, stage, method, case, recorded_host, sdk, node)
            staged_rows, staged_links = scenario.get("variants", []), case.get("variantArchives", [])
            if "diagnosticProcedureHostReceipt" in case:
                # The procedure-chart hosts follow the R rows; the receipt below checks them.
                staged_rows, staged_links = staged_rows[:len(rows["variants"])], staged_links[:len(rows["variants"])]
            if (staged_rows != rows["variants"] or scenario.get("libraries") != rows["libraries"]
                    or staged_links != links["variantArchives"]
                    or any(case.get(key) != value for key, value in links.items() if key != "variantArchives")):
                raise ValueError(f"{method}/{case['id']}: staged R diagnostics disagree with their receipt")
            verified_scenario.update(rows)
            verified_case.update(links)
        if procedure_path := case.get("diagnosticProcedureHostReceipt"):
            if procedure_path != f"{method}/{case['id']}/{PROCEDURE_HOST_RECEIPT}":
                raise ValueError(f"{method}/{case['id']}: invalid procedure-chart receipt path")
            recorded_procedure = json.loads((stage / procedure_path).read_bytes())
            rows, links = procedure_hosts(stage / method, stage, method, case, recorded_procedure, sdk, node)
            before = len(verified_scenario["variants"])
            if (scenario["variants"][before:] != rows or scenario["variants"][:before] != verified_scenario["variants"]
                    or case["variantArchives"][before:] != links):
                raise ValueError(f"{method}/{case['id']}: staged procedure-chart hosts disagree with their receipt")
            verified_scenario["variants"] = [*verified_scenario["variants"], *rows]
            verified_case["variantArchives"] = [*verified_case.get("variantArchives", []), *links]
        if MDATOOLS_MONITORING in case:
            mdatools_monitoring_rows(stage, case, sdk, node)
        if DIAGNOSTIC_BOUNDARIES in case:
            diagnostic_boundary_rows(stage, method, case, sdk, node)
        scenario.update(verified_scenario)
        case.update(verified_case)

    for _ in executor.map(verify, claims()):
        pass


def verify_wasm_replay_runtime(stage, catalog, sdk, node, executor, assign=False):
    """Check every WASM replay archive against the runtime packaged for it, as measured and recorded by Core.

    A case that names no runtime replays on ``runtime/``, as before. Registered ``runtimes/<id>/`` copies are
    checked against their registry and files, and with ``assign`` a case measured on one of them is given its
    ``wasmRuntime`` (see ``wasm_replay_runtimes``). Returns the number of cases per runtime.
    """
    paths = list(dict.fromkeys(path for entry in catalog.values() for case in entry["cases"]
                               for path in wasm_replay_runtimes.wasm_archives(case)))
    packaged = wasm_replay_runtimes.load(stage, bool(paths))
    if not paths and not packaged.extras:
        return {}
    recorded = {}

    def read(chunk):
        opened = open_archives([stage / path for path in chunk], sdk, node)
        return {path: opened[(stage / path).resolve()]["run"]["runtime"] for path in chunk}

    for found in executor.map(read, [paths[start:start + ARCHIVE_CHUNK] for start in range(0, len(paths), ARCHIVE_CHUNK)]):
        recorded.update(found)
    return wasm_replay_runtimes.route(catalog, packaged, recorded, assign=assign)


def verify_sdk_numerical_limits(stage, catalog, sdk, node):
    for (method, identifier), limit in SDK_LIMITS.items():
        if method not in catalog:
            continue
        entry = catalog[method]
        case = next((case for case in entry["cases"] if case["id"] == identifier), None)
        if not case:
            continue
        scenario = next(scenario for scenario in entry["scenarios"] if scenario["id"] == identifier)
        scenario.pop("reviewedLimit", None)
        case.pop("reviewedLimit", None)
        if case["comparison"]["status"] != "fail":
            continue
        digest, operator, versions, params, ref_params, atol, bound, note = limit
        binding, reference = (read_archive(stage / case[key], sdk, node) for key in ("native", "reference"))
        b_node, r_node = (row["recipe"]["pipeline"][0] for row in (binding, reference))
        runtime = reference["run"]["runtime"]
        version_match = any(all(runtime.get(key) == value for key, value in pinned.items()) for pinned in versions)
        if (binding["datasetSha256"] != digest or reference["datasetSha256"] != digest
                or b_node["params"] != params or r_node["operator"] != operator or r_node["params"] != ref_params
                or not version_match):
            continue
        receipt = json.loads((stage / method / "comparison-index.json").read_bytes())
        recorded = next(item for item in receipt["cases"] if item["id"] == identifier)
        verdict, replay = spectral_pair(stage / method, method, recorded, sdk, node)
        if verdict["native"]["referenceDelta"] != scenario["native"]["referenceDelta"] or replay["comparison"] != case["comparison"]:
            raise ValueError(f"{method}/{identifier}: reviewed run disagrees with its archived spectra")
        if replay["tolerance"] == atol and atol < replay["comparison"]["value"] <= bound:
            case["reviewedLimit"] = scenario["reviewedLimit"] = note


def stage_local_timings(stage, catalog, machine, sdk, node, executor):
    """Project full SDK call times with explicitly supplied local host provenance."""
    def measure(job):
        method, case, scenario, row, archive = job
        relative = Path(archive)
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != method:
            raise ValueError(f"Invalid timing archive path for {method}/{case['id']}")
        run = read_archive(stage / relative, sdk, node)["run"]
        if (run["method"], run["scenario"]) != (method, case.get("archiveScenario", case["id"])):
            raise ValueError(f"Timing archive does not match {method}/{case['id']}")
        runtime = run["runtime"]
        elapsed, scope = runtime.get("elapsed_ms"), runtime.get("timing_scope")
        if isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and elapsed > 0 and scope:
            return scenario, row, {"milliseconds": elapsed, "timingScope": scope, "statistic": "single run",
                                   "samples": 1, "timingComparable": False}
        return scenario, row, {}

    def jobs():
        for method, entry in catalog.items():
            cases = {case["id"]: case for case in entry["cases"]}
            for scenario in entry["scenarios"]:
                case = cases[scenario["id"]]
                if "matchedReceipt" in case:
                    continue
                for role in ("reference", "native"):
                    if scenario[role].get("milliseconds") is None:
                        yield method, case, scenario, scenario[role], case[role]
                for row, link in zip(scenario.get("libraries", ()), case.get("libraryArchives", ()), strict=True):
                    if row.get("milliseconds") is None:
                        yield method, case, scenario, row, link["path"]

    for scenario, row, timing in executor.map(measure, jobs()):
        if timing:
            row.update(timing)
            scenario["hardware"] = {"source": "local", "cpu": machine}


def stage_replay_timings(stage, catalog, source, sdk, node, executor):
    """Attach replay timings only to the exact Core-verified source observations."""
    receipt = json.loads(source.read_bytes())
    machine = receipt.get("machine")
    platform = receipt.get("platform")
    affinity = receipt.get("cpu_affinity")
    if (receipt.get("schema_version") != 1
            or any(not isinstance(value, str) or not value.strip() for value in (machine, platform))
            or receipt.get("threads") != 1 or receipt.get("warmup_runs") != 1
            or not isinstance(affinity, list) or not affinity
            or any(type(cpu) is not int or cpu < 0 for cpu in affinity)
            or len(set(affinity)) != len(affinity)):
        raise ValueError(f"{source}: invalid local timing receipt")
    hardware = {"source": "local", "cpu": machine, "os": platform, "logicalCpus": len(affinity),
                "threadsPerCell": receipt["threads"], "concurrentCells": 1}
    records = {record["archive"]: record for record in receipt["records"]}
    if not records or len(records) != len(receipt["records"]):
        raise ValueError(f"{source}: missing or duplicate timing records")

    def verify(job):
        method, case, role, scenario, record = job
        path = Path(case[role])
        if path.is_absolute() or ".." in path.parts or path.parts[0] != method:
            raise ValueError(f"{source}: invalid timed archive path {path}")
        evidence = read_archive(stage / path, sdk, node)
        run = evidence["run"]
        if (
            run["method"] != method
            or run["scenario"] != case.get("archiveScenario", case["id"])
            or any(run[key] != record[key] for key in ("method", "scenario", "role"))
            or record["archiveSha256"] != evidence["sha256"]
            or record["datasetSha256"] != evidence["datasetSha256"]
            or any(record["runtime"].get(key) != value for key, value in run["runtime"].items())
            or record["maxSavedDifference"] != 0
        ):
            raise ValueError(f"{source}: replay timing provenance differs from {path}")
        samples, scope = record["samplesMs"], record["scope"]
        if (
            not samples or not isinstance(scope, str) or not scope.strip()
            or any(type(value) not in {int, float} or not math.isfinite(value) or value <= 0 for value in samples)
        ):
            raise ValueError(f"{source}: invalid timing measurements for {path}")
        runtime = record["runtime"]
        r_runtime = (runtime.get("sdk"), runtime.get("sdk_version"), runtime.get("language_version"),
                     runtime.get("sdk_source_sha256"), runtime.get("timing_clock"))
        pairing = (scope, len(samples), r_runtime) if evidence["recipe"]["language"] == "R" and all(r_runtime) else None
        return (method, case["id"]), scenario, role, median(samples), len(samples), scope, pairing

    jobs = []
    for method, entry in catalog.items():
        by_id = {scenario["id"]: scenario for scenario in entry["scenarios"]}
        for case in entry["cases"]:
            for role in ("native", "reference"):
                record = records.pop(case[role], None)
                if record is not None:
                    scenario = by_id[case["id"]]
                    jobs.append((method, case, role, scenario, record))
    if records:
        raise ValueError(f"{source}: unmatched timing archives {sorted(records)}")
    verified = list(executor.map(verify, jobs))
    pairs = defaultdict(dict)
    for key, _, role, _, _, _, pairing in verified:
        pairs[key][role] = pairing
    for key, scenario, role, elapsed, samples, scope, pairing in verified:
        matched = pairing is not None and pairs[key].get("native") == pairs[key].get("reference")
        scenario[role].update(milliseconds=elapsed, timingScope=scope, statistic="median",
                              samples=samples, timingComparable=matched)
        scenario["hardware"] = hardware


MATCHED_RECEIPT = "matched-receipt.json"
MATCHED_SCHEMA = "nirs4all-methods.matched-route-case.v1"
TYPED_CASES = {**FOLD_AND_GENERATED_CASES, "selection": (verify_selection_case, project_selection_case)}
MATCHED_PROTOCOLS = {"prediction": "matched-sdk-prediction-routes-v1", "spectra": "matched-sdk-spectra-routes-v1"}
DELTA_METRICS = {"rmse_rel": "Relative RMSE", "max_abs": "Maximum absolute error",
                 "elementwise_allclose": "Max absolute spectral difference"}


def _delta(comparison, against=""):
    """Display a verified comparison; an elementwise relative rule keeps its value without one bound."""
    metric = DELTA_METRICS[comparison["metric"]] + against
    if comparison["metric"] == "elementwise_allclose":
        delta = {"metric": metric, "value": comparison["max_abs_error"]}
        if comparison["rtol"] == 0:
            delta["tolerance"] = comparison["atol"]
        return delta
    return {"metric": metric, "value": comparison["value"], "tolerance": comparison["tolerance"]}


def _rule(comparison):
    if comparison["metric"] != "elementwise_allclose" or comparison["rtol"] == 0:
        return ""
    return f"elementwise |Δ| ≤ {comparison['atol']:g} + {comparison['rtol']:.3g}·|right operand|"


def _host_note(record):
    runtime, recipe = record["run"]["runtime"], record["recipe"]
    if recipe["language"] == "Python":
        return f"{runtime['sdk']} {runtime['sdk_version']} ({runtime['engine']} engine) · Python {runtime['python']} · NumPy {runtime['numpy']}"
    return f"{runtime['sdk']} {runtime['sdk_version']} · {recipe['language']} {runtime['language_version']}"


def matched_operand(record, role, output):
    """Identify the native or reference SDK pipeline from its verified recipe and runtime."""
    if output == "prediction":
        operand = prediction_operand(record, role)
    else:
        runtime = record["run"]["runtime"]
        symbol = record["recipe"]["pipeline"][0]["operator"]
        if role == "native":
            name, version = "n4m (Python SDK)", runtime["methods_version"]
        else:
            name, key = REFERENCE_PACKAGES[symbol.split(".", 1)[0]]
            version = runtime[key]
        operand = {"name": name, "symbol": symbol, "version": version, "language": record["recipe"]["language"],
                   "status": "measured", "note": f"Recorded recipe operator {symbol}"}
    if "call" not in record["recipe"]["pipeline"][-1]:
        operand["note"] += f" · {_host_note(record)}"
    return operand


def _binding_route(run, record):
    """Name a host binding from the archived recipe and runtime, never from a display label."""
    runtime, recipe = record["run"]["runtime"], record["recipe"]
    language = recipe["language"]
    if language == "JavaScript":
        node = recipe["pipeline"][0]
        return "js_wasm", {
            "name": "Core WASM SDK", "symbol": node["class"], "version": runtime["methods_version"],
            "note": (f"Core {runtime['sdk_version']} · {runtime['entrypoint']} · Node {runtime['node']} · "
                     f"Methods WASM sha256 {runtime['methodsWasmSha256'][:12]}"),
        }
    if language == "Octave":
        capture, replay = runtime["capture"], runtime["replay"]
        if capture["worker_pid"] == replay["worker_pid"] or capture["mex_sha256"] != replay["mex_sha256"]:
            raise ValueError(f"{run['id']}: the Octave replay must run the same MEX in a fresh worker")
        steps = " → ".join(step["methodId"] for step in recipe["pipeline"][0]["steps"])
        dag = f"DAG-ML {runtime['dag_version']}" if runtime.get("dag_version") else "DAG-ML"
        if runtime.get("dag_source_dirty"):
            dag += " with local source changes"
        return "octave", {
            "name": "Octave MEX via DAG-ML", "symbol": steps, "version": capture["methods_version"],
            "note": (f"Octave {capture['octave']} · {dag} · MEX sha256 {capture['mex_sha256'][:12]} · "
                     f"{' then '.join(runtime['entrypoints'])} in separate workers"),
        }
    if language == "Rust":
        linkage = {"rust-core-dynamic-": "rust_dynamic", "rust-core-linked-": "rust_linked"}
        (route,) = (value for prefix, value in linkage.items() if run["id"].startswith(prefix))
        return route, {
            "name": f"Core Rust SDK · {route.removeprefix('rust_')}", "symbol": runtime["execution_api"],
            "version": runtime["native_version"],
            "note": (f"Core {runtime['core_version']} ({runtime['core_revision'][:12]}) · n4m crate "
                     f"{runtime['methods_crate_version']} · harness sha256 {runtime['rust_executable_sha256'][:12]}"
                     + (" · fitted-state replay exact" if runtime.get("fitted_state_replay_exact") else "")),
        }
    if language == "R" and runtime.get("engine") == "nirs4all-r-sdk":
        return "r", {
            "name": "R SDK", "symbol": runtime["execution_api"], "version": runtime["native_version"],
            "note": (f"nirs4all {runtime['sdk_version']} · R {runtime['language_version']} · "
                     f"Methods library sha256 {runtime['native_library_sha256'][:12]}"),
        }
    raise ValueError(f"{run['id']}: no binding route for {language} pipelines")


def _library_row(record, comparison):
    """Display a sealed third-party SDK pipeline compared with the canonical reference archive."""
    runtime, recipe = record["run"]["runtime"], record["recipe"]
    learner = recipe["pipeline"][-1]
    warning = comparison.get("external_warning")
    delta = _delta(comparison)
    if warning:
        delta.pop("tolerance")
    responses = runtime.get("response_pipelines", 1)
    note = (f"{learner['call']} ran in the nirs4all {runtime['sdk_version']} R SDK pipeline controller "
            f"(R {runtime['language_version']}) and refit on the reference archive's calibration rows")
    if window := learner["params"].get("window_size"):
        note += f" · final {window} calibration rows in archived order"
    if responses > 1:
        note += f" · one SDK pipeline per response ({responses}); the PCR scores depend on X only"
    # pls: algorithm; mixOmics: deflation mode; ade4: block inertia option
    variant = next((learner["params"][key] for key in ("method", "mode", "option") if key in learner["params"]), None)
    return {"name": runtime["library"], "symbol": learner["call"] + (f" ({variant})" if variant else ""),
            "version": runtime["library_version"], "language": recipe["language"], "status": "measured",
            "referenceDelta": delta, "referenceCheck": "informational" if warning else comparison["status"],
            "externalWarning": bool(warning), "note": warning or note}


def _build_row(record, comparison, language):
    runtime = record["run"]["runtime"]
    build = runtime["build_profile"]
    label = BUILDS[build][0]
    dispatch = runtime.get("backend_dispatch")
    row = variant_display(runtime, comparison) if isinstance(dispatch, list) and comparison["metric"] == "rmse_rel" else None
    if row is None:
        calls = sorted({call["symbol"] for call in dispatch}) if isinstance(dispatch, list) else []
        note = ("Accelerator dispatch was not traced in this run." if not isinstance(dispatch, list)
                else "Runtime dispatch observed from libn4m during the SDK recipe." if calls
                else "The configured build executed the pipeline. No accelerator calls were observed in this run.")
        row = {"name": f"{label} · {', '.join(calls)}" if calls else f"{label} build",
               "version": runtime["library_revision"][:8], "implementationType": "build", "language": language,
               "status": "measured", "nativeCheck": comparison["status"],
               "nativeDelta": _delta(comparison, " vs portable"), "note": note}
    if rule := _rule(comparison):
        row["note"] += f" Rule: {rule}."
    return row


def _archived_rust_spectra(method, item, native, archived, run, comparison):
    """Check the Rust route and its ordered calibration inputs after sealing."""
    from benchmarks.cross_binding.spectral_replay_evidence import (
        NAMED_AXIS_PROFILE,
        POSITIONAL_PROFILE,
        RUST_NAMED_AXIS_API,
        RUST_NAMED_AXIS_FIT_INPUT,
        RUST_TRANSFORM_API,
        WASM_TERMINAL,
        archived_inputs,
        digest,
        named_axis_inputs,
        positional_inputs,
        verify_named_axis_run,
        verify_positional_run,
    )

    baseline, runtime = native["run"]["runtime"], archived["run"]["runtime"]
    recipe = archived["recipe"]
    linkage = runtime.get("methods_binding_linkage")
    attestation = runtime.get("runtime_attestation", {})
    mapped = attestation.get("library_path")
    source = attestation.get("source_library_path")
    mapping = runtime.get("loaded_libn4m", {})
    paired = native["recipe"]["pipeline"][0].get("controller") == "qualification_paired_calibration"
    named = recipe.get("input_profile") == NAMED_AXIS_PROFILE
    positional = recipe.get("input_profile") == POSITIONAL_PROFILE
    if named != ("axis_basis" in comparison) or (positional and "spectra_axis_basis" in runtime):
        raise ValueError(f"{method}/{item['id']}: incompatible archived Rust spectral replay")
    if positional:
        # Held-out rows of the owner role pipeline's own transform at the width the owner states, no axis claim.
        verify_positional_run(method, native, archived, comparison, WASM_TERMINAL)
        fit_inputs = {}
        inputs = positional_inputs(native["dataset"], native["result"]["outputs"][0])
    elif named:
        # Typed Core spectra: the shared named-axis checks, then the Rust receipt's own evidence below.
        verify_named_axis_run(method, native, archived, comparison, WASM_TERMINAL)
        fit_inputs = {"axis": RUST_NAMED_AXIS_FIT_INPUT}
        inputs = named_axis_inputs(native["dataset"], native["result"]["outputs"][0])
    else:
        fit_inputs = {"X_target": "target_domain rows in fit.sample_ids order by source_sample_ids"} if paired else {}
        inputs = archived_inputs(native["dataset"], paired)
    expected_steps = [
        {"id": "transform", "operator": f"n4m:{method}", "params": native["recipe"]["pipeline"][0].get("params") or {}},
        {"id": "terminal", "operator": WASM_TERMINAL["class"], "params": WASM_TERMINAL["params"]},
    ]
    if (
        comparison["comparison_kind"] != "pipeline_binding_vs_portable"
        or comparison["primary_run"] != comparison["left"]
        or comparison["metric"] != "elementwise_allclose"
        or comparison["atol"] != 0.0 or comparison["rtol"] != 0.0
        or not comparison["right_rounded_to_binary32"]
        or native["result"]["outputs"][0].get("dtype") != "float32"
        or run["role"] != "binding" or run["id"] != f"rust-core-{linkage}-dev-release"
        or linkage not in {"linked", "dynamic"}
        or runtime.get("core_feature") != f"methods-{linkage}"
        or runtime.get("execution_api") != (RUST_NAMED_AXIS_API if named else RUST_TRANSFORM_API)
        or runtime.get("library_revision") != baseline.get("library_revision")
        or runtime.get("build_profile") != "dev-release"
        or runtime.get("native_library_sha256") != baseline.get("native_library_sha256")
        or runtime.get("source_archive_sha256") != native["sha256"]
        or runtime.get("source_dataset_sha256") != native["datasetSha256"]
        or attestation.get("library_sha256") != runtime["native_library_sha256"]
        or attestation.get("linkage") != linkage or not mapped or not source
        or (mapped == source) != (linkage == "linked")
        or mapping.get("before_first_call") != ([source] if linkage == "linked" else [])
        or mapping.get("after_run") != [mapped]
        or not runtime.get("fitted_state_replay_exact")
        or recipe["pipeline"] != expected_steps
        or recipe.get("fit_inputs", {}) != fit_inputs
        or runtime.get("effective_input_raw_f64le_sha256") != {key: digest(value) for key, value in inputs.items()}
        or runtime.get("effective_input_shapes") != {key: list(value.shape) for key, value in inputs.items()}
        or ((named or positional) and runtime.get("calibration_target") != (
            "archived_binary32" if "y" in native["dataset"]["fit"] else "row_ordinal"))
    ):
        raise ValueError(f"{method}/{item['id']}: incompatible archived Rust spectral replay")


ARCHIVE_CHUNK = 16  # archives per Core process: a staged case fits in one, a longer list stays bounded


def open_archives(archives, sdk, node, wires=None):
    """Core-verify archives, at most ``ARCHIVE_CHUNK`` per process, and key the records by resolved path.

    The mapping is immutable and scoped to one batch of the caller, never shared between passes: a later
    pass reopens its own files. A path listed twice is read once. Core still verifies every archive and
    names the one that fails. An archive is Methods-sealed unless ``wires`` (resolved path to wire) says
    its owner sealed it under another wire; the reader then refuses it under any other.
    """
    paths = list(dict.fromkeys(Path(archive).resolve() for archive in archives))
    wires = wires or {}
    opened = {}
    for start in range(0, len(paths), ARCHIVE_CHUNK):
        chunk = paths[start:start + ARCHIVE_CHUNK]
        declared = {"wires": [wires.get(path, METHODS_WIRE) for path in chunk]} if wires else {}
        opened.update(zip(chunk, read_archives(chunk, sdk, node, **declared), strict=True))
    return MappingProxyType(opened)


def host_wires(stage, method, item, hosts):
    """The wire each host run of a claim declares for its sealed archive, by resolved path."""
    wires = {}
    for folder, host in hosts:
        directory = stage / host_directory(method, item, folder)
        for identifier, path in sealed_runs(directory, method, host)[1].items():
            if wire := next(run for run in host["runs"] if run["id"] == identifier).get("wire"):
                wires[path.resolve()] = wire
    return wires


def _wasm_replay_links(stage, rows, links, wires):
    """The archives of a claim that the page replays in WebAssembly: Methods-wire Core WASM runs.

    A sample-augmentation run that Core JS sealed under its own wire is a host SDK row, not a replay of a
    Methods pipeline record, so the page's reader never opens it.
    """
    return [link["path"] for row, link in zip(rows, links, strict=True)
            if row.get("bindingRoute") == "js_wasm" and row.get("browserReplay", True)
            and (stage / link["path"]).resolve() not in wires]


def host_directory(method, item, folder):
    """A host receipt folder, relative to the stage; anything else is refused."""
    directory = Path(folder)
    if directory.is_absolute() or ".." in directory.parts:
        raise ValueError(f"{method}/{item['id']}: invalid build archive directory")
    return directory


def spectral_archives(stage, method, case, receipt, hosts=()):
    """The archives one spectral claim will read, listed only through the checks that admit each of them.

    Nothing is opened here: a host folder, a sealed run or a pair identifier the claim would refuse is
    refused by the same check before the batch is read. Catalog links (``reference``, ``libraryArchives``)
    are never followed; only a host claim's own ``native`` is listed, as the primary it already reads.
    """
    paths = [stage / case["native"]] if hosts else []  # the primary spectral_host_rows reads first
    for folder, host in hosts:
        paths += sealed_runs(stage / host_directory(method, case, folder), method, host)[1].values()
    if receipt is not None:
        identifier, pair, _ = pair_archives(stage / method, receipt)
        paths += [*pair.values(), *(stage / method / library_archive(method, identifier, run)[1]
                                    for run in receipt.get("runs", []) if run["role"] == "third_party")]
    return paths


def _read_primary(archive, sdk, node, opened):
    """The Core-verified record of an archive: the preopened one when given, else read here."""
    key = archive.resolve()
    return opened[key] if opened and key in opened else read_archive(archive, sdk, node)


POSITIONAL_NOTE = (" · Held-out rows of {through} at the output width the owner states, labelled by the archived kind "
                   "and one-based output order only (no axis claim).")


def spectral_host_rows(stage, method, item, hosts, sdk, node, opened=None):
    """Verify spectral replay archives against the exact portable SDK archive.

    ``opened`` maps resolved archive paths to records Core already verified.
    """
    native = _read_primary(stage / item["native"], sdk, node, opened)
    baseline = native["run"]["runtime"]
    route = native["run"].get("id", Path(item["native"]).stem)
    primary = {"dataset_sha256": native["datasetSha256"], "records": {route: native},
               "outputs": {route: native["result"]}}
    rows, links, identities = [], [], set()
    for folder, case in hosts:
        directory = host_directory(method, item, folder)
        verified = verify_host_receipt(stage / directory, method, case, primary, sdk, node, opened)
        for comparison in verified["comparisons"]:
            run = verified["runs"][comparison["host_run"]]
            archived = verified["records"][run["id"]]
            runtime = archived["run"]["runtime"]
            if comparison["comparison_kind"] == "sdk_build_replay_vs_portable":
                build = runtime.get("build_profile")
                if (run["role"] != "variant" or build not in BUILDS or build == PORTABLE
                        or archived["recipe"] != native["recipe"]
                        or runtime.get("library_revision") != baseline.get("library_revision")
                        or any(runtime.get(key) != baseline.get(key) for key in ("python", "numpy", "sdk_git_commit", "sdk_version"))):
                    raise ValueError(f"{method}/{item['id']}: incompatible spectral CPU build replay")
                require_build(runtime, build)
                identity, row = build, _build_row(archived, comparison, "Python")
            elif comparison["comparison_kind"] == GENERATED_ROWS_KIND:
                # Generated rows of a host SDK's own sample-augmentation run, sealed under its owner's wire.
                host = HOSTS_BY_RUN.get((archived.get("wire"), run["id"]))
                if host is None or run["role"] != "binding" or comparison["left"] != route:
                    raise ValueError(f"{method}/{item['id']}: incompatible host SDK augmentation run")
                facts = verify_augmentation_host_run(host, method, native, archived, comparison, route)
                identity, row = augmentation_host_row(archived, facts, comparison, _delta(comparison))
            elif archived["recipe"].get("profile") == row_input_hosts.PROFILE:
                identity, details = row_input_hosts.stage_binding(method, run["id"], native, archived, comparison)
                row = {**details, "implementationType": "binding", "bindingRoute": identity, "status": "measured",
                       "nativeCheck": comparison["status"], "nativeDelta": _delta(comparison)}
            elif archived["recipe"]["language"] == "R":
                from benchmarks.cross_binding.spectral_replay_evidence import (
                    NAMED_AXIS_PROFILE,
                    WASM_TERMINAL,
                    verify_named_axis_run,
                    verify_positional_run,
                )

                recipe = archived["recipe"]
                named = recipe.get("inputProfile") == NAMED_AXIS_PROFILE
                positional = recipe.get("inputProfile") == POSITIONAL_PROFILE
                if (comparison["comparison_kind"] != "pipeline_binding_vs_portable" or run["role"] != "binding"
                        or runtime.get("engine") != "nirs4all-r-sdk"
                        or runtime.get("library_revision") != baseline.get("library_revision")
                        or runtime.get("native_library_sha256") != baseline.get("native_library_sha256")
                        or recipe["pipeline"][0] != {
                            "class": f"n4m:{method}", "params": native["recipe"]["pipeline"][0]["params"]}
                        or comparison["left"] != route or not runtime.get("fitted_state_replay_exact")
                        or named != ("axis_basis" in comparison)):
                    raise ValueError(f"{method}/{item['id']}: incompatible R SDK spectral replay")
                if named:
                    verify_named_axis_run(method, native, archived, comparison, WASM_TERMINAL)
                if positional:
                    verify_positional_run(method, native, archived, comparison, WASM_TERMINAL)
                identity, details = _binding_route(run, archived)
                row = {**details, "language": "R", "implementationType": "binding", "bindingRoute": identity,
                       "status": "measured", "nativeCheck": comparison["status"], "nativeDelta": _delta(comparison)}
                if positional:
                    row["note"] += POSITIONAL_NOTE.format(through="the R SDK nirs4all_preprocess")
                if named:
                    basis = comparison["axis_basis"].removeprefix("archived_").replace("_", " ")
                    row["note"] += (" · Output axis and unit stated by the fitted Methods state through the R SDK "
                                    f"nirs4all_spectral_axis, equal to the archived {basis}.")
            elif archived["recipe"]["language"] in {"Rust", "Octave"}:
                language = archived["recipe"]["language"]
                if language == "Rust":
                    _archived_rust_spectra(method, item, native, archived, run, comparison)
                    named = "axis_basis" in comparison
                    positional = archived["recipe"].get("input_profile") == POSITIONAL_PROFILE
                else:
                    from benchmarks.cross_binding.spectral_replay_evidence import (
                        NAMED_AXIS_PROFILE,
                        verify_octave_named_axis,
                        verify_octave_positional,
                        verify_octave_typed_transform,
                    )

                    named = archived["recipe"].get("inputProfile") == NAMED_AXIS_PROFILE
                    positional = archived["recipe"].get("inputProfile") == POSITIONAL_PROFILE
                    if named != ("axis_basis" in comparison) or named != ("named_axis" in runtime):
                        raise ValueError(f"{method}/{item['id']}: incompatible Octave spectral replay")
                    verify_octave_typed_transform(method, native, archived, run, comparison)
                    if named:
                        verify_octave_named_axis(method, native, archived, comparison)
                    if positional:
                        verify_octave_positional(method, native, archived, comparison)
                identity, details = _binding_route(run, archived)
                row = {**details, "language": language, "implementationType": "binding", "bindingRoute": identity,
                       "status": "measured", "nativeCheck": comparison["status"], "nativeDelta": _delta(comparison)}
                if language == "Rust" and named:
                    row["note"] += (" · Output axis and unit stated by the fitted Methods state through Core typed spectra, "
                                    f"equal to the archived {comparison['axis_basis'].removeprefix('archived_').replace('_', ' ')}.")
                if positional:
                    row["note"] += POSITIONAL_NOTE.format(
                        through="Core's role pipeline transform" if language == "Rust" else "the DAG typed data output")
                if language == "Octave" and named:
                    row["note"] += (" · Output axis and unit stated by the fitted Methods state through the DAG typed "
                                    f"output, equal to the archived {comparison['axis_basis'].replace('_', ' ')}; a cold "
                                    "replay declaring the other unit was refused.")
            else:
                from benchmarks.cross_binding.spectral_replay_evidence import (
                    NAMED_AXIS_PROFILE,
                    WASM_TERMINAL,
                    verify_named_axis_run,
                    verify_positional_run,
                )

                recipe = archived["recipe"]
                named = recipe.get("inputProfile") == NAMED_AXIS_PROFILE
                positional = recipe.get("inputProfile") == POSITIONAL_PROFILE
                if (comparison["comparison_kind"] != "pipeline_binding_vs_portable" or run["role"] != "binding"
                        or recipe["language"] != "JavaScript" or runtime.get("engine") != "core-wasm-sdk"
                        or runtime.get("methods_revision") != baseline.get("library_revision")
                        or recipe["pipeline"][0]["class"] != f"n4m:{method}"
                        or comparison["left"] != route or not comparison.get("right_rounded_to_binary32")
                        or named != ("axis_basis" in comparison)):
                    raise ValueError(f"{method}/{item['id']}: incompatible spectral WASM replay")
                if named:
                    verify_named_axis_run(method, native, archived, comparison, WASM_TERMINAL)
                if positional:
                    verify_positional_run(method, native, archived, comparison, WASM_TERMINAL)
                identity, details = _binding_route(run, archived)
                raw = edge({route: native["result"], run["id"]: archived["result"]}, route, run["id"],
                           comparison["comparison_kind"], {"atol": 0.0, "rtol": 0.0}, named_axis=named)
                row = {**details, "language": "JavaScript", "implementationType": "binding", "bindingRoute": identity,
                       "status": "measured", "nativeCheck": comparison["status"], "nativeDelta": _delta(comparison)}
                row["note"] += f" · Rounded to the archived SDK storage precision (unrounded max |Δ| {raw['max_abs_error']:.3g})."
                if named:
                    row["note"] += (" · Output axis and unit stated by the fitted Methods state through Core typed spectra, "
                                    f"equal to the archived {comparison['axis_basis'].replace('_', ' ')}.")
                if positional:
                    row["note"] += POSITIONAL_NOTE.format(through="the Core WASM role pipeline transform")
            if identity in identities:
                raise ValueError(f"{method}/{item['id']}: duplicate spectral replay {identity}")
            identities.add(identity)
            rows.append(row)
            links.append({"label": f"{row['name']} archive", "path": (directory / run["archive"]).as_posix()})
    return rows, links


RUST_LINKAGES = {"linked", "dynamic"}


def _archived_prediction_host_check(language, method, native, record, run, parameters, named, fingerprints, raw):
    """Check the language-specific identity of a host final fit of one archived Python regression."""
    from benchmarks.cross_binding.named_fit_input_policy import (
        NAMED_PROFILE,
        WEIGHT_POLICY,
    )

    recipe, runtime = record["recipe"], record["run"]["runtime"]
    baseline = prediction_runtime_identity(native["run"]["runtime"])
    # The WASM module is its own build of the revision and records no libn4m digest.
    same_build = ((runtime.get("library_revision") or runtime.get("methods_revision")) == baseline.get("library_revision")
                  and (language == "JavaScript"
                       or runtime.get("native_library_sha256") == baseline.get("native_library_sha256")))
    source_recipe = native.get("recipe", {})
    if source_recipe.get("fit_influence"):
        replay = runtime.get("weight_refit_replay")
        weights = recipe.get("fit_inputs", {}).get("sample_weight")
        if source_recipe["fit_influence"] != WEIGHT_POLICY or not replay or weights is None:
            return False
        # verify_host_receipt already matches this attestation to the source and recomputes the weight digest.
        named = {**named, "sample_weight": weights}
        fingerprints = {**fingerprints, "sample_weight": replay["sample_weight_sha256"]}
    if language == "R":
        return (recipe["language"] == "R" and runtime.get("engine") == "nirs4all-r-sdk" and same_build
                and bool(runtime.get("fitted_state_replay_exact"))
                and recipe["pipeline"] == [{"id": "learner", "class": f"n4m:{method}", "params": parameters}]
                and recipe.get("fit_inputs", {}) == named
                and runtime.get("fit_input_raw_f64le_sha256", {}) == fingerprints)
    if language == "JavaScript":
        if not (recipe["language"] == "JavaScript" and runtime.get("engine") == "core-wasm-sdk" and same_build
                and recipe["pipeline"] == [{"class": f"n4m:{method}", "params": parameters}]):
            return False
        policy = source_recipe.get("na_policy")
        if named or policy:
            return (recipe.get("inputProfile") == NAMED_PROFILE
                    and recipe.get("na_policy") == policy
                    and recipe.get("fit_inputs") == named
                    and runtime.get("fit_input_raw_f64le_sha256") == fingerprints)
        return (not recipe.get("fit_inputs") and recipe.get("inputProfile") in {None, "matched-float32-storage-v1"}
                and not recipe.get("na_policy") and not runtime.get("fit_input_raw_f64le_sha256"))
    if language == "Rust":
        linkage = runtime.get("methods_binding_linkage")
        attestation, mapping = runtime.get("runtime_attestation", {}), runtime.get("loaded_libn4m", {})
        source_path, mapped = attestation.get("source_library_path"), attestation.get("library_path")
        integer = {key: sha256(np.asarray(named[key], dtype="<i8").tobytes()).hexdigest()
                   for key in ("blocks", "feature_groups") if key in named}
        return (recipe["language"] == "Rust" and linkage in RUST_LINKAGES and same_build
                and bool(runtime.get("fitted_state_replay_exact"))
                and run["id"] == f"rust-core-{linkage}-{runtime.get('build_profile')}"
                and runtime.get("core_feature") == f"methods-{linkage}"
                and attestation.get("linkage") == linkage
                and attestation.get("library_sha256") == baseline.get("native_library_sha256")
                and mapping.get("before_first_call") == ([source_path] if linkage == "linked" else [])
                and mapping.get("after_run") == [mapped] and (mapped == source_path) == (linkage == "linked")
                and [(step["operator"], step["params"]) for step in recipe["pipeline"]] == [(f"n4m:{method}", parameters)]
                and recipe.get("fit_inputs", {}) == named and runtime.get("fit_input_raw_i64le_sha256", {}) == integer
                and runtime.get("fit_input_raw_f64le_sha256", {}) == {
                    key: digest for key, digest in fingerprints.items() if key not in integer
                })
    if language == "Octave":
        attested = runtime.get("attested_input_sha256") or {}
        steps = recipe["pipeline"][0].get("steps")
        octave_named = {("block_sizes" if key == "blocks" else key): value for key, value in named.items()}
        octave_hashes = {("block_sizes" if key == "blocks" else key): value for key, value in fingerprints.items()}
        return (recipe["language"] == "Octave" and runtime.get("engine") == "dag-ml-octave-role-pipeline" and same_build
                and steps == [{"methodId": method, "params": parameters}]
                and recipe.get("fit_inputs", {}) == octave_named
                and runtime.get("fit_input_raw_f64le_sha256", {}) == octave_hashes
                and runtime.get("input_transport") == "binary64 little-endian"
                and all(attested.get(key) == raw[key] for key in ("x_train", "y_train")))
    return False


def archived_prediction_host_rows(stage, method, item, hosts, sdk, node, opened=None):
    """Verify later host final fits (R SDK, Core WASM, Core Rust, DAG Octave) on the exact archived Python operand."""
    from benchmarks.cross_binding import affine_stack_host_evidence as affine
    from benchmarks.cross_binding.qualify_predict import encode_array
    from benchmarks.cross_binding.staged_aom_host_evidence import (
        BINDING_ROUTES,
        PROFILE,
        verify_campaign_host,
    )

    native = _read_primary(stage / item["native"], sdk, node, opened)
    baseline = prediction_runtime_identity(native["run"]["runtime"])
    route = native["run"].get("id", Path(item["native"]).stem)
    primary = {"dataset_sha256": native["datasetSha256"], "records": {route: native},
               "outputs": {route: native["result"]}}
    data = native["dataset"]
    arrays = {"x_train": np.asarray(data["fit"]["x"], dtype="<f8"),
              "y_train": np.asarray(data["fit"]["y"], dtype="<f4").astype("<f8"),
              "x_eval": np.asarray(data["evaluate"]["x"], dtype="<f8")}
    effective = {key: sha256(encode_array(values)).hexdigest() for key, values in arrays.items()}
    raw = {key: sha256(values.tobytes()).hexdigest() for key, values in arrays.items()}
    parameters = dict(native["recipe"]["pipeline"][-1]["params"])
    named = {key: parameters.pop(key) for key in ("blocks", "feature_groups") if key in parameters}
    fingerprints = {key: sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()
                    for key, values in named.items()}
    if domain := data.get("target_domain"):
        named["X_target"] = "target_domain"
        fingerprints["X_target"] = sha256(np.asarray(domain["x"], dtype="<f8").tobytes()).hexdigest()
    rows, links, identities = [], [], set()
    cpp_campaign = None
    languages = {"R": "R", "JavaScript": "JavaScript", "Rust": "Rust", "Octave": "Octave"}
    for folder, case in hosts:
        directory = Path(folder)
        if directory.is_absolute() or ".." in directory.parts:
            raise ValueError(f"{method}/{item['id']}: invalid prediction host archive directory")
        verified = verify_host_receipt(stage / directory, method, case, primary, sdk, node, opened)
        for comparison in verified["comparisons"]:
            run = verified["runs"][comparison["host_run"]]
            record = verified["records"][run["id"]]
            recipe, runtime = record["recipe"], record["run"]["runtime"]
            language = languages.get(recipe["language"])
            refit = runtime.get("python_refit_replay")
            if recipe.get("profile") in {affine.PROFILE, affine.R_PROFILE}:
                chart = recipe["profile"] == affine.PROFILE
                identity, label = ("js_wasm", "WASM via nirs4all") if chart else ("r", "R via nirs4all")
                if chart and language == "Octave":
                    identity, label = "octave", "Octave via nirs4all"
                if chart and (linkage := runtime.get("methods_binding_linkage")):
                    identity, label = f"rust_{linkage}", f"Rust via nirs4all ({linkage})"
                if (method != affine.METHOD or comparison["comparison_kind"] != "host_vs_same_build_pipeline"
                        or identity in identities):
                    raise ValueError(f"{method}/{item['id']}: unexpected or duplicate affine prediction host")
                cpp_path = stage / item["cppReference"]["archive"]
                if not cpp_path.resolve().is_relative_to(stage.resolve()):
                    raise ValueError(f"{method}/{item['id']}: C++ archive leaves the stage")
                cpp = _read_primary(cpp_path, sdk, node, opened)
                path = directory / run["archive"]
                dataset = affine.archived_dataset(stage / item["native"], native["datasetSha256"])
                source = {**native, "dataset": dataset}
                link = {"label": f"{label} archive", "path": path.as_posix()}
                if chart:
                    original = affine.owner_archive(path)
                    if not (stage / original).resolve().is_relative_to(stage.resolve()):
                        raise ValueError(f"{method}/{item['id']}: affine owner archive leaves the stage")
                    value = affine.verify_affine_host(source, cpp, record, stage / original)
                    link["sourcePath"] = original.as_posix()
                else:
                    value = affine.verify_r_affine_host(source, cpp, record)
                tolerance = item["tolerance"]
                if not 0 <= value <= tolerance:
                    raise ValueError(f"{method}/{item['id']}: {label} predictions differ from C++ by {value:.17g}")
                identities.add(identity)
                pipeline = "Core pipeline" if chart else "R SDK pipeline"
                rows.append({"name": label, "symbol": f"n4m:{method}", "version": runtime["methods_version"],
                             "language": language, "implementationType": "binding", "bindingRoute": identity,
                             "status": "measured", "cppCheck": "pass", "nativeCheck": "pass",
                             "nativeDelta": {"metric": "Maximum absolute prediction difference", "value": value,
                                             "tolerance": tolerance}, "browserReplay": False,
                             "note": f"The {pipeline} compressed the archived stack and predicted the same held-out rows as C++."})
                links.append(link)
                continue
            if recipe.get("profile") == PROFILE:
                if comparison["comparison_kind"] != "host_vs_same_build_pipeline" or run["role"] != "binding":
                    raise ValueError(f"{method}/{item['id']}: unexpected AOM comparison role")
                if cpp_campaign is None:
                    native_path = stage / item["cppReference"]["archive"]
                    if not native_path.resolve().is_relative_to(stage.resolve()):
                        raise ValueError(f"{method}/{item['id']}: C++ archive leaves the stage")
                    cpp_campaign = read_archive(native_path, sdk, node)
                deltas = verify_campaign_host(method, item, native, cpp_campaign, record)
                identity = BINDING_ROUTES[runtime["staged_aom_route"]]
                if identity in identities:
                    raise ValueError(f"{method}/{item['id']}: duplicate AOM prediction host {identity}")
                identities.add(identity)
                label = f"{language} via DAG-ML"
                if linkage := runtime.get("methods_binding_linkage"):
                    label = f"{label} ({linkage})"
                delta = {"metric": "Maximum absolute prediction difference", "value": deltas["heldout_prediction_max_abs"],
                         "tolerance": item["tolerance"]}
                note = ("Same archived folds, stages and winner as C++. Maximum loss differences "
                        f"{deltas['screen_loss_max_abs']:.3g} at screening and {deltas['exact_loss_max_abs']:.3g} at exact scoring.")
                rows.append({"name": label, "symbol": f"n4m:{method}", "version": runtime["methods_version"],
                             "language": language, "implementationType": "binding", "bindingRoute": identity,
                             "status": "measured", "cppCheck": "pass", "referenceCheck": "pass", "referenceDelta": delta,
                             "nativeCheck": comparison["status"], "nativeDelta": _delta(comparison), "note": note,
                             "browserReplay": False})
                links.append({"label": f"{label} archive", "path": (directory / run["archive"]).as_posix()})
                continue
            if (comparison["comparison_kind"] != "host_vs_same_build_pipeline" or run["role"] != "binding"
                    or language is None
                    or runtime.get("effective_input_sha256") != effective
                    or (language != "Octave" and runtime.get("effective_input_raw_f64le_sha256") != raw)
                    or runtime.get("input_archive_sha256") != native["sha256"]
                    or runtime.get("dataset_sha256") != native["datasetSha256"]
                    or not _archived_prediction_host_check(language, method, native, record, run, parameters, named,
                                                           fingerprints, raw)):
                raise ValueError(f"{method}/{item['id']}: incompatible archived {recipe['language']} prediction")
            if baseline.get("effective_input_sha256") != effective and refit != {
                "source_archive_sha256": native["sha256"], "sdk_git_commit": baseline["sdk_git_commit"],
                "dataset_sha256": native["datasetSha256"], "effective_input_sha256": effective,
            }:
                raise ValueError(f"{method}/{item['id']}: {recipe['language']} prediction lacks an exact Python refit receipt")
            identity, details = _binding_route(run, record)
            if identity in identities:
                raise ValueError(f"{method}/{item['id']}: duplicate prediction host {identity}")
            identities.add(identity)
            rows.append({**details, "language": language, "implementationType": "binding", "bindingRoute": identity,
                         "status": "measured", "nativeCheck": comparison["status"], "nativeDelta": _delta(comparison)})
            links.append({"label": f"{details['name']} archive", "path": (directory / run["archive"]).as_posix()})
    return rows, links


def selection_host_rows(stage, method, item, hosts, sdk, node, opened=None):
    """Verify sealed selector host runs against the exact portable Python SDK selection archive.

    Each host fitted the archived dataset's Methods selector and reports the columns of its own fitted selector state;
    the receipt's exact selection comparison is recomputed from the sealed outputs, and every effective input is
    re-derived from the archived dataset member.
    """
    from benchmarks.cross_binding.selection_host_evidence import verify_selection_run

    native = _read_primary(stage / item["native"], sdk, node, opened)
    with ZipFile(stage / item["native"]) as package:
        dataset_raw = package.read("dataset.json")
    route = native["run"].get("id", Path(item["native"]).stem)
    primary = {"dataset_sha256": native["datasetSha256"], "records": {route: native},
               "outputs": {route: native["result"]}}
    rows, links, identities = [], [], set()
    for folder, case in hosts:
        directory = host_directory(method, item, folder)
        verified = verify_host_receipt(stage / directory, method, case, primary, sdk, node, opened)
        for comparison in verified["comparisons"]:
            run = verified["runs"][comparison["host_run"]]
            archived = verified["records"][run["id"]]
            if comparison["left"] != route:
                raise ValueError(f"{method}/{item['id']}: a selection host comparison must name the portable archive")
            verify_selection_run(method, native, dataset_raw, archived, comparison)
            identity, details = _binding_route(run, archived)
            if identity in identities:
                raise ValueError(f"{method}/{item['id']}: duplicate selection host {identity}")
            identities.add(identity)
            delta = {"metric": "Different selected columns", "value": comparison["membership_differences"], "tolerance": 0}
            row = {**details, "language": archived["recipe"]["language"], "implementationType": "binding",
                   "bindingRoute": identity, "status": "measured", "nativeCheck": comparison["status"],
                   "nativeDelta": delta}
            row["note"] += (" · Selected columns, coordinates and held-out projection equal the archived Python SDK "
                            "selection; fit inputs re-derived from the archived dataset"
                            + (" (fold_ids passed)" if archived["run"]["runtime"].get("fold_ids_passed") else "") + ".")
            rows.append(row)
            links.append({"label": f"{row['name']} archive", "path": (directory / run["archive"]).as_posix()})
    return rows, links


def stage_spectral_hosts(stage, catalog, roots, sdk, node, *, output="spectra"):
    """Attach independently sealed host replays to their indexed archive."""
    from benchmarks.cross_binding.affine_stack_host_evidence import owner_archive

    _, hosts, _ = matched_sources([], [], roots)
    remaining = set(hosts)
    count = 0
    verify, field, receipt_filename = {
        "spectra": (spectral_host_rows, "spectralHostReceipt", "spectral-hosts.json"),
        "prediction": (archived_prediction_host_rows, "predictionHostReceipt", "prediction-hosts.json"),
        "selection": (selection_host_rows, "selectionHostReceipt", "selection-hosts.json"),
    }[output]
    for method, entry in catalog.items():
        scenarios = {row["id"]: row for row in entry["scenarios"]}
        for item in entry["cases"]:
            matched_generated = (output == "spectra" and item.get("matchedReceipt")
                                 and item.get("partition") == GENERATED_PARTITION)
            if (item.get("kind") or "prediction") != output or (item.get("matchedReceipt") and not matched_generated):
                continue
            native = stage / item["native"]
            archive_id = _archive_sha(native)
            attached, _ = matching_hosts(method, {archive_id}, hosts)
            if not attached:
                continue
            scenario = scenarios[item["id"]]
            previous = item.get(field)
            if output == "spectra" and item.get("variantArchives") and not (previous or matched_generated):
                raise ValueError(f"{method}/{item['id']}: stage all spectral host replays together from the portable preview")
            folder = native.parent.relative_to(stage)
            receipt_path = (folder / receipt_filename).as_posix()
            if previous and previous != receipt_path:
                raise ValueError(f"{method}/{item['id']}: invalid host receipt path")
            receipts = json.loads((stage / previous).read_bytes()) if previous else []
            append_hosts = output in {"prediction", "selection"} or matched_generated
            existing_rows = sum(len(host["comparisons"]) for _, host in receipts) if append_hosts else 0
            for source, host in attached:
                host = deepcopy(host)
                if matched_generated and any(edge["comparison_kind"] != GENERATED_ROWS_KIND
                                            for edge in host["comparisons"]):
                    raise ValueError(f"{method}/{item['id']}: expected a generated-row SDK host replay")
                for run in host["runs"]:
                    group, name = Path(run["archive"]).parts
                    host_filename = f"{path_key(run['id'])}.n4a"
                    if run["mode"] != "in-n4a" or name != host_filename:
                        raise ValueError(f"{method}/{item['id']}: invalid build archive name")
                    archive_path = Path(path_key(group)) / host_filename
                    target = stage / folder / archive_path
                    if append_hosts and target.exists():
                        raise ValueError(f"{method}/{item['id']}: an archived host already uses {archive_path}")
                    target.parent.mkdir(exist_ok=True)
                    temporary = target.with_suffix(".n4a.tmp")
                    shutil.copyfile(source / archive_path, temporary)
                    temporary.replace(target)
                    if output == "prediction" and run["runtime"].get("host_chart_sha256"):
                        shutil.copyfile(owner_archive(source / archive_path), owner_archive(target))
                    run["archive"] = archive_path.as_posix()
                receipts.append([folder.as_posix(), host])
            # Read the primary and all attached receipts in the same bounded batch.
            wires = host_wires(stage, method, item, receipts) if output == "spectra" else None
            opened = open_archives(spectral_archives(stage, method, item, None, receipts), sdk, node, wires)
            rows, links = verify(stage, method, item, receipts, sdk, node, opened)
            temporary = (stage / receipt_path).with_suffix(".json.tmp")
            write_json(temporary, receipts)
            temporary.replace(stage / receipt_path)
            if append_hosts:
                rows = rows[existing_rows:]
                links = links[existing_rows:]
                scenario["variants"].extend(rows)
                item.setdefault("variantArchives", []).extend(links)
            else:
                scenario["variants"] = rows
                item["variantArchives"] = links
            item[field] = receipt_path
            if wasm := _wasm_replay_links(stage, rows, links, wires or {}):
                (item["wasmReplay"],) = wasm
                item.pop(wasm_replay_runtimes.FIELD, None)  # routed again from the new archive's recorded runtime
            remaining.discard(archive_id)
            count += len(rows)
    if remaining:
        raise ValueError(f"{len(remaining)} host receipts do not identify an indexed portable case")
    return count


def _dataset_shape(native, output):
    fit, evaluate = native["dataset"]["fit"], native["dataset"]["evaluate"]
    shape = f"{len(fit['sample_ids'])} fit + {len(evaluate['sample_ids'])} held-out × {len(fit['x'][0])}"
    if output == "prediction":
        targets = fit["y"]
        width = len(targets[0]) if isinstance(targets[0], list) else 1
        shape += f" · {width} response{'s' if width != 1 else ''}"
    return shape


def _basis_note(native, verified, primary, output, controls):
    """State the comparison basis shared by every case of a matched runner; case facts stay in the rows."""
    fit = native["dataset"]["fit"]
    stored = f", with X stored as {fit['x_dtype']}" if "x_dtype" in fit else ""
    sentences = [f"Every route ran the same recipe on the same Core-verified dataset{stored}."]
    if verified["effective_inputs"]:
        sentences.append("Recorded estimator-input fingerprints agree across routes.")
    (result,) = native["result"]["outputs"]
    if result.get("dtype"):
        sentences.append(f"The Python SDK stores its {output} as {result['dtype']}.")
    if scope := primary.get("comparison_scope"):
        sentences.append(f"Compared scope: {scope}.")
    if rule := _rule(primary):
        sentences.append(f"The SDK pair passes when {rule}.")
    sentences.append("Build and host rows are compared with the portable SDK pipeline unless their note names another baseline.")
    if controls:
        sentences.append("Standalone C++, live-reference and rerun controls stay with each case receipt.")
    return " ".join(sentences)


def matched_pair(verified, method, identifier, hardware=None):
    """Project one verified matched case into the existing catalog scenario and replay case.

    The native row is the portable SDK pipeline compared with the paired
    reference. Other builds and host bindings become variant rows when compared
    with that pipeline. Standalone C++ operands and live calls outside the SDK
    stay separate direct controls.
    """
    case, runs, records = verified["case"], verified["runs"], verified["records"]
    comparisons = case["comparisons"]
    (primary,) = (row for row in comparisons if row["comparison_kind"] in PRIMARY_KINDS)
    native_id, reference_id = primary["left"], primary["right"]
    native, reference = records.get(native_id), records.get(reference_id)
    if (native is None or reference is None or runs[native_id]["role"] not in {"binding", "methods"}
            or runs[reference_id]["role"] != "reference"
            or native["run"]["runtime"].get("build_profile", PORTABLE) != PORTABLE):
        raise ValueError(f"{method}/{case['id']}: the primary comparison must pair the portable SDK pipeline with its reference")
    (result,) = native["result"]["outputs"]
    output = result["name"]
    if output not in MATCHED_PROTOCOLS:
        raise ValueError(f"{method}/{case['id']}: no matched catalog profile for {output} outputs")
    language = native["recipe"]["language"]
    operands = {"native": matched_operand(native, "native", output),
                "reference": matched_operand(reference, "reference", output)}
    operands["native"].update(referenceCheck=primary["status"], referenceDelta=_delta(primary))
    folder = f"{method}/{identifier}"
    variants, links, used = [], [], {native_id, reference_id}
    bindings = {}

    def add(run_id, row):
        variants.append(row)
        links.append({"label": f"{row['name']} archive", "path": f"{folder}/{run_id}.n4a"})
        used.add(run_id)

    for comparison in comparisons:
        left = comparison["left"]
        if comparison["comparison_kind"] in PORTABLE_KINDS:
            if comparison["right"] != native_id or left not in records:
                raise ValueError(f"{method}/{case['id']}: {left} is not compared with the portable pipeline")
            if records[left]["recipe"]["language"] == language:
                add(left, _build_row(records[left], comparison, language))
            else:
                bindings[left] = (comparison, "")
    for comparison in comparisons:
        left, right = comparison["left"], comparison["right"]
        if comparison["comparison_kind"] in DIRECT_BASELINE_KINDS and left not in bindings:
            direct = runs[right]
            if (left not in records or direct["mode"] != "out-n4a" or direct["role"] != "direct"
                    or direct["runtime"].get("build_profile") != PORTABLE):
                raise ValueError(f"{method}/{case['id']}: {left} lacks a portable direct baseline")
            if output != "spectra":
                raise ValueError(f"{method}/{case['id']}: cannot compare {output} at spectral storage precision")
            sdk_outputs = {run_id: records[run_id]["result"] for run_id in (native_id, left)}
            measured = edge(
                sdk_outputs, native_id, left, "pipeline_binding_vs_portable",
                {"atol": 0.0, "rtol": 0.0}, binary32_right=True,
            )
            bindings[left] = (measured, " vs portable SDK (binary32)")
    replays = {replay["run"]: replay for replay in verified["replays"]}
    for run_id, (comparison, against) in bindings.items():
        route, identity = _binding_route(runs[run_id], records[run_id])
        row = {**identity, "language": records[run_id]["recipe"]["language"], "implementationType": "binding",
               "bindingRoute": route, "status": "measured", "nativeCheck": comparison["status"],
               "nativeDelta": _delta(comparison, against)}
        if against:
            row["note"] += (" · Both operands are archived SDK runs. The binding output is "
                            "rounded to the portable Python SDK storage precision")
        if rule := _rule(comparison):
            row["note"] += f" · Rule: {rule}"
        if replay := replays.pop(run_id, None):
            row["note"] += (" · A fresh Core WASM refit of the saved recipe "
                            + ("reproduced its predictions exactly" if replay["max_abs"] == 0 else
                               f"stayed within {replay['tolerance']:g} (max |Δ| {replay['max_abs']:.3g})"))
        add(run_id, row)
    if replays:
        raise ValueError(f"{method}/{case['id']}: replay of an archive without a binding row")
    host_checks, libraries, library_links = [], [], []
    for host in verified["hosts"]:
        for comparison in host["comparisons"]:
            run_id = comparison["host_run"]
            archive = host["records"][run_id]
            host_checks.append({key: comparison[key] for key in (
                "left", "right", "metric", "value", "tolerance", "max_absolute_difference", "status",
                "max_abs_error", "left_archive_sha256", "right_archive_sha256", "primary_run",
                "comparison_kind") if key in comparison})
            if comparison["comparison_kind"] in LIBRARY_KINDS:
                if comparison["primary_run"] != reference_id:
                    raise ValueError(f"{method}/{case['id']}: {run_id} is not compared with the canonical reference")
                libraries.append(_library_row(archive, comparison))
                library_links.append({"label": f"{libraries[-1]['name']} SDK archive",
                                      "path": f"{folder}/{run_id}.n4a", "sha256": archive["sha256"]})
                continue
            if comparison["primary_run"] != native_id or archive["run"]["runtime"].get("engine") == "standalone":
                continue
            route, identity = _binding_route(host["runs"][run_id], archive)
            if comparison.get("right_rounded_to_binary32"):
                identity["note"] += " · The binding output is compared at portable SDK binary32 precision."
            add(run_id, {**identity, "language": host["records"][run_id]["recipe"]["language"],
                         "implementationType": "binding", "bindingRoute": route, "status": "measured",
                         "nativeCheck": comparison["status"], "nativeDelta": _delta(comparison)})
    others = [check for check in host_checks if check["primary_run"] != native_id
              and check["comparison_kind"] == "host_vs_same_build_pipeline"]
    for row in variants:
        if row["implementationType"] == "binding" and row["bindingRoute"].startswith("rust_") and others:
            exact = sum(check["status"] == "pass" for check in others)
            row["note"] += (f" · The same host matched {exact}/{len(others)} other-build Python SDK pipelines "
                            f"(max |Δ| {max(check['max_absolute_difference'] for check in others):g})")
    unused = [run_id for run_id, record in records.items() if run_id not in used]
    if unused:
        raise ValueError(f"{method}/{case['id']}: sealed runs without a projected comparison: {unused}")
    controls = [row for row in comparisons
                if row["comparison_kind"] in CONTROL_KINDS | RECORDED_ONLY_KINDS | DIRECT_BASELINE_KINDS]
    direct = [{key: value for key, value in run.items() if key != "outputs"}
              for run in runs.values() if run["mode"] == "out-n4a"]
    operands["native"]["note"] += f" · Dataset sha256 {verified['dataset_sha256'][:12]}"
    if controls:
        passed = sum(row["status"] == "pass" for row in controls)
        operands["native"]["note"] += f" · Separate controls {passed}/{len(controls)} pass"
    status = primary["status"]
    scenario = {
        "id": identifier, "label": f"{case['id']} · {_dataset_shape(native, output)}",
        "comparisonProtocol": MATCHED_PROTOCOLS[output], "status": status, **operands, "libraries": libraries,
        "variants": variants, "basisNote": _basis_note(native, verified, primary, output, controls),
    }
    if hardware:
        for role, record in (("native", native), ("reference", reference)):
            runtime = record["run"]["runtime"]
            scenario[role].update(milliseconds=runtime["elapsed_ms"], timingScope=runtime["timing_scope"],
                                  statistic="single run", samples=1, timingComparable=False)
        scenario["hardware"] = hardware
    item = {
        "id": identifier, "label": scenario["label"], "kind": output, "language": language,
        "native": f"{folder}/{native_id}.n4a", "reference": f"{folder}/{reference_id}.n4a",
        "matchedReceipt": f"{folder}/{MATCHED_RECEIPT}", "variantArchives": links,
        "directControls": {"operands": direct, "comparisons": controls},
    }
    if output == "spectra":
        if primary["right_rounded_to_binary32"]:
            raise ValueError(f"{method}/{case['id']}: the catalog pair must compare the stored spectra unrounded")
        item["comparison"] = {"metric": DELTA_METRICS[primary["metric"]], "value": primary["max_abs_error"], "status": status}
        item["tolerance"] = primary["atol"]
        if primary["rtol"]:
            item["relativeTolerance"] = primary["rtol"]
    else:
        item["comparison"] = {key: primary[key] for key in (
            "left", "right", "metric", "value", "tolerance", "max_absolute_difference", "status") if key in primary}
        item["tolerance"] = primary["tolerance"]
    wasm = [link["path"] for row, link in zip(variants, links, strict=True) if row.get("bindingRoute") == "js_wasm"]
    if len(wasm) > 1:
        raise ValueError(f"{method}/{identifier}: multiple archives claim the default Core WASM replay: {', '.join(wasm)}")
    if wasm:
        (item["wasmReplay"],) = wasm
    if identifier != case["id"]:
        item["archiveScenario"] = case["id"]
    if host_checks:
        item["hostChecks"] = host_checks
    if library_links:
        item["libraryArchives"] = library_links
    return scenario, item


def project_matched(verified, method, identifier, hardware):
    if verified.get("type", "routes") == "routes":
        return matched_pair(verified, method, identifier, hardware)
    _, project = TYPED_CASES[verified["type"]]
    return project(verified, method, identifier, hardware)


def _archive_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _named_archives(host_case):
    return {row.get(key) for row in host_case["comparisons"]
            for key in ("left_archive_sha256", "right_archive_sha256")} - {None}


def matched_sources(recorded, timed, host_roots, typed=()):
    """List matched receipts in supersession order, with candidate host receipts and replays.

    Typed roots ``(kind, root)`` hold fold or generated-row cohorts. A generated-row
    receipt without a reference run is a fold-scope control of the case with its ID.
    """
    sources = []
    hosts, replays = defaultdict(list), defaultdict(list)
    for kind, root in typed:
        for path in sorted(root.rglob("comparison-index.json")):
            receipt = json.loads(path.read_bytes())
            method = path_key(receipt["method_id"])
            for case in receipt["cases"]:
                if kind == "generated" and is_generated_control(case):
                    hosts[(method, case["id"])].append((path.parent, method, case))
                else:
                    sources.append((path.parent, method, case, None, kind))
    primary = {(source[1], source[2]["id"]) for source in sources}
    if orphans := sorted(set(hosts) - primary):
        raise ValueError(f"Fold-scope controls without a matched case: {orphans}")
    for root, timing in [(root, False) for root in recorded] + [(root, True) for root in timed]:
        hardware = None
        if timing:
            host = json.loads((root / "summary.json").read_bytes())["host"]
            hardware = {"source": host["measurement_source"], "cpu": host["cpu"], "os": host["os"],
                        "logicalCpus": host["logical_cpus_available"]}
        for path in sorted(root.rglob("comparison-index.json")):
            receipt = json.loads(path.read_bytes())
            method = path_key(receipt["method_id"])
            sources.extend((path.parent, method, case, hardware, "routes") for case in receipt["cases"])
    for root in host_roots:
        for path in sorted(root.rglob("comparison-index.json")):
            receipt = json.loads(path.read_bytes())
            for case in receipt["cases"]:
                for digest in _named_archives(case):
                    hosts[digest].append((path.parent, path_key(receipt["method_id"]), case))
        for path in sorted(root.rglob("replay.json")):
            replay = json.loads(path.read_bytes())
            replays[replay["sourceArchiveSha256"]].append(replay)
    return sources, hosts, replays


def verify_matched_source(source, hosts, replays, sdk, node):
    directory, method, case, hardware, kind = source
    digests = {_archive_sha(directory / run["archive"]) for run in case["runs"] if run["mode"] == "in-n4a"}
    if kind != "routes":
        verify, _ = TYPED_CASES[kind]
        controls = [(path, control) for path, _, control in hosts.get((method, case["id"]), ())]
        replayed = tuple(replay for digest in sorted(digests) for replay in replays.get(digest, ()))
        verified = verify(directory, method, case, sdk, node, tuple(controls), replayed)
        return {"directory": directory, "method": method, "hardware": None, "verified": verified,
                "hosts": controls, "replays": list(replayed)}
    # A host receipt that names several archives of the case is attached once. A receipt that
    # also names an archive outside this case was run against another recording of it (for
    # example a deterministic WASM archive shared by a later timed rerun) and is not attached.
    attached, other = matching_hosts(method, digests, hosts)
    replayed = tuple(replay for digest in sorted(digests) for replay in replays.get(digest, ()))
    verified = verify_matched_case(directory, method, case, sdk, node, tuple(attached), replayed)
    return {"directory": directory, "method": method, "hardware": hardware, "verified": verified,
            "hosts": attached, "replays": list(replayed),
            "other_recording_hosts": sorted(f"{path}#{host['id']}" for path, host in other)}


def matching_hosts(method, digests, hosts):
    candidates = {(str(path), host["id"]): (path, host) for digest in sorted(digests)
                  for path, host_method, host in hosts.get(digest, ()) if host_method == method}
    attached, other = [], []
    for path, host in candidates.values():
        (attached if _named_archives(host) <= digests else other).append((path, host))
    return attached, other


def refresh_matched_hosts(preview, stage, catalog, hosts, sdk, node, executor):
    """Refresh exact already-staged regression and spectral cases with newly measured hosts."""
    pending = []
    for method, entry in catalog.items():
        directory = preview / method
        for item in entry["cases"]:
            if not (relative := item.get("matchedReceipt")):
                continue
            old = json.loads((preview / relative).read_bytes())
            if old.get("type") not in {None, "classification"}:
                continue
            case = old["case"]
            digests = {_archive_sha(directory / run["archive"]) for run in case["runs"] if run["mode"] == "in-n4a"}
            attached, _ = matching_hosts(method, digests, hosts)
            if not attached:
                continue
            fresh_ids = {row["id"] for _, host in attached for row in host["runs"] if row["mode"] == "in-n4a"}
            attached.extend((directory, host) for host in old["hosts"]
                            if not any(row["id"] in fresh_ids for row in host["runs"]))
            pending.append((method, item, directory, case, old, attached))

    def verify(job):
        method, item, directory, case, old, attached = job
        verify_case = TYPED_CASES["classification"][0] if old.get("type") == "classification" else verify_matched_case
        verified = verify_case(directory, method, case, sdk, node, tuple(attached), tuple(old["replays"]))
        scenario, projection = project_matched(verified, method, item["id"], old["hardware"])
        if any(projection[key] != item[key] for key in ("native", "reference", "comparison")):
            raise ValueError(f"{method}/{item['id']}: a host refresh changed the primary comparison")
        return scenario, projection

    replacements = list(executor.map(verify, pending))
    for (method, item, directory, _, old, attached), (scenario, projection) in zip(pending, replacements, strict=True):
        identifier = item["id"]
        target = stage / method / identifier
        refreshed_hosts = []
        for folder, host in attached:
            host = deepcopy(host)
            for run in host["runs"]:
                if run["mode"] == "in-n4a" and folder != directory:
                    destination = target / f"{path_key(run['id'])}.n4a"
                    temporary = destination.with_suffix(".n4a.tmp")
                    shutil.copyfile(folder / run["archive"], temporary)
                    temporary.replace(destination)
                    run["archive"] = f"{identifier}/{run['id']}.n4a"
            refreshed_hosts.append(host)
        temporary = target / f"{MATCHED_RECEIPT}.tmp"
        write_json(temporary, {**old, "hosts": refreshed_hosts})
        temporary.replace(target / MATCHED_RECEIPT)
        if projection.get("kind") == "prediction":
            project_matched_prediction_slots(stage, method, projection, scenario, sdk, node)
        (existing,) = (row for row in catalog[method]["scenarios"] if row["id"] == identifier)
        build_archives = {claim["archive"] for claim in item.get(CONFORMANCE, [])}
        for row, link in zip(existing["variants"], item.get("variantArchives", []), strict=True):
            if link["path"] in build_archives:
                scenario["variants"].append(row)
                projection.setdefault("variantArchives", []).append(link)
        existing["variants"] = scenario["variants"]
        existing["libraries"] = scenario["libraries"]  # a refreshed host may be a third-party library run (any method)
        for key in ("variantArchives", "libraryArchives", "hostChecks", "wasmReplay", wasm_replay_runtimes.FIELD):
            if key in projection:
                item[key] = projection[key]
            else:
                item.pop(key, None)
    return len(pending)


def classification_sources(root, stage):
    """List matched classifier cohorts with their separately sealed controls and WASM replays.

    ``root`` holds ``full/<case>/`` from run_matched_classification_routes and ``host-sweep/``
    with the Rust results and WASM replays. Each case's controls are its live reference, the
    staged preview's sealed SDK binding that the fresh portable run reproduces, one dynamic Rust
    result per build and the portable-build linked Rust result when ``host-sweep/rust-linked/``
    holds it. Controls are attached by role and verified with the case.
    """
    sources, hosts, replays = [], defaultdict(list), defaultdict(list)
    for folder in sorted(path for path in (root / "full").iterdir() if path.is_dir()):
        receipt = json.loads((folder / "evidence" / "comparison-index.json").read_bytes())
        method = path_key(receipt["method_id"])
        (case,) = receipt["cases"]
        key = (method, case["id"])
        sources.append((folder / "evidence", method, case, None, "classification"))
        reference = json.loads((folder / "reference-evidence" / "comparison-index.json").read_bytes())
        hosts[key] += [(folder / "reference-evidence", method, control) for control in reference["cases"]]
        staged = json.loads((stage / method / "comparison-index.json").read_bytes())
        (original,) = (row for row in staged["cases"] if row["id"] == case["id"].removesuffix("-matched-routes"))
        hosts[key].append((stage / method, method, {
            **original, "runs": [run for run in original["runs"] if run["id"] == "python-binding"]}))
        linked = root / "host-sweep" / "rust-linked" / folder.name
        for build in (*sorted((root / "host-sweep" / "rust" / folder.name).iterdir()),
                      *([linked] if linked.is_dir() else [])):
            if (build / "exit").read_text().strip() != "0":
                raise ValueError(f"{build}: the Rust host run did not exit cleanly")
            sealed = json.loads((build / "sealed" / "comparison-index.json").read_bytes())
            hosts[key] += [(build / "sealed", method, control) for control in sealed["cases"]]
        replay = json.loads((root / "host-sweep" / "wasm-replay" / folder.name / "replay.json").read_bytes())
        replays[replay["sourceArchiveSha256"]].append(replay)
    return sources, hosts, replays


def remove_staged_case(stage, catalog, method, identifier):
    """Drop a superseded case and every staged file that only it referenced."""
    entry = catalog[method]
    (case,) = (case for case in entry["cases"] if case["id"] == identifier)
    entry["cases"].remove(case)
    entry["scenarios"] = [scenario for scenario in entry["scenarios"] if scenario["id"] != identifier]

    def referenced(item):
        paths = [item["native"], item["reference"], *(row["path"] for group in ("variantArchives", "libraryArchives")
                                                       for row in item.get(group, ()))]
        return {Path(path).parent for path in paths}

    keep = {folder for other in entry["cases"] for folder in referenced(other)}
    for folder in referenced(case) - keep:
        shutil.rmtree(stage / folder)
    receipt = stage / method / "comparison-index.json"
    if receipt.is_file():
        recorded = json.loads(receipt.read_bytes())
        recorded["cases"] = [row for row in recorded["cases"] if row["id"] != identifier]
        write_json(receipt, recorded)


def stage_matched(stage, catalog, verified_sources, sdk, node):
    """Add verified matched cases; later receipts supersede the same case on the same dataset."""
    staged, report = {}, {"projected": 0, "superseded_receipts": [], "replaced_preview_cases": [], "renamed": [],
                          "hosts_of_other_recordings": []}
    original = {(method, case["id"]): case for method, entry in catalog.items() for case in entry["cases"]}
    for source in verified_sources:
        verified, method = source["verified"], source["method"]
        case_id, dataset = verified["case"]["id"], verified["dataset_sha256"]
        report["hosts_of_other_recordings"].extend(
            f"{method}/{case_id}: {host}" for host in source.get("other_recording_hosts", ()))
        identifier = case_id
        if (method, case_id) in staged:
            if staged[(method, case_id)][1] != dataset:
                raise ValueError(f"{method}/{case_id}: superseding receipt holds a different dataset")
            identifier = staged[(method, case_id)][0]
            remove_staged_case(stage, catalog, method, identifier)
            report["superseded_receipts"].append(f"{method}/{case_id}")
        elif (method, case_id) in original:
            previous = read_archive(stage / original[(method, case_id)]["native"], sdk, node)
            if previous["datasetSha256"] == dataset:
                remove_staged_case(stage, catalog, method, case_id)
                report["replaced_preview_cases"].append(f"{method}/{case_id}")
            else:
                identifier = f"{case_id}-matched-routes"
                report["renamed"].append(f"{method}/{case_id}")
        entry = catalog.setdefault(method, {"name": method, "scenarios": [], "cases": []})
        if any(case["id"] == identifier for case in entry["cases"]):
            raise ValueError(f"{method}/{identifier}: matched case collides with a staged case")
        scenario, item = project_matched(verified, method, identifier, source["hardware"])
        target = stage / method / identifier
        target.mkdir(parents=True)
        stored = deepcopy(verified["case"])
        for run in stored["runs"]:
            if run["mode"] == "in-n4a":
                shutil.copyfile(source["directory"] / run["archive"], target / f"{run['id']}.n4a")
                run["archive"] = f"{identifier}/{run['id']}.n4a"
        hosts = []
        for folder, host in source["hosts"]:
            host = deepcopy(host)
            for run in host["runs"]:
                if run["mode"] == "in-n4a":
                    shutil.copyfile(folder / run["archive"], target / f"{run['id']}.n4a")
                    run["archive"] = f"{identifier}/{run['id']}.n4a"
            hosts.append(host)
        typed = {"type": verified["type"]} if verified.get("type", "routes") != "routes" else {}
        write_json(target / MATCHED_RECEIPT, {
            "schema": MATCHED_SCHEMA, **typed, "case": stored, "hosts": hosts,
            "replays": source["replays"], "hardware": source["hardware"],
        })
        entry["scenarios"].append(scenario)
        entry["cases"].append(item)
        staged[(method, case_id)] = (identifier, dataset)
        report["projected"] += 1
    report["projected_cases"] = len(staged)
    return report


def scientific_fields(row):
    """Omit locally measured timings and descriptive prose from a staged scenario comparison."""
    return {
        key: ({field: value for field, value in operand.items() if field not in TIMING_FIELDS and field != "note"}
              if key in {"native", "reference"} else operand)
        for key, operand in row.items() if key not in {"hardware", "basisNote", "reviewedLimit"}
    }


def _without_variant_archives(case, scenario, excluded):
    """Keep the original matched variant rows when separate receipts already verified later rows."""
    rows, links = scenario.get("variants", []), case.get("variantArchives", [])
    if len(rows) != len(links):
        return case, scenario  # unpaired: the comparison below refuses them as recorded
    kept = [(row, link) for row, link in zip(rows, links, strict=True) if link["path"] not in excluded]
    view = {key: value for key, value in case.items() if key != "variantArchives"}
    if kept:
        view["variantArchives"] = [link for _, link in kept]
    return view, {**scenario, "variants": [row for row, _ in kept]}


def verify_staged_matched(stage, method, case, scenario, sdk, node):
    """Re-project a staged matched case from its stored receipt and sealed archives.

    Build conformance replayed from the case's primary archive is not part of the matched receipt: it is
    verified against that archive by `verify_prediction_variants`, and left out of the receipt comparison.
    """
    stored = json.loads((stage / case["matchedReceipt"]).read_bytes())
    if stored["schema"] != MATCHED_SCHEMA or case["matchedReceipt"] != f"{method}/{case['id']}/{MATCHED_RECEIPT}":
        raise ValueError(f"{method}/{case['id']}: invalid matched receipt")
    directory = stage / method
    hosts = tuple((directory, host) for host in stored["hosts"])
    if "type" in stored:
        verify, _ = TYPED_CASES[stored["type"]]
        verified = verify(directory, method, stored["case"], sdk, node, hosts, tuple(stored["replays"]))
    else:
        verified = verify_matched_case(directory, method, stored["case"], sdk, node, hosts, tuple(stored["replays"]))
    projected, indexed = project_matched(verified, method, case["id"], stored["hardware"])
    if case.get("kind") == "classification":
        reproject_classification_reference(stage, method, case, indexed, projected, sdk, node)
    elif indexed.get("kind") == "prediction":
        project_matched_prediction_slots(stage, method, indexed, projected, sdk, node)
    # C++ receipts, checked limits and local timing receipts are verified by
    # their own producers. Compare the matched receipt's scientific fields.
    # The WASM replay runtime a case names is checked against its packaged copy and the archives by
    # verify_wasm_replay_runtime, which also assigns it; a matched re-projection cannot reproduce it.
    supplemental = {"cppNative", "cppReference", "referenceIdentity", "reviewedLimit", "selectionBuilds", "partitionBuilds",
                    "spectralHostReceipt",
                    wasm_replay_runtimes.FIELD}
    if stock_prediction_reference.FIELD in case:
        stock_prediction_reference.project_stock_prediction(stage, method, case, scenario, sdk, node)
        supplemental.add(stock_prediction_reference.FIELD)
    if indexed.get("kind") == "prediction" and {"predictionDirectReceipt", "standaloneLibrariesReceipt"} & case.keys():
        from benchmarks.cross_binding import (
            standalone_prediction_evidence,
            standalone_prediction_libraries,
        )

        primary = verified["records"][Path(indexed["native"]).stem]
        revision = primary["run"]["runtime"]["library_revision"]
        if relative := case.get(standalone_prediction_evidence.FIELD):
            expected = f"{method}/{case['id']}/prediction-direct.json"
            if relative != expected:
                raise ValueError(f"{method}/{case['id']}: invalid standalone prediction receipt path")
            receipt = json.loads((stage / relative).read_bytes())
            standalone_prediction_evidence.verify(stage, method, case, revision, receipt)
            supplemental.add(standalone_prediction_evidence.FIELD)
        if standalone_prediction_libraries.FIELD in case:
            standalone_prediction_libraries.project(stage, method, case, scenario, revision)
            supplemental.add(standalone_prediction_libraries.FIELD)
    direct = case.get("directControls") or {}
    if "directControls" not in indexed and direct.get("receipt"):
        # The standalone C++ receipt that run_matched_classification_cpp attaches afterwards is verified by that
        # producer; here it is only kept: the file it names must still be the one whose digest was recorded.
        if sha256((stage / direct["receipt"]).read_bytes()).hexdigest() != direct.get("sha256"):
            raise ValueError(f"{method}/{case['id']}: the attached direct C++ receipt changed")
        supplemental = supplemental | {"directControls"}
    if CONFORMANCE in case:
        primary = Path(case["native"])
        (record,) = open_archives([stage / primary], sdk, node).values()
        verify_prediction_variants(stage, primary.parent, record, case, scenario, sdk, node)
        paths = {claim["archive"] for claim in case[CONFORMANCE]}
        case, scenario = _without_variant_archives(case, scenario, paths)
        supplemental = supplemental | {CONFORMANCE}
    case_fields = {key: value for key, value in case.items() if key not in supplemental}

    if indexed != case_fields or scientific_fields(projected) != scientific_fields(scenario):
        raise ValueError(f"{method}/{case['id']}: staged matched rows differ from their archives")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recorded", action="append", type=Path, default=[])
    parser.add_argument("--fold-recorded", action="append", type=Path, default=[])
    parser.add_argument("--selection-recorded", action="append", type=Path, default=[])
    parser.add_argument("--retention-recorded", action="append", type=Path, default=[])
    parser.add_argument("--retention-hosts", action="append", type=Path, default=[],
                        help="Attach cold-replayed calibration retention SDK host receipts to their exact Python cases")
    parser.add_argument("--classification-recorded", action="append", type=Path, default=[])
    parser.add_argument("--classification-libraries", action="append", type=Path, default=[],
                        help="attach third-party measurements to staged classifier scopes")
    parser.add_argument("--diagnostic-recorded", action="append", type=Path, default=[])
    parser.add_argument("--diagnostic-hosts", action="append", type=Path, default=[],
                        help="Attach matched R SDK diagnostics to their archived Python peers")
    parser.add_argument("--diagnostic-procedure-hosts", action="append", type=Path, default=[],
                        help="Attach sealed Octave, R and Core WASM DAG-ML procedure-chart runs to their Python SDK diagnostics")
    parser.add_argument("--stack-recorded", action="append", type=Path, default=[])
    parser.add_argument("--stack-hosts", action="append", type=Path, default=[],
                        help="Attach independently replayed DAG-ML stack routes")
    parser.add_argument("--predictions", action="append", type=Path, default=[])
    parser.add_argument("--cpp-pipeline-replays", action="append", type=Path, default=[],
                        help="Attach separately measured C++ operands to their original SDK archive pair")
    parser.add_argument("--typed-cpu-replays", action="append", type=Path, default=[],
                        help="Attach sealed fold, selection, retention and diagnostic SDK CPU build replays")
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--methods-sdk", type=Path, help="Use the measured Methods WASM index.js and its package assets for browser replay")
    parser.add_argument("--node", default="node")
    parser.add_argument("--wasm-runtime", action="append", default=[], metavar="ID=DIR",
                        help="Package a measured Core and Methods runtime (core/ and methods/) at runtimes/ID for the "
                             "WASM replays recorded on exactly that build; the default stays runtime/")
    parser.add_argument("--timing-receipt", action="append", type=Path, default=[])
    parser.add_argument("--timing-machine", help="Host CPU name for SDK timings measured on the local machine")
    parser.add_argument("--matched-recorded", action="append", type=Path, default=[],
                        help="Matched-route evidence root; its timings are not shown")
    parser.add_argument("--matched-timed", action="append", type=Path, default=[],
                        help="Matched-route root measured one worker at a time; supersedes the same recorded cases")
    parser.add_argument("--matched-hosts", action="append", type=Path, default=[],
                        help="Sealed host receipts and WASM replays of the matched SDK archives")
    parser.add_argument("--spectral-host-replays", action="append", type=Path, default=[],
                        help="Attach sealed CPU or WASM replays of archived Python preprocessing recipes")
    parser.add_argument("--prediction-host-replays", action="append", type=Path, default=[],
                        help="Attach sealed host replays of archived Python regressions")
    parser.add_argument("--selection-host-replays", action="append", type=Path, default=[],
                        help="Attach sealed R, Core WASM, Core Rust and Octave replays of archived Python selector scopes")
    parser.add_argument("--refresh-hosts", action="store_true", help="Attach matched hosts to cases already in --preview")
    parser.add_argument("--matched-folds", action="append", type=Path, default=[],
                        help="Matched splitter cohort root (fold membership across SDK hosts)")
    parser.add_argument("--matched-generated", action="append", type=Path, default=[],
                        help="Matched training-only augmentation cohort root, with its fold-scope controls")
    parser.add_argument("--matched-selection", action="append", type=Path, default=[],
                        help="Matched feature-selection cohort root (R SDK, Octave, WASM and R policies)")
    parser.add_argument("--matched-classification", action="append", type=Path, default=[],
                        help="Matched classifier cohort root (full/ and host-sweep/ of run_matched_classification_routes)")
    parser.add_argument("--matched-report", type=Path, help="Write the matched projection counts here")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    wasm_runtimes = {}
    for pair in args.wasm_runtime:
        identifier, separator, directory = pair.partition("=")
        if not separator or not directory:
            parser.error(f"--wasm-runtime expects ID=DIR, got {pair!r}")
        if identifier in wasm_runtimes:
            parser.error(f"--wasm-runtime {identifier} is given twice")
        wasm_runtimes[identifier] = Path(directory)
    with TemporaryDirectory(dir=args.out.parent) as temp, ThreadPoolExecutor(max_workers=4) as executor:
        stage = Path(temp) / "preview"
        shutil.copytree(args.preview, stage)
        if args.methods_sdk:
            entry = args.methods_sdk.resolve(strict=True)
            if entry.name != "index.js" or not entry.with_name("n4m.wasm").is_file():
                parser.error("--methods-sdk requires a built index.js beside n4m.wasm")
            shutil.copytree(entry.parent, stage / "runtime" / "methods", dirs_exist_ok=True)
        if wasm_runtimes:
            wasm_replay_runtimes.stage_runtimes(stage, wasm_runtimes)
        index = stage / "index.json"
        catalog = json.loads(index.read_bytes())
        typed = [("folds", root) for root in args.matched_folds]
        typed += [("generated", root) for root in args.matched_generated]
        typed += [("selection", root) for root in args.matched_selection]
        sources, hosts, replays = matched_sources(args.matched_recorded, args.matched_timed, args.matched_hosts, typed)
        refreshed = (refresh_matched_hosts(args.preview, stage, catalog, hosts, args.core_sdk, args.node, executor)
                     if args.refresh_hosts else None)
        for root in args.matched_classification:
            extra, controls, replayed = classification_sources(root, stage)
            sources += extra
            for key, rows in controls.items():
                hosts[key] += rows
            for key, rows in replayed.items():
                replays[key] += rows
        verified = list(executor.map(
            lambda source: verify_matched_source(source, hosts, replays, args.core_sdk, args.node), sources))
        report = stage_matched(stage, catalog, verified, args.core_sdk, args.node)
        if refreshed is not None:
            report["refreshed_cases"] = refreshed
        if args.spectral_host_replays:
            report["spectral_host_replays"] = stage_spectral_hosts(stage, catalog, args.spectral_host_replays,
                                                                  args.core_sdk, args.node)
        if args.prediction_host_replays:
            report["prediction_host_replays"] = stage_spectral_hosts(stage, catalog, args.prediction_host_replays,
                                                                     args.core_sdk, args.node, output="prediction")
        if args.selection_host_replays:
            report["selection_host_replays"] = stage_spectral_hosts(stage, catalog, args.selection_host_replays,
                                                                    args.core_sdk, args.node, output="selection")
        verify_preview_results(stage, catalog, args.core_sdk, args.node, executor)
        for source in args.predictions:
            stage_predictions(source, stage, catalog, args.core_sdk, args.node)
        roots = [(root, "spectra", spectral_pair) for root in args.recorded]
        roots += [(root, "folds", fold_pair) for root in args.fold_recorded]
        roots += [(root, "selection", selection_pair) for root in args.selection_recorded]
        roots += [(root, "retention", retention_pair) for root in args.retention_recorded]
        roots += [(root, "classification", classification_pair) for root in args.classification_recorded]
        roots += [(root, "diagnostics", diagnostic_pair) for root in args.diagnostic_recorded]
        roots += [(root, "stack", stack_pair) for root in args.stack_recorded]
        for root, output_kind, pair in roots:
            for path in sorted(root.glob("*/comparison-index.json")):
                receipt = json.loads(path.read_bytes())
                method = path_key(receipt["method_id"])
                entry = catalog.setdefault(method, {
                    "name": STACK_METHOD_NAMES.get(method, FOLD_METHOD_NAMES.get(method, CLASSIFICATION_NAMES.get(method, DIAGNOSTIC_METHOD_NAMES.get(method, method)))),
                    "scenarios": [], "cases": [],
                })
                kinds = {output_kind, *(item.get("kind") for item in entry["cases"])}
                declared_kinds = {operation["output_kind"] for operation in OPERATIONS.get(method, {}).values()}
                declared_kinds.update(scope["kind"] for scope in RECIPES.get(method, {}).get("scopes", {}).values())
                if output_kind != "stack" and len(kinds) > 1 and not kinds <= declared_kinds:
                    raise ValueError(f"Preview already contains a different output type for {method}")
                extra_args = ()
                if pair is spectral_pair:
                    archives = [archive for case in receipt["cases"]
                                for archive in pair_archives(path.parent, case)[1].values()]
                    extra_args = (open_archives(archives, args.core_sdk, args.node),)
                jobs = [executor.submit(pair, path.parent, method, case, args.core_sdk, args.node, *extra_args)
                        for case in receipt["cases"]]
                directory = stage / method
                directory.mkdir(exist_ok=True)
                receipt_path = directory / path.name
                cases = json.loads(receipt_path.read_bytes())["cases"] if receipt_path.is_file() else []
                existing = {item["id"]: item for item in entry["cases"]}
                for case, job in zip(receipt["cases"], jobs, strict=True):
                    scenario, item = job.result()
                    identifier = item["id"]
                    source_dir, target_dir = path.parent / identifier, directory / identifier
                    if output_kind == "spectra" and identifier in existing:
                        previous = next((row for row in cases if row["id"] == identifier), None)
                        if previous is None:
                            raise ValueError(f"{method}/{identifier}: a different qualification receipt owns this spectral case")
                        _require_same_spectral_recording(method, identifier, previous, case,
                                                         target_dir, source_dir, args.core_sdk, args.node)
                        continue
                    if output_kind == "selection" and identifier in existing:
                        position, = (i for i, row in enumerate(cases) if row["id"] == identifier)
                        extend_selection_archives(directory, path.parent, cases[position], case)
                        cases[position] = case
                        stored, = (row for row in entry["scenarios"] if row["id"] == identifier)
                        stored["libraries"] = scenario["libraries"]
                        if "libraryArchives" in item:
                            existing[identifier]["libraryArchives"] = item["libraryArchives"]
                        continue
                    if output_kind == "diagnostics" and identifier in existing:
                        if {"diagnosticHostReceipt", "diagnosticProcedureHostReceipt"} & existing[identifier].keys():
                            raise ValueError(f"{method}/{identifier}: cannot replace a paired diagnostic baseline")
                        require_same_diagnostic_experiment(target_dir, source_dir, args.core_sdk, args.node)
                        for records in (entry["scenarios"], entry["cases"], cases):
                            records[:] = [row for row in records if row["id"] != identifier]
                        shutil.copytree(source_dir, target_dir, dirs_exist_ok=True)
                    else:
                        shutil.copytree(source_dir, target_dir)
                    entry["scenarios"].append(scenario)
                    entry["cases"].append(item)
                    cases.append(case)
                write_json(receipt_path, {"method_id": method, "cases": cases})
        for source in args.diagnostic_hosts:
            stage_diagnostic_hosts(source, stage, catalog, args.core_sdk, args.node)
        if args.classification_libraries:
            stage_libraries(args.classification_libraries, stage, catalog, args.core_sdk, args.node)
        for source in args.retention_hosts:
            report["retention_hosts"] = report.get("retention_hosts", 0) + retention_publication.stage_retention_hosts(
                source, stage, catalog, args.core_sdk, args.node,
            )
        for source in args.diagnostic_procedure_hosts:
            stage_procedure_hosts(source, stage, catalog, args.core_sdk, args.node)
        if args.stack_hosts:
            report["stack_hosts"] = stack_host_evidence.stage_stack_hosts(stage, catalog, args.stack_hosts,
                                                                          args.core_sdk, args.node)
        if args.cpp_pipeline_replays:
            report["cpp_pipeline_replays"] = stage_cpp_pipeline_replays(stage, catalog, args.cpp_pipeline_replays)
        if args.typed_cpu_replays:
            report["typed_cpu_replays"] = stage_sdk_cpu_builds(
                stage, catalog, args.typed_cpu_replays, args.core_sdk, args.node)
        verify_sdk_numerical_limits(stage, catalog, args.core_sdk, args.node)
        report_runtimes = verify_wasm_replay_runtime(stage, catalog, args.core_sdk, args.node, executor, assign=True)
        if set(report_runtimes) - {wasm_replay_runtimes.DEFAULT_ROOT}:
            report["wasm_replay_runtimes"] = report_runtimes
        for source in args.timing_receipt:
            stage_replay_timings(stage, catalog, source, args.core_sdk, args.node, executor)
        if args.timing_machine:
            stage_local_timings(stage, catalog, args.timing_machine, args.core_sdk, args.node, executor)
        write_json(index, catalog)
        stage.rename(args.out)
    if args.matched_report:
        write_json(args.matched_report, report)


if __name__ == "__main__":
    main()
