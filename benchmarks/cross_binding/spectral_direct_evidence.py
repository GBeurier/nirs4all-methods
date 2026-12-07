# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure standalone spectral transforms on the inputs of a qualified SDK comparison."""

import argparse
import hashlib
import json
import os
import platform
import shutil
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.cross_binding.cpp_pipeline_reference_evidence import FITTED_AXIS_RTOL, spectral_comparison
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_AUGMENTATION_OPERATOR,
    CPP_DOMAIN_CONTROLLERS,
    CPP_ENCODER_CONTROLLER,
    CPP_EXTERNAL_PARAMETER_CONTROLLER,
    CPP_MULTIBLOCK_OPERATOR,
    CPP_REFERENCE_OPERATOR,
    MIXED_CALIBRATION,
    is_cpp_pipeline_reference,
    validate_mixed_calibration,
    write_json,
)
from benchmarks.cross_binding.reference_identity_proof import read_sealed
from benchmarks.cross_binding.spectral_replay_evidence import POSITIONAL_OUTPUT_UNITS
from benchmarks.cross_binding.validation_limits import SDK_LIMITS

FIELD = "spectralDirectReceipt"
SCHEMA = "nirs4all-methods.spectral-direct.v1"
PORTABLE_SCHEMA = "nirs4all-methods.spectral-direct-portable.v1"
REFERENCES = {
    "preprocessing.baselines.airpls": ("pybaselines.Baseline.airpls", "pybaselines", "pybaselines"),
    "preprocessing.scaling.baseline": ("sklearn.preprocessing.StandardScaler", "scikit-learn", "scikit_learn"),
    "preprocessing.scaling.row_l2_normalize": ("sklearn.preprocessing.Normalizer", "scikit-learn", "scikit_learn"),
    "preprocessing.scatter.localized_msc": ("scipy.linalg.lstsq (windowed MSC)", "scipy", "scipy"),
    "preprocessing.scatter.piecewise_msc": ("scipy.linalg.lstsq (windowed MSC)", "scipy", "scipy"),
    "preprocessing.signal_conversion.to_absorbance": ("astropy.units dimensionless to dex", "astropy", "astropy"),
}
RESAMPLER = "preprocessing.resampling.resampler"
SPLICE = "preprocessing.signal_conversion.splice_correction"
AXIS_CONVERSION = "qualification_axis_conversion"
PAIRED_CALIBRATION = "qualification_paired_calibration"
ABSORBANCE = "preprocessing.signal_conversion.to_absorbance"
FLOORED_ABSORBANCE = "astropy.units dimensionless to dex (epsilon floor)"
RAW_ABSORBANCE = "astropy.units dimensionless to dex"
RAW_ABSORBANCE_NOTE = (
    "Stock Astropy Dex uses the supplied transmittance directly. "
    "The adapted reference applies the declared epsilon floor."
)
KUBELKA_MUNK = "preprocessing.signal_conversion.kubelka_munk"
INVERSE_KUBELKA_MUNK = "preprocessing.signal_conversion.from_kubelka_munk"
KM_PROTOCOLS = {
    KUBELKA_MUNK: ("mdatools::prep.ref2km", "epsilon-clip"),
    INVERSE_KUBELKA_MUNK: ("stats::uniroot over mdatools::prep.ref2km", "stock-default"),
}
# Package distributions with recorded versions in the spectral SDK runtime.
SPECTRAL_PACKAGES = {
    "astropy": "astropy", "numpy": "numpy", "pandas": "pandas",
    "pybaselines": "pybaselines", "PyWavelets": "PyWavelets",
    "scikit-learn": "scikit_learn", "scipy": "scipy", "specdal": "specdal",
}


def _batch(runtime, dataset):
    matrices = [np.asarray(dataset[part]["x"], dtype="<f8") for part in ("fit", "evaluate")]
    fit, query = matrices

    def fingerprint(call, values):
        return {"call": call, "shape": list(values.shape),
                "raw_f64le_sha256": hashlib.sha256(values.tobytes()).hexdigest()}

    expected = [fingerprint("fit", fit)]
    calls = runtime["estimator_calls"]
    target = None
    if runtime.get("calibration_target_profile") == "legacy-sdk-numeric-binary32":
        target = np.asarray(dataset["fit"]["y"], dtype=np.float32).astype(np.float64)
        expected.append(fingerprint("fit-target", target.reshape(len(fit), -1)))
    if calls == [*expected, fingerprint("transform", query)]:
        return fit, query, target
    combined = np.concatenate(matrices)
    if calls == [*expected, fingerprint("transform", combined)]:
        return fit, combined, target
    raise ValueError("the archive records additional estimator inputs or different sample rows")


def _fingerprint(call, values):
    matrix = np.ascontiguousarray(values, dtype="<f8")
    return {"call": call, "shape": list(matrix.shape), "raw_f64le_sha256": hashlib.sha256(matrix.tobytes()).hexdigest()}


def _typed_route(method, recipe):
    step = recipe["pipeline"][0]
    return method in {RESAMPLER, SPLICE} or step.get("controller") in CPP_DOMAIN_CONTROLLERS


def _typed_batch(method, cpp):
    from benchmarks.cross_binding.run_domain_transform_qualification import aligned_values

    data = cpp["dataset"]
    fit, evaluate = (np.asarray(data[role]["x"], dtype=np.float64) for role in ("fit", "evaluate"))
    fit_ids = data["fit"]["sample_ids"]
    all_ids = fit_ids + data["evaluate"]["sample_ids"]
    calls = cpp["run"]["runtime"]["estimator_calls"]
    step = cpp["recipe"]["pipeline"][0]
    controller = step.get("controller")
    axis = domain = condition = target = None
    expected = [_fingerprint("fit", fit)]
    if method in {RESAMPLER, SPLICE} or controller == AXIS_CONVERSION:
        axis = np.asarray(data["fit"]["axis"], dtype=np.float64)
        expected.append(_fingerprint("fit-axis", axis))
    if controller == PAIRED_CALIBRATION:
        domain = aligned_values(fit_ids, data["target_domain"], "x")
        expected.append(_fingerprint("target-domain", domain))
    if controller == CPP_EXTERNAL_PARAMETER_CONTROLLER:
        target = aligned_values(fit_ids, data["calibration_d"], "values").reshape(len(fit), -1)
        condition = aligned_values(all_ids, data["all_d"], "values").reshape(len(all_ids), -1)
        if not np.array_equal(target, condition[:len(fit)]):
            raise ValueError("calibration conditions changed between fit and transform")
        expected.append(_fingerprint("fit-target", target))
    query = np.concatenate((fit, evaluate))
    after_apply = []
    if condition is not None:
        after_apply.append(_fingerprint("transform-condition", condition))
    if method == RESAMPLER:
        after_apply.append(_fingerprint("fit-result-axis", step["params"]["target_wavelengths"]))
    expected_calls = [*expected, _fingerprint("transform", query), *after_apply]
    if controller == CPP_ENCODER_CONTROLLER and step["encoding_kind"] == 0:
        expected_calls.append(_fingerprint("transform", fit))
    if calls == expected_calls:
        return fit, query, target, axis, domain, condition
    if condition is None and calls == [*expected, _fingerprint("transform", evaluate), *after_apply]:
        return fit, evaluate, target, axis, domain, condition
    raise ValueError(f"{method}: actual fitted arrays, coordinates or auxiliary inputs differ")


def _reference_versions(method, operator, runtime):
    if method in REFERENCES:
        declared, package, field = REFERENCES[method]
        if operator != declared and (method, operator) != (ABSORBANCE, FLOORED_ABSORBANCE):
            raise ValueError(f"{method}: reference operation differs from the declared standalone call")
        versions = {package: runtime[field], "numpy": runtime["numpy"]}
        if package == "pybaselines":
            versions["scipy"] = runtime["scipy"]
        return versions
    return {package: runtime[field] for package, field in SPECTRAL_PACKAGES.items() if field in runtime}


def operands(root, method, case, revision):
    """Check the archived comparison operands, methods build and actual estimator inputs."""
    paths = [(root / rel).resolve() for rel in (case["cppNative"]["archive"], case["reference"])]
    if any(not path.is_relative_to(root) for path in paths):
        raise ValueError(f"{method}/{case['id']}: archive path leaves the evidence directory")
    cpp, reference = (read_sealed(path) for path in paths)
    runtime = cpp["run"]["runtime"]
    expected = reference["run"]["runtime"]
    step = reference["recipe"]["pipeline"][0]
    typed = _typed_route(method, cpp["recipe"])
    r_reference = method in KM_PROTOCOLS and reference["recipe"]["language"] == "R"
    augmentation = case.get("partition") == "generated_calibration"
    observation = cpp["recipe"]["pipeline"][0]["operator"] == CPP_MULTIBLOCK_OPERATOR
    mixture = case.get("partition") == MIXED_CALIBRATION
    if augmentation:
        _calibration_augmentation(cpp)
    elif not (typed or observation or mixture):
        _batch(runtime, cpp["dataset"])
    for archive, role in ((cpp, "methods"), (reference, "reference")):
        run = archive["run"]
        if (run["method"], run["scenario"], run["mode"], run["role"]) != (method, case["id"], "in-n4a", role):
            raise ValueError(f"{method}/{case['id']}: archive run identity differs")
    if (runtime["library_revision"] != revision or runtime["build_profile"] != "dev-release"
            or (not r_reference and reference["recipe"]["language"] != "Python")
            or (not (r_reference or typed or augmentation or observation or mixture)
                and reference["recipe"].get("compute_dtype") != "float64")
            or cpp["dataset_sha256"] != reference["dataset_sha256"]):
        raise ValueError(f"{method}/{case['id']}: different build, estimator inputs or reference operation")
    if augmentation:
        _reference_augmentation(method, cpp, reference)
    elif mixture:
        _, native, _ = cpp["recipe"]["pipeline"]
        _, oracle, _ = reference["recipe"]["pipeline"]
        if (native["operator"] != CPP_AUGMENTATION_OPERATOR or oracle["operator"] != "scipy_reference.PCG64Mixup"
                or native["method"] != method or oracle["method"] != method or native["params"] != oracle["params"]):
            raise ValueError(f"{method}/{case['id']}: different joint mixture recipes")
    elif observation:
        [tested] = cpp["recipe"]["pipeline"]
        if tested["method"] != method or any(tested[key] != step[key] for key in ("operation", "blocks", "params")):
            raise ValueError(f"{method}/{case['id']}: different multiblock observation scope")
    elif r_reference:
        recipe = reference["recipe"]
        tested, observed = recipe["pipeline"][-2:]
        if ((tested["operator"], recipe["protocol"]) != KM_PROTOCOLS[method]
                or observed["operator"] != "qualification_capture_transformed_rows"
                or cpp["recipe"]["pipeline"][0]["method"] != method):
            raise ValueError(f"{method}/{case['id']}: unexpected Kubelka–Munk reference")
    elif typed:
        tested, observed = cpp["recipe"]["pipeline"]
        if (tested.get("method") != method or tested.get("operator") != CPP_REFERENCE_OPERATOR
                or observed["operator"] != "qualification_capture_spectra"
                or tested.get("controller") != step.get("controller")):
            raise ValueError(f"{method}/{case['id']}: different typed transform protocol")
    elif method not in REFERENCES:
        for archive in (cpp, reference):
            recipe = archive["recipe"]["pipeline"]
            if (len(recipe) != 2 or "controller" in recipe[0]
                    or recipe[1]["operator"] != "qualification_capture_spectra"):
                raise ValueError(f"{method}/{case['id']}: requires a specialized standalone transform route")
            [output] = archive["result"]["outputs"]
            layout = recipe[1].get("params", {})
            evaluation = archive["dataset"]["evaluate"]
            if not layout:
                coordinates, unit = evaluation["axis"], evaluation["axis_unit"]
            elif set(layout) == {"output"} and layout["output"] in POSITIONAL_OUTPUT_UNITS:
                coordinates = list(range(1, output["shape"][1] + 1))
                unit = POSITIONAL_OUTPUT_UNITS[layout["output"]]
            else:
                raise ValueError(f"{method}/{case['id']}: unknown evaluation coordinates")
            if (output["sample_ids"] != evaluation["sample_ids"] or output["axis"] != coordinates
                    or output["axis_unit"] != unit):
                raise ValueError(f"{method}/{case['id']}: transform changes the recorded evaluation grid")
        if cpp["recipe"]["pipeline"][0].get("method") != method:
            raise ValueError(f"{method}/{case['id']}: C++ recipe names another method")
    identity = {"nativeArchiveSha256": cpp["sha256"], "referenceArchiveSha256": reference["sha256"],
                "datasetSha256": cpp["dataset_sha256"], "revision": revision,
                "librarySha256": runtime["native_library_sha256"], "probeSha256": runtime["native_probe_sha256"]}
    if r_reference:
        identity["versions"] = {key: expected[key] for key in ("R", "mdatools", "stats")}
        identity["callableSha256"] = expected["callable_sha256"]
    else:
        identity.update(python=expected["python"], versions=_reference_versions(method, step["operator"], expected))
    return cpp, reference, identity


def check(case, cpp, reference, identity, receipt):
    if (receipt["schema"], receipt["identity"]) != (SCHEMA, identity):
        raise ValueError(f"{case['id']}: standalone receipt names another experiment")
    observed = {side: {"outputs": [receipt[side]]} for side in ("cpp", "reference")}
    for side, run in (("cpp", cpp), ("reference", reference)):
        _check_spectral_output(case, side, run, receipt[side])
    comparison = _spectral_comparison(case, observed)
    if comparison != receipt["comparison"]:
        raise ValueError(f"{case['id']}: numerical comparison does not reproduce")
    return comparison


def _check_spectral_output(case, label, run, fresh):
    [archived] = run["result"]["outputs"]
    keys = ("name", "sample_ids", "axis", "axis_unit", "shape")
    if (fresh["dtype"] != "float64" or any(fresh[key] != archived[key] for key in keys)
            or fresh.get("raw_fitted_axis") != archived.get("raw_fitted_axis")
            or not np.array_equal(np.asarray(fresh["values"], dtype=archived["dtype"]), archived["values"])):
        raise ValueError(f"{case['id']}: standalone {label} differs at the archived SDK storage precision")
    if fresh.get("partition") == MIXED_CALIBRATION:
        validate_mixed_calibration(fresh, run["dataset"], method_id=run["run"]["method"])
        target = fresh["y"]
        if run["recipe"]["pipeline"][-1]["operator"] == "qualification_capture_mixed_calibration":
            # This SDK observer reads the mixed target from its binary32 target store.
            target = np.asarray(target, dtype=np.float32).tolist()
        if (target != archived["y"] or any(fresh[key] != archived[key] for key in ("parent_ids", "parent_weights"))):
            raise ValueError(f"{case['id']}: standalone {label} produced different mixture lineage or targets")


def raw_absorbance_operand(root, case, reference):
    """Verify the unfloored Astropy callable and dataset in a floored-reference experiment."""
    relative, = (Path(link["path"]) for link in case["libraryArchives"]
                 if Path(link["path"]).name == "astropy-raw-dex.n4a")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{case['id']}: raw Astropy archive path leaves the evidence directory")
    raw = read_sealed(path)
    step = raw["recipe"]["pipeline"][0]
    canonical = reference["recipe"]["pipeline"][0]
    runtime = raw["run"]["runtime"]
    if ((raw["run"]["method"], raw["run"]["scenario"], raw["run"]["role"]) != (ABSORBANCE, case["id"], "third_party")
            or canonical["operator"] != FLOORED_ABSORBANCE or step["operator"] != RAW_ABSORBANCE
            or step["params"] != {"is_percent": canonical["params"]["is_percent"]}
            or reference["dataset_sha256"] != raw["dataset_sha256"]
            or any(runtime[key] != reference["run"]["runtime"][key] for key in ("python", "numpy", "astropy"))):
        raise ValueError(f"{case['id']}: raw Astropy does not reproduce the declared transmittance profile")
    return raw


def raw_absorbance_check(root, case, reference, receipt):
    raw = raw_absorbance_operand(root, case, reference)
    observed = receipt["rawAstropy"]
    if observed["archiveSha256"] != raw["sha256"]:
        raise ValueError(f"{case['id']}: standalone Astropy names another archive")
    _check_spectral_output(case, "raw Astropy", raw, observed["output"])
    inputs = {"raw": {"outputs": [observed["output"]]}, "reference": {"outputs": [receipt["reference"]]}}
    comparison = spectral_comparison(inputs, "raw", "reference", "direct_vs_live_reference",
                                     {"atol": case["tolerance"], "rtol": case.get("relativeTolerance", 0.0)})
    if comparison != observed["comparison"]:
        raise ValueError(f"{case['id']}: standalone raw Astropy delta does not reproduce")
    return comparison, raw["run"]["runtime"]["astropy"]


def _calibration_augmentation(cpp):
    """Extract the scope of one seeded, one-to-one calibration augmentation."""
    control, transform, observer = cpp["recipe"]["pipeline"]
    if (control["operator"] != "sample_augmentation"
            or control["params"] != {"count": 1, "selection": "all", "variation_scope": "batch"}
            or observer["operator"] != "qualification_capture_augmented_calibration"
            or transform["operator"] != CPP_AUGMENTATION_OPERATOR
            or type(transform["params"].get("seed")) is not int):
        raise ValueError("the augmentation needs a specialized standalone lineage check")
    calibration, test = (cpp["dataset"][part] for part in ("fit", "evaluate"))
    fit = np.asarray(calibration["x"], dtype="<f8")
    if cpp["run"]["runtime"]["estimator_calls"] != [
        {"call": "augment", "shape": list(fit.shape), "raw_f64le_sha256": hashlib.sha256(fit.tobytes()).hexdigest()}
    ]:
        raise ValueError("the augmentation records a different calibration batch")
    [archived] = cpp["result"]["outputs"]
    generated_start = len(fit) + len(test["sample_ids"])
    if (archived["sample_ids"] != [f"sample:{i}" for i in range(generated_start, generated_start + len(fit))]
            or archived["origin_ids"] != calibration["sample_ids"]
            or archived["origin_sample_indices"] != list(range(len(fit)))
            or archived["y"] != np.asarray(calibration["y"], dtype=np.float32).reshape(-1).tolist()
            or archived["axis"] != calibration["axis"] or archived["axis_unit"] != calibration["axis_unit"]):
        raise ValueError("the generated rows do not preserve one-to-one calibration lineage")
    return fit, transform["params"], calibration["axis"]


def _reference_augmentation(method, cpp, reference):
    a_control, a_step, a_observer = cpp["recipe"]["pipeline"]
    b_control, b_step, b_observer = reference["recipe"]["pipeline"]
    if (a_control != b_control or a_observer.get("operator") != b_observer.get("operator")
            or a_step["method"] != method
            or b_step.get("shared_profile", [])[:1] != [method]
            or a_step["params"] != b_step["params"]
            or not b_step["operator"].startswith(("numpy_reference.", "scipy_reference."))):
        raise ValueError(f"{method}: reference augmentation does not declare the same batch, seed and parameters")
    keys = ("partition", "sample_ids", "origin_ids", "origin_sample_indices", "y")
    native, source = (record["result"]["outputs"][0] for record in (cpp, reference))
    if any(native[key] != source[key] for key in keys):
        raise ValueError(f"{method}: augmentation outputs identify different calibration observations")
    return b_step


def portable_operand(root, method, case, revision):
    """Read the sealed C++ pipeline which is the reference for an original operation."""
    operand = case["cppReference"]
    paths = [(root / rel).resolve() for rel in (operand["archive"], case["native"])]
    if any(not path.is_relative_to(root) for path in paths):
        raise ValueError(f"{method}/{case['id']}: archive path leaves the evidence directory")
    cpp, source = map(read_sealed, paths)
    run, recipe = cpp["run"], cpp["recipe"]
    runtime = run["runtime"]
    if ((run["method"], run["scenario"], run["mode"]) != (method, case["id"], "in-n4a")
            or not is_cpp_pipeline_reference(recipe, run)
            or runtime["library_revision"] != revision or runtime["build_profile"] != "dev-release"
            or not (runtime["source_archive_sha256"] == operand["sourceArchiveSha256"] == source["sha256"])
            or cpp["dataset_sha256"] != source["dataset_sha256"]):
        raise ValueError(f"{method}/{case['id']}: C++ reference was recorded on a different fixture or build")
    nodes = recipe["pipeline"]
    if len(nodes) == 3 and nodes[1].get("operator") == CPP_AUGMENTATION_OPERATOR:
        if case.get("partition") != MIXED_CALIBRATION:
            _calibration_augmentation(cpp)
    elif (len(nodes) == 2 and nodes[0].get("operator") == CPP_REFERENCE_OPERATOR
            and nodes[0].get("method") == method and nodes[1].get("operator") == "qualification_capture_spectra"):
        if not _typed_route(method, recipe):
            _batch(runtime, cpp["dataset"])
    else:
        raise ValueError(f"{method}/{case['id']}: requires a specialized standalone reference route")
    identity = {"nativeArchiveSha256": cpp["sha256"], "datasetSha256": cpp["dataset_sha256"], "revision": revision,
                "librarySha256": runtime["native_library_sha256"], "probeSha256": runtime["native_probe_sha256"]}
    return cpp, identity


def portable_result(case, cpp, identity, receipt):
    if (receipt["schema"], receipt["identity"]) != (PORTABLE_SCHEMA, identity):
        raise ValueError(f"{case['id']}: standalone receipt names another C++ reference")
    _check_spectral_output(case, "C++", cpp, receipt["cpp"])
    return receipt["cpp"]


def measure_portable(root, method, case, build, revision):
    from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

    cpp, identity = portable_operand(root, method, case, revision)
    meta = build["metadata"]
    mixture = case.get("partition") == MIXED_CALIBRATION
    if (identity["librarySha256"] != meta["library_sha256"]
            or (not mixture and identity["probeSha256"] != meta["native_probe_sha256"])):
        raise ValueError(f"{method}/{case['id']}: standalone C++ build differs from the pipeline")
    nodes = cpp["recipe"]["pipeline"]
    if mixture:
        result, elapsed = _native_mixture(method, cpp, build, revision)
    elif _typed_route(method, cpp["recipe"]):
        batch = _typed_batch(method, cpp)
        values, measured_axis, elapsed = _typed_native(method, cpp, batch, build, revision)
        result = _typed_output(cpp, values, measured_axis)
    else:
        axis = None
        if len(nodes) == 3:
            from n4m.roles import method_class

            fit, params, coordinates = _calibration_augmentation(cpp)
            query, target = fit, None
            if method_class(method).input_requirements()["axis"] != "none":
                axis = np.asarray(coordinates, dtype=np.float64)
        else:
            fit, query, target = _batch(cpp["run"]["runtime"], cpp["dataset"])
            params = nodes[0]["params"]
        values, elapsed = probe_transform(build["probe"], build["library_path"], revision, meta["library_version"],
                                          method, params, fit, query, target, axis, False, env=build["env"], threads=1)
        [archived] = cpp["result"]["outputs"]
        result = {**archived, "dtype": "float64", "values": values[-len(archived["sample_ids"]):].tolist()}
    receipt = {"schema": PORTABLE_SCHEMA, "identity": identity, "cpp": result,
               "timing": {"cpp": elapsed, "host": {**execution_host(), "threads_per_cell": 1}}}
    portable_result(case, cpp, identity, receipt)
    return receipt


def reviewed_limit(case, cpp, reference, comparison):
    """Credit a reproduced limitation only on the same inputs, options and reference versions."""
    limit = SDK_LIMITS.get((cpp["run"]["method"], case["id"]))
    if comparison["status"] != "fail" or not limit:
        return None
    digest, operator, versions, params, ref_params, atol, bound, note = limit
    node = reference["recipe"]["pipeline"][0]
    runtime = reference["run"]["runtime"]
    if (cpp["dataset_sha256"] == reference["dataset_sha256"] == digest and node["operator"] == operator
            and cpp["recipe"]["pipeline"][0]["params"] == params and node["params"] == ref_params
            and comparison["atol"] == atol and atol < comparison["max_abs_error"] <= bound
            and any(all(runtime.get(key) == value for key, value in pin.items()) for pin in versions)):
        return note


def _typed_native(method, cpp, batch, build, revision):
    from benchmarks.cross_binding.run_domain_transform_qualification import native_encoding_params
    from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

    fit, query, target, axis, domain, condition = batch
    step = cpp["recipe"]["pipeline"][0]
    controller = step.get("controller")
    params = step["params"]
    orient = controller == CPP_ENCODER_CONTROLLER and step["encoding_kind"] == 0
    if controller == CPP_ENCODER_CONTROLLER:
        params = native_encoding_params(step["encoding_kind"], params)
    output_axis = method == RESAMPLER or controller == AXIS_CONVERSION

    def native(values, read_axis):
        return probe_transform(
            build["probe"], build["library_path"], revision, build["metadata"]["library_version"],
            method, params, fit, values, target, axis, read_axis, target_domain=domain,
            evaluation_target=condition, env=build["env"], threads=build["metadata"]["effective_threads"],
        )

    result, cpp_ms = native(query, output_axis)
    actual, cpp_axis = result if output_axis else (result, None)
    if orient:
        calibration, elapsed = native(fit, False)
        actual *= _component_signs(calibration)
        cpp_ms += elapsed
    return actual, cpp_axis, cpp_ms


def _typed_output(record, values, measured_axis):
    [archived] = record["result"]["outputs"]
    row = {**archived, "dtype": "float64", "values": values[-len(archived["sample_ids"]):].tolist()}
    if measured_axis is not None:
        coordinates = np.asarray(measured_axis, dtype=np.float64).ravel().tolist()
        if record["recipe"]["pipeline"][0].get("controller") == AXIS_CONVERSION:
            row["raw_fitted_axis"] = coordinates
            coordinates = [float(f"{value:.12g}") for value in coordinates]
        row["axis"] = coordinates
    return row


def _measure_typed(method, cpp, reference, build, revision):
    from threadpoolctl import threadpool_limits

    from benchmarks.cross_binding.run_domain_transform_qualification import LocalVarianceReference, REFERENCE_FACTORIES
    from benchmarks.cross_binding.run_transform_qualification import transform_estimator

    batch = _typed_batch(method, cpp)
    fit, query, target, axis, domain, condition = batch
    declared = reference["recipe"]["pipeline"][0]
    controller = declared.get("controller")
    actual, cpp_axis, cpp_ms = _typed_native(method, cpp, batch, build, revision)
    with threadpool_limits(limits=1):
        start = perf_counter()
        if controller:
            estimator = REFERENCE_FACTORIES[declared["operator"]](**declared["params"])
        else:
            estimator = transform_estimator(declared["operator"], declared["params"])
        ref_axis = None
        if controller == PAIRED_CALIBRATION:
            expected = estimator.fit(fit, X_target=domain).transform(query)
        elif controller == CPP_EXTERNAL_PARAMETER_CONTROLLER:
            expected = estimator.fit(fit, target.ravel()).transform_with_d(query, condition.ravel())
        elif controller == AXIS_CONVERSION:
            expected = estimator.fit(fit, axis=axis).transform(query)
            ref_axis = estimator.fit_result_["axis"]
        elif method == RESAMPLER:
            expected = estimator.fit(fit, wavelengths=axis).transform(query)
            ref_axis = estimator.interpolator_params_["target_wavelengths"]
        else:
            expected = estimator.fit(fit).transform(query)
            if isinstance(estimator, LocalVarianceReference):
                expected *= _component_signs(estimator.transform(fit))
        reference_ms = (perf_counter() - start) * 1000

    outputs = {"cpp": _typed_output(cpp, actual, cpp_axis), "reference": _typed_output(reference, expected, ref_axis)}
    return outputs, cpp_ms, reference_ms


def _component_signs(calibration):
    anchor = calibration[np.argmax(np.abs(calibration), axis=0), np.arange(calibration.shape[1])]
    return np.copysign(1, anchor)


def _measure_km(method, cpp, reference, identity, build, revision):
    from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
    from benchmarks.cross_binding.spectral_live_evidence import KM_DEFAULT_EPSILON, r_km_stock

    fit, query, target = _batch(cpp["run"]["runtime"], cpp["dataset"])
    params = cpp["recipe"]["pipeline"][0]["params"]
    scale = 100 if params["is_percent"] else 1
    epsilon = params.get("epsilon", KM_DEFAULT_EPSILON)
    forward = method == KUBELKA_MUNK
    expected_unit = "percent" if not forward and scale == 100 else "fraction"
    if reference["recipe"]["pipeline"][-2]["params"]["reflectance_unit"] != expected_unit:
        raise ValueError("the C++ and R recipes declare different reflectance units")
    actual, cpp_ms = probe_transform(build["probe"], build["library_path"], revision,
                                     build["metadata"]["library_version"], method, params, fit, query,
                                     target, None, False, env=build["env"], threads=1)
    heldout = np.asarray(reference["dataset"]["evaluate"]["x"], dtype=np.float64)
    evidence, timing = {}, {}
    expected, _ = r_km_stock(heldout, "forward" if forward else "inverse",
                             scale=scale, epsilon=epsilon, evidence=evidence, timing=timing)
    adapter = evidence["adapter"]
    if adapter:
        recorded = reference["recipe"]["pipeline"][0]["params"]
        expected_adapter = {**{key: value for key, value in recorded.items() if key not in {"calibration", "heldout"}},
                            **recorded["heldout"]}
        if expected_adapter != adapter:
            raise ValueError("the CLI adapter selected different reflectance values")
    if (forward != bool(adapter) or evidence["callable_sha256"] != identity["callableSha256"]
            or any(evidence[key] != value for key, value in identity["versions"].items())):
        raise ValueError("the standalone R callable or package versions differ from the SDK archive")
    outputs = {"cpp": _typed_output(cpp, actual, None),
               "reference": _typed_output(reference, expected if forward else expected * scale, None)}
    return outputs, cpp_ms, timing["reference"]


def _measure_augmentation(method, cpp, reference, build, revision):
    from threadpoolctl import threadpool_limits

    from n4m.roles import method_class

    from benchmarks.cross_binding.run_augmentation_qualification import SharedReference, is_declared
    from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

    fit, params, coordinates = _calibration_augmentation(cpp)
    step = _reference_augmentation(method, cpp, reference)
    axis = np.asarray(coordinates, dtype=np.float64) if method_class(method).input_requirements()["axis"] != "none" else None
    actual, cpp_ms = probe_transform(build["probe"], build["library_path"], revision,
                                     build["metadata"]["library_version"], method, params, fit, fit,
                                     None, axis, False, env=build["env"], threads=1)
    estimator = SharedReference(method, step["shared_profile"][1], params, in_process=is_declared(step["operator"]))
    with threadpool_limits(limits=1):
        start = perf_counter()
        expected = estimator.fit(fit).transform(fit)
        reference_ms = (perf_counter() - start) * 1000
    return {"cpp": _typed_output(cpp, actual, None), "reference": _typed_output(reference, expected, None)}, cpp_ms, reference_ms


SOPLS_STOCK_FIELD = "standaloneSoplsReceipt"
SOPLS_STOCK_SCHEMA = "nirs4all-methods.standalone-sopls.v1"


def measure_stock_sopls(root, case):
    """Observe the stock R S3 prediction on the same fit and held-out rows."""
    from benchmarks.cross_binding.diagnostic_live_cases import sopls_r_predict

    link, = case["libraryArchives"]
    archive = read_sealed(root / link["path"])
    [step] = archive["recipe"]["pipeline"]
    [expected] = archive["result"]["outputs"]
    fit, query = (archive["dataset"][part] for part in ("fit", "evaluate"))
    target = np.asarray(fit["y"], dtype=np.float32).astype(np.float64).reshape(len(fit["x"]), -1)
    heldout, predict_train, fitted_train, runtime = sopls_r_predict(
        np.asarray(fit["x"], dtype=np.float64), target, step["blocks"], np.asarray(query["x"], dtype=np.float64),
        step["params"]["n_components_per_block"], measure=True,
    )
    output = {**expected, "values": heldout.tolist(),
              "stock_calibration": {"sample_ids": fit["sample_ids"], "predicted": predict_train.tolist(),
                                    "fitted": fitted_train.tolist()}}
    return {"schema": SOPLS_STOCK_SCHEMA, "archiveSha256": archive["sha256"],
            "datasetSha256": archive["dataset_sha256"], "output": output, "runtime": runtime}


def stock_sopls_row(root, case, direct, declaration, receipt):
    """Verify the direct alternative against its archive and the portable C++ output."""
    from benchmarks.cross_binding.diagnostic_live_cases import SO_PLS, SO_PLS_R_PREDICT_OPERATOR

    link, = case["libraryArchives"]
    archive = read_sealed(root / link["path"])
    [step] = archive["recipe"]["pipeline"]
    [expected] = archive["result"]["outputs"]
    output, runtime = receipt["output"], receipt["runtime"]
    if (receipt["schema"] != SOPLS_STOCK_SCHEMA or receipt["archiveSha256"] != archive["sha256"]
            or archive["dataset_sha256"] != receipt["datasetSha256"] or archive["dataset_sha256"] != direct["identity"]["datasetSha256"]
            or archive["run"]["method"] != SO_PLS or step["operator"] != SO_PLS_R_PREDICT_OPERATOR
            or declaration["version"] != f'R {runtime["R"]}; multiblock {runtime["multiblock"]}'
            or output != expected or output["sample_ids"] != direct["cpp"]["sample_ids"]
            or not np.isfinite(runtime["milliseconds"]) or runtime["milliseconds"] < 0):
        raise ValueError(f"{case['id']}: the stock SO-PLS call differs from its archived execution")
    values, cpp = (np.asarray(row["values"], dtype=np.float64) for row in (output, direct["cpp"]))
    if values.shape != cpp.shape or not np.isfinite(values).all():
        raise ValueError("the stock SO-PLS observation changed shape or returned nonfinite data")
    delta = float(np.max(np.abs(values - cpp)))
    tolerance = declaration["referenceDelta"]["tolerance"]
    return {**declaration, "milliseconds": runtime["milliseconds"],
            "referenceDelta": {**declaration["referenceDelta"], "value": delta},
            "referenceCheck": "pass" if delta <= tolerance else "informational"}


def _measure_multiblock(method, cpp, reference, build, revision):
    from benchmarks.cross_binding.cpp_pipeline_diagnostics import runner_identity
    from benchmarks.cross_binding.run_multiblock_observation_sdk import FIT_RESULT_OBSERVATIONS, observe

    [step] = cpp["recipe"]["pipeline"]
    [reference_step] = reference["recipe"]["pipeline"]
    [saved] = cpp["result"]["outputs"]
    dataset = cpp["dataset"]
    runtime = cpp["run"]["runtime"]
    metadata = build["metadata"]
    fit, query = (np.asarray(dataset[part]["x"], dtype=np.float64) for part in ("fit", saved["input_partition"]))
    targets = dataset["fit"]["y"]
    targets = None if targets is None else np.asarray(targets, dtype=np.float32).astype(np.float64).reshape(len(fit), -1)
    expected_calls = [_fingerprint("fit-observe", fit)]
    if step["operation"] == "heldout_predict":
        expected_calls.extend((_fingerprint("fit-target", targets), _fingerprint("predict", query)))
    if expected_calls != runtime["estimator_calls"]:
        raise ValueError(f"{method}: observed multiblock arrays differ from the SDK call")
    tool = {"native_probe": {"probe": str(build["probe"]), "library": str(build["library_path"]),
                             "revision": revision, "version": metadata["library_version"]}}
    if (method, step["operation"]) in FIT_RESULT_OBSERVATIONS:
        directory = build["library_path"].parents[2]
        profile = runner_identity(directory.parent, directory.name, revision,
                                  directory / "bench/cpp/n4m_standalone_role_runner")
        probe_sha = profile["native_probe_sha256"]
        tool = {"native_runner": profile["probe"]}
    else:
        probe_sha = metadata["native_probe_sha256"]
    if probe_sha != runtime["native_probe_sha256"]:
        raise ValueError(f"{method}: multiblock runner differs from the SDK witness")
    start = perf_counter()
    actual, _ = observe(fit, targets, query, {**step, **tool})
    cpp_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    expected, versions = observe(fit, targets, query, reference_step)
    reference_ms = (perf_counter() - start) * 1000
    environment = reference["run"]["runtime"]
    if any(environment.get(key) != value for key, value in versions.items()):
        raise ValueError(f"{method}: multiblock reference library or release differs")
    return {"cpp": _typed_output(cpp, actual, None), "reference": _typed_output(reference, expected, None)}, cpp_ms, reference_ms


def _native_mixture(method, cpp, build, revision):
    from benchmarks.cross_binding.cpp_pipeline_diagnostics import runner_identity
    from benchmarks.cross_binding.sdk_mixture_route import raw_sha256, standalone_mixture

    _, node, _ = cpp["recipe"]["pipeline"]
    runtime = cpp["run"]["runtime"]
    scenario = cpp["run"]["scenario"]
    data = cpp["dataset"]
    params = node["params"]
    if node["method"] != method or type(params.get("seed")) is not int:
        raise ValueError(f"{method}: no fixed mixture seed or different method")
    fit = np.asarray(data["fit"]["x"], dtype=np.float32)
    targets = np.asarray(data["fit"]["y"], dtype=np.float32).reshape(-1, 1)
    if runtime["estimator_calls"] != [{"call": "mixture", "params": {**params, "return_lineage": True},
                                       "x_shape": list(fit.shape), "y_shape": list(targets.shape),
                                       "x_raw_f64le_sha256": raw_sha256(fit), "y_raw_f64le_sha256": raw_sha256(targets)}]:
        raise ValueError(f"{method}: contrary mixture request recorded in the SDK")
    directory = build["library_path"].parents[2]
    profile = runner_identity(directory.parent, directory.name, revision, directory / "bench/cpp/n4m_standalone_role_runner")
    if profile["native_probe_sha256"] != runtime["native_probe_sha256"]:
        raise ValueError(f"{method}: mixture role runner differs from the SDK witness")
    start = perf_counter()
    result = standalone_mixture(scenario, data, method, params, profile["probe"])
    return result, (perf_counter() - start) * 1000


def _measure_mixture(method, cpp, reference, build, revision):
    from benchmarks.cross_binding.run_mixup_qualification import independent_mix
    from benchmarks.cross_binding.sdk_mixture_route import lineage_output

    actual, cpp_ms = _native_mixture(method, cpp, build, revision)
    data = reference["dataset"]
    _, step, _ = reference["recipe"]["pipeline"]
    fit = np.asarray(data["fit"]["x"], dtype=np.float32).astype(np.float64)
    target = np.asarray(data["fit"]["y"], dtype=np.float32).astype(np.float64).reshape(-1, 1)
    start = perf_counter()
    values = independent_mix(fit, target, step["params"])
    reference_ms = (perf_counter() - start) * 1000
    expected = lineage_output(reference["run"]["scenario"], data, *values, "Recorded calibration axis")
    # Generated labels belong to the host. The parent IDs and weights bind the compared rows.
    expected["sample_ids"] = reference["result"]["outputs"][0]["sample_ids"]
    return {"cpp": actual, "reference": expected}, cpp_ms, reference_ms


def measure(root, method, case, build, revision):
    from threadpoolctl import threadpool_limits

    from benchmarks.cross_binding.run_transform_qualification import Float64Transformer, transform_estimator
    from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

    cpp, reference, identity = operands(root, method, case, revision)
    metadata = build["metadata"]
    r_reference = reference["recipe"]["language"] == "R"
    observation = cpp["recipe"]["pipeline"][0]["operator"] == CPP_MULTIBLOCK_OPERATOR
    mixture = case.get("partition") == MIXED_CALIBRATION
    if (identity["librarySha256"] != metadata["library_sha256"]
            or (not (observation or mixture) and identity["probeSha256"] != metadata["native_probe_sha256"])
            or (not r_reference and (identity["python"] != platform.python_version()
                or any(version(package) != pin for package, pin in identity["versions"].items())))):
        raise ValueError(f"{method}/{case['id']}: standalone runtime identity differs from the archives")
    if r_reference:
        outputs, cpp_ms, reference_ms = _measure_km(method, cpp, reference, identity, build, revision)
        return _receipt(case, cpp, reference, identity, outputs, cpp_ms, reference_ms)
    if case.get("partition") == "generated_calibration":
        outputs, cpp_ms, reference_ms = _measure_augmentation(method, cpp, reference, build, revision)
        return _receipt(case, cpp, reference, identity, outputs, cpp_ms, reference_ms)
    if observation:
        outputs, cpp_ms, reference_ms = _measure_multiblock(method, cpp, reference, build, revision)
        return _receipt(case, cpp, reference, identity, outputs, cpp_ms, reference_ms)
    if mixture:
        outputs, cpp_ms, reference_ms = _measure_mixture(method, cpp, reference, build, revision)
        return _receipt(case, cpp, reference, identity, outputs, cpp_ms, reference_ms)
    if _typed_route(method, cpp["recipe"]):
        outputs, cpp_ms, reference_ms = _measure_typed(method, cpp, reference, build, revision)
        return _receipt(case, cpp, reference, identity, outputs, cpp_ms, reference_ms)
    x, query, target = _batch(cpp["run"]["runtime"], cpp["dataset"])
    evaluate_count = len(cpp["dataset"]["evaluate"]["sample_ids"])
    step = reference["recipe"]["pipeline"][0]
    native_params = cpp["recipe"]["pipeline"][0]["params"]
    # When the recipe captures components, reproduce the calibration-only sign rule
    # before comparing the held-out coordinates.
    observer = reference["recipe"]["pipeline"][1]
    orient = observer.get("params", {}).get("output") == "component_scores"
    actual, cpp_ms = probe_transform(build["probe"], build["library_path"], revision, metadata["library_version"],
                                     method, native_params, x, query, target, None, False,
                                     env=build["env"], threads=1)
    if orient:
        fit_scores, _ = probe_transform(build["probe"], build["library_path"], revision, metadata["library_version"],
                                        method, native_params, x, x, target, None, False,
                                        env=build["env"], threads=1)
        actual = actual * _component_signs(fit_scores)
    with threadpool_limits(limits=1):
        start = perf_counter()
        estimator = transform_estimator(step["operator"], step["params"])
        if orient:
            estimator = Float64Transformer(estimator, orient_components=True)
        expected = estimator.fit(x, target).transform(query)
        reference_ms = (perf_counter() - start) * 1000
    outputs = {side: {**run["result"]["outputs"][0], "dtype": "float64", "values": values.tolist(),
                      "axis_provenance": "Held-out axis in the archived dataset"}
               for side, run, values in (("cpp", cpp, actual[-evaluate_count:]),
                                        ("reference", reference, expected[-evaluate_count:]))}
    receipt = _receipt(case, cpp, reference, identity, outputs, cpp_ms, reference_ms)
    if method == ABSORBANCE and step["operator"] == FLOORED_ABSORBANCE:
        raw = raw_absorbance_operand(root, case, reference)
        raw_step = raw["recipe"]["pipeline"][0]
        with threadpool_limits(limits=1):
            start = perf_counter()
            raw_values = transform_estimator(raw_step["operator"], raw_step["params"]).fit(x).transform(query)
            raw_ms = (perf_counter() - start) * 1000
        [archived] = raw["result"]["outputs"]
        output = {**archived, "dtype": "float64", "values": raw_values[-evaluate_count:].tolist()}
        raw_outputs = {"raw": {"outputs": [output]}, "reference": {"outputs": [outputs["reference"]]}}
        measured = spectral_comparison(raw_outputs, "raw", "reference", "direct_vs_live_reference",
                                       {"atol": case["tolerance"], "rtol": case.get("relativeTolerance", 0.0)})
        receipt["rawAstropy"] = {"archiveSha256": raw["sha256"], "output": output, "comparison": measured,
                                 "milliseconds": raw_ms}
        raw_absorbance_check(root, case, reference, receipt)
    return receipt


def _receipt(case, cpp, reference, identity, outputs, cpp_ms, reference_ms):
    observed = {side: {"outputs": [item]} for side, item in outputs.items()}
    comparison = _spectral_comparison(case, observed)
    receipt = {"schema": SCHEMA, "identity": identity, **outputs, "comparison": comparison,
               "timing": {"cpp": cpp_ms, "reference": reference_ms, "host": {**execution_host(), "threads_per_cell": 1}}}
    check(case, cpp, reference, identity, receipt)
    return receipt


def _spectral_comparison(case, observed):
    return spectral_comparison(observed, "cpp", "reference", "direct_vs_live_reference",
                               {"atol": case["tolerance"], "rtol": case.get("relativeTolerance", 0.0)},
                               axis_rtol=FITTED_AXIS_RTOL)


def campaign(args):
    from benchmarks.cross_binding.qualify_spectral_variants import identify_build

    base = args.preview.resolve(strict=True)
    out = args.out.resolve()
    if out.exists() or out.is_relative_to(base):
        raise ValueError("The output must be a new directory outside the measured preview")
    index = json.loads((base / "index.json").read_bytes())
    build = identify_build(args.build_root, "native_c_abi", "dev-release", args.revision)
    statuses, refused = Counter(), []
    methods = args.method or (index if args.shared_grid or args.native_reference else REFERENCES)
    native_references = set()
    if args.native_reference:
        composition = json.loads(args.native_reference.read_bytes())
        native_references = {row["id"] for row in composition["methods"]
                             if (row.get("canonicalReference") or {}).get("kind") == "native"}
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "preview"
        copy_file = os.link if base.stat().st_dev == Path(temp).stat().st_dev else shutil.copy2
        selected = {}
        for method in methods:
            entry = index[method]
            cases = [case for case in entry["cases"] if case.get("kind") == "spectra"
                     and not case.get("exploratory") and FIELD not in case
                     and ((method in native_references and case.get("cppReference")) if args.native_reference
                          else case.get("cppNative"))]
            if not cases and args.method and not (args.shared_grid or args.native_reference):
                raise ValueError(f"{method}: no qualified transform inputs")
            for case in cases:
                try:
                    runner = measure_portable if args.native_reference else measure
                    receipt = runner(base, method, case, build, args.revision)
                except (ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
                    if not (args.shared_grid or args.native_reference):
                        raise
                    refused.append({"method": method, "case": case["id"], "reason": str(error)})
                    continue
                if method not in selected:
                    selected[method] = entry
                    shutil.copytree(base / method, stage / method, copy_function=copy_file)
                relative = Path(method) / case["id"] / "spectral-direct.json"
                if (stage / relative).exists():
                    raise FileExistsError(stage / relative)
                write_json(stage / relative, receipt)
                case[FIELD] = relative.as_posix()
                if args.native_reference:
                    statuses["portable_match"] += 1
                    print(f"{method}/{case['id']}: matched the C++ pipeline", flush=True)
                    continue
                result = receipt["comparison"]
                statuses[result["status"]] += 1
                print(f"{method}/{case['id']}: {result['status']} (max absolute difference {result['max_abs_error']:.9g})",
                      flush=True)
        if selected:
            write_json(stage / "index.json", selected)
            stage.rename(out)
    print(json.dumps({"comparisons": statuses, "refused": refused}, indent=2))
    return int(bool(refused) or not selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "build-root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--method", action="append")
    parser.add_argument("--shared-grid", action="store_true",
                        help="Measure the archived single-node Python transforms with a preserved grid")
    parser.add_argument("--native-reference", type=Path, metavar="COMPOSITION",
                        help="Measure standalone C++ where the catalog names it as the reference")
    raise SystemExit(campaign(parser.parse_args()))
