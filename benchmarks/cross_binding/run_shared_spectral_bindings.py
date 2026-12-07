# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Call the standalone transform and prediction bindings on verified CLI/n4a fixtures."""

import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import run_matched_direct_spectral_hosts as hosts
from benchmarks.cross_binding import spectral_direct_evidence as direct
from benchmarks.cross_binding import standalone_prediction_evidence as prediction
from benchmarks.cross_binding.method_operations import role_method
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_REFERENCE_OPERATOR,
    MIXED_CALIBRATION,
    validate_mixed_calibration,
    write_json,
)
from benchmarks.cross_binding.reference_identity_proof import read_sealed
from benchmarks.cross_binding.standalone_build_evidence import _delta, _evidence

FIELD = "standaloneBindingReceipt"
SCHEMA = "nirs4all-methods.standalone-spectral-bindings.v1"
LANGUAGES = {"python": "Python", "r": "R", "js_wasm": "JavaScript", "octave": "Octave",
             "rust_linked": "Rust", "rust_dynamic": "Rust"}


def _scope(root, method, case, revision):
    kind, owner, identity, [portable] = _evidence(root, method, case, revision)
    if kind != "spectra" or case.get("partition"):
        raise ValueError("the scope is not a standalone generic spectral transform")
    step, observer = owner["recipe"]["pipeline"]
    controller = step.get("controller")
    allowed = {None, direct.PAIRED_CALIBRATION, direct.AXIS_CONVERSION, direct.CPP_ENCODER_CONTROLLER,
               direct.CPP_EXTERNAL_PARAMETER_CONTROLLER}
    if step["operator"] != CPP_REFERENCE_OPERATOR or controller not in allowed:
        raise ValueError("the observation requires a specialized binding call")
    axis = domain = condition = None
    if direct._typed_route(method, owner["recipe"]):
        fit, query, target, axis, domain, condition = direct._typed_batch(method, owner)
    else:
        fit, query, target = direct._batch(owner["run"]["runtime"], owner["dataset"])
    arrays = {key: value for key, value in
              (("X", fit), ("X_eval", query), ("y", target), ("axis", axis), ("X_target", domain)) if value is not None}
    if condition is not None:
        arrays["external_parameter"] = target.ravel()
        arrays["evaluate_parameter"] = condition.ravel()
    params = step["params"]
    if controller == direct.CPP_ENCODER_CONTROLLER:
        from benchmarks.cross_binding.run_domain_transform_qualification import (
            native_encoding_params,
        )

        params = native_encoding_params(step["encoding_kind"], params)
        params["kind"] = {0: "lvse", 1: "gcu"}[params["kind"]]
    arrays["observe_calibration"] = (observer.get("params", {}).get("output") == "component_scores"
                                     or controller == direct.CPP_ENCODER_CONTROLLER and step["encoding_kind"] == 0)
    arrays["observe_axis"] = method == direct.RESAMPLER or controller == direct.AXIS_CONVERSION
    return identity, portable, params, arrays


def _augmentation_scope(root, method, case, revision):
    from n4m.roles import method_class

    _, owner, identity, [portable] = _evidence(root, method, case, revision)
    fit, params, axis = direct._calibration_augmentation(owner)
    inputs = {"X": fit, "X_eval": fit}
    if method_class(method).input_requirements()["axis"] != "none":
        inputs["axis"] = np.asarray(axis, dtype=np.float64)
    return identity, portable, params, inputs


def _mixture_scope(root, method, case, revision):
    from benchmarks.cross_binding.sdk_mixture_route import raw_sha256

    _, owner, identity, [portable] = _evidence(root, method, case, revision)
    _, source, _ = owner["recipe"]["pipeline"]
    dataset = owner["dataset"]
    fit, y = (np.asarray(dataset["fit"][key], dtype=np.float32).astype(np.float64) for key in ("x", "y"))
    y = y.reshape(-1, 1)
    params = {**source["params"], "return_lineage": True}
    calls = [{"call": "mixture", "params": params, "x_shape": list(fit.shape), "y_shape": list(y.shape),
              "x_raw_f64le_sha256": raw_sha256(fit), "y_raw_f64le_sha256": raw_sha256(y)}]
    if source["method"] != method or calls != owner["run"]["runtime"]["estimator_calls"]:
        raise ValueError("the mixture binding would use different inputs or lineage parameters")
    return identity, portable, params, {"X": fit, "y": y, "mixture_dataset": dataset}


def _mixture_measurement(method, case, data, portable, values):
    from benchmarks.cross_binding.sdk_mixture_route import lineage_output

    indices = np.asarray(values["partner_indices"])
    size = len(data["fit"]["sample_ids"])
    if indices.shape != (size,) or indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= size):
        raise ValueError("the binding must return a valid partner index for each mixture")
    observation = lineage_output(case, data, values["X"], values["Y"], indices, values["primary_weights"],
                                 "Recorded calibration axis")
    validate_mixed_calibration(observation, data, method_id=method)
    return {"output": observation, **_delta("spectra", portable, observation)}


def _prediction_operand(root, method, case, revision):
    if prediction.FIELD in case:
        _, owner, identity, [portable] = _evidence(root, method, case, revision)
        learner = owner["recipe"]["pipeline"][-1]
        inputs = owner["run"]["runtime"]["effective_input_sha256"]
        return owner, identity, portable, learner, inputs
    receipt = json.loads((root / case["matchedReceipt"]).read_bytes())
    raw = receipt["case"]
    edge = next(row for row in raw["comparisons"] if row["comparison_kind"] == "direct_vs_live_reference")
    run = next(row for row in raw["runs"] if row["id"] == edge["left"])
    owner = read_sealed(root / case["native"])
    runtime = run["runtime"]
    [learner], [portable] = run["recipe"]["pipeline"], run["outputs"]
    if (run["mode"] != "out-n4a" or run["role"] != "direct" or run["recipe"]["language"] != "C++"
            or runtime["build_profile"] != "dev-release" or runtime["library_revision"] != revision
            or learner["method"] != method or runtime["dataset_sha256"] != owner["dataset_sha256"]
            or portable["sample_ids"] != owner["dataset"]["evaluate"]["sample_ids"]):
        raise ValueError("the standalone prediction does not attest this fixture")
    identity = {"nativeArchiveSha256": owner["sha256"], "datasetSha256": owner["dataset_sha256"],
                "librarySha256": runtime["library_sha256"], "revision": revision,
                "portableRunSha256": hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest()}
    return owner, identity, portable, learner, runtime["effective_input_sha256"]


def _prediction_scope(root, method, case, revision):
    from benchmarks.cross_binding.run_prediction_qualification import (
        materialize_prediction_dataset,
        prediction_fit_arrays,
        prediction_fit_fingerprints,
    )

    owner, identity, portable, step, fingerprints = _prediction_operand(root, method, case, revision)
    if step.get("sdk_adapter") or "dag_recipe" in step:
        raise ValueError("the prediction requires a specialized solver invocation")
    data, _ = materialize_prediction_dataset(case["id"], owner["dataset"], owner["recipe"])
    arrays = prediction_fit_arrays(data)
    actual = prediction_fit_fingerprints(arrays)
    inputs = {field: arrays[source] for field, source in (("X", "x_train"), ("X_eval", "x_eval"), ("y", "y_train"))}
    fit_inputs = {name: values for name, values in step["params"].items() if name in {"blocks", "feature_groups"}}
    if any(not isinstance(values, list) or any(type(value) is not int or not -(2**31) < value < 2**31
                                               for value in values) for values in fit_inputs.values()):
        raise ValueError("the archived block widths and feature groups must use portable exact integers")
    inputs.update(fit_inputs)
    if owner["recipe"].get("target_domain"):
        inputs["X_target"] = np.asarray(owner["dataset"]["target_domain"]["x"], dtype=np.float64)
    if owner["recipe"].get("fit_influence"):
        weight_archive = (root / case["wasmReplay"]).resolve(strict=True)
        if not weight_archive.is_relative_to(root):
            raise ValueError("the named fit-input archive leaves the qualification directory")
        observed = read_sealed(weight_archive)
        [model] = observed["recipe"]["pipeline"]
        weights = np.asarray(observed["recipe"]["fit_inputs"]["sample_weight"], dtype="<f8")
        signature = hashlib.sha256(weights.tobytes()).hexdigest()
        if (observed["dataset_sha256"] != owner["dataset_sha256"]
                or model != {"class": f"n4m:{method}", "params": step["params"]}
                or weights.shape != (len(inputs["X"]),) or not np.isfinite(weights).all() or np.any(weights < 0)
                or signature != observed["run"]["runtime"]["fit_input_raw_f64le_sha256"]["sample_weight"]):
            raise ValueError("the archived estimator did not receive these aligned sample weights")
        inputs["sample_weight"] = weights
        actual["sample_weight"] = signature
    if actual != fingerprints:
        raise ValueError("the direct binding would receive different estimator inputs")
    return identity, portable, {name: value for name, value in step["params"].items() if name not in fit_inputs}, inputs


def _selection_scope(root, method, case, revision):
    from benchmarks.cross_binding import run_direct_selection_cli as selection

    controls = case["directControls"]
    path = (root / controls["receipt"]).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("the standalone selector receipt leaves the preview")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != controls["sha256"]:
        raise ValueError("the standalone selector receipt digest differs")
    records = json.loads(raw)
    [source] = records["cases"]
    [baseline] = [row for row in source["runs"] if row["id"] == selection.CLI]
    reference = read_sealed(root / case["reference"])
    owner = read_sealed(root / case["native"])
    if (records["schema"] != selection.SCHEMA or source["id"] != case["id"] or source["method"] != method
            or baseline["runtime"]["library_revision"] != revision or baseline["mode"] != "out-n4a"
            or reference["dataset_sha256"] != owner["dataset_sha256"]
            or reference["dataset_sha256"] != baseline["runtime"]["dataset_sha256"]):
        raise ValueError("the selector binding would use another experiment")
    [step] = [node for node in owner["recipe"]["pipeline"] if node.get("id") == "test"]
    if step["params"] != baseline["recipe"]["pipeline"][0]["params"]:
        raise ValueError("the selector binding and C++ settings differ")
    data = reference["dataset"]
    fit, query = (np.asarray(data[part]["x"], dtype=np.float32).astype(np.float64) for part in ("fit", "evaluate"))
    targets = np.asarray(data["fit"]["y"], dtype=np.float32).astype(np.float64)
    folds = data["fit"].get("fold_ids")
    fingerprints = {"x_train": selection.raw_sha256(fit), "y_train": selection.raw_sha256(targets)}
    if folds is not None:
        fingerprints["fold_ids"] = hashlib.sha256(np.asarray(folds, dtype="<i8").tobytes()).hexdigest()
    if fingerprints != baseline["runtime"]["effective_input_sha256"]:
        raise ValueError("the selector binding inputs differ from the standalone call")
    columns = baseline["selected_columns"]
    if any(sum(np.array_equal(query[:, other], query[:, index], equal_nan=True)
               for other in range(query.shape[1])) != 1 for index in columns):
        raise ValueError("the held-out projection cannot identify each selected column uniquely")
    observed = {"name": "selected-spectra", "sample_ids": data["evaluate"]["sample_ids"], "values": query[:, columns].tolist()}
    identity = {"nativeArchiveSha256": owner["sha256"], "datasetSha256": reference["dataset_sha256"],
                "librarySha256": baseline["runtime"]["library_sha256"], "revision": revision,
                "portableRunSha256": controls["sha256"]}
    return identity, observed, role_method(method, step), step["params"], fit, query, targets, folds


def _retention_scope(root, method, case, revision):
    from benchmarks.cross_binding.retention import direct_evidence as retention
    from benchmarks.cross_binding.retention.run_retention_hosts import role_params

    controls = case["directControls"]
    path = (root / controls["receipt"]).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("the standalone retention receipt leaves the preview")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != controls["sha256"]:
        raise ValueError("the standalone retention receipt digest differs")
    records = json.loads(raw)
    [source] = records["cases"]
    [baseline] = [row for row in source["runs"] if row["id"] == retention.CLI]
    reference = read_sealed(root / case["reference"])
    owner = read_sealed(root / case["native"])
    fit = reference["dataset"]["fit"]
    runtime = baseline["runtime"]
    [step] = baseline["recipe"]["pipeline"]
    if (records["schema"] != retention.SCHEMA or (source["id"], source["method"]) != (case["id"], method)
            or runtime["library_revision"] != revision or baseline["mode"] != "out-n4a"
            or owner["dataset_sha256"] != reference["dataset_sha256"]
            or reference["dataset_sha256"] != runtime["dataset_sha256"]
            or retention.input_digests(fit) != runtime["effective_input_sha256"]
            or baseline["observation"]["sample_ids"] != fit["sample_ids"]):
        raise ValueError("the retention binding would use another experiment")
    x = np.asarray(fit["x"], dtype=np.float32).astype(np.float64)
    arrays = {"X": x, "X_eval": x}
    if method == "filters.y_outlier":
        arrays["y"] = np.asarray(fit["y"], dtype=np.float32).astype(np.float64)
    portable = {**baseline["observation"], "values": [[int(value)] for value in baseline["observation"]["values"]]}
    identity = {"nativeArchiveSha256": owner["sha256"], "datasetSha256": reference["dataset_sha256"],
                "librarySha256": runtime["library_sha256"], "revision": revision, "portableRunSha256": controls["sha256"]}
    return identity, portable, role_params(method, step["params"]), arrays


def _python(method, parameters, arrays, version, operation):
    from n4m.roles import method_class

    if "external_parameter" in arrays:
        from n4m.roles import RolePipeline

        model = RolePipeline([(method, parameters), hosts.WASM_TERMINAL])
        try:
            model.fit(arrays["X"], arrays["y"], external_parameter=arrays["external_parameter"])
            values = model.transform(arrays["X_eval"], external_parameter=arrays["evaluate_parameter"])
            return values, None, None, None, {"python": platform.python_version(), "package_version": version}
        finally:
            model.close()

    extras = {key: arrays[key] for key in ("axis", "X_target", "blocks", "feature_groups", "fold_ids", "sample_weight")
              if key in arrays}
    model = method_class(method)(**parameters)
    calibration = coordinates = unit = None
    try:
        if operation == "augment":
            values = model.augment(arrays["X"], **extras)
        else:
            model.fit(arrays["X"], arrays.get("y"), **extras)
            if operation == "retention":
                values = model.get_mask(arrays["X_eval"], arrays.get("y"))
            else:
                call = model.predict if operation == "predict" else model.transform
                values = call(arrays["X_eval"])
                if arrays.get("observe_calibration"):
                    calibration = call(arrays["X"])
                if arrays.get("observe_axis"):
                    fitted = model.fit_result_
                    coordinates = fitted["axis"]
                    unit = fitted["axis_unit"]
        store = np.asarray(values).reshape(len(arrays["X_eval"]), -1)
        return store, calibration, coordinates, unit, {"python": platform.python_version(), "package_version": version}
    finally:
        if close := getattr(model, "close", None):
            close()


def _measurement(base, found, kind, calibration=None, coordinates=None, unit=None):
    if calibration is not None:
        found = found * direct._component_signs(calibration)
    output = {**base, "values": found[-len(base["sample_ids"]):].tolist()}
    if coordinates is not None:
        measured = np.asarray(coordinates).ravel().tolist()
        [axis_unit] = unit
        output["axis_unit"] = axis_unit
        if "raw_fitted_axis" in base:
            output["raw_fitted_axis"] = measured
            measured = [float(f"{value:.12g}") for value in measured]
        output["axis"] = measured
    return {"output": output, **_delta(kind, base, output)}


def _version(route, runtime):
    if route == "python":
        return f'{runtime["package_version"]} · Python {runtime["python"]}'
    if route == "r":
        return f'{runtime["package_version"]} · R {runtime["r"]}'
    if route == "js_wasm":
        return f'{runtime["package_version"]} · Node {runtime["node"]}'
    if route == "octave":
        return f'{runtime["package_version"]} · Octave {runtime["octave"]}'
    return f'{runtime["version"]} · Rust {runtime["linkage"]}'


def project(root, method, case, revision):
    """Recompute the reported binding differences from the stored binary64 observations."""
    path = (root / case[FIELD]).resolve()
    if path != root / method / case["id"] / "standalone-bindings.json":
        raise ValueError("invalid standalone binding receipt path")
    document = json.loads(path.read_bytes())
    kind = document.get("kind", "spectra")
    if kind == "stack":
        identity, portable = stack_operands(root, method, case, revision)
    elif kind == "prediction":
        _, identity, portable, _, _ = _prediction_operand(root, method, case, revision)
    elif kind == "selection":
        identity, portable, *_ = _selection_scope(root, method, case, revision)
    elif kind == "retention":
        identity, portable, _, _ = _retention_scope(root, method, case, revision)
    else:
        _, _, identity, [portable] = _evidence(root, method, case, revision)
    if document["schema"] != SCHEMA or document["identity"] != identity:
        raise ValueError("the standalone bindings name another experiment")
    result = []
    for route, row in document["bindings"].items():
        measured = (stack_difference(portable, row["outputs"], case["tolerance"]) if kind == "stack"
                    else _delta(kind, portable, row["output"]))
        if measured != {key: row[key] for key in ("check", "delta")}:
            raise ValueError(f"{route}: binding comparison differs from its stored observation")
        metric = "Different calibration row memberships" if kind == "retention" else "Maximum absolute difference"
        result.append({"name": "n4m", "language": LANGUAGES[route], "symbol": method,
                       "bindingRoute": route, "implementationType": "binding",
                       "version": _version(route, row["runtime"]), "status": "measured", "nativeCheck": row["check"],
                       "nativeDelta": {"metric": metric, "value": row["delta"]}})
    return result


def stack_difference(portable, observed, tolerance):
    """Check all stack estimates on the declared sample and response identities."""
    deltas = []
    for expected, actual in zip(portable, observed, strict=True):
        if ({key: value for key, value in expected.items() if key != "values"}
                != {key: value for key, value in actual.items() if key != "values"}):
            raise ValueError("the stack outputs have different identities")
        baseline, prediction = (np.asarray(output["values"], dtype=np.float64) for output in (expected, actual))
        if baseline.shape != prediction.shape or not np.isfinite(prediction).all():
            raise ValueError("the binding changed stack output shape or returned nonfinite data")
        deltas.append(float(np.max(np.abs(baseline - prediction), initial=0)))
    delta = max(deltas)
    return {"check": "pass" if delta <= tolerance else "fail", "delta": delta}


def stack_operands(root, method, case, revision):
    """Verify the portable stack's complete held-out and out-of-fold observations."""
    path = (root / case[prediction.FIELD]).resolve(strict=True)
    if path != root / method / case["id"] / "prediction-direct.json":
        raise ValueError("the stack's standalone C++ receipt belongs to another scenario")
    raw = path.read_bytes()
    receipt = json.loads(raw)
    prediction.verify(root, method, case, revision, receipt)
    return {**receipt["identity"], "portableReceiptSha256": hashlib.sha256(raw).hexdigest()}, receipt["direct"]["outputs"]


def run(args):
    from n4m.roles import manifest

    from benchmarks.cross_binding.run_matched_diagnostic_hosts import library_identity

    root = args.preview.resolve(strict=True)
    output = args.out.resolve()
    if output.is_relative_to(root):
        raise ValueError("--out must be outside the measured preview")
    output.mkdir()
    index = json.loads((root / "index.json").read_bytes())
    library = library_identity(args.library.resolve(strict=True))
    available = {entry["method_id"]: entry for entry in manifest()["methods"]}
    if library["git_revision"] != args.revision:
        raise ValueError("the bindings and standalone baseline use different source revisions")
    settings = {name: getattr(args, name) for name in
                ("node", "timeout", "wasm_package", "octave_home", "octave_package", "r_library", "rust_linked", "rust_dynamic")}
    settings["node"] = str(settings["node"])
    wasm = settings["wasm_package"] / "n4m.wasm"
    settings.update(library=args.library.resolve(), revision=args.revision, library_sha256=library["sha256"],
                    expect_wasm_sha256=hashlib.sha256(wasm.read_bytes()).hexdigest())
    mode = args.mode
    operation = {"prediction": "predict", "augmentation": "augment", "retention": "retention",
                 "mixture": "procedure"}.get(mode, "transform")
    prepare = {"prediction": _prediction_scope, "augmentation": _augmentation_scope, "spectra": _scope,
               "retention": _retention_scope, "mixture": _mixture_scope}
    refused, eligible, summary = [], [], Counter()
    work = output / "work"
    for method, entry in index.items():
        if args.method and method not in args.method:
            continue
        for case in entry["cases"]:
            if mode in {"selection", "retention"}:
                admitted = case.get("kind") == mode and "directControls" in case
            elif mode == "prediction":
                admitted = (case.get("kind") in {None, "prediction"}
                            and (prediction.FIELD in case or "matchedReceipt" in case))
            else:
                admitted = direct.FIELD in case
            if not admitted:
                continue
            if mode == "augmentation" and case.get("partition") != "generated_calibration":
                continue
            if mode == "mixture" and case.get("partition") != MIXED_CALIBRATION:
                continue
            try:
                role = method
                if mode == "selection":
                    identity, portable, role, params, fit, query, targets, folds = _selection_scope(
                        root, method, case, args.revision)
                    declared = available[role]["inputs"]
                    arrays = {"X": fit, "X_eval": query}
                    if declared.get("y", "none") != "none":
                        arrays["y"] = targets
                    if folds is not None and declared.get("fold_ids", "none") != "none":
                        arrays["fold_ids"] = folds
                else:
                    identity, portable, params, arrays = prepare[mode](root, method, case, args.revision)
                if identity["librarySha256"] != library["sha256"]:
                    raise ValueError("the binding uses a different Methods binary from the portable run")
                cell = {"method": role, "scenario": {"id": f"{method}/{case['id']}", "parameters": params}}
                request, inputs = hosts.write_array_request(work / "inputs", cell, available[role], arrays)
                request["operation"] = operation
                for key in ("observe_calibration", "observe_axis"):
                    if arrays.get(key):
                        request[key] = True
                fit_inputs = {name: arrays[name] for name in ("blocks", "feature_groups", "fold_ids") if name in arrays}
                if fit_inputs:
                    request["fit_inputs"] = fit_inputs
                    inputs["record"]["fit_inputs_sha256"] = hosts.digest_of(fit_inputs)
                eligible.append((method, case, request, inputs, identity, portable, params, arrays))
            except (KeyError, StopIteration, TypeError, ValueError) as error:
                refused.append({"method": method, "case": case["id"], "reason": str(error)})
    if not eligible:
        raise ValueError("no generic shared role cases were admitted")
    kind = "spectra" if mode in {"augmentation", "mixture"} else mode
    requested = set(args.binding or LANGUAGES)
    routes = {route: family for route, family in hosts.ROUTES.items() if route in requested}
    for start in range(0, len(eligible), 48):
        batch = eligible[start:start + 48]
        results = hosts.run_hosts(settings, work / str(start), [row[2] for row in batch],
                                  list(routes.values()), hosts.terminal_step(available))
        observed = {(family, row["id"]): row for family, result in results.items() for row in result["cases"]}
        for method, case, request, inputs, identity, portable, params, arrays in batch:
            bindings = {}
            if "python" in requested:
                try:
                    if mode == "mixture":
                        from n4m.roles import method_class

                        values = method_class(method)(**params).run(arrays["X"], arrays["y"])
                        runtime = {"python": platform.python_version(), "package_version": library["version"]}
                        measured = _mixture_measurement(method, case["id"], arrays["mixture_dataset"], portable, values)
                    else:
                        values, calibration, coordinates, unit, runtime = _python(
                            request["method_id"], params, arrays, library["version"], operation)
                        measured = _measurement(portable, values, kind, calibration, coordinates, unit)
                    bindings["python"] = {"runtime": runtime, **measured}
                except (KeyError, RuntimeError, TypeError, ValueError) as error:
                    refused.append({"method": method, "case": case["id"], "binding": "python", "reason": str(error)})
            for route, family in routes.items():
                row = observed.get((family, request["id"]))
                if mode == "mixture":
                    from benchmarks.cross_binding.standalone_diagnostic_bindings import typed_host_outputs

                    try:
                        if row is None or row["status"] != "ok":
                            raise ValueError((row or {}).get("reason") or "the binding returned no mixture")
                        fields = {field["name"]: field["values"] for field in typed_host_outputs(row)}
                        measured = _mixture_measurement(method, case["id"], arrays["mixture_dataset"], portable, fields)
                        bindings[route] = {"runtime": results[family]["runtime"], **measured}
                    except (KeyError, OSError, TypeError, ValueError) as error:
                        refused.append({"method": method, "case": case["id"], "binding": route, "reason": str(error)})
                    continue
                path = hosts.output_path(request, family)
                values = hosts.host_output(row, path)
                if isinstance(values, str):
                    refused.append({"method": method, "case": case["id"], "binding": route, "reason": values})
                    continue
                try:
                    calibration = (np.fromfile(str(path) + ".calibration", dtype="<f8").reshape(len(arrays["X"]), -1)
                                   if arrays.get("observe_calibration") else None)
                    coordinates = np.fromfile(str(path) + ".axis", dtype="<f8") if arrays.get("observe_axis") else None
                    unit = row.get("axis_unit")
                    bindings[route] = {"runtime": results[family]["runtime"], **_measurement(portable, values, kind,
                                                                                            calibration, coordinates, unit)}
                except (KeyError, OSError, TypeError, ValueError) as error:
                    refused.append({"method": method, "case": case["id"], "binding": route, "reason": str(error)})
            folder = output / method / case["id"]
            folder.mkdir(parents=True)
            write_json(folder / "standalone-bindings.json", {"schema": SCHEMA, "identity": identity,
                                                            "kind": kind, "input": inputs["record"], "bindings": bindings})
            summary.update(row["check"] for row in bindings.values())
        print(json.dumps({"completed_cases": start + len(batch), "checks": summary, "refused": len(refused)}), flush=True)
    write_json(output / "summary.json", {"checks": summary, "refused": refused})
    return int(bool(refused) or summary["fail"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "out", "library", "node", "wasm-package", "octave-home", "octave-package",
                 "r-library", "rust-linked", "rust-dynamic"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--timeout", type=int, default=900)
    role = parser.add_mutually_exclusive_group()
    role.add_argument("--predictions", dest="mode", action="store_const", const="prediction",
                      help="Run the fit/predict fixtures")
    role.add_argument("--augmentations", dest="mode", action="store_const", const="augmentation",
                      help="Run the seeded one-to-one calibration augmentations")
    role.add_argument("--mixtures", dest="mode", action="store_const", const="mixture",
                      help="Run the seeded mixtures with their targets and parent lineage")
    role.add_argument("--selectors", dest="mode", action="store_const", const="selection",
                      help="Run the supervised selector fixtures")
    role.add_argument("--retention", dest="mode", action="store_const", const="retention",
                      help="Run the calibration keep-mask fixtures")
    parser.set_defaults(mode="spectra")
    parser.add_argument("--binding", action="append", choices=LANGUAGES, help="Measure the selected binding only")
    parser.add_argument("--method", action="append", help="Repeat the selected method only")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
