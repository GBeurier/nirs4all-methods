"""Publish direct C++ runs recorded alongside matched SDK experiments."""

import hashlib
import json
from zipfile import ZipFile

import numpy as np
from comparison_hardware import timing_hardware

from benchmarks.cross_binding.hosted_reference import (
    DIRECT_SELECTOR_ALTERNATIVE,
    alternative_identity,
    alternative_row,
    parameters_agree,
    policy_statement,
    score_check,
)
from benchmarks.cross_binding.matched_route_evidence import (
    NUMPY_PREDICTION_REFERENCES,
    _check,
    _require_effective_inputs,
    recompute,
)
from benchmarks.cross_binding.pipeline_qualification import (
    classification_check,
    classification_delta,
    describe_classification,
    splitter_group_sha256,
)
from benchmarks.cross_binding.retention import direct_evidence as retention
from benchmarks.cross_binding.selector_library_evidence import (
    COLUMN_FILTER_PROFILE,
    COLUMN_REFERENCES,
    STANDALONE_LIBRARY_FIELD,
    STANDALONE_LIBRARY_RECEIPT,
    STANDALONE_LIBRARY_SCHEMA,
)
from benchmarks.cross_binding.spectral_estimator_probe import transform_symbol

DIRECT = "direct_vs_live_reference"
REFERENCE = "sdk_reference_vs_live_reference"
VARIANT = "standalone_variant_vs_portable"


def _delta(check):
    if check["metric"] != "elementwise_allclose":
        name = "Relative RMSE" if check["metric"] == "rmse_rel" else "Maximum absolute error"
        return {"metric": name, "value": check["value"], "tolerance": check["tolerance"]}
    return {
        "metric": "Max absolute spectral difference",
        "value": check["max_abs_error"],
        **({"tolerance": check["atol"]} if check["rtol"] == 0 else {}),
    }


def _measured_timing(runtime, hardware):
    if not hardware or hardware.get("source") != "local" or not (timing := runtime.get("timing")):
        return {}
    if timing["unit"] != "ms":
        raise ValueError("Unexpected timing unit for a standalone comparison")
    return {"milliseconds": timing["median"], "statistic": "median", "samples": len(timing["samples"]),
            "timingScope": timing["scope"]}


def _cpp(run, revision, method, hardware):
    if run.get("role") != "direct" or run.get("mode") != "out-n4a" or run["recipe"]["language"] != "C++":
        raise ValueError(f"{method}/{run['id']}: expected a standalone C++ invocation")
    runtime = run["runtime"]
    node, = run["recipe"]["pipeline"]
    if node.get("method") != method or runtime.get("library_revision") != revision:
        raise ValueError(f"{method}/{run['id']}: direct method or source revision differs")
    row = {
        "name": runtime["library"], "language": "C++", "symbol": node["operator"],
        "status": "measured", "version": runtime["library_version"],
        **({"buildProfile": runtime["build_profile"]} if runtime.get("build_profile") else {}),
        **_measured_timing(runtime, hardware),
    }
    return row, node["params"]


CLASS_KEYS = ("left", "right", "fields", "tolerance", "max_absolute_difference", "status")


def _classification_direct(root, method, case, scenario, revision):
    """Recompute the standalone C++ classifier edges recorded beside a matched classification case.

    The receipt is the comparison index of ``run_matched_classification_cpp``. Its live reference must equal the
    sealed SDK reference exactly; C++ is then compared with it on the labels and the declared field only.
    """
    controls = case.get("directControls") or {}
    relative = controls.get("receipt")
    if not relative:
        return None
    path = (root / relative).resolve()
    reference_path = (root / case["reference"]).resolve()
    if not path.is_relative_to(root) or not reference_path.is_relative_to(root):
        raise ValueError(f"{method}/{case['id']}: direct classifier receipt leaves the SDK evidence directory")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != controls.get("sha256"):
        raise ValueError(f"{method}/{case['id']}: direct classifier receipt digest differs")
    (source,) = json.loads(data)["cases"]
    reference_digest = controls.get("referenceArchiveSha256")
    if reference_digest and hashlib.sha256(reference_path.read_bytes()).hexdigest() != reference_digest:
        raise ValueError(f"{method}/{case['id']}: selected classifier reference archive changed")
    with ZipFile(reference_path) as archive:
        dataset_bytes = archive.read("dataset.json")
        dataset = hashlib.sha256(dataset_bytes).hexdigest()
        inputs = json.loads(dataset_bytes)
        sealed = json.loads(archive.read("result.json"))
        reference_run = json.loads(archive.read("run.json"))
        sealed_node = json.loads(archive.read("recipe.json"))["pipeline"][-1]
    runs = {run["id"]: run for run in source["runs"]}
    edges = {(row["comparison_kind"], row["left"]): row for row in source["comparisons"]}
    direct = edges[(DIRECT, "cli-cpp-dev-release")]
    cpp, live = runs[direct["left"]], runs[direct["right"]]
    # The live reference is the run that the sealed SDK reference must reproduce: whichever reference the case declares.
    pairing = edges[(REFERENCE, live["id"])]
    declared = max((field["atol"] for field in case["classOutputs"] if "atol" in field), default=0.0)
    label = f"{method}/{case['id']}"
    effective_inputs = {
        name: hashlib.sha256(np.asarray(inputs[split][key], dtype="<f8").tobytes()).hexdigest()
        for name, split, key in (("x_train", "fit", "x"), ("y_train", "fit", "y"), ("x_eval", "evaluate", "x"))
    }

    def checked(row, left, right, tolerance):
        observed = classification_check(left, right, tolerance, row["left"], row["right"])
        if any(row[key] != observed[key] for key in CLASS_KEYS) or row["dataset_sha256"] != dataset:
            raise ValueError(f"{label}: recorded {row['left']} vs {row['right']} differs from its outputs")
        return observed

    def native_row(run):
        runtime = run["runtime"]
        node, = run["recipe"]["pipeline"]
        if (run.get("role") != "direct" or run.get("mode") != "out-n4a" or run["recipe"]["language"] != "C++"
                or node.get("method") != method or runtime.get("library_revision") != revision
                or runtime["dataset_sha256"] != dataset
                or runtime["effective_input_raw_f64le_sha256"] != effective_inputs):
            raise ValueError(f"{label}/{run['id']}: expected a standalone C++ classifier on the matched inputs")
        return {"name": "n4m", "language": "C++", "symbol": node["operator"], "status": "measured",
                "version": runtime["library_version"]}, node["params"]

    if (live["role"] != "reference" or live["mode"] != "out-n4a" or direct["tolerance"] != declared
            or cpp["runtime"]["build_profile"] != "dev-release"
            or live["runtime"]["effective_input_raw_f64le_sha256"] != effective_inputs
            or live["runtime"]["reference_versions"] != reference_run["runtime"]["reference_versions"]
            or live["recipe"]["pipeline"] != [sealed_node]):
        raise ValueError(f"{label}: direct reference, baseline build or tolerance differs")
    checked(pairing, live, sealed, 0.0)
    if pairing["status"] != "pass":
        raise ValueError(f"{label}: the direct reference differs from the sealed SDK reference")
    native, parameters = native_row(cpp)
    observed = checked(direct, cpp, live, declared)
    node, = live["recipe"]["pipeline"]
    observation = node.get("observation")
    native.update(executionRoute="native_c_abi", referenceCheck=observed["status"],
                  referenceDelta=classification_delta(observed, observation),
                  note=f"{describe_classification(observed)} (absolute and relative tolerance {observed['tolerance']:g})")
    variants = []
    for (kind, _), edge in sorted(edges.items()):
        if kind != VARIANT:
            continue
        run = runs[edge["left"]]
        variant, variant_params = native_row(run)
        if variant_params != parameters or edge["right"] != cpp["id"]:
            raise ValueError(f"{label}/{run['id']}: standalone variant uses other parameters or baseline")
        build = checked(edge, run, cpp, edge["tolerance"])
        compared = classification_check(run, live, declared, run["id"], live["id"])
        profile = run["runtime"]["build_profile"]
        variant.update(name=f"n4m ({profile})", implementationType="build", buildProfile=profile,
                       referenceCheck=compared["status"], referenceDelta=classification_delta(compared, observation),
                       nativeCheck=build["status"],
                       nativeDelta={"metric": "Maximum per-class output difference vs portable",
                                    "value": build["max_absolute_difference"], "tolerance": build["tolerance"]})
        variants.append(variant)
    # A declared composite reference carries its explicit composition into the direct scenario unchanged.
    identity = {key: scenario["reference"][key] for key in ("name", "language", "version", "composition", "displaySymbol")
                if key in scenario["reference"]}
    return {
        "id": f"cli/{case['id']}", "label": case["label"], "status": observed["status"],
        "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
        "reference": {**identity, "symbol": node["operator"], "status": "measured",
                      "note": "Direct call on the matched calibration and held-out rows"},
        "native": native, "libraries": [], "variants": variants,
        "basisNote": ("Both implementations ran directly on the same binary64 calibration rows, integer class codes "
                      "and held-out rows as the matched SDK pipeline; labels are compared exactly and the declared "
                      "per-class field at the campaign tolerance."),
    }


SELECTION_SCHEMA = "direct-selection-cli-receipt-v1"
SELECTION_LABEL = "Different selected columns"
SELECTION_RUNS = ("python-reference", "r-reference-direct", "cli-cpp-dev-release")


def _selection_edge(row, columns, left, right):
    """Recompute one selected-column comparison from the recorded columns and refuse a recorded edge that differs."""
    different = sorted(set(columns[left]) ^ set(columns[right]))
    observed = {"comparison_kind": row["comparison_kind"], "left": left, "right": right, "metric": "selected_columns",
                "tolerance": 0, "different_columns": different, "membership_differences": len(different),
                "status": "pass" if not different else "fail"}
    if row != observed:
        raise ValueError(f"recorded {left} vs {right} differs from its selected columns")
    return observed


def _array_sha256(values):
    """Digest of an archived binary32 array as the binary64 little-endian bytes the direct runs consume."""
    return hashlib.sha256(np.asarray(values, dtype=np.float32).astype("<f8").tobytes()).hexdigest()


def _selection_inputs(dataset):
    """The fingerprints the direct runs must record: the archived calibration arrays exactly as the SDK stored them."""
    fit = dataset["fit"]
    found = {"x_train": _array_sha256(fit["x"]), "y_train": _array_sha256(fit["y"])}
    if fit.get("fold_ids") is not None:
        found["fold_ids"] = hashlib.sha256(np.asarray(fit["fold_ids"], dtype="<i8").tobytes()).hexdigest()
    return found


def _direct_receipt(root, method, case):
    """The case body of the direct receipt recorded beside a hosted case, with its sealed reference path, or None.

    The receipt must lie inside the evidence directory and have exactly the digest the case recorded.
    """
    controls = case.get("directControls") or {}
    relative = controls.get("receipt")
    if not relative:
        return None
    path = (root / relative).resolve()
    reference_path = (root / case["reference"]).resolve()
    if not path.is_relative_to(root) or not reference_path.is_relative_to(root):
        raise ValueError(f"{method}/{case['id']}: direct receipt leaves the SDK evidence directory")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != controls.get("sha256"):
        raise ValueError(f"{method}/{case['id']}: direct receipt digest differs")
    receipt = json.loads(data)
    (source,) = receipt["cases"]
    return receipt["schema"], source, reference_path


def _selection_alternatives(root, method, case, source, dataset_sha, reference):
    """Recompute the live third-party rows from the matched selector receipt."""
    libraries = []
    links = {link["path"]: link["sha256"] for link in case.get("libraryArchives", ())}
    seen = set()
    alternatives = list(source.get("alternatives", ()))
    if relative := case.get(STANDALONE_LIBRARY_FIELD):
        path = (root / relative).resolve()
        if path != root / method / case["id"] / STANDALONE_LIBRARY_RECEIPT:
            raise ValueError(f"{method}/{case['id']}: invalid standalone selector library receipt path")
        receipt = json.loads(path.read_bytes())
        if (receipt["schema"] != STANDALONE_LIBRARY_SCHEMA
                or receipt["directReceiptSha256"] != case["directControls"]["sha256"]):
            raise ValueError(f"{method}/{case['id']}: standalone selector libraries name another experiment")
        alternatives.extend(receipt["alternatives"])
    for row in alternatives:
        name, relative = row["alternative"], row["archive"]
        path = (root / relative).resolve()
        if name in seen or not path.is_relative_to(root) or links.get(relative) != row["sha256"]:
            raise ValueError(f"{method}/{case['id']}/{name}: unknown or repeated selector alternative")
        seen.add(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"{method}/{case['id']}/{name}: selector alternative archive digest differs")
        with ZipFile(path) as archive:
            recipe = json.loads(archive.read("recipe.json"))
            run = json.loads(archive.read("run.json"))
            output, = json.loads(archive.read("result.json"))["outputs"]
            archive_dataset = hashlib.sha256(archive.read("dataset.json")).hexdigest()
        runtime = run["runtime"]
        identity = alternative_identity(method, recipe, runtime)
        if (identity is None or run["method"] != method or run["scenario"] != case["id"]
                or run["role"] != "third_party" or run["mode"] != "in-n4a" or archive_dataset != dataset_sha
                or runtime.get("alternative") != name or runtime["reference_versions"] != row["versions"]
                or runtime.get("reference_provenance", {}) != row["provenance"]
                or output["selected_columns"] != row["selected_columns"]):
            raise ValueError(f"{method}/{case['id']}/{name}: live selector differs from its SDK archive")
        direct = f"direct-{name}"
        edge = row["comparison"]
        if edge["comparison_kind"] != DIRECT_SELECTOR_ALTERNATIVE:
            raise ValueError(f"{method}/{case['id']}/{name}: wrong comparison for the selector alternative")
        comparison = _selection_edge(edge, {direct: row["selected_columns"], SELECTION_RUNS[1]: reference},
                                     direct, SELECTION_RUNS[1])
        library = alternative_row(identity, comparison["membership_differences"],
                                  score_check(identity["scoreReceipt"], row["selected_columns"], reference)
                                  if "scoreReceipt" in identity else None)
        library["note"] = "Live standalone fit on the archived calibration rows. " + identity["difference"]
        libraries.append(library)
    return libraries


def _selection_direct(root, method, case, scenario, revision):
    """Recompute the portable C++ and live reference edges of a selection case.

    The receipt is written by ``run_direct_selection_cli``. The live reference must be the sealed SDK reference's callable
    at its archived package versions and reproduce its selection exactly. C++ is then compared with the live reference on
    the selected columns, both fitted on the archived calibration arrays.
    """
    if (loaded := _direct_receipt(root, method, case)) is None:
        return None
    schema, source, reference_path = loaded
    label = f"{method}/{case['id']}"
    reference_bytes = reference_path.read_bytes()
    with ZipFile(reference_path) as archive:
        dataset_bytes = archive.read("dataset.json")
        sealed = json.loads(archive.read("result.json"))["outputs"][0]["selected_columns"]
        sealed_runtime = json.loads(archive.read("run.json"))["runtime"]
        sealed_recipe = json.loads(archive.read("recipe.json"))
        sealed_node, = (node for node in sealed_recipe["pipeline"] if node.get("id") == "test")
    column_filter = sealed_recipe.get("profile") == COLUMN_FILTER_PROFILE
    sealed_id, live_id, cpp_id = SELECTION_RUNS
    if column_filter:
        live_id = "python-reference-direct"
    dataset_sha = hashlib.sha256(dataset_bytes).hexdigest()
    if (schema != SELECTION_SCHEMA or (source["id"], source["method"]) != (case["id"], method)
            or source["reference_archive"] != {"path": case["reference"], "sha256": hashlib.sha256(reference_bytes).hexdigest(),
                                               "dataset_sha256": dataset_sha}):
        raise ValueError(f"{label}: direct selection receipt names another case or reference archive")
    runs = {run["id"]: run for run in source["runs"]}
    live, cpp = runs[live_id], runs[cpp_id]
    cpp_node, = cpp["recipe"]["pipeline"]
    live_node, = live["recipe"]["pipeline"]
    archived = json.loads(dataset_bytes)
    inputs = _selection_inputs(archived)
    features = len(archived["fit"]["x"][0])
    language = "Python" if column_filter else "R"
    if (live["role"], live["mode"], live["recipe"]["language"]) != ("reference", "out-n4a", language) or (
            cpp["role"], cpp["mode"], cpp["recipe"]["language"], cpp["runtime"]["build_profile"]) != (
            "direct", "out-n4a", "C++", "dev-release") or cpp["runtime"].get("library_revision") != revision:
        raise ValueError(f"{label}: expected a live {language} reference and the portable C++ role at the evidence revision")
    if cpp_node["method"] != method or live_node != sealed_node or not parameters_agree(sealed_node["params"], cpp_node["params"]):
        raise ValueError(f"{label}: direct runs use another method or parameters than the sealed reference")
    if live["runtime"].get("reference_versions") != sealed_runtime["reference_versions"] or any(
            run["runtime"].get("dataset_sha256") != dataset_sha or run["runtime"].get("effective_input_sha256") != inputs
            for run in (live, cpp)):
        raise ValueError(f"{label}: direct runs use other package versions or inputs than the sealed reference")
    columns = {sealed_id: sealed, live_id: live["selected_columns"], cpp_id: cpp["selected_columns"]}
    if any(not value or value != sorted(set(value)) for value in columns.values()):
        raise ValueError(f"{label}: selected columns are empty, unsorted or repeated")
    edges = {row["comparison_kind"]: row for row in source["comparisons"]}
    if set(edges) != {DIRECT, REFERENCE} or len(edges) != len(source["comparisons"]):
        raise ValueError(f"{label}: direct selection receipt holds other comparisons")
    try:
        pairing = _selection_edge(edges[REFERENCE], columns, sealed_id, live_id)
        observed = _selection_edge(edges[DIRECT], columns, cpp_id, live_id)
    except ValueError as error:
        raise ValueError(f"{label}: {error}") from None
    if pairing["status"] != "pass":
        raise ValueError(f"{label}: the live reference differs from the sealed SDK reference")
    runtime = cpp["runtime"]
    native = {"name": runtime["library"], "language": "C++", "symbol": cpp_node["operator"], "status": "measured",
              "version": runtime["library_version"], "executionRoute": "native_c_abi",
              "referenceCheck": observed["status"],
              "referenceDelta": {"metric": SELECTION_LABEL, "value": observed["membership_differences"], "tolerance": 0},
              "note": f"{len(columns[cpp_id])} of {features} columns selected, compared exactly on the archived rows"}
    sdk = scenario["reference"]
    named = {key: sdk[key] for key in ("name", "language", "version", "symbol", "displaySymbol",
                                       "implementationScope", "adaptedPolicy") if key in sdk}
    versions = live["runtime"]["reference_versions"]
    if column_filter:
        operator, package = COLUMN_REFERENCES.get(method, (None, None))
        if (operator is None or named.get("symbol") != operator or live_node["operator"] != operator
                or set(versions) != {package} or named.get("version") != versions[package] or source.get("alternatives")):
            raise ValueError(f"{label}: the sealed column filter exposes no proven stock reference")
        named["verifiedStockReference"] = True
        note = f"{named['name']} {versions[package]} called live on the archived calibration rows."
    else:
        if not {"displaySymbol", "adaptedPolicy"} <= named.keys():
            raise ValueError(f"{label}: the sealed reference exposes no proven hosted R implementation")
        statement = policy_statement(named["adaptedPolicy"], named["displaySymbol"], method)
        note = f"R {versions['R']} · {named['name']} {versions[named['name']]} called live on the archived calibration rows. {statement}"
    return {
        "id": f"cli/{case['id']}", "label": case["label"], "status": observed["status"],
        "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
        "reference": {**named, "status": "measured", "note": note},
        "native": native, "libraries": _selection_alternatives(root, method, case, source, dataset_sha, columns[live_id]),
        "variants": [],
        "basisNote": ("Both implementations ran directly on the same binary32 calibration matrix, targets and fold "
                      "identities as the sealed SDK pipeline; the selected columns are compared exactly."),
    }


FOLDS_SCHEMA = "direct-folds-cli-receipt-v1"
FOLDS_LABEL = "Different fold memberships"
FOLDS_RUNS = ("python-sdk-reference", "reference-direct", "cli-cpp-dev-release")


def _fold_edge(row, values, left, right):
    """Recompute one fold comparison from the recorded ranks and refuse a recorded edge that differs."""
    pairs = list(zip(values[left], values[right], strict=True))
    membership = sum((a > 0) != (b > 0) for a, b in pairs)
    observed = {"comparison_kind": row["comparison_kind"], "left": left, "right": right, "metric": "fold_membership",
                "tolerance": 0, "membership_differences": membership,
                "order_differences": sum(a != b for a, b in pairs), "status": "pass" if not membership else "fail"}
    if row != observed:
        raise ValueError(f"recorded {left} vs {right} differs from its fold ranks")
    return observed


def _fold_ranks(values):
    """Whether the ranks are one train/validation partition: positive train order, negative validation order."""
    train, validation = sorted(v for v in values if v > 0), sorted(-v for v in values if v < 0)
    return 0 not in values and train == list(range(1, len(train) + 1)) and validation == list(range(1, len(validation) + 1))


def _folds_direct(root, method, case, scenario, revision):
    """Recompute the portable C++ and live stock splitter edges recorded beside a matched folds case.

    The receipt is written by ``run_direct_folds_cli``. The live reference must be the sealed SDK reference's callable at
    its archived package versions and reproduce its folds exactly, order included. C++ is then compared with it on fold
    membership, both run on the archived calibration rows.
    """
    if (loaded := _direct_receipt(root, method, case)) is None:
        return None
    schema, source, reference_path = loaded
    label = f"{method}/{case['id']}"
    reference_bytes = reference_path.read_bytes()
    with ZipFile(reference_path) as archive:
        dataset_bytes = archive.read("dataset.json")
        sealed = json.loads(archive.read("result.json"))["outputs"]
        sealed_runtime = json.loads(archive.read("run.json"))["runtime"]
        sealed_node, = (node for node in json.loads(archive.read("recipe.json"))["pipeline"] if node.get("id") == "test")
    dataset_sha = hashlib.sha256(dataset_bytes).hexdigest()
    archived = json.loads(dataset_bytes)["fit"]
    sealed_outputs = [{key: fold[key] for key in ("name", "values")} for fold in sealed]
    claimed_outputs = source.get("sealed_outputs", [source.get("sealed_output")])
    if (schema != FOLDS_SCHEMA or (source["id"], source["method"]) != (case["id"], method)
            or source["reference_archive"] != {"path": case["reference"], "sha256": hashlib.sha256(reference_bytes).hexdigest(),
                                               "dataset_sha256": dataset_sha}
            or not sealed or any(fold["sample_ids"] != archived["sample_ids"] for fold in sealed)
            or claimed_outputs != sealed_outputs):
        raise ValueError(f"{label}: direct folds receipt names another case, reference archive or sealed output")
    runs = {run["id"]: run for run in source["runs"]}
    live, cpp = runs[FOLDS_RUNS[1]], runs[FOLDS_RUNS[2]]
    cpp_node, = cpp["recipe"]["pipeline"]
    live_node, = live["recipe"]["pipeline"]
    fingerprints = {"x_train": _array_sha256(archived["x"]), "y_train": _array_sha256(archived["y"])}
    if sealed_node.get("group_by"):
        fingerprints["groups"] = splitter_group_sha256(archived["groups"])
    if (live["role"], live["mode"]) != ("reference", "out-n4a") or (
            cpp["role"], cpp["mode"], cpp["recipe"]["language"], cpp["runtime"]["build_profile"]) != (
            "direct", "out-n4a", "C++", "dev-release") or cpp["runtime"].get("library_revision") != revision:
        raise ValueError(f"{label}: expected a live reference and the portable C++ role at the evidence revision")
    if (cpp_node["method"] != method or live_node != sealed_node
            or cpp_node["params"] != sealed_node["params"] or cpp_node.get("group_by") != sealed_node.get("group_by")):
        raise ValueError(f"{label}: direct runs use another method or parameters than the sealed reference")
    if live["runtime"].get("reference_versions") != sealed_runtime["reference_versions"] or any(
            run["runtime"].get("dataset_sha256") != dataset_sha or run["runtime"].get("effective_input_sha256") != fingerprints
            for run in (live, cpp)):
        raise ValueError(f"{label}: direct runs use other package versions or inputs than the sealed reference")
    values = {FOLDS_RUNS[0]: [value for fold in sealed for value in fold["values"]],
              FOLDS_RUNS[1]: live["values"], FOLDS_RUNS[2]: cpp["values"]}
    sample_count = len(archived["sample_ids"])
    if any(len(value) != sample_count * len(sealed)
           or any(not _fold_ranks(value[i:i + sample_count]) for i in range(0, len(value), sample_count))
           for value in values.values()):
        raise ValueError(f"{label}: recorded folds are not a train and validation partition of the calibration rows")
    edges = {row["comparison_kind"]: row for row in source["comparisons"]}
    if set(edges) != {DIRECT, REFERENCE} or len(edges) != len(source["comparisons"]):
        raise ValueError(f"{label}: direct folds receipt holds other comparisons")
    try:
        pairing = _fold_edge(edges[REFERENCE], values, FOLDS_RUNS[0], FOLDS_RUNS[1])
        observed = _fold_edge(edges[DIRECT], values, FOLDS_RUNS[2], FOLDS_RUNS[1])
    except ValueError as error:
        raise ValueError(f"{label}: {error}") from None
    if pairing["membership_differences"] or pairing["order_differences"]:
        raise ValueError(f"{label}: the live reference differs from the sealed SDK reference")
    runtime = cpp["runtime"]
    native = {"name": runtime["library"], "language": "C++", "symbol": cpp_node["operator"], "status": "measured",
              "version": runtime["library_version"], "executionRoute": "native_c_abi",
              "referenceCheck": observed["status"],
              "referenceDelta": {"metric": FOLDS_LABEL, "value": observed["membership_differences"], "tolerance": 0},
              "note": f"Reference order differences (not required): {observed['order_differences']}"}
    sdk = scenario["reference"]
    named = {key: sdk[key] for key in ("name", "language", "version", "symbol") if key in sdk}
    return {
        "id": f"cli/{case['id']}", "label": case["label"], "status": observed["status"],
        "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
        "reference": {**named, "status": "measured", "note": "Direct call on the archived calibration rows, in the archived package versions"},
        "native": native, "libraries": [], "variants": [],
        "basisNote": ("Both implementations ran directly on the same binary32 calibration matrix and targets as the "
                      "sealed SDK pipeline; fold membership is compared exactly and the within-fold order is reported."),
    }


def _retention_direct(root, method, case, scenario, recipe, runtime, revision):
    """Recompute the standalone calibration-mask comparisons from the recorded results."""
    if (loaded := _direct_receipt(root, method, case)) is None:
        return None
    schema, source, reference_path = loaded
    label = f"{method}/{case['id']}"
    with ZipFile(reference_path) as archive:
        dataset_bytes = archive.read("dataset.json")
        sealed, = json.loads(archive.read("result.json"))["outputs"]
    dataset_sha = hashlib.sha256(dataset_bytes).hexdigest()
    fit = json.loads(dataset_bytes)["fit"]
    expected_archive = {"path": case["reference"], "sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                        "dataset_sha256": dataset_sha}
    if (schema, source["id"], source["method"], source["reference_archive"]) != (
            retention.SCHEMA, case["id"], method, expected_archive):
        raise ValueError(f"{label}: direct filter receipt names another scenario or reference")
    live, cpp = source["runs"]
    live_node, = live["recipe"]["pipeline"]
    cpp_node, = cpp["recipe"]["pipeline"]
    build = cpp["runtime"]
    symbol = transform_symbol(method, {})
    if ((live["id"], live["role"], live["mode"], live["recipe"]["language"]) != (
            retention.LIVE, "reference", "out-n4a", "Python")
            or (cpp["id"], cpp["role"], cpp["mode"], cpp["recipe"]["language"]) != (
                retention.CLI, "direct", "out-n4a", "C++")
            or (build["library_revision"], build["build_profile"]) != (revision, retention.PORTABLE)
            or live_node != recipe["pipeline"][0]
            or (cpp_node["method"], cpp_node["params"], cpp_node["operator"]) != (method, live_node["params"], symbol)
            or any(live["runtime"][key] != runtime[key] for key in ("python", "reference_versions"))):
        raise ValueError(f"{label}: filter identity, parameters, package versions or C++ build differ")
    fingerprints = retention.input_digests(fit)
    if any(run["runtime"]["dataset_sha256"] != dataset_sha
           or run["runtime"]["effective_input_sha256"] != fingerprints for run in (live, cpp)):
        raise ValueError(f"{label}: a direct run used different calibration inputs")
    masks = {retention.SEALED: sealed, retention.LIVE: live["observation"], retention.CLI: cpp["observation"]}
    if any(mask != retention.observation(fit["sample_ids"], mask["values"]) for mask in masks.values()):
        raise ValueError(f"{label}: a retention observation differs from its ordered calibration mask")
    link = retention.comparison(retention.LINK, retention.SEALED, retention.LIVE, masks)
    result = retention.comparison(retention.DIRECT, retention.CLI, retention.LIVE, masks)
    if source["comparisons"] != [link, result] or link["status"] != "pass":
        raise ValueError(f"{label}: direct comparisons differ from the recorded filter outputs")
    sdk = scenario["reference"]
    named = {key: sdk[key] for key in ("name", "language", "version", "symbol", "composition") if key in sdk}
    return {
        "id": f"cli/{case['id']}", "label": case["label"], "status": result["status"],
        "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
        "reference": {**named, "status": "measured", "note": "Direct call on the archived calibration rows"},
        "native": {"name": build["library"], "language": "C++", "symbol": symbol, "status": "measured",
                   "version": build["library_version"], "executionRoute": "native_c_abi", "referenceCheck": result["status"],
                   "referenceDelta": {"metric": "Different retained sample assignments", "tolerance": 0,
                                      "value": result["membership_differences"]}},
        "libraries": [], "variants": [],
        "basisNote": "Both implementations ran directly on the same binary32 calibration rows as the sealed SDK pipeline.",
    }


def project_matched_direct(root, method, case, scenario, recipe, runtime, revision):
    """Recompute the portable and variant CLI edges from their own recorded arrays."""
    if case.get("kind") in {None, "prediction", "stack"} and "predictionDirectReceipt" in case:
        from benchmarks.cross_binding import standalone_prediction_evidence as direct

        path = (root / case[direct.FIELD]).resolve()
        if path != root / method / case["id"] / "prediction-direct.json":
            raise ValueError(f"{method}/{case['id']}: invalid standalone prediction receipt path")
        receipt = json.loads(path.read_bytes())
        comparison = direct.verify(root, method, case, revision, receipt)
        measured = receipt["direct"]["runtime"]
        step = receipt["direct"]["recipe"]["pipeline"][-1]
        native = {"name": "n4m", "language": "C++", "symbol": measured.get("symbol") or step["operator"],
                  "version": measured["library_version"], "status": "measured", "executionRoute": "native_c_abi"}
        named = native.copy()
        if comparison:
            saved = scenario["reference"]
            named = {key: saved[key] for key in ("name", "language", "symbol", "displaySymbol", "version", "composition")
                     if key in saved}
            native.update(referenceCheck=comparison["status"], referenceDelta=_delta(comparison))
        if receipt.get("host"):
            native["milliseconds"] = receipt["cppMilliseconds"]
            if comparison:
                named["milliseconds"] = receipt["referenceMilliseconds"]
        return {"id": f"cli/{case['id']}", "label": case["label"],
                "status": comparison["status"] if comparison else "pass",
                "comparisonProtocol": "Direct predictions on matched calibration and held-out rows",
                "reference": {**named, "status": "measured"}, "native": native, "libraries": [], "variants": [],
                **({"hardware": timing_hardware({"host": receipt["host"]})} if receipt.get("host") else {})}
    if case.get("kind") == "spectra":
        from benchmarks.cross_binding import spectral_direct_evidence as direct

        if direct.FIELD in case:
            path = (root / case[direct.FIELD]).resolve()
            if path != root / method / case["id"] / "spectral-direct.json":
                raise ValueError(f"{method}/{case['id']}: invalid standalone spectral receipt path")
            receipt = json.loads(path.read_bytes())
            libraries = []
            if direct.SOPLS_STOCK_FIELD in case:
                stock = (root / case[direct.SOPLS_STOCK_FIELD]).resolve()
                if stock != root / method / case["id"] / "standalone-sopls.json":
                    raise ValueError(f"{method}/{case['id']}: invalid standalone SO-PLS receipt path")
                [declaration] = scenario["libraries"]
                libraries.append(direct.stock_sopls_row(root, case, receipt, declaration, json.loads(stock.read_bytes())))
            if receipt["schema"] == direct.PORTABLE_SCHEMA:
                cpp, identity = direct.portable_operand(root, method, case, revision)
                direct.portable_result(case, cpp, identity, receipt)
                measured = cpp["run"]["runtime"]
                native = {"name": "n4m", "language": "C++", "symbol": measured["symbol"],
                          "version": measured["library_version"], "status": "measured",
                          "executionRoute": "native_c_abi"}
                return {"id": f"cli/{case['id']}", "label": case["label"], "status": "pass",
                        "comparisonProtocol": "Direct C++ and C++ pipeline on matched inputs",
                        "canonicalReferenceOperand": "native", "reference": native.copy(),
                        "native": {**native, "milliseconds": receipt["timing"]["cpp"]},
                        "variants": [], "libraries": libraries, "hardware": timing_hardware(receipt["timing"])}
            cpp, reference, identity = direct.operands(root, method, case, revision)
            observed = direct.check(case, cpp, reference, identity, receipt)
            limit = direct.reviewed_limit(case, cpp, reference, observed)
            measured = cpp["run"]["runtime"]
            timing = receipt["timing"]
            hardware = timing_hardware(timing)
            saved = scenario["reference"]
            named = {key: saved[key] for key in ("name", "language", "symbol", "version", "composition") if key in saved}
            if "rawAstropy" in receipt:
                raw, version = direct.raw_absorbance_check(root, case, reference, receipt)
                warning = raw["status"] == "fail"
                libraries.append({"name": "Astropy", "language": "Python", "symbol": direct.RAW_ABSORBANCE,
                                  "version": version, "status": "measured", "referenceDelta": _delta(raw),
                                  "referenceCheck": "informational" if warning else raw["status"],
                                  "externalWarning": warning, "note": direct.RAW_ABSORBANCE_NOTE,
                                  "milliseconds": receipt["rawAstropy"]["milliseconds"]})
            return {"id": f"cli/{case['id']}", "label": case["label"], "status": observed["status"],
                    "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
                    **({"reviewedLimit": limit} if limit else {}),
                    "reference": {**named, "status": "measured", "milliseconds": timing["reference"],
                                  "note": "Direct fit and transform of the archived calibration and held-out rows."},
                    "native": {"name": "n4m", "language": "C++", "symbol": measured["symbol"],
                               "version": measured["library_version"], "status": "measured",
                               "executionRoute": "native_c_abi", "milliseconds": timing["cpp"],
                               "referenceCheck": observed["status"], "referenceDelta": _delta(observed),
                               **({"reviewedReferenceLimit": limit} if limit else {})},
                    "variants": [], "libraries": libraries, "hardware": hardware}
    if case.get("kind") == "diagnostics":
        from benchmarks.cross_binding import diagnostic_direct_evidence

        if diagnostic_direct_evidence.FIELD in case:
            return diagnostic_direct_evidence.project(root, method, case, scenario, revision)
        return None
    if case.get("kind") == "classification":
        return _classification_direct(root, method, case, scenario, revision)
    if case.get("kind") == "selection":
        return _selection_direct(root, method, case, scenario, revision)
    if case.get("kind") == "folds":
        return _folds_direct(root, method, case, scenario, revision)
    if case.get("kind") == "retention":
        return _retention_direct(root, method, case, scenario, recipe, runtime, revision)
    relative = case.get("matchedReceipt")
    controls = case.get("directControls", {}).get("comparisons", ())
    if not relative or not any(row.get("comparison_kind") == DIRECT for row in controls):
        return None
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Matched receipt leaves the SDK evidence directory: {relative}")
    receipt = json.loads(path.read_bytes())
    source = receipt["case"]
    if source["id"] != case.get("archiveScenario", case["id"]):
        raise ValueError(f"{method}: matched direct receipt names another scenario")
    direct, = (row for row in source["comparisons"] if row["comparison_kind"] == DIRECT)
    if direct["metric"] not in {"elementwise_allclose", "rmse_rel", "max_abs"} or direct.get("right_rounded_to_binary32"):
        raise ValueError(f"{method}/{source['id']}: incompatible direct comparison rule")
    runs = {run["id"]: run for run in source["runs"]}
    cpp, reference = runs[direct["left"]], runs[direct["right"]]
    paired, = (row for row in source["comparisons"]
               if row["comparison_kind"] == REFERENCE and row["right"] == reference["id"])
    sdk_ref = runs[paired["left"]]
    if (not case["reference"].endswith("/" + sdk_ref["archive"])
            or runtime != sdk_ref["runtime"] or recipe["language"] != reference["recipe"]["language"]
            or reference["role"] != "reference" or reference["mode"] != "out-n4a"):
        raise ValueError(f"{method}/{source['id']}: SDK and direct reference provenance differ")
    node, = reference["recipe"]["pipeline"]
    reference_node, = (item for item in recipe["pipeline"] if item.get("operator") == node["operator"])
    fingerprints, required = (
        ("effective_input_raw_f64le_sha256", {"x_fit", "x_evaluate"})
        if direct["metric"] == "elementwise_allclose"
        else ("effective_input_sha256", {"x_train", "y_train", "x_eval"})
    )
    if reference_node["params"] != node["params"] or any(
        runtime.get(key) != value for key, value in reference["runtime"].items()
        if key not in {"execution", "timing", "timing_host", fingerprints}
    ):
        raise ValueError(f"{method}/{source['id']}: reference call or package versions differ")
    hardware = receipt.get("hardware")
    reference_timing = {}
    if (host := cpp["runtime"].get("timing_host")) and host == reference["runtime"].get("timing_host"):
        hardware = timing_hardware({"host": host})
        reference_timing = _measured_timing(reference["runtime"], hardware)
    native, parameters = _cpp(cpp, revision, method, hardware)
    if cpp["runtime"]["build_profile"] != "dev-release":
        raise ValueError(f"{method}/{source['id']}: standalone baseline is not the portable C++ build")
    for run in (cpp, reference, sdk_ref):
        if not required <= run["runtime"].get(fingerprints, {}).keys():
            raise ValueError(f"{method}/{source['id']}: {run['id']} lacks the matched input fingerprints")
    _require_effective_inputs(method, [cpp, reference, sdk_ref])
    observed = recompute(direct, runs)
    _check(f"{method}/{source['id']}", direct, observed)
    numpy_method, numpy_symbol = NUMPY_PREDICTION_REFERENCES.get(node["operator"], (None, None))
    if (method == numpy_method
            and paired["metric"] == "max_abs" and paired["tolerance"] == 0.0 and paired["status"] == "pass"):
        scenario["reference"].update(name="NumPy", symbol=numpy_symbol, version=runtime["numpy"])
        scenario["reference"].pop("analyticalControl", None)
    native.update(referenceCheck=observed["status"], referenceDelta=_delta(observed), executionRoute="native_c_abi")
    variants = []
    for edge in source["comparisons"]:
        if edge["comparison_kind"] != VARIANT or edge["right"] != cpp["id"]:
            continue
        run = runs[edge["left"]]
        variant, variant_params = _cpp(run, revision, method, hardware)
        if variant_params != parameters:
            raise ValueError(f"{method}/{source['id']}: standalone variant uses different parameters")
        if run["runtime"].get(fingerprints) != cpp["runtime"][fingerprints]:
            raise ValueError(f"{method}/{source['id']}: standalone variant uses different fit or evaluation input")
        _require_effective_inputs(method, [cpp, run, reference])
        _check(f"{method}/{source['id']}/{run['id']}", edge, recompute(edge, runs))
        compared = recompute({**direct, "left": run["id"]}, runs)
        variant.update(implementationType="build", referenceCheck=compared["status"], referenceDelta=_delta(compared),
                       nativeCheck=edge["status"], nativeDelta=_delta(edge))
        variants.append(variant)
    identity = {key: scenario["reference"][key] for key in (
        "name", "language", "version", "displaySymbol", "composition", "analyticalControl", "canonicalEligible",
        "implementationScope",
    ) if key in scenario["reference"]}
    if numpy_method:
        identity["analyticalControl"] = True
    symbol = scenario["reference"].get("symbol") or node["operator"]
    return {
        "id": f"cli/{case['id']}", "label": case["label"], "status": observed["status"],
        "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
        "reference": {**identity, "symbol": symbol, "status": "measured", "note": f"Direct call: {node['operator']}",
                      **reference_timing},
        "native": native, "libraries": [], "variants": variants,
        **({"hardware": hardware} if hardware else {}),
        "basisNote": "Both implementations ran directly on the same materialized calibration and held-out rows.",
    }
