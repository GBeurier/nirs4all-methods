# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run declared R third-party learners on archived matched regression cases.

Each matched case pairs the portable Python SDK pipeline with a canonical
reference archive. When that reference has an exact counterpart in the selected stock R
package (``pls``, ``mixOmics``, ``multiblock``, ``MBAnalysis`` or ``ade4``, ``--library``), the external learner runs inside the
public nirs4all R SDK pipeline (a ``nirs4all_controller`` learner fitted by
``nirs4all_fit``) on the reference archive's calibration rows and predicts its
ordered held-out rows. The run is sealed by Core as a host receipt naming the
reference archive by SHA-256 and is compared with the canonical reference. A
direct call to the same package outside the SDK and a fresh-process replay of
the sealed recipe are controls.

Inapplicable references are reported as rejected specifications, never refit
with other settings.
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np

from benchmarks.cross_binding.matched_route_evidence import (
    LIBRARY_KINDS,
    PRIMARY_KINDS,
    recompute,
    verify_matched_case,
)
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    is_cpp_pipeline_method,
    is_cpp_pipeline_reference,
    prediction_runtime_identity,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualify_predict import (
    BINDING_TOLERANCE,
    REFERENCE_TOLERANCE,
    encode_array,
)
from benchmarks.cross_binding.run_r_prediction_qualification import (
    r_environment,
    run_r,
    source_sha256,
)
from benchmarks.cross_binding.sdk_cpu_build_evidence import FIELD as CONFORMANCE

DRIVER = Path(__file__).with_name("run_pipeline_qualification.R")
RECEIPT = "matched-receipt.json"
(LIBRARY_KIND,) = LIBRARY_KINDS
CONTROL_KIND = "alternate_sdk_vs_live_reference"
R_VERSION = "4.3.3"


class Library(NamedTuple):
    """One stock R package run as the third-party learner of an archived reference."""

    package: str
    version: str
    run_id: str
    suffix: str
    direct_id: str


PLS = Library("pls", "2.8.5", "r-sdk-pls-library", "-r-pls-library", "r-pls-live-call")
MIXOMICS = Library("mixOmics", "6.26.0", "r-sdk-mixomics-library", "-r-mixomics-library", "r-mixomics-live-call")
MULTIBLOCK = Library("multiblock", "0.8.10", "r-sdk-multiblock-library", "-r-multiblock-library", "r-multiblock-live-call")
MBANALYSIS = Library("MBAnalysis", "2.1.1", "r-sdk-mbanalysis-library", "-r-mbanalysis-library", "r-mbanalysis-live-call")
ADE4 = Library("ade4", "1.7.24", "r-sdk-ade4-library", "-r-ade4-library", "r-ade4-live-call")
LWPLS = Library("lwpls", "0.3.0", "r-sdk-lwpls-library", "-r-lwpls-library", "r-lwpls-live-call")
SGPLS = Library("sgPLS", "1.8.1", "r-sdk-sgpls-library", "-r-sgpls-library", "r-sgpls-live-call")
LIBRARIES = {library.package: library for library in (PLS, MIXOMICS, MULTIBLOCK, MBANALYSIS, ADE4, LWPLS, SGPLS)}
MBPLS_LIBRARIES = (MULTIBLOCK, MBANALYSIS, ADE4)
ROSA_METHOD = "models.multiblock.rosa"
LWPLS_METHOD = "models.local.lw_pls"
GROUP_SPARSE_METHOD = "models.sparse.group_sparse_pls"
SGPLS_VARIANT = (
    "R sgPLS::gPLS selects groups in each component loading on standardized inputs. "
    "n4m applies block soft thresholding to the final SIMPLS regression coefficients. "
    "The configured retained group count and the n4m group penalty do not specify the same estimator."
)

# method -> (archived reference learner, SDK learner carrying the declared block widths, standardized profile)
MBPLS_PROFILES = {
    "models.multiblock.mb_pls": ("numpy_reference.EqualBlockMBPLS", "n4m.roles.MBPLS", False),
    "models.multiblock.mb_pls_standardized_simpls": (
        "r_reference.StandardizedMBPLS", "n4m.roles.MBPLSStandardizedSIMPLS", True),
}
# The equal-block-score operation has no demonstrated independent exact implementation: the stock MB-PLS packages
# below solve other algorithms, so their rows are measured variants with their exact deltas, never a pass bound.
EQUAL_BLOCK_VARIANTS = {
    "multiblock": ("R multiblock::mbpls (unscaled SIMPLS) derives its block weights by regression on the response, "
                   "so with one response it fits the PLS of the concatenated blocks instead of averaging the "
                   "normalized per-block weights of the equal-block-score operation. Its delta is a measured "
                   "external variant, not a defect of either implementation."),
    "MBAnalysis": ("R MBAnalysis::MBPLS (covariance superposition, no scaling) superposes regression-derived block "
                   "weights, so with one response it fits the PLS of the concatenated blocks instead of averaging the "
                   "normalized per-block weights of the equal-block-score operation. Its delta is a measured "
                   "external variant, not a defect of either implementation."),
    "ade4": ("R ade4::mbpls (uniform block inertia, covariance-weighted block scores) is another multiblock "
             "algorithm than the equal-block-score operation. Its delta is a measured external variant, not a "
             "defect of either implementation."),
}
RUN_ID = PLS.run_id
SCOPE = "final calibration refit and held-out predictions"
EXECUTION_API = ("nirs4all::nirs4all_pipeline(nirs4all::nirs4all_controller) / "
                 "nirs4all::nirs4all_fit / nirs4all::nirs4all_predict")


def sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def effective_digests(data: dict) -> dict:
    """Digests of the estimator inputs of an archived dataset: float64 spectra and binary32-stored targets."""
    arrays = {"x_train": np.asarray(data["fit"]["x"], dtype="<f8"),
              "y_train": np.asarray(data["fit"]["y"], dtype="<f4").astype("<f8"),
              "x_eval": np.asarray(data["evaluate"]["x"], dtype="<f8")}
    return {key: sha(encode_array(values)) for key, values in arrays.items()}


def refit_exact(sealed_runtime: dict, sealed_outputs: list, fresh: dict, data: dict) -> bool:
    """Whether a fresh-process refit reproduced the sealed predictions, pinned runtime and estimator inputs.

    The multiblock driver reports its own raw row-major digests under ``effective_input_sha256``; the runner records
    the Methods estimator digests there, so those are recomputed from the dataset instead of compared with the driver's.
    """
    fresh_runtime = {key: value for key, value in fresh["runtime"].items() if key != "effective_input_sha256"}
    stable = {key: value for key, value in sealed_runtime.items() if key in fresh_runtime}
    return (fresh["outputs"] == sealed_outputs and fresh_runtime == stable
            and sealed_runtime["effective_input_sha256"] == effective_digests(data))


def mbpls_learner(method: str, recipe: dict, native: dict | None, responses: int, library: Library) -> tuple[str, dict]:
    """Return the stock R MB-PLS call of ``library`` with the block widths declared by the SDK baseline recipe."""
    if method not in MBPLS_PROFILES or library not in MBPLS_LIBRARIES:
        raise ValueError(f"no declared {library.package} counterpart for {method}")
    reference_operator, native_operator, standardized = MBPLS_PROFILES[method]
    reference, params = recipe["pipeline"][-1]["operator"], recipe["pipeline"][-1]["params"]
    expected = {"n_components", "n_blocks", *(("standardized",) if standardized else ())}
    if (reference != reference_operator or set(params) != expected or (standardized and params["standardized"] is not True)
            or not all(type(params[key]) is int for key in ("n_components", "n_blocks"))):
        raise ValueError(f"no exact {library.package} counterpart for {reference} {params}")
    if responses != 1:
        raise ValueError("the R SDK fits one response per pipeline; MB-PLS scores depend on all responses")
    if native is None or native["pipeline"][-1].get("operator") != native_operator:
        raise ValueError("the SDK baseline recipe must declare the block widths of the qualified MB-PLS operation")
    declared = native["pipeline"][-1]["params"]
    blocks = declared.get("blocks")
    if (set(declared) != {"n_components", "blocks"} or declared["n_components"] != params["n_components"]
            or not isinstance(blocks, list) or len(blocks) != params["n_blocks"]
            or not all(type(width) is int and width > 0 for width in blocks)):
        raise ValueError(f"the SDK baseline declares other block widths than the reference: {declared}")
    components = params["n_components"]
    if library is MULTIBLOCK:
        return "multiblock::mbpls", {"ncomp": components, "blocks": blocks, "scale": standardized,
                                     "blockScale": "sqrtnvar" if standardized else "none", "method": "simpls"}
    if library is MBANALYSIS:
        return "MBAnalysis::MBPLS", {"ncomp": components, "blocks": blocks, "scale": standardized,
                                     "scale_block": standardized, "scale_y": False}
    return "ade4::mbpls", {"ncomp": components, "blocks": blocks, "scale": standardized, "option": "uniform"}


def r_learner(method: str, recipe: dict, responses: int, library: Library = PLS,
              native: dict | None = None) -> tuple[str, dict]:
    """Return the exact R call of ``library`` for a canonical reference recipe, or refuse it."""
    pipeline = recipe["pipeline"]
    if (recipe.get("language") != "Python" or recipe.get("engine") != "legacy" or len(pipeline) != 2
            or pipeline[0].get("operator") != "sklearn.model_selection.KFold" or pipeline[-1].get("id") != "learner"):
        raise ValueError("expected a fold-selected Python SDK final refit of one reference learner")
    operator, params = pipeline[-1]["operator"], pipeline[-1]["params"]
    if method == LWPLS_METHOD and library is LWPLS:
        binding = native["pipeline"][-1] if native else {}
        if (operator != "sklearn_reference.WeightedLocalPLS" or binding.get("operator") != "n4m.roles.LWPLS"
                or set(params) != {"n_components", "n_neighbors"} or params != binding.get("params")
                or not all(type(value) is int and value > 0 for value in params.values()) or responses != 1):
            raise ValueError("lwpls::lwpls_fit qualification requires matching local PLS parameters and one response")
        # n4m uses n_neighbors as the bandwidth control; its local model includes all calibration rows.
        return "lwpls::lwpls_fit", {"num_comp": params["n_components"], "localization": max(1.0, params["n_neighbors"] / 2),
                                   "neighbors": None, "similarity": "euclidean", "sparsity": 0.0,
                                   "scale": False, "robust": False}
    if method == GROUP_SPARSE_METHOD and library is SGPLS:
        binding = native["pipeline"][-1] if native else {}
        groups = params.get("feature_groups")
        n_components = params.get("n_components")
        if (operator != "r_reference.GroupSparsePLS" or binding.get("operator") != "n4m.roles.GroupSparsePLS"
                or set(params) != {"n_components", "group_lambda", "feature_groups"} or params != binding.get("params")
                or not isinstance(groups, list) or not all(type(group) is int for group in groups)
                or type(n_components) is not int or n_components < 1 or responses != 1):
            raise ValueError("sgPLS::gPLS qualification requires matching feature groups and one response")
        boundaries = [i for i in range(1, len(groups)) if groups[i] != groups[i - 1]]
        if not boundaries or len(set(groups)) != len(boundaries) + 1:
            raise ValueError("sgPLS::gPLS requires contiguous, multiple feature groups")
        return "sgPLS::gPLS", {"ncomp": n_components, "ind.block.x": boundaries,
                              "keepX": [len(boundaries)] * n_components, "mode": "regression", "scale": True}
    if method == ROSA_METHOD and library is MULTIBLOCK:
        binding = native["pipeline"][-1] if native else {}
        binding_params = binding.get("params", {})
        blocks = binding_params.get("blocks")
        if (operator != "numpy_reference.ROSA" or binding.get("operator") != "n4m.roles.ROSA"
                or set(params) != {"n_components", "n_blocks"} or set(binding_params) != {"n_components", "blocks"}
                or type(params["n_components"]) is not int or params["n_components"] < 1
                or type(params["n_blocks"]) is not int or responses != 1
                or binding_params["n_components"] != params["n_components"] or not isinstance(blocks, list)
                or len(blocks) != params["n_blocks"] or not blocks
                or not all(type(width) is int and width > 0 for width in blocks)):
            raise ValueError("multiblock::rosa qualification requires matching block widths and one response")
        return "multiblock::rosa", {"ncomp": params["n_components"], "blocks": blocks, "canonical": True}
    if library in MBPLS_LIBRARIES:
        return mbpls_learner(method, recipe, native, responses, library)
    if library is MIXOMICS:
        # mixOmics regression mode deflates Y by regression on the X scores, as scikit-learn's PLSRegression does.
        if (method != "models.pls.pls_regression" or operator != "sklearn.cross_decomposition.PLSRegression"
                or set(params) != {"n_components", "scale"} or not isinstance(params["scale"], bool)):
            raise ValueError(f"no exact mixOmics::pls counterpart for {method} {operator} {params}")
        if responses != 1:
            raise ValueError("the R SDK fits one response per pipeline; PLS2 scores depend on all responses")
        return "mixOmics::pls", {"ncomp": params["n_components"], "scale": params["scale"], "mode": "regression"}
    if method in {"models.pls.pls_regression", "models.pls.pls_fit_simple"}:
        if operator != "sklearn.cross_decomposition.PLSRegression" or set(params) != {"n_components", "scale"}:
            raise ValueError(f"no exact pls::plsr counterpart for {operator} {params}")
        if responses != 1:
            # scikit-learn fits PLS2 by NIPALS with Y deflation; SIMPLS and per-response fits differ.
            raise ValueError("PLS2 has no exact single-response R SDK decomposition")
        return "pls::plsr", {"ncomp": params["n_components"], "center": True, "scale": bool(params["scale"]),
                             "validation": "none", "method": "simpls"}
    if method == "models.pls.pcr":
        if (operator != "sklearn.pipeline.Pipeline"
                or params != {"pca": {"n_components": params.get("pca", {}).get("n_components"), "svd_solver": "full"},
                              "linear_regression": {"fit_intercept": True}}):
            raise ValueError(f"no exact pls::pcr counterpart for {operator} {params}")
        return "pls::pcr", {"ncomp": params["pca"]["n_components"], "center": True, "scale": False,
                            "validation": "none", "method": "svdpc"}
    if method == "models.specialized.recursive":
        if (operator != "sklearn_reference.FinalWindowPLS"
                or set(params) != {"n_components", "window_size"}
                or responses != 1
                or not all(type(params[key]) is int for key in ("n_components", "window_size"))
                or not 1 <= params["n_components"] < params["window_size"]):
            raise ValueError(f"no exact final-window pls::plsr counterpart for {operator} {params}")
        return "pls::plsr", {"ncomp": params["n_components"], "center": True, "scale": True,
                             "validation": "none", "method": "simpls", "window_size": params["window_size"]}
    raise ValueError("no declared R third-party learner")


def plan_case(args, method: str, folder: Path) -> dict:
    stored = json.loads((folder / RECEIPT).read_bytes())
    case = stored["case"]
    if case["id"] != folder.name:
        raise ValueError("receipt case identity differs from its folder")
    runs = {run["id"]: run for run in case["runs"]}
    (primary,) = (row for row in case["comparisons"] if row["comparison_kind"] in PRIMARY_KINDS)
    native_id, reference_id = primary["left"], primary["right"]
    if any(identifier not in runs for identifier in (native_id, reference_id)):
        raise ValueError("the matched receipt needs both an SDK baseline and a canonical reference archive")
    paths = [folder.parent / runs[identifier]["archive"] for identifier in (native_id, reference_id)]
    native, reference = read_archives(paths, args.core_sdk, args.node)
    for record, identifier, role in ((native, native_id, {"binding", "methods"}), (reference, reference_id, {"reference"})):
        observed = record["run"]
        if ((observed["method"], observed["scenario"], observed["mode"]) != (method, case["id"], "in-n4a")
                or observed["role"] not in role or observed["runtime"] != runs[identifier]["runtime"]):
            raise ValueError(f"{identifier}: archive differs from the matched receipt")
    learner = reference["recipe"]["pipeline"][-1]
    if reference["recipe"].get("language") == "R" and learner.get("library") == args.library.package:
        raise ValueError(f"the canonical reference already runs {learner['call']} in the R SDK")
    for record in (native, reference):
        if record["run"]["runtime"].get("native_library_sha256") != args.native_sha:
            raise ValueError(f"{record['run']['role']}: archive was not measured with the pinned Methods library")
    with zipfile.ZipFile(paths[1]) as bundle:
        raw = bundle.read("dataset.json")
    if sha(raw) != reference["datasetSha256"] or native["datasetSha256"] != reference["datasetSha256"]:
        raise ValueError("dataset bytes differ from the Core-verified archives")
    data = json.loads(raw)
    plan = prepare_plan(args.library, method, case["id"], data, native, reference, reference, reference_id)
    for record in (native, reference):
        if record["run"]["runtime"].get("effective_input_sha256") != plan["effective"]:
            raise ValueError(f"{record['run']['role']}: recorded estimator inputs differ from the archived rows")
    return plan


def prepare_plan(library, method, identifier, data, native, oracle, basis, basis_id):
    """Use the final calibration and recorded evaluation order of a verified SDK case."""
    fit, evaluate = data["fit"], data["evaluate"]
    if (set(fit) - {"x", "y", "sample_ids", "x_dtype"} or set(evaluate) - {"x", "y", "sample_ids", "x_dtype"}
            or len(set(fit["sample_ids"])) != len(fit["sample_ids"])
            or len(set(evaluate["sample_ids"])) != len(evaluate["sample_ids"])
            or set(fit["sample_ids"]) & set(evaluate["sample_ids"])):
        raise ValueError("expected disjoint unweighted calibration and held-out rows without extra fit inputs")
    targets = np.asarray(fit["y"], dtype="<f4").astype("<f8")
    arrays = {"x_train": np.asarray(fit["x"], dtype="<f8"), "y_train": targets,
              "x_eval": np.asarray(evaluate["x"], dtype="<f8")}
    if targets.ndim != 2 or not all(np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("expected finite spectra and a finite calibration response matrix")
    effective = {key: sha(encode_array(values)) for key, values in arrays.items()}
    call, params = r_learner(method, oracle["recipe"], targets.shape[1], library, native["recipe"])
    recipe = {"language": "R", "preprocessing": "legacy", "pipeline": [
        {"id": "input", "kind": "input", "inputs": []},
        {"id": "learner", "kind": "model", "inputs": ["input"], "call": call,
         "library": library.package, "library_version": library.version, "params": params},
    ]}
    if method in {ROSA_METHOD, LWPLS_METHOD, GROUP_SPARSE_METHOD}:
        recipe["fit_target_storage"] = "binary32"
    return {"method": method, "case": identifier, "data": data, "library": library,
            "r_inputs": {**data, "fit": {**fit, "y": targets.tolist()}},
            "reference": basis, "reference_id": basis_id,
            "reference_sha256": basis["sha256"], "arrays": arrays,
            "effective": effective, "recipe": recipe}


def plan_slot(preview, method, item, core_sdk, node, native_sha, library):
    """Match a native R third party against the reference of an existing prediction slot."""
    if not native_sha:
        raise ValueError("A prediction slot requires the digest of its Methods library")
    if library not in slot_libraries(method):
        raise ValueError(f"{method}: no prediction slot for {library.package}")
    independent = method in MBPLS_PROFILES and MBPLS_PROFILES[method][2]
    identifier = item.get("archiveScenario", item["id"])
    paths = [item["native"], item["reference"]]
    if not independent:
        operand = item.get("cppNative") or item.get("cppReference")
        if not operand:
            raise ValueError(f"{method}/{identifier}: expected a measured C++ SDK operand")
        paths.append(operand["archive"])
    root = preview.resolve()
    archives = [(root / path).resolve() for path in paths]
    if any(not archive.is_relative_to(root) for archive in archives):
        raise ValueError("a prediction operand leaves the preview")
    native, oracle, *cpp = read_archives(archives, core_sdk, node)
    basis, basis_id = (oracle, "python-reference") if independent else (cpp[0], "cpp-sdk-method")
    for record, roles in ((native, {"binding", "methods"}), (oracle, {"reference"}), (basis, {"reference", "methods"})):
        run = record["run"]
        runtime = prediction_runtime_identity(run["runtime"])
        if ((run["method"], run["scenario"], run["mode"]) != (method, identifier, "in-n4a") or run["role"] not in roles
                or record["datasetSha256"] != native["datasetSha256"]
                or runtime.get("native_library_sha256") != native_sha):
            raise ValueError("the slot requires paired SDK operands on the pinned Methods library")
    data = native["dataset"]
    if any(part.get("x_dtype") != "float32" or not np.array_equal(
        np.asarray(part["x"], dtype="<f4").astype("<f8"), part["x"]
    ) for part in (data["fit"], data["evaluate"])):
        raise ValueError("the archived SDK spectra must preserve the float32 input contract")
    plan = prepare_plan(library, method, identifier, data, native, oracle, basis, basis_id)
    if cpp and (not (is_cpp_pipeline_method(basis["recipe"], basis["run"])
                     or is_cpp_pipeline_reference(basis["recipe"], basis["run"]))
                or basis["run"]["runtime"].get("source_archive_sha256") != native["sha256"]
                or basis["run"]["runtime"].get("effective_input_sha256") != plan["effective"]):
        raise ValueError("the portable C++ archive does not attest the same calibration and evaluation inputs")
    return {**plan, "prediction_slot": True}


def slot_libraries(method):
    """Return stock R learners with a declared standalone prediction scope."""
    if method in MBPLS_PROFILES:
        return MBPLS_LIBRARIES
    library = {GROUP_SPARSE_METHOD: SGPLS, ROSA_METHOD: MULTIBLOCK, LWPLS_METHOD: LWPLS}.get(method)
    return (library,) if library else ()


def variant_note(method, library):
    if method in MBPLS_PROFILES and library in MBPLS_LIBRARIES and not MBPLS_PROFILES[method][2]:
        return EQUAL_BLOCK_VARIANTS[library.package]
    if method == GROUP_SPARSE_METHOD and library is SGPLS:
        return SGPLS_VARIANT
    return None


def slot_library_row(preview, method, item, archive, core_sdk, node, library):
    """Verify a sealed native R SDK slot and recompute its comparison for publication."""
    from benchmarks.cross_binding.prediction_library_evidence import compare_library

    run = archive["run"]
    runtime = run["runtime"]
    plan = plan_slot(preview, method, item, core_sdk, node, runtime.get("native_sha256"), library)
    expected = {
        "engine": "nirs4all-r-sdk", "execution_api": EXECUTION_API, "scope": SCOPE,
        "language_version": R_VERSION, "library": library.package, "library_version": library.version,
        "input_archive_sha256": plan["reference_sha256"], "dataset_sha256": plan["reference"]["datasetSha256"],
        "effective_input_sha256": plan["effective"], "response_pipelines": plan["arrays"]["y_train"].shape[1],
        "effective_input_shapes": {key: list(values.shape) for key, values in plan["arrays"].items()},
        "effective_input_raw_f64le_sha256": {key: sha(values.tobytes()) for key, values in plan["arrays"].items()},
    }
    if ((run["method"], run["scenario"], run["mode"], run["role"]) != (method, plan["case"], "in-n4a", "third_party")
            or archive["datasetSha256"] != expected["dataset_sha256"] or archive["recipe"] != plan["recipe"]
            or any(runtime.get(key) != value for key, value in expected.items())
            or not all(runtime.get(key) for key in ("sdk_version", "sdk_revision", "sdk_source_sha256", "driver_sha256"))):
        raise ValueError(f"{method}/{plan['case']}: invalid native R SDK measurement")
    (left,), (right,) = (record["result"]["outputs"] for record in (archive, plan["reference"]))
    delta, status = compare_library(method, left, right, warned=False)
    difference = variant_note(method, library) if status == "fail" else None
    return {"name": library.package, "symbol": plan["recipe"]["pipeline"][-1]["call"],
            "version": library.version, "language": "R", "status": "measured", "referenceDelta": delta,
            "referenceCheck": "informational" if difference else status, "externalWarning": bool(difference),
            "note": f"R {R_VERSION} · nirs4all R SDK {runtime['sdk_version']}. "
                    + (difference or "Final calibration refit and held-out predictions.")}


def measured_case(args, env, plan: dict) -> dict:
    library, method, label = plan["library"], plan["method"], plan["case"]
    if not plan.get("prediction_slot"):
        label += library.suffix
    alternative = [{"id": library.run_id, "role": "third_party", "recipe": plan["recipe"]}]
    runs = run_r(args.rscript, env, plan["r_inputs"], alternative, method, label, with_direct=True)
    (sdk,), (direct,) = ([run for run in runs if run["mode"] == mode] for mode in ("in-n4a", "out-n4a"))
    raw = {key: sha(np.ascontiguousarray(values).tobytes()) for key, values in plan["arrays"].items()}
    responses = plan["arrays"]["y_train"].shape[1]
    for run in (sdk, direct):
        runtime = run["runtime"]
        expected = {"library": library.package, "library_version": library.version, "language_version": R_VERSION,
                    "native_sha256": args.native_sha, "sdk_source_sha256": args.sdk_hash,
                    "sdk_revision": args.r_sdk_revision, "input_raw_f64le_sha256": raw,
                    "response_pipelines": responses}
        if run is sdk:
            expected["sdk_version"] = args.r_sdk_version
        if (run["recipe"] != plan["recipe"] or run["role"] != "third_party"
                or any(runtime.get(key) != value for key, value in expected.items())):
            raise ValueError(f"{method}/{label}: R used other inputs, packages or recipe: {runtime}")
    sdk["runtime"] = {
        **sdk["runtime"], "engine": "nirs4all-r-sdk", "execution_api": EXECUTION_API,
        "input_archive_sha256": plan["reference_sha256"], "dataset_sha256": plan["reference"]["datasetSha256"],
        "effective_input_sha256": plan["effective"], "effective_input_raw_f64le_sha256": raw,
        "effective_input_shapes": {key: list(values.shape) for key, values in plan["arrays"].items()},
        "driver_sha256": args.driver_sha, "scope": SCOPE,
    }
    direct = {**direct, "id": library.direct_id, "runtime": {**direct["runtime"], "dataset_sha256": plan["reference"]["datasetSha256"]}}
    if "effective_input_sha256" in direct["runtime"]:
        # The multiblock driver reports its raw row-major digests there; every route of a case records the same ones.
        direct["runtime"]["effective_input_sha256"] = plan["effective"]
    outputs = {library.run_id: {"outputs": sdk["outputs"]}, library.direct_id: {"outputs": direct["outputs"]},
               plan["reference_id"]: {"outputs": plan["reference"]["result"]["outputs"]}}
    compared = recompute({"left": library.run_id, "right": plan["reference_id"], "metric": "rmse_rel",
                          "tolerance": REFERENCE_TOLERANCE}, outputs)
    control = recompute({"left": library.run_id, "right": library.direct_id, "metric": "rmse_rel",
                         "tolerance": BINDING_TOLERANCE}, outputs)
    comparisons = [
        {**compared, "comparison_kind": LIBRARY_KIND, "right_archive_sha256": plan["reference_sha256"],
         "dataset_sha256": plan["reference"]["datasetSha256"], "comparison_scope": SCOPE},
        {**control, "comparison_kind": CONTROL_KIND, "comparison_scope": SCOPE},
    ]
    if compared["status"] != "pass" and (difference := variant_note(method, library)):
        comparisons[0]["external_warning"] = difference
    return {"id": label, "inputs": plan["data"], "runs": [sdk, direct], "comparisons": comparisons}


def replay(args, env, plan: dict, case: dict, record: dict) -> dict:
    """Refit the sealed R recipe in a fresh process and require identical predictions."""
    sdk = case["runs"][0]
    if ((record["run"]["method"], record["run"]["scenario"], record["run"]["role"]) != (plan["method"], case["id"], "third_party")
            or record["run"]["runtime"] != sdk["runtime"] or record["recipe"] != sdk["recipe"]
            or record["dataset"] != plan["data"] or record["result"]["outputs"] != sdk["outputs"]
            or record["datasetSha256"] != plan["reference"]["datasetSha256"]):
        raise ValueError(f"{case['id']}: sealed archive differs from the measured run")
    (fresh,) = run_r(args.rscript, env, plan["r_inputs"], [{"id": plan["library"].run_id, "role": "third_party",
                                                            "recipe": record["recipe"]}], plan["method"], case["id"])
    exact = refit_exact(sdk["runtime"], record["result"]["outputs"], fresh, plan["data"])
    return {"case": case["id"], "archive_sha256": record["sha256"], "replay_exact": exact}


def cold_replay(args) -> int:
    """Refit sealed R library archives in fresh R processes from nothing but their own members.

    Each archive is read through Core; its recorded recipe and ``dataset.json`` member (calibration
    targets at the SDK's binary32 storage, as measured) go to the R SDK driver, whose predictions,
    pinned runtime and input digests must equal the archive exactly.
    """
    args.native_library = args.native_library.resolve(strict=True)
    source = args.r_sdk_source.resolve(strict=True)
    env = r_environment(args.native_library, source, args.r_sdk_revision)
    archives = sorted(args.archives.glob(f"*/*/{args.library.run_id}.n4a"))
    if not archives:
        raise ValueError(f"{args.archives}: no sealed {args.library.run_id} archive")
    records = read_archives(archives, args.core_sdk, args.node)
    rows = []
    for path, record in zip(archives, records, strict=True):
        run = record["run"]
        if (run["role"], run["mode"], record["recipe"]["language"]) != ("third_party", "in-n4a", "R"):
            raise ValueError(f"{path}: not a sealed R third-party SDK run")
        raw = zipfile.ZipFile(path).read("dataset.json")
        if sha(raw) != record["datasetSha256"]:
            raise ValueError(f"{path}: dataset.json differs from the Core-verified digest")
        data = json.loads(raw)
        fit = {**data["fit"], "y": np.asarray(data["fit"]["y"], dtype="<f4").astype("<f8").tolist()}
        (fresh,) = run_r(args.rscript, env, {**data, "fit": fit}, [{"id": args.library.run_id,
                                                                    "role": "third_party", "recipe": record["recipe"]}],
                         run["method"], run["scenario"])
        rows.append({"method": run["method"], "case": run["scenario"], "archive_sha256": record["sha256"],
                     "outputs_exact": fresh["outputs"] == record["result"]["outputs"],
                     "runtime_exact": refit_exact(run["runtime"], fresh["outputs"], fresh, data)})
    bad = [row for row in rows if not (row["outputs_exact"] and row["runtime_exact"])]
    write_json(args.out, {"r_sdk_revision": args.r_sdk_revision, "native_sha256": sha(args.native_library.read_bytes()),
                          "archives": len(rows), "exact": len(rows) - len(bad), "inexact": bad, "rows": rows})
    print(json.dumps({"archives": len(rows), "exact": len(rows) - len(bad)}))
    return 1 if bad else 0


def stage_case(args, method: str, results: Path, host: dict, published: tuple[dict, dict]) -> dict:
    """Verify a library host with the staged case it names and project only its library rows."""
    from benchmarks.cross_binding.stage_spectral_sdk_preview import matched_pair

    scenario, item = published
    stored = json.loads((args.preview / item["matchedReceipt"]).read_bytes())
    directory = args.preview / method
    hosts = [(directory, other) for other in stored["hosts"]]
    if any(run["id"] == args.library.run_id for other in stored["hosts"] for run in other["runs"]):
        raise ValueError(f"{method}/{item['id']}: the staged case already holds an R library host")
    verified = verify_matched_case(directory, method, stored["case"], args.core_sdk, args.node,
                                   (*hosts, (results, host)), tuple(stored["replays"]))
    projected, case = matched_pair(verified, method, item["id"], stored["hardware"])
    # A library-only update retains existing captions even if the projector
    # now describes additional controls already present in the receipt.
    projected["basisNote"] = scenario["basisNote"]
    projected["native"]["note"] = scenario["native"]["note"]
    # Build conformance is a separately verified extension to the matched
    # receipt. This library stage leaves it on the existing case.
    projected_fields = ("libraryArchives", "hostChecks", CONFORMANCE)
    if ({key: value for key, value in projected.items() if key != "libraries"}
            != {key: value for key, value in scenario.items() if key != "libraries"} or scenario["libraries"]
            or {key: value for key, value in case.items() if key not in projected_fields}
            != {key: value for key, value in item.items() if key not in projected_fields}
            or case["hostChecks"][:len(item.get("hostChecks", []))] != item.get("hostChecks", [])
            or "libraryArchives" in item):
        raise ValueError(f"{method}/{item['id']}: projection changes more than the library rows")
    target = args.out / method / item["id"]
    target.mkdir(parents=True)
    staged = json.loads(json.dumps(host))
    for run in staged["runs"]:
        if run["mode"] == "in-n4a":
            source = results / run["archive"]
            shutil.copyfile(source, target / f"{run['id']}.n4a")
            if sha((target / f"{run['id']}.n4a").read_bytes()) != sha(source.read_bytes()):
                raise ValueError(f"{source}: staged copy differs")
            run["archive"] = f"{item['id']}/{run['id']}.n4a"
    write_json(target / RECEIPT, {**stored, "hosts": [*stored["hosts"], staged]})
    return {"libraries": projected["libraries"], "libraryArchives": case["libraryArchives"],
            "hostChecks": case["hostChecks"]}


def stage(args) -> int:
    """Write per-case staged receipts and the catalog rows they add; never copy the site."""
    catalog = json.loads((args.preview / "index.json").read_bytes())
    args.out.mkdir(parents=True)
    jobs = []
    for receipt in sorted(args.results.glob("*/comparison-index.json")):
        index = json.loads(receipt.read_bytes())
        method = index["method_id"]
        entry = catalog[method]
        published = {item["id"]: (scenario, item) for scenario, item in zip(entry["scenarios"], entry["cases"], strict=True)}
        for host in index["cases"]:
            case_id = host["id"].removesuffix(args.library.suffix)
            (key,) = (key for key, (_, item) in published.items() if item.get("archiveScenario", key) == case_id)
            jobs.append((method, receipt.parent, host, published[key]))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda job: stage_case(args, *job), jobs))
    delta = {}
    for (method, _, _, (_, item)), row in zip(jobs, rows, strict=True):
        delta.setdefault(method, {})[item["id"]] = row
    write_json(args.out / "catalog-delta.json", delta)
    counts = {method: {"cases": len(cases), "library_rows": sum(len(row["libraries"]) for row in cases.values()),
                       "pass": sum(lib["referenceCheck"] == "pass" for row in cases.values() for lib in row["libraries"])}
              for method, cases in delta.items()}
    print(json.dumps(counts, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage", help="Verify measured hosts and write per-case staged receipts")
    for key in ("preview", "results", "core-sdk", "out"):
        staging.add_argument(f"--{key}", required=True, type=Path)
    staging.add_argument("--node", required=True)
    staging.add_argument("--workers", type=int, default=4)
    measuring = commands.add_parser("measure", help="Run and seal the R library pipelines")
    for key in ("preview", "r-sdk-source", "native-library", "core-sdk", "out"):
        measuring.add_argument(f"--{key}", required=True, type=Path)
    measuring.add_argument("--r-sdk-revision", required=True)
    measuring.add_argument("--r-sdk-version", required=True)
    measuring.add_argument("--rscript", required=True)
    measuring.add_argument("--node", required=True)
    measuring.add_argument("--method", action="append", required=True)
    measuring.add_argument("--workers", type=int, default=4)
    measuring.add_argument("--case", action="append", help="Restrict to these matched case IDs (repeatable)")
    measuring.add_argument("--prediction-slots", action="store_true",
                           help="Fit declared R libraries in the SDK on archived prediction slots")
    replaying = commands.add_parser("replay", help="Refit sealed R library archives cold, from their own members")
    for key in ("archives", "r-sdk-source", "native-library", "core-sdk"):
        replaying.add_argument(f"--{key}", required=True, type=Path)
    replaying.add_argument("--out", required=True, type=Path)
    replaying.add_argument("--r-sdk-revision", required=True)
    replaying.add_argument("--rscript", required=True)
    replaying.add_argument("--node", required=True)
    for command in (staging, measuring, replaying):
        command.add_argument("--library", choices=sorted(LIBRARIES), default=PLS.package,
                             help="Stock R package run as the third-party learner")
    args = parser.parse_args()
    args.library = LIBRARIES[args.library]
    return {"stage": stage, "replay": cold_replay}.get(args.command, measure)(args)


def measure(args) -> int:
    args.native_library = args.native_library.resolve(strict=True)
    args.native_sha = sha(args.native_library.read_bytes())
    source = args.r_sdk_source.resolve(strict=True)
    args.sdk_hash = source_sha256(source)
    args.driver_sha = sha(DRIVER.read_bytes())
    args.out.mkdir(parents=True)
    slot_index = json.loads((args.preview / "index.json").read_bytes()) if args.prediction_slots else None
    if slot_index is not None and any(args.library not in slot_libraries(method) for method in args.method):
        raise ValueError("Prediction slot mode requires a declared R library for each method")
    env = r_environment(args.native_library, source, args.r_sdk_revision)
    rejected, failures, variants, replays, summary = [], [], [], [], {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for method in args.method:
            plans = []
            items = ([(item["id"], item) for item in slot_index[method]["cases"] if not item.get("matchedReceipt")]
                     if slot_index is not None else [(folder.name, folder) for folder in
                     sorted(path.parent for path in (args.preview / method).glob(f"*/{RECEIPT}"))])
            for identifier, item in items:
                if args.case and identifier not in args.case:
                    continue
                try:
                    plans.append(plan_case(args, method, item) if slot_index is None else plan_slot(
                        args.preview, method, item, args.core_sdk, args.node, args.native_sha, args.library))
                except (ValueError, KeyError) as error:
                    rejected.append({"method": method, "case": identifier, "reason": str(error)})
            if not plans:
                summary[method] = {"cases": 0, "library_pass": 0}
                continue
            cases = list(pool.map(lambda plan: measured_case(args, env, plan), plans))
            collect({"method_id": method, "cases": cases}, "learner", args.out / method, args.core_sdk, args.node)
            records = read_archives([args.out / method / case["id"] / f"{args.library.run_id}.n4a" for case in cases],
                                    args.core_sdk, args.node)
            replays += list(pool.map(lambda job: replay(args, env, *job), zip(plans, cases, records, strict=True)))
            for case in cases:
                failures += [{"method": method, "case": case["id"], "comparison": row}
                             for row in case["comparisons"] if row["status"] != "pass" and "external_warning" not in row]
                variants += [{"method": method, "case": case["id"], "library": args.library.package,
                              "metric": row["metric"], "value": row["value"]}
                             for row in case["comparisons"] if "external_warning" in row]
            summary[method] = {"cases": len(cases), "library_pass": sum(
                case["comparisons"][0]["status"] == "pass" for case in cases)}
    if source_sha256(source) != args.sdk_hash or sha(args.native_library.read_bytes()) != args.native_sha:
        raise ValueError("The R SDK or Methods library changed during the campaign")
    inexact = [row for row in replays if not row["replay_exact"]]
    result = {"r_sdk_revision": args.r_sdk_revision, "r_sdk_version": args.r_sdk_version,
              "r_sdk_source_sha256": args.sdk_hash, "native_sha256": args.native_sha, "driver_sha256": args.driver_sha,
              "methods": summary, "rejected": rejected, "failures": failures, "external_variants": variants,
              "replays": {"exact": len(replays) - len(inexact), "inexact": inexact}}
    write_json(args.out / "summary.json", result)
    print(json.dumps({key: value for key, value in result.items() if key != "replays"} | {
        "replays_exact": len(replays) - len(inexact), "replays": len(replays)}, indent=2))
    return 1 if failures or inexact or not replays or (slot_index is not None and rejected) else 0


if __name__ == "__main__":
    raise SystemExit(main())
