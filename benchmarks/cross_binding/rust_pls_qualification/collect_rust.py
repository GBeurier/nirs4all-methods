# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify the executed Rust regression or classification pipeline and seal its result with Core."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.archived_prediction_sources import attest_effective_inputs
from benchmarks.cross_binding.pipeline_qualification import (
    IN_N4A_SDK_ENGINES,
    collect,
    compare_classification,
    prediction_runtime_identity,
    read_archive,
)
from benchmarks.cross_binding.qualify_predict import BINDING_TOLERANCE, encode_array
from benchmarks.cross_binding.run_sdk_prediction_variants import compare

REGRESSION_API = "nirs4all::N4mRolePipeline::fit_recipe/predict"
LINKED_REGRESSION_API = "nirs4all::methods_linked::N4mRolePipeline::fit_recipe/predict"
CLASSIFICATION_API = (
    "nirs4all::N4mRolePipeline::fit_recipe/predict"
    "+pipeline().decision_function/predict_proba"
)
CLASSIFICATION_PROFILE = "python-sdk-classification-v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_runtime_attestation(identity, native_library, library_sha, linkage):
    """Verify which library the fresh Core process used."""
    path = str(native_library.resolve(strict=True))
    mapping = identity["loaded_libn4m"]
    attestation = identity["runtime_attestation"]
    mapped = attestation["library_path"]
    before = [path] if linkage == "linked" else []
    if (identity.get("methods_binding_linkage") != linkage or mapping.get("before_first_call") != before
            or mapping.get("after_run") != [mapped] or (mapped == path) != (linkage == "linked")
            or attestation.get("source_library_path") != path or attestation.get("linkage") != linkage
            or attestation.get("library_sha256") != library_sha):
        raise ValueError(f"Core's {linkage} route did not attest its single mapped Methods image")


def prepare_case(source, source_path, rust, native_library, library_sha, executable_sha, weight_replay=None, *,
                 sdk_runtime=None, source_run=None):
    """Verify one Rust host result and prepare the portable comparison for sealing.

    A source archive that recorded no build profile or effective inputs (a staged SDK archive)
    is a portable ``dev-release`` operand: its library digest must be the one that ran, and the
    exact Python refit of ``sdk_runtime`` proves the inputs. ``source_run`` names the archive in
    the comparison and defaults to the matched cohort's ``python-<build>``.
    """
    identity = rust["runtime"]
    recorded = prediction_runtime_identity(source["run"]["runtime"])
    method = source["run"]["method"]
    scenario = f"{source['run']['scenario']}-rust-core"
    build = recorded.get("build_profile") or identity["build_profile"]
    if "build_profile" not in recorded and build != "dev-release":
        raise ValueError("A source archive without a build profile is the portable dev-release operand")
    expected_role = "binding" if build == "dev-release" else "variant"
    classification = source["recipe"].get("profile") == CLASSIFICATION_PROFILE
    entrypoint = CLASSIFICATION_API if classification else REGRESSION_API
    if identity["execution_api"] == LINKED_REGRESSION_API and not classification:
        library = str(native_library.resolve(strict=True))
        if (identity.get("methods_binding") != "linked" or identity.get("linked_library") != library
                or identity.get("libn4m_mapped_before_first_call") != [library]
                or identity.get("libn4m_mapped_after_run") != [library]):
            raise ValueError("Linked Rust must use exactly the requested Methods library from process start")
        identity["methods_binding_linkage"] = "linked"
        identity["build_profile"] = build
        rust["id"] = f"rust-core-linked-{build}"
        entrypoint = LINKED_REGRESSION_API
    elif (feature := identity.get("core_feature")) in {"methods-linked", "methods-dynamic"}:
        linkage = feature.removeprefix("methods-")
        verify_runtime_attestation(identity, native_library, library_sha, linkage)
        if rust["id"] != f"rust-core-{linkage}-{build}":
            raise ValueError("Rust recipe identity differs from the attested library linkage")
    # The Rust host admits a regressor or classifier from the native manifest
    # of the library it loaded and fits the owner method of the source archive.
    if (
        identity["execution_api"] != entrypoint
        or [step["operator"] for step in rust["recipe"]["pipeline"]]
        != [f"n4m:{method}"]
        or source["run"]["mode"] != "in-n4a"
        or source["run"]["role"] != expected_role
        or recorded["engine_receipt"]["engine"] not in IN_N4A_SDK_ENGINES
        or recorded["engine_receipt"]["engine"] != source["recipe"]["engine"]
        or rust["role"] != expected_role
    ):
        raise ValueError("Expected the measured Python SDK build operand")
    expected = {
        "input_archive_sha256": source["sha256"],
        "dataset_sha256": source["datasetSha256"],
        "native_library_sha256": library_sha,
        "library_revision": recorded["library_revision"],
        "build_profile": build,
    }
    for key, value in expected.items():
        if identity[key] != value:
            raise ValueError(f"Rust did not verify the required {key}")
    if recorded["native_library_sha256"] != expected["native_library_sha256"]:
        raise ValueError("Python and Rust loaded different Methods binaries")
    # Reseal the dataset member that Core verified. Node's JSON round trip turns
    # integral binary64 targets, such as Poisson counts, into integers.
    with zipfile.ZipFile(source_path) as archive:
        dataset_bytes = archive.read("dataset.json")
    if sha(dataset_bytes) != source["datasetSha256"]:
        raise ValueError("The source dataset member differs from the Core fingerprint")
    data = json.loads(dataset_bytes)
    fit, evaluate = data["fit"], data["evaluate"]
    if not classification:
        params = dict(source["recipe"]["pipeline"][-1]["params"])
        named = {key: params.pop(key) for key in ("blocks", "feature_groups") if key in params}
        integer_fingerprints = {key: sha(np.asarray(values, dtype="<i8").tobytes()) for key, values in named.items()}
        fingerprints = {}
        if domain := data.get("target_domain"):
            named["X_target"] = "target_domain"
            fingerprints["X_target"] = sha(np.asarray(domain["x"], dtype="<f8").tobytes())
        if source["recipe"].get("fit_influence"):
            if not weight_replay or rust["runtime"].get("weight_refit_replay") != weight_replay["attestation"]:
                raise ValueError(f"{scenario}: calibrated weights differ from the verified Python refit")
            named["sample_weight"] = weight_replay["weights"]
            fingerprints["sample_weight"] = sha(np.asarray(named["sample_weight"], dtype="<f8").tobytes())
        if (rust["recipe"]["pipeline"][0]["params"] != params
                or rust["recipe"].get("fit_inputs", {}) != named
                or rust["runtime"].get("fit_input_raw_f64le_sha256", {}) != fingerprints
                or rust["runtime"].get("fit_input_raw_i64le_sha256", {}) != integer_fingerprints):
            raise ValueError(f"{scenario}: Rust used different parameters or named fit inputs")
    # Classifiers fit binary64 class codes; regressors the binary32 targets.
    targets = np.asarray(fit["y"], dtype="<i8" if classification else "<f4")
    arrays = {
        "x_train": np.asarray(fit["x"], dtype="<f8"),
        "x_eval": np.asarray(evaluate["x"], dtype="<f8"),
        "y_train": targets.astype("<f8"),
    }
    rust_hashes = {key: sha(value.tobytes()) for key, value in arrays.items()}
    if classification:
        # The Python worker hashes the matrices its full refit received.
        effective = recorded["effective_input_raw_f64le_sha256"]
        if effective != rust_hashes:
            raise ValueError(
                "Reconstructed effective inputs differ from the actual Python refit"
            )
    else:
        effective = {key: sha(encode_array(value)) for key, value in arrays.items()}
        if refit := attest_effective_inputs(source, data, sdk_runtime, effective):
            identity["python_refit_replay"] = refit
    if identity["effective_input_raw_f64le_sha256"] != rust_hashes or identity[
        "effective_input_shapes"
    ] != {key: list(v.shape) for key, v in arrays.items()}:
        raise ValueError(
            "Rust did not fit and predict with the effective Python inputs"
        )
    if not identity["fitted_state_replay_exact"]:
        raise ValueError("Rust Core did not reproduce its fitted state predictions")
    identity["effective_input_sha256"] = effective
    identity["rust_executable_sha256"] = executable_sha
    identity["compare_scope"] = identity["scope"] if classification else (
        "full calibration fit and ordered held-out prediction"
    )
    if classification:
        fields = compare_classification(
            rust["outputs"], source["result"]["outputs"], BINDING_TOLERANCE
        )
        comparison = {
            "left": rust["id"],
            "right": source_run or f"python-{build}",
            "fields": fields,
            "tolerance": BINDING_TOLERANCE,
            "status": "pass" if all(field["passed"] for field in fields) else "fail",
        }
    else:
        comparison = compare(
            rust, source["result"], BINDING_TOLERANCE, rust["id"], source_run or f"python-{build}"
        )
    check = {
        **comparison,
        "right_archive_sha256": source["sha256"],
        "dataset_sha256": source["datasetSha256"],
        "scope": identity["compare_scope"],
    }
    return method, {"id": scenario, "inputs": data, "runs": [rust], "comparisons": [check]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rust-output", type=Path, required=True)
    parser.add_argument("--rust-executable", type=Path, required=True)
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = read_archive(args.source, args.core_sdk, args.node)
    rust = json.loads(args.rust_output.read_bytes())
    method, case = prepare_case(source, args.source, rust, args.native_library,
                                sha(args.native_library.read_bytes()), sha(args.rust_executable.read_bytes()))
    (check,) = case["comparisons"]
    collect(
        {
            "method_id": method,
            "cases": [case],
        },
        "learner",
        args.output,
        args.core_sdk,
        args.node,
    )
    reopened = read_archive(
        args.output / case["id"] / f"{rust['id']}.n4a", args.core_sdk, args.node
    )
    if reopened["datasetSha256"] != source["datasetSha256"] or (
        reopened["result"]["outputs"] != rust["outputs"]
        or reopened["run"]["runtime"] != rust["runtime"]
    ):
        raise ValueError("Sealed Rust archive differs from the verified Rust output")
    print(json.dumps(check))
    return 0 if check["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
