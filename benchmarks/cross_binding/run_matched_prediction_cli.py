# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run C++ and the sklearn reference outside n4a on matched prediction inputs."""

import argparse
import hashlib
import json
import os
import shutil
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.matched_route_evidence import (
    PRIMARY_KINDS,
    recompute,
    verify_matched_case,
)
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_prediction_qualification import (
    archived_refit_sample_weight,
    materialize_prediction_dataset,
    prediction_fit_arrays,
    prediction_fit_fingerprints,
    sdk_model,
    sdk_predictions,
)
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
from benchmarks.cross_binding.stage_spectral_sdk_preview import (
    MATCHED_SCHEMA,
    matched_pair,
)

PORTABLE = "dev-release"
BUILDS = {"native_c_abi": PORTABLE, "native_blas": "blas-on", "native_openmp": "omp-on",
          "native_blas_openmp": "blas-omp"}
DIRECT = "direct_vs_live_reference"
LINK = "sdk_reference_vs_live_reference"
VARIANT = "standalone_variant_vs_portable"
INPUT_KEYS = {"x_train", "y_train", "x_eval"}
# sdk_predictions counts the engine warnings of its own run inside warnings.catch_warnings, which swaps
# process-wide state. Concurrent SDK replays steal each other's receipts, so one replay runs at a time.
SDK_REPLAY = threading.Lock()


def _prediction_run(identifier, role, language, learner, values, runtime, sample_ids):
    if not np.isfinite(values).all():
        raise ValueError(f"{identifier}: held-out predictions are not finite")
    return {
        "id": identifier, "mode": "out-n4a", "role": role,
        "recipe": {"language": language, "pipeline": [learner]}, "runtime": runtime,
        "outputs": [{"name": "prediction", "sample_ids": sample_ids, "values": values.tolist()}],
    }


def _sample_weight(native, reference):
    """Re-observe both SDK refits before applying weights to a direct call."""
    influence = native["recipe"].get("fit_influence")
    if influence != reference["recipe"].get("fit_influence"):
        raise ValueError("The paired SDK recipes use different fit-influence policies")
    if influence is None:
        return None, {}
    with SDK_REPLAY:
        values, proof = archived_refit_sample_weight(native, native["dataset"])
        replay = sdk_predictions(reference["run"]["scenario"], reference["dataset"], reference["recipe"],
                                 record_refit_inputs=True)
    if (replay.get("effective_refit_sample_weight") != values
            or replay["effective_input_sha256"] != reference["run"]["runtime"]["effective_input_sha256"]
            or replay["outputs"] != reference["result"]["outputs"]):
        raise ValueError("The reference SDK refit did not reproduce the observed fit weights and predictions")
    weights = np.asarray(values, dtype="<f8")
    if hashlib.sha256(weights.tobytes()).hexdigest() != proof["sample_weight_sha256"]:
        raise ValueError("Direct fit weights differ from their attestation")
    return weights, {"weight_refit_replay": proof}


def _measure(method, verified, builds, revision, versions):
    case = verified["case"]
    primary, = (row for row in case["comparisons"] if row["comparison_kind"] in PRIMARY_KINDS)
    native, reference = (verified["records"][primary[key]] for key in ("left", "right"))
    ref_learner = reference["recipe"]["pipeline"][-1]
    learner = native["recipe"]["pipeline"][-1]
    if (reference["recipe"].get("language") != "Python"
            or not ref_learner.get("operator", "").startswith(("sklearn.", "sklearn_reference."))):
        return "reference outside the sklearn prediction cohort"
    if native["recipe"].get("na_policy") or native["recipe"].get("target_domain"):
        return "requires the missing-data or domain-specific direct protocol"
    if set(learner["params"]) & {"feature_groups", "blocks"}:
        return "requires declared block widths or feature-group IDs"
    if not learner["operator"].startswith("n4m.roles."):
        return "archive does not use a Methods role"
    if any(reference["run"]["runtime"].get(key) != value for key, value in versions.items()):
        return "installed sklearn routes differ from the archived package versions"

    data, _ = materialize_prediction_dataset(case["id"], native["dataset"], native["recipe"])
    arrays = prediction_fit_arrays(data)
    inputs = prediction_fit_fingerprints(arrays)
    if set(inputs) != INPUT_KEYS or any(
        entry["run"]["runtime"].get("effective_input_sha256") != inputs
        for entry in (native, reference)
    ):
        raise ValueError(f"{method}/{case['id']}: materialized inputs differ from the archived refit")
    train, target, test = (arrays[key] for key in ("x_train", "y_train", "x_eval"))
    weights, proof = _sample_weight(native, reference)
    sample_ids = native["dataset"]["evaluate"]["sample_ids"]
    fit_args = {"sample_weight": weights} if weights is not None else {}
    expected = sdk_model(ref_learner).fit(train, target, **fit_args).predict(test)
    expected = np.asarray(expected).reshape(len(sample_ids), -1)
    shared = {"dataset_sha256": verified["dataset_sha256"], "effective_input_sha256": inputs}
    if proof:
        shared["effective_input_sha256"] = {**inputs, "sample_weight": proof["weight_refit_replay"]["sample_weight_sha256"]}
    live = _prediction_run("python-reference-direct", "reference", "Python", ref_learner,
                           expected, {**shared, **versions}, sample_ids)
    if proof:
        live.update(proof)
    runs = [live]
    for build, info in builds.items():
        recorded = next((entry["run"]["runtime"] for entry in verified["records"].values()
                         if entry["run"]["role"] in {"binding", "variant"}
                         and entry["recipe"]["language"] == "Python"
                         and entry["run"]["runtime"].get("build_profile", PORTABLE) == build), None)
        if recorded is None:
            continue
        metadata = info["metadata"]
        if (recorded.get("library_revision") != revision
                or recorded.get("native_library_sha256") != metadata["library_sha256"]
                or recorded.get("effective_input_sha256") != inputs):
            raise ValueError(f"{method}/{case['id']}/{build}: SDK and CLI source or input identities differ")
        prediction, _ = probe_transform(
            info["probe"], info["library_path"], revision, metadata["library_version"],
            method, learner["params"], train, test, target, None, False,
            env=info["env"], threads=metadata["effective_threads"], role="predict", sample_weights=weights,
        )
        cpp_learner = {**learner, "operator": "n4m_estimator_fit + n4m_estimator_predict", "method": method}
        runs.append(_prediction_run(f"cli-cpp-{build}", "direct", "C++", cpp_learner, prediction,
                                    {**metadata, **shared, "build_profile": build}, sample_ids))
        if proof:
            runs[-1].update(proof)

    outputs = {**verified["outputs"], **{run["id"]: run for run in runs}}

    def compare(left, right, kind, metric, tolerance):
        edge = recompute({"left": left, "right": right, "metric": metric, "tolerance": tolerance}, outputs)
        return {**edge, "comparison_kind": kind, "dataset_sha256": verified["dataset_sha256"]}

    portable = f"cli-cpp-{PORTABLE}"
    pairing = compare(primary["right"], live["id"], LINK, "max_abs", 0.0)
    if pairing["status"] != "pass":
        raise ValueError(f"{method}/{case['id']}: direct reference differs from the sealed sklearn refit")
    checks = [
        pairing, compare(portable, live["id"], DIRECT, primary["metric"], primary["tolerance"]),
        *(compare(run["id"], portable, VARIANT, "max_abs", 1e-12) for run in runs[1:] if run["id"] != portable),
    ]
    return runs, checks


def campaign(args):
    index = json.loads((args.preview / "index.json").read_bytes())
    builds = {name: identify_build(args.build_root, key, name, args.revision) for key, name in BUILDS.items()}
    versions = {"numpy": version("numpy"), "scikit_learn": version("scikit-learn")}
    jobs = []
    for method, entry in index.items():
        if args.method and method not in args.method:
            continue
        for case in entry["cases"]:
            if case.get("kind") == "prediction" and case.get("language") == "Python" and case.get("matchedReceipt"):
                jobs.append((method, case))

    def measure(job):
        method, case = job
        relative = Path(case["matchedReceipt"])
        if not (args.preview / relative).resolve().is_relative_to(args.preview.resolve()):
            raise ValueError(f"{method}/{case['id']}: matched receipt leaves the preview tree")
        receipt = json.loads((args.preview / relative).read_bytes())
        raw = receipt["case"]
        if (receipt["schema"] != MATCHED_SCHEMA or "type" in receipt
                or relative != Path(method) / case["id"] / "matched-receipt.json"):
            return "not an untyped matched prediction receipt"
        if any(edge.get("comparison_kind") == DIRECT for edge in raw["comparisons"]):
            return "standalone reference comparisons already present"
        directory = args.preview / method
        hosts = tuple((directory, host) for host in receipt["hosts"])
        replays = tuple(receipt["replays"])
        checked = verify_matched_case(directory, method, raw, args.core_sdk, args.node, hosts, replays)
        measured = _measure(method, checked, builds, args.revision, versions)
        if isinstance(measured, str):
            return measured
        runs, edges = measured
        raw = {**raw, "runs": [*raw["runs"], *runs], "comparisons": [*raw["comparisons"], *edges]}
        checked = verify_matched_case(directory, method, raw, args.core_sdk, args.node, hosts, replays)
        _, updated = matched_pair(checked, method, case["id"], receipt["hardware"])
        return relative, {**receipt, "case": raw}, updated["directControls"], edges

    methods = set()
    counts = Counter()
    omissions = Counter()
    with TemporaryDirectory(dir=args.out.parent) as work, threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.workers) as pool:
        stage = Path(work) / "preview"
        copy = os.link if args.preview.stat().st_dev == Path(work).stat().st_dev else shutil.copy2
        shutil.copytree(args.preview, stage, copy_function=copy)
        for (method, case), outcome in zip(jobs, pool.map(measure, jobs), strict=True):
            if isinstance(outcome, str):
                omissions[outcome] += 1
                continue
            relative, receipt, controls, comparisons = outcome
            temp = stage / relative.with_suffix(".tmp")
            write_json(temp, receipt)
            temp.replace(stage / relative)
            case["directControls"] = controls
            methods.add(method)
            counts.update(edge["status"] for edge in comparisons)
        temporary_index = stage / "index.tmp"
        write_json(temporary_index, index)
        temporary_index.replace(stage / "index.json")
        stage.rename(args.out)
    print(json.dumps({"methods": sorted(methods), "comparisons": dict(counts), "omissions": dict(omissions)}, indent=2))
    return 1 if counts["fail"] or not methods else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "out", "build-root", "core-sdk"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out, args.preview = args.out.resolve(), args.preview.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview):
        parser.error("--out must be a new directory outside the matched preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
