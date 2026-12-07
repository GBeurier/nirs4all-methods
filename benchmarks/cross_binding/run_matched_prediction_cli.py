# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run C++ and the stock reference outside n4a on matched prediction inputs.

The live reference is the callable the sealed SDK reference archive recorded, including the NumPy full-basis O2PLS
reference, scikit-learn, an R package through ``Rscript``, GNU Octave libPLS or ``diPLSlib``. It runs on the arrays the archived SDK
refit consumed, and the portable C++ probe is a plain executable over the public C ABI. The case is refused, with its
reason, whenever the installed reference differs from the archived package versions or the materialized inputs differ from
the archived refit.
"""

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_route_evidence import (
    NUMPY_PREDICTION_REFERENCES,
    PRIMARY_KINDS,
    recompute,
    verify_matched_case,
)
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualify_compute_variants import CUDA, CUDA_KERNELS, TOLERANCE as CUDA_TOLERANCE
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_prediction_qualification import (
    R_LATENT_PACKAGES,
    archived_refit_sample_weight,
    materialize_prediction_dataset,
    octave_runtime,
    prediction_fit_arrays,
    prediction_fit_fingerprints,
    r_latent_runtime,
    sdk_model,
    sdk_predictions,
)
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
from benchmarks.cross_binding.stage_spectral_sdk_preview import (
    MATCHED_SCHEMA,
    matched_pair,
)

PORTABLE = "dev-release"
CUDA_PRESET = "cuda-on"
BUILDS = {"native_c_abi": PORTABLE, "native_blas": "blas-on", "native_openmp": "omp-on",
          "native_blas_openmp": "blas-omp"}
DIRECT = "direct_vs_live_reference"
LINK = "sdk_reference_vs_live_reference"
VARIANT = "standalone_variant_vs_portable"
INPUT_KEYS = {"x_train", "y_train", "x_eval"}
O2PLS_REFERENCE = "numpy_reference.O2PLS"
O2PLS_TOLERANCE = 1e-10
TIMING_SCOPE = "Single-thread estimator fit and ordered held-out prediction"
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


_ENVIRONMENTS = {}


def _reference_environment(operator):
    """Installed versions of a declared live reference, or None outside the supported cohort."""
    if operator not in _ENVIRONMENTS:
        environment = {"numpy": version("numpy"), "scikit_learn": version("scikit-learn")}
        if operator.startswith(("sklearn.", "sklearn_reference.")):
            found = environment
        elif operator in NUMPY_PREDICTION_REFERENCES:
            found = {"numpy": environment["numpy"]}
        elif operator in R_LATENT_PACKAGES:
            found = {**environment, "r_latent_reference": r_latent_runtime({R_LATENT_PACKAGES[operator]})}
        elif operator.startswith("octave_reference."):
            found = {**environment, "octave": octave_runtime()}
        elif operator == "diplslib.DIPLS":
            found = {**environment, "diplslib": version("diPLSlib")}
        else:
            found = None
        _ENVIRONMENTS[operator] = found
    return copy.deepcopy(_ENVIRONMENTS[operator])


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


def _record(call, host):
    """Measure three repetitions after a warm-up when local timing was requested."""
    result, _ = call()
    if not host:
        return result, {}
    samples = []
    for _ in range(3):
        result, elapsed = call()
        samples.append(elapsed)
    return result, {"timing_host": host, "timing": {"scope": TIMING_SCOPE, "unit": "ms",
                                                     "median": median(samples), "samples": samples}}


def _measure(method, verified, builds, revision, host=None):
    case = verified["case"]
    primary, = (row for row in case["comparisons"] if row["comparison_kind"] in PRIMARY_KINDS)
    native, reference = (verified["records"][primary[key]] for key in ("left", "right"))
    ref_learner = reference["recipe"]["pipeline"][-1]
    learner = native["recipe"]["pipeline"][-1]
    if reference["recipe"].get("language") != "Python":
        return "reference archive is not a Python SDK run"
    if (versions := _reference_environment(ref_learner.get("operator", ""))) is None:
        return "reference outside the declared live prediction cohort"
    if not learner["operator"].startswith("n4m.roles."):
        return "archive does not use a Methods role"
    if any(reference["run"]["runtime"].get(key) != value for key, value in versions.items()):
        return "installed reference routes differ from the archived package versions"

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
    # Feature groups, block widths and the unlabelled target-domain rows are fit inputs of the role, not hyper-parameters.
    probe_params = {key: value for key, value in learner["params"].items() if key not in {"blocks", "feature_groups"}}
    probe_inputs = {}
    if "feature_groups" in learner["params"]:
        probe_inputs["feature_groups"] = np.asarray(learner["params"]["feature_groups"])
    if "blocks" in learner["params"]:
        probe_inputs["block_sizes"] = np.asarray(learner["params"]["blocks"])
    if native["recipe"].get("target_domain"):
        domain = native["dataset"]["target_domain"]
        if set(domain["sample_ids"]) & set(native["dataset"]["fit"]["sample_ids"] + sample_ids):
            raise ValueError(f"{method}/{case['id']}: target-domain rows share identities with the calibration or held-out rows")
        probe_inputs["target_domain"] = np.asarray(domain["x"], dtype=np.float64)
        fit_args["X_target"] = probe_inputs["target_domain"]
    def run_reference():
        start = perf_counter()
        result = sdk_model(ref_learner).fit(train, target, **fit_args).predict(test)
        return result, (perf_counter() - start) * 1000

    expected, ref_timing = _record(run_reference, host)
    expected = np.asarray(expected).reshape(len(sample_ids), -1)
    shared = {"dataset_sha256": verified["dataset_sha256"], "effective_input_sha256": inputs}
    if proof:
        shared["effective_input_sha256"] = {**inputs, "sample_weight": proof["weight_refit_replay"]["sample_weight_sha256"]}
    live = _prediction_run("python-reference-direct", "reference", "Python", ref_learner,
                           expected, {**shared, **versions, **ref_timing}, sample_ids)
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
        run_native = partial(probe_transform, info["probe"], info["library_path"], revision, metadata["library_version"],
                             method, probe_params, train, test, target, None, False,
                             env=info["env"], threads=metadata["effective_threads"], role="predict", sample_weights=weights,
                             **probe_inputs)
        prediction, native_timing = _record(run_native, host if metadata["effective_threads"] == 1 else None)
        cpp_learner = {**learner, "operator": "n4m_estimator_fit + n4m_estimator_predict", "method": method}
        runs.append(_prediction_run(f"cli-cpp-{build}", "direct", "C++", cpp_learner, prediction,
                                    {**metadata, **shared, **native_timing, "build_profile": build}, sample_ids))
        if proof:
            runs[-1].update(proof)

    outputs = {**verified["outputs"], **{run["id"]: run for run in runs}}

    def compare(left, right, kind, metric, tolerance):
        edge = recompute({"left": left, "right": right, "metric": metric, "tolerance": tolerance}, outputs)
        return {**edge, "comparison_kind": kind, "dataset_sha256": verified["dataset_sha256"]}

    portable = f"cli-cpp-{PORTABLE}"
    pairing = compare(primary["right"], live["id"], LINK, "max_abs", 0.0)
    if pairing["status"] != "pass":
        raise ValueError(f"{method}/{case['id']}: direct reference differs from the sealed SDK refit")
    tolerance = min(primary["tolerance"], O2PLS_TOLERANCE) if ref_learner["operator"] == O2PLS_REFERENCE else primary["tolerance"]
    checks = [
        pairing, compare(portable, live["id"], DIRECT, primary["metric"], tolerance),
        *(compare(run["id"], portable, VARIANT, "max_abs", 1e-12) for run in runs[1:] if run["id"] != portable),
    ]
    return runs, checks


def _measure_additional_builds(method, verified, builds, revision):
    """Run missing standalone builds on an already measured CLI experiment."""
    case = verified["case"]
    direct = next((edge for edge in case["comparisons"] if edge["comparison_kind"] == DIRECT), None)
    if direct is None:
        return "standalone portable comparison is missing"
    known = {run["id"]: run for run in case["runs"]}
    cpp = known[direct["left"]]
    already_run = {run["runtime"].get("build_profile") for run in known.values() if run["role"] == "direct"}
    pending = {build: info for build, info in builds.items() if build not in already_run and build != PORTABLE}
    if not pending:
        return "standalone build comparisons already present"

    primary = next(edge for edge in case["comparisons"] if edge["comparison_kind"] in PRIMARY_KINDS)
    native, reference = (verified["records"][primary[key]] for key in ("left", "right"))
    inputs, _ = materialize_prediction_dataset(case["id"], native["dataset"], native["recipe"])
    arrays = prediction_fit_arrays(inputs)
    fingerprints = prediction_fit_fingerprints(arrays)
    weights, proof = _sample_weight(native, reference)
    if proof:
        fingerprints["sample_weight"] = proof["weight_refit_replay"]["sample_weight_sha256"]
    if cpp["runtime"]["effective_input_sha256"] != fingerprints:
        raise ValueError(f"{method}/{case['id']}: compute variants would receive a different fixture")

    train, target, test = (arrays[key] for key in ("x_train", "y_train", "x_eval"))
    learner = cpp["recipe"]["pipeline"][0]
    declared = learner["params"]
    params = {name: value for name, value in declared.items() if name not in {"blocks", "feature_groups"}}
    fit_inputs = {argument: np.asarray(declared[name])
                  for name, argument in (("blocks", "block_sizes"), ("feature_groups", "feature_groups"))
                  if name in declared}
    if native["recipe"].get("target_domain"):
        fit_inputs["target_domain"] = np.asarray(native["dataset"]["target_domain"]["x"], dtype=np.float64)
    sample_ids = native["dataset"]["evaluate"]["sample_ids"]
    runs, edges = [], []
    for build, info in pending.items():
        provenance = info["metadata"]
        def predict(env, stderr=None):
            return probe_transform(info["probe"], info["library_path"], revision, provenance["library_version"],
                                   method, params, train, test, target, None, False, env=env,
                                   threads=provenance["effective_threads"], role="predict",
                                   sample_weights=weights, stderr=stderr, **fit_inputs)[0]

        prediction = predict(info["env"])
        if build == CUDA_PRESET:
            emitted = []
            native = predict(info["audit_env"], emitted)
            match = re.search(r"^N4M_SDK_BACKEND cublas (\S+) (.+)$", emitted[0], re.MULTILINE)
            if not (match and match[1] in CUDA_KERNELS and Path(match[2]).resolve() == info["provider"]
                    and np.array_equal(native, prediction)):
                raise ValueError(f"{method}/{case['id']}: the CUDA probe did not reproduce a witnessed dispatch")
            provenance = {**provenance, "kernel_witness": {
                "status": "observed", "symbol": match[1], "provider": info["provider"].name,
                "provider_sha256": info["provider_sha256"], "witness_sha256": info["witness_sha256"],
            }}
        run = _prediction_run(f"cli-cpp-{build}", "direct", "C++", learner, prediction,
                              {**provenance, "dataset_sha256": verified["dataset_sha256"],
                               "effective_input_sha256": fingerprints, "build_profile": build}, sample_ids)
        if proof:
            run.update(proof)
        runs.append(run)
        tolerance = CUDA_TOLERANCE if build == CUDA_PRESET else 1e-12
        comparison = recompute({"left": run["id"], "right": cpp["id"], "metric": "max_abs", "tolerance": tolerance},
                               {run["id"]: run, cpp["id"]: cpp})
        edges.append({**comparison, "comparison_kind": VARIANT, "dataset_sha256": verified["dataset_sha256"]})
    return runs, edges


def _cuda_build(args):
    info = identify_build(args.build_root, CUDA, CUDA_PRESET, args.revision, device=args.cuda_device)
    dependencies = subprocess.check_output(["ldd", info["library_path"]], env=info["env"], text=True, timeout=30)
    match = re.search(r"^\s*libcublas\.so\S* => (\S+) \(0x[0-9a-f]+\)$", dependencies, re.MULTILINE)
    if not match:
        raise ValueError("the CUDA build does not link cuBLAS")
    provider = Path(match[1]).resolve(strict=True)
    witness = args.cuda_witness.resolve(strict=True)

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    return {**info, "audit_env": {**info["env"], "LD_PRELOAD": str(witness), "N4M_WITNESS_CUDA": str(provider)},
            "provider": provider, "provider_sha256": digest(provider), "witness_sha256": digest(witness)}


def campaign(args):
    index = json.loads((args.preview / "index.json").read_bytes())
    host = {**execution_host(), "threads_per_cell": 1, "concurrent_cells": 1} if args.measure_timing else None
    builds = ({CUDA_PRESET: _cuda_build(args)} if args.cuda_device else
              {name: identify_build(args.build_root, key, name, args.revision) for key, name in BUILDS.items()})
    jobs = []
    for method, entry in index.items():
        if args.method and method not in args.method:
            continue
        for case in entry["cases"]:
            if case.get("kind") == "prediction" and case.get("language") == "Python" and case.get("matchedReceipt"):
                if args.cuda_device and not any("cuda-on" in Path(link["path"]).name for link in case.get("variantArchives", ())):
                    continue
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
        if not args.variants_only and any(edge.get("comparison_kind") == DIRECT for edge in raw["comparisons"]):
            return "standalone reference comparisons already present"
        directory = args.preview / method
        hosts = tuple((directory, host) for host in receipt["hosts"])
        replays = tuple(receipt["replays"])
        try:
            checked = verify_matched_case(directory, method, raw, args.core_sdk, args.node, hosts, replays)
            measured = (_measure_additional_builds(method, checked, builds, args.revision) if args.variants_only
                        else _measure(method, checked, builds, args.revision, host))
            if isinstance(measured, str):
                return measured
            runs, edges = measured
            raw = {**raw, "runs": [*raw["runs"], *runs], "comparisons": [*raw["comparisons"], *edges]}
            checked = verify_matched_case(directory, method, raw, args.core_sdk, args.node, hosts, replays)
            _, updated = matched_pair(checked, method, case["id"], receipt["hardware"])
        except Exception as error:  # noqa: BLE001 - one refused case is reported with its reason, never hides the others
            return f"{type(error).__name__}: {error}"[:300]
        return relative, {**receipt, "case": raw}, updated["directControls"], edges

    methods = set()
    counts = Counter()
    omissions = {}
    with TemporaryDirectory(dir=args.out.parent) as work, threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.workers) as pool:
        stage = Path(work) / "preview"
        link = os.link if args.preview.stat().st_dev == Path(work).stat().st_dev else shutil.copy2
        outcomes = list(pool.map(measure, jobs))
        if args.slice:
            # Only the methods that gained a measurement: every file of their case directories, unchanged, plus the new receipts.
            stage.mkdir()
            for method in sorted({method for (method, _), outcome in zip(jobs, outcomes, strict=True)
                                  if not isinstance(outcome, str)}):
                shutil.copytree(args.preview / method, stage / method, copy_function=link)
        else:
            shutil.copytree(args.preview, stage, copy_function=link)
        for (method, case), outcome in zip(jobs, outcomes, strict=True):
            if isinstance(outcome, str):
                omissions.setdefault(outcome, []).append(f"{method}/{case['id']}")
                continue
            relative, receipt, controls, comparisons = outcome
            temp = stage / relative.with_suffix(".tmp")
            write_json(temp, receipt)
            temp.replace(stage / relative)
            case["directControls"] = controls
            methods.add(method)
            counts.update(edge["status"] for edge in comparisons)
        temporary_index = stage / "index.tmp"
        write_json(temporary_index, {method: index[method] for method in sorted(methods)} if args.slice else index)
        temporary_index.replace(stage / "index.json")
        if methods:
            stage.rename(args.out)
    print(json.dumps({"methods": sorted(methods), "comparisons": dict(counts), "omissions": omissions}, indent=2))
    return 1 if counts["fail"] or not methods else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "out", "build-root", "core-sdk"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--variants-only", action="store_true",
                        help="Measure the missing standalone CPU builds on already qualified direct fixtures")
    parser.add_argument("--cuda-device", help="Run the CUDA build on fixtures with CUDA evidence in n4a")
    parser.add_argument("--cuda-witness", type=Path, help="The compiled cuBLAS audit library")
    parser.add_argument("--measure-timing", action="store_true", help="Measure three single-thread runs after warm-up, one case at a time")
    parser.add_argument("--slice", action="store_true",
                        help="write only the methods that gained a direct measurement (their complete case directories "
                             "and index entries) instead of a complete copy of the preview")
    args = parser.parse_args()
    if args.measure_timing:
        args.workers = 1
    if args.cuda_device and (not args.variants_only or not args.cuda_witness):
        parser.error("--cuda-device requires --variants-only and --cuda-witness")
    args.out, args.preview = args.out.resolve(), args.preview.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview):
        parser.error("--out must be a new directory outside the matched preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
