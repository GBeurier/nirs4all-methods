# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reapply verified numerical CLI calls with the compute builds of their shared SDK fixtures."""

import argparse
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import spectral_direct_evidence as spectra
from benchmarks.cross_binding import standalone_prediction_evidence as prediction
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_MULTIBLOCK_OPERATOR,
    MIXED_CALIBRATION,
    write_json,
)
from benchmarks.cross_binding.reference_identity_proof import read_sealed

FIELD = "standaloneBuildReceipt"
SCHEMA = "nirs4all-methods.standalone-build.v1"
CPU_BUILDS = {"blas-on": "native_blas", "omp-on": "native_openmp", "blas-omp": "native_blas_openmp"}
CUDA = "cuda-on"
LABELS = {"blas-on": "BLAS", "omp-on": "OpenMP", "blas-omp": "BLAS + OpenMP", CUDA: "CUDA"}


def _evidence(root, method, case, revision):
    if spectra.FIELD in case:
        receipt = json.loads((root / case[spectra.FIELD]).read_bytes())
        if receipt["schema"] == spectra.PORTABLE_SCHEMA:
            owner, identity = spectra.portable_operand(root, method, case, revision)
            spectra.portable_result(case, owner, identity, receipt)
        else:
            owner, reference, identity = spectra.operands(root, method, case, revision)
            spectra.check(case, owner, reference, identity, receipt)
        return "spectra", owner, identity, [receipt["cpp"]]
    if prediction.FIELD in case and case.get("kind") in {None, "prediction"}:
        receipt = json.loads((root / case[prediction.FIELD]).read_bytes())
        owner, _, identity = prediction.operands(root, method, case, revision)
        prediction.verify(root, method, case, revision, receipt)
        return "prediction", owner, identity, receipt["direct"]["outputs"]
    if prediction.FIELD in case and case.get("kind") == "stack":
        receipt = json.loads((root / case[prediction.FIELD]).read_bytes())
        owner, _, identity = prediction.operands(root, method, case, revision)
        prediction.verify(root, method, case, revision, receipt)
        return "stack", owner, identity, receipt["direct"]["outputs"]
    raise ValueError(f"{method}/{case['id']}: the portable CLI route has another output contract")


def _variants(root, case, builds=CPU_BUILDS):
    """Use only the build rows that the same SDK case exposes."""
    for link in case.get("variantArchives", ()):
        name = Path(link["path"]).stem
        preset = next((build for build in builds if name.endswith(f"-{build}")), None)
        if preset:
            record = read_sealed(root / link["path"])
            runtime = record["run"]["runtime"]
            library = runtime.get("native_library_sha256") or runtime.get("methods_library_sha256")
            yield preset, record["dataset_sha256"], library


def _run_spectra(method, owner, layout, build, revision):
    from n4m.roles import method_class

    from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

    nodes = owner["recipe"]["pipeline"]
    if layout.get("partition") == MIXED_CALIBRATION:
        from benchmarks.cross_binding.sdk_mixture_route import standalone_mixture

        worker = _role_worker(method, owner, build)
        return standalone_mixture(owner["run"]["scenario"], owner["dataset"], method, nodes[1]["params"], worker)
    if nodes[0]["operator"] == CPP_MULTIBLOCK_OPERATOR:
        raise ValueError("the typed observer uses the standalone role runner")
    if spectra._typed_route(method, owner["recipe"]):
        batch = spectra._typed_batch(method, owner)
        values, axis, _ = spectra._typed_native(method, owner, batch, build, revision)
        return spectra._typed_output(owner, values, axis)
    if len(nodes) == 3:
        fit, params, coordinates = spectra._calibration_augmentation(owner)
        query, target = fit, None
        axis = np.asarray(coordinates) if method_class(method).input_requirements()["axis"] != "none" else None
    else:
        fit, query, target = spectra._batch(owner["run"]["runtime"], owner["dataset"])
        params, axis = nodes[0]["params"], None
    env = build["env"]
    metadata = build["metadata"]
    args = (build["probe"], build["library_path"], revision, metadata["library_version"], method, params, fit)
    options = {"env": env, "threads": metadata["effective_threads"]}
    values, _ = probe_transform(*args, query, target, axis, False, **options)
    if nodes[-1].get("params", {}).get("output") == "component_scores":
        calibration, _ = probe_transform(*args, fit, target, axis, False, **options)
        values *= spectra._component_signs(calibration)
    return spectra._typed_output(owner, values, None)


def _role_worker(method, owner, build):
    executable = build["probe"].with_name("n4m_standalone_role_runner")
    return prediction._role_worker(method, build, owner["run"]["runtime"], executable, archived_worker=False)


def _run_prediction(method, owner, build, revision, stderr=None):
    from benchmarks.cross_binding.run_prediction_qualification import (
        materialize_prediction_dataset,
        prediction_fit_arrays,
        prediction_fit_fingerprints,
    )
    from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

    learner = owner["recipe"]["pipeline"][-1]
    if owner["recipe"].get("fit_influence"):
        raise ValueError("the prediction requires its observed fit weights")
    data, _ = materialize_prediction_dataset(owner["run"]["scenario"], owner["dataset"], owner["recipe"])
    arrays = prediction_fit_arrays(data)
    if prediction_fit_fingerprints(arrays) != owner["run"]["runtime"]["effective_input_sha256"]:
        raise ValueError("variant would receive different estimator inputs")
    declared = learner["params"]
    params = {name: value for name, value in declared.items() if name not in {"blocks", "feature_groups"}}
    fit_args = {arg: np.asarray(declared[name])
                for name, arg in (("blocks", "block_sizes"), ("feature_groups", "feature_groups")) if name in declared}
    if owner["recipe"].get("target_domain"):
        fit_args["target_domain"] = np.asarray(owner["dataset"]["target_domain"]["x"], dtype=np.float64)
    fit, query, target = (arrays[key] for key in ("x_train", "x_eval", "y_train"))
    meta = build["metadata"]
    if "dag_recipe" in learner:
        runtime = {**owner["run"]["runtime"], "native_library_sha256": meta["library_sha256"]}
        env = {**build["env"], "LD_LIBRARY_PATH": os.pathsep.join(
            filter(None, (str(build["library_path"].parent), build["env"].get("LD_LIBRARY_PATH"))))}
        output, _ = prediction._staged_aom(learner, runtime, fit, target, query, build["staged_aom_runner"], env)
    elif learner.get("sdk_adapter") == "CppRidgeStackComponents":
        output = prediction._ridge_stack(params, fit, target, query, _role_worker(method, owner, build))
    elif not learner.get("sdk_adapter"):
        output, _ = probe_transform(build["probe"], build["library_path"], revision, meta["library_version"],
                                    method, params, fit, query, target, None, False, env=build["env"],
                                    threads=meta["effective_threads"], role="predict", stderr=stderr, **fit_args)
    else:
        raise ValueError("the prediction requires a specialized solver invocation")
    output = output.reshape(len(query), -1)
    return {"name": "prediction", "sample_ids": owner["dataset"]["evaluate"]["sample_ids"], "values": output.tolist()}


def _delta(kind, portable, other):
    from benchmarks.cross_binding.qualify_spectral_variants import ATOL, RTOL

    if any(portable.get(key) != other.get(key) for key in ("name", "sample_ids", "axis", "axis_unit")):
        raise ValueError("the variant changed output axes or sample identities")
    a, b = (np.asarray(output["values"], dtype=np.float64) for output in (portable, other))
    if a.shape != b.shape or not np.isfinite(b).all():
        raise ValueError("the variant changed output shape or returned nonfinite data")
    if kind == "retention":
        if not np.isin(b, [0, 1]).all():
            raise ValueError("the binding keep mask must contain binary memberships")
        differences = int(np.count_nonzero(a != b))
        return {"check": "fail" if differences else "pass", "delta": differences}
    absolute = float(np.max(np.abs(a - b), initial=0))
    same = np.array_equal(a, b) if kind == "selection" else np.allclose(
        b, a, rtol=RTOL if kind == "spectra" else 0, atol=ATOL)
    if "raw_fitted_axis" in portable:
        same = same and np.allclose(other["raw_fitted_axis"], portable["raw_fitted_axis"],
                                    atol=0, rtol=spectra.FITTED_AXIS_RTOL)
    if portable.get("partition") == MIXED_CALIBRATION:
        if portable["parent_ids"] != other["parent_ids"]:
            raise ValueError("the variant changed ordered mixture parents")
        for field in ("y", "parent_weights"):
            expected, actual = np.asarray(portable[field]), np.asarray(other[field])
            absolute = max(absolute, float(np.max(np.abs(expected - actual), initial=0)))
            same = same and np.allclose(actual, expected, rtol=RTOL, atol=ATOL)
    return {"check": "pass" if same else "fail", "delta": absolute}


def _compare_outputs(kind, portable, other):
    comparisons = [_delta(kind, baseline, output) for baseline, output in zip(portable, other, strict=True)]
    return {"check": "pass" if all(item["check"] == "pass" for item in comparisons) else "fail",
            "delta": max(item["delta"] for item in comparisons)}


def measure(root, method, case, builds, revision):
    kind, owner, identity, portable = _evidence(root, method, case, revision)
    rows = []
    for preset, digest, library in _variants(root, case, builds):
        build = builds[preset]
        meta = build["metadata"]
        if digest != identity["datasetSha256"] or library != meta["library_sha256"]:
            raise ValueError(f"{preset}: build or dataset differs from the SDK variant")
        if kind == "stack":
            runner = build["probe"].with_name("n4m_standalone_role_runner")
            observed = prediction._observe_stack(method, case, owner, identity, build, runner)["direct"]["outputs"]
        elif kind == "spectra":
            observed = [_run_spectra(method, owner, portable[0], build, revision)]
        else:
            observed = [_run_prediction(method, owner, build, revision)]
        if preset == CUDA:
            from benchmarks.cross_binding.run_matched_prediction_cli import CUDA_KERNELS

            if kind != "prediction":
                raise ValueError("the standalone CUDA observer requires a fit/predict scope")
            emitted = []
            audited = _run_prediction(method, owner, {**build, "env": build["audit_env"]}, revision, emitted)
            match = re.search(r"^N4M_SDK_BACKEND cublas (\S+) (.+)$", "\n".join(emitted), re.MULTILINE)
            if not (match and match[1] in CUDA_KERNELS and Path(match[2]).resolve() == build["provider"]
                    and audited == observed[0]):
                raise ValueError("the CUDA probe did not reproduce a witnessed dispatch")
            meta = {**meta, "kernel_witness": {"status": "observed", "symbol": match[1],
                    "provider": build["provider"].name, "provider_sha256": build["provider_sha256"],
                    "witness_sha256": build["witness_sha256"]}}
        rows.append({"build": preset, "runtime": meta, "outputs": observed, **_compare_outputs(kind, portable, observed)})
    return {"schema": SCHEMA, "identity": identity, "builds": rows}


def project(root, method, case, revision):
    """Verify every CLI variant against the portable CLI operand and the corresponding SDK scope."""
    path = (root / case[FIELD]).resolve()
    if path != root / method / case["id"] / "standalone-build.json":
        raise ValueError("invalid standalone build receipt path")
    receipt = json.loads(path.read_bytes())
    kind, _, identity, portable = _evidence(root, method, case, revision)
    if receipt["schema"] != SCHEMA or receipt["identity"] != identity:
        raise ValueError("standalone build receipt names another experiment")
    by_build = {row["build"]: row for row in receipt["builds"]}
    presets = LABELS if CUDA in by_build else CPU_BUILDS
    expected = {build: (dataset, library) for build, dataset, library in _variants(root, case, presets)}
    if expected.keys() != by_build.keys() or len(by_build) != len(receipt["builds"]):
        raise ValueError("standalone build receipt omits or repeats an SDK build")
    rows = []
    for build, raw in by_build.items():
        runtime = raw["runtime"]
        if ((runtime["build_preset"], runtime["library_revision"]) != (build, revision)
                or expected[build] != (identity["datasetSha256"], runtime["library_sha256"])
                or _compare_outputs(kind, portable, raw["outputs"] if "outputs" in raw else [raw["output"]])
                != {key: raw[key] for key in ("check", "delta")}):
            raise ValueError(f"{build}: build identity or portable comparison differs")
        if build == CUDA:
            witness = runtime.get("kernel_witness") or {}
            if (witness.get("status") != "observed" or not str(witness.get("symbol")).startswith(("cublas", "cusolver"))
                    or any(not re.fullmatch(r"[a-f0-9]{64}", str(witness.get(key)))
                           for key in ("provider_sha256", "witness_sha256"))):
                raise ValueError("CUDA requires a witnessed dispatch")
        rows.append({"name": LABELS[build], "language": "C++", "symbol": runtime["symbol"],
                     "version": runtime["library_version"], "implementationType": "build", "buildProfile": build,
                     "status": "measured", "nativeCheck": raw["check"],
                     "nativeDelta": {"metric": "Maximum absolute difference", "value": raw["delta"]}})
    return rows


def main():
    from benchmarks.cross_binding.qualify_spectral_variants import identify_build

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "build-root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--method", action="append", help="Limit the replay to selected method IDs")
    parser.add_argument("--staged-aom-runner", type=Path, help="Standalone C++ launcher for staged AOM recipes")
    parser.add_argument("--cuda-device", help="CUDA device number or UUID for witnessed SDK variants")
    parser.add_argument("--cuda-witness", type=Path, help="Compiled cuBLAS audit library")
    args = parser.parse_args()
    if bool(args.cuda_device) != bool(args.cuda_witness):
        parser.error("--cuda-device and --cuda-witness must be used together")
    root = args.preview.resolve(strict=True)
    output = args.out.resolve()
    if output.is_relative_to(root):
        parser.error("--out must be outside the measured preview")
    output.mkdir()
    builds = {preset: identify_build(args.build_root, key, preset, args.revision) for preset, key in CPU_BUILDS.items()}
    if args.cuda_device:
        from benchmarks.cross_binding.run_matched_prediction_cli import _cuda_build

        builds[CUDA] = _cuda_build(args)
    for build in builds.values():
        build["staged_aom_runner"] = args.staged_aom_runner
    index = json.loads((root / "index.json").read_bytes())
    summary, refused = Counter(), []
    for method, entry in index.items():
        if args.method and method not in args.method:
            continue
        for case in entry["cases"]:
            if not (spectra.FIELD in case or prediction.FIELD in case):
                continue
            if not any(Path(link["path"]).stem.endswith(tuple(f"-{preset}" for preset in builds))
                       for link in case.get("variantArchives", ())):
                continue
            try:
                receipt = measure(root, method, case, builds, args.revision)
            except (ImportError, KeyError, OSError, RuntimeError, subprocess.SubprocessError, TypeError, ValueError) as error:
                refused.append({"method": method, "case": case["id"], "reason": str(error)})
                continue
            folder = output / method / case["id"]
            folder.mkdir(parents=True)
            write_json(folder / "standalone-build.json", receipt)
            summary.update(row["check"] for row in receipt["builds"])
    print(json.dumps({"checks": summary, "refused": refused}, indent=2))
    return int(bool(refused) or summary["fail"] or not summary["pass"])


if __name__ == "__main__":
    raise SystemExit(main())
