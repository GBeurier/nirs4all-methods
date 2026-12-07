# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Repeat third-party prediction calls on the shared fixtures, outside the SDK."""

import argparse
import json
import os
import platform
import subprocess
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.cross_binding import standalone_prediction_evidence as direct
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_route_evidence import recompute
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.reference_identity_proof import read_sealed
from benchmarks.cross_binding.run_shared_spectral_bindings import _prediction_operand

FIELD = "standaloneLibrariesReceipt"
SCHEMA = "nirs4all-methods.standalone-prediction-libraries.v1"
R_DRIVER = Path(__file__).with_name("run_pipeline_qualification.R")
ADAPTED_REFERENCES = {
    "models.pls.kernel": "kernlab_pls_reference.KernelPLS",
    "models.multiblock.mb_pls": "numpy_reference.EqualBlockMBPLS",
}


def _baseline(root, method, case, revision):
    owner, identity, portable, _, inputs = _prediction_operand(root, method, case, revision)
    if direct.FIELD in case:
        receipt = json.loads((root / case[direct.FIELD]).read_bytes())
        reference = receipt.get("reference")
    else:
        raw = json.loads((root / case["matchedReceipt"]).read_bytes())["case"]
        edge = next(row for row in raw["comparisons"] if row["comparison_kind"] == "direct_vs_live_reference")
        reference = next(run for run in raw["runs"] if run["id"] == edge["right"])
    return owner, identity, inputs, reference["outputs"][0] if reference else portable


def _matches(archive, observation):
    [saved] = archive["result"]["outputs"]
    actual, expected = (np.asarray(row["values"], dtype=np.float64) for row in (observation, saved))
    if (observation["sample_ids"] != saved["sample_ids"] or actual.shape != expected.shape
            or not np.allclose(actual, expected, rtol=1e-12, atol=1e-12)):
        raise ValueError(f"{archive['run']['scenario']}: the standalone callable does not reproduce its SDK output")


def _r(archive, arrays, rscript, work):
    source = archive["run"]
    request, dataset = (work / name for name in ("plan.json", "dataset.json"))
    write_json(request, [{"id": "standalone-library", "role": "third_party", "recipe": archive["recipe"]}])
    data = archive["dataset"]
    # The SDK stores calibration targets as binary32. Use the same verified
    # effective operands, retaining the archived row IDs and feature names.
    write_json(dataset, {
        **data,
        "fit": {**data["fit"], "x": arrays["x_train"].tolist(), "y": arrays["y_train"].tolist()},
        "evaluate": {**data["evaluate"], "x": arrays["x_eval"].tolist()},
    })
    env = {key: value for key, value in os.environ.items()
           if key not in {"LD_PRELOAD", "N4M_QUALIFICATION_R_NATIVE_LIBRARY", "N4M_QUALIFICATION_R_SDK_SOURCE"}}
    env["N4M_QUALIFICATION_R_TIMING_REPEATS"] = "3"
    completed = subprocess.run([rscript, "--vanilla", R_DRIVER, request, dataset,
                                source["method"], source["scenario"], "--direct-only"],
                               env=env, text=True, capture_output=True, timeout=120, check=False)
    if completed.returncode:
        raise ValueError(completed.stderr.strip())
    report = json.loads(completed.stdout)
    [case] = report["cases"]
    [run] = case["runs"]
    saved = source["runtime"]
    keys = ("language_version", "library", "library_version", "input_raw_f64le_sha256")
    if (report["method_id"] != source["method"] or case["id"] != source["scenario"]
            or run["mode"] != "out-n4a" or run["recipe"] != archive["recipe"]):
        raise ValueError(f"{source['scenario']}: the direct R recipe differs from its pipeline")
    changed = [key for key in keys if run["runtime"].get(key) != saved.get(key)]
    if changed:
        raise ValueError(f"{source['scenario']}: the direct R inputs or runtime differ ({', '.join(changed)})")
    [fresh] = run["outputs"]
    return fresh, median(run["runtime"]["timing_samples_ms"])


def _python(archive, arrays):
    from benchmarks.cross_binding.prediction_library_evidence import (
        IKPLS_SYMBOL,
        MBPLS_SYMBOL,
        R_SLOT_DEPENDENCIES,
        SKLEARN_ENSEMBLES,
        TENSORLY_HOLDOUT,
        library_profile,
    )
    from benchmarks.cross_binding.run_prediction_qualification import (
        mbpls_scikit_learn_compat,
        r_latent_runtime,
        sdk_model,
    )

    source = archive["run"]
    node = archive["recipe"]["pipeline"][-1]
    symbol = node["operator"]
    _, package, _, *_ = library_profile(source["method"], symbol)
    seen = source["runtime"]
    if (platform.python_version() != seen["python"] or version("numpy") != seen["numpy"]
            or version("scikit-learn") != seen["scikit_learn"]):
        raise ValueError("the standalone Python environment differs from the SDK archive")
    if symbol in {IKPLS_SYMBOL, MBPLS_SYMBOL, TENSORLY_HOLDOUT, *SKLEARN_ENSEMBLES}:
        if symbol not in SKLEARN_ENSEMBLES and version(package) != seen[package]:
            raise ValueError(f"{package}: installed version differs from the SDK archive")
        if symbol == MBPLS_SYMBOL and mbpls_scikit_learn_compat() != seen["mbpls_scikit_learn"]:
            raise ValueError("MBPLS uses a different scikit-learn compatibility profile")
    else:
        versions = r_latent_runtime({package, *R_SLOT_DEPENDENCIES.get(symbol, ())})
        if any(seen["r_latent_reference"][name] != value for name, value in versions.items()):
            raise ValueError(f"{package}: installed R runtime differs from the SDK archive")
    fit, y, test = (arrays[key] for key in ("x_train", "y_train", "x_eval"))
    start = perf_counter()
    observed = sdk_model(node).fit(fit, y).predict(test)
    milliseconds = (perf_counter() - start) * 1000
    result = np.asarray(observed, dtype=np.float64).reshape(len(test), -1)
    return {"name": "prediction", "sample_ids": archive["dataset"]["evaluate"]["sample_ids"],
            "values": result.tolist()}, milliseconds


def _check(output, baseline, declaration):
    from benchmarks.cross_binding.prediction_library_evidence import REFERENCE_TOLERANCE

    # R's single-response records are vectors. Compare every route as sample-by-response.
    def run(row):
        x = np.asarray(row["values"])
        return {"outputs": [{**row, "values": x.reshape(len(x), -1).tolist()}]}

    delta = declaration["referenceDelta"]
    if delta["metric"] != "Relative RMSE":
        raise ValueError(f"unrecognized third-party prediction metric {delta['metric']!r}")
    rule = {"left": "library", "right": "baseline", "metric": "rmse_rel",
            "tolerance": delta.get("tolerance", REFERENCE_TOLERANCE)}
    return recompute(rule, {"library": run(output), "baseline": run(baseline)})


def adapted_declaration(method, archive, declaration):
    """Keep archived analytical or adapted comparators visible beside the portable reference."""
    node = archive["recipe"]["pipeline"][-1]
    if node["operator"] != ADAPTED_REFERENCES.get(method):
        raise ValueError(f"{method}: the archive is not the declared adapted comparison")
    runtime = archive["run"]["runtime"]
    row = {**declaration, "canonicalEligible": False,
           "referenceDelta": {"metric": "Relative RMSE"}}
    if method == "models.pls.kernel":
        versions = runtime["r_kernel_reference"]
        row.update(name="kernlab", language="R", symbol="kernlab::kernelMatrix + pls::plsr",
                   version=versions["kernlab"], implementationScope="adapted-primitive")
    else:
        row.update(name="NumPy", language="Python", symbol="EqualBlockMBPLS",
                   version=runtime["numpy"])
    return row


def _adapted(archive, arrays, method):
    from benchmarks.cross_binding.run_prediction_qualification import (
        r_kernel_runtime,
        sdk_model,
    )

    runtime = archive["run"]["runtime"]
    if (runtime["python"] != platform.python_version() or runtime["numpy"] != version("numpy")
            or runtime["scikit_learn"] != version("scikit-learn")):
        raise ValueError("the standalone Python caller differs from the archived environment")
    if method == "models.pls.kernel" and r_kernel_runtime() != runtime["r_kernel_reference"]:
        raise ValueError("the R KernelPLS primitives differ from the archived versions")
    node = archive["recipe"]["pipeline"][-1]
    if node["operator"] != ADAPTED_REFERENCES[method]:
        raise ValueError("the standalone adapted comparison names another operation")
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        start = perf_counter()
        observed = sdk_model(node).fit(arrays["x_train"], arrays["y_train"]).predict(arrays["x_eval"])
        milliseconds = (perf_counter() - start) * 1000
    result = np.asarray(observed, dtype=np.float64).reshape(len(arrays["x_eval"]), -1)
    return {"name": "prediction", "sample_ids": archive["dataset"]["evaluate"]["sample_ids"],
            "values": result.tolist()}, milliseconds


def project(root, method, case, scenario, revision):
    path = (root / case[FIELD]).resolve()
    if path != root / method / case["id"] / "standalone-libraries.json":
        raise ValueError("invalid standalone library receipt path")
    receipt = json.loads(path.read_bytes())
    _, identity, _, baseline = _baseline(root, method, case, revision)
    if receipt["schema"] != SCHEMA or receipt["identity"] != identity:
        raise ValueError("standalone third parties name a different experiment")
    declarations = dict(zip((link["path"] for link in case.get("libraryArchives", ())),
                            scenario.get("libraries", ()), strict=True))
    projected = []
    for path, row in receipt["libraries"].items():
        archive = read_sealed(root / path)
        if path == case["reference"] and method in ADAPTED_REFERENCES:
            declaration = adapted_declaration(method, archive, scenario["reference"])
        else:
            declaration = declarations[path]
        if row["archiveSha256"] != archive["sha256"] or archive["dataset_sha256"] != identity["datasetSha256"]:
            raise ValueError("standalone third party names another SDK archive or fixture")
        _matches(archive, row["output"])
        check = _check(row["output"], baseline, declaration)
        warning = check["status"] == "fail" and declaration.get("externalWarning") and declaration.get("note")
        projected.append({**declaration, "status": "measured", "milliseconds": row["milliseconds"],
                          "referenceCheck": "informational" if warning else check["status"],
                          "referenceDelta": {"metric": "Relative RMSE", "value": check["value"],
                                             "tolerance": check["tolerance"]}})
    return projected


def run(args):
    from benchmarks.cross_binding.run_prediction_qualification import (
        materialize_prediction_dataset,
        prediction_fit_arrays,
        prediction_fit_fingerprints,
    )

    root = args.preview.resolve(strict=True)
    out = args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError("--out must be outside the measured preview")
    out.mkdir()
    index = json.loads((root / "index.json").read_bytes())
    summary, refused, cache = Counter(), [], {}
    with TemporaryDirectory(dir=out) as directory:
        work = Path(directory)
        for method, entry in index.items():
            if args.method and method not in args.method:
                continue
            scenarios = {item["id"]: item for item in entry["scenarios"]}
            for case in entry["cases"]:
                if (case.get("kind") not in {None, "prediction"}
                        or not (direct.FIELD in case or "matchedReceipt" in case)):
                    continue
                scenario = scenarios[case["id"]]
                if args.adapted_references:
                    if method not in ADAPTED_REFERENCES or direct.FIELD not in case:
                        continue
                    archive = read_sealed(root / case["reference"])
                    if archive["recipe"]["pipeline"][-1]["operator"] != ADAPTED_REFERENCES[method]:
                        continue
                    requested = [({"path": case["reference"]}, adapted_declaration(method, archive, scenario["reference"]))]
                else:
                    requested = list(zip(case.get("libraryArchives", ()), scenario.get("libraries", ()), strict=True))
                if not requested:
                    continue
                try:
                    owner, identity, inputs, baseline = _baseline(root, method, case, args.revision)
                except (KeyError, StopIteration, ValueError) as error:
                    refused.append({"method": method, "case": case["id"],
                                    "reason": str(error) or "the matched receipt has no standalone prediction"})
                    continue
                arrays, rows = None, {}
                for link, declaration in requested:
                    archive = read_sealed(root / link["path"])
                    language = archive["recipe"]["language"]
                    if language != args.language:
                        continue
                    try:
                        if archive["dataset_sha256"] != identity["datasetSha256"]:
                            raise ValueError("the SDK library uses a different fixture")
                        if arrays is None:
                            data, _ = materialize_prediction_dataset(case["id"], owner["dataset"], owner["recipe"])
                            candidate = prediction_fit_arrays(data)
                            if prediction_fit_fingerprints(candidate) != inputs:
                                raise ValueError("the standalone library would use different fit inputs")
                            arrays = candidate
                        runtime = archive["run"]["runtime"]
                        pins = {field: runtime.get(field) for field in
                                ("python", "numpy", "scikit_learn", "scipy", "r_latent_reference", "ikpls", "mbpls",
                                 "mbpls_scikit_learn", "tensorly", "language_version", "library_version")}
                        key = (method, archive["dataset_sha256"],
                               json.dumps(archive["recipe"], sort_keys=True), json.dumps(pins, sort_keys=True))
                        if key not in cache:
                            if args.adapted_references:
                                cache[key] = _adapted(archive, arrays, method)
                            else:
                                cache[key] = (_r(archive, arrays, args.rscript, work) if language == "R"
                                              else _python(archive, arrays))
                        output, elapsed = cache[key]
                        _matches(archive, output)
                        check = _check(output, baseline, declaration)
                        rows[link["path"]] = {"archiveSha256": archive["sha256"], "output": output,
                                              "comparison": check, "milliseconds": elapsed}
                        summary[check["status"]] += 1
                    except (KeyError, OSError, RuntimeError, subprocess.SubprocessError, TypeError, ValueError) as error:
                        refused.append({"method": method, "case": case["id"], "archive": link["path"], "reason": str(error)})
                if rows:
                    folder = out / method / case["id"]
                    folder.mkdir(parents=True)
                    write_json(folder / "standalone-libraries.json", {"schema": SCHEMA, "identity": identity,
                                "host": {**execution_host(), "threads_per_cell": 1}, "libraries": rows})
    write_json(out / "summary.json", {"checks": summary, "executions": len(cache), "refused": refused})
    print(json.dumps({"checks": summary, "executions": len(cache), "refused": len(refused)}))
    return int(bool(refused) or not summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--language", choices=("Python", "R"), required=True)
    parser.add_argument("--method", action="append", help="Repeat the selected method only")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--adapted-references", action="store_true", help="Run the archived adapted policies as third parties")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
