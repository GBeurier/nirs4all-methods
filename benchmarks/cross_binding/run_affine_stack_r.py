# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run and cold-replay the archived affine stack prediction recipes in the R SDK."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.affine_stack_host_evidence import (
    METHOD,
    R_PROFILE,
    archived_dataset,
    archived_parameters,
    input_fingerprints,
    verify_r_affine_host,
)
from benchmarks.cross_binding.collect_portable_aom import (
    native_identity,
    observed_linkage,
)
from benchmarks.cross_binding.host_diagnostic_charts import read_json
from benchmarks.cross_binding.matched_route_evidence import recompute
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)

DRIVER = Path(__file__).with_name("qualification_drivers") / "r_sdk_affine_stack.R"
RUN = "r-sdk-affine-stack"


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_r(rscript, library, output, phase, jobs):
    """Use the R SDK and confirm the loaded C++ owner before trusting the controller output."""
    request, log, report = (output / f"{phase}-{suffix}" for suffix in ("inputs.json", "loader.log", "results.json"))
    write_json(request, jobs)
    env = {**os.environ, "LD_PRELOAD": str(library), "LD_DEBUG": "libs",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with log.open("w") as stderr, report.open("w") as stdout:
        subprocess.run([rscript, "--vanilla", str(DRIVER), str(request)], env=env, stdout=stdout, stderr=stderr, check=True)
    observed_linkage(log, {"libn4m.so.2": library})
    result = read_json(report)
    sdk = Path(result["sdk_path"])
    runtime = {name: result[name] for name in ("r_version", "n4m_version", "sdk_version")}
    runtime.update(hostModuleSha256=sha256_file(DRIVER), sdkPackageSha256=sha256_file(sdk / "R/nirs4all.rdb"),
                   bindingSharedSha256=sha256_file(Path(result["library"])))
    records = []
    for job, row in zip(jobs, result["cases"], strict=True):
        inputs = {"fit_ids": row["fit_ids"], "evaluate_ids": row["evaluate_ids"],
                  "raw_f64le_sha256": {name: hashlib.sha256(base64.b64decode(row[name], validate=True)).hexdigest()
                                        for name in ("fit_x", "fit_y", "evaluate_x")}}
        if row["id"] != job["id"] or inputs != input_fingerprints(job["dataset"]):
            raise ValueError(f"{job['id']}: the R SDK controller received different fit or held-out rows")
        values = np.frombuffer(base64.b64decode(row["predictions"], validate=True), dtype="<f8").reshape(-1, 1)
        if len(values) != len(inputs["evaluate_ids"]) or not np.isfinite(values).all():
            raise ValueError(f"{job['id']}: the R SDK returned invalid held-out predictions")
        records.append({"inputs": inputs, "output": {"name": "prediction", "sample_ids": inputs["evaluate_ids"],
                                                     "values": values.tolist()}})
    return runtime, records


def qualify(preview, core, node, rscript, library, out):
    items = read_json(preview / "index.json")[METHOD]["cases"]
    paths = [[preview / entry for entry in (item["native"], item["cppReference"]["archive"])] for item in items]
    records = iter(read_archives([path for pair in paths for path in pair], core, node))
    identity = native_identity(library)
    sources, jobs = [], []
    for item, (primary_path, _) in zip(items, paths, strict=True):
        primary, cpp = next(records), next(records)
        primary["dataset"] = archived_dataset(primary_path, primary["datasetSha256"])
        parameters = archived_parameters(primary, cpp)
        cpp_runtime = cpp["run"]["runtime"]
        if (identity["revision"], identity["version"], identity["sha256"]) != (
                cpp_runtime["methods_revision"], cpp_runtime["methods_version"], cpp_runtime["methods_library_sha256"]):
            raise ValueError(f"{item['id']}: requested R runtime differs from the native C++ archive")
        sources.append((primary, cpp, parameters["source_training_samples"]))
        jobs.append({"id": item["id"], "dataset": primary["dataset"], "params": primary["recipe"]["pipeline"][-1]["params"]})

    host, report = run_r(rscript, library, out, "initial", jobs)
    receipts = []
    for (item, (primary_path, _)), (primary, cpp, training_rows), result in zip(zip(items, paths, strict=True), sources,
                                                                               report, strict=True):
        identifier, prediction = item["id"], result["output"]
        runtime = {**host, "sdk": "nirs4all", "engine": "nirs4all-r-sdk", "entrypoint": "nirs4all_fit+nirs4all_predict",
                   "build_profile": "dev-release", "methods_revision": identity["revision"],
                   "methods_version": identity["version"], "native_library_sha256": identity["sha256"],
                   "cpp_archive_sha256": cpp["sha256"], "input_archive_sha256": primary["sha256"],
                   "dataset_sha256": primary["datasetSha256"], "source_training_samples": training_rows,
                   "inputs": result["inputs"], "cold_replay": True}
        source = primary["recipe"]
        step = {**source["pipeline"][-1], "operator": f"n4m:{METHOD}"}
        recipe = {**source, "profile": R_PROFILE, "language": "R", "engine": runtime["engine"],
                  "pipeline": [*source["pipeline"][:-1], step], "sdk_calls": ["nirs4all::nirs4all_fit", "nirs4all::nirs4all_predict"]}
        run = {"id": RUN, "mode": "in-n4a", "role": "binding", "recipe": recipe, "runtime": runtime, "outputs": [prediction]}
        left = primary_path.stem
        rule = {"left": left, "right": RUN, "metric": "max_abs", "tolerance": item["tolerance"]}
        edge = recompute(rule, {left: primary["result"], RUN: {"outputs": [prediction]}})
        receipts.append({"id": identifier, "inputs": primary["dataset"], "runs": [run],
                         "comparisons": [{**edge, "comparison_kind": "host_vs_same_build_pipeline",
                                          "left_archive_sha256": primary["sha256"]}]})

    with TemporaryDirectory(prefix="affine-r-", dir=out) as temp:
        directory = Path(temp) / METHOD
        collect({"method_id": METHOD, "cases": receipts}, "learner", directory, core, node)
        sealed = [directory / item["id"] / f"{RUN}.n4a" for item in items]
        recovered = read_archives(sealed, core, node)
        replay = [{"id": run["run"]["scenario"], "dataset": archived_dataset(path, run["datasetSha256"]),
                   "params": run["recipe"]["pipeline"][-1]["params"]} for path, run in zip(sealed, recovered, strict=True)]
        if run_r(rscript, library, out, "replay", replay) != (host, report):
            raise ValueError("An archived R SDK execution differs from its cold replay")
        checks = []
        for item, (primary, cpp, _), record in zip(items, sources, recovered, strict=True):
            delta = verify_r_affine_host(primary, cpp, record)
            if not 0 <= delta <= item["tolerance"]:
                raise ValueError(f"{item['id']}: R SDK predictions differ from C++ by {delta:.17g}")
            checks.append({"id": item["id"], "max_abs_vs_cpp": delta, "archiveSha256": record["sha256"], "coldReplayExact": True})
        destination = out / "comparison-receipts"
        destination.mkdir()
        directory.rename(destination / METHOD)
    write_json(out / "verification.json", checks)
    print(json.dumps(checks, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("preview", "core-sdk", "methods-library", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    qualify(args.preview, args.core_sdk, args.node, args.rscript, args.methods_library.resolve(), args.out)


if __name__ == "__main__":
    main()
