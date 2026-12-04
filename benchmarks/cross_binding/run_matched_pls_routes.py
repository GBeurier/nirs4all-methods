# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare standalone C++ and freshly executed Python SDK SIMPLS on one Core dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.qualification_scenarios import ANCHOR_SCENARIOS
from benchmarks.cross_binding.qualify_predict import BINDING_TOLERANCE, native_run
from benchmarks.cross_binding.run_prediction_qualification import (
    materialize_prediction_dataset,
    prediction_fit_arrays,
    prediction_fit_fingerprints,
)
from benchmarks.cross_binding.run_sdk_prediction_variants import (
    compare,
    get_case,
    run_build,
    sha,
)

METHOD = "models.pls.pls_regression"
SCENARIO = ANCHOR_SCENARIOS[0]


def compare_routes(args: argparse.Namespace) -> bool:
    index = json.loads((args.preview / "index.json").read_bytes())
    _, _, source, _, _ = get_case(
        index, f"{METHOD}:{SCENARIO.id}", args.preview, args.core_sdk, args.node
    )
    inputs, recipe = source["dataset"], source["recipe"]
    learner = {
        "id": "learner",
        "operator": "n4m.roles.PLSRegression",
        "params": {
            "n_components": SCENARIO.components,
            "solver": "simpls",
            "center_x": True,
            "scale_x": False,
            "center_y": True,
            "scale_y": False,
        },
    }
    if recipe["pipeline"][-1] != learner:
        raise ValueError(
            "Archived learner settings differ from the C++ SIMPLS endpoint"
        )
    args.out.mkdir(parents=True)
    dataset_path = args.out / "dataset.json"
    write_json(dataset_path, inputs)
    fingerprint = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    if fingerprint != source["datasetSha256"]:
        raise ValueError("Reopened dataset bytes do not match the Core fingerprint")
    data, _ = materialize_prediction_dataset(SCENARIO.id, inputs, recipe)
    native_inputs = prediction_fit_arrays(data)
    effective = prediction_fit_fingerprints(native_inputs)
    evaluation = inputs["evaluate"]
    job = args.out / "sdk-job.json"
    write_json(
        job,
        {
            "case": SCENARIO.id,
            "inputs": inputs,
            "recipe": recipe,
            "record_refit_inputs": True,
        },
    )

    runs, checks = [], []
    for build, executable, library in args.build:
        library_path = Path(library).resolve(strict=True)
        measured = run_build(job, build, library_path, args.auditor, "")
        env = {**os.environ, "N4M_QUALIFICATION_THREADS": "1"}
        values, runtime = native_run(
            Path(executable).resolve(strict=True), SCENARIO, native_inputs, 1, env=env
        )
        for provenance in (runtime, measured["runtime"]):
            if (
                provenance.get("library_revision"),
                provenance.get("native_library_sha256"),
            ) != (args.revision, sha(library_path)):
                raise ValueError(
                    f"{build}: unexpected Methods revision or library bytes: {runtime}"
                )
            provenance.update(build_profile=build, dataset_sha256=fingerprint)

        if measured["runtime"].get("effective_input_sha256") != effective:
            raise ValueError(
                f"{build}: effective SDK and direct estimator inputs differ"
            )
        runtime["effective_input_sha256"] = effective
        receipt = measured["runtime"].get("engine_receipt")
        if not receipt or receipt["engine"] != "legacy":
            raise ValueError(f"{build}: no Python SDK workflow engine receipt")
        measured["runtime"]["input_archive_sha256"] = source["sha256"]
        measured.update(
            id=f"python-{build}", role="binding", mode="in-n4a", recipe=recipe
        )
        direct = {
            "id": f"cpp-{build}",
            "role": "direct",
            "mode": "out-n4a",
            "recipe": {
                "language": "C++",
                "pipeline": [
                    {**learner, "operator": "n4m_model_fit/n4m_model_predict"}
                ],
            },
            "runtime": runtime,
            "outputs": [
                {
                    "name": "prediction",
                    "sample_ids": evaluation["sample_ids"],
                    "values": values.tolist(),
                }
            ],
        }
        check = compare(
            measured, direct, BINDING_TOLERANCE, measured["id"], direct["id"]
        )
        runs.extend((measured, direct))
        checks.append(
            {
                **check,
                "build_profile": build,
                "dataset_sha256": fingerprint,
                "comparison_scope": "final calibration refit and held-out predictions",
            }
        )
    collect(
        {
            "method_id": METHOD,
            "cases": [
                {
                    "id": f"{SCENARIO.id}-matched-routes",
                    "inputs": inputs,
                    "runs": runs,
                    "comparisons": checks,
                }
            ],
        },
        "learner",
        args.out / "evidence",
        args.core_sdk,
        args.node,
    )
    case = json.loads((args.out / "evidence/comparison-index.json").read_bytes())[
        "cases"
    ][0]
    for run in case["runs"]:
        if run["mode"] == "in-n4a":
            checked = read_archive(
                args.out / "evidence" / run["archive"], args.core_sdk, args.node
            )
            if checked["datasetSha256"] != fingerprint or (
                checked["run"]["runtime"]["engine_receipt"]
                != run["runtime"]["engine_receipt"]
            ):
                raise ValueError(
                    "Output archive provenance differs from the measured SDK run"
                )
    return all(check["status"] == "pass" for check in checks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--auditor", type=Path)
    parser.add_argument(
        "--build",
        nargs=3,
        action="append",
        required=True,
        metavar=("PROFILE", "CPP_EXECUTABLE", "LIBRARY"),
    )
    args = parser.parse_args()
    profiles = [profile for profile, _, _ in args.build]
    if len(set(profiles)) != len(profiles) or set(profiles) - {
        "dev-release",
        "blas-on",
    }:
        parser.error(
            "Provide each supported SIMPLS build at most once (dev-release, blas-on)"
        )
    return 0 if compare_routes(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
