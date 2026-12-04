# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare standalone C++ and freshly executed Python SDK PLS and PCR on one Core dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.qualification_scenarios import ANCHOR_SCENARIOS, SCENARIOS
from benchmarks.cross_binding.qualify_predict import BINDING_TOLERANCE, native_run
from benchmarks.cross_binding.run_prediction_qualification import (
    materialize_prediction_dataset,
    prediction_fit_arrays,
    prediction_fit_fingerprints,
)
from benchmarks.cross_binding.run_sdk_prediction_variants import (
    BUILDS,
    compare,
    get_case,
    run_build,
    sha,
)

METHODS = {"pls": "models.pls.pls_regression", "pcr": "models.pls.pcr"}
PREDICTION_SCENARIOS = {
    scenario.id: scenario
    for scenario in SCENARIOS
    if scenario.method in METHODS and not scenario.refusal
}
CPU_BUILDS = {"dev-release", "blas-on", "omp-on", "blas-omp"}


def run_wasm(args, method, dataset_path, learner, effective_arrays):
    plan = args.out / "wasm-job.json"
    write_json(
        plan,
        [
            {
                "id": "wasm-core-sdk",
                "role": "binding",
                "recipe": {
                    "language": "JavaScript",
                    "inputProfile": "matched-float32-storage-v1",
                    "pipeline": [
                        {"class": f"n4m:{method}", "params": learner["params"]}
                    ],
                },
            }
        ],
    )
    response = subprocess.run(
        [
            args.node,
            str(Path(__file__).with_name("run_pipeline_qualification.mjs")),
            "--core-sdk",
            str(args.core_sdk),
            "--methods-sdk",
            str(args.methods_sdk),
            "--plan",
            str(plan),
            "--dataset",
            str(dataset_path),
            "--method",
            method,
            "--scenario",
            f"{args.scenario}-matched-routes",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if response.returncode:
        raise ValueError(f"Core WASM qualification failed: {response.stderr.strip()}")
    result = json.loads(response.stdout)
    (case,) = result["cases"]
    (run,) = case["runs"]
    runtime = run["runtime"]
    expected = {
        key: hashlib.sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()
        for key, values in effective_arrays.items()
    }
    if (
        runtime["methods_revision"] != args.revision
        or runtime["effective_input_raw_f64le_sha256"] != expected
    ):
        raise ValueError(
            "Core WASM did not execute the matched build and materialized estimator inputs"
        )
    return run


def compare_routes(args: argparse.Namespace) -> bool:
    scenario = PREDICTION_SCENARIOS[args.scenario]
    method = METHODS[scenario.method]
    index = json.loads((args.preview / "index.json").read_bytes())
    _, _, source, reference_source, reference_tolerance = get_case(
        index, f"{method}:{scenario.id}", args.preview, args.core_sdk, args.node
    )
    inputs, recipe = source["dataset"], source["recipe"]
    learner = {
        "id": "learner",
        "operator": "n4m.roles.PLSRegression"
        if scenario.method == "pls"
        else "n4m.roles.PCR",
        "params": {
            "n_components": scenario.components,
            **({"solver": "simpls"} if scenario.method == "pls" else {}),
            "center_x": True,
            "scale_x": False,
            "center_y": True,
            "scale_y": False,
        },
    }
    if recipe["pipeline"][-1] != learner:
        raise ValueError(
            "Archived learner settings differ from the C++ prediction endpoint"
        )
    args.out.mkdir(parents=True)
    dataset_path = args.out / "dataset.json"
    write_json(dataset_path, inputs)
    fingerprint = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    if fingerprint != source["datasetSha256"]:
        raise ValueError("Reopened dataset bytes do not match the Core fingerprint")
    data, _ = materialize_prediction_dataset(scenario.id, inputs, recipe)
    native_inputs = prediction_fit_arrays(data)
    effective = prediction_fit_fingerprints(native_inputs)
    evaluation = inputs["evaluate"]
    job = args.out / "sdk-job.json"
    write_json(
        job,
        {
            "case": scenario.id,
            "inputs": inputs,
            "recipe": recipe,
            "record_refit_inputs": True,
        },
    )

    runs, checks = [], []
    sdk_runs = {}
    for build, executable, library in args.build:
        library_path = Path(library).resolve(strict=True)
        measured = run_build(job, build, library_path, args.auditor, "")
        env = {**os.environ, "N4M_QUALIFICATION_THREADS": str(BUILDS[build][1])}
        values, runtime = native_run(
            Path(executable).resolve(strict=True), scenario, native_inputs, 1, env=env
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
            id=f"python-{build}",
            role="binding" if build == "dev-release" else "variant",
            mode="in-n4a",
            recipe=recipe,
        )
        sdk_runs[build] = measured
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
                "comparison_kind": "binding_vs_standalone",
                "dataset_sha256": fingerprint,
                "comparison_scope": "final calibration refit and held-out predictions",
            }
        )
    portable = sdk_runs["dev-release"]
    for build, variant in sdk_runs.items():
        if variant is portable:
            continue
        checks.append(
            {
                **compare(
                    variant, portable, BINDING_TOLERANCE, variant["id"], portable["id"]
                ),
                "build_profile": build,
                "comparison_kind": "pipeline_variant_vs_portable",
                "dataset_sha256": fingerprint,
                "comparison_scope": "final calibration refit and held-out predictions",
            }
        )
    reference_job = args.out / "reference-job.json"
    reference_recipe = reference_source["recipe"]
    write_json(
        reference_job,
        {
            "case": scenario.id,
            "inputs": inputs,
            "recipe": reference_recipe,
            "record_refit_inputs": True,
        },
    )
    portable_library = next(
        Path(library) for build, _, library in args.build if build == "dev-release"
    )
    reference = run_build(
        reference_job, "dev-release", portable_library.resolve(), None, ""
    )
    if reference["runtime"].get("effective_input_sha256") != effective:
        raise ValueError(
            "The external SDK reference did not receive the matched estimator inputs"
        )
    reference["runtime"].update(dataset_sha256=fingerprint)
    reference.update(
        id="python-reference", role="reference", mode="in-n4a", recipe=reference_recipe
    )
    runs.append(reference)
    checks.append(
        {
            **compare(
                portable,
                reference,
                reference_tolerance,
                portable["id"],
                reference["id"],
            ),
            "comparison_kind": "pipeline_vs_reference",
            "dataset_sha256": fingerprint,
            "comparison_scope": "final calibration refit and held-out predictions",
        }
    )
    if args.methods_sdk:
        wasm = run_wasm(args, method, dataset_path, learner, native_inputs)
        (output,) = wasm["outputs"]
        aligned = {
            "outputs": [
                {**output, "values": [[value] for value in output["values"]]}
                if scenario.targets == 1
                else output
            ]
        }
        runs.append(wasm)
        checks.append(
            {
                **compare(
                    aligned, portable, BINDING_TOLERANCE, wasm["id"], portable["id"]
                ),
                "comparison_kind": "pipeline_binding_vs_portable",
                "dataset_sha256": fingerprint,
                "comparison_scope": "final calibration refit and held-out predictions",
            }
        )
    collect(
        {
            "method_id": method,
            "cases": [
                {
                    "id": f"{scenario.id}-matched-routes",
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
        language_nodes={"JavaScript": "0"},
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
                checked["run"]["runtime"] != run["runtime"]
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
    parser.add_argument(
        "--methods-sdk", type=Path, help="Optional Methods WASM entrypoint"
    )
    parser.add_argument(
        "--scenario", choices=PREDICTION_SCENARIOS, default=ANCHOR_SCENARIOS[0].id
    )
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
    if len(set(profiles)) != len(profiles) or set(profiles) - CPU_BUILDS:
        parser.error("Provide each supported CPU build at most once")
    if "dev-release" not in profiles:
        parser.error(
            "The portable dev-release build is required as the pipeline baseline"
        )
    return 0 if compare_routes(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
