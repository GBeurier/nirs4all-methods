# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run one archived classifier case through every eligible route on its sealed dataset.

The source is a Python SDK classification archive written by
``run_classification_qualification``. The runner regenerates the registry
case and requires the archived dataset and both recipes to equal it. It then
runs the same SDK recipe on each frozen CPU build, uses the reference selected
by the preview, and fits the owner classifier through the Core WASM
role pipeline on the same class codes. Every route returns the held-out
labels in the archived class order and each per-class output that the
method's native manifest exposes (``decision_function`` as decision scores,
``predict_proba`` as probabilities). Fields are compared only with the field
of the same name. The Python reference is refit on the archived case. An
independent chain already sealed by the SDK is compared using that exact
archive. The Rust Core route consumes the sealed build operands with
``rust_pls_qualification``. The standalone C++ endpoint has no classifier;
with ``--standalone-cpp`` its refusal is probed and recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import (
    classification_check,
    collect,
    raw_f64le_sha256,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.qualify_predict import BINDING_TOLERANCE
from benchmarks.cross_binding.run_classification_qualification import (
    CLASS_FIELDS,
    CLASSIFIERS,
    FIELD_TO_ROLE,
    QualifiedClassifier,
    case_inputs,
    case_recipe,
    default_engine,
    reference_versions,
    scenarios,
    sdk_classify,
)
from benchmarks.cross_binding.run_sdk_prediction_variants import (
    PORTABLE,
    run_build,
    sha,
)

CPU_BUILDS = {"dev-release", "blas-on", "omp-on", "blas-omp"}
SCOPE = "full calibration refit and ordered held-out classification"
WASM_PROFILE = "matched-float32-class-codes-v1"
# Header of the standalone endpoint: method n p q n_eval padding components measurements.
CPP_PROBE = "{method} 3 2 1 1 0 1 1\n"


def case_id(case) -> str:
    return case.scenario.replace("/", "-")


def find_case(method: str, identifier: str):
    (case,) = (case for case in scenarios(method) if case_id(case) == identifier)
    return case


def exposed_fields(method: str) -> tuple[str, ...]:
    """Per-class binding outputs that the native manifest declares for a classifier."""
    from n4m import roles

    (entry,) = (
        entry
        for entry in roles.manifest()["methods"]
        if entry["method_id"] == method
    )
    if "classifier" not in entry["roles"] or "predict_labels" not in entry["capabilities"]:
        raise ValueError(f"{method} is not a label-predicting classifier")
    return tuple(
        field for field in CLASS_FIELDS if FIELD_TO_ROLE[field] in entry["capabilities"]
    )


def worker(job: Path) -> None:
    from n4m import build_capabilities
    from n4m._ffi import library_path

    from benchmarks.cross_binding.run_transform_qualification import runtime_versions

    plan = json.loads(job.read_bytes())
    recipe = plan["recipe"]
    native, sdk = runtime_versions(Path(library_path()).resolve())
    native["qualification_source_sha256"] = sha(Path(__file__))
    native["build_capabilities"] = asdict(build_capabilities())
    sdk["engine"] = recipe["engine"]
    fields = plan.get("fields")
    outputs, receipt, elapsed = sdk_classify(
        plan["case"], plan["inputs"], recipe, None if fields is None else tuple(fields)
    )
    step = recipe["pipeline"][-1]
    # The build stamp identifies the SDK process's libn4m for every operand.
    runtime = {
        **native, **sdk, "engine_receipt": receipt, "execution_engine": receipt["engine"],
        "elapsed_ms": elapsed,
        "timing_host": execution_host(),
        "timing_scope": "One Python SDK stratified CV, refit and classification output capture",
    }
    if step["operand"] == "binding":
        runtime["effective_input_raw_f64le_sha256"] = {
            key: raw_f64le_sha256(value)
            for key, value in QualifiedClassifier.effective_inputs.items()
        }
    else:
        case = find_case(step["method"], plan["case"])
        runtime["reference_versions"] = reference_versions(case)
    print(json.dumps({"outputs": outputs, "runtime": runtime}, allow_nan=False))


def traced_agreement(trace: dict, result: dict) -> dict:
    """The traced and unmodified runs of one build must agree exactly."""
    return classification_check(trace, result, 0.0, "witness", "unmodified")


def run_wasm(args, method: str, dataset_path: Path, params: dict, effective: dict) -> dict:
    plan = args.out / "wasm-job.json"
    write_json(
        plan,
        [
            {
                "id": "wasm-core-sdk",
                "role": "binding",
                "recipe": {
                    "language": "JavaScript",
                    "inputProfile": WASM_PROFILE,
                    "pipeline": [{"class": f"n4m:{method}", "params": params}],
                },
            }
        ],
    )
    response = subprocess.run(
        [
            args.node,
            str(Path(__file__).with_name("run_pipeline_qualification.mjs")),
            "--core-sdk", str(args.core_sdk),
            "--methods-sdk", str(args.methods_sdk),
            "--plan", str(plan),
            "--dataset", str(dataset_path),
            "--method", method,
            "--scenario", f"{args.scenario}-matched-routes",
            "--operation", "classify",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if response.returncode:
        raise ValueError(f"Core WASM qualification failed: {response.stderr.strip()}")
    ((run,),) = (case["runs"] for case in json.loads(response.stdout)["cases"])
    runtime = run["runtime"]
    if (
        runtime["methods_revision"] != args.revision
        or runtime["effective_input_raw_f64le_sha256"] != effective
    ):
        raise ValueError(
            "Core WASM did not execute the matched build and estimator inputs"
        )
    return run


def probe_standalone_cpp(executable: Path, method: str) -> dict:
    """Record how the frozen standalone C++ endpoint answers a classifier request."""
    request = CPP_PROBE.format(method=method.rsplit(".", 1)[-1])
    child = subprocess.run(
        [str(executable)], input=request, capture_output=True, text=True, check=False
    )
    return {
        "executable_sha256": sha(executable),
        "request_header": request.strip(),
        "exit_code": child.returncode,
        "stderr": child.stderr.strip(),
    }


def run_case(args: argparse.Namespace) -> bool:
    method = args.method
    case = find_case(method, args.scenario)
    source_dir = args.preview / method / args.scenario
    binding_archive = source_dir / "python-binding.n4a"
    preview = json.loads((args.preview / "index.json").read_bytes())
    (scope,) = (scope for scope in preview[method]["cases"] if scope["id"] == args.scenario)
    reference_archive = args.preview / scope["reference"]
    if reference_archive.parent != source_dir:
        raise ValueError("The selected reference archive is outside the classifier case")
    reference_id = reference_archive.stem
    source = read_archive(binding_archive, args.core_sdk, args.node)
    reference_source = read_archive(reference_archive, args.core_sdk, args.node)
    # Use the member bytes that Core verified, not Node's JSON round trip.
    with zipfile.ZipFile(binding_archive) as archive:
        dataset_bytes = archive.read("dataset.json")
    fingerprint = hashlib.sha256(dataset_bytes).hexdigest()
    if fingerprint != source["datasetSha256"] or (
        reference_source["datasetSha256"] != fingerprint
    ):
        raise ValueError("The archived dataset members differ from the Core fingerprint")
    inputs = json.loads(dataset_bytes)
    engine = "dag-ml" if args.strict_dag else default_engine(method)
    if args.strict_dag and any(
        item["run"]["runtime"].get("engine_receipt", {}).get("engine") != engine
        for item in (source, reference_source)
    ):
        raise ValueError("Both sealed source runs must attest strict DAG-ML execution")
    recipe = case_recipe(method, case, "binding", engine)
    reference_recipe = case_recipe(method, case, "reference", engine)
    if reference_id != "python-reference":
        from benchmarks.cross_binding.classification_third_party import (
            LOGISTIC,
            classification_library_recipe,
        )
        from benchmarks.cross_binding.run_classification_reference_chain import (
            PROFILE,
            RUN_ID,
        )

        if (method, reference_id) != (LOGISTIC, RUN_ID):
            raise ValueError(f"{method}: no runner for classifier reference {reference_id}")
        reference_recipe = classification_library_recipe(recipe, PROFILE)
    if (
        inputs != json.loads(json.dumps(case_inputs(case)))
        or source["recipe"] != recipe
        or reference_source["recipe"] != reference_recipe
        or reference_source["run"]["method"] != method
        or reference_source["run"]["scenario"] != args.scenario
        or reference_source["run"]["role"] != "reference"
    ):
        raise ValueError(
            "Archived inputs or recipes differ from the regenerated registry case"
        )
    fields = exposed_fields(method)
    args.out.mkdir(parents=True)
    dataset_path = args.out / "dataset.json"
    dataset_path.write_bytes(dataset_bytes)
    effective = {
        "x_train": raw_f64le_sha256(inputs["fit"]["x"]),
        "y_train": raw_f64le_sha256(inputs["fit"]["y"]),
        "x_eval": raw_f64le_sha256(inputs["evaluate"]["x"]),
    }
    job = args.out / "sdk-job.json"
    write_json(
        job, {"case": args.scenario, "inputs": inputs, "recipe": recipe, "fields": fields}
    )
    module = "benchmarks.cross_binding.run_matched_classification_routes"
    runs, checks, sdk_runs = [], [], {}
    for build, library in args.build:
        library_path = Path(library).resolve(strict=True)
        measured = run_build(
            job, build, library_path, args.auditor, "",
            worker_module=module, agreement=traced_agreement,
        )
        runtime = measured["runtime"]
        if (runtime["library_revision"], runtime["native_library_sha256"]) != (
            args.revision,
            sha(library_path),
        ):
            raise ValueError(f"{build}: unexpected Methods revision or library bytes")
        if runtime["effective_input_raw_f64le_sha256"] != effective:
            raise ValueError(f"{build}: the SDK refit did not receive the archived inputs")
        if runtime["engine_receipt"]["engine"] != engine:
            raise ValueError(f"{build}: no {engine} Python SDK engine receipt")
        runtime.update(dataset_sha256=fingerprint, input_archive_sha256=source["sha256"])
        measured.update(
            id=f"python-{build}",
            role="binding" if build == PORTABLE else "variant",
            mode="in-n4a",
            recipe=recipe,
        )
        sdk_runs[build] = measured
        runs.append(measured)
    portable = sdk_runs[PORTABLE]
    if portable["runtime"]["native_library_sha256"] != source["run"]["runtime"][
        "native_library_sha256"
    ]:
        raise ValueError("The portable build differs from the archived SDK library")

    def record(check: dict, kind: str, **extra) -> None:
        checks.append(
            {
                **check,
                **extra,
                "comparison_kind": kind,
                "dataset_sha256": fingerprint,
                "comparison_scope": SCOPE,
            }
        )

    # The fresh portable run reproduces the sealed SDK evidence exactly.
    record(
        classification_check(
            portable, source["result"], 0.0, portable["id"], "archived-python-binding"
        ),
        "pipeline_vs_sealed_binding",
        right_archive_sha256=source["sha256"],
    )
    for build, variant in sdk_runs.items():
        if variant is not portable:
            record(
                classification_check(
                    variant, portable, BINDING_TOLERANCE, variant["id"], portable["id"]
                ),
                "pipeline_variant_vs_portable",
                build_profile=build,
            )
    archived_versions = reference_source["run"]["runtime"]["reference_versions"]
    evidence_sets = {"evidence": (runs, "matched-routes")}
    reference = reference_source["result"]
    if reference_id == "python-reference" and not args.strict_dag:
        reference_job = args.out / "reference-job.json"
        write_json(
            reference_job,
            {"case": args.scenario, "inputs": inputs, "recipe": reference_recipe},
        )
        portable_library = Path(dict(args.build)[PORTABLE]).resolve()
        reference = run_build(
            reference_job, PORTABLE, portable_library, None, "", worker_module=module
        )
        if reference["runtime"]["reference_versions"] != archived_versions:
            raise ValueError("The live reference version differs from the archived reference")
        reference["runtime"].update(dataset_sha256=fingerprint)
        reference.update(
            id=reference_id, role="reference", mode="in-n4a", recipe=reference_recipe
        )
        evidence_sets["reference-evidence"] = ([reference], "reference")
    record(
        classification_check(
            portable, reference, case.tolerance, portable["id"], reference_id
        ),
        "pipeline_vs_reference",
        reference_archive_sha256=reference_source["sha256"],
    )
    excluded = {}
    if args.methods_sdk:
        wasm = run_wasm(args, method, dataset_path, case.params, effective)
        wasm["runtime"]["dataset_sha256"] = fingerprint
        runs.append(wasm)
        record(
            classification_check(
                wasm, portable, BINDING_TOLERANCE, wasm["id"], portable["id"]
            ),
            "pipeline_binding_vs_portable",
        )
    else:
        excluded["core_wasm"] = "no Methods WASM module supplied"
    if args.standalone_cpp:
        probe = probe_standalone_cpp(Path(args.standalone_cpp).resolve(strict=True), method)
        write_json(args.out / "standalone-cpp-probe.json", probe)
        if probe["exit_code"] == 0:
            raise ValueError("The standalone C++ endpoint unexpectedly accepted a classifier")
        excluded["standalone_cpp"] = (
            "n4m_qualify_predict has no classifier request or label/score output "
            f"(probe exit {probe['exit_code']}: {probe['stderr']})"
        )
    for name, (operands, suffix) in evidence_sets.items():
        collect(
            {
                "method_id": method,
                "cases": [
                    {
                        "id": f"{args.scenario}-{suffix}",
                        "inputs": inputs,
                        "runs": operands,
                        "comparisons": checks if name == "evidence" else [],
                    }
                ],
            },
            "test",
            args.out / name,
            args.core_sdk,
            args.node,
            language_nodes={"JavaScript": "0"},
        )
    # Reopen every sealed run through Core and require the measured receipt.
    for name, (_, suffix) in evidence_sets.items():
        index = json.loads((args.out / name / "comparison-index.json").read_bytes())
        for run in index["cases"][0]["runs"]:
            checked = read_archive(args.out / name / run["archive"], args.core_sdk, args.node)
            if checked["datasetSha256"] != fingerprint or checked["run"]["runtime"] != run["runtime"]:
                raise ValueError(f"{suffix}: sealed provenance differs from the measured run")
    write_json(
        args.out / "routes.json",
        {
            "method_id": method,
            "scenario": args.scenario,
            "dataset_sha256": fingerprint,
            "effective_input_raw_f64le_sha256": effective,
            "class_order": inputs["classes"],
            "declared_field": recipe["pipeline"][-1]["observation"],
            "binding_fields": ["prediction_labels", *fields],
            "builds": [build for build, _ in args.build],
            "reference_versions": archived_versions,
            "reference_archive": scope["reference"],
            "reference_archive_sha256": reference_source["sha256"],
            "comparisons": {
                kind: sum(check["comparison_kind"] == kind for check in checks)
                for kind in sorted({check["comparison_kind"] for check in checks})
            },
            "excluded_routes": excluded,
        },
    )
    return all(check["status"] == "pass" for check in checks)


def main() -> int:
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--methods-sdk", type=Path, help="Optional Methods WASM entrypoint")
    parser.add_argument("--method", choices=sorted(CLASSIFIERS), required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--strict-dag", action="store_true",
                        help="Measure the build variants of an attested DAG-ML pair")
    parser.add_argument("--auditor", type=Path)
    parser.add_argument("--standalone-cpp", help="Frozen n4m_qualify_predict to probe")
    parser.add_argument(
        "--build", nargs=2, action="append", required=True, metavar=("PROFILE", "LIBRARY")
    )
    args = parser.parse_args()
    profiles = [profile for profile, _ in args.build]
    if len(set(profiles)) != len(profiles) or set(profiles) - CPU_BUILDS:
        parser.error("Provide each supported CPU build at most once")
    if PORTABLE not in profiles:
        parser.error("The portable dev-release build is required as the pipeline baseline")
    if os.environ.get("N4M_LIB_PATH") is None:
        parser.error("Set N4M_LIB_PATH to the portable library for the manifest query")
    return 0 if run_case(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
