# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run native C++ on the matched classifier cases of ``run_matched_classification_routes``.

Each case directory holds the Core-verified dataset, the sealed Python SDK
pipeline of every CPU build and the sealed live reference. Two C++ routes run
on the same binary64 rows and integer class codes as those archives, through
the generic standalone C ABI role runner (``n4m_estimator_create``,
``n4m_estimator_fit``, then ``classes``, ``predict_labels`` and each per-class
field the method's manifest exposes, on one fitted state):

- ``cli-cpp-<build>``: the standalone driver called once on the full
  calibration and the held-out rows, per CPU build (``LD_LIBRARY_PATH``
  selects the build's ``libn4m``; the loaded library is checked);
- ``cpp-sdk-method``: the same Python SDK graph (stratified folds and full
  refit) with the C++ driver as its classifier, on the portable build. The SDK
  orchestrates every fold fit and query; the run is accepted only when its
  full-refit inputs equal the archived ones and every field equals the sealed
  portable SDK pipeline exactly.

The live reference is re-run directly on the same matrices and must equal the
sealed SDK reference exactly before C++ is compared with it on the declared
field at the campaign tolerance recorded with the case. Fields are compared
only with the field of the same name. Nothing here re-implements a numerical
method.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.classification_third_party import (
    direct_blocks,
    match_output_fields,
)
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_CLASSIFICATION_OPERATOR,
    CPP_METHOD_BASIS,
    classification_check,
    collect,
    raw_f64le_sha256,
    read_archive,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_classification_qualification import (
    CLASS_FIELDS,
    FIELD_TO_ROLE,
    REFERENCES,
    CppRoleClassifier,
    QualifiedClassifier,
    case_recipe,
    default_engine,
    reference_versions,
    sdk_classify,
)
from benchmarks.cross_binding.run_matched_classification_routes import find_case
from benchmarks.cross_binding.run_sdk_prediction_variants import BUILDS, PORTABLE, sha

BINDING_TOLERANCE = 1e-12
PROFILE = "standalone-c-abi-classification-v1"
SCOPE = "full calibration refit and ordered held-out classification"
SYMBOLS = ("n4m_estimator_create", "n4m_estimator_fit", "n4m_estimator_classes",
           "n4m_estimator_predict_labels")
FIELD_SYMBOLS = {"decision_scores": "n4m_estimator_decision_function",
                 "prediction_probabilities": "n4m_estimator_predict_proba"}


def runner_for(executable: Path, library: Path, build: str, revision: str) -> dict:
    """Bind the role runner to one build's library and report what it loaded."""
    env = {key: value for key, value in os.environ.items()
           if key not in {"LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH"}}
    env.update(LD_LIBRARY_PATH=str(library.parent), OMP_NUM_THREADS=str(BUILDS[build][1]),
               OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    identity = json.loads(subprocess.check_output([str(executable), "--identity"], env=env, text=True))
    identity = identity["identity"]
    if Path(identity["library_path"]).resolve() != library or identity["git_revision"] != revision:
        raise ValueError(f"{build}: the role runner loaded {identity['library_path']}, not {library}")
    return {"executable": str(executable), "library": str(library), "revision": revision,
            "version": identity["version"], "env": env, "build_info": identity["build_info"]}


def class_blocks(values: dict, classes: list[str], sample_ids: list[str], fields) -> list[dict]:
    """Labels and per-class fields in the archived class order, as the SDK records them."""
    blocks = [{"name": "prediction_labels", "sample_ids": sample_ids, "classes": classes,
               "values": [classes[code] for code in values["prediction_labels"]]}]
    blocks.extend({"name": field, "sample_ids": sample_ids, "classes": classes,
                   "values": np.asarray(values[field]).tolist()} for field in fields)
    return blocks


def run_direct(method: str, params: dict, runner: dict, inputs: dict, matrices: dict, fields) -> list[dict]:
    labels = np.asarray(inputs["fit"]["y"], dtype=np.int64)
    roles = tuple(FIELD_TO_ROLE[field] for field in fields)
    model = CppRoleClassifier(method, params, runner, roles).fit(matrices["x_train"], labels)
    if not np.array_equal(model.classes_, np.arange(len(inputs["classes"]))):
        raise ValueError(f"{method}: native class order differs from the archived class codes")
    query = model._query(matrices["x_eval"])
    values = {"prediction_labels": query["predict_labels"],
              **{field: query[FIELD_TO_ROLE[field]] for field in fields}}
    return class_blocks(values, inputs["classes"], inputs["evaluate"]["sample_ids"], fields)


def run_reference(method: str, case, inputs: dict, matrices: dict, declared: str) -> list[dict]:
    """The declared output of the live independent reference, as the SDK reference records it."""
    labels = np.asarray(inputs["fit"]["y"], dtype=np.int64)
    classes = len(inputs["classes"])
    with threadpool_limits(limits=1):
        model = REFERENCES[method](n_classes=classes, **case.params)
        model.fit(matrices["x_train"], np.eye(classes)[labels], y_labels=labels)
        values = np.asarray(model.predict(matrices["x_eval"]), dtype=np.float64)
    fields = () if declared == "prediction_labels" else (declared,)
    return class_blocks({"prediction_labels": np.argmax(values, axis=1), **dict.fromkeys(fields, values)},
                        inputs["classes"], inputs["evaluate"]["sample_ids"], fields)


def run_chain(inputs: dict, params: dict, declared: str, reference: dict) -> list[dict]:
    """The output of the independent reference chain, run directly outside the SDK graph, with the fields of its archive."""
    from benchmarks.cross_binding.run_classification_reference_chain import PROFILE

    versions = reference["run"]["runtime"]["reference_versions"]
    wanted = [block["name"] for block in reference["result"]["outputs"]]
    return match_output_fields(direct_blocks(PROFILE, inputs, params, declared, expected_versions=versions), wanted)


def run_pipeline(scenario: str, inputs: dict, recipe: dict, fields, runner: dict) -> tuple[list[dict], dict, dict]:
    outputs, receipt, _ = sdk_classify(scenario, inputs, recipe, tuple(fields), native_runner=runner)
    effective = {key: raw_f64le_sha256(value) for key, value in QualifiedClassifier.effective_inputs.items()}
    return outputs, receipt, effective


def measure_case(args, case_dir: Path, runners: dict) -> dict:
    from benchmarks.cross_binding.run_transform_qualification import runtime_versions

    routes = json.loads((case_dir / "routes.json").read_bytes())
    method, scenario = routes["method_id"], routes["scenario"]
    dataset_bytes = (case_dir / "dataset.json").read_bytes()
    fingerprint = hashlib.sha256(dataset_bytes).hexdigest()
    if fingerprint != routes["dataset_sha256"]:
        raise ValueError(f"{method}/{scenario}: dataset bytes differ from the matched receipt")
    inputs = json.loads(dataset_bytes)
    evidence = case_dir / "evidence" / f"{scenario}-matched-routes"
    builds = [build for build in routes["builds"] if build in runners]
    paths = [evidence / f"python-{build}.n4a" for build in builds]
    chain = args.reference_chain
    reference_archive = routes.get("reference_archive")
    if chain:
        from benchmarks.cross_binding.run_classification_reference_chain import RUN_ID

        if reference_archive:
            relative = Path(reference_archive)
            if relative != Path(method) / scenario / f"{RUN_ID}.n4a":
                raise ValueError(f"{method}/{scenario}: the matched cohort selected another reference")
            paths.append(chain / relative)
            reference_scenario = scenario
        else:
            reference_scenario = f"{scenario}-matched-routes"
            paths.append(chain / method / reference_scenario / f"{RUN_ID}.n4a")
        reference_id = "r-reference"
    else:
        if reference_archive and Path(reference_archive).name != "python-reference.n4a":
            raise ValueError(f"{method}/{scenario}: provide the selected reference through --reference-chain")
        paths.append(case_dir / "reference-evidence" / f"{scenario}-reference" / "python-reference.n4a")
        reference_id = "python-reference"
    *sdk_records, reference = read_archives(paths, args.core_sdk, args.node)
    sdk = dict(zip(builds, sdk_records, strict=True))
    portable = sdk[PORTABLE]
    index = json.loads((evidence.parent / "comparison-index.json").read_bytes())
    (primary,) = (row for row in index["cases"][0]["comparisons"]
                  if row["comparison_kind"] == "pipeline_vs_reference")
    tolerance = primary["tolerance"]
    case = find_case(method, scenario)
    declared = routes["declared_field"]
    fields = tuple(routes["binding_fields"][1:])
    recipe = case_recipe(method, case, "binding", default_engine(method))
    if (any(record["datasetSha256"] != fingerprint for record in (*sdk_records, reference))
            or portable["recipe"] != recipe or list(fields) != [f for f in CLASS_FIELDS if f in fields]
            or tolerance != case.tolerance
            or (reference["run"]["runtime"]["reference_versions"] != reference_versions(case) and not chain)
            or (chain and (
                reference["run"]["role"] != "reference"
                or reference["run"]["method"] != method
                or reference["run"]["scenario"] != reference_scenario
                or (reference_archive and reference["sha256"] != routes["reference_archive_sha256"])
            ))):
        raise ValueError(f"{method}/{scenario}: archives, recipe, fields or tolerance differ from the case")
    matrices = {"x_train": np.asarray(inputs["fit"]["x"], dtype=np.float64),
                "y_train": np.asarray(inputs["fit"]["y"], dtype=np.float64),
                "x_eval": np.asarray(inputs["evaluate"]["x"], dtype=np.float64)}
    effective = {key: raw_f64le_sha256(value) for key, value in matrices.items()}
    if effective != routes["effective_input_raw_f64le_sha256"]:
        raise ValueError(f"{method}/{scenario}: matrices differ from the archived estimator inputs")
    shared = {"dataset_sha256": fingerprint, "effective_input_raw_f64le_sha256": effective}
    symbols = [*SYMBOLS, *(FIELD_SYMBOLS[field] for field in fields)]
    node = {"id": "test", "kind": "classifier", "method": method, "operator": " + ".join(symbols),
            "params": case.params}
    runs, checks = [], []
    for build in builds:
        runner = runners[build]
        outputs = run_direct(method, case.params, runner, inputs, matrices, fields)
        runs.append({
            "id": f"cli-cpp-{build}", "role": "direct", "mode": "out-n4a",
            "recipe": {"language": "C++", "profile": PROFILE, "pipeline": [node]}, "outputs": outputs,
            "runtime": {**shared, "build_profile": build, "library_revision": runner["revision"],
                        "library_version": runner["version"], "native_build_info": runner["build_info"],
                        "native_library_sha256": sha(Path(runner["library"])),
                        "native_probe_sha256": sha(Path(runner["executable"])),
                        "symbols": symbols},
        })
    direct = {run["runtime"]["build_profile"]: run for run in runs}
    if chain:
        live = run_chain(inputs, case.params, declared, reference)
        # The chain is an R chain driven from Python: its own process receipt names the languages and packages.
        live_run = {"id": "r-reference-direct", "language": "R",
                    "runtime": {**shared, "reference_versions": reference["run"]["runtime"]["reference_versions"],
                                "direct_outputs_sha256": reference["run"]["runtime"]["direct_outputs_sha256"]}}
    else:
        live = run_reference(method, case, inputs, matrices, declared)
        live_run = {"id": "python-reference-direct", "language": "Python",
                    "runtime": {**shared, "reference_versions": reference_versions(case)}}
    runs.append({
        "id": live_run["id"], "role": "reference", "mode": "out-n4a",
        "recipe": {"language": live_run["language"], "pipeline": [dict(reference["recipe"]["pipeline"][-1])]},
        "outputs": live, "runtime": live_run["runtime"],
    })

    def record(check: dict, kind: str) -> None:
        checks.append({**check, "comparison_kind": kind, "dataset_sha256": fingerprint,
                       "comparison_scope": SCOPE})

    record(classification_check({"outputs": live}, reference["result"], 0.0, live_run["id"],
                                reference_id), "sdk_reference_vs_live_reference")
    record(classification_check(direct[PORTABLE], {"outputs": live}, tolerance, f"cli-cpp-{PORTABLE}",
                                live_run["id"]), "direct_vs_live_reference")
    for build, run in direct.items():
        record(classification_check(run, sdk[build]["result"], BINDING_TOLERANCE, run["id"],
                                    f"python-{build}"), "direct_vs_same_build_sdk")
        if build != PORTABLE:
            record(classification_check(run, direct[PORTABLE], BINDING_TOLERANCE, run["id"],
                                        f"cli-cpp-{PORTABLE}"), "standalone_variant_vs_portable")

    library = Path(runners[PORTABLE]["library"])
    native, sdk_runtime = runtime_versions(library)
    if (native["library_revision"], native["native_library_sha256"]) != (
            args.revision, portable["run"]["runtime"]["native_library_sha256"]):
        raise ValueError(f"{method}/{scenario}: this process's Methods library is not the portable build")
    outputs, receipt, observed = run_pipeline(scenario, inputs, recipe, fields, runners[PORTABLE])
    if observed != effective:
        raise ValueError(f"{method}/{scenario}: the SDK full refit gave C++ different inputs")
    if receipt["engine"] != portable["run"]["runtime"]["engine_receipt"]["engine"]:
        raise ValueError(f"{method}/{scenario}: the C++ SDK graph ran another engine")
    cpp_recipe = json.loads(json.dumps(recipe))
    cpp_recipe["pipeline"][-1].update(operator=CPP_CLASSIFICATION_OPERATOR, method=method)
    pipeline = {
        "id": "cpp-sdk-method", "role": "methods", "mode": "in-n4a", "recipe": cpp_recipe, "outputs": outputs,
        "runtime": {**sdk_runtime, "engine": recipe["engine"], "engine_receipt": receipt, "execution_engine": receipt["engine"],
                    "library_revision": native["library_revision"], "library_version": runners[PORTABLE]["version"],
                    "native_library_sha256": native["native_library_sha256"],
                    "native_probe_sha256": sha(Path(runners[PORTABLE]["executable"])),
                    "evidence_basis": CPP_METHOD_BASIS, "implementation_language": "C++",
                    "build_profile": PORTABLE, "symbols": symbols,
                    "source_archive_sha256": sha(evidence / f"python-{PORTABLE}.n4a"),
                    **shared},
    }
    record(classification_check(pipeline, portable["result"], 0.0, "cpp-sdk-method", f"python-{PORTABLE}"),
           "cpp_pipeline_vs_sdk_pipeline")
    record(classification_check(pipeline, reference["result"], tolerance, "cpp-sdk-method", reference_id),
           "cpp_pipeline_vs_reference")
    runs.insert(0, pipeline)

    out = args.out / case_dir.name
    out.mkdir(parents=True)
    identifier = f"{scenario}-native-cpp"
    collect({"method_id": method, "cases": [{"id": identifier, "inputs": inputs, "runs": runs,
                                              "comparisons": checks}]},
            "test", out / "evidence", args.core_sdk, args.node)
    archive = out / "evidence" / identifier / "cpp-sdk-method.n4a"
    sealed = read_archive(archive, args.core_sdk, args.node)
    if sealed["datasetSha256"] != fingerprint or sealed["run"]["runtime"] != pipeline["runtime"]:
        raise ValueError(f"{method}/{scenario}: the sealed C++ pipeline differs from the measured run")
    # Exact replay of the sealed recipe and dataset in a fresh SDK graph.
    replay, _, replay_inputs = run_pipeline(scenario, sealed["dataset"], sealed["recipe"], fields,
                                            runners[PORTABLE])
    exact = replay == sealed["result"]["outputs"] and replay_inputs == effective
    summary = {
        "method_id": method, "scenario": scenario, "dataset_sha256": fingerprint,
        "class_order": inputs["classes"], "declared_field": declared, "fields": ["prediction_labels", *fields],
        "reference_tolerance": tolerance, "reference_versions": reference["run"]["runtime"]["reference_versions"]
        if chain else reference_versions(case), "reference_run": reference_id,
        "reference_archive_sha256": reference["sha256"],
        "effective_input_raw_f64le_sha256": effective, "builds": builds,
        "native_probe_sha256": pipeline["runtime"]["native_probe_sha256"],
        "native_library_sha256": {build: run["runtime"]["native_library_sha256"] for build, run in direct.items()},
        "cpp_pipeline_archive_sha256": sha(archive), "cpp_pipeline_exact_replay": exact,
        "comparisons": [{key: check[key] for key in ("comparison_kind", "left", "right", "tolerance",
                                                      "max_absolute_difference", "status", "fields")}
                        for check in checks],
    }
    write_json(out / "native-cpp.json", summary)
    return summary


def attach(preview: Path, measured: Path, out: Path) -> int:
    """Copy a staged preview and record each direct C++ receipt beside its qualification case."""
    index = json.loads((preview / "index.json").read_bytes())
    work = out.with_name(out.name + ".tmp")
    copy = os.link if preview.stat().st_dev == out.parent.stat().st_dev else shutil.copy2
    shutil.copytree(preview, work, copy_function=copy)
    attached = 0
    for summary_path in sorted(measured.glob("*/native-cpp.json")):
        summary = json.loads(summary_path.read_bytes())
        method, scenario = summary["method_id"], summary["scenario"]
        cases = {case["id"]: case for case in index[method]["cases"]}
        case = cases.get(f"{scenario}-matched-routes") or cases[scenario]
        identifier = case["id"]
        receipt = summary_path.parent / "evidence" / "comparison-index.json"
        (source,) = json.loads(receipt.read_bytes())["cases"]
        if case.get("kind") != "classification" or "directControls" in case:
            raise ValueError(f"{method}/{identifier}: expected a classification case without direct evidence")
        relative = Path(method) / identifier / "native-cpp" / "direct-receipt.json"
        (work / relative).parent.mkdir(parents=True, exist_ok=True)
        with receipt.open("rb") as source_file, (work / relative).open("xb") as target:
            shutil.copyfileobj(source_file, target)
        case["directControls"] = {
            "receipt": relative.as_posix(), "sha256": sha(work / relative),
            "referenceArchiveSha256": sha(preview / case["reference"]),
            "comparisons": [{key: row[key] for key in ("comparison_kind", "left", "right", "status")}
                            for row in source["comparisons"] if row["left"].startswith("cli-cpp-")],
        }
        attached += 1
    # The copy hard-links the preview's files: rewrite the index as a new file, never through the link.
    (work / "index.json").unlink()
    write_json(work / "index.json", index)
    work.rename(out)
    print(json.dumps({"attached": attached, "preview": str(out)}))
    return int(not attached)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, help="full/ of run_matched_classification_routes")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runner", type=Path, help="n4m_standalone_role_runner of the candidate")
    parser.add_argument("--core-sdk", type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--revision")
    parser.add_argument("--case", action="append", help="Case directory name (default: every case)")
    parser.add_argument("--build", nargs=2, action="append", metavar=("PROFILE", "LIBRARY"))
    parser.add_argument("--reference-chain", type=Path,
                        help="Preview or reference-chain output containing the selected R reference")
    parser.add_argument("--attach-preview", type=Path, help="Staged preview to copy with the direct receipts")
    parser.add_argument("--measured", type=Path, help="--out of an earlier measurement, for --attach-preview")
    args = parser.parse_args()
    if args.reference_chain:
        args.reference_chain = args.reference_chain.resolve(strict=True)
    if args.out.exists():
        parser.error("--out must be a new directory")
    if args.attach_preview:
        if not args.measured:
            parser.error("--attach-preview requires --measured")
        return attach(args.attach_preview.resolve(strict=True), args.measured.resolve(strict=True),
                      args.out.resolve())
    if not (args.cohort and args.runner and args.core_sdk and args.revision and args.build):
        parser.error("--cohort, --runner, --core-sdk, --revision and --build are required to measure")
    builds = dict(args.build)
    if PORTABLE not in builds or set(builds) - set(BUILDS) or len(builds) != len(args.build):
        parser.error("Provide the portable build and each other CPU build at most once")
    runner = args.runner.resolve(strict=True)
    runners = {build: runner_for(runner, Path(library).resolve(strict=True), build, args.revision)
               for build, library in builds.items()}
    if Path(os.environ.get("N4M_LIB_PATH", "")).resolve() != Path(runners[PORTABLE]["library"]):
        parser.error("Set N4M_LIB_PATH to the portable library")
    cases = sorted(path for path in args.cohort.iterdir() if (path / "routes.json").is_file()
                   and (not args.case or path.name in args.case))
    if not cases:
        parser.error("No matched classifier case")
    args.out.mkdir(parents=True)
    summaries = [measure_case(args, case_dir, runners) for case_dir in cases]
    counts = {}
    for summary in summaries:
        for row in summary["comparisons"]:
            counts.setdefault(row["comparison_kind"], {"pass": 0, "fail": 0})[row["status"]] += 1
    report = {"revision": args.revision, "runner_sha256": sha(runner), "cases": len(summaries),
              "comparisons": counts, "exact_pipeline_replays": sum(s["cpp_pipeline_exact_replay"] for s in summaries)}
    write_json(args.out / "summary.json", report)
    print(json.dumps(report, indent=2))
    failed = any(row["status"] != "pass" for summary in summaries for row in summary["comparisons"])
    return int(failed or report["exact_pipeline_replays"] != len(summaries))


if __name__ == "__main__":
    sys.exit(main())
