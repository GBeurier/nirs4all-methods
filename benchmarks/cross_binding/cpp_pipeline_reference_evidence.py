# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and project an SDK pipeline reference executed by the standalone C++ probe."""

from itertools import islice

from benchmarks.cross_binding.matched_route_evidence import edge
from benchmarks.cross_binding.pipeline_qualification import (
    graph_shape,
    is_cpp_pipeline_reference,
    read_archives,
)


def _project(method, case, scenario, primary, reference, revision):
    runtime = reference["run"]["runtime"]
    source = primary["run"]["runtime"]
    recipe = reference["recipe"]
    if (
        not is_cpp_pipeline_reference(recipe, reference["run"])
        or reference["run"]["method"] != method or primary["run"]["method"] != method
        or reference["run"]["scenario"] != primary["run"]["scenario"]
        or source.get("library_revision") != revision or runtime.get("library_revision") != revision
        or runtime["native_library_sha256"] != source["native_library_sha256"]
        or primary["sha256"] != runtime["source_archive_sha256"]
        or runtime["source_archive_sha256"] != case["cppReference"]["sourceArchiveSha256"]
        or reference["datasetSha256"] != primary["datasetSha256"] or runtime["dataset_sha256"] != primary["datasetSha256"]
        or graph_shape(primary["recipe"], "transform") != graph_shape(recipe, "transform")
        or primary["recipe"]["pipeline"][0]["params"] != recipe["pipeline"][0]["params"]
    ):
        raise ValueError(f"{method}/{case['id']}: C++ reference has different source, inputs or pipeline")
    comparison = edge({"binding": primary["result"], "reference": reference["result"]},
                      "binding", "reference", "pipeline_vs_native_cpp", {"atol": 0.0, "rtol": 0.0})
    if comparison != case["cppReference"]["comparison"]:
        raise ValueError(f"{method}/{case['id']}: C++ reference comparison differs from its archives")
    native = scenario["native"]
    case["scientificControl"] = {"archive": case["reference"], "comparison": case["comparison"]}
    case["reference"] = case["cppReference"]["archive"]
    case.pop("standaloneControl", None)
    case["tolerance"] = 0.0
    case.pop("relativeTolerance", None)
    delta = {"metric": "Max absolute spectral difference", "value": comparison["max_abs_error"], "tolerance": 0.0}
    case["comparison"] = {"metric": delta["metric"], "value": delta["value"], "status": comparison["status"]}
    scenario["reference"] = {"name": "n4m", "language": "C++", "executionHost": recipe["language"],
                             "symbol": method, "version": runtime["library_version"], "status": "measured",
                             "executionRoute": "native_c_abi"}
    scenario["status"] = native["referenceCheck"] = comparison["status"]
    native["referenceDelta"] = delta
    for row in [*scenario["variants"], *scenario["libraries"]]:
        row.pop("referenceCheck", None)
        row.pop("referenceDelta", None)
    scenario["basisNote"] = "The SDK pipeline executed the portable C++ executable on its calibration and held-out rows."


def apply_cpp_pipeline_references(root, entries, revision):
    """Keep the original scientific control and install verified C++ reference operands."""
    jobs = []
    sdk = root / "runtime/core/src/index.js"
    yaml = root / "runtime/yaml/index.js"
    for method, entry in entries.items():
        scenarios = {row["id"]: row for row in entry["scenarios"]}
        for case in entry["cases"]:
            if case.get("cppReference"):
                jobs.append((method, case, scenarios[case["id"]]))
    pending = iter(jobs)
    while batch := list(islice(pending, 8)):
        paths = []
        for method, case, _ in batch:
            for name in (case["native"], case["cppReference"]["archive"]):
                path = (root / name).resolve()
                if not path.is_relative_to(root) or path.suffix != ".n4a":
                    raise ValueError(f"{method}/{case['id']}: invalid SDK archive path {name}")
                paths.append(path)
        records = read_archives(paths, sdk, "node", packaged_yaml=yaml)
        for (method, case, scenario), primary, reference in zip(batch, records[::2], records[1::2], strict=True):
            _project(method, case, scenario, primary, reference, revision)
