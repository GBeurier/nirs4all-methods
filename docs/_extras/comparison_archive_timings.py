"""Project elapsed times already recorded in the published pipeline archives."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import PurePosixPath
from zipfile import ZipFile

from withdraw_legacy_results import is_legacy


@dataclass
class ArchiveTiming:
    milliseconds: float
    scope: str | None
    role: str | None
    mode: str | None
    dataset: str | None
    host: dict | str | None


def _elapsed(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0


def _read_timing(root, path, method, *, compare_inputs=False):
    if not path:
        return None
    relative = PurePosixPath(path)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".n4a":
        return None
    with ZipFile(root / relative) as archive:
        members = set(archive.namelist())
        if "run.json" not in members or is_legacy(archive):
            return None
        run = json.loads(archive.read("run.json"))
        if run.get("method") != method:
            return None
        runtime = run.get("runtime") or {}
        milliseconds = runtime.get("elapsed_ms")
        scope = runtime.get("timing_scope")
        if not _elapsed(milliseconds):
            if "result.json" not in members:
                return None
            result = json.loads(archive.read("result.json"))
            metrics = result.get("metrics") or {}
            milliseconds = metrics.get("elapsed_ms") if isinstance(metrics, dict) else None
            scope = None
        if not _elapsed(milliseconds):
            return None
        dataset = (sha256(archive.read("dataset.json")).hexdigest()
                   if compare_inputs and "dataset.json" in members else None)
        return ArchiveTiming(milliseconds, scope.strip() if isinstance(scope, str) else None,
                             run.get("role"), run.get("mode"), dataset, runtime.get("timing_host"))


def _linked_rows(scenario, case):
    for key in ("native", "reference"):
        if row := scenario.get(key):
            yield row, case.get(key)
    for key, archive_key in (("variants", "variantArchives"), ("libraries", "libraryArchives")):
        rows = scenario.get(key, [])
        unlinked = [row for row in rows if not row.get("archivePath")]
        links = case.get(archive_key, [])
        if len(unlinked) == len(links):
            for row, link in zip(unlinked, links):
                yield row, link["path"]
        for row in rows:
            if path := row.get("archivePath"):
                yield row, path


def _is_cpp(row):
    return (row.get("executionRoute") == "native_c_abi"
            and row.get("language", "").lower() == "c++"
            and row.get("implementationType") != "binding"
            and (not row.get("implementationType") or row.get("name") == "Portable libn4m"))


def project_archive_timings(root, entries, methods):
    """Attach individual times and identify comparable canonical C++/reference pairs."""
    for method in methods:
        method_id = method["id"]
        cases = {case["id"]: case for case in entries.get(method_id, {}).get("cases", [])}
        for scenario in method.get("pipelineScenarios", []):
            if scenario.get("executed") is False or scenario["id"] not in cases:
                continue
            case = cases[scenario["id"]]
            reference = scenario.get("reference")
            cpp = next((row for row in [scenario.get("native") or {}, *scenario.get("variants", [])]
                        if _is_cpp(row)), None)
            cpp_path = (case.get("cppNative") or {}).get("archive")
            if not cpp_path and cpp is scenario.get("native"):
                cpp_path = case.get("native")
            pair = {}
            for row, path in _linked_rows(scenario, case):
                if _elapsed(row.get("milliseconds")):
                    continue
                compare_inputs = ((row is cpp and path == cpp_path)
                                  or (row is reference and path == case.get("reference")))
                timing = _read_timing(root, path, method_id, compare_inputs=compare_inputs)
                if timing is None:
                    continue
                if row.get("timingComparable") is not False and compare_inputs:
                    pair["cpp" if row is cpp else "reference"] = timing
                row.update(milliseconds=timing.milliseconds, timingSource="archive",
                           statistic="single run", samples=1, timingComparable=False)
                if timing.scope:
                    row["timingScope"] = timing.scope
                else:
                    row.pop("timingScope", None)

            native_time, ref_time = pair.get("cpp"), pair.get("reference")
            if (scenario.get("canonicalReferenceOperand") == "reference" and cpp and reference
                    and not cpp.get("standaloneControl") and not any(reference.get(flag) for flag in
                        ("standaloneControl", "analyticalControl", "referenceOtherVersion"))
                    and native_time and ref_time and ref_time.scope
                    and native_time.scope == ref_time.scope
                    and native_time.dataset and native_time.dataset == ref_time.dataset
                    and native_time.role == "methods" and ref_time.role == "reference"
                    and native_time.mode == ref_time.mode == "in-n4a"
                    and native_time.milliseconds > 0 and ref_time.milliseconds > 0
                    and native_time.host and native_time.host == ref_time.host):
                cpp["timingComparable"] = reference["timingComparable"] = True
