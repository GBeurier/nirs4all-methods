"""Expose audited run evidence in the browser's comparison rows."""

from pathlib import PurePosixPath

from benchmarks.cross_binding.mdatools_monitoring import (
    DIAGNOSTICS,
    METHOD,
    PROFILES,
    run_id,
)
from benchmarks.cross_binding.sdk_cpu_build_evidence import LABELS, measurement

MDATOOLS_PROFILES = {"raw": "Stock", "adapted": "Adapted · one PLS component"}
REFERENCE_SCOPE = {
    DIAGNOSTICS: (
        "n4m C++ is the baseline for the full diagnostic operation. The mdatools profile "
        "covers one PLS component with the same X and y preprocessing. The adapter uses the "
        "centered variance of the calibration scores for T² and derives DModX from Q. "
        "Stock mdatools uses the fitted score eigenvalue instead."
    ),
    METHOD: (
        "n4m C++ is the baseline for the full monitoring operation. The mdatools profile "
        "covers one PLS component with the same X and y preprocessing. The adapter uses the "
        "centered calibration-score variance and empirical limits. Stock mdatools uses "
        "the score eigenvalue and moment-based control limits."
    ),
}


def mdatools_profile(path):
    """Distinguish the raw and adapted runs even when their callable and version coincide."""
    stem = PurePosixPath(path).stem
    return next((MDATOOLS_PROFILES[profile] for profile in PROFILES if stem == run_id(profile)), None)


def _build_row(build, claim, case):
    comparison = claim["comparison"]
    kind = comparison.get("kind")
    if kind:
        delta, note = measurement(kind, comparison)
    else:
        delta = {key: comparison[key] for key in ("metric", "value", "tolerance")}
        note = ""
    return {
        "name": f"{LABELS.get(build, build)} build",
        "language": "C++",
        "executionHost": case["language"],
        "implementationType": "build",
        "status": "measured",
        "nativeCheck": comparison["status"],
        "nativeDelta": delta,
        "archivePath": claim["archive"],
        "note": "The audited build was executed with the same pipeline and inputs as the comparison run. "
                "The numerical result does not attest library backend dispatch." + (f" {note}" if note else ""),
    }


def _browser_scenario(scenario, case, audit):
    variants = list(scenario["variants"])
    displayed = {link["path"]: i for i, link in enumerate(case.get("variantArchives", ()))}
    builds = audit.get("compute", {})
    for claim in case.get("buildConformance", ()):
        build = claim["build"]
        cell = builds.get(build, {})
        if (cell.get("archive") != claim["archive"] or cell.get("verdict") != claim["comparison"]["status"]
                or cell.get("status") not in {"covered", "comparison_not_accepted"}):
            continue
        if claim["archive"] not in displayed:
            variants.append(_build_row(build, claim, case))
        else:
            index = displayed[claim["archive"]]
            if not variants[index].get("nativeDelta"):
                variants[index] = {**variants[index], "nativeDelta": _build_row(build, claim, case)["nativeDelta"]}

    libraries = scenario["libraries"]
    if case.get("mdatoolsMonitoringRuns"):
        libraries = [
            {**row, "comparisonProfile": profile} if (profile := mdatools_profile(link["path"])) else row
            for row, link in zip(libraries, case["libraryArchives"], strict=True)
        ]
    return {**scenario, "libraries": libraries, "variants": variants,
            **({"recordedComparator": True} if audit.get("qualifying") else {})}


def expose_audited_comparisons(methods, entries, matrix):
    """Enrich browser rows while preserving the separately sealed SDK index."""
    for method in methods:
        identifier = method["id"]
        entry = entries.get(identifier)
        if entry is None:
            continue
        if identifier in REFERENCE_SCOPE and method.get("canonicalReference", {}).get("kind") == "native":
            method["referenceExplanation"] = REFERENCE_SCOPE[identifier]
        scopes = {row["id"]: row for row in matrix["methods"][identifier]["scopes"]}
        cases = {case["id"]: case for case in entry["cases"]}
        method["scenarios"] = [
            {**scenario, "recordedComparator": True}
            if ((scope := scopes.get(scenario.get("pairedPipelineCase")))
                and scope.get("qualifying") and scope.get("dataset_sha256")
                and scope["dataset_sha256"] == scenario.get("pairedDatasetSha256")) else scenario
            for scenario in method["scenarios"]
        ]
        method["pipelineScenarios"] = [
            _browser_scenario(scenario, cases[scenario["id"]], scopes.get(scenario["id"], {}))
            if scenario["id"] in cases else scenario for scenario in method["pipelineScenarios"]
        ]
