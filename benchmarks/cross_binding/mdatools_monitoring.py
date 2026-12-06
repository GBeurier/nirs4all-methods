# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run and verify the external mdatools PLS calibration and monitoring profiles."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    compare_diagnostic_outputs,
    is_cpp_pipeline_reference,
    read_archives,
    write_json,
)

METHOD = "diagnostics.pls_monitoring"
DIAGNOSTICS = "diagnostics.pls_diagnostics"
FIELD = "mdatoolsMonitoringRuns"
DRIVER = Path(__file__).with_name("qualification_drivers") / "mdatools_monitoring.R"
PROFILES = ("raw", "adapted")
CALL = "mdatools::pls/predict.pls"


def archives(case):
    """Source, C++ reference and recorded stock/adapted archive paths."""
    names = [case["native"], case["cppReference"]["archive"]]
    return [*names, *(row["archive"] for row in case.get(FIELD, ()))]


def run_id(profile):
    return f"r-mdatools-{profile}"


def recipe(params, profile, method=METHOD):
    """Record the exact SIMPLS and diagnostic settings."""
    return {"language": "R", "engine": "nirs4all-r-sdk", "pipeline": [
        {"id": "diagnostic", "operator": CALL if method == METHOD else "mdatools::pls",
         "method": method, "parameters": params,
         "profile": profile, "pls_algorithm": "simpls",
         "t2_scale": "centered_sample_variance" if profile == "adapted" else "package_score_denominator",
         **({"limits": "empirical_type_7" if profile == "adapted" else "ddmoments_extremes"}
            if method == METHOD else {"dmodx": "calibration_residual_variance_rank_one"})},
    ]}


def result(fields, baseline):
    """Encode the measured R values using the comparison contract's named fields."""
    if fields.keys() != baseline["fields"].keys():
        raise ValueError("mdatools returned different monitoring fields")
    typed = {}
    for key, template in baseline["fields"].items():
        value = fields[key]
        typed[key] = {**template, "values": value if isinstance(value, list) else [value]}
    return {**baseline, "fields": typed}


def library_rows(root, case, sdk, node):
    """Recompute the reported deltas from the two sealed external SDK runs."""
    yaml = root / "runtime/yaml/index.js"
    source, cpp, *external = read_archives(
        [root / name for name in archives(case)], sdk, node, packaged_yaml=yaml if yaml.is_file() else None,
    )
    cpp_run = cpp["run"]
    method = source["run"]["method"]
    if (method not in {METHOD, DIAGNOSTICS} or not is_cpp_pipeline_reference(cpp["recipe"], cpp_run)
            or (cpp_run["method"], cpp_run["scenario"]) != (method, case["id"])):
        raise ValueError(f"{case['id']}: mdatools comparison needs the exact C++ SDK reference")
    if cpp["datasetSha256"] != source["datasetSha256"]:
        raise ValueError(f"{case['id']}: C++ monitoring used different inputs")
    params = source["recipe"]["pipeline"][0]["parameters"]
    baseline, = cpp["result"]["outputs"]
    rows, links = [], []
    for profile, metadata, record in zip(PROFILES, case[FIELD], external, strict=True):
        saved = record["run"]
        runtime = saved["runtime"]
        relative = f"{method}/{case['id']}/libraries/{run_id(profile)}.n4a"
        declared = recipe(params, profile, method)
        checks = (
            metadata == {"archive": relative, "sha256": record["sha256"], "coldReplay": True},
            (saved["method"], saved["scenario"], saved["mode"], saved["role"]) ==
                (method, case["id"], "in-n4a", "third_party"),
            record["recipe"] == declared,
            record["datasetSha256"] == cpp["datasetSha256"] == runtime["dataset_sha256"],
            runtime["cpp_reference_sha256"] == cpp["sha256"],
            runtime["source_archive_sha256"] == source["sha256"],
            runtime["sdk"] == "nirs4all-r" and runtime["entrypoint"] == "nirs4all::nirs4all_fit",
            runtime["library"] == "mdatools" and bool(runtime["library_version"]),
        )
        if not all(checks):
            raise ValueError(f"{case['id']}/{profile}: invalid mdatools archive, dataset or replay")
        observed, = record["result"]["outputs"]
        comparisons = compare_diagnostic_outputs(observed, baseline)
        passed = all(row["status"] == "pass" for row in comparisons)
        if profile == "adapted" and not passed:
            raise ValueError(f"{case['id']}: the adapted mdatools outputs do not match C++")
        warning = profile == "raw" and not passed
        note = ("Stock mdatools normalizes squared scores by its PLS eigenvalues and uses "
                "data-driven moment limits. The centered-variance and empirical-quantile profile agrees with C++."
                if warning else
                "Centers the calibration scores when estimating their sample variance and uses type-7 empirical "
                "control limits for the recorded monitoring protocol." if profile == "adapted" else
                "Stock mdatools monitoring distances and its data-driven moment limits.")
        if method == DIAGNOSTICS:
            scale = ("Stock mdatools T² uses the fitted score eigenvalue. The adapted profile uses the centered "
                     "sample variance of those scores." if profile == "raw" else
                     "T² divides squared fitted scores by the centered sample variance.")
            note = f"{scale} DModX is derived from the stock Q values and the calibration residual variance."
        note = f"{note} R {runtime['language_version']} · nirs4all {runtime['sdk_version']}."
        rows.append({"name": "mdatools", "symbol": declared["pipeline"][0]["operator"],
                     "version": runtime["library_version"], "language": "R",
                     "status": "measured", "referenceCheck": "informational" if warning else "pass",
                     "referenceDelta": {"metric": "Maximum absolute field difference",
                                        "value": max(row["max_absolute_error"] for row in comparisons)},
                     "externalWarning": warning, "note": note})
        links.append({"label": f"mdatools {profile} SDK archive", "path": relative, "sha256": record["sha256"]})
    return rows, links


def measure(rscript, request):
    process = subprocess.run([rscript, "--vanilla", DRIVER, request], capture_output=True, timeout=120)
    if process.returncode:
        raise ValueError(process.stderr.decode().strip())
    return json.loads(process.stdout)


def qualify(args):
    method = args.method
    index = json.loads((args.preview / "index.json").read_bytes())[method]
    args.out.mkdir()
    shutil.copytree(args.preview / method, args.out / method)
    digest = hashlib.sha256(DRIVER.read_bytes()).hexdigest()
    with TemporaryDirectory(prefix="mdatools-monitoring-") as directory:
        work = Path(directory)
        for case in index["cases"]:
            source, cpp = read_archives([args.preview / name for name in archives(case)[:2]], args.core_sdk, args.node)
            params = source["recipe"]["pipeline"][0]["parameters"]
            baseline, = cpp["result"]["outputs"]
            request = work / "plan.json"
            write_json(request, {"dataset": source["dataset"], "parameters": params})
            observed = measure(args.rscript, request)
            elapsed_ms = observed["runtime"].pop("elapsed_ms")
            runtime = {**observed["runtime"], "dataset_sha256": source["datasetSha256"],
                       "cpp_reference_sha256": cpp["sha256"], "source_archive_sha256": source["sha256"],
                       "driver_sha256": digest, "geometry": observed["geometry"], "elapsed_ms": elapsed_ms}
            sealed = work / case["id"]
            runs = [{"id": run_id(profile), "mode": "in-n4a", "role": "third_party",
                     "recipe": recipe(params, profile, method),
                     "runtime": runtime, "outputs": [result(observed[profile], baseline)]} for profile in PROFILES]
            collect({"method_id": method, "cases": [{"id": case["id"], "inputs": source["dataset"], "runs": runs}]},
                    "diagnostic", sealed, args.core_sdk, args.node)
            target_dir = args.out / method / case["id"] / "libraries"
            target_dir.mkdir(exist_ok=True)
            paths = [target_dir / f"{run_id(profile)}.n4a" for profile in PROFILES]
            for path in paths:
                shutil.copyfile(sealed / case["id"] / path.name, path)
            replay = measure(args.rscript, request)
            replay["runtime"].pop("elapsed_ms")
            if replay != observed:
                raise ValueError(f"{case['id']}: fresh mdatools SDK execution changed archived fields or provenance")
            case[FIELD] = [{"archive": str(path.relative_to(args.out)),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "coldReplay": True} for path in paths]
            library_rows(args.out, case, args.core_sdk, args.node)
    write_json(args.out / "index.json", {method: index})
    print(f"Sealed and cold-replayed {len(index['cases']) * len(PROFILES)} mdatools comparisons")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("preview", "core-sdk", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--method", choices=(METHOD, DIAGNOSTICS), default=METHOD)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--node", default="node")
    qualify(parser.parse_args())


if __name__ == "__main__":
    main()
