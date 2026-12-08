# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay stock diagnostic calls on the exact inputs of a declared boundary case."""

import argparse
import copy
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding import adjustment_evidence, mdatools_monitoring
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    compare_diagnostic_outputs,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.reference_identity_proof import read_sealed
from benchmarks.cross_binding.sdk_diagnostic_supplements import (
    EXACT_SHAP_REFERENCE,
    SHAP,
)

FIELD = "diagnosticExternalBoundaryRuns"
DIRECT_FIELD = "standaloneDiagnosticBoundaryRuns"
DIRECT_SCHEMA = "nirs4all-methods.standalone-diagnostic-boundaries.v1"
DIRECT_FILENAME = "standalone-boundaries.json"
DENSITY = "diagnostics.local_density"
PRESS = "diagnostics.approximate_press"
ONE_SE = "diagnostics.model_selection"
LOF = "sklearn.neighbors.LocalOutlierFactor"
SKLEARN_PRESS = "sklearn.cross_decomposition.PLSRegression"
R_PRESS = "pls::plsr"
R_ONE_SE = "pls::selectNcomp"
PROFILES = {
    DENSITY: {"identical-unavailable": (LOF,)},
    PRESS: {name: (SKLEARN_PRESS, R_PRESS) for name in ("two-observations-5.0", "two-observations--7.0")},
    ONE_SE: {name: (R_ONE_SE,) for name in ("earlier-within-one-se", "best-means-tied")},
    SHAP: {name: (EXACT_SHAP_REFERENCE,) for name in ("three-feature-exact_shap", "three-feature-kernel_shap",
                                                      "additive-permutation")},
}
MDATOOLS_METHODS = (mdatools_monitoring.DIAGNOSTICS, mdatools_monitoring.METHOD)
STANDALONE_METHODS = (*PROFILES, *adjustment_evidence.ADJUSTMENTS, *MDATOOLS_METHODS)
BOUNDARY_CALLS = {LOF: f"{LOF}.fit", SKLEARN_PRESS: f"{SKLEARN_PRESS}.fit"}
CALLS = {**BOUNDARY_CALLS, EXACT_SHAP_REFERENCE: "shap.ExactExplainer.__call__"}
PACKAGES = {LOF: "scikit-learn", SKLEARN_PRESS: "scikit-learn", R_PRESS: "pls", R_ONE_SE: "pls",
            EXACT_SHAP_REFERENCE: "shap"}
IDS = {LOF: "sklearn-lof", SKLEARN_PRESS: "sklearn-pls", R_PRESS: "r-plsr", R_ONE_SE: "r-select-ncomp",
       EXACT_SHAP_REFERENCE: "shap-exact-explainer"}
DRIVER = Path(__file__).with_name("qualification_drivers") / "diagnostic_external_boundaries.R"
INT_FIELDS = {"local_density_status", "refused_calls"}


def python_call(implementation, arrays, params):
    """Measure the stock call. Accept only the refusal declared for the given training shape."""
    data = arrays["X"]
    if implementation == LOF:
        from sklearn.neighbors import LocalOutlierFactor

        model = LocalOutlierFactor(n_neighbors=len(data) - 1).fit(data)
        lof = -model.negative_outlier_factor_
        if not np.isfinite(lof).all():
            raise ValueError("The stock LOF call did not produce finite training factors")
        return {"local_density_status": np.zeros(len(lof), dtype=np.int64), "lof": lof}, {}

    from sklearn.cross_decomposition import PLSRegression

    messages = []
    for row, y in zip(data, arrays["target"], strict=True):
        try:
            PLSRegression(n_components=params["max_components"], scale=False).fit(row[None, :], np.array([y]))
        except ValueError as error:
            if "a minimum of 2 is required by PLSRegression" not in str(error):
                raise
            messages.append(str(error))
    if len(messages) != len(data):
        raise ValueError("The stock PLS estimator accepted a singleton fold")
    return {"refused_calls": np.ones(len(messages), dtype=np.int64)}, {"external_refusals": messages}


def alternative(source, implementation):
    """Retain the archived settings and identify the stock diagnostic the host calls."""
    original = source["recipe"]
    step = copy.deepcopy(original["pipeline"][0])
    method, label = step["entry"], step["label"]
    if implementation not in PROFILES.get(method, {}).get(label, ()):
        raise ValueError(f"{method}/{label}: undeclared stock comparison")
    step["implementation"] = implementation
    recipe = {**original, "pipeline": [step]}
    if implementation not in CALLS:
        recipe.update(language="R", engine="nirs4all-r-sdk")
        step["operator"] = implementation
    return recipe


def measure(source, recipe, rscript, work, *, direct=False):
    step = recipe["pipeline"][0]
    implementation = step["implementation"]
    if recipe["language"] == "Python":
        from benchmarks.cross_binding.run_diagnostic_qualification import (
            decode_tensor,
            evaluate_diagnostic,
            primary_roles,
            runtime,
            sdk_run,
        )
        from benchmarks.cross_binding.sdk_execution_attestation import attestation_for

        if direct:
            from time import perf_counter

            from threadpoolctl import threadpool_limits

            dataset = source["dataset"]
            arrays = {key: decode_tensor(tensor) for key, tensor in dataset.get("auxiliary", {}).items()}
            for partition, (x, y) in primary_roles(step["entry"], step["label"]).items():
                arrays[x] = decode_tensor(dataset[partition]["x"])
                if y is not None:
                    arrays[y] = decode_tensor(dataset[partition]["y"])
            with threadpool_limits(limits=1):
                start = perf_counter()
                output = evaluate_diagnostic(step, arrays, dataset)
                elapsed = (perf_counter() - start) * 1000
            return output, {"python": platform.python_version(), "library": PACKAGES[implementation],
                            "library_version": importlib.metadata.version(PACKAGES[implementation]),
                            "elapsed_ms": elapsed, "entrypoint": CALLS[implementation]}

        output, route, elapsed = sdk_run(source["dataset"], recipe)
        return output, {**runtime(), **attestation_for(route), "route": route,
                        "library": PACKAGES[implementation],
                        "library_version": importlib.metadata.version(PACKAGES[implementation]),
                        "elapsed_ms": elapsed, "timing_scope": "One nirs4all.run call through the diagnostic controller"}
    request = work / "boundary.json"
    write_json(request, {"dataset": source["dataset"], "step": step, "mode": "direct" if direct else "sdk"})
    process = subprocess.run([rscript, "--vanilla", DRIVER, request], check=False, capture_output=True, timeout=120)
    if process.returncode:
        raise ValueError(process.stderr.decode().strip())
    observed = json.loads(process.stdout)
    messages = observed["messages"]
    return ({"name": "diagnostic", "kind": "diagnostic_fields", "operation": step["entry"],
             "fields": {"refused_calls": {"dtype": "int64", "shape": [len(messages)], "values": [1] * len(messages)}},
             "external_refusals": messages},
            {**observed["runtime"], "driver_sha256": hashlib.sha256(DRIVER.read_bytes()).hexdigest()})


def difference(implementation, output, primary):
    """Return a measured count of availability differences or refusals and its interpretation."""
    if implementation == LOF:
        scores = output["fields"]["lof"]
        statuses = primary["fields"]["local_density_status"]["values"]
        actual = output["fields"]["local_density_status"]["values"]
        if scores["values"] != [1] * len(statuses) or actual != [0] * len(statuses) or statuses != [4] * len(statuses):
            raise ValueError("The measured local-density boundary has changed")
        return ("Rows with different LOF availability", len(statuses),
                ("The stock estimator regularizes zero reachability distances and returns 1 for every row. "
                 "The exact ratio is undefined on this dataset, so n4m reports the undefined-density status."))
    messages = output["external_refusals"]
    refused = output["fields"]["refused_calls"]["values"]
    expected, reason = {
        SKLEARN_PRESS: ("a minimum of 2 is required by PLSRegression",
                        "Scikit-learn requires at least two training observations."),
        R_PRESS: ("Invalid number of components, ncomp",
                  "R pls cannot fit a positive component count on one training observation."),
        R_ONE_SE: ("$ operator is invalid for atomic vectors",
                   "R pls requires a fitted model with cross-validation predictions. This operation receives fold RMSE."),
    }[implementation]
    count = 1 if implementation == R_ONE_SE else 2
    if refused != [1] * count or len(messages) != count or not all(expected in message for message in messages):
        raise ValueError(f"{implementation}: recorded calls did not produce the declared input refusal")
    return ("External calls refused", count, reason)


def library_rows(root, method, case, sdk, node):
    """Open the paired inputs and actual stock runs, then reconstruct their matrix rows."""
    evidence = case[FIELD]
    yaml = root / "runtime/yaml/index.js"
    operands = [case["native"], case["reference"]] if method == SHAP else [case["native"]]
    source, *records = read_archives(
        [root / path for path in [*operands, *(row["archive"] for row in evidence)]], sdk, node,
        packaged_yaml=yaml if yaml.is_file() else None,
    )
    label = source["recipe"]["pipeline"][0]["label"]
    profiles = PROFILES[method][label]
    reference = records.pop(0) if method == SHAP else source
    if reference["datasetSha256"] != source["datasetSha256"]:
        raise ValueError(f"{case['id']}: different diagnostic inputs")
    baseline, = reference["result"]["outputs"]
    rows, links = [], []
    for implementation, saved, record in zip(profiles, evidence, records, strict=True):
        run = record["run"]
        runtime = run["runtime"]
        relative = f"{method}/{case['id']}/libraries/{IDS[implementation]}.n4a"
        if (saved != {"archive": relative, "sha256": record["sha256"], "coldReplay": True}
                or (run["method"], run["scenario"], run["mode"], run["role"]) !=
                (method, case["id"], "in-n4a", "third_party")
                or record["recipe"] != alternative(source, implementation)
                or record["datasetSha256"] != source["datasetSha256"]
                or runtime["dataset_sha256"] != source["datasetSha256"]
                or runtime["source_archive_sha256"] != source["sha256"]
                or runtime["library"] != PACKAGES[implementation] or not runtime["library_version"]):
            raise ValueError(f"{case['id']}/{implementation}: the stock SDK run has different provenance")
        if implementation in CALLS:
            attestation = runtime["execution_attestation"]
            package = attestation["packages"][PACKAGES[implementation]]
            if (runtime["entrypoint"] != "nirs4all.run" or runtime["route"]["operation"] != "run"
                    or not package["record_verified"]
                    or package["version"] != runtime["library_version"]
                    or attestation["callables"] != {CALLS[implementation]: 2 if implementation == SKLEARN_PRESS else 1}):
                raise ValueError(f"{case['id']}: the Python SDK did not call the pinned stock function")
        elif runtime["entrypoint"] != "nirs4all::nirs4all_fit" or not runtime.get("driver_sha256"):
            raise ValueError(f"{case['id']}: the R SDK did not execute the stock comparison")
        output, = record["result"]["outputs"]
        measured = {"name": runtime["library"], "symbol": implementation, "version": runtime["library_version"],
                    "language": record["recipe"]["language"], "status": "measured"}
        if implementation == EXACT_SHAP_REFERENCE:
            fields = compare_diagnostic_outputs(output, baseline)
            measured.update(symbol="shap.ExactExplainer", referenceCheck="pass" if all(
                field["status"] == "pass" for field in fields) else "fail",
                referenceDelta={"metric": "Maximum absolute diagnostic difference",
                                "value": max(field["max_absolute_error"] for field in fields)},
                note="Exact SHAP with the archived predictor, empirical background and query rows.")
        else:
            metric, value, note = difference(implementation, output, baseline)
            measured.update(referenceCheck="informational", externalWarning=True,
                            referenceDelta={"metric": metric, "value": value}, note=note)
        rows.append(measured)
        links.append({"label": f"{implementation} SDK archive", "path": relative, "sha256": record["sha256"]})
    return rows, links


def r_cohort_library_row(row, method):
    """Use the called R function name in both direct and pipeline displays."""
    if method in {"diagnostics.bh_adjust", "diagnostics.holm_adjust"}:
        return {**row, "name": "stats", "symbol": "stats::p.adjust",
                "note": f'{row["name"]}. {row.get("note", "")}'.strip()}
    if method == "aom_pop.aom_chain_scores":
        return {**row, "name": "base R", "symbol": "Fold-local centered ridge",
                "note": f'{row["name"]}. {row.get("note", "")}'.strip()}
    return row


def standalone_rows(root, method, case, rows, links, revision):
    """Project freshly executed stock boundaries tied to the same portable experiment."""
    from benchmarks.cross_binding import standalone_diagnostic_bindings as direct

    path = (root / case[DIRECT_FIELD]).resolve()
    if path != root / method / case["id"] / DIRECT_FILENAME:
        raise ValueError("the standalone diagnostic boundary path differs")
    record = json.loads(path.read_bytes())
    identity, _, portable = direct.operands(root, method, case, revision)
    if record["schema"] != DIRECT_SCHEMA or record["identity"] != identity:
        raise ValueError("the standalone diagnostic boundaries used another experiment")
    by_path = dict(zip((link["path"] for link in links), rows, strict=True))
    result = []
    for relative, observed in record["libraries"].items():
        archived = read_sealed(root / relative)
        if (archived["sha256"] != observed["archiveSha256"] or archived["dataset_sha256"] != identity["datasetSha256"]
                or archived["result"]["outputs"] != [observed["output"]]):
            raise ValueError("the standalone stock call differs from its sealed SDK execution")
        measured = {**by_path[relative], "milliseconds": observed["milliseconds"]}
        if method in MDATOOLS_METHODS:
            profile = archived["recipe"]["pipeline"][0]["profile"]
            measured["comparisonProfile"] = "Adapted · one PLS component" if profile == "adapted" else "Stock"
        if "languageVersion" in observed:
            pinned = archived["run"]["runtime"]
            if (observed["languageVersion"] != pinned.get("R", pinned.get("language_version"))
                    or observed["libraryVersion"] != pinned.get("stats_version", pinned.get("library_version"))):
                raise ValueError("the standalone R runtime differs from its pipeline")
            fields = compare_diagnostic_outputs(observed["output"], portable)
            passed = all(field["status"] == "pass" for field in fields)
            warning = measured.get("externalWarning") and measured.get("note")
            measured.update(referenceCheck="pass" if passed else "informational" if warning else "fail",
                            referenceDelta={"metric": "Maximum absolute diagnostic difference",
                                            "value": max(field["max_absolute_error"] for field in fields)})
        result.append(measured)
    return result


def _adjustment_observation(method, archive, rscript):
    _, adjustment, _ = adjustment_evidence.ADJUSTMENTS[method]
    step, = archive["recipe"]["pipeline"]
    if step["implementation"] != f'stats::p.adjust(method = "{adjustment}")':
        raise ValueError("The archive used a different p-value adjustment")
    values = archive["dataset"]["fit"]["x"]["values"]
    versions, milliseconds, actual = adjustment_evidence.observe_adjustment(values, adjustment, rscript)
    language_version, library_version = versions.split()
    [template] = archive["result"]["outputs"]
    output = {**template, "fields": {"adjusted_probabilities": {
        **template["fields"]["adjusted_probabilities"], "values": actual.tolist(),
    }}}
    return output, {"languageVersion": language_version, "libraryVersion": library_version,
                    "milliseconds": float(np.median(milliseconds))}


def _mdatools_observation(archive, rscript, work, cache):
    step, = archive["recipe"]["pipeline"]
    key = archive["dataset_sha256"], json.dumps(step["parameters"], sort_keys=True)
    if key not in cache:
        request = work / "monitoring.json"
        write_json(request, {"dataset": archive["dataset"], "parameters": step["parameters"], "mode": "direct"})
        cache[key] = mdatools_monitoring.measure(rscript, request)
    observation = cache[key]
    runtime = observation["runtime"]
    if runtime["entrypoint"] != "mdatools::pls":
        raise ValueError("The direct R script did not call stock mdatools")
    [template] = archive["result"]["outputs"]
    return mdatools_monitoring.result(observation[step["profile"]], template), {
        "languageVersion": runtime["language_version"], "libraryVersion": runtime["library_version"],
        "milliseconds": runtime["elapsed_ms"],
    }


def standalone(args):
    """Execute every recorded stock boundary in the selected language without fitting an SDK pipeline."""
    from benchmarks.cross_binding import standalone_diagnostic_bindings as direct

    root = args.preview.resolve(strict=True)
    out = args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError("the standalone output must be outside the sealed evidence directory")
    out.mkdir()
    index = json.loads((root / "index.json").read_bytes())
    measured, refused = 0, []
    with TemporaryDirectory() as work:
        cache = {}
        for method in args.method or STANDALONE_METHODS:
            if method not in index:
                continue
            for case in index[method]["cases"]:
                runs = case.get(FIELD) or case.get(mdatools_monitoring.FIELD) or (
                    case.get("libraryArchives") if method in adjustment_evidence.ADJUSTMENTS else None)
                if not runs:
                    continue
                identity, _, _ = direct.operands(root, method, case, args.revision)
                observations = {}
                for link in runs:
                    relative = link.get("archive") or link["path"]
                    archive_path = (root / relative).resolve()
                    if not archive_path.is_relative_to(root):
                        raise ValueError(f"{method}/{case['id']}: external archive leaves the preview")
                    archive = read_sealed(archive_path)
                    recipe, pinned = archive["recipe"], archive["run"]["runtime"]
                    if (recipe["language"] != args.language
                            or (args.language == "Python" and pinned.get("python") != platform.python_version())):
                        continue
                    try:
                        if method in adjustment_evidence.ADJUSTMENTS:
                            actual, timing = _adjustment_observation(method, archive, args.rscript)
                        elif method in MDATOOLS_METHODS:
                            actual, timing = _mdatools_observation(archive, args.rscript, Path(work), cache)
                        else:
                            actual, runtime = measure(archive, recipe, args.rscript, Path(work), direct=True)
                            if any(runtime.get(key) != pinned[key] for key in
                                   ("library", "library_version", "language_version", "python") if key in pinned):
                                raise ValueError("The standalone diagnostic used a different library or language")
                            timing = {"milliseconds": runtime["elapsed_ms"]}
                        if "languageVersion" in timing and (
                            timing["languageVersion"] != pinned.get("R", pinned.get("language_version"))
                            or timing["libraryVersion"] != pinned.get("stats_version", pinned.get("library_version"))
                        ):
                            raise ValueError("The standalone R diagnostic used a different library or language")
                        if ((link.get("sha256") and archive["sha256"] != link["sha256"])
                                or archive["dataset_sha256"] != identity["datasetSha256"]
                                or archive["run"]["method"] != method or archive["run"]["scenario"] != case["id"]
                                or archive["run"]["mode"] != "in-n4a"
                                or archive["result"]["outputs"] != [actual]):
                            raise ValueError("the standalone stock library, inputs or output differ from its sealed run")
                        observations[relative] = {"archiveSha256": archive["sha256"], "output": actual,
                                                  **timing}
                        measured += 1
                    except (KeyError, OSError, RuntimeError, subprocess.SubprocessError, TypeError, ValueError) as error:
                        refused.append({"case": f"{method}/{case['id']}", "archive": relative, "reason": str(error)})
                if observations:
                    folder = out / method / case["id"]
                    folder.mkdir(parents=True)
                    write_json(folder / DIRECT_FILENAME, {"schema": DIRECT_SCHEMA, "identity": identity,
                                                        "libraries": observations})
    result = {"measured": measured, "refused": refused}
    write_json(out / "summary.json", result)
    print(json.dumps(result))
    return int(bool(refused) or not measured)


def replay(args):
    """Re-execute a saved result in a fresh SDK process."""
    from benchmarks.cross_binding.run_r_diagnostic_cohort import read_verified

    record = read_verified(args.replay, args.core_sdk, args.node)
    if record["run"]["role"] != "third_party":
        raise ValueError(f"{args.replay}: expected a stock diagnostic run")
    with TemporaryDirectory(prefix="diagnostic-boundary-replay-") as directory:
        output, runtime = measure(record, record["recipe"], args.rscript, Path(directory))
    expected_runtime = record["run"]["runtime"]
    if ([output] != record["result"]["outputs"]
            or any(runtime[key] != expected_runtime[key] for key in ("library", "library_version", "entrypoint"))):
        raise ValueError(f"{args.replay}: fresh SDK replay changed the boundary")


def qualify(args):
    """Run each stock pipeline twice and save results only after an exact cold replay."""
    from benchmarks.cross_binding.run_r_diagnostic_cohort import read_verified

    catalog = json.loads((args.preview / "index.json").read_bytes())
    args.out.mkdir()
    methods = {}
    with TemporaryDirectory(prefix="diagnostic-boundaries-") as directory:
        work = Path(directory)
        for method, profiles in PROFILES.items():
            if args.method and method not in args.method:
                continue
            entry = methods[method] = catalog[method]
            shutil.copytree(args.preview / method, args.out / method)
            for case in entry["cases"]:
                source = read_verified(args.preview / case["native"], args.core_sdk, args.node)
                label = source["recipe"]["pipeline"][0]["label"]
                if label not in profiles:
                    continue
                runs = []
                for implementation in profiles[label]:
                    recipe = alternative(source, implementation)
                    output, runtime = measure(source, recipe, args.rscript, work)
                    runs.append({"id": IDS[implementation], "mode": "in-n4a", "role": "third_party", "recipe": recipe,
                                 "outputs": [output], "runtime": {**runtime, "dataset_sha256": source["datasetSha256"],
                                                                 "source_archive_sha256": source["sha256"]}})
                sealed = work / case["id"]
                collect({"method_id": method, "cases": [{"id": case["id"], "inputs": source["dataset"], "runs": runs}]},
                        "diagnostic", sealed, args.core_sdk, args.node)
                target = args.out / method / case["id"] / "libraries"
                target.mkdir(exist_ok=True)
                case[FIELD] = []
                for run in runs:
                    name = f"{run['id']}.n4a"
                    path = target / name
                    shutil.copyfile(sealed / case["id"] / name, path)
                    subprocess.run([sys.executable, "-m", "benchmarks.cross_binding.diagnostic_external_boundaries",
                                    "--replay", str(path), "--core-sdk", str(args.core_sdk),
                                    "--node", args.node, "--rscript", args.rscript], check=True, timeout=180)
                    record, = read_archives([path], args.core_sdk, args.node)
                    case[FIELD].append({"archive": str(path.relative_to(args.out)),
                                        "sha256": record["sha256"], "coldReplay": True})
                library_rows(args.out, method, case, args.core_sdk, args.node)
    write_json(args.out / "index.json", methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--preview", type=Path)
    operation.add_argument("--replay", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", choices=sorted(STANDALONE_METHODS), action="append")
    parser.add_argument("--standalone", action="store_true", help="Run the already sealed boundary calls directly")
    parser.add_argument("--revision", help="Methods revision for standalone qualification")
    parser.add_argument("--language", choices=("Python", "R"), help="Stock language for standalone qualification")
    args = parser.parse_args()
    if args.standalone:
        if not (args.preview and args.out and args.language and args.revision):
            parser.error("--standalone needs --preview, --out, --language and --revision")
        raise SystemExit(standalone(args))
    if args.replay:
        replay(args)
    elif args.out:
        if args.method and any(method not in PROFILES for method in args.method):
            parser.error("Use --standalone for p-value adjustments and mdatools diagnostics")
        qualify(args)
    else:
        parser.error("--preview requires --out")


if __name__ == "__main__":
    main()
