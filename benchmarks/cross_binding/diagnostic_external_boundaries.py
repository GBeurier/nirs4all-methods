# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay stock diagnostic calls on the exact inputs of a declared boundary case."""

import argparse
import copy
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    compare_diagnostic_outputs,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.sdk_diagnostic_supplements import (
    EXACT_SHAP_REFERENCE,
    SHAP,
)

FIELD = "diagnosticExternalBoundaryRuns"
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


def measure(source, recipe, rscript, work):
    step = recipe["pipeline"][0]
    implementation = step["implementation"]
    if recipe["language"] == "Python":
        from benchmarks.cross_binding.run_diagnostic_qualification import (
            runtime,
            sdk_run,
        )
        from benchmarks.cross_binding.sdk_execution_attestation import attestation_for

        output, route, elapsed = sdk_run(source["dataset"], recipe)
        return output, {**runtime(), **attestation_for(route), "route": route,
                        "library": PACKAGES[implementation],
                        "library_version": importlib.metadata.version(PACKAGES[implementation]),
                        "elapsed_ms": elapsed, "timing_scope": "One nirs4all.run call through the diagnostic controller"}
    request = work / "boundary.json"
    write_json(request, {"dataset": source["dataset"], "step": step})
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
    parser.add_argument("--method", choices=sorted(PROFILES), action="append")
    args = parser.parse_args()
    if args.replay:
        replay(args)
    elif args.out:
        qualify(args)
    else:
        parser.error("--preview requires --out")


if __name__ == "__main__":
    main()
