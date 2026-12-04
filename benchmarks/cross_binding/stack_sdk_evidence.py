"""Verify and present results-only SDK stack executions."""

import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import path_key, read_archive
from benchmarks.parity_timing._comparator import align_outputs, rmse

MEMBERS = {"manifest.json", "dataset.json", "recipe.json", "run.json", "result.json"}
TOLERANCE = 2e-6
OUTPUTS = {"oof_prediction": "fit", "heldout_prediction": "evaluate"}
METHOD_NAMES = {
    "aom_pop.linear_ridge_stack": "Linear Ridge stack",
    "models.ensembles.moment_stack": "MomentStack",
}


def read_stack_archive(path: Path, core: Path, node: str) -> dict:
    """Reject fitted artifacts and other entries outside the results-only contract."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(MEMBERS) or set(names) != MEMBERS:
            raise ValueError(f"{path}: expected exactly the results-only members")
    return read_archive(path, core, node)


def stack_pair(directory, method, case, sdk, node):
    """Derive prediction deltas and scores from both verified archives."""
    identifier = path_key(case["id"])
    label = METHOD_NAMES[method]
    records, paths, digests, operands = {}, {}, {}, {}
    for role, field, route in (
        ("binding", "native", "dag-ml"),
        ("reference", "reference", "standalone"),
    ):
        filename = f"python-{role}.n4a"
        record = read_stack_archive(directory / identifier / filename, sdk, node)
        run = record["run"]
        recipe = record["recipe"]
        runtime = run["runtime"]
        learner = recipe["pipeline"][-1]
        if (
            (run["method"], run["scenario"], run["role"]) != (method, identifier, role)
            or recipe["language"] != "Python"
            or learner["method"] != method
            or learner["qualification_route"] != route
            or runtime["engine"] != route
        ):
            raise ValueError(f"{method}/{identifier}: mismatched {role} archive")
        records[field] = record
        paths[field] = f"{method}/{identifier}/{filename}"
        digests[field] = record["sha256"]
        operands[field] = {
            "name": "n4m (Python SDK)"
            if role == "binding"
            else "Standalone Methods control",
            "language": "Python",
            "symbol": learner["operator"],
            "version": runtime["methods_version"],
            "status": "measured",
        }
    left, right = records["native"], records["reference"]
    left_steps, right_steps = (record["recipe"]["pipeline"] for record in (left, right))
    if (
        left["datasetSha256"] != right["datasetSha256"]
        or left_steps[:-1] != right_steps[:-1]
        or {k: v for k, v in left_steps[-1].items() if k != "qualification_route"}
        != {k: v for k, v in right_steps[-1].items() if k != "qualification_route"}
    ):
        raise ValueError(f"{method}/{identifier}: stack recipes or inputs differ")
    dataset = left["dataset"]
    responses = dataset["response_names"]
    comparisons = []
    for (name, partition), actual, expected in zip(
        OUTPUTS.items(),
        left["result"]["outputs"],
        right["result"]["outputs"],
        strict=True,
    ):
        source = dataset[partition]
        values = []
        for field, output in (("native", actual), ("reference", expected)):
            if (
                output["name"] != name
                or output["input_partition"] != partition
                or output["sample_ids"] != source["sample_ids"]
                or output["response_ids"] != responses
            ):
                raise ValueError(f"{method}/{identifier}: incompatible {name} axes")
            predictions, truth = align_outputs(output["values"], source["y"])
            if predictions.size != len(source["sample_ids"]) * len(responses):
                raise ValueError(f"{method}/{identifier}: inconsistent {name} shape")
            values.append(predictions)
            measured_rmse = rmse(predictions, truth)
            if name == "heldout_prediction":
                operands[field]["score"] = {
                    "metric": "Held-out RMSE",
                    "value": measured_rmse,
                }
            score = records[field]["result"]["metrics"][
                "oof_rmse" if partition == "fit" else "heldout_rmse"
            ]
            if not math.isclose(score, measured_rmse, rel_tol=1e-12, abs_tol=0):
                raise ValueError(
                    f"{method}/{identifier}: {name} score differs from the archive"
                )
        delta = float(np.max(np.abs(values[0] - values[1])))
        comparisons.append(
            {
                "output": name,
                "metric": "max_abs",
                "value": delta,
                "tolerance": TOLERANCE,
                "status": "pass" if delta <= TOLERANCE else "fail",
            }
        )
    if comparisons != case["comparisons"]:
        raise ValueError(
            f"{method}/{identifier}: stack comparisons differ from the archive"
        )
    maximum = max(row["value"] for row in comparisons)
    status = "pass" if maximum <= TOLERANCE else "fail"
    metric = "Maximum absolute prediction difference"
    operands["native"].update(
        referenceCheck=status,
        referenceDelta={"metric": metric, "value": maximum, "tolerance": TOLERANCE},
    )
    label = (
        f"{label} · {'joint responses' if len(responses) > 1 else 'single response'}"
    )
    scenario = {
        "id": identifier,
        "label": label,
        "comparisonProtocol": "python-sdk-stack-v1",
        "evidenceBasis": "standalone-owner-conformance",
        "status": status,
        **operands,
        "basisNote": "The same stack runs through the Python SDK and the standalone estimator. "
        "The archives preserve out-of-fold and held-out predictions for every response.",
        "libraries": [],
        "variants": [],
    }
    return scenario, {
        "id": identifier,
        "label": label,
        "kind": "stack",
        "language": "Python",
        "comparison": {"metric": "max_abs", "value": maximum, "status": status},
        "stackOutputs": comparisons,
        "archiveSha256": digests,
        "tolerance": TOLERANCE,
        **paths,
    }
