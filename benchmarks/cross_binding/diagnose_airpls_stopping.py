"""Check the worst paired AirPLS SDK spectrum with a high-precision solve."""

import argparse
import hashlib
import json
from pathlib import Path

import mpmath as mp
import numpy as np

from benchmarks.cross_binding.pipeline_qualification import read_archive

METHOD = "preprocessing.baselines.airpls"


def solve(row, parameters, digits):
    with mp.workdps(digits):
        y = mp.matrix(row.tolist())
        size = len(y)
        diff = mp.zeros(size - 2, size)
        for i in range(size - 2):
            diff[i, i], diff[i, i + 1], diff[i, i + 2] = 1, -2, 1
        penalty = parameters["lam"] * diff.T * diff
        weights = [mp.mpf(1)] * size
        norm = sum(abs(value) for value in y)
        for iteration in range(1, parameters["max_iter"] + 2):
            active = [i for i, weight in enumerate(weights) if weight > 0]
            if len(active) == 2:
                # The line through two positively weighted points minimizes
                # both the data term and the second-difference penalty.
                first, second = active
                slope = (y[second] - y[first]) / (second - first)
                baseline = [y[first] + (i - first) * slope for i in range(size)]
                baseline[first], baseline[second] = y[first], y[second]
            else:
                rhs = mp.matrix([weight * value for weight, value in zip(weights, y, strict=True)])
                baseline = mp.lu_solve(penalty + mp.diag(weights), rhs)
            residual = [value - estimate for value, estimate in zip(y, baseline, strict=True)]
            negatives = [value for value in residual if value < 0]
            mass = -sum(negatives)
            ratio = mass / norm if norm else mp.mpf(0)
            if len(negatives) < 2 or ratio < parameters["tol"] or iteration > parameters["max_iter"]:
                return np.asarray(residual, dtype=np.float64), {
                    "iteration": iteration,
                    "active_channels_zero_based": active,
                    "negative_residuals": len(negatives),
                    "relative_negative_mass": float(ratio),
                }
            weights = [mp.exp(-min(iteration, 50) * value / mass) if value < 0 else mp.mpf(0)
                       for value in residual]
    raise RuntimeError("AirPLS did not terminate within the supplied iteration budget")


def diagnose(binding, reference, sdk, node):
    left, right = (read_archive(path, sdk, node) for path in (binding, reference))
    if (left["run"]["method"], right["run"]["method"]) != (METHOD, METHOD):
        raise ValueError("Both archives must record AirPLS")
    if (left["run"]["role"], right["run"]["role"]) != ("binding", "reference"):
        raise ValueError("Expected the Methods binding archive followed by the reference archive")
    if left["run"]["scenario"] != right["run"]["scenario"] or left["datasetSha256"] != right["datasetSha256"]:
        raise ValueError("The archives must use the same scenario and dataset")
    native_node, ref_node = (record["recipe"]["pipeline"][0] for record in (left, right))
    params = native_node["params"]
    if ref_node["operator"] != "pybaselines.Baseline.airpls" or ref_node["params"] != {
        **params, "diff_order": 2, "normalize_weights": False,
    }:
        raise ValueError("The reference must use pybaselines AirPLS with matched second differences and weights")
    (native,), (external,) = (record["result"]["outputs"] for record in (left, right))
    evaluation = left["dataset"]["evaluate"]
    if any(output["name"] != "spectra" or output["sample_ids"] != evaluation["sample_ids"]
           for output in (native, external)) or native["axis"] != external["axis"]:
        raise ValueError("The results must share ordered evaluation IDs and spectral coordinates")
    inputs = np.asarray(evaluation["x"], dtype=np.float64)
    observed = [np.asarray(output["values"], dtype=np.float64) for output in (native, external)]
    if any(values.shape != inputs.shape for values in observed):
        raise ValueError("AirPLS must preserve the evaluation shape")
    difference = abs(observed[0] - observed[1])
    row_index, _ = np.unravel_index(difference.argmax(), difference.shape)
    first, first_trace = solve(inputs[row_index], params, 50)
    result, trace = solve(inputs[row_index], params, 80)
    if first_trace != trace or not np.array_equal(first, result):
        raise ValueError("The precision controls did not agree")
    rounded = result.astype(np.float32)
    return {
        "sample_id": evaluation["sample_ids"][row_index],
        "archive_sha256": {role: hashlib.sha256(path.read_bytes()).hexdigest()
                           for role, path in (("binding", binding), ("reference", reference))},
        "precision_digits": [50, 80],
        "mpmath": mp.__version__,
        **trace,
        "max_absolute_delta_to_float32_high_precision": {
            role: float(np.max(abs(values[row_index] - rounded)))
            for role, values in zip(("binding", "reference"), observed, strict=True)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    print(json.dumps(diagnose(args.binding, args.reference, args.core_sdk, args.node), indent=2))


if __name__ == "__main__":
    main()
