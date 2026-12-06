# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run and seal the base R paired-transfer alternative on the canonical SDK cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import (
    read_archive,
    write_json,
)
from benchmarks.cross_binding.spectral_library_intake import stage_libraries

METHODS = ("models.transfer.ds", "models.transfer.pds")
DRIVER = Path(__file__).with_name("qualification_drivers") / "calibration_transfer.R"
ROUTE = "r-sdk-base-qr"
SYMBOL = "base::qr + base::qr.coef"
ENTRYPOINT = "nirs4all::nirs4all_fit + nirs4all::nirs4all_predict"
RUNTIME_ID = ("R", "sdk_version", "sdk_rdb_sha256", "sdk_rdx_sha256")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def transfer_recipe(reference: dict, binding: dict) -> dict:
    """Use the ridge and window of the existing scikit-learn calibration."""
    method = reference["run"]["method"]
    tested, observer = reference["recipe"]["pipeline"]
    binding_node = binding["recipe"]["pipeline"][0]
    options = tested["params"]
    width = binding_node["params"].get("window_half_width")
    expected = {"ridge": 1e-6}
    if method == METHODS[1]:
        if type(width) is not int or width < 0:
            raise ValueError("PDS requires the recorded channel window")
        expected.update(half_width=width, fit_intercept=False)
    if (method not in METHODS or tested["id"] != "domain-transform"
            or tested["operator"] != "sklearn.linear_model (paired transfer)"
            or binding_node["operator"] != ("n4m.roles.DS" if method == METHODS[0] else "n4m.roles.PDS")
            or options != expected or (method == METHODS[0] and width is not None)):
        raise ValueError(f"{method}: unsupported paired calibration recipe")
    return {
        "language": "R", "engine": "nirs4all-r-sdk", "compute_dtype": "float64",
        "driver_sha256": sha256(DRIVER.read_bytes()),
        "pipeline": [{**tested, "operator": SYMBOL, "params": {**options, "half_width": width}}, observer],
    }


def execute(recipe: dict, dataset: dict, rscript: str, mode: str) -> tuple[np.ndarray, dict]:
    if recipe["driver_sha256"] != sha256(DRIVER.read_bytes()):
        raise ValueError("The calibration driver differs from the saved recipe")
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    with TemporaryDirectory() as work:
        request, output = (Path(work) / name for name in ("request.json", "spectra.f64"))
        write_json(request, {"dataset": dataset, "params": recipe["pipeline"][0]["params"]})
        stdout = subprocess.check_output(
            [rscript, "--vanilla", str(DRIVER), mode, str(request), str(output)], env=env, timeout=60,
        )
        shape = (len(dataset["evaluate"]["sample_ids"]), len(dataset["evaluate"]["axis"]))
        values = np.frombuffer(output.read_bytes(), dtype="<f8").reshape(shape)
        if not np.isfinite(values).all():
            raise ValueError("Base R returned nonfinite held-out spectra")
        return values, json.loads(stdout)


def verify_archive(observed: dict, reference: dict, binding: dict, route: str) -> None:
    """Check the exact source, graph, R installation and reproduced observation."""
    run, runtime = observed["run"], observed["run"]["runtime"]
    (output,) = observed["result"]["outputs"]
    if (route != ROUTE or run["role"] != "third_party" or run["mode"] != "in-n4a"
            or observed["recipe"] != transfer_recipe(reference, binding)
            or observed["datasetSha256"] != reference["datasetSha256"]
            or runtime["input_archive_sha256"] != reference["sha256"]
            or runtime["entrypoint"] != ENTRYPOINT
            or runtime["sdk"] != "nirs4all-r" or not all(runtime.get(key) for key in RUNTIME_ID)
            or runtime["direct_sha256"] != output["raw_f64le_sha256"]
            or sha256(np.asarray(output["values"], dtype="<f8").tobytes()) != output["raw_f64le_sha256"]):
        raise ValueError("The R calibration archive does not qualify as a matched SDK run")


def measure(reference: dict, binding: dict, dataset: dict, rscript: str, tolerance: float) -> tuple[dict, dict]:
    recipe = transfer_recipe(reference, binding)
    actual, runtime = execute(recipe, dataset, rscript, "sdk")
    direct, direct_runtime = execute(recipe, dataset, rscript, "direct")
    if runtime["R"] != direct_runtime["R"] or actual.tobytes() != direct.tobytes():
        raise ValueError("The base R direct and SDK executions differ")
    (expected,) = reference["result"]["outputs"]
    delta = float(np.max(np.abs(actual.astype(np.float32).astype(np.float64) - expected["values"])))
    output = {**expected, "dtype": "float64", "axis_provenance": "R SDK feature order",
              "values": actual.tolist(), "raw_f64le_sha256": sha256(actual.tobytes())}
    run = {"id": ROUTE, "role": "third_party", "mode": "in-n4a", "recipe": recipe, "outputs": [output],
           "runtime": {**runtime, "sdk": "nirs4all-r", "entrypoint": ENTRYPOINT,
                       "timing_scope": "R SDK calibration fit and held-out transform",
                       "input_archive_sha256": reference["sha256"], "direct_sha256": sha256(direct.tobytes())}}
    comparison = {"left": ROUTE, "right": "python-reference", "metric": "elementwise_allclose",
                  "atol": tolerance, "rtol": 0, "left_rounded_to_binary32": True,
                  "max_abs_error": delta, "status": "pass" if delta <= tolerance else "fail"}
    return run, comparison


def replay(archive: Path, core: Path, node: str, rscript: str) -> None:
    record = read_archive(archive, core, node)
    actual, runtime = execute(record["recipe"], record["dataset"], rscript, "sdk")
    (expected,) = record["result"]["outputs"]
    if (any(runtime[key] != record["run"]["runtime"][key] for key in RUNTIME_ID)
            or sha256(actual.tobytes()) != expected["raw_f64le_sha256"]):
        raise ValueError(f"{archive}: replay differs from the saved runtime or spectra")


def main() -> None:
    from benchmarks.cross_binding.run_r_external_transforms import packaged_yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--node", default="node")
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument("--replay", type=Path, action="append")
    args = parser.parse_args()
    core = args.preview / "runtime/core/src/index.js"
    with packaged_yaml(args.preview):
        if args.out:
            stage_libraries(
                args.preview, args.out, core, args.node, METHODS, "domain-transform",
                lambda reference, binding, dataset, atol: measure(reference, binding, dataset, args.rscript, atol),
                lambda path: replay(path, core, args.node, args.rscript),
            )
        else:
            for path in args.replay:
                replay(path, core, args.node, args.rscript)


if __name__ == "__main__":
    main()
