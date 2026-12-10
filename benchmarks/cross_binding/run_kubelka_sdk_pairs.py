# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure the mdatools Kubelka–Munk reference in the CLI and the R SDK."""

import argparse
import base64
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.r_external_transform_evidence import (
    BY_METHOD,
    scope_difference,
)
from benchmarks.cross_binding.run_domain_cli_pairs import routes, unpack
from benchmarks.cross_binding.run_r_external_transforms import r_measurement


def values(record):
    heldout = record["heldout"]
    if "error" in heldout:
        raise ValueError(heldout["error"])
    raw = base64.b64decode("".join(heldout["f64le_base64"].split()), validate=True)
    if hashlib.sha256(raw).hexdigest() != heldout["raw_f64le_sha256"]:
        raise ValueError("The R reference output changed")
    values = np.frombuffer(raw, dtype="<f8")
    if values.size != heldout["rows"] * heldout["cols"]:
        raise ValueError("The R reference returned different output dimensions")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out", "rscript", "native-library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--direct-libraries", required=True)
    parser.add_argument("--sdk-libraries", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    args.scratch = args.out
    rows = []
    for method, case in routes(args.source):
        profile = BY_METHOD.get(method)
        if profile is None:
            continue
        scenario = case["id"]
        runs = {run["id"]: run for run in case["runs"]}
        sdk = runs["in-n4a-methods"]
        cli = runs["out-n4a-methods"]
        archive = args.source / method / sdk["archive"]
        data, recipe, heldout, digest = unpack(archive)
        [direct] = cli["outputs"]
        if heldout["sample_ids"] != direct["sample_ids"]:
            raise ValueError(f"{scenario}: Methods ran different operands")
        with ZipFile(archive) as source:
            raw = source.read("dataset.json")
        params = recipe["pipeline"][0]["params"]
        scope = {
            "method": method,
            "id": scenario,
            "dataset": data,
            "dataset_bytes": raw,
            "dataset_sha256": digest,
            "params": params,
        }
        difference = scope_difference(profile, params, data)
        protocols = (
            ["epsilon-clip"] if profile == "mdatools.prep.ref2km" else ["stock-default"]
        )
        if difference:
            protocols.append("raw-default")
        for protocol in protocols:
            results = r_measurement(args, profile, scope, protocol)
            command, r_sdk = (results[k] for k in ("direct", "sdk"))
            recipe_hash = hashlib.sha256(r_sdk["recipe_text"].encode()).hexdigest()
            if (
                r_sdk["dataset_sha256"] != digest
                or command["dataset_sha256"] != digest
                or r_sdk["recipe_sha256"] != recipe_hash
                or command["nirs4all_loaded"]
                or not r_sdk["heldout_labels_preserved"]
            ):
                raise ValueError(f"{scenario}: stock R SDK provenance disagrees")
            operands = {
                "cli-methods": np.asarray(direct["values"]).reshape(-1),
                "sdk-methods": np.asarray(heldout["values"]).reshape(-1),
                "cli-reference": values(command).astype(np.float32).astype(np.float64),
                "sdk-reference": values(r_sdk).astype(np.float32).astype(np.float64),
            }
            edges = []
            for left, right in (
                ("cli-methods", "cli-reference"),
                ("sdk-methods", "sdk-reference"),
                ("cli-reference", "sdk-reference"),
            ):
                delta = float(np.max(np.abs(operands[left] - operands[right])))
                if protocol == "raw-default" and left != "cli-reference":
                    status, tolerance = "measured", None
                else:
                    tolerance = 0.0 if left == "cli-reference" else 5e-7
                    status = "pass" if delta <= tolerance else "fail"
                edges.append(
                    {
                        "left": left,
                        "right": right,
                        "max_abs_error": delta,
                        "tolerance": tolerance,
                        "status": status,
                    }
                )
            status = (
                "fail"
                if any(c["status"] == "fail" for c in edges)
                else ("measured" if protocol == "raw-default" else "pass")
            )
            rows.append(
                {
                    "method": method,
                    "scenario": f"{scenario}-r-{protocol}",
                    "operation": "spectra",
                    "fixture_sha256": digest,
                    "status": status,
                    "comparisons": edges,
                    "reference_kind": f"mdatools R {protocol}",
                    "elapsed_ms": {
                        "cli-methods": cli["runtime"]["elapsed_ms"],
                        "sdk-methods": sdk["runtime"]["elapsed_ms"],
                        "cli-reference": command["elapsed_ms"],
                        "sdk-reference": r_sdk["elapsed_ms"],
                    },
                    "timing_scope": "Methods Python and stock R calibration and evaluation",
                }
            )
            print(method, scenario, protocol, status, flush=True)
    write_json(args.out / "summary.json", {"observations": rows})
    return int(any(row["status"] == "fail" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
