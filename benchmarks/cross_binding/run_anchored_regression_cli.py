# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the direct Methods bindings on the fit and query rows of the SDK recipes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import run_matched_direct_spectral_hosts as hosts
from benchmarks.cross_binding.pipeline_qualification import write_json


def stage(inputs, work, manifest):
    cases = json.loads((inputs / "cases.json").read_bytes())
    requests, identity, refusals = [], [], {}
    for i, case in enumerate(cases):
        train, test, source = (
            json.loads((inputs / f"{i:03d}-{kind}.json").read_bytes())
            for kind in ("train", "test", "recipe")
        )
        train, test = (dataset["dataset"] for dataset in (train, test))
        [step] = source["steps"]
        method = case["method"]
        if step["method_id"] != method or step["role"] != "regressor":
            raise ValueError(f"{case['id']}: expected the declared regressor")
        params = dict(step["params"])
        fit_inputs = params.pop("fit_inputs_v1", {})
        params.pop("unsafe_flags", None)
        arrays = {
            "X": np.asarray(train["sources"][0]["array"]["values"], dtype=np.float64),
            "X_eval": np.asarray(
                test["sources"][0]["array"]["values"], dtype=np.float64
            ),
            "y": np.asarray(train["y"]["values"], dtype=np.float64),
        }
        cell = {"method": method, "scenario": {"id": case["id"], "parameters": params}}
        try:
            request, _ = hosts.write_array_request(work, cell, manifest[method], arrays)
        except (KeyError, ValueError) as error:
            refusals[case["id"]] = str(error)
        else:
            requests.append(
                {**request, "operation": "predict", "fit_inputs": fit_inputs}
            )
        identity.append(
            {
                **case,
                "sample_ids": test["sample_ids"],
                "target_names": train["target_names"],
            }
        )
    return cases, requests, identity, refusals


def main():
    from n4m.roles import manifest

    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "inputs",
        "out",
        "library",
        "node",
        "wasm-package",
        "octave-home",
        "octave-package",
        "r-library",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("rust-linked", "rust-dynamic"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument(
        "--family", action="append", required=True, choices=tuple(hosts.ROUTES.values())
    )
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    args.library = args.library.resolve(strict=True)
    args.out.mkdir(parents=True)
    available = {row["method_id"]: row for row in manifest()["methods"]}
    cases, requests, identities, refusals = stage(
        args.inputs, args.out / "inputs", available
    )
    settings = vars(args) | {
        "timeout": 300,
        "node": str(args.node),
        "expect_wasm_sha256": hashlib.sha256(
            (args.wasm_package / "n4m.wasm").read_bytes()
        ).hexdigest(),
    }
    results = hosts.run_hosts(
        settings,
        args.out / "work",
        requests,
        args.family,
        hosts.terminal_step(available),
    )
    by_id = {request["id"]: request for request in requests}
    for family, result in results.items():
        out = args.out / family
        out.mkdir()
        write_json(out / "cases.json", cases)
        write_json(out / "runtime.json", result["runtime"])
        rows = {r["id"]: r for r in result["cases"]}
        for i, wanted in enumerate(identities):
            label = wanted["id"]
            raw = rows.get(label)
            if label in refusals:
                values = refusals[label]
            else:
                values = hosts.host_output(raw, hosts.output_path(by_id[label], family))
            if isinstance(values, str):
                row = {**wanted, "status": "error", "reason": values}
            else:
                row = {
                    **wanted,
                    "status": "executed",
                    "elapsed_ms": raw["elapsed_ms"],
                    "values": values.tolist(),
                }
            write_json(out / f"{i:03d}-result.json", row)


if __name__ == "__main__":
    main()
