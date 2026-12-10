# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure standalone prediction bindings on the public SDK archive fixtures."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualify_predict import reference_parity
from benchmarks.cross_binding.run_archived_wasm_transforms import methods_manifest
from benchmarks.cross_binding.run_matched_direct_spectral_hosts import (
    host_output,
    output_path,
    run_hosts,
    terminal_step,
    write_array_request,
)

PYTHON_CLI = Path(__file__).with_name("qualification_drivers") / "native_predict_cli.py"


def load(fixtures: Path, number: int) -> tuple[dict, dict, dict, dict]:
    paths = {
        key: fixtures / f"{number:03}-{key}.json" for key in ("train", "test", "recipe")
    }
    raw = {key: path.read_bytes() for key, path in paths.items()}
    digests = {key: hashlib.sha256(data).hexdigest() for key, data in raw.items()}
    train, query, recipe = (json.loads(raw[key]) for key in paths)
    return train["dataset"], query["dataset"], recipe, digests


def jobs(fixtures, cases, methods, out):
    requests, docs = [], {}
    for number, case in enumerate(cases):
        train, query, recipe, digests = load(fixtures, number)
        [step] = recipe["steps"]
        params = dict(step["params"])
        fit_inputs = params.pop("fit_inputs_v1", {})
        params.pop("unsafe_flags", None)
        arrays = {
            "X": np.asarray(train["sources"][0]["array"]["values"], dtype="<f8"),
            "y": np.asarray(train["y"]["values"], dtype="<f8"),
            "X_eval": np.asarray(query["sources"][0]["array"]["values"], dtype="<f8"),
        }
        entry = {
            "method": step["method_id"],
            "scenario": {"id": case["id"], "parameters": params},
        }
        request, _ = write_array_request(out, entry, methods[step["method_id"]], arrays)
        requests.append({**request, "operation": "predict", "fit_inputs": fit_inputs})
        docs[case["id"]] = {
            "digests": digests,
            "sample_ids": query["sample_ids"],
            "target_names": train["target_names"],
        }
    return requests, docs


def reference_results(summary: Path):
    root = summary.parent
    index = json.loads(summary.read_bytes())
    for i, row in enumerate(index["observations"]):
        source = json.loads((root / f"{i:03}-result.json").read_bytes())
        if row["status"] != "pass" or row["id"] != source["id"]:
            raise ValueError("The SDK receipt and prediction rows disagree")
        yield (
            row["id"],
            row | {"values": source["values"], "sample_ids": source["sample_ids"]},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fixtures",
        "out",
        "methods-sdk",
        "library",
        "octave-home",
        "r-library",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--octave-package", type=Path)
    parser.add_argument("--rust-linked", type=Path)
    parser.add_argument("--rust-dynamic", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--build", required=True)
    parser.add_argument(
        "--family",
        choices=("python", "js-wasm", "r", "octave", "rust-linked", "rust-dynamic"),
        action="append",
        required=True,
    )
    parser.add_argument(
        "--sdk-summary", action="append", nargs=2, metavar=("FAMILY", "FILE")
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    args.methods_sdk = args.methods_sdk.resolve(strict=True)
    args.library = args.library.resolve(strict=True)
    sdk_runs = {
        family: dict(reference_results(Path(path)))
        for family, path in args.sdk_summary or ()
    }
    cases = json.loads((args.fixtures / "cases.json").read_bytes())
    catalog = methods_manifest(args)
    requests, docs = jobs(args.fixtures, cases, catalog, args.out)
    package = args.methods_sdk.parent
    settings = {
        **vars(args),
        "wasm_package": package,
        "timeout": 300,
        "expect_wasm_sha256": hashlib.sha256(
            (package / "n4m.wasm").read_bytes()
        ).hexdigest(),
    }
    families = [family for family in args.family if family != "python"]
    runtime = run_hosts(settings, args.out, requests, families, terminal_step(catalog))
    indexed = {
        name: {r["id"]: r for r in output["cases"]} for name, output in runtime.items()
    }
    python = args.out / "python"
    if "python" in args.family:
        subprocess.run(
            [sys.executable, str(PYTHON_CLI), str(args.fixtures), str(python)],
            check=True,
            env={
                **os.environ,
                "N4M_LIB_PATH": str(args.library),
                "N4M_EXPECTED_REVISION": args.revision,
            },
        )
    rows = []
    for i, request in enumerate(requests):
        key = request["id"]
        method, scenario = key.split("/", 1)
        for family in args.family:
            record = {
                "method": method,
                "scenario": scenario,
                "variant": f"{family} {args.build}",
                "family": family,
                "build": args.build,
            }
            if family == "python":
                cli = json.loads((python / f"{i:03}-result.json").read_bytes())
                values = np.asarray(cli["values"], dtype=np.float64)
            else:
                cli = indexed[family].get(key)
                values = host_output(cli, output_path(request, family))
            if isinstance(values, str):
                rows.append({**record, "status": "error", "reason": values})
                continue
            document = docs[key]
            record["elapsed_ms"] = {"cli-methods": cli["elapsed_ms"]}
            actual = sdk_runs.get(family, {}).get(key)
            if actual is None:
                rows.append(
                    {
                        **record,
                        "status": "cli-only",
                        "values": values.tolist(),
                        "input_sha256": document["digests"],
                    }
                )
                continue
            if (
                sorted(actual["sample_ids"]) != sorted(document["sample_ids"])
                or actual["target_names"]
                not in (document["target_names"], document["target_names"][0])
                or {
                    field: actual[receipt]
                    for field, receipt in (
                        ("train", "train_record_sha256"),
                        ("test", "query_record_sha256"),
                        ("recipe", "recipe_sha256"),
                    )
                }
                != document["digests"]
            ):
                raise ValueError(f"{key}: the SDK and CLI received different operands")
            if "elapsed_ms" in actual:
                record["elapsed_ms"]["sdk-methods"] = actual["elapsed_ms"]
            if "fixture_sha256" in actual:
                record["fixture_sha256"] = actual["fixture_sha256"]
            raw = actual["values"]
            if raw and isinstance(raw[0], dict):
                raw = [
                    [row[target] for target in document["target_names"]] for row in raw
                ]
            by_id = dict(zip(actual["sample_ids"], raw, strict=True))
            predicted = np.asarray(
                [by_id[sample] for sample in document["sample_ids"]], dtype=np.float64
            ).reshape(values.shape)
            check = reference_parity(values, predicted, 1e-8)
            status = "pass" if check.ok else "fail"
            record.update(
                status=status,
                comparisons=[
                    {
                        "left": "cli-methods",
                        "right": "sdk-methods",
                        "relative_rmse": check.rmse_rel,
                        "tolerance": 1e-8,
                        "status": status,
                    }
                ],
            )
            rows.append(record)
    counts = dict(Counter(row["status"] for row in rows))
    write_json(
        args.out / "summary.json",
        {
            "counts": counts,
            "observations": rows,
            "runtime": {name: value["runtime"] for name, value in runtime.items()},
        },
    )
    print(json.dumps(counts))
    return int(bool(set(counts) - {"pass", "cli-only"}))


if __name__ == "__main__":
    raise SystemExit(main())
