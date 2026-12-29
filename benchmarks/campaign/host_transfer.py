"""Cross-check the catalog direct calls on extra shared, order-preserving designs."""

from __future__ import annotations

import argparse
import copy
import gzip
import json
from pathlib import Path

import numpy as np
from cohort import digest


def materialize(row, design):
    request = copy.deepcopy(row["request"])
    direct = copy.deepcopy(row["direct"])
    base = np.array(direct[0]["x"])
    n, p = base.shape
    if design == "bands":
        from benchmarks.cross_binding.model_references.partial_outputs import (
            reflectance,
        )

        source = reflectance(n, 120, 21)[0]
        x = source[:, np.linspace(0, 119, p, dtype=int)]
    else:
        # A binary fraction design separates elementary indexing/transport
        # from representation error at the decimal JSON boundary.
        i, j = np.indices((n, p))
        x = 0.5 + ((i + 1) * (j + 3) ** 2 + i**2 + 3 * j) % 37 / 128
    if "dataset" in request:
        data = request["dataset"]["dataset"]
        identifiers = data["sample_ids"]
        data["sources"][0]["array"]["values"] = x.tolist()
    else:
        source = request["source"]
        identifiers = source["sample_ids"]
        source["x"] = x.ravel().tolist()
    values = dict(zip(identifiers, x.tolist(), strict=True))
    for job in direct:
        job["x"] = [values[k] for k in job["train_ids"]]
        job["probe"] = [values[k] for k in job["sample_ids"]]
    return dict(
        schema_version=1,
        request=request,
        direct=direct,
        fixture=row["fixture"] + "." + design,
        replay=row["role"] in ("regressor", "classifier"),
    )


def run(args):
    from catalog.browser import Browser
    from catalog.run import invoke

    wasm = Browser(args.runner, args.entry)
    if (
        wasm.manifest["methods"]
        != json.loads((args.catalog / "manifest.json").read_bytes())["methods"]
    ):
        raise ValueError("the loaded WASM manifest differs")
    report = json.loads(gzip.decompress(args.evidence.read_bytes()))
    needed = {
        r["fixture"]
        for r in report["cohort"]["wasm"]["cells"]
        if not r["matches_native"]
    }
    with (
        (args.catalog / "rust/records.jsonl").open() as stream,
        args.out.open("w") as out,
    ):
        for row in map(json.loads, stream):
            if row["fixture"] not in needed:
                continue
            for design in ("bands", "dyadic"):
                task = materialize(row, design)
                result = {
                    "revision": report["revision"],
                    "method": row["method_id"],
                    "fixture": task["fixture"],
                    "input_sha256": digest(task),
                }
                for sdk, runner in (("rust", args.runner), ("wasm", wasm)):
                    try:
                        reply = invoke(runner, task)
                        result[sdk] = reply
                    except (RuntimeError, ValueError, TypeError) as error:
                        result[sdk] = {"cli": dict(status="error", reason=str(error))}
                left, right = (result[k]["cli"] for k in ("rust", "wasm"))
                result["matches_native"] = left["status"] == right[
                    "status"
                ] == "pass" and digest(left["output"]) == digest(right["output"])
                print(json.dumps(result, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runner", "entry", "catalog", "evidence", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
