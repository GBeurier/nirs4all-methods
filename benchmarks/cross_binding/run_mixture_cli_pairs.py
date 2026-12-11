# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare standalone mixtures and the SDK's supervised augmentation step."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from n4m import roles

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.run_domain_cli_pairs import routes, unpack
from benchmarks.cross_binding.run_mixup_qualification import (
    compare_mixtures,
    independent_mix,
)
from benchmarks.cross_binding.sdk_mixture_route import (
    CAPTURE,
    CONTROL,
    lineage_output,
    mixture_ids,
    runner_lineage,
    sdk_mixture,
)


def direct(scenario, inputs, recipe, *, reference, native_runner=None):
    step = recipe["pipeline"][1]
    fit = inputs["fit"]
    x, y = (np.asarray(fit[k], dtype=np.float32).astype(np.float64) for k in ("x", "y"))
    y = y.reshape(-1, 1)
    started = perf_counter()
    if reference:
        values = independent_mix(x, y, step["params"])
    else:
        if native_runner is None:
            constructor = roles.method_class(step["method"])
            result = constructor(**(step["params"] | {"return_lineage": True})).run(x, y)
        else:
            result = runner_lineage(native_runner, step["method"], step["params"], x, y)
        values = tuple(
            result[key] for key in ("X", "Y", "partner_indices", "primary_weights")
        )
    elapsed_ms = (perf_counter() - started) * 1000
    return lineage_output(
        scenario, inputs, *values, "Declared calibration axis"
    ), elapsed_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cli", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    planned = list(routes(args.source))
    if args.cli:
        output = []
        for method, case in planned:
            record = {}
            for run in case["runs"]:
                data, recipe, _, checksum = unpack(
                    args.source / method / run["archive"]
                )
                arm = "reference" if run["role"] == "reference" else "methods"
                record[f"cli-{arm}"] = (
                    *direct(case["id"], data, recipe, reference=arm == "reference"),
                    checksum,
                )
            output.append(record)
        write_json(args.out, output)
        return 0
    args.out.mkdir(parents=True)
    cli_path = args.out / "cli.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            __spec__.name,
            "--source",
            str(args.source),
            "--out",
            str(cli_path),
            "--cli",
        ],
        check=True,
    )
    rows = []
    for (method, case), cli in zip(
        planned, json.loads(cli_path.read_bytes()), strict=True
    ):
        measurements = dict(cli)
        for run in case["runs"]:
            data, recipe, output, checksum = unpack(
                args.source / method / run["archive"]
            )
            if run["role"] == "reference":
                ids = output["sample_ids"]
                if ids != [f"mixture-{index + 1}" for index in range(len(ids))]:
                    raise ValueError(
                        f"{case['id']}: reference mixture identities changed"
                    )
                output["sample_ids"] = mixture_ids(case["id"], len(ids))
                measurements["sdk-reference"] = (
                    output,
                    run["runtime"]["elapsed_ms"],
                    checksum,
                )
                continue
            recipe["pipeline"][0].update(operator="sample_augmentation", params=CONTROL)
            recipe["pipeline"][2]["operator"] = CAPTURE
            output, receipt, elapsed, _ = sdk_mixture(case["id"], data, recipe)
            if receipt["sdk_execution"]["recipe_format"] != "json":
                raise ValueError(
                    f"{case['id']}: SDK mixture requires an executed JSON file"
                )
            measurements["sdk-methods"] = (output, elapsed, checksum)
        [digest] = {rec[-1] for rec in measurements.values()}
        edges = []
        for left, right in (
            ("cli-methods", "cli-reference"),
            ("sdk-methods", "sdk-reference"),
            ("cli-methods", "sdk-methods"),
            ("cli-reference", "sdk-reference"),
        ):
            check = compare_mixtures(
                measurements[left][0], measurements[right][0], 5e-7
            )
            edges.append({**check, "left": left, "right": right})
            for field in ("target", "weight"):
                edges.append(
                    {
                        "left": left,
                        "right": right,
                        "field": f"mixture {field}",
                        "status": "pass",
                        "max_abs_error": check[f"max_{field}_error"],
                        "atol": 5e-7,
                    }
                )
        rows.append(
            {
                "method": method,
                "scenario": case["id"],
                "status": "pass",
                "operation": "spectra",
                "fixture_sha256": digest,
                "comparisons": edges,
                "elapsed_ms": {arm: record[1] for arm, record in measurements.items()},
                "timing_scope": "CLI calibration mixture. Public SDK augmentation and lineage capture",
            }
        )
        print(method, case["id"], "pass", flush=True)
    write_json(
        args.out / "summary.json", {"counts": {"pass": len(rows)}, "observations": rows}
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
