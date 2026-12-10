# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Publish fixture-bound comparisons without raw arrays or local paths."""

import argparse
import hashlib
import json
import math
from pathlib import Path

VERSION = "nirs4all-methods.anchored-campaign.v1"
R_REFERENCE_REQUIRED = (
    "The reference callable needs a direct R command and a pipeline in the R SDK."
)


def separate_aom_control(case):
    if not case["method"].startswith("aom_pop."):
        return
    controls = set()
    for observations in case["runs"].values():
        for run in observations:
            if run["role"] == "reference" and run["implementation"].startswith(
                "numpy."
            ):
                run["role"] = "control"
                controls.add(run["id"])
    case["comparisons"] = [
        edge
        for edge in case["comparisons"]
        if controls.isdisjoint((edge["left"], edge["right"]))
    ]


def separate_r_proxy(case):
    """Keep Python binding observations and withhold Python-hosted R references."""
    proxies = {
        run["id"]
        for observations in case["runs"].values()
        for run in observations
        if run["role"] == "reference"
        and run["language"].lower() == "python"
        and run["implementation"].startswith(("r_reference.", "kernlab_pls_reference."))
    }
    if not proxies:
        return any(gap["reason"] == R_REFERENCE_REQUIRED for gap in case["gaps"])
    case["runs"] = {
        mode: [run for run in runs if run["id"] not in proxies]
        for mode, runs in case["runs"].items()
    }
    case["comparisons"] = [
        edge
        for edge in case["comparisons"]
        if proxies.isdisjoint((edge["left"], edge["right"]))
    ]
    case["gaps"].append({"reason": R_REFERENCE_REQUIRED})
    return True


def merge_r_prediction_bindings(case, python):
    """Compare the Python held-out predictions with the R cohort's portable C++ outputs."""
    import numpy as np

    from benchmarks.parity_timing._comparator import reference_parity

    for mode, runs in case["runs"].items():
        [anchor] = [run for run in runs if run["role"] == "native"]
        for run in python["runs"].get(mode, ()):
            if run["role"] != "binding" or run["language"].lower() != "python":
                continue
            native, binding = anchor["output"], run["output"]
            if binding["sample_ids"] != native["sample_ids"]:
                raise ValueError(
                    f"{case['scenario']}: the Python and R cohorts predicted on different rows"
                )
            check = reference_parity(
                np.asarray(binding["values"]), np.asarray(native["values"]), 1e-10
            )
            runs.append(run)
            case["comparisons"].append(
                {
                    "mode": mode,
                    "left": run["id"],
                    "right": anchor["id"],
                    "metric": "Relative RMSE",
                    "status": "pass" if check.ok else "fail",
                    "delta": check.rmse_rel,
                    "atol": 1e-10,
                }
            )


def merge_octave_predictions(cases, root):
    import numpy as np

    from benchmarks.parity_timing._comparator import reference_parity

    def load(name):
        return json.loads((root / name).read_bytes())

    for job, cli, sdk in zip(
        load("request.json"), load("cli.json"), load("sdk.json"), strict=True
    ):
        case = cases[(job["method"], job["scenario"], job["fixture_sha256"])]
        if any(
            record.get("matrix_sha256") != job["input_sha256"] for record in (cli, sdk)
        ):
            raise ValueError(
                f"{job['scenario']}: the Octave command and SDK must receive the same operands"
            )
        for mode, record in (("cli", cli), ("sdk", sdk)):
            observations = case["runs"][mode]
            [anchor] = [run for run in observations if run["role"] == "native"]
            old = {run["id"] for run in observations if run["role"] == "reference"}
            if old:
                observations[:] = [run for run in observations if run["id"] not in old]
                case["comparisons"] = [
                    edge
                    for edge in case["comparisons"]
                    if old.isdisjoint((edge["left"], edge["right"]))
                ]
            baseline = anchor["output"]
            if baseline["sample_ids"] != job["query_ids"]:
                raise ValueError(
                    f"{job['scenario']}: the Octave and C++ results contain different held-out samples"
                )
            for arm, role, implementation in (
                ("reference", "reference", "libPLS::ecr (centred calibration)"),
                ("methods", "binding", "n4m · Octave"),
            ):
                result = record[arm]
                identifier = f"{mode}-octave-{arm}"
                values = np.asarray(result["values"]).reshape(len(job["query_ids"]), -1)
                run = {
                    "id": identifier,
                    "mode": mode,
                    "implementation": implementation,
                    "language": "GNU Octave",
                    "role": role,
                    "elapsed_ms": result["elapsed_ms"],
                    "version": f"Octave {record['octave']}",
                    "timing_scope": "Declared calibration folds, full refit and prediction",
                    "output": {
                        "values": values.tolist(),
                        "sample_ids": job["query_ids"],
                        "folds": result["folds"],
                    },
                }
                if role == "binding":
                    run["binding_route"] = "octave"
                if mode == "sdk":
                    sha = hashlib.sha256(
                        Path(job["recipes"][arm]).read_bytes()
                    ).hexdigest()
                    if sha != result["recipe_sha256"]:
                        raise ValueError(
                            f"{job['scenario']}: Octave ran a different pipeline"
                        )
                    run["sdk_execution"] = {
                        "entry_point": "nirs4all.runHostPipeline",
                        "recipe_format": "json",
                        "recipe_sha256": sha,
                    }
                observations.append(run)
                external = role == "reference"
                tolerance = job["tolerance"] if external else 1e-10
                left, right = (anchor, run) if external else (run, anchor)
                check = reference_parity(
                    np.asarray(left["output"]["values"]),
                    np.asarray(right["output"]["values"]),
                    tolerance,
                )
                case["comparisons"].append(
                    {
                        "mode": mode,
                        "left": left["id"],
                        "right": right["id"],
                        "metric": "Relative RMSE",
                        "status": "pass" if check.ok else "fail",
                        "delta": check.rmse_rel,
                        "atol": tolerance,
                        "timing_paired": mode == "sdk",
                    }
                )


def project_scope(case):
    scope = {
        key: case[key]
        for key in ("method", "scenario", "fixture_sha256", "revision", "host", "gaps")
    }
    runs = {}
    for mode, observations in case["runs"].items():
        for observation in observations:
            identifier = observation["id"]
            elapsed = observation["elapsed_ms"]
            if (
                identifier in runs
                or mode != observation["mode"]
                or elapsed < 0
                or not math.isfinite(elapsed)
            ):
                raise ValueError(f"Invalid executed run {identifier}")
            run = {
                key: observation[key]
                for key in (
                    "id",
                    "role",
                    "mode",
                    "implementation",
                    "language",
                    "elapsed_ms",
                    "timing_scope",
                )
            }
            for key in ("version", "build", "binding_route"):
                if key in observation:
                    run[key] = observation[key]
            if mode == "sdk":
                receipt = observation["sdk_execution"]
                if (
                    receipt["recipe_format"] not in {"json", "yaml"}
                    or not receipt["entry_point"]
                ):
                    raise ValueError(
                        f"{identifier} has no SDK recipe execution receipt"
                    )
                run["entry_point"] = receipt["entry_point"]
                run["recipe_sha256"] = receipt["recipe_sha256"]
            run["output_sha256"] = hashlib.sha256(
                json.dumps(observation["output"], sort_keys=True).encode()
            ).hexdigest()
            runs[identifier] = run
    native = {
        mode: [
            run["id"]
            for run in runs.values()
            if run["role"] == "native" and run["mode"] == mode
        ]
        for mode in ("cli", "sdk")
    }
    references = {
        mode: [
            (run["language"], run["implementation"])
            for run in runs.values()
            if run["role"] == "reference" and run["mode"] == mode
        ]
        for mode in native
    }
    if any(len(values) > 1 for values in native.values()) or any(
        len(values) > 1 for values in references.values()
    ):
        raise ValueError(f"{scope['method']}/{scope['scenario']} has multiple anchors")
    if references["cli"] != references["sdk"]:
        raise ValueError(
            f"{scope['method']}/{scope['scenario']} used different reference callables"
        )
    scope["comparisons"] = []
    for edge in case["comparisons"]:
        mode = edge["mode"]
        left, right = (runs[edge[key]] for key in ("left", "right"))
        if (
            left["mode"] != mode
            or right["mode"] != mode
            or (left["role"] == "native" and right["role"] != "reference")
            or (
                right["role"] == "native"
                and left["role"] not in {"binding", "variant", "third_party"}
            )
            or (left["id"] not in native[mode] and right["id"] not in native[mode])
        ):
            raise ValueError(
                f"Invalid operands for native parity: {left['id']} versus {right['id']}"
            )
        delta = edge.get("delta", edge.get("max_abs_error"))
        if delta is not None and (not math.isfinite(delta) or delta < 0):
            raise ValueError("Invalid measured delta")
        scope["comparisons"].append(
            {
                "mode": mode,
                "left": left["id"],
                "right": right["id"],
                "metric": edge.get("metric", "Maximum absolute error"),
                "delta": delta,
                "atol": edge.get("atol"),
                "status": edge["status"],
                "reason": edge.get("reason"),
                "timing_paired": edge.get("timing_paired", True),
            }
        )
    scope["runs"] = list(runs.values())
    return scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cli-spectra", type=Path)
    parser.add_argument(
        "--sdk-spectra",
        action="append",
        nargs=2,
        default=[],
        metavar=("BINDING", "DIRECTORY"),
    )
    parser.add_argument("--octave-spectra", type=Path)
    parser.add_argument("--octave-prediction", type=Path)
    parser.add_argument(
        "--spectral-variant",
        action="append",
        nargs=5,
        default=[],
        metavar=(
            "BINDING",
            "BUILD",
            "LIBRARY_SHA256",
            "CLI_DIRECTORY",
            "SDK_DIRECTORY",
        ),
    )
    parser.add_argument("campaign", nargs="+", type=Path)
    args = parser.parse_args()
    cases = {}
    python_r_proxies = {}
    for campaign in args.campaign:
        for path in sorted(campaign.glob("[0-9][0-9][0-9][0-9].json")):
            case = json.loads(path.read_bytes())
            key = case["method"], case["scenario"], case["fixture_sha256"]
            separate_aom_control(case)
            if separate_r_proxy(case):
                python_r_proxies[key] = case
                continue
            if key in cases:
                previous = cases[key]
                if previous["comparisons"] and case["comparisons"]:
                    raise ValueError(f"Duplicate measured fixture {key}")
                if previous["comparisons"]:
                    continue
            cases[key] = case
    for key, python in python_r_proxies.items():
        case = cases.get(key)
        if not case or not case["comparisons"]:
            cases[key] = python
        elif any(
            run["role"] == "reference" and run["language"] == "R"
            for run in case["runs"]["cli"]
        ):
            merge_r_prediction_bindings(case, python)
        else:
            raise ValueError(f"Duplicate measured fixture {key}")
    if not cases:
        parser.error("The campaign contains no fixtures")
    if args.octave_prediction:
        merge_octave_predictions(cases, args.octave_prediction)
    if (
        args.cli_spectra
        or args.sdk_spectra
        or args.octave_spectra
        or args.spectral_variant
    ):
        from benchmarks.cross_binding.anchored_spectral_hosts import merge_hosts

        merge_hosts(
            cases.values(),
            args.cli_spectra,
            [(name, Path(path)) for name, path in args.sdk_spectra],
            args.octave_spectra,
            [
                (family, build, sha, Path(cli), Path(sdk))
                for family, build, sha, cli, sdk in args.spectral_variant
            ],
        )
    args.out.write_text(
        json.dumps(
            {
                "schema": VERSION,
                "scopes": [project_scope(case) for case in cases.values()],
            },
            separators=(",", ":"),
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
