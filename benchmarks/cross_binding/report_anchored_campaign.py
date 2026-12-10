# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Publish fixture-bound comparisons without raw arrays or local paths."""

import argparse
import hashlib
import json
import math
from pathlib import Path

VERSION = "nirs4all-methods.anchored-campaign.v1"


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
            run["implementation"]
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
    parser.add_argument("campaign", nargs="+", type=Path)
    args = parser.parse_args()
    cases = {}
    for campaign in args.campaign:
        for path in sorted(campaign.glob("[0-9][0-9][0-9][0-9].json")):
            case = json.loads(path.read_bytes())
            key = case["method"], case["scenario"], case["fixture_sha256"]
            if key in cases:
                previous = cases[key]
                if previous["comparisons"] and case["comparisons"]:
                    raise ValueError(f"Duplicate measured fixture {key}")
                if previous["comparisons"]:
                    continue
            cases[key] = case
    if not cases:
        parser.error("The campaign contains no fixtures")
    if args.cli_spectra or args.sdk_spectra or args.octave_spectra:
        from benchmarks.cross_binding.anchored_spectral_hosts import merge_hosts

        merge_hosts(
            cases.values(),
            args.cli_spectra,
            [(name, Path(path)) for name, path in args.sdk_spectra],
            args.octave_spectra,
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
