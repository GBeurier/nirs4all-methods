#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Export parameter metadata for the measured fixture inventory."""

import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from benchmarks.cross_binding.qualification_fixture_inventory import read_record

MEASURED_STEPS = {
    "augmenter",
    "diagnostic",
    "domain-transform",
    "learner",
    "observe",
    "observer",
    "test",
    "transform",
}
INPUT_FIELDS = {
    "axis",
    "blocks",
    "data",
    "dataset",
    "fit_inputs",
    "fold_ids",
    "groups",
    "rows",
    "sample_ids",
    "source",
    "targets",
    "x",
    "x_ref",
    "y",
}
OMITTED = object()
# Fixed arguments of beads_apply in qualification_drivers/octave_library_operator.m.
BEADS_REFERENCE_ARGUMENTS = {
    "d": 1,
    "fc": 0.005,
    "r": 6,
    "lam0": 0.15,
    "lam1": 0.5,
    "lam2": 0.5,
}


def setting(value):
    """Keep compact recipe settings and omit fixture inputs and file locations."""
    if isinstance(value, str):
        if (
            len(value) > 160
            or value.startswith(("/", "~", "../", "./", "file:"))
            or re.match(r"[a-zA-Z]:[\\/]", value)
            or re.fullmatch(r"[a-fA-F0-9]{32,64}", value)
        ):
            return OMITTED
    elif isinstance(value, dict):
        return settings(value)
    elif isinstance(value, list):
        if len(value) > 24:
            return OMITTED
        values = [setting(item) for item in value]
        return OMITTED if any(item is OMITTED for item in values) else values
    return value


def settings(params):
    result = {}
    for name, value in params.items():
        if (
            name.lower() in INPUT_FIELDS
            or not re.fullmatch(r"[a-zA-Z_][\w.-]*", name)
            or re.search(
                r"(?:^|_)(?:sha\d*|crc\d*|digest|path|file)(?:$|_)", name.lower()
            )
        ):
            continue
        shown = setting(value)
        if shown is not OMITTED:
            result[name] = shown
    return result


def operator_name(name):
    return " ".join(name.split("(", 1)[0].replace(" / ", ".").split()).casefold()


def export(campaign, manifests):
    cases = json.loads(gzip.decompress(campaign.read_bytes()))["scopes"]
    measured = {
        (case["method"], case["scenario"], case["fixture_sha256"]): {
            operator_name(run["implementation"]): run["implementation"]
            for run in case["runs"]
            if run["role"] == "reference"
        }
        for case in cases
    }
    candidates = defaultdict(set)
    for manifest in manifests:
        for case in json.loads(manifest.read_bytes())["scenarios"]:
            for route in case["routes"]:
                role = {"methods": "native", "reference": "reference"}.get(
                    route["route"]
                )
                if role is None:
                    continue
                key = case["method"], case["scenario"], route["dataset"]["sha256"]
                if key not in measured or (role == "reference" and not measured[key]):
                    continue
                recipe = read_record(manifest.parent, route["recipe"])
                for step in recipe.get("pipeline", ()):
                    operator, params = step.get("operator"), step.get("params")
                    if operator == "qualification_diagnostic":
                        operator = step.get("implementation")
                        params = step.get("parameters")
                    if step.get("id") not in MEASURED_STEPS or not isinstance(
                        operator, str
                    ):
                        continue
                    if operator.startswith("qualification_"):
                        continue
                    if (
                        role == "reference"
                        and operator_name(operator) not in measured[key]
                    ):
                        continue
                    if (
                        not params
                        and role == "reference"
                        and key[0] == "preprocessing.baselines.beads"
                        and operator == "BEADS toolbox.beads"
                    ):
                        params = BEADS_REFERENCE_ARGUMENTS
                    concise = settings(params or {})
                    if concise:
                        operator_key = (
                            measured[key][operator_name(operator)]
                            if role == "reference"
                            else None
                        )
                        candidates[key, role, operator_key].add(
                            json.dumps(concise, sort_keys=True)
                        )

    methods = {}
    for ((method, scenario, digest), role, operator_key), values in sorted(
        candidates.items()
    ):
        if len(values) != 1:
            continue
        previous = methods.setdefault(method, {}).setdefault(
            scenario, {"fixture_sha256": digest}
        )
        if previous["fixture_sha256"] != digest:
            raise ValueError(f"{method}/{scenario} has multiple measured fixtures")
        params = json.loads(next(iter(values)))
        if role == "reference":
            previous.setdefault(role, {})[operator_key] = params
        else:
            previous[role] = params
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    payload = json.dumps(
        export(args.campaign, args.manifests),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    args.out.write_bytes(gzip.compress((payload + "\n").encode(), mtime=0))


if __name__ == "__main__":
    main()
