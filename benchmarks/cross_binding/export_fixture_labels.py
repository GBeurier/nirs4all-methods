#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Export short fixture names, shapes and descriptions for the measured fixture inventory.

The output joins three read-only inputs by exact method, scenario and fixture digest: the anchored
campaign (which fixtures were measured), the frozen fixture manifests (the dataset records, verified
by digest) and the exported native parameters. See ``fixture_labels`` for the evidence rules.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from benchmarks.cross_binding.fixture_labels import (
    SCHEMA,
    anchor_table,
    build_method,
    evidence,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record


def export(campaign, manifests, settings):
    cases = json.loads(gzip.decompress(campaign.read_bytes()))["scopes"]
    native = json.loads(gzip.decompress(settings.read_bytes())) if settings else {}
    wanted = {}
    for case in cases:
        key = case["method"], case["scenario"]
        if key in wanted:
            raise ValueError(f"{key} is measured with more than one fixture digest")
        wanted[key] = case["fixture_sha256"]
    found = {}
    for manifest in manifests:
        for case in json.loads(manifest.read_bytes())["scenarios"]:
            key = case["method"], case["scenario"]
            if key not in wanted or key in found:
                continue
            for route in case["routes"]:
                if route["dataset"]["sha256"] == wanted[key]:
                    found[key] = (read_record(manifest.parent, route["dataset"]), case.get("operation"))
                    break
    anchors = anchor_table()
    methods = defaultdict(dict)
    for (method, scenario), (dataset, operation) in sorted(found.items()):
        methods[method][scenario] = (wanted[method, scenario], evidence(dataset, operation))
    labels = {}
    for method, scopes in sorted(methods.items()):
        saved = {
            scenario: entry["native"]
            for scenario, entry in native.get(method, {}).items()
            if entry.get("native") and entry.get("fixture_sha256") == wanted.get((method, scenario))
        }
        labels[method] = build_method(method, scopes, saved, anchors)
    return {
        "schema": SCHEMA,
        "coverage": coverage(wanted, labels),
        "methods": labels,
    }


def coverage(wanted, labels):
    """Honest counts of what each fixture's label rests on, and where the gaps are."""
    count = Counter()
    gaps = defaultdict(Counter)
    for method, fixtures in labels.items():
        family = method.split(".")[0]
        for entry in fixtures.values():
            count["fixtures"] += 1
            count["shape"] += bool(entry["shape"])
            count["generation"] += any(line.startswith("Generated") for line in entry["data"])
            count["declared_domain"] += any(line.startswith("Input domain") for line in entry["purpose"])
            count["parameters"] += bool(entry["params"])
            count["purpose"] += bool(entry["purpose"])
            if not entry["purpose"]:
                gaps["without_purpose"][family] += 1
            if not entry["params"]:
                gaps["without_parameters"][family] += 1
    count["campaign_scopes"] = len(wanted)
    return {**dict(sorted(count.items())), **{key: dict(sorted(value.items())) for key, value in gaps.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--settings", type=Path, help="reference-fixture-settings.json.gz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("manifests", type=Path, nargs="+")
    args = parser.parse_args()
    result = export(args.campaign, args.manifests, args.settings)
    payload = json.dumps(
        result, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    args.out.write_bytes(gzip.compress((payload + "\n").encode(), mtime=0))
    print(json.dumps(result["coverage"], indent=2))


if __name__ == "__main__":
    main()
