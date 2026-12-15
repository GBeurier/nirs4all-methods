# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Write the draw-injection exemplars as anchored-campaign cases.

    python -m benchmarks.cross_binding.draws_published_campaign \\
        <dir>/draws-published-reference-v1.json --out <campaign-dir>

The input is the artifact of ``qualify_draws_published.py --time-repeats N``. One
scope is one method, data set and native parameter set. Its runs, all in CLI mode:

* ``cli-cpp-dev-release`` (native): the native output that replays the primary
  reference's recorded draws (or a secondary's, when the scope has no primary cell);
* ``cli-reference`` (primary) and ``cli-secondary-<id>`` (secondary): the outputs
  of the published implementations, each on the same recorded draws.

Every clock is the median of N calls after one discarded warm-up, each side on its
own random stream (native through the C ABI without draws, references without
recording; vegan adonis2 is timed inside R). Pass ``<campaign-dir>`` to
``report_anchored_campaign.py`` as one more campaign directory. The SDK mode of
these scopes is empty (published as pending).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.qualify_draws_published import band_data, design_data
from benchmarks.cross_binding.selector_published_campaign import comparisons, output

NATIVE_ID = "cli-cpp-dev-release"
PRIMARY_ID = "cli-reference"
TIMING_SCOPE = (
    "In-process call on its own random stream, median of {} calls after one warm-up"
)


def fixture_arrays(method: str, seed: int, shape) -> list[np.ndarray]:
    """The arrays a scope runs on (qualify_draws_published data generators)."""
    if method == "diagnostics.permanova":
        return list(design_data(seed, *shape))
    X, y = band_data(seed, *shape)
    if method in (
        "models.ensembles.bagging_pls",
        "models.ensembles.random_subspace_pls",
    ):
        return [X, y, band_data(seed + 1000, 9, shape[1])[0]]
    return [X]


def fixture_sha256(method: str, seed: int, shape) -> str:
    digest = hashlib.sha256()
    for array in fixture_arrays(method, seed, shape):
        digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()


def reference_run(method: str, cell: dict, scope: str) -> dict:
    declared = reference_model.declaration(method)
    if declared["primary"] and declared["primary"]["id"] == cell["reference_id"]:
        entry, identifier, role = (
            declared["primary"],
            PRIMARY_ID,
            reference_model.PRIMARY,
        )
    else:
        entry = next(
            s for s in declared["secondaries"] if s["id"] == cell["reference_id"]
        )
        identifier = f"cli-secondary-{entry['id']}"
        role = reference_model.SECONDARY
    run = {
        "id": identifier,
        "role": "reference",
        "reference_role": role,
        "reference_id": entry["id"],
        "mode": "cli",
        "implementation": entry["implementation"],
        "language": entry["language"],
        "elapsed_ms": median(cell["timing"]["reference_ms"]) if cell.get("timing") else None,
        "timing_scope": scope,
        "versions": cell.get("reference_versions", {}),
        "output": output(cell["outputs"]["reference"]),
    }
    versions = cell.get("reference_versions", {})
    version_key = {
        "python-scikit-learn-baggingregressor": "scikit-learn",
        "r-r-pls-simpls-fit-on-matched-bootstrap-draws": "pls",
    }.get(entry["id"])
    if version_key in versions:
        run["version"] = versions[version_key].replace("2.8.5", "2.8-5")
    return run


def scopes(artifact: dict) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = {}
    for cell in artifact["cells"]:
        if cell["status"] not in ("pass", "fail"):
            continue
        declared = reference_model.declaration(cell["method"])
        identities = {
            spec["id"] for spec in (declared["primary"], *declared["secondaries"]) if spec
        }
        if cell["reference_id"] not in identities:
            continue
        if artifact["time_repeats"] and not cell.get("timing"):
            raise ValueError(f"{cell['id']}: run the harness with --time-repeats")
        key = (
            cell["method"],
            cell["data"]["seed"],
            tuple(cell["data"]["shape"]),
            json.dumps(cell["parameters"], sort_keys=True),
        )
        groups.setdefault(key, []).append(cell)
    return groups


def case(key, cells, artifact) -> dict:
    method, seed, shape, parameters = key
    primary = reference_model.declaration(method)["primary"]
    primary_id = primary["id"] if primary else None
    # The native output replays the primary's draws, or a secondary's when the
    # scope has no primary cell.
    anchors = [c for c in cells if c["reference_id"] == primary_id] or cells
    if len(anchors) != 1:
        raise ValueError(
            f"{method} {seed} {shape}: expected one anchor cell, got {len(anchors)}"
        )
    [anchor] = anchors
    scope = TIMING_SCOPE.format(artifact["time_repeats"])
    native = {
        "id": NATIVE_ID,
        "role": "native",
        "mode": "cli",
        "implementation": "n4m C++",
        "language": "C++",
        "elapsed_ms": median(anchor["timing"]["native_ms"]) if anchor.get("timing") else None,
        "timing_scope": scope,
        "version": artifact["native_version"],
        "build": "dev-release",
        "output": output(anchor["outputs"]["native"]),
    }
    budget = artifact["tolerance"]
    declared = reference_model.declaration(method)
    runs, rows = [native], []
    for cell in sorted(cells, key=lambda c: c is not anchor):
        reference = reference_run(method, cell, scope)
        divergence = next(
            (
                s.get("divergence")
                for s in declared["secondaries"]
                if s["id"] == reference["reference_id"]
            ),
            None,
        )
        runs.append(reference)
        rows += comparisons(
            native, reference, budget["atol"], budget["rtol"], divergence
        )
    digest = hashlib.sha256(parameters.encode()).hexdigest()[:8]
    short = method.rsplit(".", 1)[-1]
    return {
        "method": method,
        "scenario": f"{short}_draws-{shape[0]}x{shape[1]}-{seed}-{digest}",
        "fixture_sha256": fixture_sha256(method, seed, shape),
        "revision": artifact["source_revision"],
        "host": artifact["host"],
        "parameters": json.loads(parameters),
        "source_cells": [cell["id"] for cell in cells],
        "gaps": [],
        "comparisons": rows,
        "runs": {"cli": runs, "sdk": []},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    artifact = json.loads(args.artifact.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    groups = scopes(artifact)
    for index, (key, cells) in enumerate(sorted(groups.items())):
        (args.out / f"{index:04d}.json").write_text(
            json.dumps(case(key, cells, artifact), indent=1, allow_nan=False) + "\n"
        )
    print(f"wrote {len(groups)} draw-injection scopes to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
