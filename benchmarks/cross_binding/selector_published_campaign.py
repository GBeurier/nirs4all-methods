# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Write published selector evidence as anchored-campaign cases.

    python -m benchmarks.cross_binding.selector_published_campaign \
        <dir>/selector-published-reference-v1.json --out <campaign-dir>

The input is the artifact of ``qualify_selector_published.py --time-repeats N``. One
scope is one method, data set and native parameter set. Its runs, all in CLI mode:

* ``cli-cpp-dev-release`` (native): the output of the native fit that replays the
  primary reference's recorded draws (or, without a primary, those of a secondary
  run with recorded draws);
* ``cli-reference`` (primary) and ``cli-secondary-<id>`` (secondary): the outputs of
  the published implementations.

Every clock is the median of N in-process calls after one discarded warm-up, each
side on its own random stream: the native fit through the C ABI without draws, the
references without recording. Parity comes from the draw-replay outputs; timing
needs none. Deterministic cases compare direct fits. A stochastic secondary on
its own stream (``uses_draws`` false) is measured against
the native output of its scope and never changes the verdict.

Pass ``<campaign-dir>`` to ``report_anchored_campaign.py`` as one more campaign
directory. The SDK mode of these scopes is empty (published as pending).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.qualify_selector_published import band_data

NATIVE_ID = "cli-cpp-dev-release"
PRIMARY_ID = "cli-reference"
# Harness labels whose stock source is independently verified by the runner.
REFERENCE_ALIASES = {
    "auswahl::SPA": "python-auswahl-spa",
    "auswahl::VIP_SPA": "python-auswahl-vip-spa",
    "libPLS 1.95 carspls (primary)": "gnu-octave-libpls-1-95-carspls",
    "libPLS 1.95 randomfrog_pls (primary)": "gnu-octave-libpls-1-95-randomfrog-pls",
    "libPLS 1.95 mcuvepls (primary)": "gnu-octave-libpls-1-95-mcuvepls",
    "Deng 2014 vissa.m (primary)": "gnu-octave-deng-vissa-2014",
}


def declared_reference(method, cell):
    declared = reference_model.declaration(method)
    identity = cell.get("reference_id") or REFERENCE_ALIASES.get(cell["reference"])
    for role, entries in (
        (reference_model.PRIMARY, [declared["primary"], *declared.get("additional_primaries", ())]),
        (reference_model.SECONDARY, declared["secondaries"]),
    ):
        for entry in entries:
            if not entry:
                continue
            if identity == entry["id"] or (
                identity is None
                and cell["reference"] in (entry["implementation"], *entry.get("match", ()))
            ):
                return entry, role
    return None



def timing_scope(repeats: int, deterministic: bool = False) -> str:
    call = "In-process selector call"
    if not deterministic:
        call += " on its own random stream"
    return (
        f"{call}, median of {repeats} calls after one discarded warm-up"
    )


def fixture_sha256(seed: int, shape) -> str:
    X, y = band_data(seed, *shape)
    digest = hashlib.sha256()
    for array in (X, y):
        digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    return digest.hexdigest()


def output(fields: dict) -> list[dict]:
    return [
        {
            "name": name,
            "values": values,
            "dtype": "int64" if name == "selected" else "float64",
        }
        for name, values in fields.items()
    ]


def reference_run(method: str, cell: dict, scope: str) -> dict:
    entry, role = declared_reference(method, cell)
    identifier = PRIMARY_ID if role == reference_model.PRIMARY else f"cli-secondary-{entry['id']}"
    recorded_versions = cell.get("reference_versions", {})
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
        "versions": recorded_versions,
        "output": output(cell["outputs"]["reference"]),
    }
    if entry.get("version") in recorded_versions.values():
        run["version"] = entry["version"]
    return run


def comparisons(native: dict, reference: dict, atol: float, rtol: float, divergence):
    """Selection and trace rows between the native anchor and one reference."""
    fields = {
        name: {"n": n, "r": r}
        for name, n, r in (
            (block["name"], block["values"], other["values"])
            for block in native["output"]
            for other in reference["output"]
            if other["name"] == block["name"]
        )
    }
    secondary = reference["reference_role"] == reference_model.SECONDARY
    left, right = (reference, native) if secondary else (native, reference)
    rows = []
    for name, pair in fields.items():
        if name == "selected":
            delta = len(set(pair["n"]) ^ set(pair["r"]))
            row = {"metric": "Selected column differences", "delta": delta, "atol": 0,
                   "status": "pass" if delta == 0 else "fail"}
        else:
            n, r = np.asarray(pair["n"], float), np.asarray(pair["r"], float)
            if n.shape != r.shape:
                delta, within = None, False
            else:
                diff = np.abs(n - r)
                delta = float(diff.max(initial=0.0))
                within = bool(np.all(diff <= atol + rtol * np.abs(r)))
            row = {"metric": f"{name} absolute error", "delta": delta, "atol": atol,
                   "status": "pass" if within else "fail"}
        rows.append({
            "mode": "cli",
            "left": left["id"],
            "right": right["id"],
            **row,
            "reason": divergence if row["status"] == "fail" and divergence else None,
            "timing_paired": True,
        })
    return rows


def scopes(artifact: dict):
    """Group the measured cells by method, data set and native parameters."""
    groups: dict[tuple, list[dict]] = {}
    for cell in artifact["cells"]:
        if cell["status"] not in ("pass", "fail", "measured"):
            continue
        matched = declared_reference(cell["method"], cell)
        if matched is None:
            continue
        if artifact["time_repeats"] and not cell.get("timing"):
            raise ValueError(f"{cell['id']}: run the harness with --time-repeats")
        key = (
            cell["method"],
            cell["data"]["seed"],
            tuple(cell["data"]["shape"]),
            json.dumps(cell["parameters"], sort_keys=True),
        )
        if cell.get("deterministic") and matched[1] == reference_model.SECONDARY:
            # Each deterministic candidate has the native fields of its own
            # comparison profile, which can differ from the primary's fields.
            key = (*key, cell["id"])
        groups.setdefault(key, []).append(cell)
    return groups


def case(key, cells, artifact) -> dict:
    method, seed, shape, parameters, *candidate = key
    anchors = [c for c in cells if c["uses_draws"] or c.get("deterministic")]
    if len(anchors) != 1:
        raise ValueError(f"{method} {seed} {shape}: expected one native output, got {len(anchors)}")
    [anchor] = anchors
    repeats = artifact["time_repeats"]
    scope = timing_scope(repeats, bool(anchor.get("deterministic")))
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
    runs, rows = [native], []
    for cell in sorted(cells, key=lambda c: not c["uses_draws"]):
        reference = reference_run(method, cell, scope)
        declared = reference_model.declaration(method)
        divergence = next(
            (s.get("divergence") for s in declared["secondaries"]
             if s["id"] == reference["reference_id"]),
            None,
        )
        runs.append(reference)
        rows += comparisons(native, reference, budget["atol"], budget["rtol"], divergence)
    profile_key = parameters if not candidate else json.dumps([parameters, *candidate])
    digest = hashlib.sha256(profile_key.encode()).hexdigest()[:8]
    short = method.removeprefix("selection.")
    return {
        "method": method,
        "scenario": f"{short}_select-{shape[0]}x{shape[1]}-{seed}-{digest}",
        "fixture_sha256": fixture_sha256(seed, shape),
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
    print(f"wrote {len(groups)} selector scopes to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
