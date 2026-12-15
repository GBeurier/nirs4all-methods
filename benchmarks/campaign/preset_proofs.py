"""Replay package settings against each measured operand, retaining the original discrepancies."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from campaign import read, write
from project_sdk import join, load

PROFILES = {
    "python-pybaselines-baseline-rolling-ball": dict(edge_mode="linear_extrapolate"),
    "r-multiblock-predict-sopls": dict(preset="multiblock_0_8_10"),
    "r-twinning-integer-ratio-unmatched-size": dict(test_size=0.5),
    "python-sklearn-adjusted-rand-trivial-default-control": dict(
        trivial_partition="perfect_match"
    ),
}


def prepare(pairs, out):
    out.mkdir(exist_ok=True)
    records = []
    with (out / "tasks").open("w") as stream:
        for path in sorted(pairs.glob("*.references")):
            chosen = [r for r in load(path) if r["reference_id"] in PROFILES]
            if not chosen:
                continue
            tasks = {r["key"]: r for r in load(path.with_suffix(".tasks"))}
            for record in chosen:
                for step in record["steps"]:
                    task = tasks[step["key"]]
                    task["request"]["params"].update(PROFILES[record["reference_id"]])
                    line = json.dumps(task, allow_nan=False) + "\n"
                    step["operand_sha256"] = hashlib.sha256(line.encode()).hexdigest()
                    stream.write(line)
                records.append(record)
    write(out / "references.json", records)


def prove_spa(cli, pairs):
    """Use the package's own fixed length and CV fold count on every SPA design."""
    from benchmarks.cross_binding.selector_references import spa
    from measure import project_scope
    from n4m.roles import method_class

    from benchmarks.cross_binding import qualify_selector_published as lane
    from benchmarks.cross_binding.method_verdict import agrees

    for lane_name in ("s16-auswahl", "reflectance-s16-auswahl"):
        for row in read(cli / f"raw/{lane_name}.json")["cases"]:
            if row["method"] != "selection.spa":
                continue
            if row["parameters"]["preset"] != "auswahl_0_9":
                raise ValueError("Missing auswahl profile")
            scope = project_scope(
                row, validate_outputs=True, preserve_retired_controls=True
            )
            edges = scope["comparisons"]
            yield dict(
                method=row["method"],
                scenario=row["scenario"],
                fixture_sha256=row["fixture_sha256"],
                reference_id="python-auswahl-spa",
                profile="auswahl_0_9",
                delta=max(e.get("delta") or 0 for e in edges),
                agrees=all(map(agrees, edges)),
            )

    # The SDK reflectance design shares the published configuration but has
    # different operands. Use its captured request, never the synthetic seed.
    from sdk_runner import matrix

    tasks = {r["key"]: r for r in load(pairs / "reflectance-selectors.tasks")}
    reflectance = {
        r["scenario"].removeprefix("reflectance-"): r
        for r in load(pairs / "reflectance-selectors.references")
        if r["reference_id"] == "python-auswahl-spa"
    }
    cases = {item.id: item for item in spa.cases(lane) if not item.deterministic}
    for row in read(cli / "raw/selectors-deterministic.json")["cases"]:
        if row["method"] != "selection.spa":
            continue
        for item in (cases[key] for key in row["source_cells"] if key in cases):
            ref = next(
                r
                for r in row["runs"]["cli"]
                if r.get("reference_id") == "python-auswahl-spa"
            )
            x, y = lane.band_data(item.data_seed, *item.shape)
            opts = item.reference_params
            designs = [(row, ref, x, y)]
            if captured := reflectance.pop(row["scenario"], None):
                (step,) = captured["steps"]
                request = tasks[step["key"]]["request"]["inputs"]
                designs.append(
                    (captured, captured, matrix(request["X"]), matrix(request["Y"]))
                )
            for design, stock, x, y in designs:
                fitted = method_class(item.method)(
                    preset="auswahl_0_9",
                    n_components=opts["ncomp"],
                    cv=opts["cv"],
                    top_k=opts["top_k"],
                    scale=False,
                ).fit(x, y.reshape(-1, 1))
                delta = int(
                    not np.array_equal(
                        np.sort(fitted.selected_indices_),
                        np.sort(stock["output"][0]["values"]),
                    )
                )
                yield dict(
                    method=item.method,
                    scenario=design["scenario"],
                    fixture_sha256=design["fixture_sha256"],
                    reference_id=ref["reference_id"],
                    profile="auswahl_0_9",
                    delta=int(delta),
                    agrees=not delta,
                )
    if reflectance:
        raise ValueError("Missing auswahl configuration for captured SPA design")


def evaluate(cli, out, owner):
    observations = {
        item["key"]: item for sdk in ("python", "r") for item in load(out / sdk)
    }
    tasks = {item["key"]: item for item in load(out / "tasks")}
    results = []
    for r in read(out / "references.json"):
        # Rolling ball is row-local. Exercise the native profile on every row,
        # including a single spectrum outside the SDK calibration contract.
        if r["reference_id"] == "python-pybaselines-baseline-rolling-ball":
            from n4m.roles import method_class
            from sdk_runner import matrix

            from benchmarks.cross_binding.qualification_validation import budget

            (step,) = r["steps"]
            request = tasks[step["key"]]["request"]
            x = matrix(request["inputs"]["X"])
            actual = (
                method_class(r["method"])(**request["params"])
                .fit(x)
                .transform(matrix(request["eval"]["X"]))
            )
            scores = [budget(actual, r["output"][0]["values"])]
        else:
            scope = join(r, observations, owner)
            scores = [e["validation"] for e in scope["comparisons"]]
        results.append(
            dict(
                method=r["method"],
                scenario=r["scenario"],
                fixture_sha256=r["fixture_sha256"],
                reference_id=r["reference_id"],
                profile=PROFILES[r["reference_id"]],
                delta=max(e.get("max_abs_diff", 0) for e in scores),
                agrees=all(e.get("agrees_1e12", e["within_budget"]) for e in scores),
            )
        )
    results.extend(prove_spa(cli, out.parent / "pairs"))
    write(out / "proofs.json", results)


if __name__ == "__main__":
    root = Path(sys.argv[2])
    if sys.argv[1] == "prepare":
        prepare(root / "pairs", root / "presets")
    else:
        evaluate(
            Path(sys.argv[3]), root / "presets", (root / "owner").read_text().strip()
        )
