# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Freeze qualification inputs and declared recipes without reading earlier results."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile, ZipFile


def read_record(root: Path, entry: dict) -> dict:
    """Verify and decode a frozen dataset or recipe before executing it."""
    data = (root / entry["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"{entry['path']}: fixture changed after inventory")
    return json.loads(data)


def matched_model_recipe(root: Path, scope: dict) -> dict:
    """Resolve implicit pre-1.11 settings only for the corresponding archived controls."""
    routes = {route["route"]: route for route in scope["routes"]}
    recipe = read_record(root, routes["methods"]["recipe"])
    method = scope["method"]
    if (
        method not in {"models.local.lw_pls", "models.sparse.sparse_pls_da"}
        or "reference" not in routes
    ):
        return recipe

    reference = read_record(root, routes["reference"]["recipe"])
    control = reference["pipeline"][-1].get("operator")
    params = recipe["pipeline"][-1]["params"]
    if (
        method == "models.local.lw_pls"
        and control == "sklearn_reference.WeightedLocalPLS"
    ):
        # The archived bandwidth is max(1, n_neighbors / 2).
        params.setdefault("lambda_in_similarity", 0.0)
    elif method == "models.sparse.sparse_pls_da" and control == (
        "NumPy Chun–Keles sparse SIMPLS and class argmax"
    ):
        params.setdefault("classifier", "indicator")
    return recipe


def store(root: Path, folder: str, data: bytes) -> dict[str, str]:
    """Keep exact fixture bytes by digest so shared datasets need a single copy."""
    digest = hashlib.sha256(data).hexdigest()
    relative = Path(folder) / f"{digest}.json"
    destination = root / relative
    if not destination.exists():
        destination.write_bytes(data)
    return {"path": relative.as_posix(), "sha256": digest}


def extract(source: Path, output: Path, relative: str) -> dict:
    """Read the input and recipe members of a fixture source archive."""
    archive_path = (source / relative).resolve(strict=True)
    if not archive_path.is_relative_to(source):
        raise ValueError(f"Fixture source leaves the evidence directory: {relative}")
    with ZipFile(archive_path) as archive:
        dataset = store(output, "datasets", archive.read("dataset.json"))
        raw_recipe = archive.read("recipe.json")
        recipe = json.loads(raw_recipe)
        document = store(output, "recipes", raw_recipe)
    return {
        "dataset": dataset,
        "recipe": document,
        "language": recipe.get("language"),
        "profile": recipe.get("profile"),
        "engine": recipe.get("engine"),
    }


def grouped_index(source: Path, operation: str) -> dict:
    """Read primary fixture declarations from freshly sealed per-method indexes."""
    index = {}
    for path in sorted(source.glob("**/comparison-index.json")):
        group = json.loads(path.read_bytes())
        cases = []
        for case in group["cases"]:
            runs = {run["role"]: run["archive"] for run in case["runs"]}
            cases.append({
                "id": case["id"], "kind": operation,
                "native": str(path.parent.relative_to(source) / runs["binding"]),
                "reference": str(path.parent.relative_to(source) / runs["reference"]),
                "tolerance": case["comparisons"][0].get("atol"),
            })
        if cases:
            index[group["method_id"]] = {"cases": cases}
    if not index:
        raise ValueError(f"{source}: no fresh comparison indexes")
    return index


def inventory(source: Path, output: Path, operation: str | None = None) -> dict:
    """List each declared scenario and its binding, reference and host inputs."""
    source = source.resolve(strict=True)
    index = grouped_index(source, operation) if operation else json.loads((source / "index.json").read_bytes())
    output.mkdir(parents=True)
    (output / "datasets").mkdir()
    (output / "recipes").mkdir()
    archives = {}
    scenarios = []
    gaps = []
    for method, entry in sorted(index.items()):
        for case in entry["cases"]:
            key = {"method": method, "scenario": case["id"]}
            paths = [("methods", case["native"]), ("reference", case["reference"])]
            for archive_kind in ("variantArchives", "libraryArchives"):
                paths.extend(
                    (variant["label"], variant["path"])
                    for variant in case.get(archive_kind, ())
                )
            routes = []
            for label, path in paths:
                try:
                    if path not in archives:
                        archives[path] = extract(source, output, path)
                except (BadZipFile, KeyError, OSError, ValueError) as error:
                    gaps.append({**key, "route": label, "reason": str(error)})
                    continue
                routes.append({"route": label, **archives[path]})
            primary = {
                route["route"]: route["dataset"]["sha256"]
                for route in routes
                if route["route"] in {"methods", "reference"}
            }
            tolerance = case.get("tolerance")
            if case.get("kind") == "classification":
                tolerance = max(
                    (
                        field["atol"]
                        for field in case.get("classOutputs", ())
                        if "atol" in field
                    ),
                    default=tolerance,
                )
            scenario = {
                **key,
                "operation": case.get("kind"),
                "tolerance": tolerance,
                "routes": routes,
                "shared_primary_fixture": len(primary) == 2
                and len(set(primary.values())) == 1,
            }
            scenarios.append(scenario)
    case_keys = [(row["method"], row["scenario"]) for row in scenarios]
    if len(set(case_keys)) != len(case_keys):
        raise ValueError("Duplicate method and scenario in the fixture inventory")
    report = {
        "schema": "nirs4all-methods.qualification-fixtures.v1",
        "counts": dict(Counter(row["operation"] or "undeclared" for row in scenarios)),
        "fixture_errors": gaps,
        "scenarios": scenarios,
    }
    (output / "manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Existing declarations of fixture inputs",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grouped-operation", help="Operation of freshly sealed per-method comparison indexes")
    args = parser.parse_args()
    report = inventory(args.source, args.out, args.grouped_operation)
    print(
        json.dumps(
            {
                "counts": report["counts"],
                "fixture_errors": len(report["fixture_errors"]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
