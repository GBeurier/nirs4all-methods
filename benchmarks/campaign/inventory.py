"""Generate one row per working-tree catalog method for both campaign phases."""

import csv
import gzip
import json
import re
import sys
from pathlib import Path

import yaml
from campaign import ARCHIVE, ROOT
from lanes import archived_scopes

from benchmarks.cross_binding import qualify_selector_published as selectors
from benchmarks.cross_binding import reference_model


def md(path, headers, rows):
    def format_cell(value):
        return str(value).replace("|", r"\|").replace("\n", " ")

    with path.open("w") as stream:
        print("| " + " | ".join(headers) + " |", file=stream)
        print("| " + " | ".join("---" for _ in headers) + " |", file=stream)
        for row in rows:
            print("| " + " | ".join(map(format_cell, row)) + " |", file=stream)


def mapped():
    from collections import defaultdict

    from benchmarks.cross_binding import (
        qualify_draws_published,
        qualify_published_diagnostics,
        s17a_published,
    )
    from benchmarks.cross_binding.model_references.run import all_cases
    from benchmarks.cross_binding.selector_references import (
        deterministic,
        itoolbox,
        libpls_irf,
        plsvarsel_selectors,
        spa,
    )

    result = defaultdict(set)
    fixture_paths = defaultdict(set)
    for operation in (
        "spectra",
        "prediction",
        "folds",
        "retention",
        "classification",
        "diagnostics",
        "selection",
        "domain",
        "mixture",
        "stack",
    ):
        for root, scope, _ in archived_scopes(ARCHIVE, operation):
            result[scope["method"]].add(f"archived-{operation}")
            fixture_paths[scope["method"]].add(root.name)
    for source, lane in (
        (selectors.all_cases(), "selectors-published"),
        (
            (
                cell
                for m in (deterministic, itoolbox, libpls_irf, plsvarsel_selectors, spa)
                for cell in m.cases(selectors)
            ),
            "selectors-deterministic",
        ),
        (qualify_draws_published.all_cases(), "draws-published"),
        (all_cases(set()), "compat-models"),
        (s17a_published.cases(), "s17a"),
    ):
        for cell in source:
            result[cell.method].add(lane)
    for method in qualify_published_diagnostics.REFERENCES:
        result[method].add("s17b")
    result["preprocessing.scatter.vsn"].update(("vsn-mba", "vsn-fruitnir"))
    for name in (
        "selection.swpa_pls",
        "selection.uve",
        "selection.enpls_fs",
        "selection.ga",
    ):
        result[name].add("s16-r")
    for name in (
        "selection.cars",
        "selection.cars_auswahl",
        "selection.random_frog",
        "selection.irf",
        "selection.vissa",
        "selection.vip_spa",
        "selection.spa",
    ):
        result[name].add("s16-auswahl")
    for doc in (ROOT / "catalog/methods").glob("*.yaml"):
        data = yaml.safe_load(doc.read_text())
        for profile in data.get("parity", {}).get("profiles", []):
            test = profile.get("test", "")
            if any(
                name in test
                for name in (
                    "s17a_analytic",
                    "s17b_analytic",
                    "catalog_analytic_profiles",
                    "catalog_cluster_statistics",
                )
            ):
                result[data["method_id"]].add("original-witnesses (witness)")
            if any(
                name in test
                for name in ("compatibility", "kneen_pascal", "mdatools_intervals")
            ):
                result[data["method_id"]].add("compat-witnesses (witness)")
    return result, fixture_paths


def operator(method, data, python_classes, r_constructors):
    descriptor = data.get("estimator") or {}
    roles = descriptor.get("roles", [])
    if isinstance(roles, str):
        roles = yaml.safe_load(roles)
    role = ", ".join(roles) or "dedicated ABI"
    py = python_classes.get(method)
    r = r_constructors.get(method)
    if roles and any(
        x in roles for x in ("regressor", "classifier", "transformer", "selector")
    ):
        route = "Typed DAG estimator controller. Verify named fit operands and export."
    elif "splitter" in roles:
        route = "DAG SplitInvocation and FoldSet. Verify ordered IDs, groups, seeds and refit scope."
    elif "augmenter" in roles:
        route = "DAG augmentation controller. Verify appending/replacement, parents, targets and draws."
    elif "sample_filter" in roles or "filter" in roles:
        route = "DAG FitObservation retention and row remap. Verify training-only execution."
    else:
        route = "Procedure/result observer or dedicated SDK adapter. Verify typed inputs and export."
    py = f"n4m.roles.{py}" if py else "Dedicated or missing Python operator"
    r = f"n4m::{r}" if r else "Dedicated or missing R operator"
    return role, py, r, route


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    from current_references import ORIGINALS
    from reference_routes import reference_routes

    lanes, inputs = mapped()
    reference_lanes = reference_routes()
    for (method, _), mapped_lanes in reference_lanes.items():
        lanes[method].update(mapped_lanes)
    for method in ORIGINALS:
        lanes[method].add("original-anchors")
    classes = re.findall(
        r"^class (\w+)\(.*?\):\n.*?``([\w.]+)``",
        (ROOT / "bindings/python/src/n4m/roles/_generated.py").read_text(),
        flags=re.MULTILINE,
    )
    python_classes = {method: name for name, method in classes}
    r_text = (ROOT / "bindings/r/n4m/R/estimator_roles_generated.R").read_text()
    r_constructors = {}
    for match in re.finditer(r"^(\w+) <- function\(", r_text, re.MULTILINE):
        chunk = r_text[match.end() :].split("\n}", 1)[0]
        if identity := re.search(r'"((?:[\w]+\.)+[\w]+)"', chunk):
            if match[1].startswith("n4m_"):
                r_constructors.setdefault(identity[1], match[1])
    old = json.load(gzip.open(ROOT / "docs/benchmarks/anchored-campaign.json.gz", "rt"))
    old_counts = {}
    for scope in old["scopes"]:
        old_counts[scope["method"]] = old_counts.get(scope["method"], 0) + 1
    phase1, phase2 = [], []
    for path in sorted((ROOT / "catalog/methods").glob("*.yaml")):
        data = yaml.safe_load(path.read_text())
        method = data["method_id"]
        declaration = reference_model.declaration(method)
        primary = declaration["primary"]
        references = [
            primary,
            *declaration.get("additional_primaries", ()),
            *declaration["secondaries"],
        ]
        cli_only = [
            spec["id"]
            for spec in references
            if spec and set(spec.get("modes", ())) == {"cli"}
        ]
        automatic = [lane for lane in sorted(lanes[method]) if "witness" not in lane]
        if primary:
            status = (
                "Planned fixture"
                if reference_lanes[method, primary["id"]]
                else "GAP — no current primary lane"
            )
        else:
            lanes[method].update(
                ("original-witnesses (witness)", "bindings-dev-release")
            )
            status = (
                "Native and binding evidence + analytic witness"
                if automatic
                else "GAP — no native fixture"
            )
        phase1.append(
            (
                method,
                old_counts.get(method, 0),
                ", ".join(sorted(lanes[method])) or "None",
                status,
                primary["id"] if primary else "Portable C++ with independent witness",
                ", ".join(
                    spec["id"] for spec in declaration.get("additional_primaries", ())
                )
                or "—",
                ", ".join(spec["id"] for spec in declaration["secondaries"]) or "—",
                "; ".join(
                    f"{spec['id']} → {', '.join(sorted(reference_lanes[method, spec['id']])) or 'unmapped'}"
                    for spec in (
                        primary,
                        *declaration.get("additional_primaries", ()),
                        *declaration["secondaries"],
                    )
                    if spec
                )
                or "—",
                ", ".join(sorted(inputs[method]))
                or "Versioned adapter fixtures / none",
            )
        )
        phase2.append(
            (
                method,
                *operator(method, data, python_classes, r_constructors),
                primary["id"] if primary else "Portable C++",
                ", ".join(cli_only) or "—",
            )
        )
    headers = (
        "Method ID",
        "v1 scopes",
        "Phase 1 lanes",
        "Status",
        "Current primary",
        "Additional primaries",
        "Declared secondaries",
        "Reference lanes by identity",
        "Frozen input roots",
    )
    md(out / "catalog-cli.md", headers, phase1)
    with (out / "catalog-cli.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(headers)
        writer.writerows(phase1)
    md(
        out / "catalog-sdk-operators.md",
        (
            "Method ID",
            "Native role",
            "Python operator candidate",
            "R operator candidate",
            "SDK work to verify",
            "Current primary",
            "Explicit CLI-only reference IDs",
        ),
        phase2,
    )
    print(
        f"{len(phase1)} catalog IDs, {sum('GAP' in row[3] for row in phase1)} without a mapped anchored lane"
    )
    print(
        f"{len(phase2)} SDK method rows, {sum(row[-1] != '—' for row in phase2)} methods with explicitly CLI-only references"
    )


if __name__ == "__main__":
    main()
