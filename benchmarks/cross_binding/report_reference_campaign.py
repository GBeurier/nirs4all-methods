# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Join only this campaign's recorded deltas and times to its declared fixture identities."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

PRIMARY = (
    "r-paired-reference-confirmed",
    "octave-paired-confirmed",
    "spectra-paired-dev-release-confirmed",
    "augmentation-paired-sealed",
    "airpls-paired-confirmed",
    "typed-retention",
    "typed-diagnostics",
    "typed-diagnostics-stock",
    "typed-folds-confirmed",
    "typed-classification-public",
    "typed-selection-confirmed",
    "aom-paired",
)
VARIANTS = {
    "r-paired-blas-on": "R and reference on BLAS",
    "r-paired-omp-on": "R and reference on OpenMP",
    "r-paired-blas-omp": "R and reference on BLAS and OpenMP",
    "r-paired-cuda-on-verified": "R and reference on CUDA build",
    "spectra-paired-blas-on": "Python and reference on BLAS",
    "spectra-paired-omp-on": "Python and reference on OpenMP",
    "spectra-paired-blas-omp": "Python and reference on BLAS and OpenMP",
    "spectra-paired-cuda-on": "Python and reference on CUDA build",
    "r-stock-libraries-all": "Stock R library",
    "octave-native-spectra-public": "Octave spectral binding and SDK",
    "beads-pybaselines-paired": "pybaselines BEADS",
    "r-diagnostic-stock": "Stock R diagnostic library",
    "r-diagnostic-binding": "Methods R diagnostics binding and SDK",
    "r-selection-stock-confirmed": "Stock R selector",
    "octave-stock-selection": "Stock libPLS selector",
    "python-pyswarms-public": "Stock PySwarms selector",
    "kernel-native-paired": "Native prediction on dev-release",
    "prediction-observed-dispatch": "Observed Python prediction backend",
    "aom-observed-dispatch": "Observed AOM backend",
    "interval-sdk-variants": "Direct and SDK interval selection",
    "retention-variants-confirmed": "Direct and SDK retention bindings",
    "octave-beads-spectra": "Octave spectral binding and SDK",
    **{
        f"beads-pybaselines-{profile}": f"BEADS on {profile}"
        for profile in ("blas-on", "omp-on", "blas-omp")
    },
    **{
        f"native-prediction-{profile}-confirmed": f"Native prediction on {profile}"
        for profile in ("dev-release", "blas-on", "omp-on", "blas-omp", "cuda-on")
    },
}
SDK_SPECTRA = {
    "r-spectra-sdk-public": ("r", "R SDK spectra"),
    "wasm-spectra-sdk-timed": ("js-wasm", "WASM SDK spectra"),
    "rust-linked-spectra-sdk-timed": ("rust-linked", "Rust linked SDK spectra"),
    "rust-dynamic-spectra-sdk-timed": ("rust-dynamic", "Rust dynamic SDK spectra"),
    "r-beads-spectra": ("r", "R SDK spectra"),
    "wasm-beads-spectra": ("js-wasm", "WASM SDK spectra"),
    "rust-linked-beads-spectra": ("rust-linked", "Rust linked SDK spectra"),
    "rust-dynamic-beads-spectra": ("rust-dynamic", "Rust dynamic SDK spectra"),
}
HOST_ROUTES = {
    "r": "R SDK archive",
    "js-wasm": "Core WASM SDK archive",
    "rust-linked": "Core Rust SDK · linked archive",
    "rust-dynamic": "Core Rust SDK · dynamic archive",
    "octave": "Octave SDK archive",
}
FIXTURE_ROUTE_ALIASES = {
    "Octave MEX via DAG-ML archive": HOST_ROUTES["octave"],
    "Octave via DAG-ML archive": HOST_ROUTES["octave"],
}
SPECTRAL_ROUTES = {
    "Octave spectral binding and SDK": HOST_ROUTES["octave"],
    "R SDK spectra": HOST_ROUTES["r"],
    "WASM SDK spectra": HOST_ROUTES["js-wasm"],
    "Rust linked SDK spectra": HOST_ROUTES["rust-linked"],
    "Rust dynamic SDK spectra": HOST_ROUTES["rust-dynamic"],
    "Python and reference on BLAS": "BLAS build archive",
    "BEADS on blas-on": "BLAS build archive",
    "Python and reference on OpenMP": "OpenMP build archive",
    "BEADS on omp-on": "OpenMP build archive",
    "Python and reference on BLAS and OpenMP": "BLAS + OpenMP build archive",
    "BEADS on blas-omp": "BLAS + OpenMP build archive",
    "pybaselines BEADS": "pybaselines SDK archive",
}
MEASURED = {"pass", "warning", "measured"}
PAIR_KEYS = (
    ("cli-methods", "cli-reference", "cli_method_vs_cli_reference"),
    ("sdk-methods", "sdk-reference", "sdk_method_vs_sdk_reference"),
    ("cli-methods", "sdk-methods", "cli_method_vs_sdk_method"),
    ("cli-reference", "sdk-reference", "cli_reference_vs_sdk_reference"),
)
DELTA_FIELDS = {
    "relative_rmse": "relative RMSE",
    "max_abs_error": "maximum absolute error",
    "max_absolute_error": "maximum absolute error",
    "max_absolute_difference": "maximum absolute error",
    "maximum_absolute_difference": "maximum absolute error",
    "membership_differences": "membership differences",
    "order_differences": "order differences",
    "different_labels": "different class labels",
    "measured_difference": "measured difference",
}


def read(path: Path):
    return json.loads(path.read_bytes())


def identity(row: dict) -> tuple[str, str]:
    return row["method"], row["scenario"]


def regression(
    campaign: Path,
    cli_folder: str = "python-regression-cli-confirmed",
    sdk_folder: str = "python-regression-sdk",
) -> list:
    cli_file = campaign / cli_folder / "summary.json"
    if not cli_file.exists():
        return []
    cli = {identity(r): r for r in read(cli_file)["observations"]}
    result = []
    for sdk in read(campaign / sdk_folder / "summary.json")["observations"]:
        key = identity(sdk)
        if key not in cli:
            continue
        direct = cli[key]
        if direct["status"] == "refused":
            result.append(direct)
            continue
        if sdk["fixture_sha256"] != direct["dataset_sha256"]:
            raise ValueError(
                f"{key}: the regression CLI and SDK used different fixtures"
            )
        checks = {**direct["checks"], "sdk_method_vs_sdk_reference": sdk["value"]}
        result.append(
            {
                **sdk,
                "status": "pass"
                if direct["status"] == sdk["status"] == "pass"
                else "fail",
                "timing_scope": "CLI calibration refit and holdout. SDK CV, refit and holdout",
                "comparisons": [
                    {
                        "left": left,
                        "right": right,
                        "relative_rmse": checks[name],
                        "tolerance": direct["tolerance"],
                        "status": "pass"
                        if checks[name] <= direct["tolerance"]
                        else "fail",
                        **(
                            {
                                "fold_relative_rmse": [
                                    fold["relative_rmse"] for fold in direct["folds"]
                                ]
                            }
                            if name == "cli_method_vs_cli_reference"
                            else {}
                        ),
                    }
                    for left, right, name in PAIR_KEYS
                ],
                "elapsed_ms": {
                    "cli-methods": direct["cpp_compute_ms"],
                    "cli-reference": direct["reference_compute_ms"],
                    "sdk-methods": sdk["elapsed_ms"]["binding"],
                    "sdk-reference": sdk["elapsed_ms"]["reference"],
                },
            }
        )
    return result


def weightings(campaign: Path) -> list:
    path = campaign / "weighted-paired-timed/summary.json"
    if not path.exists():
        return []
    return [
        {
            **row,
            "method": "models.regularized.weighted_pls",
            "scenario": row["source_fixture"],
            "corrected_scenario": row["scenario"],
            "comparisons": [
                {
                    "left": left,
                    "right": right,
                    "relative_rmse": row["relative_rmse"][name],
                    "tolerance": row["tolerance"],
                    "status": row["status"],
                }
                for left, right, name in PAIR_KEYS
            ],
        }
        for row in read(path)
    ]


def spectral_sdk_rows(campaign: Path):
    direct = {}
    for folder, source in (
        ("direct-r-wasm-spectra", "fresh-spectral-sdk-sources"),
        ("direct-rust-spectra", "fresh-spectral-sdk-sources"),
        ("direct-beads-spectra", "fresh-beads-sdk-sources"),
    ):
        report = campaign / folder / "summary.json"
        if not report.exists():
            continue
        root = campaign / source
        anchors = {}
        for method, entry in read(root / "index.json").items():
            for case in entry["cases"]:
                with (root / case["native"]).open("rb") as stream:
                    anchors[method, case["id"]] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
        for row in read(report)["observations"]:
            key = identity(row)
            direct[(row["family"], *key)] = row, anchors[key]
    for folder, (family, lane) in SDK_SPECTRA.items():
        root = campaign / folder
        if not (root / "summary.json").exists():
            continue
        for path in sorted(root.glob("**/comparison-index.json")):
            index = read(path)
            for case in index["cases"]:
                [run] = case["runs"]
                runtime = run["runtime"]
                key = family, index["method_id"], case["id"]
                if key not in direct:
                    continue
                standalone, anchor = direct[key]
                [cli_edge] = standalone["comparisons"]
                [sdk_edge] = case["comparisons"]
                dataset = runtime["source_dataset_sha256"]
                if (
                    dataset != standalone["fixture_sha256"]
                    or anchor != sdk_edge["left_archive_sha256"]
                    or cli_edge["max_abs_error"] != 0
                    or sdk_edge["max_abs_error"] != 0
                ):
                    raise ValueError(
                        f"{path}: CLI and SDK need exact agreement with one spectral anchor"
                    )
                cli, sdk = cli_edge["left"], f"sdk-{family}"
                yield (
                    lane,
                    {
                        "method": key[1],
                        "scenario": key[2],
                        "fixture_sha256": dataset,
                        "status": "pass",
                        "elapsed_ms": {
                            cli: standalone["elapsed_ms"][cli],
                            sdk: runtime["elapsed_ms"],
                        },
                        "comparisons": [
                            {
                                "left": cli,
                                "right": sdk,
                                "max_abs_error": 0.0,
                                "atol": 0.0,
                                "status": "pass",
                                "reason": "Exact equality with the same archived projection",
                            }
                        ],
                        "timing_scope": "CLI host call. "
                        + runtime.get(
                            "timing_scope", "Public SDK fit and held-out preprocessing"
                        ),
                    },
                )


def edge_rows(row: dict, scope: dict, lane: str):
    checksum = row.get("fixture_sha256") or scope["routes"][0]["dataset"]["sha256"]
    source_sha = row.get("source_dataset_sha256", checksum)
    if source_sha != scope["routes"][0]["dataset"]["sha256"]:
        raise ValueError(f"{identity(row)}: a measurement used a different dataset")
    setup = {
        "method": row["method"],
        "scenario": row.get("corrected_scenario", row["scenario"]),
        "fixture_sha256": checksum,
        "fixture_operation": scope["operation"] or "regression",
        "lane": row.get("variant") or lane,
        "scenario_status": row["status"],
        "timing_scope": row.get("timing_scope", "See campaign methodology"),
        "reference_kind": row.get("reference_kind"),
    }

    def endpoint(name: str) -> str:
        return name.replace("out-n4a-", "cli-").replace("in-n4a-", "sdk-")

    timings = {
        endpoint(name): elapsed for name, elapsed in row.get("elapsed_ms", {}).items()
    }
    edges = row.get("comparisons", ())
    if not edges:
        yield {**setup, "verdict": row["status"], "notes": row.get("reason")}
    for edge in edges:
        left, right = (endpoint(edge[key]) for key in ("left", "right"))
        fields = edge.get("fields") or [edge]
        for field in fields:
            metrics = {
                name: field[k]
                for k, name in DELTA_FIELDS.items()
                if field.get(k) is not None
            }
            if field.get("delta") is not None:
                metric = field["metric"]
                metrics[DELTA_FIELDS.get(metric, metric)] = field["delta"]
            if field.get("fold_relative_rmse", field.get("fold_deltas")):
                metrics["maximum fold delta"] = max(
                    field.get("fold_relative_rmse", field.get("fold_deltas"))
                )
            for metric, delta in metrics.items() or [("scientific check", None)]:
                yield {
                    **setup,
                    "left": left,
                    "right": right,
                    "field": field.get("field"),
                    "metric": metric,
                    "delta": delta,
                    "atol": field.get("atol", edge.get("tolerance")),
                    "rtol": field.get("rtol"),
                    "verdict": edge["status"],
                    "left_ms": timings.get(left),
                    "right_ms": timings.get(right),
                    "notes": edge.get("reason"),
                }


def write_csv(out: Path, rows: list):
    keys = (
        "method",
        "scenario",
        "fixture_sha256",
        "fixture_operation",
        "lane",
        "scenario_status",
        "reference_kind",
        "timing_scope",
        "left",
        "right",
        "field",
        "metric",
        "delta",
        "atol",
        "rtol",
        "left_ms",
        "right_ms",
        "verdict",
        "notes",
    )
    with out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def declared_label(lane: str, row: dict, scope: dict) -> str:
    if scope["operation"] == "spectra":
        return SPECTRAL_ROUTES.get(lane, "")
    if (
        scope["operation"] == "retention"
        and lane == "Direct and SDK retention bindings"
    ):
        family = row["variant"].split()[0]
        return HOST_ROUTES[family]
    if lane == "Native prediction on dev-release" and row.get("family") in HOST_ROUTES:
        if all(
            key in row.get("elapsed_ms", {}) for key in ("cli-methods", "sdk-methods")
        ):
            return HOST_ROUTES[row["family"]]
        return ""
    if lane == "Stock libPLS selector":
        return "libPLS SDK archive"
    return row.get("variant", "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--supplemental-result",
        nargs=2,
        metavar=("OPERATION", "SUMMARY"),
        action="append",
        default=[],
    )
    args = parser.parse_args()
    scopes = {
        identity(s): s for s in read(args.fixtures / "manifest.json")["scenarios"]
    }
    method_ids = {key[0] for key in scopes}
    scope_aliases = defaultdict(list)
    for key, scope in scopes.items():
        native = scope["routes"][0]
        scope_aliases[
            key[0], native["dataset"]["sha256"], native["recipe"]["sha256"]
        ].append(key)
    paired = {
        identity(r): r for r in regression(args.campaign) + weightings(args.campaign)
    }
    for directory in PRIMARY:
        path = args.campaign / directory / "summary.json"
        if path.exists():
            for record in read(path)["observations"]:
                if record["status"] != "pending":
                    paired[identity(record)] = record
    rows = []
    coverage = Counter()
    for key, scope in sorted(scopes.items()):
        row = paired.get(
            key,
            {
                "method": key[0],
                "scenario": key[1],
                "status": "pending",
                "reason": "Measurement pending",
            },
        )
        coverage[(scope["operation"] or "regression", row["status"])] += 1
        rows.extend(edge_rows(row, scope, "Primary pair"))
    variants = Counter()
    declared = set()
    rust_times = {}
    for linkage in ("linked", "dynamic"):
        path = args.campaign / f"rust-sdk-{linkage}-prediction/summary.json"
        if path.exists():
            for record in read(path)["observations"]:
                rust_times[
                    f"rust-{linkage}", record["id"], record["fixture_sha256"]
                ] = record["elapsed_ms"]

    def add_variant(lane, row):
        key = identity(row)
        if key not in scopes:
            return
        scope = scopes[key]
        checksum = scope["routes"][0]["dataset"]["sha256"]
        if row.get("fixture_sha256", checksum) != checksum:
            return
        if lane == "Native prediction on dev-release":
            elapsed = rust_times.get((row["family"], "/".join(key), checksum))
            if elapsed is not None:
                row["elapsed_ms"]["sdk-methods"] = elapsed
        if lane == "Octave spectral binding and SDK" and key in paired:
            primary_times = paired[key]["elapsed_ms"]
            row["elapsed_ms"]["sdk-python"] = primary_times.get(
                "in-n4a-methods", primary_times.get("sdk-methods")
            )
        rows.extend(edge_rows(row, scope, lane))
        variants[(lane, row["status"])] += 1
        if row["status"] in MEASURED and (label := declared_label(lane, row, scope)):
            aliases = scope_aliases[
                key[0], checksum, scope["routes"][0]["recipe"]["sha256"]
            ]
            declared.update((alias, label, checksum) for alias in aliases)

    for directory, lane in VARIANTS.items():
        path = args.campaign / directory / "summary.json"
        if not path.exists():
            continue
        for row in read(path)["observations"]:
            if row["status"] != "pending":
                add_variant(lane, row)
    for lane, row in spectral_sdk_rows(args.campaign):
        add_variant(lane, row)
    for row in regression(
        args.campaign, "python-ikpls-cli-confirmed-v2", "python-ikpls-sdk-confirmed"
    ):
        add_variant("Stock IKPLS", row | {"variant": "ikpls SDK archive"})
    declared_slots = [
        (
            key,
            FIXTURE_ROUTE_ALIASES.get(route["route"], route["route"]),
            route["dataset"]["sha256"],
        )
        for key, scope in scopes.items()
        for route in scope["routes"][2:]
    ]
    pending = [slot for slot in declared_slots if slot not in declared]
    supplemental = {}
    for operation, path in args.supplemental_result:
        for row in read(Path(path))["observations"]:
            key = identity(row)
            if key in scopes:
                raise ValueError(
                    f"{path}: supplemental case {key} is already in the primary inventory"
                )
            if (prior := supplemental.get(key)) is not None and prior[
                "fixture_sha256"
            ] != row["fixture_sha256"]:
                raise ValueError(f"{path}: supplemental case {key} changed its fixture")
            if row.get("operation", operation) != operation:
                raise ValueError(
                    f"{path}: supplemental case {key} has a different operation"
                )
            supplemental[key] = {"operation": operation, **row}
    supplemental_counts = Counter()
    supplemental_methods = set()
    unresolved = []
    for row in supplemental.values():
        operation = row["operation"]
        supplemental_counts[operation, row["status"]] += 1
        if row.get("comparisons") and row.get("elapsed_ms"):
            scope = {
                "operation": operation,
                "routes": [{"dataset": {"sha256": row["fixture_sha256"]}}],
            }
            rows.extend(edge_rows(row, scope, "Supplemental pair"))
            if row["status"] in MEASURED:
                supplemental_methods.add(row["method"])
        else:
            unresolved.append(
                {
                    key: row.get(key)
                    for key in ("method", "scenario", "status", "reason")
                }
            )
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "reference-campaign-measurements.csv", rows)
    summary = {
        "primary": [
            {"operation": operation, "status": status, "count": n}
            for (operation, status), n in sorted(coverage.items())
        ],
        "variants": [
            {"lane": lane, "status": status, "count": n}
            for (lane, status), n in sorted(variants.items())
        ],
        "scenario_count": len(scopes),
        "method_count": len(method_ids),
        "recipe_count": sum(len(s["routes"]) for s in scopes.values()),
        "measurement_rows": len(rows),
        "supplemental_paired": {
            "scenario_count": len(supplemental),
            "measured_methods": sorted(supplemental_methods),
            "counts": [
                {"operation": operation, "status": status, "count": n}
                for (operation, status), n in sorted(supplemental_counts.items())
            ],
            "unresolved": unresolved,
        },
        "declared_variants": {
            "total": len(declared_slots),
            "measured": len(declared_slots) - len(pending),
            "pending": len(pending),
            "pending_methods": len({key[0] for key, _, _ in pending}),
            "pending_by_operation": dict(
                Counter(
                    scopes[key]["operation"] or "regression" for key, _, _ in pending
                )
            ),
            "pending_routes": [
                {
                    "method": key[0],
                    "scenario": key[1],
                    "route": label,
                    "fixture_sha256": digest,
                }
                for key, label, digest in pending
            ],
        },
    }
    catalog = args.campaign / "catalog-crosswalk.json"
    if catalog.exists():
        methods = read(catalog)["methods"]
        summary["catalog_coverage"] = {
            "catalog_method_count": len(methods),
            "without_primary_fixture_in_this_inventory": sorted(
                methods.keys() - method_ids
            ),
            "without_a_paired_fixture_in_this_report": sorted(
                methods.keys() - method_ids - supplemental_methods
            ),
        }
    cli_factorial = (
        args.campaign / "cli-synthetic-registry/synthetic-registry-evidence-v1.json"
    )
    if cli_factorial.exists():
        stand_alone = read(cli_factorial)
        summary["supplemental_cli_factorial"] = {
            "source": stand_alone["profile"],
            "status": stand_alone["status"],
            "dataset_shapes": len(stand_alone["planned_cases"]),
            "cells": dict(Counter(cell["status"] for cell in stand_alone["cells"])),
        }
    (args.out / "reference-campaign-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary))
    return int(
        any(status not in {"pass", "warning", "measured"} for _, status in coverage)
    )


if __name__ == "__main__":
    raise SystemExit(main())
