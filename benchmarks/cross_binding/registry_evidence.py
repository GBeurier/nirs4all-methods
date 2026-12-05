"""Export the full registry's executed fit-output comparisons without local paths."""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import cox_separation
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.method_operations import OPERATIONS
from benchmarks.cross_binding.orchestrator import (
    DATA_DIR,
    _selection_jaccard,
    load_existing_records,
)
from benchmarks.cross_binding.qualify_predict import CATALOG_IDS, REPO, store_array
from benchmarks.cross_binding.scripts.bench_registry_common import (
    adapted_params,
    benchmark_inputs,
)
from benchmarks.parity_timing._comparator import (
    reference_parity,
    rms,
    selection_jaccard,
)
from benchmarks.parity_timing.registry import (
    MethodSpec,
    get_method,
    iter_reference_factories,
    method_names,
    reference_id,
)


def safe_text(value: str) -> str:
    """Remove machine-local paths from diagnostics and version descriptions."""
    return re.sub(r"(?:[A-Za-z]:\\|/)(?:[^\s'\":]+[/\\])+[^\s'\":]*", "[host path]", value)


def finite(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def timing_scope(row: dict, versions: dict) -> str:
    if versions.get("timing_driver") == "rscript-batch":
        return "dataset read, reference fit and output write inside one R process"
    if row["backend"] == "registry_pls4all":
        return "dataset read, sidecar construction, native fit and output extraction through Python"
    return "dataset read, fit and output extraction through the reference driver"


def operand(row: dict, out: Path) -> dict:
    versions = {key: safe_text(value) if isinstance(value, str) else value
                for key, value in row.get("versions", {}).items()}
    output = None
    if row.get("ok") and row.get("predictions_path"):
        path = Path(row["predictions_path"])
        if path.exists():
            values = np.load(path, allow_pickle=False)
            if values.size and np.isfinite(values).all():
                output = store_array(out, values)
                output["absolute_path"] = str(out / output["path"])
    ms = finite(row.get("reported_ms"))
    package_version = versions.get(row["tier"]) if row["kind"] == "external" else None
    return {
        "language": row["language"], "backend": row["backend"], "kind": row["kind"],
        "versions": versions,
        "version": versions.get("reference_version") or package_version or versions.get("libn4m"),
        "build_slot": row["libp4a_build"], "requested_threads": row["threads"],
        "scope": "registry fit outputs", "output": output,
        "status": "measured" if output else "execution_error" if not row.get("ok") else "missing_output",
        "reason": safe_text(row.get("reason") or "") or None,
        "timing": None if ms is None or output is None else {
            "scope": timing_scope(row, versions),
            "comparability": "backend-specific boundaries",
            "unit": "ms", "value": ms, "statistic": row["timing_statistic"],
            "sample_count": row["n_runs"], "warmup_ms": finite(row["warmup_ms"]),
            "warmup_included": row["warmup_included"], "min_ms": finite(row["min_ms"]),
            "max_ms": finite(row["max_ms"]),
        },
    }


def comparison(row: dict, ref: dict | None) -> str:
    note = row.get("reference_parity_note") or ""
    if not row.get("ok"):
        return "native_error"
    if row.get("reference_kind") == "paper_only":
        return "native_invariant_required"
    if not ref or ref.get("status") == "unavailable":
        return "missing_reference"
    if ref["status"] != "measured":
        if "an independent oracle is required" in note:
            return "non_independent_oracle"
        if "No module named" in note or "command not found" in note:
            return "optional_runtime_unavailable"
        return "oracle_error"
    if note.startswith(("cross_check", "selection_divergence_allowed")):
        return "related_comparison"
    if row.get("reference_parity_ok") is True:
        return "pass"
    if row.get("reference_parity_ok") is False:
        return "divergence" if finite(row.get("reference_parity_rmse_rel")) is not None else "invalid_output"
    return "comparison_missing"


def comparison_record(row: dict, ref: str | None, compared: dict, status: str, mask: bool) -> dict:
    note = row.get("reference_parity_note") or ""
    value = finite(row["reference_parity_rmse_rel"])
    metric = "rmse_rel"
    threshold = finite(row["reference_parity_tolerance"])
    if mask:
        value = None
        threshold = 1.0
        metric = "jaccard_overlap"
        left = compared.get(row["backend"], {}).get("output")
        right = compared.get(ref, {}).get("output")
        if left is not None and right is not None and left["shape"] == right["shape"]:
            operands = [np.load(item["absolute_path"], allow_pickle=False) for item in (left, right)]
            if all(np.isin(values, [0, 1]).all() for values in operands):
                value = _selection_jaccard(*operands)
    return {
        "left": row["backend"], "right": ref, "status": status, "metric": metric,
        "direction": "higher_is_better" if mask else "lower_is_better",
        "value": value, "tolerance": threshold, "reason": safe_text(note) or None,
    }


def reference_diagnostics(method: MethodSpec, cell: dict, params: dict) -> list[dict]:
    """Record each declared reference role and its direct comparison to Methods."""
    operands = cell["operands"]
    native = operands.get("registry_pls4all", {}).get("output")
    left = np.load(native["absolute_path"], allow_pickle=False) if native else None
    diagnostics = []
    for role, factory in iter_reference_factories(method):
        entry = {"role": role, "status": "unavailable"}
        diagnostics.append(entry)
        try:
            ref = factory(**params)
        except Exception as error:
            entry.update(status="factory_error", reason=safe_text(str(error)))
            continue
        if ref is None:
            continue
        backend = "ref_" + reference_id(ref.library_name, ref.language)
        actual = operands.get(backend, {})
        entry.update(
            backend=backend, library=ref.library_name, language=ref.language,
            note=ref.notes or method.notes, status=actual.get("status", "unattempted"),
        )
        if left is None or actual.get("output") is None:
            continue
        right = np.load(actual["output"]["absolute_path"], allow_pickle=False)
        if method.prediction_key == "mask":
            try:
                value = selection_jaccard(left, right)
            except ValueError as error:
                entry.update(status="invalid_output", reason=str(error))
            else:
                entry["difference"] = {"metric": "jaccard_overlap", "value": value}
        else:
            result = reference_parity(left, right, method.rmse_rel_tol)
            if result.note:
                entry.update(status="invalid_output", reason=result.note)
            elif rms(right) <= 1e-9:
                entry["difference"] = {"metric": "rmse_abs", "value": finite(result.rmse_abs)}
            else:
                entry["difference"] = {"metric": "rmse_rel", "value": finite(result.rmse_rel)}
    return diagnostics


def export(
    rows: list[dict], out: Path, seed: int, *, data_dir: Path = DATA_DIR,
    scenario: dict | None = None,
) -> dict:
    """Export one live registry sweep, with declared data provenance for synthetic challenges."""
    catalog = {}
    declared = json.loads((REPO / "docs/_extras/method_truth_sources.json").read_bytes())["methods"]
    external = {}
    native = {}
    for row in rows:
        key = (row["algorithm"], row["prediction_seed"])
        if row["backend"] == "registry_pls4all":
            if key in native:
                raise ValueError(f"duplicate registry prediction for {key}")
            native[key] = row
        elif row["kind"] == "external":
            external.setdefault(key, []).append(row)
    for name in method_names():
        method = get_method(name)
        key = (name, seed)
        n, p = (int(method.cell_params[k]) for k in ("n_samples", "n_features"))
        if scenario is not None:
            n, p = scenario["rows"], scenario["features"]
            case = {**scenario, "id": f"{name}/synthetic-registry/{scenario['id']}"}
        else:
            case = {"id": f"{name}/registry/{n}x{p}/{seed}", "rows": n, "features": p,
                    "seed": seed, "generator": "registry normal float64 v1, PCG64",
                    "fit_scope": "same rows for fit and reported output"}
        if method.profile_label is not None:
            case["profile_label"] = method.profile_label
        cell = {
            "method": name, "operation": method.prediction_key, "status": "missing_native",
            "scenario": case,
            "operands": {}, "comparisons": [],
        }
        catalog[name] = cell
        if key not in native:
            continue
        row = native[key]
        if row.get("ok") and row.get("versions", {}).get("registry_cell") is not True:
            raise ValueError(f"{name}: missing --registry-cells execution receipt")
        if (row["n"], row["p"]) != (n, p):
            raise ValueError(f"incompatible registry cell shape for {name}")
        expected_file = data_dir / f"data_{n}x{p}_seed{seed}.csv"
        if expected_file.exists():
            data = np.loadtxt(expected_file, delimiter=",", skiprows=1)
            components = case["requested_components"] if scenario is not None else method.cell_params.get("n_components", 5)
            params = adapted_params(method, n, p, components,
                                    registry_cell=True)
            target, extras = benchmark_inputs(method, data[:, :p], data[:, p], params, seed)
            cell["scenario"]["parameters"] = {
                name: value.tolist() if isinstance(value, np.ndarray) else value
                for name, value in params.items()
            }
            cell["scenario"]["inputs"] = {
                name: store_array(out, value) for name, value in
                {"X": data[:, :p], "Y": target, **extras}.items()
            }
        cell["operands"]["registry_pls4all"] = operand(row, out)
        for ref in external.get(key, ()):
            if ref.get("ok") and ref.get("versions", {}).get("registry_cell") is not True:
                raise ValueError(f"{name} {ref['backend']}: missing registry-cell execution receipt")
            if ref["backend"] in cell["operands"]:
                raise ValueError(f"duplicate oracle {ref['backend']} for {name}")
            cell["operands"][ref["backend"]] = operand(ref, out)
        ref = row.get("reference_parity_ref") or None
        if ref is None:
            primary = next(iter_reference_factories(method), (None, None))[0]
            options = [ref for ref in declared.get(name, {}).values()
                       if ref["role"] == primary]
            if len(options) == 1:
                identity = options[0]
                ref = "ref_" + identity["id"]
                cell["operands"].setdefault(ref, {
                    "language": identity["language"], "library": identity["library"], "versions": {},
                    "status": "unavailable", "output": None, "timing": None,
                })
        cell["canonical_reference"] = ref
        if (name == "pls_cox" and case["id"] == cox_separation.SCENARIO
                and row["ok"] is False
                and row.get("versions", {}).get("native_status") == cox_separation.STATUS
                and row["reason"] == cox_separation.MESSAGE
                and cell["operands"].get(ref, {}).get("output") is not None):
            margin = cox_separation.receipt_margin(out, cell)
            cell["operands"]["registry_pls4all"]["status"] = "domain_refusal"
            cell["operands"][ref]["scope"] = "R linear direction as a separation certificate"
            cell["status"] = "expected_refusal"
            cell["comparisons"].append({
                "left": "registry_pls4all", "right": ref, "status": "expected_refusal",
                "metric": cox_separation.CERTIFICATE, "direction": "higher_is_better",
                "value": margin, "tolerance": cox_separation.MINIMUM_MARGIN,
                "reason": cox_separation.MESSAGE,
            })
        else:
            status = comparison(row, cell["operands"].get(ref))
            if row["ok"] and not cell["operands"]["registry_pls4all"]["output"]:
                status = "missing_native_output"
            cell["status"] = status
            cell["comparisons"].append(comparison_record(
                row, ref, cell["operands"], status, method.prediction_key == "mask"))
            for external_row in external.get(key, ()):
                if external_row["backend"] == ref:
                    continue
                status = comparison(external_row, cell["operands"].get(ref))
                if status == "native_error":
                    status = "oracle_error"
                cell["comparisons"].append(comparison_record(
                    external_row, ref, cell["operands"], status, method.prediction_key == "mask"))
        cell["reference_diagnostics"] = reference_diagnostics(
            method, cell, cell["scenario"].get("parameters", method.cell_params))
        for item in cell["operands"].values():
            if item.get("output") is not None:
                item["output"].pop("absolute_path")
    return catalog


def attribute_catalog_ids(rows: dict, crosswalk: Path) -> None:
    methods = json.loads(crosswalk.read_bytes())["methods"]
    catalog_ids: dict[str, list[str]] = {}
    for method_id, method in methods.items():
        evidence = method["evidence"]
        registry_ids = evidence.get("registry_ids") or [evidence.get("registry_id")]
        for registry_id in filter(None, registry_ids):
            catalog_ids.setdefault(registry_id, []).append(method_id)
    operation_roles = {
        operation["step"]["registry_id"]: operation["role_method"]
        for operations in OPERATIONS.values() for operation in operations.values()
        if "registry_id" in operation["step"]
    }
    for registry_id, cell in rows.items():
        candidates = sorted(catalog_ids.get(registry_id, ()))
        role = operation_roles.get(registry_id)
        cell["catalog_ids"] = [role] if role in candidates else candidates
        cell["catalog_id"] = CATALOG_IDS.get(registry_id) or (
            cell["catalog_ids"][0] if len(cell["catalog_ids"]) == 1 else None
        )


def main() -> int:
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234567890)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--crosswalk", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = export(load_existing_records(args.csv), args.out, args.seed)
    if args.crosswalk:
        attribute_catalog_ids(rows, args.crosswalk)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True))
    payload = {
        "schema_version": 1, "release_sha": revision, "source_dirty": dirty,
        "run_id": os.environ.get("GITHUB_RUN_ID"), "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": execution_host(),
        "profile": "registry-fit-output-diagnostic", "cells": list(rows.values()),
    }
    output = args.out / "registry-evidence-v1.json"
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    counts = Counter(row["status"] for row in payload["cells"])
    print(counts)
    if counts["missing_native"]:
        return 1
    acceptable = {"pass", "related_comparison", "native_invariant_required"}
    return int(args.strict and not counts.keys() <= acceptable)


if __name__ == "__main__":
    raise SystemExit(main())
