"""Join the public catalog to the portable C++ campaign receipts."""

import gzip
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, mean
from urllib.parse import urlencode

from comparison_inventory import BINDING_VALIDATION_ROUTES

from benchmarks.cross_binding.report_anchored_campaign import VERSION

PUBLIC_DATA = "anchored-campaign.json.gz"
STATUS = {
    "pass": "Pass",
    "warning": "Warning",
    "fail": "Fail",
    "measured": "Outside parity scope",
}
PROFILES = [
    ("blas-on", "BLAS", "C++ with BLAS"),
    ("omp-on", "OMP", "C++ with OpenMP"),
    ("blas-omp", "B+O", "C++ with BLAS and OpenMP"),
    ("cuda-on", "CUDA", "C++ CUDA build"),
]
COLUMNS = [
    ("reference", "Ref", "Portable C++ versus external reference"),
    ("native", "C++", "Portable C++ execution"),
    *BINDING_VALIDATION_ROUTES,
    *PROFILES,
    ("third_party", "Third", "Other packages versus C++"),
]
LANGUAGE_COLUMN = {
    "python": "python",
    "r": "r",
    "gnu octave": "octave",
    "javascript": "js_wasm",
}
REFERENCE_CHOICES = {
    "diagnostics.local_density": ("Python", "sklearn.neighbors.LocalOutlierFactor"),
    "diagnostics.explain.model_agnostic": (
        "Python",
        "SHAP ExactExplainer on the empirical background",
    ),
    "selection.interval": ("Python", "numpy.concatenate (ordered interval slices)"),
}
PREFLIGHT = "diagnostics.preflight_qualification"
PREFLIGHT_REFERENCE = (
    "Python · NumPy / SciPy",
    "independent(entry, label, data, params)",
)
ANALYSIS_ONLY = {
    "model_selection.fanova": "fanova_backend_not_compiled",
    "model_selection.mixed_effects": "mixed_effects_backend_not_compiled",
}


def signature(method):
    name = method.get("fq_name")
    estimator = method.get("estimator") or {}
    if name and estimator.get("params"):
        params = ", ".join(
            f"{p['name']}={p['default']!r}" if "default" in p else p["name"]
            for p in estimator["params"]
        )
        return f"{name}({params})"
    if name:
        return name
    symbols = method.get("c_surface") or method.get("abi_symbols", [])
    return " · ".join(symbols) if isinstance(symbols, list) else ""


def _reference(run, method):
    language = run["language"]
    implementation = run["implementation"]
    if run["role"] == "reference":
        if method == PREFLIGHT and language.lower() == "python":
            return PREFLIGHT_REFERENCE
        if method == "diagnostics.local_density" and implementation in {
            "sklearn.neighbors.LocalOutlierFactor",
            "sklearn.neighbors.LocalOutlierFactor with zero-reachability check",
        }:
            return "Python · scikit-learn", "sklearn.neighbors.LocalOutlierFactor"
        if implementation == "spectral_encoding_reference":
            return "Python · NumPy / scikit-learn", "spectral_encoding_reference(kind, **params)"
        if method == "preprocessing.scatter.area_normalization" and implementation in {
            "numpy.sum", "numpy.abs+numpy.sum", "scipy.integrate.trapezoid",
        }:
            return "Python · NumPy / SciPy", "area_normalization_reference(X, *, method, axis)"
        if method == "selection.variable_select" and language == "R" and implementation in {
            "pls::simpls.fit (_PlsCoefRankReference)",
            "pls::simpls.fit (_SelectivityRatioPlsReference)",
            "pls::kernelpls.fit (_VipKernelRankReference)",
        }:
            return "R · pls", "select_features(X, Y) · coefficient, SR or VIP"
    return ("Python" if language == "python" else language), implementation


def _stats(records):
    deltas_by_metric = defaultdict(list)
    for row in records:
        if row["delta"] is not None:
            deltas_by_metric[row["metric"]].append(row["delta"])
    primary = (
        "Relative RMSE",
        "Maximum absolute error",
        "Different class labels",
        "membership differences",
        "Selected column differences",
    )
    metric = next((name for name in primary if name in deltas_by_metric), None)
    if metric is None and len(deltas_by_metric) == 1:
        metric = next(iter(deltas_by_metric))
    ratios = {
        (
            row["fixture_sha256"],
            row["fixture"],
            row["left"]["id"],
            row["right"]["id"],
        ): row["right"]["elapsed_ms"] / row["left"]["elapsed_ms"]
        for row in records
        if row.get("timing_paired", True)
        and row["right"]["elapsed_ms"] > 0
        and row["left"]["elapsed_ms"] > 0
    }
    return {
        "delta": f"{mean(deltas_by_metric[metric]):.3g}" if metric else None,
        "metric": metric,
        "speed": f"{geometric_mean(ratios.values()):.2f}×" if ratios else None,
        "count": len({(row["fixture_sha256"], row["fixture"]) for row in records}),
    }


def _load_cases(path):
    if not path.is_file():
        return []
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    data = json.loads(raw)
    if data["schema"] != VERSION:
        raise ValueError(f"Unsupported measurement schema in {path}")
    return data["scopes"]


def case_file(docs):
    configured = os.environ.get("N4M_ANCHORED_CAMPAIGN")
    return Path(configured) if configured else docs / "benchmarks" / PUBLIC_DATA


def _column(row):
    relation = row["relation"]
    if relation == "variant":
        return row["left"].get("build")
    if relation == "binding":
        left = row["left"]
        route = left.get("binding_route") or LANGUAGE_COLUMN.get(
            left["language"].lower()
        )
        build = left.get("build")
        if build and build not in {"dev-release", "analysis-all", "emscripten-analysis"}:
            return route, build
        return route
    return relation


def matrix_columns(catalog):
    measured = {
        column
        for card in catalog
        for mode in card["matrix"].values()
        for column in mode
    }
    columns = []
    for key, short, name in COLUMNS:
        columns.append((key, short, name))
        for build, build_short, _ in PROFILES:
            if f"{key}/{build}" in measured:
                columns.append(
                    (f"{key}/{build}", f"{short} {build_short}", f"{name} · {build}")
                )
    return columns


def _matrix_cells(rows, cases):
    cells = defaultdict(list)
    for row in rows:
        column = _column(row)
        cells[
            row["mode"], "/".join(column) if isinstance(column, tuple) else column
        ].append(row)
    result = {}
    for key, records in cells.items():
        status = next(
            state
            for state in ("fail", "warning", "measured", "pass")
            if any(row["status"] == state for row in records)
        )
        checked = len({(row["fixture_sha256"], row["fixture"]) for row in records})
        if status == "pass" and checked < len(cases):
            status = "partial"
        description = [
            f"Measured on {checked} of {len(cases)} campaign fixtures for this method."
        ]
        for row in records:
            delta = (
                f"Δ {row['delta']:.4g}"
                if row["delta"] is not None
                else "Delta unavailable"
            )
            description.append(
                f"{row['fixture']} · {row['metric']} · {delta} · {row['left']['elapsed_ms']:.4g} / "
                f"{row['right']['elapsed_ms']:.4g} ms · {row['verdict']}"
            )
        result.setdefault(key[0], {})[key[1]] = {
            "status": status,
            "description": "\n".join(description),
        }
    for mode in ("cli", "sdk"):
        descriptions = [
            f"{case['scenario']} · {run['elapsed_ms']:.4g} ms"
            for case in cases
            for run in case["runs"]
            if run["role"] == "native" and run["mode"] == mode
        ]
        if descriptions:
            result.setdefault(mode, {})["native"] = {
                "status": "executed",
                "description": "\n".join(descriptions),
            }
    return result


def _coverage_gaps(rows, cases, original, method):
    native_variants = {
        profile for profile, _, _ in PROFILES if method not in ANALYSIS_ONLY
    }
    bindings = {route for route, _, _ in BINDING_VALIDATION_ROUTES}
    required = (
        native_variants
        | bindings
        | {
            (route, profile)
            for route in bindings - {"js_wasm"}
            for profile in native_variants
        }
    )
    if not original:
        required.add("reference")
    coverage = defaultdict(set)
    for row in rows:
        key = row["fixture"], row["fixture_sha256"], row["mode"]
        coverage[key].add(_column(row))
    names = {key: short for key, short, _ in COLUMNS}
    for case in cases:
        for mode, label in (("cli", "CLI"), ("sdk", "n4a")):
            missing = required - coverage[case["scenario"], case["fixture_sha256"], mode]
            if missing:
                profiles = [
                    f"{names[key[0]]} {names[key[1]]}"
                    if isinstance(key, tuple) else names[key]
                    for key in missing
                ]
                yield {
                    "fixture": case["scenario"], "profile": label,
                    "reason": "Awaiting comparison for " + ", ".join(sorted(profiles)) + ".",
                }


def build_catalog(docs, methods):
    from catalog_loader import load_methods

    groups = defaultdict(list)
    for case in _load_cases(case_file(docs)):
        groups[case["method"]].append(case)
    declarations = {method["method_id"]: method for method in load_methods()}
    catalog, details = [], {}
    for method in methods:
        identifier = method["id"]
        declaration = declarations[identifier]
        cases = groups[identifier]
        counts = Counter(
            _reference(run, identifier)
            for case in cases
            for run in case["runs"]
            if run["mode"] == "cli" and run["role"] == "reference"
        )
        canonical = (
            REFERENCE_CHOICES.get(identifier)
            if len(counts) > 1
            else next(iter(counts), None)
        )
        rows, unpaired = [], []
        for case in cases:
            runs = {run["id"]: run for run in case["runs"]}
            compared = {
                edge[operand]
                for edge in case["comparisons"]
                for operand in ("left", "right")
            }
            unpaired.extend(
                {
                    **run,
                    "fixture": case["scenario"],
                    "fixture_sha256": case["fixture_sha256"],
                    "hardware": case["host"]["cpu_model"],
                }
                for run in runs.values()
                if run["id"] not in compared
            )
            for edge in case["comparisons"]:
                left, right = (runs[edge[key]] for key in ("left", "right"))
                relation = (
                    "reference"
                    if left["role"] == "native" and _reference(right, identifier) == canonical
                    else ("third_party" if left["role"] == "native" else left["role"])
                )
                if relation == "third_party" and left["role"] == "native":
                    left, right = right, left
                rows.append(
                    {
                        **edge,
                        "left": left,
                        "right": right,
                        "relation": relation,
                        "fixture": case["scenario"],
                        "fixture_sha256": case["fixture_sha256"],
                        "hardware": case["host"]["cpu_model"],
                        "verdict": STATUS[edge["status"]],
                    }
                )
        modes = {
            mode: _stats(
                [
                    row
                    for row in rows
                    if row["mode"] == mode and row["relation"] == "reference"
                ]
            )
            for mode in ("cli", "sdk")
        }
        qualification = declaration.get("parity", {}).get("qualification", {})
        original = canonical is None and qualification.get("category") == "original"
        original_reason = qualification.get("reason") if original else None
        gaps = [
            {"fixture": case["scenario"], **gap}
            for case in cases
            for gap in case["gaps"]
        ]
        gaps.extend(_coverage_gaps(rows, cases, original, identifier))
        optional_backend = ANALYSIS_ONLY.get(identifier)
        coverage_gaps = [
            gap for gap in gaps if not optional_backend or optional_backend not in gap["reason"]
        ]
        status = next(
            (
                state
                for state in ("fail", "warning")
                if any(row["status"] == state for row in rows)
            ),
            "pass"
            if cases and not coverage_gaps
            else "partial"
            if rows or unpaired
            else "pending",
        )
        card = {
            **method,
            "signature": signature(declaration),
            "reference": canonical,
            "status": status,
            "original": original,
            "original_reason": original_reason,
            "scores": modes,
            "matrix": _matrix_cells(rows, cases),
            "details": "method-results.html?" + urlencode({"method": identifier}),
        }
        catalog.append(card)
        if len(counts) > 1 and canonical is None:
            gaps.append(
                {
                    "reason": "A single reference callable has not yet been selected for this method."
                }
            )
        if cases and not counts and not original:
            gaps.append(
                {
                    "reason": "No independent reference was executed in both modes for this method."
                }
            )
        details[identifier] = {
            "method": card,
            "rows": rows,
            "unpaired": unpaired,
            "gaps": gaps,
        }
    return catalog, details


def publish_details(out, details):
    directory = out / "anchored-campaign"
    directory.mkdir(exist_ok=True)
    for method, data in details.items():
        (directory / f"{method}.json").write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
