"""Join the public catalog to the portable C++ campaign receipts."""

import gzip
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, mean
from urllib.parse import urlencode

from comparison_inventory import BINDING_VALIDATION_ROUTES

from benchmarks.cross_binding.report_anchored_campaign import VERSION

PUBLIC_DATA = "anchored-campaign.json.gz"
FIXTURE_SETTINGS = "reference-fixture-settings.json.gz"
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
PROFILE_GROUPS = {
    "blas-on": "BLAS build",
    "omp-on": "OpenMP build",
    "blas-omp": "BLAS + OpenMP build",
    "cuda-on": "CUDA build",
}
# Presentation only: the icon names follow the shared nirs4all-ui language icons.
COLUMN_ICONS = {
    "native": "cplusplus",
    "python": "python",
    "r": "r",
    "js_wasm": "wasm",
    "octave": "octave",
    "rust_linked": "rust",
    "rust_dynamic": "rust",
}
LANGUAGE_ICONS = {
    "python": "python",
    "r": "r",
    "gnu octave": "octave",
    "octave": "octave",
    "javascript": "javascript",
    "c++": "cplusplus",
    "rust": "rust",
    "matlab": "matlab",
}
FAMILY_LABELS = {
    "aom_pop": "AOM and POP",
    "augmentation": "Augmentation",
    "diagnostics": "Diagnostics",
    "filters": "Filters",
    "models": "Models",
    "preprocessing": "Preprocessing",
    "selection": "Variable selection",
    "splitters": "Splitters",
    "utilities": "Utilities",
}
# The shared nirs4all-ui category accent rotation.
FAMILY_ACCENTS = (
    "#0d9488", "#0891b2", "#4f46e5", "#d97706", "#10b981", "#0f766e", "#06b6d4", "#4338ca",
)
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


def identity(method):
    """Split the public n4m name into its package and method name, without parameters."""
    name = method.get("fq_name") or ""
    qualified = name.removeprefix("n4m.")
    package, _, leaf = qualified.rpartition(".")
    return {"fq_name": name, "package": package, "name": leaf or qualified}


_PACKAGE_CALL = re.compile(r"^([A-Za-z_][\w-]*)::([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)")
_DOTTED_CALL = re.compile(r"^([A-Za-z_]\w*)((?:\.[A-Za-z_]\w*)+)")
_TOOLBOX_CALL = re.compile(r"^(.+?) / ([A-Za-z_]\w*)")
_FUNCTION_CALL = re.compile(r"^([A-Za-z_]\w*)\(")
_IDENTIFIER = re.compile(r"^[A-Za-z_]\w*$")
_LIBRARY_WORDS = re.compile(
    r"^(NumPy|numpy|SciPy|scipy|scikit-learn|sklearn|statsmodels|SHAP)\s+", re.IGNORECASE
)


def _strip_note(text):
    """Drop a trailing parenthetical note, which stays in the full identity."""
    return re.sub(r"\s*\([^()]*\)\s*$", "", text).strip()


def _callable(part, library):
    part = part.strip()
    if match := _PACKAGE_CALL.match(part):
        return match[1], match[2]
    if match := _TOOLBOX_CALL.match(part):
        return match[1], match[2]
    if match := _DOTTED_CALL.match(part):
        path = match[2].split(".")[1:]
        leaf = path[-1]
        if len(path) > 1 and path[-2][:1].isupper():
            leaf = f"{path[-2]}.{leaf}"
        return match[1], leaf
    if match := _FUNCTION_CALL.match(part):
        return library, match[1]
    if library and _IDENTIFIER.match(_strip_note(part)):
        return library, _strip_note(part)
    return None


def reference_identity(reference, versions=()):
    """Compact library and callable for a recorded reference; the full identity is kept for the tooltip."""
    if not reference:
        return None
    language, implementation = reference
    spoken, _, hint = language.partition(" · ")
    full = " · ".join([language, implementation, *[f"version {version}" for version in versions]])
    if match := re.fullmatch(r"([A-Za-z][\w-]*) · ([A-Za-z_]\w*)", implementation.strip()):
        return {
            "language": spoken,
            "icon": LANGUAGE_ICONS.get(spoken.lower()),
            "library": match[1],
            "callable": match[2],
            "full": full,
        }
    text = implementation.split(" · ", 1)[0].strip()
    for prefix in (f"{spoken} ", "base R "):
        if text.startswith(prefix) and len(text) > len(prefix):
            text = text[len(prefix):]
    library, calls, libraries = hint or None, [], []
    for part in re.split(r"\s*\+\s*", text):
        found = _callable(part, library)
        if found is None:
            calls = []
            break
        library = found[0]
        if library and library not in libraries:
            libraries.append(library)
        calls.append(found[1])
    if calls:
        return {
            "language": spoken,
            "icon": LANGUAGE_ICONS.get(spoken.lower()),
            "library": " + ".join(libraries) or None,
            "callable": " + ".join(calls),
            "full": full,
        }
    description = _strip_note(text)
    library = hint or None
    if match := _LIBRARY_WORDS.match(description):
        library = library or match[1]
        description = description[match.end():] or description
    return {
        "language": spoken,
        "icon": LANGUAGE_ICONS.get(spoken.lower()),
        "library": library,
        "callable": None,
        "description": description,
        "full": full,
    }


def _number(value):
    """Three significant digits with a compact exponent, for display only."""
    text = f"{value:.3g}"
    return re.sub(r"e([+-])0*(\d)", lambda m: f"e{'' if m[1] == '+' else '-'}{m[2]}", text)


def multiplier(value):
    return f"{_number(value)}×"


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
    delta = mean(deltas_by_metric[metric]) if metric else None
    speed = geometric_mean(ratios.values()) if ratios else None
    return {
        "delta": f"{delta:.3g}" if metric else None,
        "metric": metric,
        "speed": f"{speed:.2f}×" if ratios else None,
        "count": len({(row["fixture_sha256"], row["fixture"]) for row in records}),
        # Display forms of the same two values.
        "delta_display": _number(delta) if metric else None,
        "delta_samples": len(deltas_by_metric[metric]) if metric else 0,
        "speed_display": multiplier(speed) if ratios else None,
        "speed_precise": f"{speed:.3g}×" if ratios else None,
        "timed": len(ratios),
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
    """Group the matrix columns by build: portable comparisons first, then each measured build profile."""
    measured = {
        column
        for card in catalog
        for mode in card["matrix"].values()
        for column in mode
    }
    names = {key: (short, name) for key, short, name in COLUMNS}

    def column(key, short, name):
        route = key.split("/", 1)[0]
        return {"key": key, "short": short, "name": name, "icon": COLUMN_ICONS.get(route)}

    groups = [{
        "key": "portable",
        "label": "Portable build",
        "columns": [
            column(key, short, name)
            for key, short, name in COLUMNS
            if key not in PROFILE_GROUPS
        ],
    }]
    for build, _, build_name in PROFILES:
        columns = [column(build, "C++", build_name)]
        for route, _, _ in BINDING_VALIDATION_ROUTES:
            key = f"{route}/{build}"
            if key in measured:
                short, name = names[route]
                columns.append(column(key, short, f"{name} · {PROFILE_GROUPS[build]}"))
        groups.append({"key": build, "label": PROFILE_GROUPS[build], "columns": columns})
    return groups


def _milliseconds(value):
    return f"{_number(value)} ms"


def _measurement_line(row):
    """One tooltip line: the measured implementation against portable C++, never a recalculated value."""
    implementation, anchor = (
        (row["right"], row["left"]) if row["relation"] == "reference" else (row["left"], row["right"])
    )
    delta = f"Δ {_number(row['delta'])}" if row["delta"] is not None else "Δ unavailable"
    timing = f"{_milliseconds(implementation['elapsed_ms'])} vs C++ {_milliseconds(anchor['elapsed_ms'])}"
    if row.get("timing_paired", True) and implementation["elapsed_ms"] > 0 and anchor["elapsed_ms"] > 0:
        timing += f" ({multiplier(implementation['elapsed_ms'] / anchor['elapsed_ms'])})"
    else:
        timing += " (different timing boundaries)"
    return f"{row['fixture']} · {row['metric']} {delta} · {timing} · {row['verdict']}"


TOOLTIP_LINES = 14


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
        description = [f"Measured on {checked} of {len(cases)} campaign fixtures."]
        ordered = sorted(records, key=lambda row: (row["status"] == "pass", row["fixture"], row["metric"]))
        description.extend(_measurement_line(row) for row in ordered[:TOOLTIP_LINES])
        if len(ordered) > TOOLTIP_LINES:
            description.append(f"{len(ordered) - TOOLTIP_LINES} more comparisons in the method details.")
        result.setdefault(key[0], {})[key[1]] = {
            "status": status,
            "description": "\n".join(description),
        }
    for mode in ("cli", "sdk"):
        descriptions = [
            f"{case['scenario']} · portable C++ {_milliseconds(run['elapsed_ms'])}"
            for case in cases
            for run in case["runs"]
            if run["role"] == "native" and run["mode"] == mode
        ]
        if descriptions:
            result.setdefault(mode, {})["native"] = {
                "status": "executed",
                "description": "\n".join(["Portable C++ anchor runs, the baseline of every comparison."]
                                         + descriptions),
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
    settings_path = docs / "benchmarks" / FIXTURE_SETTINGS
    all_settings = (
        json.loads(gzip.decompress(settings_path.read_bytes()))
        if settings_path.is_file()
        else {}
    )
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
        versions = sorted({
            row["right"]["version"] for row in rows
            if row["relation"] == "reference" and row["right"].get("version")
        })
        card = {
            **method,
            "signature": signature(declaration),
            "identity": identity(declaration),
            "reference_display": reference_identity(canonical, versions),
            "family_label": FAMILY_LABELS.get(
                method["family"], method["family"].replace("_", " ").capitalize()
            ),
            "fixtures": len(cases),
            "notes": sorted({
                row["reason"] for row in rows if row["status"] in {"warning", "fail"} and row.get("reason")
            }),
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
        labels = {}
        for run in (
            *(operand for row in rows for operand in (row["left"], row["right"])),
            *unpaired,
        ):
            if run["role"] in {"reference", "third_party", "control"}:
                key = f'{run["language"]}\u0000{run["implementation"]}'
                if key not in labels:
                    recorded = _reference(run, identifier) if run["role"] == "reference" else (
                        run["language"], run["implementation"],
                    )
                    labels[key] = reference_identity(recorded)
        fixture_settings = {}
        for case in cases:
            name = case["scenario"]
            saved = all_settings.get(identifier, {}).get(name, {})
            if saved.get("fixture_sha256") != case["fixture_sha256"]:
                continue
            native = saved.get("native")
            reference = saved.get("reference", {})
            measured_references = {
                run["implementation"]
                for run in case["runs"]
                if run["role"] == "reference" and _reference(run, identifier) == canonical
            }
            parameters = [
                {"implementation": name, "parameters": reference[name]}
                for name in sorted(measured_references & reference.keys())
            ]
            if native or parameters:
                fixture_settings[name] = {"native": native, "references": parameters}
        details[identifier] = {
            "method": card,
            "rows": rows,
            "unpaired": unpaired,
            "gaps": gaps,
            "fixture_settings": fixture_settings,
            # Display names for independent implementations; the rows keep the recorded identities.
            "labels": labels,
        }
    families = sorted({card["family"] for card in catalog}, key=lambda name: (name == "aom_pop", name))
    accents = {name: FAMILY_ACCENTS[index % len(FAMILY_ACCENTS)] for index, name in enumerate(families)}
    for card in catalog:
        card["accent"] = accents[card["family"]]
    catalog.sort(key=lambda card: (card["family"] == "aom_pop", card["family"], card["name"].lower(), card["id"]))
    return catalog, details


def publish_details(out, details):
    directory = out / "anchored-campaign"
    directory.mkdir(exist_ok=True)
    for method, data in details.items():
        (directory / f"{method}.json").write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )


STATUS_BADGES = {
    "pass": ("✓", "Pass"),
    "warning": ("!", "Warning"),
    "fail": ("×", "Fail"),
    "partial": ("◐", "Coverage incomplete"),
    "pending": ("–", "Comparison pending"),
}
HOURGLASS = (
    '<svg class="n4c-hourglass" width="12" height="12" viewBox="0 0 16 16" fill="none" '
    'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M3.5 1.5h9M3.5 14.5h9M4.5 1.5c0 3.5 3.5 4.5 3.5 6.5S4.5 11 4.5 14.5M11.5 1.5c0 3.5-3.5 4.5-3.5 6.5'
    's3.5 3 3.5 6.5"/></svg>'
)


def campaign_summary(card, prefix="../"):
    """Folded campaign summary for a scientific page, with the catalog's delta and time rhythm."""
    from html import escape

    mark, label = STATUS_BADGES[card["status"]]
    reference = card.get("reference_display")
    if reference:
        icon = (
            f'<img class="n4c-doc-lang" src="{prefix}_static/comparison-ui/method-languages/{reference["icon"]}.svg" '
            f'alt="{escape(reference["language"])}" width="14" height="14">'
            if reference.get("icon") else f'<span>{escape(reference["language"])}</span> '
        )
        name = " · ".join(filter(None, (reference.get("library"), reference.get("callable") or reference.get("description"))))
        against = f'<span class="n4c-doc-ref" title="{escape(reference["full"])}">versus {icon}<code>{escape(name)}</code></span>'
    elif card["original"]:
        against = '<span class="n4c-doc-ref">Original n4m method without an external reference</span>'
    else:
        against = '<span class="n4c-doc-ref">External reference pending</span>'
    modes = []
    for key, mode in (("cli", "CLI"), ("sdk", "n4a")):
        score = card["scores"][key]
        delta = f'<b>{escape(score["delta_display"])}</b>' if score["delta_display"] is not None else "<b>—</b>"
        speed = escape(score["speed_display"]) if score["speed_display"] else "—"
        if score["delta_display"] is not None:
            note = f'{escape(score["metric"])} · {score["count"]} fixture{"s" if score["count"] != 1 else ""}'
        elif card["original"]:
            note = "No external reference, so no delta"
        else:
            note = "No common metric for a mean delta" if score["count"] else "No reference comparison"
        modes.append(
            f'<tr><th scope="row">{mode}</th><td class="n4c-doc-delta">{delta}<small>{note}</small></td>'
            f'<td><span class="n4c-doc-time">{HOURGLASS} {speed}</span></td></tr>'
        )
    if reference:
        meaning = (
            "Δ is the arithmetic mean difference between portable n4m C++ and the reference, separately for "
            "CLI and n4a. The hourglass gives the reference time divided by the portable C++ time "
            "(geometric mean of paired runs). Above 1×, portable C++ took less time."
        )
    else:
        meaning = escape(card.get("original_reason") or "No external reference comparison is recorded.")
    details = escape(prefix + card["details"], quote=True)
    matrix = escape(f"{prefix}validation.html#{card['id']}", quote=True)
    notes = "".join(f"<li>{escape(note)}</li>" for note in card.get("notes", ()))
    return (
        f'<details class="n4c-doc-campaign" data-status="{card["status"]}">'
        f'<summary><span class="n4c-doc-title">Reference campaign</span> '
        f'<span class="n4c-doc-badge is-{card["status"]}"><span aria-hidden="true">{mark}</span> {label}</span> '
        f'{against}</summary><div class="n4c-doc-body">'
        '<table class="n4c-doc-modes" aria-label="Reference comparison summary"><thead><tr>'
        '<th scope="col">Mode</th><th scope="col">Mean delta</th><th scope="col">Time ratio</th>'
        f'</tr></thead><tbody>{"".join(modes)}</tbody></table><p class="n4c-doc-meaning">{meaning}</p>'
        + (f'<ul class="n4c-doc-notes">{notes}</ul>' if notes else "")
        + f'<p><a href="{details}">Run details</a> · <a href="{matrix}">Matrix row</a></p></div></details>'
    )


def catalog_families(catalog):
    """Family sections in catalog order, with their recorded verdict counts."""
    families = {}
    for card in catalog:
        family = families.setdefault(card["family"], {
            "key": card["family"], "label": card["family_label"], "accent": card["accent"],
            "methods": [], "counts": Counter(),
        })
        family["methods"].append(card)
        family["counts"][card["status"]] += 1
    return list(families.values())
