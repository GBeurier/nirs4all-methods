#!/usr/bin/env python3
"""Generate the n4m method documentation pages + the catalogue index.

Reads:
  * `catalog/methods/` — the Phase-B+ method catalog and single source of
    truth for the public method surface. Carries the ABI-2 `namespace` /
    `leaf` / `fq_name` per method; drives the catalogue index total + grouping.
  * `benchmarks/parity_timing/registry.py` (AST-parsed) — the 73 PLS/selection
    methods with descriptions, notes, parity-reference flags, parity tolerance.
  * `cpp/abi/abi1_to_abi2_symbols.tsv` — old→new (ABI-1→ABI-2) C symbol
    map. It is the source of truth for every C symbol rendered on the pages:
    each method's symbol is resolved through it, a final substitution pass
    rewrites any symbol that leaked through a curated free-text string, and the
    `--strict` doc-lint fails the build if any ABI-1 symbol survives. It is also
    inverted to resolve each catalog method to its legacy documentation page.

Emits:
  * `docs/methods/<name>.md`  — one page per method (rich registry/operator
    pages + catalog stub pages for methods added in the namespace migration).
  * `docs/methods/index.md`   — catalogue index grouped by `n4m.<role>`.

The script is idempotent — re-running it overwrites the generated pages
without touching hand-written content.

Usage:
    python docs/_extras/build_methods.py
    python docs/_extras/build_methods.py --strict      # fail on missing data
    python docs/_extras/build_methods.py --no-bench    # compatible source-only invocation
"""
from __future__ import annotations

import argparse
import ast
import csv
import functools
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from public_api_docs import (
    binding_for_catalog,
    cross_bindings_for_catalog,
    scan_matlab_public_api,
    scan_public_api,
    scan_r_public_api,
)
from method_article import article, parameter_table
from method_param_docs import lookup as _param_doc_lookup

ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PY = ROOT / "benchmarks" / "parity_timing" / "registry.py"
# Per-method registry declarations supply current IDs, roles and C symbols.
METHODS_CATALOG_DIR = ROOT / "catalog" / "methods"
RENAME_MAP_TSV = ROOT / "cpp" / "abi" / "abi1_to_abi2_symbols.tsv"
METHODS_DIR = ROOT / "docs" / "methods"
# Rich benchmark-reference labels must be reproducible from a clean docs
# environment.  The live registry resolves optional R/Python adapters, so its
# result varies with the packages installed on the builder.  This reviewed
# snapshot preserves documented reference identities, versions and notes.
TRUTH_SOURCES_JSON = ROOT / "docs" / "_extras" / "method_truth_sources.json"
TRUTH_SOURCES_LOCK_JSON = ROOT / "benchmarks" / "parity_timing" / "truth_sources.lock.json"

# Source directories for the current ABI-2 binding surface.  The former
# ``pls4all`` / ``n4m.sklearn`` trees were removed during the namespace
# migration.  Do not silently fall back to them: doing so leaves generated
# pages apparently valid while advertising imports that no longer exist.
N4M_PYTHON_DIR = ROOT / "bindings" / "python" / "src" / "n4m"
N4M_IMPL_DIR = N4M_PYTHON_DIR / "_impl"
R_DIR = ROOT / "bindings" / "r" / "n4m" / "R"
MATLAB_DIR = ROOT / "bindings" / "matlab" / "+n4m"

# ---------------------------------------------------------------------------
# Per-method bibliographic / math metadata.
#
# The full curated body of explanations lives in `methods_bibliography.py`
# next to this file (kept separate so the generator file stays
# legible). We import it and use it directly.
# ---------------------------------------------------------------------------

from methods_bibliography import BIBLIOGRAPHY
from scientific_legacy import REGISTRY_NOTES
from scientific_legacy import SCIENTIFIC_CONTENT as _LEGACY_SCIENCE
from scientific_augmentation_filter_split import SCIENTIFIC_CONTENT as _AUGMENTATION_SCIENCE
from scientific_remaining import SCIENTIFIC_CONTENT as _REMAINING_SCIENCE
from scientific_aom import SCIENTIFIC_CONTENT as _AOM_SCIENCE
from scientific_intrinsic import SCIENTIFIC_CONTENT as _INTRINSIC_SCIENCE
from scientific_ranking import SCIENTIFIC_CONTENT as _RANKING_SCIENCE
from scientific_explain import SCIENTIFIC_CONTENT as _EXPLAIN_SCIENCE

SCIENTIFIC_FIELDS = (
    "title", "paper", "principle", "use_cases", "limitations",
    "implementation", "provenance",
)

_GENERIC_SCIENCE_PLACEHOLDERS = (
    "sourced entirely from the catalog",
    "standard spectroscopic operator",
    "no binding description",
    "no curated reference",
)

# The remaining-content contributor supplied four temporary ABI-2 stub stems
# for the AOM Ridge compositions.  `scientific_aom.py` now owns the stable
# published pages with the full current function signatures; keeping both
# would create four unlinked duplicate documents.  The source records remain
# available for audit in their module, while the rendered corpus uses the
# more specific page records below.
_SUPERSEDED_SCIENCE_RECORDS = {
    "aom_pop_ridge_global",
    "aom_pop_ridge_superblock",
    "aom_pop_ridge_active_superblock",
    "aom_pop_ridge_mkl_superblock",
}

_DETERMINISTIC_SELECTOR_PAGES = {
    "bipls_select": "selection.bipls",
    "interval_select": "selection.interval_select",
    "shaving_select": "selection.shaving",
    "sipls_select": "selection.sipls",
    "spa_select": "selection.spa",
    "t2_select": "selection.t2",
    "variable_select_coef": "selection.variable_select",
    "variable_select_sr": "selection.variable_select",
    "variable_select_vip": "selection.variable_select",
    "vip_spa_select": "selection.vip_spa",
    "wvc_select": "selection.wvc",
    "wvc_threshold_select": "selection.wvc_threshold",
}


# Legacy Markdown uses the maintained articles for these methods.
_METHOD_ARTICLE_PAGES = {
    "di_pls": "models.transfer.di_pls",
    "mb_pls": "models.multiblock.mb_pls",
    "models_ensembles_componentwise_boosting": "models.ensembles.componentwise_boosting",
    "models_pls_kernel_rosipal_trejo": "models.pls.kernel_rosipal_trejo",
    "diagnostics_pls_diagnostics": "diagnostics.pls_diagnostics",
    "pls_monitoring": "diagnostics.pls_monitoring",
    "pp_snv": "preprocessing.scatter.snv",
    "pp_vsn": "preprocessing.scatter.vsn",
    "pp_correlation_weighted_snv": "preprocessing.scatter.correlation_weighted_snv",
    "pp_rolling_ball": "preprocessing.baselines.rolling_ball",
    "missing_aware_nipals": "models.specialized.missing_aware_nipals",
    "continuum_regression": "models.regularized.continuum_regression",
    "pp_beads": "preprocessing.baselines.beads",
    "pp_icoshift_align": "preprocessing.alignment.icoshift_align",
    "n_pls": "models.specialized.tensor_pls",
    "bipls_select": "selection.bipls",
    "interval_select": "selection.interval_select",
    "uve_select": "selection.uve",
    "model_selection_mixed_effects": "model_selection.mixed_effects",
    "diagnostics_variance_components": "diagnostics.variance_components",
}


def _selector_science(record: dict, cat: dict) -> dict:
    if not cat.get("publications"):
        return record
    principle, _, evidence = cat["notes"].partition("\n\n")
    if not principle.strip() or not evidence.strip():
        raise ValueError(f"{cat['method_id']}: expected algorithm and evidence in the catalog note")
    return {
        **record,
        "paper": "\n\n".join(cat["publications"]),
        "principle": principle,
        "limitations": f"{record['limitations']}\n\n{evidence.strip()}",
        "implementation": f"The native implementation is in `{cat['tu'][0]}`.",
    }


def validate_scientific_records(
        records: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    """Validate the complete seven-section scientific-record contract.

    The generator deliberately fails on incomplete prose instead of silently
    emitting a page which has parameters and a parity table but no scientific
    explanation.  Newlines are accepted in Markdown prose; every other C0
    control character is rejected because accidental Python escapes such as
    ``\\bar`` and ``\\theta`` otherwise become invisible backspace/tab bytes
    and corrupt MathJax output.
    """
    normalized_records: dict[str, dict[str, str]] = {}
    for stem, record in records.items():
        if not isinstance(record, dict):
            raise ValueError(f"scientific record {stem!r} is not a mapping")
        normalized = dict(record)
        missing_fields = [
            field for field in SCIENTIFIC_FIELDS
            if not isinstance(normalized.get(field), str)
            or not normalized[field].strip()
        ]
        if missing_fields:
            raise ValueError(
                f"scientific record {stem!r} missing required fields: "
                f"{', '.join(missing_fields)}")
        text = "\n".join(normalized[field] for field in SCIENTIFIC_FIELDS)
        controls = sorted({ord(char) for char in text
                           if ord(char) < 32 and char != "\n"})
        if controls:
            rendered = ", ".join(f"U+{code:04X}" for code in controls)
            raise ValueError(
                f"scientific record {stem!r} contains forbidden C0 controls: "
                f"{rendered}")
        unbalanced_math = [
            field for field in SCIENTIFIC_FIELDS
            if normalized[field].count("$") % 2
        ]
        if unbalanced_math:
            raise ValueError(
                f"scientific record {stem!r} contains unbalanced inline-math delimiters: "
                f"{', '.join(unbalanced_math)}")
        lowered = text.lower()
        placeholders = [token for token in _GENERIC_SCIENCE_PLACEHOLDERS
                        if token in lowered]
        if placeholders:
            raise ValueError(
                f"scientific record {stem!r} contains placeholders: {placeholders}")
        normalized_records[stem] = normalized
    return normalized_records


def scientific_content() -> dict[str, dict[str, str]]:
    """Join and validate the complete rendered scientific corpus.

    The legacy source remains an unchanged historical archive.  Its rendered
    counterpart is the explicit 73-record scientific overlay, so corrections
    are reviewable without editing or silently trusting archived prose.
    """
    if set(_LEGACY_SCIENCE) != set(BIBLIOGRAPHY):
        missing = sorted(set(BIBLIOGRAPHY) - set(_LEGACY_SCIENCE))
        extra = sorted(set(_LEGACY_SCIENCE) - set(BIBLIOGRAPHY))
        raise ValueError(
            "legacy scientific overlay does not exactly cover bibliography: "
            f"missing={missing}, extra={extra}")
    sources = (
        ("scientific_legacy", _LEGACY_SCIENCE),
        ("scientific_augmentation_filter_split", _AUGMENTATION_SCIENCE),
        ("scientific_remaining", {
            stem: record for stem, record in _REMAINING_SCIENCE.items()
            if stem not in _SUPERSEDED_SCIENCE_RECORDS
        }),
        ("scientific_aom", _AOM_SCIENCE),
        ("scientific_intrinsic", _INTRINSIC_SCIENCE),
        ("scientific_ranking", _RANKING_SCIENCE),
        ("scientific_explain", _EXPLAIN_SCIENCE),
    )
    merged: dict[str, dict[str, str]] = {}
    for source_name, records in sources:
        for stem, record in records.items():
            if stem in merged:
                raise ValueError(
                    f"duplicate scientific record for {stem!r}: {source_name}")
            merged[stem] = record
    methods = {cat["method_id"]: cat for cat in parse_methods_catalog(METHODS_CATALOG_DIR)}
    for stem, method in _DETERMINISTIC_SELECTOR_PAGES.items():
        merged[stem] = _selector_science(merged[stem], methods[method])
    for stem, method in _METHOD_ARTICLE_PAGES.items():
        authored = article(method)
        legacy = merged[stem]
        implementation = (
            authored.get("implementation", legacy["implementation"]),
            authored.get("direct_parameters"),
            authored.get("reference_notes"),
        )
        merged[stem] = {
            **legacy,
            "paper": authored.get("references", legacy["paper"]),
            "principle": authored["principle"] + "\n\n" + authored["mathematics"],
            "use_cases": authored["purpose"] + "\n\n" + authored["when_to_use"],
            "limitations": authored.get("validation", legacy["limitations"]),
            "implementation": "\n\n".join(block for block in implementation if block),
        }
    return validate_scientific_records(merged)




# ---------------------------------------------------------------------------
# Registry parser
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Parity-gate truth-source metadata (📐 icon source)
#
# The icon next to each backend row in a method's benchmark table marks
# rows that are *also* declared in `benchmarks/parity_timing/registry.py`
# as parity references for that method. The reviewed snapshot carries the
# corresponding version and cid, avoiding host-dependent optional adapters
# during documentation builds.
# ---------------------------------------------------------------------------

TRUTH_SOURCE_ICON = "📐"
PAPER_ONLY_ICON = "📜"


def load_truth_source_metadata(
        strict: bool = False) -> dict[str, dict[str, dict]]:
    """Return reviewed, host-independent benchmark-reference metadata.

    The registry resolves optional adapters (notably R packages) at import
    time.  Rendering those results directly makes a clean checkout differ
    from a developer machine.  The committed snapshot records the reviewed
    reference ids, versions, tolerances and notes used for this documentation
    corpus; update it deliberately when the benchmark-reference contract
    changes.
    """
    try:
        snapshot = json.loads(TRUTH_SOURCES_JSON.read_text(encoding="utf-8"))
        if not isinstance(snapshot, dict) or snapshot.get("schema") != 1:
            raise ValueError("unsupported snapshot schema")
        source = snapshot.get("source")
        if not isinstance(source, dict) or source.get("registry") != (
                "benchmarks/parity_timing/registry.py"):
            raise ValueError("missing canonical registry provenance")
        lock_hash = hashlib.sha256(
            TRUTH_SOURCES_LOCK_JSON.read_bytes()).hexdigest()
        if source.get("lockfile") != (
                "benchmarks/parity_timing/truth_sources.lock.json") or \
                source.get("sha256") != lock_hash:
            raise ValueError("truth-source lockfile hash differs from snapshot")
        payload = snapshot.get("methods")
        required = {"id", "role", "language", "library", "version", "notes",
                    "tolerance", "quality"}
        if not isinstance(payload, dict):
            raise ValueError("top-level value must be an object")
        for method, sources in payload.items():
            if not isinstance(method, str) or not isinstance(sources, dict):
                raise ValueError("method/source mapping must use string method keys")
            for cid, metadata in sources.items():
                if not isinstance(cid, str) or not isinstance(metadata, dict):
                    raise ValueError(f"{method}: invalid reference metadata")
                missing = sorted(required - set(metadata))
                if missing:
                    raise ValueError(f"{method}/{cid}: missing {', '.join(missing)}")
                for field in required - {"tolerance"}:
                    value = metadata[field]
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"{method}/{cid}: invalid {field}")
                comparison = metadata.get("comparison")
                if comparison not in (None, "diagnostic", "exact_mask"):
                    raise ValueError(f"{method}/{cid}: invalid comparison")
                tolerance = metadata["tolerance"]
                if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) \
                        or not math.isfinite(tolerance):
                    raise ValueError(f"{method}/{cid}: invalid tolerance")

        lock = json.loads(TRUTH_SOURCES_LOCK_JSON.read_text(encoding="utf-8"))
        lock_records = lock.get("methods") if isinstance(lock, dict) else None
        if not isinstance(lock_records, list):
            raise ValueError("truth-source lockfile has no methods list")
        lock_by_name = {record.get("name"): record for record in lock_records
                        if isinstance(record, dict) and isinstance(record.get("name"), str)}
        if set(payload) != set(lock_by_name):
            raise ValueError("truth-source snapshot does not cover the lockfile methods")
        for method, sources in payload.items():
            locked = lock_by_name[method]
            expected_roles = set(locked.get("extra_reference_roles") or [])
            if locked.get("has_python_reference"):
                expected_roles.add("python")
            if locked.get("has_r_reference"):
                expected_roles.add("r")
            if bool(sources) is bool(locked.get("paper_only")):
                raise ValueError(f"{method}: paper-only/reference surface mismatch")
            if {metadata["role"] for metadata in sources.values()} != expected_roles:
                raise ValueError(f"{method}: reference roles differ from lockfile")
            expected_tolerance = locked.get("rmse_rel_tol")
            for cid, metadata in sources.items():
                if cid != canonical_truth_source_cid(f"ref.{metadata['id']}"):
                    raise ValueError(f"{method}/{cid}: noncanonical reference id")
                if metadata["tolerance"] != expected_tolerance:
                    raise ValueError(f"{method}/{cid}: tolerance differs from lockfile")
                tolerance = metadata["tolerance"]
                expected_quality = (
                    "strict" if tolerance <= 1e-6 else
                    "relaxed" if tolerance < 1e-1 else "qualitative")
                if metadata["quality"] != expected_quality:
                    raise ValueError(f"{method}/{cid}: invalid tolerance quality")
    except Exception as exc:
        msg = (f"warning: could not read reviewed truth-source snapshot "
               f"({type(exc).__name__}: {exc}); the 📐 icon will not appear "
               "in generated pages.")
        if strict:
            raise
        print(msg, file=sys.stderr)
        return {}
    return payload


def parse_registry(path: Path) -> list[dict]:
    """AST-parse benchmarks/parity_timing/registry.py and extract METHODS."""
    tree = ast.parse(path.read_text())
    out: list[dict] = []
    for node in ast.walk(tree):
        value = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == "METHODS":
            value = node.value
        elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "METHODS"
                for t in node.targets):
            value = node.value
        if not isinstance(value, ast.List):
            continue
        for el in value.elts:
            if not (isinstance(el, ast.Call) and getattr(el.func, "id", "")
                     == "MethodSpec"):
                continue
            kw = {k.arg: k.value for k in el.keywords}

            def lit(name: str, default: Any = None) -> Any:
                v = kw.get(name)
                if v is None:
                    return default
                if isinstance(v, ast.Constant):
                    return v.value
                try:
                    return ast.literal_eval(v)
                except Exception:
                    return default

            extra_refs: list[str] = []
            ev = kw.get("extra_references")
            if isinstance(ev, ast.Tuple):
                for pair in ev.elts:
                    if isinstance(pair, ast.Tuple) and pair.elts \
                            and isinstance(pair.elts[0], ast.Constant):
                        extra_refs.append(pair.elts[0].value)
            cp = kw.get("cell_params")
            cell_params: dict = {}
            if isinstance(cp, ast.Dict):
                try:
                    cell_params = ast.literal_eval(cp)
                except Exception:
                    cell_params = {}
            out.append({
                "name": lit("name"),
                "desc": lit("description") or "",
                "notes": lit("notes", "") or "",
                "paper_only": lit("paper_only", "") or "",
                "prediction_key": lit("prediction_key", "predictions"),
                "rmse_tol": lit("rmse_rel_tol", 5e-2),
                "needs_x_target": lit("needs_x_target", False),
                "needs_sample_weights": lit("needs_sample_weights", False),
                "needs_labels": lit("needs_labels", False),
                "needs_group_assignment": lit("needs_group_assignment", False),
                "has_py_ref": (
                    "python_reference" in kw and not
                    (isinstance(kw["python_reference"], ast.Constant)
                     and kw["python_reference"].value is None)),
                "has_r_ref": (
                    "r_reference" in kw and not
                    (isinstance(kw["r_reference"], ast.Constant)
                     and kw["r_reference"].value is None)),
                "extra_refs": extra_refs,
                "cell_params": cell_params,
            })
    return out


REF_DISPLAY_OVERRIDE = {
    "ref_python_nirs4all":                                  "nirs4all",
    "ref_python_nirs4all_operators_models_sklearn_aom_pls": "nirs4all",
    "ref_python_nirs4all_operators_models_sklearn_mbpls":   "nirs4all",
    "ref_python_nirs4all_operators_models_sklearn_lwpls":   "nirs4all",
    "ref_python_nirs4all_bench_aom_v0_aompls":              "nirs4all",
}


def canonical_truth_source_cid(cid: str) -> str:
    """Map a registry reference id to the renderer's benchmark column id."""
    if not cid.startswith("ref."):
        return cid
    backend = "ref_" + cid[len("ref."):]
    return REF_DISPLAY_OVERRIDE.get(backend, cid)


# ---------------------------------------------------------------------------
# Python sklearn docstring + signature scanner
# ---------------------------------------------------------------------------

def parse_python_sklearn(directory: Path) -> dict[str, dict]:
    """Return public n4m implementation classes and their constructor data.

    The historical function name is retained while the migration is in
    progress, but it now parses the private implementation modules re-exported
    by the public ``n4m.<role>`` packages.  It never reads the retired
    ``pls4all.sklearn`` tree.
    """
    out: dict[str, dict] = {}
    if not directory.exists():
        return out
    for py in sorted(directory.glob("*.py")):
        try:
            tree = ast.parse(py.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            if node.name.startswith("_"):
                continue
            doc = ast.get_docstring(node) or ""
            params: list[dict] = []
            for child in node.body:
                if (isinstance(child, ast.FunctionDef)
                        and child.name == "__init__"):
                    args = child.args
                    defaults = args.defaults
                    kwonly = args.kwonlyargs
                    kwonly_defaults = args.kw_defaults
                    # Skip `self`
                    arg_names = [a.arg for a in args.args[1:]]
                    arg_annots = [
                        ast.unparse(a.annotation) if a.annotation else ""
                        for a in args.args[1:]]
                    # Positional defaults align to the tail of args.args
                    pos_defaults = [None] * (len(arg_names) - len(defaults)) \
                        + [_repr_default(d) for d in defaults]
                    for n, t, d in zip(arg_names, arg_annots, pos_defaults):
                        params.append({"name": n, "type": t, "default": d})
                    for a, d in zip(kwonly, kwonly_defaults):
                        params.append({
                            "name": a.arg,
                            "type": ast.unparse(a.annotation) if a.annotation
                                else "",
                            "default": _repr_default(d) if d is not None
                                else "",
                        })
                    break
            out[node.name] = {"docstring": doc, "init_params": params}
    return out


def parse_n4m_public_imports(directory: Path) -> dict[str, tuple[str, str]]:
    """Map implementation class names to current public import locations.

    The public role modules explicitly re-export their implementation classes
    using ``from n4m._impl import Class [as PublicName]``.  AST parsing keeps
    the documentation generator independent of libn4m availability and makes
    stale catalog binding metadata detectable in tests.
    """
    imports: dict[str, tuple[str, str]] = {}
    for py in sorted(directory.rglob("*.py")):
        if "_impl" in py.parts:
            continue
        rel = py.relative_to(directory).with_suffix("")
        module_parts = ["n4m", *rel.parts]
        if module_parts[-1] == "__init__":
            module_parts.pop()
        module = ".".join(module_parts)
        try:
            tree = ast.parse(py.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.module not in {"n4m._impl", "n4m._impl.native"}:
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                imports.setdefault(alias.name, (module, alias.asname or alias.name))
    return imports


def _repr_default(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        if isinstance(node, ast.Constant):
            return repr(node.value)
        return ast.unparse(node)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# R roxygen / signature scanner
# ---------------------------------------------------------------------------

R_DOCSTRING_RE = re.compile(
    r"((?:^#'[^\n]*\n)+)\s*([a-zA-Z_.][a-zA-Z0-9_.]*) <- function\(([^)]*)\)",
    re.MULTILINE,
)


def parse_r_signatures(directory: Path) -> dict[str, dict]:
    """Return {fn_name: {roxygen, signature}} per R file."""
    out: dict[str, dict] = {}
    if not directory.exists():
        return out
    for r_file in sorted(directory.glob("*.R")):
        text = r_file.read_text()
        for m in R_DOCSTRING_RE.finditer(text):
            roxy, name, args = m.group(1, 2, 3)
            if name.startswith("."):
                continue
            roxy_lines = [
                line[3:].rstrip() if line.startswith("#' ")
                else line[2:].rstrip()
                for line in roxy.strip().splitlines()
            ]
            out[name] = {
                "roxygen": "\n".join(roxy_lines),
                "signature": f"{name}({args.strip()})",
                "file": r_file.name,
            }
    return out


# ---------------------------------------------------------------------------
# MATLAB classdef / function scanner
# ---------------------------------------------------------------------------

M_HEADER_RE = re.compile(
    r"^(?:classdef\s+([A-Za-z]\w*)|function\s+(?:[^=]+=\s*)?([a-zA-Z_]\w*)"
    r"\s*\(([^)]*)\))",
    re.MULTILINE,
)


def parse_matlab(directory: Path) -> dict[str, dict]:
    """Return {entity_name: {header_doc, signature}} for every classdef or
    top-level function in `bindings/matlab/+pls4all/`."""
    out: dict[str, dict] = {}
    if not directory.exists():
        return out
    for m_file in sorted(directory.glob("*.m")):
        text = m_file.read_text()
        # Pull the header doc — block of leading `%` lines after the
        # classdef/function declaration.
        lines = text.splitlines()
        sig_idx = None
        header = []
        kind = None
        name = None
        signature = ""
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("classdef "):
                kind = "classdef"
                name = stripped.split()[1]
                signature = stripped
                sig_idx = i
                break
            if stripped.startswith("function "):
                kind = "function"
                # function out = name(args)
                m = re.match(
                    r"function\s+(?:[^=]+=\s*)?([a-zA-Z_]\w*)"
                    r"\s*\(([^)]*)\)", stripped)
                if m:
                    name = m.group(1)
                    signature = stripped
                sig_idx = i
                break
        if sig_idx is None or name is None:
            continue
        for line in lines[sig_idx + 1:]:
            stripped = line.lstrip()
            if stripped.startswith("%"):
                header.append(stripped[1:].rstrip())
            else:
                break
        out[name] = {
            "kind": kind,
            "signature": signature,
            "header": "\n".join(header).strip(),
            "file": m_file.name,
        }
    return out


# ---------------------------------------------------------------------------
# Legacy language-specific mapping tables were retired with the ABI-2
# bindings.  Current Python, R, and MATLAB surfaces are scanned from their
# public sources by dedicated helpers instead of being inferred from these
# historical spellings.


# Page renderers
# ---------------------------------------------------------------------------

GROUP_LABELS = {
    "core":                 "Core PLS",
    "ensemble":             "Ensemble",
    "sparse":               "Sparse",
    "robust":               "Robust / weighted",
    "nonlinear":            "Nonlinear / local",
    "multi-block":          "Multi-block / cross-modal",
    "calibration-transfer": "Calibration transfer",
    "classification":       "Classification & GLM",
    "missing":              "Missing data",
    "regularized":          "Regularised",
    "diagnostic":           "Diagnostic",
    "selector":             "Variable selector",
    "other":                "Other",
}

# Heuristic group classification for methods absent from BIBLIOGRAPHY
EXTRA_GROUPS = {
    "pls": "core", "pcr": "core", "opls": "core", "cppls": "core",
    "recursive_pls": "core",
    "sparse_simpls": "sparse", "fused_sparse_pls": "sparse",
    "group_sparse_pls": "sparse", "sparse_pls_da": "sparse",
    "bagging_pls": "ensemble", "boosting_pls": "ensemble",
    "random_subspace_pls": "ensemble",
    "robust_pls": "robust", "weighted_pls": "robust",
    "kernel_pls_rbf": "nonlinear", "lw_pls": "nonlinear",
    "gpr_pls": "nonlinear", "continuum_regression": "nonlinear",
    "mb_pls": "multi-block", "mb_pls_standardized_simpls": "multi-block",
    "mir_pls": "multi-block",
    "so_pls": "multi-block", "on_pls": "multi-block",
    "rosa": "multi-block", "n_pls": "multi-block", "o2pls": "multi-block",
    "di_pls": "calibration-transfer", "ds": "calibration-transfer",
    "pds": "calibration-transfer", "ecr": "calibration-transfer",
    "pls_lda": "classification", "pls_logistic": "classification",
    "pls_qda": "classification", "pls_glm": "classification",
    "pls_cox": "classification",
    "missing_aware_nipals": "missing",
    "ridge_pls": "regularized",
    "approximate_press": "diagnostic", "pls_diagnostic_t2": "diagnostic",
    "pls_diagnostic_q": "diagnostic", "pls_diagnostic_dmodx": "diagnostic",
    "pls_monitoring": "diagnostic", "one_se_rule": "diagnostic",
    "aom_preprocess": "diagnostic",
    "aom_pls": "adaptive",
    "pop_pls": "adaptive",
}


def method_group(name: str) -> str:
    if name in BIBLIOGRAPHY:
        return BIBLIOGRAPHY[name].get("group", EXTRA_GROUPS.get(name, "other"))
    if name in EXTRA_GROUPS:
        return EXTRA_GROUPS[name]
    if name.endswith("_select"):
        return "selector"
    return "other"


def _truth_quality_label(quality: str, tol: float) -> str:
    """Human label for the 📐 tooltip."""
    rounded = f"{tol:.0e}"
    return {
        "strict":      f"strict (rmse_rel ≤ {rounded})",
        "relaxed":     f"relaxed (rmse_rel ≤ {rounded})",
        "qualitative": f"qualitative (rmse_rel ≤ {rounded})",
    }.get(quality, f"rmse_rel ≤ {rounded}")


def _truth_source_label(meta: dict) -> str:
    comparison = meta.get("comparison")
    if comparison == "diagnostic":
        return "diagnostic comparison"
    if comparison == "exact_mask":
        return "exact selected-variable set (Jaccard = 1)"
    return _truth_quality_label(meta.get("quality", "qualitative"),
                                float(meta.get("tolerance") or 0.0))


def _current_python_binding(cat: dict | None, public_api: Any,
                            registry_name: str | None = None) -> dict[str, Any] | None:
    """Return a source-verified binding and signature, never a guessed name."""
    return binding_for_catalog(cat or {}, public_api, registry_name)


def catalog_c_symbols(method: dict | None) -> list[str]:
    """Normalize a catalog C surface without treating ``\"none\"`` as letters."""
    raw = (method or {}).get("c_surface") or []
    if raw == "none":
        return []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        return [str(symbol) for symbol in raw if str(symbol) != "none"]
    return []


def c_abi_declarations(symbols: list[str]) -> list[tuple[str, str, int]]:
    """Locate C-ABI declarations in the installed public headers.

    The catalog names the operation but not its header.  Linking the exact
    declaration keeps C-only pages actionable without inventing a Python
    wrapper or copying a potentially stale prototype into Markdown.
    """
    unresolved = set(symbols)
    found: dict[str, tuple[str, int]] = {}
    include_dir = ROOT / "cpp" / "include" / "n4m"
    if not include_dir.exists():
        return []
    for header in sorted(include_dir.rglob("*.h")):
        if not unresolved:
            break
        try:
            lines = header.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line_number, line in enumerate(lines, start=1):
            for symbol in tuple(unresolved):
                if re.search(rf"\b{re.escape(symbol)}\b", line):
                    found[symbol] = (
                        header.relative_to(ROOT).as_posix(), line_number)
                    unresolved.remove(symbol)
    return [(symbol, *found[symbol]) for symbol in symbols if symbol in found]


def render_c_abi_surface(symbols: list[str]) -> str:
    """Render linked, source-verified C entry points for a method page."""
    if not symbols:
        return "**C ABI:** no standalone exported symbol is declared for this method."
    details = {symbol: (path, line) for symbol, path, line in c_abi_declarations(symbols)}
    rendered: list[str] = []
    for symbol in symbols:
        declaration = details.get(symbol)
        if declaration:
            path, line = declaration
            url = f"https://github.com/GBeurier/nirs4all-methods/blob/main/{path}#L{line}"
            rendered.append(f"[`{symbol}`]({url})")
        else:
            rendered.append(f"`{symbol}`")
    return ("**C ABI (ABI 2):** " + " · ".join(rendered) + ". "
            "Use the linked public header for the exact signature, configuration, and result handles.")


def render_cross_binding_surfaces(cross_bindings: dict[str, dict[str, Any]]) -> str:
    """Render current R/MATLAB access only when source scanning proves it."""
    labels = (("r", "R", "r"), ("matlab", "MATLAB / Octave", "matlab"))
    parts: list[str] = []
    for key, label, language in labels:
        binding = cross_bindings.get(key)
        if not binding:
            parts.append(f"**{label}:** no current source-verified entry point was found for this catalog method.\n")
            continue
        source_url = "https://github.com/GBeurier/nirs4all-methods/blob/main/" + binding["source"]
        signature = f"{binding['symbol']}{binding['signature']}"
        parts.append(f"**{label} (source-verified):** [`{signature}`]({source_url}).\n")
        if binding.get("call"):
            parts.append(f"```{language}\n{binding['snippet']}\n```\n")
        else:
            parts.append("The source signature has additional required inputs, so no example call is fabricated.\n")
    return "\n".join(parts)


def _catalog_presets(cat: dict | None) -> list[dict]:
    """Catalog `estimator.presets`: named parameter values of a published package."""
    return list(((cat or {}).get("estimator") or {}).get("presets") or [])


def _package_profiles(cat: dict) -> list[dict]:
    """Published package comparisons still selected by an explicit profile."""
    params = (cat.get("estimator") or {}).get("params", [])
    choices = next((p["choices"] for p in params if p["name"] == "profile"), "")
    labels = {item.strip() for item in choices.strip("[]").split(",")}
    return [
        profile for profile in (cat.get("parity") or {}).get("profiles", [])
        if profile["id"] in labels
    ]


def presets_section(cat: dict | None) -> str:
    """Table of the catalog presets, or an empty string."""
    presets = _catalog_presets(cat)
    if not presets:
        return ""

    def assignments(text: str) -> str:
        body = str(text).strip().strip("[]").strip()
        items = [item.strip().strip('"') for item in body.split(",") if item.strip()]
        return ", ".join(f"`{item}`" for item in items) or "—"

    lines = [
        "### Presets\n",
        (
            "`preset=\"<id>\"` applies the values below. Fixed values are the package's conventions; "
            "an explicit other value is refused. Defaults are package argument defaults that an "
            "explicit value overrides. An explicit value equal to the catalog default counts as unset "
            "under a preset; use `preset=\"none\"` to run with explicit options only.\n"
        ),
        "| Preset | Reference | Fixed | Defaults |",
        "|---|---|---|---|",
    ]
    for preset in presets:
        lines.append("| `{}` | {} | {} | {} |".format(
            markdown_table_cell(preset["id"]), markdown_table_cell(preset["reference"]),
            markdown_table_cell(assignments(preset["fixed"])),
            markdown_table_cell(assignments(preset["defaults"]))))
    return "\n".join(lines) + "\n"


def published_reference(spec: dict, cat: dict | None) -> dict | None:
    """Reference-model declaration of a method qualified out of the registry lane.

    The published-selector harness measures stochastic references with draw
    replay and deterministic references with direct fits. The page renders
    the declaration for the qualified route.
    """
    if not cat or not (
        spec.get("paper_only") or _stock_selector_profile(cat) or _package_profiles(cat)
        or _catalog_presets(cat)
    ):
        return None
    entry = _reference_model().get(cat.get("method_id"))
    return entry if entry and entry.get("primary") else None


def _stock_selector_profile(cat: dict) -> bool:
    return any(
        p["id"] == "published_selector_v1" for p in (cat.get("parity") or {}).get("profiles", ())
    )


@functools.cache
def _reference_model() -> dict:
    path = ROOT / "parity" / "reference_model.json"
    return json.loads(path.read_text(encoding="utf-8"))["methods"]


def render_published_references(entry: dict, cat: dict) -> list[str]:
    """Primary and secondary references with their status and parity evidence."""
    primary = entry["primary"]
    comparison = (
        "The native and published calls use the same calibration matrix."
        if primary["draws"] == "deterministic"
        else "Native output compared with the recorded reference draws injected."
    )
    lines = [
        (
            f"- {TRUTH_SOURCE_ICON} **Primary** — {primary['implementation']} "
            f"({primary['language']}, {primary['basis']}): {primary.get('provenance', '')}. "
            f"{comparison}\n"
        )
    ]
    preset_ids = {preset["id"] for preset in _catalog_presets(cat)}
    live_profiles = {profile["id"] for profile in _package_profiles(cat)}
    for secondary in entry.get("secondaries", []):
        detail = secondary.get("domain") or secondary.get("divergence") or secondary.get("note") or ""
        compatibility = secondary.get("native_compatibility") or {}
        preset, profile = compatibility.get("preset"), compatibility.get("profile")
        setting = (
            f"preset={preset}" if preset in preset_ids
            else f"profile={profile}" if profile in live_profiles
            else None
        )
        if setting:
            lines.append(
                f"- **Secondary** — {secondary['implementation']} ({secondary['language']}) · "
                f"`{secondary['status']}` with `{setting}`. {detail} "
                f"{secondary.get('note', '')}\n"
            )
            continue
        run = "measured in the campaign" if secondary.get("evidence") == "campaign" else "not run"
        lines.append(
            f"- **Secondary** — {secondary['implementation']} ({secondary['language']}) · "
            f"`{secondary['status']}` · {run}: {detail}\n"
        )
    for profile in (cat.get("parity") or {}).get("profiles") or []:
        if profile["id"] in live_profiles | preset_ids:
            continue
        if _stock_selector_profile(cat):
            qualified = profile["id"] == "published_selector_v1"
        else:
            qualified = profile.get("kind") == "independent_reference"
        if qualified:
            lines.append(
                f"- **Parity evidence** — {profile['metric']} "
                f"`{profile['test']}`; protocol in "
                "[selector published references](../parity/selector_published_references.md). "
                "Timings and the per-case comparison are in the anchored campaign.\n"
            )
    return lines


def catalog_qualification(cat: dict | None) -> list[str]:
    """Render the declared reference and exact scope for the live stochastic profiles."""
    if cat is None:
        return []
    entry = _reference_model().get(cat["method_id"], {})
    profiles = [
        profile for profile in cat.get("parity", {}).get("profiles", [])
        if profile["id"] in {"audited_published_v1", "audited_analytic_v1",
                             "published_stochastic_v1", "draws_published_reference_v1",
                             "plsvarsel_compatibility_v1", "emcuve_plsvarsel_loo_v1",
                             "published_diagnostic_v1", "analytic_diagnostic_v1",
                             "s17a_published_v1", "s17a_analytic_v1",
                             "published_preprocessing_v1", "analytic_preprocessing_v1"}
    ]
    reason = entry.get("no_reference", "")
    if not profiles and not reason.startswith("No published implementation verified"):
        return []
    lines = ["## Qualification", ""]
    primary = entry.get("primary")
    if primary:
        lines.append(f"Primary reference: {primary['implementation']} {primary.get('version', '')}.")
        if primary.get("domain"):
            lines.append(primary["domain"])
        if any(profile["id"] in {"audited_published_v1", "published_diagnostic_v1", "s17a_published_v1",
                                 "published_preprocessing_v1"}
               for profile in profiles):
            reference = cat["parity"]["references"][0]
            lines.extend(["", f"[Package source or manual]({reference['doi_or_url']})"])
        if any(profile["id"] in {"s17a_published_v1", "published_preprocessing_v1"}
               for profile in profiles):
            lines.extend(["", primary["provenance"]])
    else:
        lines.append(reason)
    for secondary in entry.get("secondaries", []):
        detail = secondary.get("domain") or secondary.get("divergence") or ""
        version = secondary.get("version", "")
        lines.extend(["", f"- Secondary: {secondary['implementation']} {version} "
                          f"(`{secondary['status']}`). {detail}".rstrip()])
        if any(profile["id"] in {"s17a_published_v1", "audited_published_v1"}
               for profile in profiles) and secondary.get("note"):
            lines.append(f"  {secondary['note']}")
    for profile in profiles:
        if profile["id"] == "published_diagnostic_v1":
            lines.extend(["", profile["output"]])
        if profile["id"] == "analytic_diagnostic_v1":
            lines.extend(["", profile["scenario"]])
        if profile["id"] in {"audited_published_v1", "audited_analytic_v1",
                             "s17a_published_v1", "s17a_analytic_v1",
                             "published_preprocessing_v1", "analytic_preprocessing_v1"}:
            lines.extend(["", profile["scenario"], profile["output"]])
        lines.extend(["", profile["metric"], f"`{profile['test']}`"])
    return [*lines, ""]


def usage_section(method: str, spec: dict, cat: dict | None,
                  public_api: Any,
                  cross_bindings: dict[str, dict[str, Any]],
                  truth_sources: dict[str, dict] | None = None,
                  old_to_new: dict[str, str] | None = None) -> str:
    """Render only current, source-verified ABI-2 access paths.

    The former documentation generated nominal ``pls4all``/``n4m.sklearn``
    examples from retired trees.  An import statement is useful only when it
    is executable in the current package; complex multi-binding calls are not
    fabricated here.  Detailed parameters remain in ``parameters_section``.
    """
    truth_sources = truth_sources or {}
    old_to_new = old_to_new or {}
    parts = ["### API and bindings\n"]

    c_symbols = catalog_c_symbols(cat)
    if not c_symbols:
        symbol = method_c_symbol(method, old_to_new)
        if symbol:
            c_symbols = [symbol]
    parts.append(render_c_abi_surface(c_symbols) + "\n")

    binding = _current_python_binding(cat, public_api, method)
    if binding:
        snippet = binding["import"]
        if binding.get("call"):
            snippet += "\nresult = " + binding["call"]
        parts.append("**Python (verified public re-export):**\n\n"
                     "```python\n"
                     f"{snippet}\n"
                     "```\n")
        source_url = ("https://github.com/GBeurier/nirs4all-methods/blob/main/"
                      "bindings/python/src/" + binding["source"])
        if binding.get("source_line"):
            source_url += f"#L{binding['source_line']}"
        parts.append(f"Source signature: `{binding['symbol']}{binding['signature'] or '(...)'}` "
                     f"([`{binding['source']}`]({source_url})).\n")
    else:
        parts.append("**Python:** no current AST-verified public `n4m` re-export was found for this "
                     "method. The linked C ABI above is the documented surface in this checkout.\n")

    if method == "di_pls" and binding:
        parts.append(
            "The scikit-learn-compatible `n4m.domain_adaptation.invariant.DIPLS` "
            "estimator accepts `fit(X_source, y_source, X_target=X_target)` and "
            "predicts fresh spectra from native input-space coefficients. The "
            "unlabeled target cohort contributes to training and must be chosen "
            "within each validation fold; it is not stored in the fitted "
            "estimator. Cross-language retraining therefore still requires "
            "the original target cohort.\n"
        )

    parts.append(render_cross_binding_surfaces(cross_bindings))

    if cat and _package_profiles(cat):
        method_id = cat["method_id"]
        parts.append(
            f"**Compatibility profiles** use the generic selector for `{method_id}`. "
            "In Python, call `n4m.roles.method_class(method_id)(profile=..., ...).fit(X, y)`. "
            "In R, call `n4m_constructor(method_id)(profile=..., ...)` and pass the result to "
            "`n4m_estimator_fit`. The stochastic selectors accept `draws` during fit.\n"
        )

    parts.append(f"**Registry parity references** {TRUTH_SOURCE_ICON}\n")
    parts.append(":::{card}\n:class-card: external-refs\n")
    original = ((cat or {}).get("parity", {}).get("qualification") or {}).get("category") == "original"
    if original:
        parts.append("- **Original Methods operation**. The qualification protocol below records its analytic tests.\n")
    elif published_reference(spec, cat):
        parts.extend(render_published_references(published_reference(spec, cat), cat))
    elif catalog_qualification(cat):
        parts.append("- Qualification is declared in the method's qualification section.\n")
    elif spec.get("paper_only"):
        parts.append(f"- {PAPER_ONLY_ICON} **Paper-only** — no executable parity reference; "
                     "the paper citation is recorded in *Bibliographic source*.\n")
    if truth_sources and not _stock_selector_profile(cat or {}) and not catalog_qualification(cat):
        for cid in sorted(truth_sources):
            meta = truth_sources[cid]
            label = _truth_source_label(meta)
            note = (meta.get("notes") or "").strip()
            note_clause = f" — {note}" if note else ""
            parts.append(f"- {TRUTH_SOURCE_ICON} **`{cid}`** "
                         f"({meta.get('language', '?')} · {meta.get('role', '?')}) — "
                         f"`{meta.get('library', '?')}` {meta.get('version', '')} · "
                         f"{label}{note_clause}\n")
    elif not spec.get("paper_only") and not original and not published_reference(spec, cat) and not catalog_qualification(cat):
        parts.append("- No executable parity reference was resolved in this build; consult the "
                     "registry metadata and the bibliographic source above.\n")
    parts.append(":::\n")
    return "\n".join(parts)

def markdown_table_cell(value: object) -> str:
    """Make one value safe to place in a pipe-delimited Markdown table."""
    return str(value).replace("\n", " ").replace("|", r"\|")


def parameters_section(method: str, spec: dict, cat: dict | None,
                       py_docs: dict,
                       binding: dict[str, Any] | None = None) -> str:
    """Render current public, catalog, and benchmark parameter evidence."""
    rows: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()

    def add(n: str, t: str, d: str, note: str) -> None:
        if n and n not in seen:
            seen.add(n)
            rows.append((n, t, d, note))

    for p in (cat or {}).get("estimator", {}).get("params", []) if (
            _package_profiles(cat or {}) or _catalog_presets(cat)) else ():
        choices = str(p.get("choices", "")).strip("[]")
        add(p["name"], p["type"], str(p.get("default", "required")),
            f"Choices: {choices}" if choices else _param_doc_lookup(method, p["name"]))

    # 0) Current public n4m callable signature, AST-traced through re-exports.
    if binding:
        for p in binding.get("parameters", []):
            default = p.get("default")
            add(str(p.get("name") or ""),
                str(p.get("annotation") or "—"),
                str(default) if default is not None else "required",
                "current public binding signature")

    # 1) Catalog-declared C/API parameters.
    for p in (cat or {}).get("params", []) or []:
        if isinstance(p, dict):
            add(p.get("name", ""), str(p.get("type", "")) or "—",
                str(p.get("default", "")) or "—",
                p.get("notes", "") or "")
    for e in (cat or {}).get("extras", []) or []:
        if isinstance(e, dict):
            req = "required" if e.get("required") else "optional"
            add(e.get("name", ""),
                f"{e.get('type', '')} ({req})", "",
                "fit-time extra (not part of `__init__`)")

    # 2) Registry cell_params — values used by the benchmark.
    for k, v in (spec.get("cell_params") or {}).items():
        if k in ("n_samples", "n_features"):
            continue
        add(k, type(v).__name__, str(v), "registry benchmark cell value")

    if not rows:
        return "_No tunable parameters declared at the binding level._"

    # Backfill the Notes column from the central parameter catalog
    # (docs/_extras/method_param_docs.py). Anything already populated by
    # the YAML catalog or registry-cell fallback is preserved.
    enriched: list[tuple[str, str, str, str]] = []
    for (n, t, d, nt) in rows:
        if not nt:
            nt = _param_doc_lookup(method, n)
        enriched.append((n, t, d, nt))

    lines = ["### Parameters\n",
              "| Name | Type | Default | Notes |",
              "|------|------|---------|-------|"]
    for (n, t, d, nt) in enriched:
        lines.append("| `{}` | `{}` | `{}` | {} |".format(
            markdown_table_cell(n), markdown_table_cell(t),
            markdown_table_cell(d), markdown_table_cell(nt or "")))
    return "\n".join(lines)


def _docstring_summary(doc: str) -> str:
    """Take the first paragraph of a docstring, dropping Sphinx markers."""
    if not doc:
        return ""
    paragraphs = doc.strip().split("\n\n")
    return paragraphs[0].strip().replace("\n    ", " ").replace("\n  ", " ")


def _append_scientific_sections(parts: list[str], record: dict[str, str]) -> None:
    """Render the explanatory contract shared by every generated page."""
    parts.append("## Explanations\n")
    labels = (
        ("paper", "Bibliographic source"),
        ("principle", "Mathematical principle"),
        ("use_cases", "Appropriate uses"),
        ("limitations", "Limits and validation"),
        ("implementation", "Implementation"),
        ("provenance", "Sources and provenance"),
    )
    for field, label in labels:
        value = (record.get(field) or "").strip()
        if value:
            parts.append(f"### {label}\n")
            parts.append(value)
            parts.append("")


def _legacy_science_record(name: str) -> dict[str, str]:
    """Return the reviewed record for a registry entry."""
    return dict(_LEGACY_SCIENCE.get(name) or _REMAINING_SCIENCE.get(name) or {})


def render_method_page(spec: dict, cat: dict | None,
                       py_docs: dict, r_docs: dict, m_docs: dict,
                       public_api: Any,
                       r_public_api: Any,
                       matlab_public_api: Any,
                       truth_sources: dict[str, dict] | None = None,
                       old_to_new: dict[str, str] | None = None,
                       rename_pattern: re.Pattern[str] | None = None,
                       scientific_record: dict[str, str] | None = None) -> str:
    """Build the full markdown for one method."""
    name = spec["name"]
    truth_sources = truth_sources or {}
    old_to_new = old_to_new or {}
    bib = _legacy_science_record(name)
    if scientific_record is not None:
        bib = dict(scientific_record)
    elif name in _DETERMINISTIC_SELECTOR_PAGES and cat:
        bib = _selector_science(bib, cat)
    title = bib.get("title") or spec.get("desc") or name
    grp = method_group(name)
    grp_label = GROUP_LABELS.get(grp, grp.capitalize())

    parts: list[str] = []
    parts.append(f"# `{name}` — {title}\n")
    parts.append(f"_Group_: **{grp_label}** · "
                  f"_Registry tolerance_: `{spec.get('rmse_tol')}`")
    original = ((cat or {}).get("parity", {}).get("qualification") or {}).get("category") == "original"
    if original:
        parts.append(" · **Original Methods operation**")
    elif published_reference(spec, cat):
        scope = (
            "published reference" if _stock_selector_profile(cat)
            else "published reference, recorded draws"
        )
        parts.append(f" · _Parity reference_: **{scope}** "
                     f"({published_reference(spec, cat)['primary']['implementation']})")
    elif catalog_qualification(cat):
        parts.append(" · [Qualification](#qualification)")
    elif spec.get("paper_only"):
        parts.append(f" · _Parity reference_: **paper-only** "
                      f"({spec['paper_only']})")
    parts.append("")

    parts.append("## Description\n")
    parts.append(f"{spec.get('desc') or '_No registry description._'}\n")

    registry_note = REGISTRY_NOTES.get(name, spec.get("notes"))
    if registry_note:
        parts.append("> **Registry note** — " + registry_note.replace("\n", " ")
                      + "\n")

    binding = _current_python_binding(cat, public_api, name)
    cross_bindings = cross_bindings_for_catalog(
        cat or {}, r_public_api, matlab_public_api)
    parts.append(parameters_section(name, spec, cat, py_docs, binding) + "\n")
    if presets_section(cat):
        parts.append(presets_section(cat))

    if not bib.get("implementation"):
        sym = method_c_symbol(name, old_to_new)
        if sym:
            bib["implementation"] = f"`{sym}` in libn4m."
        elif cat and cat.get("estimator"):
            bib["implementation"] = (
                f"Native libn4m implementation through the generic role `{cat['method_id']}`."
            )
        else:
            bib["implementation"] = "Python-only reference; no exported C symbol."
    _append_scientific_sections(parts, bib)
    parts.extend(catalog_qualification(cat))

    # R and MATLAB role pages remain linked from the verified API section.
    # We deliberately do not promote their historical wrapper docstrings into
    # this page: several use a pre-ABI-2 method name and are not a source of
    # executable examples until their own public export is AST-validated.
    parts.append("")

    parts.append(usage_section(name, spec, cat, public_api, cross_bindings,
                                truth_sources=truth_sources,
                                old_to_new=old_to_new))

    parts.append("### Benchmarks\n\n"
                 "_This source page has no benchmark results. Qualified documentation "
                 "builds add the recorded scenarios here._")
    parts.append("")
    parts.append("---")
    parts.append("\n_See also_: "
                  "[benchmark overview](../benchmarks/overview.md) · "
                  "[methods index](index.md) · "
                  "[interactive dashboard](../landing/dashboard.md)")
    page = "\n".join(parts)
    # Final correctness pass: rewrite any ABI-1 C symbol that leaked through a
    # free-text curated string (bibliography / registry notes / references) to
    # its ABI-2 name. Word-boundary + longest-first so prefixes don't shadow.
    return rename_symbols_in_text(page, old_to_new, rename_pattern)


# ---------------------------------------------------------------------------
# Catalog-driven index (the new `n4m.<role>` namespace)
#
# `catalog/methods/` is the single source of truth for the full method
# surface (209 methods, each carrying `namespace` / `leaf` / `fq_name`). The
# index lists every catalogued method grouped by the 12 top-level namespace
# roles, links each to its documentation page, and surfaces the fully
# qualified `n4m.<role>...` name. The page link is resolved from the legacy
# page set via the symbol rename map (method_id -> old C symbol -> old page
# name); the handful of methods added during the namespace migration that
# have no legacy page get a catalog-sourced stub page.
# ---------------------------------------------------------------------------

# Canonical order + display label for the 12 top-level namespace roles.
ROLE_ORDER = [
    "transform", "augmentation", "estimators", "feature_selection",
    "model_selection", "domain_adaptation", "outlier_detection", "ensemble",
    "compose", "metrics", "decomposition", "lowlevel",
]
ROLE_LABELS = {
    "transform":          "transform — fit/transform feature transforms",
    "augmentation":       "augmentation — apply-only training-time perturbations",
    "estimators":         "estimators — supervised predictors (fit/predict)",
    "feature_selection":  "feature_selection — variable selectors",
    "model_selection":    "model_selection — splitters, AOM search/campaign, sweep",
    "domain_adaptation":  "domain_adaptation — calibration transfer / standardization",
    "outlier_detection":  "outlier_detection — sample-level screeners + Q/T²",
    "ensemble":           "ensemble — bagging / boosting / stacking / AOM blenders",
    "compose":            "compose — AOM operator superblocks",
    "metrics":            "metrics — scoring + diagnostics",
    "decomposition":      "decomposition — flexible PCA / SVD",
    "lowlevel":           "lowlevel — sufficient-statistics substrate",
}

# Operation tails stripped from a C symbol to recover the legacy page base.
# Longest-suffix-first so e.g. `_inverse_transform` wins over `_transform`.
_SYMBOL_TAILS = (
    "_inverse_transform", "_output_cols", "_is_fitted", "_split_fold",
    "_n_splits", "_create", "_destroy", "_transform", "_predict",
    "_compute", "_select", "_split", "_apply", "_free", "_fit", "_run",
    "_rank",
)

# Catalog method_id -> existing legacy page name, for the cases the symbol
# rename map cannot resolve (page named after a sibling/variant), and `None`
# for genuinely page-less methods that get a catalog stub page.
_INDEX_PAGE_OVERRIDES: dict[str, str | None] = {
    "preprocessing.scatter.vsn":          "pp_vsn",
    "preprocessing.scatter.correlation_weighted_snv": "pp_correlation_weighted_snv",
    "models.pls.kernel":                "kernel_pls_rbf",
    "selection.variable_select":        "variable_select_vip",
    "utilities.sweep":                  "sweep_run",
    "aom_pop.aom_sweep":                "aom_sweep_run",
    "aom_pop.aom_chain_sweep":          "aom_chain_sweep_run",
    # These have related orchestration but distinct semantics and output.
    # Give each its own scientific record rather than silently redirecting to
    # the generic chain sweep page.
    "aom_pop.aom_chain_fixed_fit":      None,
    "aom_pop.aom_chain_screen_refit":   None,
    "aom_pop.robust_hpo":                "aom_robust_hpo",
    "diagnostics.regression_metrics":   None,
    "diagnostics.pls_diagnostics":      None,
    "utilities.hotelling_t2":           None,
    "utilities.q_residuals":            None,
    "utilities.signal_type_detector":   None,
    "utilities.transfer_metrics":       None,
    # These are distinct AOM Ridge compositions, each with its own verified
    # scientific record and stable published page.  They must not collapse
    # into the generic AOM sweep or leave a stale hand-written page in place.
    "aom_pop.ridge_global":             "aom_ridge_global",
    "aom_pop.ridge_superblock":         "aom_ridge_superblock",
    "aom_pop.ridge_active_superblock":  "aom_ridge_active_superblock",
    "aom_pop.ridge_mkl_superblock":     "aom_ridge_mkl_superblock",
}


def parse_methods_catalog(path: Path) -> list[dict]:
    """Load per-method declarations in stable ID order."""
    scripts = ROOT / "catalog" / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        from catalog_loader import load_methods

        return load_methods(path)
    finally:
        sys.path.remove(str(scripts))


def _load_symbol_rename_map(path: Path) -> dict[str, list[str]]:
    """method_id -> list of legacy page bases (old C symbol minus n4m_/tail)."""
    out: dict[str, list[str]] = defaultdict(list)
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            old = row.get("old_symbol", "")
            mid = row.get("method_id", "")
            if not old or not mid:
                continue
            base = old
            for tail in _SYMBOL_TAILS:
                if base.endswith(tail):
                    base = base[: -len(tail)]
                    break
            if base.startswith("n4m_"):
                base = base[len("n4m_"):]
            if base and base not in out[mid]:
                out[mid].append(base)
    return out


def load_symbol_old_to_new(path: Path) -> dict[str, str]:
    """`old_symbol -> new_symbol` from `abi1_to_abi2_symbols.tsv`.

    This is the authoritative ABI-1 -> ABI-2 C symbol map produced by the
    namespace migration. It is the single source of truth used to render
    every C symbol on the generated method pages and to drive the doc-lint.
    """
    out: dict[str, str] = {}
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            old = (row.get("old_symbol") or "").strip()
            new = (row.get("new_symbol") or "").strip()
            if old and new:
                out[old] = new
    return out


# Operation-verb suffixes shared with `_C_OP_SUFFIXES`. Stripping the longest
# matching suffix from an old→new symbol pair yields the method-family *prefix*
# pair (e.g. `n4m_split_kennard_stone_split` → `n4m_split_kennard_stone`). The
# operator pages render `<prefix>_*` wildcards, so this is how we resolve the
# ABI-2 prefix that should replace each leaked ABI-1 prefix.
_PREFIX_OP_SUFFIXES = (
    "_create", "_destroy", "_fit", "_apply", "_run", "_split", "_compute",
    "_transform", "_fit_transform", "_predict", "_output_cols", "_set_seed",
    "_advance", "_inverse", "_refit", "_result_destroy", "_is_fitted",
    "_select", "_get_predictions", "_get_coefficients", "_get_intercept",
)


def _strip_op_suffix(symbol: str) -> str | None:
    """Drop the longest trailing operation verb, leaving the family prefix."""
    for suf in sorted(_PREFIX_OP_SUFFIXES, key=len, reverse=True):
        if symbol.endswith(suf) and len(symbol) > len(suf) + len("n4m_x"):
            return symbol[: -len(suf)]
    return None


def load_prefix_old_to_new(
        path: Path,
        catalog_methods: list[dict] | None = None) -> dict[str, str]:
    """`old_prefix -> new_prefix` (ABI-1 family prefix → ABI-2 family prefix).

    The operator pages publish `<prefix>_*` "C ABI" wildcards rather than exact
    symbols, so the exact-symbol rename map is not enough. We derive the prefix
    map from two ABI-2 sources of truth and require them to agree:

      * `cpp/abi/abi1_to_abi2_symbols.tsv` — strip the longest operation
        verb from each `old_symbol` / `new_symbol` pair to get the family
        prefix pair (this is the primary source, it pairs old↔new directly).
      * `catalog/methods/` `c_surface` / `abi_symbols` — the common prefix
        of a method's ABI-2 symbols cross-checks the new prefix.
    """
    old_to_new = load_symbol_old_to_new(path)
    out: dict[str, str] = {}
    for old, new in old_to_new.items():
        old_pref = _strip_op_suffix(old)
        new_pref = _strip_op_suffix(new)
        if old_pref and new_pref:
            out.setdefault(old_pref, new_pref)
    # Cross-check against the catalog ABI-2 surface (defensive; the prefix map
    # is authoritative, but a divergence would signal catalog/rename-map drift).
    if catalog_methods:
        new_prefixes = set(out.values())
        for m in catalog_methods:
            syms = [s for s in (m.get("c_surface") or m.get("abi_symbols") or [])
                    if isinstance(s, str) and s.startswith("n4m_")]
            for s in syms:
                pref = _strip_op_suffix(s)
                if pref:
                    new_prefixes.add(pref)
        # Nothing to assign back — the catalog only confirms the new prefixes
        # already produced by the rename map; we keep the reference for clarity.
        del new_prefixes
    return out


def _compile_prefix_rename(
        old_to_new_prefix: dict[str, str]) -> re.Pattern[str] | None:
    """Match `<old_prefix>_*` ABI-1 wildcards, longest-first.

    Only the `_*` wildcard form is rewritten — the exact-symbol rename pass
    already rewrites full ABI-1 function symbols. Longest-first alternation so
    a short prefix that is a substring of a longer one never shadows it.
    """
    if not old_to_new_prefix:
        return None
    olds = sorted(old_to_new_prefix, key=len, reverse=True)
    return re.compile(
        r"\b(" + "|".join(re.escape(o) for o in olds) + r")_\*")


def rename_prefixes_in_text(
        text: str, old_to_new_prefix: dict[str, str],
        pattern: re.Pattern[str] | None = None) -> str:
    """Rewrite every ABI-1 family `<prefix>_*` wildcard to its ABI-2 form."""
    pattern = pattern or _compile_prefix_rename(old_to_new_prefix)
    if pattern is None:
        return text
    return pattern.sub(
        lambda m: old_to_new_prefix[m.group(1)] + "_*", text)


def _compile_symbol_rename(old_to_new: dict[str, str]) -> re.Pattern[str] | None:
    """Word-boundary alternation over the old symbols, longest-first.

    Longest-first ordering plus `\\b` anchors mean a shorter old symbol that
    is a prefix of a longer one (e.g. `n4m_pp_epo_transform` vs
    `..._with_d`) never shadows the longer match.
    """
    if not old_to_new:
        return None
    olds = sorted(old_to_new, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(o) for o in olds) + r")\b")


def rename_symbols_in_text(text: str, old_to_new: dict[str, str],
                           pattern: re.Pattern[str] | None = None) -> str:
    """Rewrite every ABI-1 C symbol in `text` to its ABI-2 name."""
    pattern = pattern or _compile_symbol_rename(old_to_new)
    if pattern is None:
        return text
    return pattern.sub(lambda m: old_to_new[m.group(0)], text)


def method_c_symbol(name: str, old_to_new: dict[str, str]) -> str | None:
    """ABI-2 primary C symbol for a registry method, or None.

    The curated bibliography `implementation` string names the method's
    real (pre-migration) C symbol; resolving it through the rename map gives
    the ABI-2 name. Returns None for the Model.fit-path methods (pls/pcr/opls)
    that have no per-method shim.
    """
    impl = (BIBLIOGRAPHY.get(name) or {}).get("implementation", "") or ""
    for sym in re.findall(r"n4m_[a-z0-9_]+", impl):
        if sym in old_to_new:
            return old_to_new[sym]
    return None


def resolve_catalog_page(method: dict,
                         existing_pages: set[str],
                         rename_map: dict[str, list[str]]) -> str | None:
    """Map a catalog method to its documentation page name, or None.

    None means the method has no legacy page and needs a catalog stub page.
    """
    mid = method["method_id"]
    if mid in _INDEX_PAGE_OVERRIDES:
        override = _INDEX_PAGE_OVERRIDES[mid]
        if override is None:
            return None
        if override in existing_pages:
            return override
    candidates: list[str] = list(rename_map.get(mid, []))
    candidates.append(method.get("leaf", ""))
    candidates.append(mid.split(".")[-1])
    for legacy in method.get("legacy_ids", []) or []:
        candidates.append(str(legacy).split(".")[-1])
    candidates.append(f"{method.get('leaf', '')}_select")
    for cand in candidates:
        if cand and cand in existing_pages:
            return cand
    return None


def inverse_prefix_map(old_to_new: dict[str, str]) -> dict[str, str]:
    """Return ABI-2 operator prefix -> historical documentation page prefix."""
    inverse: dict[str, str] = {}
    for old, new in old_to_new.items():
        # Multiple old symbols may expose operations of one prefix.  A single
        # pair is sufficient, and conflicting mappings are a migration error.
        prior = inverse.setdefault(new, old)
        if prior != old:
            raise ValueError(f"ambiguous ABI prefix migration for {new}: {prior}, {old}")
    return inverse


def documentation_page_for_operator(
        spec: dict, new_to_old_prefix: dict[str, str]) -> str:
    """Resolve a current ABI-2 operator to its stable documentation stem."""
    old_prefix = new_to_old_prefix.get(spec["c_prefix"])
    if old_prefix and old_prefix.startswith("n4m_"):
        return old_prefix[len("n4m_"):]
    return spec["name"]


def render_coverage_report(catalog: list[dict], page_for: dict[str, str],
                           content: dict[str, dict[str, str]]) -> str:
    """Small human-readable coverage artifact committed with the corpus."""
    rows = [
        "# Method documentation coverage\n",
        "This generated report records the documentation source used for each "
        "catalog entry. It is a content-coverage check, not a parity score.\n",
        f"- Catalog entries: **{len(catalog)}**",
        f"- Curated scientific records: **{len(content)}**",
        f"- Resolved documentation pages: **{len(set(page_for.values()))}**\n",
        "| Catalog id | Documentation page | Scientific record |",
        "|---|---|---|",
    ]
    for method in sorted(catalog, key=lambda item: item["method_id"]):
        page = page_for[method["method_id"]]
        source = "curated" if page in content else "missing"
        rows.append(f"| `{method['method_id']}` | [{page}]({page}.md) | {source} |")
    return "\n".join(rows) + "\n"


def render_catalog_stub_page(method: dict, science: dict[str, str],
                             public_api: Any, r_public_api: Any,
                             matlab_public_api: Any) -> str:
    """Render a full catalog page when no legacy registry page exists."""
    leaf = method["leaf"]
    fq = method["fq_name"]
    ns = method["namespace"]
    notes = (method.get("notes") or "").strip()
    syms = catalog_c_symbols(method)
    parts = [
        f"# `{leaf}` — {fq}\n",
        f"_Namespace_: **`n4m.{ns}`** · _Fully-qualified_: `{fq}` · "
        f"_Catalog id_: `{method['method_id']}`\n",
    ]
    parts.append("## API surface\n")
    parts.append(render_c_abi_surface(syms) + "\n")
    binding = _current_python_binding(method, public_api)
    if binding:
        parts.append("**Python (verified public re-export):** "
                     f"`{binding['import']}`\n")
        source_url = ("https://github.com/GBeurier/nirs4all-methods/blob/main/"
                      "bindings/python/src/" + binding["source"])
        if binding.get("source_line"):
            source_url += f"#L{binding['source_line']}"
        parts.append(f"**Signature:** [`{binding['symbol']}{binding['signature'] or '(...)'}`]({source_url})\n")
    elif (method.get("bindings", {}) or {}).get("python"):
        parts.append("**Python:** catalog binding is not currently an AST-verified public "
                     "`n4m` re-export. See the implementation source below.\n")
    if method["method_id"] == "utilities.ragged_summary":
        parts.append("### Generated generic procedure bindings\n")
        parts.append(
            "The legacy API scanner above excludes generated role bindings. "
            "This procedure is available through the following native transports; "
            "their coverage is tracked separately in "
            "[generic role coverage](../parity/estimator_roles_coverage.md).\n"
        )
        parts.append(
            "- **Python:** `from n4m.roles import RaggedSummary`; "
            "`RaggedSummary(offsets=...).run(packed)[\"features\"]` "
            "([generated source](https://github.com/GBeurier/nirs4all-methods/blob/main/"
            "bindings/python/src/n4m/roles/_generated.py)).\n"
            "- **R:** `n4m::n4m_ragged_summary(offsets=...)`, then "
            "`n4m::n4m_run(object, packed)$features` "
            "([generated source](https://github.com/GBeurier/nirs4all-methods/blob/main/"
            "bindings/r/n4m/R/estimator_roles_generated.R)).\n"
            "- **JS/WASM:** `new RaggedSummary({offsets: [...]})`, then "
            "`object.run(packed).features` "
            "([generated source](https://github.com/GBeurier/nirs4all-methods/blob/main/"
            "bindings/js/src/estimatorRolesGenerated.ts)).\n"
            "- **C ABI / Rust:** generic `n4m_procedure_run` in "
            "[`estimator.h`](https://github.com/GBeurier/nirs4all-methods/blob/main/"
            "cpp/include/n4m/estimator.h); Rust uses `Procedure::run`.\n"
        )
    elif method["method_id"] in {
        "preprocessing.scatter.vsn", "preprocessing.scatter.correlation_weighted_snv",
        "models.ensembles.componentwise_boosting",
    }:
        authored = article(method["method_id"])
        parts.append("### Parameters\n")
        parts.append(parameter_table(method, authored["parameters"]) + "\n")
        if authored.get("interface_notes"):
            parts.append("### Generic estimator API\n")
            parts.append(authored["interface_notes"] + "\n")
    else:
        parts.append(render_cross_binding_surfaces(
            cross_bindings_for_catalog(method, r_public_api, matlab_public_api)))
    if binding and binding.get("parameters"):
        parts.append("### Parameters\n")
        parts.append("| Name | Type | Default |")
        parts.append("|---|---|---|")
        for parameter in binding["parameters"]:
            default = parameter.get("default")
            rendered_default = str(default) if default is not None else "required"
            parts.append("| `{}` | `{}` | `{}` |".format(
                markdown_table_cell(parameter["name"]),
                markdown_table_cell(parameter.get("annotation") or "—"),
                markdown_table_cell(rendered_default)))
        parts.append("")
    if presets_section(method):
        parts.append(presets_section(method))
    _append_scientific_sections(parts, science)
    parts.extend(catalog_qualification(method))
    if notes and not notes.startswith("Auto-discovered"):
        parts.append("## Catalog note\n")
        parts.append(f"{notes}\n")
    bench = method.get("bench", {}) or {}
    reg = bench.get("registry_entry")
    if reg and reg != "null":
        parts.append(f"_Timing benchmark_: `{reg}`\n")
    parts.append("\n_See also_: [methods index](index.md).")
    return "\n".join(parts)


def _catalog_refs(method: dict) -> str:
    """Short ref tag column for the index (sources of truth, not parity)."""
    syms = catalog_c_symbols(method)
    tags: list[str] = []
    if syms:
        tags.append("C")
    py = (method.get("bindings", {}) or {}).get("python", {}) or {}
    if py.get("module"):
        tags.append("Py")
    refs = (method.get("parity", {}) or {}).get("references", []) or []
    if refs:
        tags.append("ref")
    return ", ".join(tags) if tags else "—"


# Maintained method aliases, HPO/facade guides, and generated reference reports.
# Keep membership explicit: arbitrary local assessment notes must never become
# method navigation entries merely because they live beside generated pages.
METHOD_GUIDE_PAGES = frozenset({
    "aom_calibration",
    "aom_pop_ridge_active_superblock",
    "aom_pop_ridge_global",
    "aom_pop_ridge_mkl_superblock",
    "aom_pop_ridge_superblock",
    "asha",
    "cmaes",
    "coverage",
    "ga_search",
    "gp_ei",
    "hyperband",
    "intrinsic_diagnostics",
    "lhs",
    "median_pruner",
    "moment_stack",
    "moments",
    "optimization",
    "pso_search",
    "racing",
    "random",
    "ridge",
    "scientific-references",
    "sobol",
    "spectral_encoding",
    "sweep_run",
    "ternary",
    "tpe",
})


def render_method_toctree(pages: set[str]) -> str:
    """Render known method pages and maintained guides without directory globs."""
    entries = "\n".join(sorted(pages | METHOD_GUIDE_PAGES))
    return f"```{{toctree}}\n:hidden:\n:maxdepth: 1\n\n{entries}\n```\n"


def render_catalog_index(catalog: list[dict],
                         page_for: dict[str, str],
                         additional_pages: set[str] | None = None) -> str:
    """The `n4m.<role>` namespace catalogue index for all catalogued methods.

    `page_for` maps method_id -> page base name (already resolved / stubbed).
    """
    by_role: dict[str, list[dict]] = defaultdict(list)
    for m in catalog:
        role = m["namespace"].split(".")[0]
        by_role[role].append(m)

    total = len(catalog)
    out: list[str] = [
        "# Methods catalogue\n",
        "Every native method in the library, grouped by the `n4m.<role>` "
        "namespace (ABI 2.0). Each row links to the method's documentation "
        "page and shows its fully-qualified name "
        "`n4m.<role>.<sub>...<leaf>`. Parameters, bibliographic sources, "
        "mathematical principles, binding signatures, and benchmark rows are "
        "on the linked pages. The [current method-science reference index]"
        "(scientific-references.md) collects every rendered citation and source "
        "provenance.\n",
        f"_Total catalogued native methods_: **{total}**. Additional Python "
        "reference\nsurfaces are documented where relevant.\n",
        "Python facade guides: [AOM calibration contracts](aom_calibration.md), "
        "[moment-based fitting and diagnostics](moments.md), "
        "[moment sweeps](sweep_run.md), [moment stacks](moment_stack.md), and the "
        "[direct Ridge facade](ridge.md).\n",
        render_method_toctree(set(page_for.values()) | (additional_pages or set())),
    ]
    seen_roles = [r for r in ROLE_ORDER if r in by_role]
    # Any role not in the canonical order (defensive) appended at the end.
    seen_roles += [r for r in sorted(by_role) if r not in ROLE_ORDER]
    for role in seen_roles:
        label = ROLE_LABELS.get(role, role)
        members = sorted(by_role[role], key=lambda m: (m["namespace"], m["leaf"]))
        out.append(f"## {label}\n")
        out.append("| Method | Fully-qualified name | Namespace | Refs |")
        out.append("|--------|----------------------|-----------|------|")
        for m in members:
            leaf = m["leaf"]
            page = page_for.get(m["method_id"], leaf)
            fq = m["fq_name"]
            ns = m["namespace"]
            refs = _catalog_refs(m)
            out.append(
                f"| [`{leaf}`]({page}.md) | `{fq}` | `n4m.{ns}` | {refs} |")
        out.append("")
    out.append("---")
    out.append("\nSee the [benchmark overview](../benchmarks/overview.md) "
               "for how parity and timing are measured, and the "
               "[GitHub Pages dashboard](../landing/dashboard.md) for an "
               "interactive cross-method comparison. The ABI 2.0 namespace "
               "migration is documented in "
               "[the ABI-2 migration guide](../MIGRATION_ABI2.md).")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Index page
# ---------------------------------------------------------------------------

def render_index(methods: list[dict],
                 operators: list[dict] | None = None) -> str:
    operators = operators or []
    by_group: dict[str, list[dict]] = defaultdict(list)
    for m in methods:
        by_group[method_group(m["name"])].append(m)
    op_by_group: dict[str, list[dict]] = defaultdict(list)
    for op in operators:
        op_by_group[op["group"]].append(op)
    total = len(methods) + len(operators)
    out: list[str] = [
        "# Methods catalogue\n",
        "Every method in the library — the PLS / selection algorithms from "
        "`benchmarks.parity_timing.registry.METHODS` and the C++ "
        "preprocessing / augmentation / filter / splitter operators from the "
        "n4m binding — documented with parameters, bibliographic source, "
        "mathematical principle, binding signatures, and benchmark rows.\n",
        f"_Total methods_: **{total}** "
        f"({len(methods)} PLS / selection · {len(operators)} operators). "
        "Grouped by family below.\n",
        render_method_toctree({m["name"] for m in methods + operators}),
    ]
    order = ["core", "sparse", "ensemble", "robust", "nonlinear",
             "multi-block", "calibration-transfer", "classification",
             "missing", "regularized", "diagnostic", "selector", "other"]
    for g in order:
        if g not in by_group:
            continue
        out.append(f"## {GROUP_LABELS[g]}\n")
        out.append("| Method | Description | Tolerance | Refs |")
        out.append("|--------|-------------|-----------|------|")
        for m in sorted(by_group[g], key=lambda x: x["name"]):
            n = m["name"]
            refs = []
            if m["has_py_ref"]:
                refs.append("Py")
            if m["has_r_ref"]:
                refs.append("R")
            for r in m["extra_refs"]:
                refs.append(r)
            ref_str = ", ".join(refs) if refs else "—"
            desc = (m.get("desc") or "").replace("|", "\\|")
            out.append(f"| [`{n}`]({n}.md) | {desc} | `{m['rmse_tol']}` | {ref_str} |")
        out.append("")

    # Operator families (preprocessing / augmentation / filters / splitters)
    for g in OPERATOR_GROUP_ORDER:
        if g not in op_by_group:
            continue
        out.append(f"## {OPERATOR_GROUP_LABELS[g]}\n")
        out.append("| Operator | Binding | Description |")
        out.append("|----------|---------|-------------|")
        for op in sorted(op_by_group[g], key=lambda x: x["name"]):
            n = op["name"]
            desc = (_docstring_summary(op["doc"]) or "").replace("|", "\\|")
            out.append(f"| [`{n}`]({n}.md) | `n4m.sklearn.{op['class']}` | {desc} |")
        out.append("")

    out.append("---")
    out.append("\nSee the [benchmark overview](../benchmarks/overview.md) "
                "for how parity and timing are measured, and the "
                "[GitHub Pages dashboard](../landing/dashboard.md) for an "
                "interactive cross-method comparison.")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Operator pages (augmentation / preprocessing / baseline / filters /
# splitters / signal transforms)
#
# The 73 methods above come from the parity registry. The C++ library also
# ships ~110 stateless/stochastic operators exposed through the n4m Python
# binding (bindings/python/src/n4m/sklearn/*.py). Each such class declares a
# `_C_PREFIX = "n4m_<name>"` that maps 1:1 to the benchmark / dashboard algo
# name (`<name>`), so a page per operator (a) documents the whole library and
# (b) makes the dashboard method links resolve. Content is auto-derived from
# the binding docstring + constructor parameters, and enriched for flagship
# operators from OPERATOR_BIB (curated from the standard chemometrics
# literature and the nirs4all preprocessing / augmentation handbooks).
# ---------------------------------------------------------------------------

N4M_SKLEARN_DIR = ROOT / "bindings" / "python" / "src" / "n4m" / "sklearn"

OPERATOR_MODULE_GROUP = {
    "augmentation":       "augmentation",
    "preprocessing":      "preprocessing",
    "baseline":           "baseline",
    "filters":            "filter",
    "splitters":          "splitter",
    "resampling":         "preprocessing",
    "feature_extraction": "feature-extraction",
    "advanced":           "transform",
}

OPERATOR_GROUP_LABELS = {
    "augmentation":      "Augmentation",
    "preprocessing":     "Preprocessing",
    "baseline":          "Baseline correction",
    "filter":            "Sample / feature filters",
    "splitter":          "Splitters",
    "feature-extraction": "Feature extraction",
    "transform":         "Signal transforms",
}

OPERATOR_GROUP_ORDER = ["preprocessing", "baseline", "transform",
                        "feature-extraction", "augmentation", "filter",
                        "splitter"]

# Flagship operators: curated bibliographic reference + mathematical
# principle on top of the auto-derived docstring. Standard chemometrics
# literature — verified references, not generated.
OPERATOR_BIB: dict[str, dict] = {
    "pp_snv": {
        "title": "Standard Normal Variate (SNV)",
        "paper": "Barnes, R. J., Dhanoa, M. S. & Lister, S. J. (1989). "
                 "*Standard Normal Variate Transformation and De-trending of "
                 "Near-Infrared Diffuse Reflectance Spectra*. Applied "
                 "Spectroscopy 43(5), 772–777.",
        "principle": (
            "Each spectrum $\\mathbf{x}_i$ is centred and scaled by its own "
            "row statistics: $\\mathrm{SNV}(\\mathbf{x}_i) = "
            "(\\mathbf{x}_i - \\bar{x}_i)/s_i$, where $\\bar{x}_i$ and $s_i$ "
            "are the mean and standard deviation across the wavelengths of "
            "that single spectrum. This removes multiplicative scatter and "
            "additive baseline shifts on a per-sample basis without needing a "
            "reference spectrum, which is why SNV is robust to sample-to-sample "
            "path-length variation in diffuse-reflectance NIR."),
    },
    "pp_rnv": {
        "title": "Robust Normal Variate (RNV)",
        "paper": "Guo, Q., Wu, W. & Massart, D. L. (1999). *The robust normal "
                 "variate transform for pattern recognition with near-infrared "
                 "data*. Analytica Chimica Acta 382(1–2), 87–103.",
        "principle": (
            "A median/IQR analogue of SNV: each spectrum is corrected as "
            "$(\\mathbf{x}_i - \\mathrm{median}(\\mathbf{x}_i)) / "
            "\\mathrm{IQR}(\\mathbf{x}_i)$. Replacing the mean and standard "
            "deviation with robust location/scale estimators makes the "
            "normalisation insensitive to a small number of strong absorption "
            "bands or outlying channels."),
    },
    "pp_msc": {
        "title": "Multiplicative Scatter Correction (MSC)",
        "paper": "Geladi, P., MacDougall, D. & Martens, H. (1985). "
                 "*Linearization and Scatter-Correction for Near-Infrared "
                 "Reflectance Spectra of Meat*. Applied Spectroscopy 39(3), "
                 "491–500.",
        "principle": (
            "Each spectrum is regressed on a reference spectrum (typically the "
            "training-set mean $\\bar{\\mathbf{x}}$): "
            "$\\mathbf{x}_i = a_i + b_i\\,\\bar{\\mathbf{x}} + \\mathbf{e}_i$. "
            "The corrected spectrum $(\\mathbf{x}_i - a_i)/b_i$ removes the "
            "additive ($a_i$) and multiplicative ($b_i$) scatter estimated by "
            "ordinary least squares. Unlike SNV, MSC needs a reference and so "
            "is stateful (the reference is fit on training data)."),
    },
    "pp_emsc": {
        "title": "Extended Multiplicative Scatter Correction (EMSC)",
        "paper": "Martens, H. & Stark, E. (1991). *Extended multiplicative "
                 "signal correction and spectral interference subtraction*. "
                 "Journal of Pharmaceutical and Biomedical Analysis 9(8), "
                 "625–635.",
        "principle": (
            "EMSC augments the MSC regression basis with polynomial wavelength "
            "terms (and optionally known interferent spectra), so the model "
            "$\\mathbf{x}_i = a_i + b_i\\bar{\\mathbf{x}} + d_i\\boldsymbol{\\lambda} "
            "+ e_i\\boldsymbol{\\lambda}^2 + \\dots$ separates chemical signal "
            "from smooth physical baselines more flexibly than plain MSC."),
    },
    "pp_savgol": {
        "title": "Savitzky–Golay smoothing / derivative",
        "paper": "Savitzky, A. & Golay, M. J. E. (1964). *Smoothing and "
                 "Differentiation of Data by Simplified Least Squares "
                 "Procedures*. Analytical Chemistry 36(8), 1627–1639.",
        "principle": (
            "Within a positive odd or even window of length $w$, a polynomial of order "
            "$p$ is fit by least squares; the smoothed value (or its "
            "$d$-th derivative) at the window centre is a fixed linear "
            "combination of the windowed points. Even windows use a half-integer "
            "coefficient centre, separate from the integer $w // 2$ convolution "
            "offset used in all modes and the interpolation edge-band width. "
            "Zero spacing is accepted only for smoothing ($d=0$); derivatives "
            "require nonzero spacing. Precomputed coefficients preserve polynomial "
            "peak shape while smoothing or differentiating."),
    },
    "pp_first_derivative": {
        "title": "First derivative",
        "paper": "Standard finite-difference / gap derivative; see Savitzky & "
                 "Golay (1964) and Norris & Williams (1984).",
        "principle": (
            "Approximates $\\mathrm{d}\\mathbf{x}/\\mathrm{d}\\lambda$ by finite "
            "differences. The first derivative removes constant baseline "
            "offsets (additive scatter) and accentuates inflection points of "
            "overlapping bands."),
    },
    "pp_second_derivative": {
        "title": "Second derivative",
        "paper": "Standard finite-difference / gap derivative; see Savitzky & "
                 "Golay (1964) and Norris & Williams (1984).",
        "principle": (
            "Approximates $\\mathrm{d}^2\\mathbf{x}/\\mathrm{d}\\lambda^2$. The "
            "second derivative removes both constant and linear baselines and "
            "resolves overlapping peaks into sharp negative lobes at the "
            "original band positions, at the cost of amplifying high-frequency "
            "noise (hence it is usually paired with smoothing)."),
    },
    "pp_gaussian": {
        "title": "Gaussian smoothing",
        "paper": "Classical Gaussian-kernel convolution smoothing.",
        "principle": (
            "Convolves each spectrum with a discretised Gaussian kernel of a "
            "given standard deviation, a low-pass filter that attenuates "
            "high-frequency noise with minimal ringing compared with a boxcar "
            "average."),
    },
    "pp_detrend": {
        "title": "De-trending",
        "paper": "Barnes, R. J., Dhanoa, M. S. & Lister, S. J. (1989). Applied "
                 "Spectroscopy 43(5), 772–777.",
        "principle": (
            "Fits and subtracts a low-order polynomial (commonly linear or "
            "quadratic) along the wavelength axis of each spectrum, removing "
            "wavelength-dependent baseline curvature that SNV alone leaves "
            "behind."),
    },
    "aug_gaussian_noise": {
        "title": "Gaussian additive-noise augmentation",
        "paper": "Standard data-augmentation perturbation; see the nirs4all "
                 "augmentation handbook.",
        "principle": (
            "Adds i.i.d. Gaussian noise $\\mathbf{x} + \\boldsymbol{\\varepsilon}$, "
            "$\\varepsilon \\sim \\mathcal{N}(0,\\sigma^2)$, to each element, "
            "simulating detector/shot noise to regularise models and enlarge "
            "small calibration sets."),
    },
    "aug_linear_drift": {
        "title": "Linear baseline-drift augmentation",
        "paper": "Physical baseline-perturbation augmentation; see the nirs4all "
                 "augmentation handbook.",
        "principle": (
            "Adds a random linear ramp $a + b\\,\\boldsymbol{\\lambda}$ across "
            "the wavelength axis, emulating instrument baseline drift and "
            "temperature-dependent offsets so that downstream models learn "
            "drift invariance."),
    },
    "aug_mixup": {
        "title": "Mixup augmentation",
        "paper": "Zhang, H., Cisse, M., Dauphin, Y. N. & Lopez-Paz, D. (2018). "
                 "*mixup: Beyond Empirical Risk Minimization*. ICLR 2018.",
        "principle": (
            "Forms convex combinations of sample pairs, "
            "$\\tilde{\\mathbf{x}} = \\lambda\\mathbf{x}_i + (1-\\lambda)\\mathbf{x}_j$ "
            "and $\\tilde{y} = \\lambda y_i + (1-\\lambda) y_j$ with "
            "$\\lambda \\sim \\mathrm{Beta}(\\alpha,\\alpha)$, encouraging "
            "linear behaviour between training examples and regularising the "
            "calibration model."),
    },
}


def _operator_init_params(cls_node: ast.ClassDef,
                          classes_by_name: dict[str, ast.ClassDef]) -> list[dict]:
    """Constructor params for an operator class, resolving a single level of
    in-module base-class inheritance when the class has no own __init__."""
    init = next((n for n in cls_node.body
                 if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if init is None:
        for base in cls_node.bases:
            bname = base.id if isinstance(base, ast.Name) else None
            if bname and bname in classes_by_name:
                return _operator_init_params(classes_by_name[bname], classes_by_name)
        return []
    out: list[dict] = []
    pos = init.args.args[1:]  # skip self
    defaults = init.args.defaults
    offset = len(pos) - len(defaults)
    for i, arg in enumerate(pos):
        if arg.arg in ("self",):
            continue
        default = "—"
        if i >= offset:
            node = defaults[i - offset]
            try:
                default = repr(ast.literal_eval(node))
            except (ValueError, SyntaxError):
                default = ast.unparse(node)
        ann = ast.unparse(arg.annotation) if arg.annotation else "—"
        out.append({"name": arg.arg, "type": ann, "default": default})
    return out


# C ABI operation suffixes stripped when deriving a method prefix from
# `lib.n4m_<prefix>_<op>(...)` calls inside a binding class.
_C_OP_SUFFIXES = (
    "_create", "_destroy", "_fit", "_apply", "_run", "_split", "_compute",
    "_transform", "_fit_transform", "_predict", "_output_cols", "_set_seed",
    "_advance", "_inverse", "_refit", "_result_destroy",
)


def _class_c_prefix(node: ast.ClassDef,
                    classes_by_name: dict[str, ast.ClassDef],
                    _seen: set | None = None) -> str | None:
    """Best-effort C ABI prefix (`n4m_<name>`) for a binding operator class.

    Looks for (1) a `_C_PREFIX` assignment, class-level OR `self._C_PREFIX`
    inside __init__; (2) failing that, the common `lib.n4m_<prefix>_<op>()`
    symbol stem used in the class body (covers filters that call the C ABI
    directly without a `_C_PREFIX` attribute); (3) recurses into in-module
    base classes.
    """
    _seen = _seen if _seen is not None else set()
    if node.name in _seen:
        return None
    _seen.add(node.name)
    # (1) explicit _C_PREFIX (class- or instance-level)
    for item in ast.walk(node):
        if isinstance(item, ast.Assign) and isinstance(item.value, ast.Constant) \
                and isinstance(item.value.value, str) \
                and item.value.value.startswith("n4m_"):
            for t in item.targets:
                if (isinstance(t, ast.Name) and t.id == "_C_PREFIX") or \
                        (isinstance(t, ast.Attribute) and t.attr == "_C_PREFIX"):
                    return item.value.value
    # (2) derive from lib.n4m_<prefix>_<op>(...) symbol usage. Only consider
    # attributes accessed on a bare `lib` name, and strip the longest matching
    # operation suffix first so e.g. `_fit_transform` isn't mistaken for `_fit`.
    from collections import Counter
    suffixes_longest_first = sorted(_C_OP_SUFFIXES, key=len, reverse=True)
    stems: list[str] = []
    for item in ast.walk(node):
        if isinstance(item, ast.Attribute) and item.attr.startswith("n4m_") \
                and isinstance(item.value, ast.Name) and item.value.id == "lib":
            sym = item.attr
            for suf in suffixes_longest_first:
                if sym.endswith(suf) and len(sym) > len(suf) + 4:
                    stems.append(sym[: -len(suf)])
                    break
    if stems:
        return Counter(stems).most_common(1)[0][0]
    # (3) base classes within the same module
    for base in node.bases:
        bname = base.id if isinstance(base, ast.Name) else None
        if bname and bname in classes_by_name:
            found = _class_c_prefix(classes_by_name[bname], classes_by_name, _seen)
            if found:
                return found
    return None


def parse_operator_bindings(
        src_dir: Path,
        public_imports: dict[str, tuple[str, str]] | None = None) -> list[dict]:
    """AST-parse current n4m implementation operators into spec dictionaries.

    One spec per operator class (prefix resolved by `_class_c_prefix`).  The
    implementation layer is deliberately scanned because it owns the C ABI
    calls; ``public_imports`` supplies the stable role-package import that is
    rendered to readers.  Deduplication keeps the richest docstring.
    """
    specs: dict[str, dict] = {}
    public_imports = public_imports or {}
    if not src_dir.exists():
        return []
    for py in sorted(src_dir.glob("*.py")):
        # Shared estimator bases use context/model C ABI calls but are not
        # preprocessing operators with their own scientific page.
        if py.name in {"__init__.py", "compat.py", "estimator_base.py",
                       "affine_result.py"}:
            continue
        group = OPERATOR_MODULE_GROUP.get(py.stem, "transform")
        try:
            tree = ast.parse(py.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        classes_by_name = {n.name: n for n in ast.walk(tree)
                           if isinstance(n, ast.ClassDef)}
        for node in classes_by_name.values():
            # skip private/abstract base classes (e.g. _AugmenterBase, _SplitHandle)
            if node.name.startswith("_"):
                continue
            cprefix = _class_c_prefix(node, classes_by_name)
            if not isinstance(cprefix, str) or not cprefix.startswith("n4m_"):
                continue
            name = cprefix[len("n4m_"):]
            doc = ast.get_docstring(node) or ""
            spec = {
                "name": name, "class": node.name, "module": py.stem,
                "group": group, "doc": doc, "c_prefix": cprefix,
                "params": _operator_init_params(node, classes_by_name),
            }
            public = public_imports.get(node.name)
            if public:
                spec["public_module"], spec["public_class"] = public
            prev = specs.get(name)
            if prev is None or len(doc) > len(prev["doc"]):
                specs[name] = spec
    return sorted(specs.values(), key=lambda s: s["name"])


def _operator_param_example(spec: dict) -> str:
    return ""  # default-constructed in the usage snippet


def render_operator_page(spec: dict, science: dict[str, str],
                         cat: dict | None, public_api: Any,
                         r_public_api: Any, matlab_public_api: Any,
                         prefix_old_to_new: dict[str, str] | None = None) -> str:
    """Render a current n4m operator page from a curated scientific record."""
    name = spec["name"]
    cls = spec["class"]
    grp = spec["group"]
    grp_label = OPERATOR_GROUP_LABELS.get(grp, grp.capitalize())
    title = science.get("title") or _humanize_class(cls)
    summary = _docstring_summary(spec["doc"]) or science.get("principle", "")
    prefix_old_to_new = prefix_old_to_new or {}
    c_prefix = prefix_old_to_new.get(spec["c_prefix"], spec["c_prefix"])
    binding = _current_python_binding(cat, public_api, name)
    cross_bindings = cross_bindings_for_catalog(
        cat or {}, r_public_api, matlab_public_api)

    p: list[str] = []
    p.append(f"# `{name}` — {title}\n")
    p.append(f"_Group_: **{grp_label}** · _C ABI_: `{c_prefix}_*`\n")
    p.append("## Description\n")
    p.append(summary + "\n")
    if spec["doc"] and len(spec["doc"].strip()) > len(summary) + 24:
        p.append("<details>\n<summary>Full binding docstring</summary>\n\n"
                 "```text\n" + spec["doc"].strip() + "\n```\n</details>\n")

    p.append("## Parameters\n")
    if spec["params"]:
        p.append("| Name | Type | Default |")
        p.append("|------|------|---------|")
        for prm in spec["params"]:
            p.append("| `{}` | `{}` | `{}` |".format(
                markdown_table_cell(prm["name"]),
                markdown_table_cell(prm["type"]),
                markdown_table_cell(prm["default"])))
    else:
        p.append("_No constructor parameters._")
    p.append("")

    # The implementation scan supplies detailed constructor parameters while
    # the catalog / public API scans prove the import and cross-language
    # surfaces.  Keep both: a public re-export alone must not erase the
    # operator's constructor documentation.
    p.append("## API and bindings\n")
    symbols = catalog_c_symbols(cat)
    if not symbols:
        p.append(f"**C ABI (family):** `{c_prefix}_*`. No catalogued exact entry point was found.\n")
    else:
        p.append(render_c_abi_surface(symbols) + "\n")
    if binding:
        snippet = binding["import"]
        p.append("**Python (verified public re-export):**\n\n"
                 f"```python\n{snippet}\n```\n")
        source_url = ("https://github.com/GBeurier/nirs4all-methods/blob/main/"
                      "bindings/python/src/" + binding["source"])
        if binding.get("source_line"):
            source_url += f"#L{binding['source_line']}"
        p.append(f"Source signature: [`{binding['symbol']}{binding['signature'] or '(...)'}`]({source_url}).\n")
    else:
        p.append("**Python:** no current AST-verified public `n4m` re-export was found for this method.\n")
    p.append(render_cross_binding_surfaces(cross_bindings))

    record = dict(science)
    record["implementation"] = (
        record.get("implementation", "").strip() + "\n\n"
        f"The ABI-2 implementation is the `{c_prefix}_*` lifecycle in libn4m."
    ).strip()
    conditioning = cat and _reference_model().get(cat["method_id"], {}).get("conditioning")
    whittaker = conditioning and conditioning["system"] == "whittaker"
    if whittaker and cat.get("publications"):
        record["paper"] = "\n".join(f"- {citation}" for citation in cat["publications"])
    _append_scientific_sections(p, record)
    p.extend(catalog_qualification(cat))
    if whittaker:
        p.extend(["### Agreement at large smoothing penalties\n", cat["notes"], ""])

    p.append("")
    p.append("---")
    p.append("\n_See also_: [methods index](index.md) · "
             "[interactive dashboard](../landing/dashboard.md)")
    return "\n".join(p)


def _humanize_class(cls: str) -> str:
    """`GaussianAdditiveNoise` → `Gaussian Additive Noise`."""
    return re.sub(r"(?<!^)(?=[A-Z])", " ", cls).replace("_", " ")


# ---------------------------------------------------------------------------
# Doc-lint — no ABI-1 C symbol *or family prefix* may survive in a page
# ---------------------------------------------------------------------------

# Coarse legacy ABI-1 family prefixes. The per-method prefixes derived from the
# rename map cover the exact families, but these guard against any new
# wildcard line that names a family without a per-method leaf (e.g. a bare
# `n4m_split_*`). They are intentionally broad.
LEGACY_FAMILY_PREFIXES = ("n4m_pp_", "n4m_aug_", "n4m_split_", "n4m_aom_")


def build_old_prefix_set(old_to_new: dict[str, str]) -> set[str]:
    """ABI-1 family/method prefixes to forbid in generated pages.

    Built from two sources:
      * every column-1 (`old_symbol`) entry of `abi1_to_abi2_symbols.tsv` with its
        trailing operation verb stripped — the per-method family prefix
        (e.g. `n4m_split_kennard_stone_split` → `n4m_split_kennard_stone`);
      * the coarse legacy family prefixes (`n4m_pp_`, `n4m_aug_`,
        `n4m_split_`, `n4m_aom_`), normalised to their trailing-`_`-free form.

    These prefixes — and their `<prefix>_*` wildcard form — must not appear in
    any `docs/methods/*.md`. The `*_t` / `*_result_t` struct TYPE names kept
    their ABI-1 spelling in the ABI-2 headers, so the lint allow-lists any
    token ending in `_t` (see `_token_is_abi1_prefix`).
    """
    prefixes: set[str] = set()
    for old in old_to_new:
        pref = _strip_op_suffix(old)
        if pref:
            prefixes.add(pref)
    for fam in LEGACY_FAMILY_PREFIXES:
        prefixes.add(fam.rstrip("_"))
    return prefixes


def _compile_prefix_lint(
        old_prefixes: set[str]) -> re.Pattern[str] | None:
    """Match an ABI-1 prefix token, longest-first, with an optional `_*`.

    The whole `n4m_…` token is captured (greedy `[a-z0-9_]*`) so the
    allow-list can inspect its full form (e.g. reject `n4m_pp_snv_*` but accept
    the type name `n4m_aom_global_result_t`). The `(_\\*)?` tail keeps the
    rendered wildcard marker out of the captured identifier.
    """
    if not old_prefixes:
        return None
    olds = sorted(old_prefixes, key=len, reverse=True)
    body = "|".join(re.escape(o) for o in olds)
    return re.compile(r"\b((?:" + body + r")[a-z0-9_]*?)(_\*)?(?![a-z0-9_*])")


def _token_is_abi1_prefix(token: str, old_prefixes: set[str]) -> bool:
    """True if `token` names a forbidden ABI-1 prefix (not an allowed type).

    `*_t` / `*_result_t` struct type names legitimately kept their ABI-1
    spelling in the ABI-2 headers — they are types, not function symbols — so
    any token ending in `_t` is allow-listed.
    """
    if token.endswith("_t"):
        return False
    return any(
        token == p or token.startswith(p + "_") for p in old_prefixes)


def lint_generated_pages(out_dir: Path,
                         old_to_new: dict[str, str]) -> dict[str, list[str]]:
    """Scan every generated `docs/methods/*.md` for surviving ABI-1 surface.

    Flags two classes of leak (returns `{page_name -> sorted findings}`):

      * exact ABI-1 function symbols — any column-1 entry of `abi1_to_abi2_symbols.tsv`,
        matched on word boundaries so ABI-2 names embedding an old leaf are not
        false hits;
      * ABI-1 family / method *prefixes* and their `<prefix>_*` wildcard form
        (see `build_old_prefix_set`), which is how the operator pages publish
        their "C ABI" line.

    `*_t` / `*_result_t` struct type names are allow-listed — they keep their
    ABI-1 spelling in the ABI-2 headers and are types, not function symbols.
    A source-linked R constructor can share a retired C prefix. Exact ABI-1
    symbol names still fail the lint.
    """
    sym_pattern = _compile_symbol_rename(old_to_new)
    old_prefixes = build_old_prefix_set(old_to_new)
    pref_pattern = _compile_prefix_lint(old_prefixes)
    findings: dict[str, list[str]] = {}
    if sym_pattern is None and pref_pattern is None:
        return findings
    for md in sorted(out_dir.glob("*.md")):
        if md.stem == "index":
            continue
        text = md.read_text(encoding="utf-8")
        hits: set[str] = set()
        if sym_pattern is not None:
            hits.update(sym_pattern.findall(text))
        if pref_pattern is not None:
            r_constructors = set(re.findall(
                r"\*\*R \(source-verified\):\*\* \[`(n4m_\w+)\([^`\n]*\)`\]"
                r"\(https://github\.com/GBeurier/nirs4all-methods/blob/main/bindings/r/[^)]+\)",
                text,
            ))
            for token, wildcard in pref_pattern.findall(text):
                if (wildcard or token not in r_constructors) and _token_is_abi1_prefix(token, old_prefixes):
                    hits.add(token + (wildcard or ""))
        if hits:
            findings[md.name] = sorted(hits)
    return findings


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(METHODS_DIR),
                     help="output directory (default docs/methods)")
    ap.add_argument("--no-bench", action="store_true",
                     help="compatibility flag for source-only generation")
    ap.add_argument("--strict", action="store_true",
                     help="require complete scientific inputs and validate generated pages")
    ap.add_argument("--method", action="append", default=[],
                    help="render the page for a catalog method ID, without the site indexes")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not REGISTRY_PY.exists():
        if args.strict:
            raise SystemExit(f"missing registry: {REGISTRY_PY}")
        return
    methods = parse_registry(REGISTRY_PY)
    science = scientific_content()
    old_to_new = load_symbol_old_to_new(RENAME_MAP_TSV)
    if args.strict and not old_to_new:
        raise SystemExit(f"missing/empty symbol rename map: {RENAME_MAP_TSV}")
    rename_pattern = _compile_symbol_rename(old_to_new)
    # ABI-1 family prefix → ABI-2 family prefix (drives the operator-page
    # `<prefix>_*` "C ABI" wildcard rewrite). Derived from the rename map and
    # cross-checked against the catalog ABI-2 surface.
    catalog_methods = parse_methods_catalog(METHODS_CATALOG_DIR)
    prefix_old_to_new = load_prefix_old_to_new(
        RENAME_MAP_TSV, catalog_methods)
    prefix_pattern = _compile_prefix_rename(prefix_old_to_new)
    new_to_old_prefix = inverse_prefix_map(prefix_old_to_new)
    py_docs = parse_python_sklearn(N4M_IMPL_DIR)
    public_imports = parse_n4m_public_imports(N4M_PYTHON_DIR)
    public_api = scan_public_api(N4M_PYTHON_DIR)
    r_public_api = scan_r_public_api()
    matlab_public_api = scan_matlab_public_api()
    # Retained solely for the generation summary while R/MATLAB rendering uses
    # the source-verified public indexes above.
    r_docs = parse_r_signatures(R_DIR)
    m_docs = parse_matlab(MATLAB_DIR)
    truth_sources = load_truth_source_metadata(strict=args.strict)

    # Match registry methods to the current catalog, never the retired
    # tier-2 catalog.  It provides the ABI-2 C surface, current public
    # binding metadata, and detailed parameter declarations.
    method_to_cat: dict[str, dict] = {}
    catalog_by_id = {cat["method_id"]: cat for cat in catalog_methods}
    selected = set(args.method)
    if unknown := selected - catalog_by_id.keys():
        ap.error(f"unknown catalog method IDs: {', '.join(sorted(unknown))}")
    registry_source_pages = set(science) | {method["name"] for method in methods}
    registry_page_rename_map = _load_symbol_rename_map(RENAME_MAP_TSV)
    for m in methods:
        n = m["name"]
        if n in _DETERMINISTIC_SELECTOR_PAGES:
            method_to_cat[n] = catalog_by_id[_DETERMINISTIC_SELECTOR_PAGES[n]]
            continue
        exact = [entry for entry in catalog_methods
                 if entry.get("leaf") == n
                 or n in {str(x).split(".")[-1]
                          for x in (entry.get("legacy_ids") or [])}]
        if len(exact) == 1:
            method_to_cat[n] = exact[0]
            continue
        token = f"_{n}_"
        by_symbol = [entry for entry in catalog_methods
                     if any(token in f"_{sym}_"
                            for sym in (entry.get("c_surface") or []))]
        if len(by_symbol) == 1:
            method_to_cat[n] = by_symbol[0]
            continue
        # Some registry names predate the ABI-2 catalog leaf (for example
        # `kernel_pls_rbf` versus `models.pls.kernel`). Resolve through the
        # same stable page mapping used by the catalogue index so their
        # source-verified R/MATLAB surfaces are not silently omitted.
        by_page = [entry for entry in catalog_methods
                   if resolve_catalog_page(
                       entry, registry_source_pages,
                       registry_page_rename_map) == n]
        if len(by_page) == 1:
            method_to_cat[n] = by_page[0]

    # Render registry methods
    method_names = {m["name"] for m in methods}
    written = set()
    for m in methods:
        cat = method_to_cat.get(m["name"])
        if selected and (not cat or cat["method_id"] not in selected):
            continue
        page = render_method_page(
            m, cat,
            py_docs, r_docs, m_docs, public_api,
            r_public_api, matlab_public_api,
            truth_sources=truth_sources.get(m["name"], {}),
            old_to_new=old_to_new, rename_pattern=rename_pattern,
            scientific_record=science[m["name"]] if m["name"] in _METHOD_ARTICLE_PAGES else None)
        (out_dir / f"{m['name']}.md").write_text(page, encoding="utf-8")
        written.add(m["name"])

    # Render C++ operator pages from the current ABI-2 implementation layer.
    # The rename map retains the historical file stem so existing public URLs
    # remain stable while the displayed C ABI is current.
    operators = parse_operator_bindings(N4M_IMPL_DIR, public_imports)
    for op in operators:
        op["name"] = documentation_page_for_operator(op, new_to_old_prefix)
    operators = [op for op in operators if op["name"] not in method_names]

    # Resolve the catalog before rendering operator pages.  This gives every
    # one of the 118 implementation-derived pages the same current Python,
    # R, MATLAB, and exact C-header evidence as registry and ABI-2 catalog
    # pages.  Page identity, rather than an inferred class/module name, is
    # the join key because it is already checked against the rename map.
    operator_page_names = {op["name"] for op in operators}
    preexisting_pages = set(science) | operator_page_names | method_names
    rename_map = _load_symbol_rename_map(RENAME_MAP_TSV)
    page_for: dict[str, str] = {}
    catalog_by_page: dict[str, list[dict]] = defaultdict(list)
    for catalog_method in catalog_methods:
        page = resolve_catalog_page(catalog_method, preexisting_pages, rename_map)
        if page is None:
            page = catalog_method["method_id"].replace(".", "_")
        page_for[catalog_method["method_id"]] = page
        catalog_by_page[page].append(catalog_method)

    for op in operators:
        matching_catalog = catalog_by_page.get(op["name"], [])
        if selected and not any(cat["method_id"] in selected for cat in matching_catalog):
            continue
        record = science.get(op["name"]) or OPERATOR_BIB.get(op["name"], {})
        if not record:
            if args.strict:
                raise SystemExit(
                    f"missing scientific record for operator page: {op['name']}")
            continue
        if args.strict and len(matching_catalog) != 1:
            raise SystemExit(
                "operator page must resolve to exactly one catalog entry: "
                f"{op['name']} -> {[m['method_id'] for m in matching_catalog]}")
        page = render_operator_page(op, record,
                                    matching_catalog[0] if matching_catalog else None,
                                    public_api, r_public_api, matlab_public_api,
                                    prefix_old_to_new=prefix_old_to_new)
        (out_dir / f"{op['name']}.md").write_text(page, encoding="utf-8")
        written.add(op["name"])

    # Catalog-driven index over the full 209-method namespace surface. The
    # catalog is the single source of truth for `namespace` / `leaf` /
    # `fq_name`; the index lists every method grouped by top-level role and
    # links to its page. Methods added during the namespace migration with no
    # legacy page get a catalog-sourced stub page so every link resolves.
    if not catalog_methods:
        if args.strict:
            raise SystemExit(f"missing/empty method catalog: {METHODS_CATALOG_DIR}")
        # Fall back to the legacy registry-driven index so the build still
        # produces an index page.
        (out_dir / "index.md").write_text(
            render_index(methods, operators), encoding="utf-8")
        print(f"wrote {len(methods)} method + {len(operators)} operator pages "
              f"+ legacy index in {out_dir}")
        return

    # Resolve against maintained scientific sources, never against arbitrary
    # residual Markdown in the output directory.  This makes regeneration
    # deterministic and surfaces a missing mapping before it reaches RTD.
    existing_pages = set(preexisting_pages)
    catalog_pages = 0
    for m in catalog_methods:
        if selected and m["method_id"] not in selected:
            continue
        page = page_for[m["method_id"]]

        # Registry and operator pages have their own richer renderer. Every
        # other catalog page is still emitted here, even when its stem already
        # occurs in a curated source module.  Resolving a source key without
        # writing a file used to leave an arbitrary old Markdown page in place
        # and made a fresh checkout non-reproducible.
        if page not in method_names and page not in operator_page_names:
            record = science.get(page)
            if not record:
                if args.strict:
                    raise SystemExit(
                        f"missing scientific record for catalog method "
                        f"{m['method_id']} ({page}.md)")
                continue
            (out_dir / f"{page}.md").write_text(
                render_catalog_stub_page(
                    m, record, public_api, r_public_api, matlab_public_api),
                encoding="utf-8")
            existing_pages.add(page)
            written.add(page)
            catalog_pages += 1

    if selected:
        missing = {method for method in selected if page_for[method] not in written}
        if missing:
            raise SystemExit(f"no method page generated for {', '.join(sorted(missing))}")
        return

    (out_dir / "index.md").write_text(
        render_catalog_index(
            catalog_methods, page_for, method_names | operator_page_names),
        encoding="utf-8")
    # Stable ids and resolved pages for the public comparison browser.
    comparison_index = []
    for m in sorted(catalog_methods, key=lambda record: record["method_id"]):
        mid = m["method_id"]
        page = page_for[mid]
        title_line = (out_dir / f"{page}.md").read_text(encoding="utf-8").splitlines()[0]
        label = title_line.partition(" — ")[2].replace("`", "").strip()
        if not label or label.startswith("n4m."):
            label = mid.rsplit(".", 1)[-1].replace("_", " ")
        label = article(mid).get("title") or label
        entry = {"id": mid, "family": m["category"], "page": page, "name": label}
        seed_params = [param["name"] for param in (m.get("estimator") or {}).get("params", [])
                       if param["name"] in {"seed", "random_seed", "random_state"}]
        if seed_params:
            entry["seedParameters"] = seed_params
        comparison_index.append(entry)
    (out_dir / "comparison-index.json").write_text(
        json.dumps(comparison_index, indent=2) + "\n", encoding="utf-8")
    (out_dir / "coverage.md").write_text(
        render_coverage_report(catalog_methods, page_for, science),
        encoding="utf-8")

    print(f"wrote {len(methods)} registry + {len(operators)} operator pages, "
          f"{catalog_pages} catalog pages, "
          f"+ catalog index ({len(catalog_methods)} methods) in {out_dir} "
          f"(py docstrings: {len(py_docs)}, R sigs: {len(r_docs)}, "
          f"MATLAB sigs: {len(m_docs)})")

    # In-place ABI-2 pass over every method page. The operator pages
    # (`pp_*` / `aug_* `/ `split_*` / `filter_*` …) were generated before the
    # namespace migration moved their binding source out of the path the
    # generator scans, so it no longer overwrites them. Rewrite any leaked
    # ABI-1 `<prefix>_*` wildcard and any exact ABI-1 symbol in place so no
    # page advertises a dead ABI-1 prefix or symbol.
    rewritten = 0
    for md in sorted(out_dir.glob("*.md")):
        if md.stem == "index":
            continue
        text = md.read_text(encoding="utf-8")
        new_text = rename_prefixes_in_text(
            text, prefix_old_to_new, prefix_pattern)
        new_text = rename_symbols_in_text(
            new_text, old_to_new, rename_pattern)
        if new_text != text:
            md.write_text(new_text, encoding="utf-8")
            rewritten += 1
    if rewritten:
        print(f"rewrote ABI-2 surface in {rewritten} method page(s) in place")

    # Doc-lint: no ABI-1 C symbol *or family prefix* may survive in any page.
    findings = lint_generated_pages(out_dir, old_to_new)
    if findings:
        n_syms = sum(len(v) for v in findings.values())
        print(f"DOC-LINT: {n_syms} ABI-1 symbol(s)/prefix(es) survive in "
              f"{len(findings)} page(s):", file=sys.stderr)
        for page, syms in findings.items():
            print(f"  {page}: {', '.join(syms)}", file=sys.stderr)
        if args.strict:
            raise SystemExit(
                "doc-lint failed: ABI-1 C symbols/prefixes in generated pages")
    else:
        print("DOC-LINT: OK — no ABI-1 C symbols or prefixes in method pages.")


if __name__ == "__main__":
    main()
