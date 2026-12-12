#!/usr/bin/env python3
"""Per-method catalog validation gate."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
from typing import Any

from catalog_loader import (
    CATALOG,
    CATALOG_VERSION,
    REPO,
    load_methods,
    load_yaml_file,
)
from validate_catalog import validate_schema
from validation_status import independent_implementation

SCHEMA_DIR = CATALOG / "schema"
SUBSET_DIR = CATALOG / "subsets"

# 1.5.2 is the final release with category-level evidence designations.
BASELINE_IDS_PATH = CATALOG / "baseline_1_5_2_method_ids.txt"
BASELINE_IDS_SHA256 = "868cfc37489cef82b34ab57b40e73996b08e849e3f2e5bf6e756f129c872ab39"
QUALIFICATION_KINDS = {"independent_reference", "frozen_output", "analytic_witness", "analytic_original"}

# Historical reference declarations are checked for consistency with the
# registry lock and reference documentation. Execution is qualified separately.
LOCKFILE = REPO / "benchmarks" / "parity_timing" / "truth_sources.lock.json"
REFERENCES_DOC = REPO / "parity" / "REFERENCES.md"
REFERENCE_MODEL = REPO / "parity" / "reference_model.json"

# Categories whose every method uses nirs4all as the donor (parity/REFERENCES.md
# "per-method donor summary": augmentation / preprocessing / filters / splitters,
# native AOM/moment orchestration, plus the utility metric/diagnostic helpers).
# Coverage for these is the REFERENCES.md blanket rule + the IEEE-754 fixtures
# under parity/fixtures/ or native contract tests.
NIRS4ALL_DONOR_CATEGORIES = {
    "augmentation",
    "aom_pop",
    "preprocessing",
    "filters",
    "splitters",
    "utilities",
}

# nirs4all-donor methods that live inside an otherwise registry-covered category
# (diagnostics mixes registry-backed PLS diagnostics with nirs4all metric helpers;
# models mixes reference-backed PLS variants with direct native heads).
# The Preflight diagnostics (ABI 2.18/2.19) and the generic statistics of ABI
# 2.20 are not registry-wired: their NumPy/SciPy, statsmodels, scikit-learn,
# scikit-bio and R p.adjust reference values are pinned in the native contract
# tests (cpp/tests/test_preflight.cpp, cpp/tests/test_hdbscan.cpp,
# cpp/tests/test_permanova.cpp, cpp/tests/test_domain_shift.cpp,
# cpp/tests/test_group_means.cpp, cpp/tests/test_cluster_matching_null.cpp) and
# parity/fixtures/{hdbscan,permanova,domain_shift,cluster_matching_null}_v1.json.
# The variance components pin dense-REML, statsmodels and SciPy references
# in cpp/tests/test_variance_components.cpp.
# The explainability kernels of ABI 2.23 take the nirs4all SDK SHAP analyzer
# (Python ``shap`` package) as donor: brute-force Shapley oracles are pinned in
# cpp/tests/test_explain.cpp and shap 0.51 Linear/Tree/Permutation/Exact parity
# in bindings/python/tests/test_explain.py (parity/REFERENCES.md "Explainability").
NIRS4ALL_DONOR_METHODS = {
    "diagnostics.explain.linear_shap",
    "diagnostics.explain.model_agnostic",
    "diagnostics.explain.tree_shap",
    "diagnostics.adjusted_rand_index",
    "diagnostics.bh_adjust",
    "diagnostics.cluster_jaccard_matrix",
    "diagnostics.correlation_test",
    "diagnostics.factor_association_exact",
    "diagnostics.hdbscan",
    "diagnostics.linear_sum_assignment",
    "diagnostics.holm_adjust",
    "diagnostics.group_means",
    "diagnostics.permanova",
    "diagnostics.permdisp",
    "diagnostics.energy_distance",
    "diagnostics.pca_monitor",
    "diagnostics.preflight_qualification",
    "diagnostics.regression_scores",
    "diagnostics.regression_metrics",
    "diagnostics.variance_components",
    "models.ensembles.moment_stack",
    "models.regularized.ridge",
}

# The three declared paper-only methods (no installable external reference exists).
# parity/REFERENCES.md "paper_only (no reference)" + PRODUCTION_AUDIT.md §7.
PAPER_ONLY_METHODS = {
    "models.sparse.fused_sparse_pls",
    "models.multiblock.mir_pls",
    "selection.sipls",
}

# Catalog method_id -> registry MethodSpec.name, for the PLS-family methods whose
# catalog id was renamed away from the registry name. Methods not listed here are
# resolved by bare-id (last id segment), then bare-id + "_select".
REGISTRY_NAME_ALIASES = {
    "models.pls.pls_fit_simple": "pls",
    "models.pls.pls_regression": "pls",
    "models.specialized.tensor_pls": "n_pls",
    "models.pls.kernel": "kernel_pls_rbf",
    "aom_pop.aom_preprocessing": "aom_preprocess",
    "models.specialized.recursive": "recursive_pls",
    "diagnostics.model_selection": "one_se_rule",
    "diagnostics.pls_diagnostics": "pls_diagnostic_t2",
    "selection.variable_select": "variable_select_vip",
    "selection.interval": "interval_select",
}


REGISTRY_ADDITIONAL_IDS = {
    "diagnostics.pls_diagnostics": ("pls_diagnostic_q", "pls_diagnostic_dmodx"),
    "selection.variable_select": ("variable_select_coef", "variable_select_sr"),
}


def load_registry_lockfile() -> dict[str, dict[str, Any]] | None:
    """Load the host-insensitive registry parity-reference lockfile.

    Returns a `{registry_name -> entry}` map, or None if the lockfile is
    missing. Each entry carries `paper_only`, `has_python_reference`,
    `has_r_reference`, and `extra_reference_roles` (see
    benchmarks/parity_timing/registry.py:truth_source_lockfile_entries).
    """
    if not LOCKFILE.exists():
        return None
    data = json.loads(LOCKFILE.read_text(encoding="utf-8"))
    return {entry["name"]: entry for entry in data.get("methods") or []}


def registry_name_for(method_id: str, lock: dict[str, dict[str, Any]]) -> str | None:
    if method_id in REGISTRY_NAME_ALIASES:
        return REGISTRY_NAME_ALIASES[method_id]
    bare = method_id.split(".")[-1]
    if bare in lock:
        return bare
    if f"{bare}_select" in lock:
        return f"{bare}_select"
    return None



def registry_names_for(method_id: str, lock: dict[str, dict[str, Any]]) -> list[str]:
    """Resolve the primary and additional operation aliases for a stable method ID."""
    primary = registry_name_for(method_id, lock)
    if primary is None:
        return []
    matches = [primary, *REGISTRY_ADDITIONAL_IDS.get(method_id, ())]
    absent = [name for name in matches if name not in lock]
    if absent:
        raise ValueError(f"{method_id}: registry aliases missing from lockfile: {absent}")
    return matches

def _registry_has_donor(entry: dict[str, Any]) -> bool:
    """A registry entry documents a donor iff it is not paper_only and wires at
    least one reference slot (python / r / extra)."""
    if entry.get("paper_only"):
        return False
    return bool(
        entry.get("has_python_reference")
        or entry.get("has_r_reference")
        or entry.get("extra_reference_roles")
    )


def check_reference_coverage(methods: list[dict[str, Any]]) -> int:
    """Fail if any production catalog method lacks a documented donor.

    A method is covered when one of the following holds:
      * it is one of the declared paper-only methods (PAPER_ONLY_METHODS);
      * its donor is nirs4all by the parity/REFERENCES.md blanket rule (its
        category is in NIRS4ALL_DONOR_CATEGORIES, or it is explicitly listed in
        NIRS4ALL_DONOR_METHODS);
      * it maps to a registry MethodSpec (via the committed lockfile) that
        declares at least one external reference and is not itself paper_only.

    Methods explicitly marked as having no verified implementation in the
    reference model use native qualification.
    """
    fail_count = 0
    lock = load_registry_lockfile()
    if lock is None:
        print(f"  FAIL: registry reference lockfile missing: {LOCKFILE}")
        print("        run `python -m benchmarks.parity_timing.lockfile --write`")
        return 1
    if not REFERENCES_DOC.exists():
        print(f"  FAIL: donor documentation missing: {REFERENCES_DOC}")
        fail_count += 1

    declarations = json.loads(REFERENCE_MODEL.read_text(encoding="utf-8"))["methods"]
    n_nirs4all = n_registry = n_paper = n_profile = n_native = 0
    declared_paper_seen: set[str] = set()
    for method in methods:
        method_id = method.get("method_id")
        if not isinstance(method_id, str) or not method_id:
            continue
        category = method.get("category")

        declared = declarations.get(method_id, {})
        if declared.get("no_reference") and declared.get("primary") is None:
            n_native += 1
            if method_id in PAPER_ONLY_METHODS:
                declared_paper_seen.add(method_id)
            continue
        if (method.get("parity") or {}).get("profiles"):
            n_profile += 1
            if method_id in PAPER_ONLY_METHODS:
                declared_paper_seen.add(method_id)
            continue
        if method_id in PAPER_ONLY_METHODS:
            declared_paper_seen.add(method_id)
            n_paper += 1
            continue
        if category in NIRS4ALL_DONOR_CATEGORIES or method_id in NIRS4ALL_DONOR_METHODS:
            n_nirs4all += 1
            continue

        registry_name = registry_name_for(method_id, lock)
        entry = lock.get(registry_name) if registry_name else None
        if entry is None:
            print(
                f"  FAIL: {method_id}: no documented donor — not a paper-only method, "
                f"not a nirs4all-donor category, and no registry reference "
                f"(searched registry name {registry_name or method_id.split('.')[-1]!r}). "
                f"Add a reference factory in benchmarks/parity_timing/registry.py and "
                f"regenerate the lockfile, mark it paper_only, or wire it as a "
                f"nirs4all-donor method."
            )
            fail_count += 1
            continue
        if not _registry_has_donor(entry):
            print(
                f"  FAIL: {method_id}: registry entry {registry_name!r} is paper_only "
                f"or declares no reference, but the method is not in the declared "
                f"paper_only set. Either document a donor or add it to "
                f"PAPER_ONLY_METHODS (and parity/REFERENCES.md)."
            )
            fail_count += 1
            continue
        n_registry += 1

    stale_paper = sorted(PAPER_ONLY_METHODS - declared_paper_seen)
    for method_id in stale_paper:
        print(
            f"  FAIL: declared paper_only method {method_id!r} is not in the catalog "
            f"— remove it from PAPER_ONLY_METHODS."
        )
        fail_count += 1

    print(
        f"  evidence declarations: {n_profile} explicit profiles + {n_nirs4all} historical donor "
        f"designations + {n_registry} registry designations + {n_paper} paper_only "
        f"+ {n_native} native-only verdicts "
        f"= {n_profile + n_nirs4all + n_registry + n_paper + n_native}/{len(methods)} methods"
    )
    return fail_count


def expected_abi_symbols() -> set[str]:
    path = REPO / "cpp" / "abi" / "expected_symbols_linux.txt"
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        symbol = line.strip().split("@@", 1)[0]
        if symbol:
            out.add(symbol)
    return out


def infra_abi_symbols() -> set[str]:
    """Shared support symbols declared in catalog/abi_infra.yaml.

    Methods may expose the same generic support entry point. The union of
    method and infrastructure symbols must cover the full ABI snapshot.
    """
    path = CATALOG / "abi_infra.yaml"
    if not path.exists():
        return set()
    data = load_yaml_file(path) or {}
    return set(data.get("infra_abi_symbols") or [])


def load_schema(name: str) -> dict[str, Any]:
    return json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))


def baseline_method_ids() -> set[str]:
    """Read the fixed list of methods qualified under the 1.5.2 policy."""
    raw = BASELINE_IDS_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASELINE_IDS_SHA256:
        raise ValueError("fixed 1.5.2 method ID baseline has changed")
    return set(raw.decode("utf-8").split())


def check_new_method_evidence(methods: list[dict[str, Any]]) -> int:
    """Require a runnable qualifying witness for each post-1.5.2 method."""
    baseline_ids = baseline_method_ids()
    failures = 0
    for method in methods:
        identifier = method.get("method_id")
        if not isinstance(identifier, str) or identifier in baseline_ids:
            continue
        profiles = (method.get("parity") or {}).get("profiles") or []
        if not any(
            isinstance(profile, dict) and profile.get("kind") in QUALIFICATION_KINDS
            for profile in profiles
        ):
            print(f"  FAIL: {identifier}: add an independent, frozen or analytic evidence profile")
            failures += 1
    return failures


def check_existing_path(path_value: str, *, suffix: str = "") -> bool:
    path = path_value.split(":", 1)[0] if suffix in {"tu", "registry"} else path_value
    return (REPO / path).exists()


def subset_closure(
    subset: dict[str, Any],
    methods: list[dict[str, Any]],
) -> tuple[set[str], list[str]]:
    errors: list[str] = []
    method_index = {m["method_id"]: m for m in methods}
    by_category: dict[str, set[str]] = {}
    for method in methods:
        by_category.setdefault(method["category"], set()).add(method["method_id"])

    selected: set[str] = set()
    includes = subset.get("includes") or {}
    for category in includes.get("categories") or []:
        ids = by_category.get(category, set())
        if not ids:
            errors.append(f"active subset includes empty category {category!r}")
        selected.update(ids)
    for method_id in includes.get("method_ids") or []:
        if method_id not in method_index:
            errors.append(f"active subset includes unknown method_id {method_id!r}")
        else:
            selected.add(method_id)
    for pattern in includes.get("patterns") or []:
        selected.update(
            method_id
            for method_id in method_index
            if fnmatch.fnmatch(method_id, pattern)
        )

    rejected: set[str] = set()
    excludes = subset.get("excludes") or {}
    for category in excludes.get("categories") or []:
        rejected.update(by_category.get(category, set()))
    for method_id in excludes.get("method_ids") or []:
        rejected.add(method_id)
    for pattern in excludes.get("patterns") or []:
        rejected.update(
            method_id
            for method_id in method_index
            if fnmatch.fnmatch(method_id, pattern)
        )
    return selected - rejected, errors


def validate_methods(
    methods: list[dict[str, Any]],
    *,
    strict_abi: bool,
) -> tuple[int, int]:
    method_schema = load_schema("method.json")
    expected_symbols = expected_abi_symbols()
    seen: set[str] = set()
    infra = infra_abi_symbols()
    sym_owners: dict[str, set[str]] = {}  # Entry point -> all declaring methods.
    fail_count = 0
    warn_count = 0
    warning_samples: list[str] = []

    for index, method in enumerate(methods):
        where = method.get("method_id", f"index:{index}")
        for error in validate_schema(method, method_schema, f"$methods[{index}]"):
            print(f"  SCHEMA: {where}: {error}")
            fail_count += 1

        method_id = method.get("method_id")
        if not isinstance(method_id, str) or not method_id:
            print(f"  FAIL: methods[{index}] has no method_id")
            fail_count += 1
            continue
        if method_id in seen:
            print(f"  FAIL: duplicate method_id {method_id!r}")
            fail_count += 1
        seen.add(method_id)

        if method.get("catalog_version") != CATALOG_VERSION:
            print(f"  FAIL: {method_id}: catalog_version must be {CATALOG_VERSION}")
            fail_count += 1

        for tu in method.get("tu") or []:
            if not check_existing_path(str(tu), suffix="tu"):
                print(f"  FAIL: {method_id}: TU path missing: {tu}")
                fail_count += 1
        for header in method.get("headers") or []:
            if not check_existing_path(str(header)):
                print(f"  FAIL: {method_id}: header path missing: {header}")
                fail_count += 1
        for fixture in (method.get("parity") or {}).get("fixtures") or []:
            if not check_existing_path(str(fixture)):
                print(f"  FAIL: {method_id}: fixture path missing: {fixture}")
                fail_count += 1
        parity = method.get("parity") or {}
        if parity.get("tolerance_row") == "tbd":
            print(f"  FAIL: {method_id}: omit unspecified tolerance_row")
            fail_count += 1
        profile_ids = set()
        for profile in parity.get("profiles") or []:
            if not isinstance(profile, dict):
                continue  # The schema reports invalid profile entries.
            if profile.get("kind") in {"independent_reference", "frozen_output"} and not (
                independent_implementation({"implementation": profile.get("reference")})
            ):
                print(f"  FAIL: {method_id}: qualification profile requires an independent reference")
                fail_count += 1
            key = (profile.get("operation"), profile.get("id"))
            if not all(isinstance(part, str) for part in key):
                continue
            if key in profile_ids:
                print(f"  FAIL: {method_id}: duplicate evidence profile {key}")
                fail_count += 1
            profile_ids.add(key)
            test = profile.get("test")
            if not isinstance(test, str):
                continue
            path, separator, name = test.partition(":")
            source = REPO / path
            if (not separator or not name.isidentifier() or not source.is_file()
                    or not re.search(rf"\b{re.escape(name)}\s*\(",
                                     source.read_text(encoding="utf-8"))):
                print(f"  FAIL: {method_id}: profile test entry point missing: {test}")
                fail_count += 1
        registry_entry = (method.get("bench") or {}).get("registry_entry")
        if registry_entry and not check_existing_path(str(registry_entry), suffix="registry"):
            print(f"  FAIL: {method_id}: bench registry_entry path missing: {registry_entry}")
            fail_count += 1
        for symbol in method.get("abi_symbols") or []:
            if symbol not in expected_symbols:
                message = f"{method_id}: ABI symbol not in expected snapshot: {symbol}"
                if strict_abi:
                    print(f"  FAIL: {message}")
                    fail_count += 1
                else:
                    if len(warning_samples) < 20:
                        warning_samples.append(message)
                    warn_count += 1
            owners = sym_owners.setdefault(symbol, set())
            # Shared support entry points can serve several methods. Dedicated
            # method symbols remain exclusive; a repeated entry within one
            # method is invalid even for a shared support symbol.
            if strict_abi and (method_id in owners or (owners and symbol not in infra)):
                prior = ", ".join(sorted(owners))
                print(f"  FAIL: {method_id}: ABI symbol {symbol} also claimed by {prior}")
                fail_count += 1
            owners.add(method_id)

        # Phase-R namespace-migration invariants (Codex Phase-R gate): the five
        # migration fields are required, fq_name must equal n4m.<namespace>.<leaf>,
        # and c_surface must mirror abi_symbols (or be the literal "none" when the
        # method exports no C symbol).
        ns = method.get("namespace")
        leaf = method.get("leaf")
        if not (isinstance(ns, str) and ns):
            print(f"  FAIL: {method_id}: missing namespace")
            fail_count += 1
        if not (isinstance(leaf, str) and leaf):
            print(f"  FAIL: {method_id}: missing leaf")
            fail_count += 1
        if method.get("legacy_ids") in (None, []):
            print(f"  FAIL: {method_id}: missing legacy_ids")
            fail_count += 1
        if isinstance(ns, str) and ns and isinstance(leaf, str) and leaf:
            want_fq = f"n4m.{ns}.{leaf}"
            if method.get("fq_name") != want_fq:
                print(f"  FAIL: {method_id}: fq_name {method.get('fq_name')!r} != {want_fq!r}")
                fail_count += 1
        c_surface = method.get("c_surface")
        abi_syms = method.get("abi_symbols") or []
        if not abi_syms:
            if c_surface != "none":
                print(f"  FAIL: {method_id}: no ABI symbols but c_surface != 'none' ({c_surface!r})")
                fail_count += 1
        elif c_surface != abi_syms:
            print(f"  FAIL: {method_id}: c_surface != abi_symbols ({c_surface!r} vs {abi_syms!r})")
            fail_count += 1

    # Coverage gate (strict only): every REAL exported symbol must be owned by a
    # method OR listed in the explicit infra bucket. Catches API exported by
    # libn4m but missing from the catalog (the Phase-B reconciliation invariant).
    if strict_abi and expected_symbols:
        # Only the exported FUNCTION symbols (n4m_*) need a method/infra home; the
        # ELF version-script node (N4M_1) is not a function symbol.
        real_funcs = {s for s in expected_symbols if s.startswith("n4m_")}
        method_symbols = set(sym_owners)
        unknown_infra = sorted(infra - real_funcs)
        for symbol in unknown_infra:
            print(f"  FAIL: infra ABI symbol not in expected snapshot: {symbol}")
        fail_count += len(unknown_infra)
        unaccounted = sorted(real_funcs - method_symbols - infra)
        for symbol in unaccounted[:20]:
            print(f"  FAIL: real ABI symbol unaccounted (no method, not infra): {symbol}")
        if unaccounted:
            if len(unaccounted) > 20:
                print(f"  FAIL: ... {len(unaccounted) - 20} more unaccounted ABI symbol(s)")
            fail_count += len(unaccounted)
        covered = len(method_symbols | infra)
        dedicated = len(method_symbols - infra)
        print(f"  ABI coverage: {dedicated} method + {len(infra)} infra "
              f"= {covered}/{len(real_funcs)} exported n4m_* symbols")

    for warning in warning_samples:
        print(f"  WARN: {warning}")
    if warn_count > len(warning_samples):
        print(
            f"  WARN: ... {warn_count - len(warning_samples)} additional ABI warning(s)"
        )
    return fail_count, warn_count


def validate_subsets(methods: list[dict[str, Any]]) -> int:
    subset_schema = load_schema("subset_v1.json")
    fail_count = 0
    subset_files = sorted(SUBSET_DIR.glob("*.yaml"))
    print(f"  subsets - {len(subset_files)} descriptors")
    for path in subset_files:
        subset = load_yaml_file(path)
        if not isinstance(subset, dict):
            print(f"  FAIL: {path.name}: top-level is not a mapping")
            fail_count += 1
            continue
        for error in validate_schema(subset, subset_schema, f"${path.name}"):
            print(f"  SCHEMA: {path.name}: {error}")
            fail_count += 1
        if subset.get("status") != "active":
            print(
                f"  {path.name}: status={subset.get('status')} (closure check skipped)"
            )
            continue
        ids, errors = subset_closure(subset, methods)
        for error in errors:
            print(f"  FAIL: {path.name}: {error}")
            fail_count += 1
        if not ids:
            print(f"  FAIL: {path.name}: active subset closure is EMPTY after excludes")
            fail_count += 1
        else:
            print(f"  {path.name}: closure OK ({len(ids)} methods after excludes)")
    return fail_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict-abi",
        action="store_true",
        help="fail on snapshot ABI mismatches",
    )
    parser.add_argument(
        "--check-references",
        action="store_true",
        help=(
            "fail when a production method lacks a documented donor "
            "(registry.py lockfile + parity/REFERENCES.md), excepting the "
            "declared paper_only set"
        ),
    )
    args = parser.parse_args(argv)

    print(f"== validate.py ==  repo={REPO}")
    try:
        methods = load_methods()
    except Exception as exc:
        print(f"FAIL: cannot load methods: {exc}")
        return 1
    print(f"  methods - {len(methods)} entries")

    fail_count, warn_count = validate_methods(methods, strict_abi=args.strict_abi)
    fail_count += validate_subsets(methods)
    fail_count += check_new_method_evidence(methods)
    if args.check_references:
        fail_count += check_reference_coverage(methods)
    print("--")
    if fail_count == 0:
        suffix = f" ({warn_count} warning(s))" if warn_count else ""
        print(f"PASS: catalog validation green{suffix}")
        return 0
    print(f"FAIL: {fail_count} catalog validation error(s), {warn_count} warning(s)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
