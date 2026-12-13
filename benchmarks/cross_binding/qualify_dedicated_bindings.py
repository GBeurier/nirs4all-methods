"""Measure dedicated public host routes, including methods with estimator roles."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from benchmarks.cross_binding.family_evidence import _witness_cases
from benchmarks.cross_binding.qualify_binding_roles import (
    DRIVERS,
    ROOT,
    artifact,
    capture,
    linked_library,
    load_methods,
    run_route,
    verify_artifact,
    wasm_runtime,
)

COMPOSITE = "filters.composite"
COMPOSITE_FIXTURE = ROOT / "parity/fixtures/composite_filter_v1.json"

JS_TESTS = {
    "run_composite_filter": (COMPOSITE,),
    "run_preflight_diagnostics": (
        "diagnostics.adjusted_rand_index",
        "diagnostics.bh_adjust",
        "diagnostics.cluster_jaccard_matrix",
        "diagnostics.correlation_test",
        "diagnostics.energy_distance",
        "diagnostics.factor_association_exact",
        "diagnostics.group_means",
        "diagnostics.hdbscan",
        "diagnostics.holm_adjust",
        "diagnostics.linear_sum_assignment",
        "diagnostics.pca_monitor",
        "diagnostics.permanova",
        "diagnostics.permdisp",
        "diagnostics.preflight_qualification",
        "diagnostics.regression_scores",
        "diagnostics.variance_components",
    ),
    "run_explain": (
        "diagnostics.explain.linear_shap",
        "diagnostics.explain.model_agnostic",
        "diagnostics.explain.tree_shap",
    ),
    "run_ranking": ("model_selection.ranking", "model_selection.relative_gain"),
    "run_component_analysis": (
        "model_selection.fanova",
        "model_selection.mixed_effects",
        "model_selection.normalize_loss",
    ),
    "run_spectral_encoding": ("preprocessing.feature_selection.spectral_encoding",),
}
PYTHON_TESTS = {
    "aom_pop.aom_chain_screen_refit": "test_moment_model_wrappers.py::test_aom_moment_screen_refit_campaign_fast_defaults_match_explicit_campaign",
    "aom_pop.aom_staged_chain_campaign": "test_aom_staged_campaign.py::test_staged_campaign_runs_and_reports_stage_structure",
    "aom_pop.linear_ridge_stack": "test_linear_ridge_stack.py",
    "diagnostics.adjusted_rand_index": "test_catalog_cluster_statistics.py::test_adjusted_rand_against_sklearn_with_noise_and_extreme_ids",
    "diagnostics.bh_adjust": "test_catalog_cluster_statistics.py::test_bh_adjust_closed_form_checks_ties_order_and_subnormal_domain",
    "diagnostics.cluster_jaccard_matrix": "test_catalog_cluster_statistics.py::test_cluster_jaccard_matches_set_overlap_with_empty_and_unassigned_labels",
    "diagnostics.correlation_test": "test_catalog_cluster_statistics.py::test_correlation_matches_scipy_ties_and_replays_seeded_permutations",
    "diagnostics.energy_distance": "test_python_statistical_diagnostics.py::test_energy_distance",
    "diagnostics.factor_association_exact": "test_catalog_cluster_statistics.py::test_exact_factor_association_checks_known_permutation_spaces",
    "diagnostics.group_means": "test_catalog_cluster_statistics.py::test_group_means_against_numpy_by_group",
    "diagnostics.hdbscan": "test_python_statistical_diagnostics.py::test_hdbscan",
    "diagnostics.holm_adjust": "test_catalog_cluster_statistics.py::test_holm_step_down_restores_order_and_rejects_out_of_domain_p_values",
    "diagnostics.linear_sum_assignment": "test_catalog_cluster_statistics.py::test_rectangular_assignment_matches_scipy_and_refuses_infeasible_cost",
    "diagnostics.pca_monitor": "test_python_statistical_diagnostics.py::test_pca_monitor",
    "diagnostics.permanova": "test_python_statistical_diagnostics.py::test_permanova",
    "diagnostics.permdisp": "test_python_statistical_diagnostics.py::test_permdisp",
    "diagnostics.preflight_qualification": "test_python_preflight_diagnostics.py",
    "diagnostics.regression_scores": "test_catalog_cluster_statistics.py::test_regression_scores_against_sklearn",
    "diagnostics.variance_components": "test_python_statistical_diagnostics.py::test_variance_components",
    "diagnostics.explain.linear_shap": "test_explain.py::test_permutation_matches_linear_shap",
    "diagnostics.explain.model_agnostic": "test_explain.py::test_exact_shap_matches_analytic_shapley",
    "diagnostics.explain.tree_shap": "test_explain.py::test_tree_shap_hand_computed",
    "filters.composite": "test_composite_filter_binding.py",
    "model_selection.fanova": "test_component_analysis.py::test_fanova_binding_additive_interaction_and_constant",
    "model_selection.mixed_effects": "test_component_analysis.py::test_mixed_binding_analytic_and_refusal",
    "model_selection.normalize_loss": "test_component_analysis.py::test_native_normalization_and_atomic_alias",
    "model_selection.ranking": "test_ranking.py::test_independent_reference_parity",
    "model_selection.relative_gain": "test_ranking.py::test_relative_gain_variance_units_and_dl_reference",
    "models.ensembles.moment_stack": "test_catalog_aom_profiles.py::test_moment_stack_matches_independent_foldwise_bases_and_oof_meta_fit",
    "preprocessing.feature_selection.spectral_encoding": "test_spectral_encoding.py::test_lvse_affine_and_independent_local_subspaces",
}
SPECTRAL = "preprocessing.feature_selection.spectral_encoding"
RELATIVE_GAIN = "model_selection.relative_gain"
DIAGNOSTIC_FIXTURE = ROOT / "parity/fixtures/diagnostic_statistics_v1.json"
DIAGNOSTIC_TESTS = {
    "model_selection.normalize_loss": "normalize_loss",
    "diagnostics.adjusted_rand_index": "adjusted_rand_index",
    "diagnostics.bh_adjust": "bh_adjust",
    "diagnostics.cluster_jaccard_matrix": "cluster_jaccard_matrix",
    "diagnostics.correlation_test": "correlation_test",
    "diagnostics.explain.linear_shap": "linear_shap",
    "diagnostics.permanova": "permanova",
    "diagnostics.permdisp": "permdisp",
    "diagnostics.pca_monitor": "pca_monitor",
    "diagnostics.energy_distance": "energy_distance",
    "diagnostics.factor_association_exact": "factor_association_exact",
    "diagnostics.group_means": "group_means",
    "diagnostics.regression_scores": "regression_scores",
    "diagnostics.holm_adjust": "holm_adjust",
    "diagnostics.linear_sum_assignment": "linear_sum_assignment",
}
DIAGNOSTIC_REFERENCES = {
    "diagnostics.correlation_test": "scipy_numpy_fixture",
    "diagnostics.permanova": "analytic_numpy_pcg64_fixture",
    "diagnostics.permdisp": "analytic_numpy_pcg64_fixture",
    "diagnostics.energy_distance": "analytic_numpy_pcg64_fixture",
}
DIAGNOSTIC_DRIVERS = {
    "r": "r_diagnostic_statistics",
    "octave": "octave_diagnostic_statistics",
}
MEASURED_TESTS = {*DIAGNOSTIC_TESTS, COMPOSITE}
# All four native hosts replay the direct C ABI's complete output on these inputs.
# Ranking emits JSON numbers including nulls. The other drivers retain IEEE bits.
EXACT_REPLAYS = {
    "model_selection.ranking": (
        "ranking",
        ROOT / "parity/fixtures/ranking_binding_v1.txt",
        DRIVERS / "ranking_native.cpp",
        "N4M_RANKING_ROUTE_ROW ",
        "N4M_RANKING_NATIVE_REVISION ",
        5,
    ),
    "diagnostics.hdbscan": (
        "hdbscan",
        ROOT / "parity/fixtures/hdbscan_v1.json",
        ROOT / "cpp/tests/test_hdbscan.cpp",
        "N4M_HDBSCAN_ROUTE_ROW ",
        "N4M_HDBSCAN_NATIVE_REVISION ",
        8,
    ),
    "model_selection.fanova": (
        "fanova",
        None,
        DRIVERS / "fanova_native.cpp",
        "FANOVA ",
        "REVISION ",
        3,
    ),
    "model_selection.mixed_effects": (
        "mixed",
        None,
        DRIVERS / "mixed_native.cpp",
        "MIXED ",
        "REVISION ",
        3,
    ),
    "diagnostics.explain.model_agnostic": (
        "modelshap",
        None,
        DRIVERS / "modelshap_native.cpp",
        "MODELSHAP ",
        "REVISION ",
        3,
    ),
    "diagnostics.explain.tree_shap": (
        "treeshap",
        None,
        DRIVERS / "treeshap_native.cpp",
        "TREESHAP ",
        "REVISION ",
        2,
    ),
    "diagnostics.preflight_qualification": (
        "preflight",
        None,  # The direct driver embeds these small deterministic inputs.
        DRIVERS / "preflight_native.cpp",
        "PREFLIGHT ",
        "REVISION ",
        13,
    ),
    "diagnostics.variance_components": (
        "variance",
        DRIVERS / "variance_inputs.txt",
        DRIVERS / "variance_native.cpp",
        "VARIANCE ",
        "REVISION ",
        3,
    ),
}
RUST_TESTS = {
    COMPOSITE: "composite_filter",
    SPECTRAL: "spectral_encoding",
    RELATIVE_GAIN: "relative_gain",
    "model_selection.ranking": "ranking_native_witness",
    "model_selection.mixed_effects": "mixed_effects_witness::native_witness",
    "model_selection.fanova": "fanova_witness::native_witness",
    "diagnostics.preflight_qualification": "preflight_witness::native_witness",
    "diagnostics.explain.tree_shap": "tree_shap_witness::native_witness",
    "diagnostics.explain.model_agnostic": "model_shap_witness::native_witness",
    "diagnostics.hdbscan": "hdbscan::hdbscan_native_witness",
    "diagnostics.variance_components": "variance_components::variance_components_native_witness",
    **DIAGNOSTIC_TESTS,
}
RUST_ROUTES = ("rust_linked", "rust_dynamic")
OPTIONAL_BACKENDS = {
    "model_selection.fanova": "n4m_fanova_backend_available_v1",
    "model_selection.mixed_effects": "n4m_mixed_effects_backend_available_v1",
}


def _optional_case_ids(method: str, fixtures: list[str]) -> list[str]:
    if method == "model_selection.fanova":
        return ["False-31", "False-227", "True-31", "True-227"]
    if method == "model_selection.mixed_effects":
        if not fixtures:
            return ["ml-crossed", "ml-nested", "reml-crossed", "reml-nested"]
        return [
            case["name"]
            for fixture in fixtures
            for case in json.loads((ROOT / fixture).read_bytes())["cases"]
        ]
    raise ValueError(f"No required scientific cases for optional method {method}")


def optional_scientific_profiles(enabled_native: list[str]) -> dict[str, list[dict]]:
    """Select the scientific pytest nodes assigned to an enabled native route."""
    profiles_by_method = {}
    for method in load_methods():
        identifier = method["method_id"]
        if OPTIONAL_BACKENDS.get(identifier) not in enabled_native:
            continue
        profiles = []
        for profile in method["parity"].get("profiles", []):
            fixtures = (
                method["parity"].get("fixtures", [])
                if profile["kind"] == "frozen_output"
                else []
            )
            cases = _optional_case_ids(identifier, fixtures)
            if not cases or len(set(cases)) != len(cases):
                raise ValueError(
                    f"Missing or duplicate required cases for {identifier}"
                )
            profiles.append(
                {
                    **{
                        key: profile[key]
                        for key in (
                            "id",
                            "operation",
                            "test",
                            "kind",
                            "reference",
                            "metric",
                        )
                    },
                    "fixtures": fixtures,
                    "case_ids": cases,
                }
            )
        profiles_by_method[identifier] = profiles
    return profiles_by_method


def _pytest_node(profile: dict) -> str:
    return profile["test"].replace(":", "::", 1)


def verify_optional_scientific_profiles(
    root: Path, data: dict, enabled: list[str]
) -> None:
    expected = optional_scientific_profiles(enabled)
    if data["scientific_profiles"] != expected:
        raise ValueError(
            "Dedicated scientific profile declarations do not match the catalog"
        )
    expected_fixtures = {
        fixture
        for profiles in expected.values()
        for profile in profiles
        for fixture in profile["fixtures"]
    }
    if data["scientific_fixtures"].keys() != expected_fixtures:
        raise ValueError(
            "Dedicated scientific fixture inventory does not match the catalog"
        )
    for fixture, artifact_info in data["scientific_fixtures"].items():
        recorded = verify_artifact(root, artifact_info)
        if recorded.read_bytes() != (ROOT / fixture).read_bytes():
            raise ValueError(f"Dedicated scientific fixture bytes differ: {fixture}")
    for method, profiles in expected.items():
        receipt = data["receipts"][f"python_{method}"]
        log = verify_artifact(root, receipt["log"]).read_text(encoding="utf-8")
        recorded = data.get("scientific_measurements", {}).get(method, {})
        measured_cases = (
            _witness_cases(verify_artifact(root, receipt["scientific_results"]))
            if "scientific_results" in receipt else {}
        )
        for profile in profiles:
            node = _pytest_node(profile)
            observed = re.findall(
                rf"^{re.escape(node)}\[([^\]\n]+)\][ \t]+(\w+)\b",
                log,
                re.MULTILINE,
            )
            actual = [
                measurement for case in measured_cases.get(profile["test"], [])
                for measurement in case["measurements"]
            ]
            expected_cases = Counter((case, "PASSED") for case in profile["case_ids"])
            if node not in receipt["command"] or Counter(observed) != expected_cases:
                raise ValueError(
                    f"Incomplete, duplicate, or unsuccessful execution of scientific profile: "
                    f"{method}/{profile['id']}"
                )
            if (method == "model_selection.mixed_effects"
                and profile["kind"] == "independent_reference"
                and len(actual) != len(profile["case_ids"])):
                raise ValueError(f"Missing measured optional scientific cases: {method}/{profile['id']}")
            if actual != recorded.get(profile["id"], []):
                raise ValueError(f"Dedicated scientific measurements differ: {method}/{profile['id']}")


def expected_routes() -> dict[tuple[str, str], str]:
    expected = {
        (method, "js_wasm"): f"js_{test}"
        for test, methods in JS_TESTS.items()
        for method in methods
    }
    expected.update({(method, "python"): f"python_{method}" for method in PYTHON_TESTS})
    expected[(SPECTRAL, "r")] = "r_spectral"
    expected[(SPECTRAL, "octave")] = "octave_spectral"
    expected[(RELATIVE_GAIN, "r")] = "r_relative_gain"
    expected[(RELATIVE_GAIN, "octave")] = "octave_relative_gain"
    expected[(COMPOSITE, "r")] = "r_composite_filter"
    expected[(COMPOSITE, "octave")] = "octave_composite_filter"
    expected.update(
        {
            (method, route): test
            for route, test in DIAGNOSTIC_DRIVERS.items()
            for method in DIAGNOSTIC_TESTS
        }
    )
    expected.update(
        {
            (method, route): f"{route}_{test}"
            for route in RUST_ROUTES
            for method, test in RUST_TESTS.items()
        }
    )
    for method, (test, *_) in EXACT_REPLAYS.items():
        for route in DIAGNOSTIC_DRIVERS:
            expected[method, route] = f"{route}_{test}"
    return expected


def dedicated_catalog(planned: dict[tuple[str, str], str]) -> dict[str, dict]:
    """Include the dedicated surface when a method also has a generic role."""
    measured = {method for method, _ in planned}
    return {
        method["method_id"]: method
        for method in load_methods()
        if not method.get("estimator") or method["method_id"] in measured
    }


def exact_rows(log: str, prefix: str, count: int) -> list:
    values = [line.removeprefix(prefix) for line in log.splitlines() if line.startswith(prefix)]
    if prefix == "VARIANCE ":
        rows = [value.split() for value in values]
        ids = [row[0] for row in rows if len(row) == 37]
    elif prefix in {"PREFLIGHT ", "MIXED ", "FANOVA ", "TREESHAP ", "MODELSHAP "}:
        rows = [value.split() for value in values]
        ids = [
            row[0] for row in rows
            if len(row) > 1 and all(re.fullmatch(r"[a-f0-9]{16}", field) for field in row[1:])
        ]
    else:
        rows = [json.loads(value) for value in values]
        ids = [row["id"] for row in rows]
    if len(rows) != count or len(set(ids)) != count:
        raise ValueError(f"Incomplete or duplicate replay rows for {prefix.strip()}")
    return rows


def replay_count(method: str, enabled_native: list[str]) -> int:
    feature = OPTIONAL_BACKENDS.get(method)
    return 1 if feature and feature not in enabled_native else EXACT_REPLAYS[method][-1]


def replay_native(out: Path, native: Path, env: dict, enabled_native: list[str]) -> tuple[dict, dict]:
    probes = {}
    outputs = {}
    for method, (test, fixture, source, prefix, _, _) in EXACT_REPLAYS.items():
        binary = out / f"{test}-native"
        flags = []
        args = [str(fixture)] if fixture else []
        if test == "hdbscan":
            assert fixture is not None
            flags = [
                "-DN4M_BINDING_WITNESS",
                f'-DN4M_PARITY_FIXTURE_DIR="{fixture.parent}"',
            ]
            args = []
        command = [
            env.get("CXX", "c++"), "-std=c++17",
            "-I", str(ROOT / "cpp/include"), "-I", env["N4M_GENERATED_DIR"],
            *flags, str(source), str(native), "-o", str(binary),
        ]
        capture(command, env)
        receipt, stdout = run_route(out, f"native_{test}", [str(binary), *args], env)
        if receipt["exit"] != 0:
            raise ValueError(f"Native replay failed for {method}")
        probes[method] = {
            "fixture": artifact(out, fixture or source),
            "binary": artifact(out, binary),
            "native_dependency": linked_library(out, binary, env),
            "compile": command,
            "receipt": receipt,
        }
        outputs[method] = exact_rows(stdout, prefix, replay_count(method, enabled_native))
    return probes, outputs


def verify_exact_replays(root: Path, data: dict, revision: str) -> dict:
    native_rows = {}
    probes = data["exact_replays"]
    if probes.keys() != EXACT_REPLAYS.keys():
        raise ValueError("Dedicated exact replay inventory mismatch")
    for method, (_, fixture, source, prefix, marker, _) in EXACT_REPLAYS.items():
        entry = probes[method]
        if verify_artifact(root, entry["fixture"]).read_bytes() != (fixture or source).read_bytes():
            raise ValueError(f"Replay fixture differs for {method}")
        verify_artifact(root, entry["binary"])
        verify_artifact(root, entry["native_dependency"])
        if entry["native_dependency"]["sha256"] != data["native"]["sha256"]:
            raise ValueError(f"Replay links a different native runtime for {method}")
        receipt = entry["receipt"]
        stdout = verify_artifact(root, receipt["log"]).read_text(encoding="utf-8")
        verify_artifact(root, receipt["stderr"])
        if receipt["exit"] or f"{marker}{revision}" not in stdout.splitlines():
            raise ValueError(f"Native replay execution or revision differs for {method}")
        native_rows[method] = exact_rows(
            stdout, prefix, replay_count(method, data["optional_backends"]["native"])
        )
    return native_rows


def exact_comparison(log: str, route: str, method: str, native_rows: dict) -> dict:
    _, _, _, prefix, _, _ = EXACT_REPLAYS[method]
    count = len(native_rows[method])
    if f"N4M_DEDICATED_RUNTIME {route}" not in log.splitlines():
        raise ValueError(f"Missing runtime marker for {method} on {route}")
    if exact_rows(log, prefix, count) != native_rows[method]:
        raise ValueError(f"Native and binding output differ for {method} on {route}")
    return {"reference": "native_c_abi_same_build", "cases": count, "max_absolute_difference": 0.0}


def verify_dedicated_bindings(
    path: Path,
    revision: str,
    *,
    artifact_revision: str | None = None,
    require_optional: bool = True,
) -> dict:
    """Verify every declared dedicated host route and its sealed evidence files."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(
            "Dedicated binding verification requires a regular report file"
        )
    root = path.parent.resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    native_revision = artifact_revision or revision
    if (
        data["schema_version"] != 1
        or data["profile"] != "dedicated_catalog_binding_v1"
        or data["source_revision"] != revision
        or data["native"]["revision"] != native_revision
        or data["wasm"]["revision"] != native_revision
        or (artifact_revision is None and data["source_status"])
    ):
        raise ValueError(
            "Wrong revision or incomplete dedicated binding evidence format"
        )
    fixture = verify_artifact(root, data["diagnostics_fixture"])
    if fixture.read_bytes() != DIAGNOSTIC_FIXTURE.read_bytes():
        raise ValueError("Dedicated diagnostics fixture bytes differ")
    fixture = verify_artifact(root, data["composite_fixture"])
    if fixture.read_bytes() != COMPOSITE_FIXTURE.read_bytes():
        raise ValueError("Dedicated composite fixture bytes differ")
    native_path = verify_artifact(root, data["native"])
    wasm_path = verify_artifact(root, data["wasm"])
    if any(
        native_revision.encode() not in binary.read_bytes()
        for binary in (native_path, wasm_path)
    ):
        raise ValueError(
            "Dedicated binding runtime revision is missing from a staged binary"
        )
    if data["runtime_packages"].keys() != {"r", "octave", "js_wasm", *RUST_ROUTES}:
        raise ValueError("Dedicated binding runtime package inventory mismatch")
    for route, receipt in data["runtime_packages"].items():
        for artifact_info in receipt["artifacts"]:
            verify_artifact(root, artifact_info)
        if route in {"r", "octave", "rust_linked"}:
            dependency = verify_artifact(root, receipt["native_dependency"])
            if (
                receipt["native_dependency"]["sha256"] != data["native"]["sha256"]
            ):
                raise ValueError(
                    f"{route} loads a different dedicated native library"
                )
            if native_revision.encode() not in dependency.read_bytes():
                raise ValueError(f"{route} loads a different dedicated native revision")

    planned = expected_routes()
    catalog = dedicated_catalog(planned)
    inventory = {row["method_id"]: row for row in data["inventory"]}
    if inventory.keys() != catalog.keys() or len(inventory) != len(data["inventory"]):
        raise ValueError("Dedicated catalog method inventory drift")
    for method, doc in catalog.items():
        declared = doc["bindings"]
        symbol_names = doc["c_surface"] if isinstance(doc["c_surface"], list) else []
        if (
            inventory[method]["declared"] != declared
            or inventory[method]["native_symbols"] != dict.fromkeys(symbol_names, True)
            or not inventory[method]["execution_present"]
        ):
            raise ValueError(
                f"Missing advertised native or host capabilities for {method}"
            )
        for language in declared:
            route = {"js": "js_wasm"}.get(language, language)
            if (method, route) not in planned:
                raise ValueError(
                    f"No test covers the declared {language} endpoint of {method}"
                )

    native_rows = verify_exact_replays(root, data, native_revision)
    seen = set()
    for cell in data["cells"]:
        key = (cell["method_id"], cell["route"])
        method, route = key
        if key in seen or key not in planned or planned[key] != cell["test"]:
            raise ValueError(f"Unexpected or duplicate dedicated binding cell: {key}")
        seen.add(key)
        feature = OPTIONAL_BACKENDS.get(method)
        if feature:
            enabled_symbols = data["optional_backends"][
                "js_wasm" if route == "js_wasm" else "native"
            ]
            expected = "pass" if feature in enabled_symbols else "backend_not_compiled"
        else:
            expected = "pass"
        if cell["status"] != expected or (require_optional and expected != "pass"):
            raise ValueError(
                f"Unqualified dedicated binding cell: {key} {cell['status']}"
            )
        if method in EXACT_REPLAYS and route in {*DIAGNOSTIC_DRIVERS, *RUST_ROUTES}:
            log = verify_artifact(root, data["receipts"][cell["test"]]["log"]).read_text(
                encoding="utf-8"
            )
            if cell.get("native_comparison") != exact_comparison(log, route, method, native_rows):
                raise ValueError(f"Missing or mismatched native comparison: {key}")
        if method in MEASURED_TESTS:
            log = verify_artifact(
                root, data["receipts"][cell["test"]]["log"]
            ).read_text(encoding="utf-8")
            difference = diagnostic_difference(log, method)
            if difference is None or cell.get("diagnostic_comparison") != {
                "reference": DIAGNOSTIC_REFERENCES.get(method, "analytic_fixture"),
                "max_absolute_difference": difference,
            }:
                raise ValueError(f"Missing or mismatched diagnostic comparison: {key}")
    if seen != planned.keys() or data["receipts"].keys() != set(planned.values()):
        raise ValueError("Missing dedicated binding test receipts")
    for name, receipt in data["receipts"].items():
        log = verify_artifact(root, receipt["log"]).read_text(encoding="utf-8")
        if name in DIAGNOSTIC_DRIVERS.values() and not all(
            diagnostic_test_passed(log, method) for method in DIAGNOSTIC_TESTS
        ):
            raise ValueError(f"Incomplete diagnostic execution: {name}")
        for route in RUST_ROUTES:
            if name.startswith(f"{route}_"):
                test = name.removeprefix(f"{route}_")
                if not rust_test_passed(log, route, test):
                    raise ValueError(f"Unverified Rust execution: {name}")
        verify_artifact(root, receipt["stderr"])
        if receipt["exit"] != 0:
            raise ValueError("Unsuccessful dedicated binding test")
    verify_optional_scientific_profiles(root, data, data["optional_backends"]["native"])
    return data


def diagnostic_test_passed(log: str, method: str) -> bool:
    return log.splitlines().count(f"N4M_DIAGNOSTIC_PASS {method}") == 1


def diagnostic_difference(log: str, method: str) -> float | None:
    """Read the measured maximum difference against the analytic fixture."""
    prefix = f"N4M_DIAGNOSTIC_DELTA {method} "
    values = [
        line.removeprefix(prefix)
        for line in log.splitlines()
        if line.startswith(prefix)
    ]
    if len(values) != 1:
        return None
    try:
        value = float(values[0])
    except ValueError:
        return None
    return value if 0 <= value <= 1e-14 else None


def rust_test_passed(log: str, route: str, test: str) -> bool:
    """Check that the requested test executed in a binary built for this route."""
    return (
        f"N4M_DEDICATED_RUNTIME {route}" in log.splitlines()
        and re.search(rf"^test {re.escape(test)} \.\.\. ok$", log, re.MULTILINE)
        is not None
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--runtime-revision", required=True)
    parser.add_argument("--octave-package", type=Path, required=True)
    parser.add_argument("--rust-linked", type=Path, required=True)
    parser.add_argument("--rust-dynamic", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    native = args.native.resolve()
    library = ctypes.CDLL(str(native))
    library.n4m_get_git_revision.restype = ctypes.c_char_p
    revision = library.n4m_get_git_revision().decode()
    if revision != args.runtime_revision:
        raise ValueError(f"{native} has unexpected Git revision {revision}")
    octave_package = args.octave_package.resolve()
    env = {
        **os.environ,
        "N4M_LIB_PATH": str(native),
        "N4M_LIBRARY_PATH": str(native),
        "PLS4ALL_LIB_PATH": str(native),
        "N4M_DIAGNOSTIC_FIXTURE": str(DIAGNOSTIC_FIXTURE),
        "N4M_COMPOSITE_FIXTURE": str(COMPOSITE_FIXTURE),
        "LD_LIBRARY_PATH": str(native.parent)
        + os.pathsep
        + os.environ.get("LD_LIBRARY_PATH", ""),
        "PYTHONPATH": os.pathsep.join((str(ROOT / "bindings/python/src"), str(ROOT))),
        "OCTAVE_PATH": str(octave_package),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    wasm = wasm_runtime(env)
    if wasm["revision"] != revision:
        raise ValueError("Dedicated WASM and native runtime revisions differ")

    jobs = [
        (f"js_{name}", "js_wasm", methods, ["node", f"bindings/js/test/{name}.mjs"])
        for name, methods in JS_TESTS.items()
    ]
    jobs.extend(
        (
            f"python_{method}",
            "python",
            (method,),
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-rsP" if method in MEASURED_TESTS else "-rs",
                "-p",
                "no:cacheprovider",
                f"bindings/python/tests/{test}",
            ],
        )
        for method, test in PYTHON_TESTS.items()
    )
    jobs.extend(
        [
            (
                "r_spectral",
                "r",
                (SPECTRAL,),
                ["Rscript", str(DRIVERS / "spectral_encoding.R")],
            ),
            (
                "r_relative_gain",
                "r",
                (RELATIVE_GAIN,),
                [
                    "Rscript",
                    "--vanilla",
                    "-e",
                    'library(n4m); testthat::test_file("bindings/r/n4m/tests/testthat/test-relative-gain.R", stop_on_failure = TRUE)',
                ],
            ),
            (
                "octave_relative_gain",
                "octave",
                (RELATIVE_GAIN,),
                [
                    "octave-cli",
                    "--quiet",
                    "--norc",
                    "--eval",
                    "addpath('bindings/matlab/test'); test_relative_gain",
                ],
            ),
            (
                "octave_spectral",
                "octave",
                (SPECTRAL,),
                [
                    "octave-cli",
                    "--quiet",
                    "--norc",
                    "--eval",
                    "addpath('bindings/matlab/test'); test_spectral_encoding",
                ],
            ),
        ]
    )
    jobs.extend(
        [
            (
                DIAGNOSTIC_DRIVERS["r"],
                "r",
                tuple(DIAGNOSTIC_TESTS),
                [
                    "Rscript",
                    "--vanilla",
                    str(DRIVERS / "diagnostic_statistics.R"),
                    str(DIAGNOSTIC_FIXTURE),
                ],
            ),
            (
                DIAGNOSTIC_DRIVERS["octave"],
                "octave",
                tuple(DIAGNOSTIC_TESTS),
                [
                    "octave-cli",
                    "--quiet",
                    "--norc",
                    "--eval",
                    f"addpath('{DRIVERS}'); diagnostic_statistics(getenv('N4M_DIAGNOSTIC_FIXTURE'));",
                ],
            ),
        ]
    )
    jobs.extend(
        [
            ("r_composite_filter", "r", (COMPOSITE,),
             ["Rscript", "--vanilla", str(DRIVERS / "composite_filter.R"), str(COMPOSITE_FIXTURE)]),
            ("octave_composite_filter", "octave", (COMPOSITE,),
             ["octave-cli", "--quiet", "--norc", "--eval",
              f"addpath('{DRIVERS}'); composite_filter(getenv('N4M_COMPOSITE_FIXTURE'));"]),
        ]
    )
    for method, (test, fixture, *_) in EXACT_REPLAYS.items():
        r_driver = DRIVERS / (f"{test}.R" if test != "variance" else "variance_route.R")
        r_args = [str(fixture)] if fixture else []
        octave_arg = f"'{fixture}'" if fixture else ""
        jobs.extend([
            (f"r_{test}", "r", (method,), ["Rscript", "--vanilla", str(r_driver), *r_args]),
            (
                f"octave_{test}", "octave", (method,),
                [
                    "octave-cli", "--quiet", "--norc", "--eval",
                    f"addpath('{DRIVERS}'); {test}_route({octave_arg});",
                ],
            ),
        ])
    rust_binaries = {route: getattr(args, route).resolve() for route in RUST_ROUTES}
    jobs.extend(
        (
            f"{route}_{test}",
            route,
            (method,),
            [str(binary), "--exact", test, "--nocapture"],
        )
        for route, binary in rust_binaries.items()
        for method, test in RUST_TESTS.items()
    )
    symbols_json = json.dumps(list(OPTIONAL_BACKENDS.values()))
    enabled_wasm = json.loads(
        capture(
            [
                "node",
                "--input-type=module",
                "-e",
                f"""
        import {{getModule, loadModule}} from "./bindings/js/dist/index.js";
        await loadModule();
        console.log(JSON.stringify({symbols_json}.filter(
            symbol => getModule().ccall(symbol, "number", [], []) === 1)));
        """,
            ],
            env,
        )
    )
    enabled_native = [
        symbol for symbol in OPTIONAL_BACKENDS.values() if getattr(library, symbol)()
    ]
    scientific_profiles = optional_scientific_profiles(enabled_native)
    scientific_fixtures = {
        fixture: artifact(out, ROOT / fixture)
        for profiles in scientific_profiles.values()
        for profile in profiles
        for fixture in profile["fixtures"]
    }
    for name, route, methods, command in jobs:
        if route == "python" and (profiles := scientific_profiles.get(methods[0])):
            command.extend([
                "-vv", "-o", "junit_family=xunit1", f"--rootdir={ROOT}",
                f"--junitxml={out / (name + '.xml')}",
                *(_pytest_node(profile) for profile in profiles),
            ])
    r_dll = Path(
        capture(
            [
                "Rscript",
                "-e",
                'library(n4m); cat(getLoadedDLLs()[["n4m"]][["path"]])',
            ],
            env,
        )
    )
    octave_mex = [
        Path(
            capture(
                [
                    "octave-cli",
                    "--quiet",
                    "--norc",
                    "--eval",
                    f"printf('%s', which('n4m.{name}'));",
                ],
                env,
            )
        )
        for name in (
            "n4m_spectral_mex",
            "n4m_relative_gain_mex",
            "n4m_diagnostic_statistics_mex",
            "n4m_model_agnostic_shap_mex",
            "n4m_composite_filter_mex",
            "n4m_ranking_mex",
        )
    ]
    octave_dependencies = [linked_library(out, path, env) for path in octave_mex]
    if len({item["sha256"] for item in octave_dependencies}) != 1:
        raise ValueError("Octave dedicated shims link different native libraries")
    runtime_packages = {
        "r": {
            "artifacts": [artifact(out, r_dll)],
            "native_dependency": linked_library(out, r_dll, env),
        },
        "octave": {
            "artifacts": [artifact(out, path) for path in octave_mex],
            "native_dependency": octave_dependencies[0],
        },
        "js_wasm": {
            "artifacts": [
                artifact(out, path)
                for path in sorted((ROOT / "bindings/js/dist").glob("*.js"))
            ],
        },
    }
    for route, binary in rust_binaries.items():
        runtime_packages[route] = {"artifacts": [artifact(out, binary)]}
    runtime_packages["rust_linked"]["native_dependency"] = linked_library(
        out, rust_binaries["rust_linked"], env
    )
    exact_replays, native_rows = replay_native(out, native, env, enabled_native)
    rows, receipts = [], {}
    scientific_measurements = {}
    for name, route, methods, command in jobs:
        receipt, stdout = run_route(out, name, command, env)
        receipts[name] = receipt
        xml = out / (name + ".xml")
        if route == "python" and xml.is_file() and (profiles := scientific_profiles.get(methods[0])):
            receipt["scientific_results"] = artifact(out, xml)
            cases = _witness_cases(xml)
            scientific_measurements[methods[0]] = {
                profile["id"]: [
                    measurement for case in cases.get(profile["test"], [])
                    for measurement in case["measurements"]
                ]
                for profile in profiles
            }
        for method in methods:
            feature = OPTIONAL_BACKENDS.get(method)
            enabled = not feature or (
                feature in enabled_wasm
                if route == "js_wasm"
                else feature in enabled_native
            )
            status = "failure" if receipt["exit"] else "pass"
            if status == "pass" and not enabled:
                status = "backend_not_compiled"
            if route == "python" and " skipped" in stdout:
                status = "incomplete_test_execution"
            if route in RUST_ROUTES and not rust_test_passed(
                stdout, route, RUST_TESTS[method]
            ):
                status = "incomplete_test_execution"
            if name in DIAGNOSTIC_DRIVERS.values() and not diagnostic_test_passed(
                stdout, method
            ):
                status = "incomplete_test_execution"
            cell = {"method_id": method, "route": route, "status": status, "test": name}
            if method in EXACT_REPLAYS and route in {*DIAGNOSTIC_DRIVERS, *RUST_ROUTES}:
                try:
                    cell["native_comparison"] = exact_comparison(stdout, route, method, native_rows)
                except ValueError as exc:
                    cell.update(status="divergence", reason=str(exc))
            if method in MEASURED_TESTS:
                difference = diagnostic_difference(stdout, method)
                if difference is None:
                    cell["status"] = "incomplete_test_execution"
                else:
                    cell["diagnostic_comparison"] = {
                        "reference": DIAGNOSTIC_REFERENCES.get(method, "analytic_fixture"),
                        "max_absolute_difference": difference,
                    }
            rows.append(cell)

    inventory = []
    observed = {row["method_id"] for row in rows}
    for method in dedicated_catalog(expected_routes()).values():
        surface = method.get("c_surface")
        exported = (
            {name: hasattr(library, name) for name in surface if isinstance(name, str)}
            if isinstance(surface, list)
            else {}
        )
        inventory.append(
            {
                "method_id": method["method_id"],
                "declared": method["bindings"],
                "native_symbols": exported,
                "execution_present": method["method_id"] in observed,
            }
        )
    unused = observed - {row["method_id"] for row in inventory}
    if unused:
        raise ValueError(
            f"Dedicated drivers reference methods outside the catalog: {sorted(unused)}"
        )

    report = {
        "schema_version": 1,
        "profile": "dedicated_catalog_binding_v1",
        "source_revision": capture(["git", "rev-parse", "HEAD"]),
        "source_status": capture(["git", "status", "--short"]),
        "runtime_packages": runtime_packages,
        "exact_replays": exact_replays,
        "scientific_profiles": scientific_profiles,
        "scientific_measurements": scientific_measurements,
        "scientific_fixtures": scientific_fixtures,
        "diagnostics_fixture": artifact(out, DIAGNOSTIC_FIXTURE),
        "composite_fixture": artifact(out, COMPOSITE_FIXTURE),
        "optional_backends": {"native": enabled_native, "js_wasm": enabled_wasm},
        "native": {**artifact(out, native), "revision": revision},
        "wasm": {**artifact(out, ROOT / "bindings/js/dist/n4m.wasm"), **wasm},
        "inventory": inventory,
        "cells": rows,
        "receipts": receipts,
    }
    output = out / "binding-dedicated-evidence-v1.json"
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(output)
    failures = [
        row for row in rows
        if row["status"] in {"failure", "incomplete_test_execution", "divergence"}
    ]
    for row in failures:
        detail = row.get("reason", row["status"])
        print(f"{row['route']}/{row['method_id']} ({row['test']}): {detail}", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
