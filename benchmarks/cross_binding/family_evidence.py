"""Record external spectral replay and selected native scientific test receipts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.adjustment_evidence import adjustment_results
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.qualify_predict import REPO, store_array, timing
from benchmarks.parity_timing._comparator import align_outputs
from parity.spectral_conversions.replay import _unhex, prepare_replay

FIXTURES = Path("parity/fixtures")
SPECTRAL = FIXTURES / "spectral_conversions_external_v1.json"
NATIVE_PROFILES = FIXTURES / "native_evidence_profiles_v1.json"


def fixture_metadata(path: Path) -> dict:
    return {"path": str(path), "sha256": hashlib.sha256((REPO / path).read_bytes()).hexdigest()}


def allclose_record(output: np.ndarray, expected: np.ndarray, rtol: float, atol: float) -> dict:
    record = {"metric": "elementwise_allclose", "rtol": rtol, "atol": atol,
              "left": "python_roles", "right": "frozen_external"}
    try:
        # Spectral and axis arrays have a strict shape contract.
        if output.shape != expected.shape:
            raise ValueError(f"shape mismatch ({output.shape} vs {expected.shape})")
        output, expected = align_outputs(output, expected)
    except ValueError as exc:
        return {**record, "status": "invalid_output", "reason": str(exc)}
    diff = np.abs(output - expected)
    return {**record, "status": "pass" if np.all(diff <= atol + rtol * np.abs(expected))
            else "divergence", "max_absolute_delta": float(diff.max())}


def spectral_results(out: Path) -> list[dict]:
    import n4m
    from pls4all._ffi import lib

    versions = json.loads((REPO / SPECTRAL).read_bytes())
    fixture = fixture_metadata(SPECTRAL)
    records = []
    for case in versions["cases"]:
        expected = _unhex(case["expected"])
        x = _unhex(case["X"])
        record = {"method": case["method_id"], "operation": "fit_transform",
                  "scenario": {"id": case["name"], "fixture": fixture,
                               "parameters": case["params"],
                               "inputs": {"X": store_array(out, x)}},
                  "operands": {}, "comparisons": []}
        if case["axis"] is not None:
            record["scenario"]["inputs"]["axis"] = store_array(out, _unhex(case["axis"]))
        records.append(record)
        record["operands"]["frozen_external"] = {
            "symbol": case["reference"], "versions": versions["versions"],
            "timing": None, "output": store_array(out, expected),
        }
        try:
            run = prepare_replay(case)
            samples = []
            for _ in range(6):
                started = time.perf_counter_ns()
                got, axis = run()
                samples.append((time.perf_counter_ns() - started) / 1e6)
            record["operands"]["python_roles"] = {
                "output": store_array(out, got), "language": "Python",
                "version": n4m.version(), "timing": timing(samples, "Python binding fit and transform"),
                "library_revision": lib.n4m_get_git_revision().decode(),
            }
            record["comparisons"].append(allclose_record(got, expected, case["rtol"], case["atol"]))
            if "expected_axis" in case:
                expected_axis = _unhex(case["expected_axis"])
                record["operands"]["frozen_external"]["axis"] = store_array(out, expected_axis)
                record["operands"]["python_roles"]["axis"] = store_array(out, axis)
                axis_result = allclose_record(axis, expected_axis, case["axis_rtol"], 0)
                record["comparisons"].append({**axis_result, "output": "axis"})
            record["status"] = ("pass" if all(c["status"] == "pass" for c in record["comparisons"])
                                else "fail")
        except Exception as exc:  # noqa: BLE001
            record["status"] = "execution_error"
            record["reason"] = type(exc).__name__
    return records


def additional_replay_links(crosswalk: dict):
    """Yield discovered fixture replays not already covered by exact native profiles."""
    profiles = json.loads((REPO / NATIVE_PROFILES).read_bytes())["methods"]
    recorded = {(method, profile["case"], fixture_metadata(Path(profile["fixture"]))["sha256"])
                for method, profile in profiles.items() if profile["case"] and profile["fixture"]}
    for method, entry in crosswalk["methods"].items():
        for linked in entry["evidence"].get("discovered_frozen_replays", []):
            identity = (method, linked["case"], linked["fixture_sha256"])
            if identity not in recorded:
                recorded.add(identity)
                yield method, linked


def statistical_result(method: str, profile: dict, preset: str, transcript: str) -> dict:
    """Record the exact native test markers for the declared output comparisons."""
    path = Path(profile["fixture"]) if profile["fixture"] else None
    data = json.loads((REPO / path).read_bytes()) if path else {}
    filters = profile.get("case_filter", {})
    scenarios = [
        case["name"] for case in data.get("cases", [])
        if all(key in case and (value is None or case[key] == value)
               for key, value in filters.items())
    ] if path else [profile["case"]]
    suite = re.escape(profile["suite"])
    passed_suite = re.search(rf"Test\s+#(\d+): {suite}\s+\.+\s+Passed", transcript)
    markers = [
        profile["success_marker"].replace("{scenario}", re.escape(name)) for name in scenarios
    ]
    passed = passed_suite and markers and all(
        len(re.findall(rf"^{passed_suite[1]}: {marker}$", transcript, re.MULTILINE)) == 1
        for marker in set(markers)
    )
    row = {
        "method": method, "operation": profile["operation"], "source_kind": profile["kind"],
        "profile_id": profile["profile_id"], "scenario_ids": scenarios, "metric": profile["metric"],
        "reference": profile.get("reference", data.get("reference", data.get("references"))),
        "test": {"suite": profile["suite"], "case": profile["case"], "preset": preset,
                 "source": profile["source"],
                 "source_sha256": hashlib.sha256((REPO / profile["source"]).read_bytes()).hexdigest()},
        "timing": None, "status": "pass" if passed else "missing_or_failed",
    }
    if path:
        row["fixture"] = fixture_metadata(path)
    generator = profile.get("generator", data.get("generator"))
    if generator:
        row["generator"] = fixture_metadata(Path(generator))
    return row


def native_results(preset: str, crosswalk: dict) -> list[dict]:
    profiles = json.loads((REPO / NATIVE_PROFILES).read_bytes())["methods"]
    suites = sorted({profile["suite"] for profile in profiles.values()} | {"n4m_statistics_procedure_tests"})
    selector = "^(" + "|".join(re.escape(suite) for suite in suites) + ")$"
    result = subprocess.run(
        ["ctest", "--preset", preset, "--no-tests=error", "-V", "-R", selector],
        cwd=REPO, check=False, capture_output=True, text=True, timeout=600,
    )
    receipts = statistics_witnesses(crosswalk, preset, result.stdout)
    for method, profile in profiles.items():
        if "success_marker" in profile:
            receipts.append(statistical_result(method, profile, preset, result.stdout))
            continue
        if profile["suite"] != "n4m_tests":
            continue
        test, kind = profile["case"], profile["kind"]
        path = Path(profile["fixture"])
        data = json.loads((REPO / path).read_bytes())
        receipts.append({
            "method": method, "operation": "split" if kind == "frozen_indices" else "transform",
            "source_kind": kind,
            "fixture": fixture_metadata(path),
            "scenario_ids": [case["name"] for case in data["cases"]],
            "test": {"suite": "n4m_tests", "case": test, "preset": preset},
            "timing": None,
            "status": ("pass" if re.search(rf"\] {re.escape(test)} \.\.\. ok$", result.stdout,
                                          flags=re.MULTILINE) else "missing_or_failed"),
        })
    for method, replayed in additional_replay_links(crosswalk):
        test = replayed["case"]
        fixture = fixture_metadata(Path(replayed["fixture"]))
        passed = (fixture["sha256"] == replayed["fixture_sha256"]
                  and "n4m_tests" in replayed["ctest_suites"]
                  and re.search(rf"\] {re.escape(test)} \.\.\. ok$", result.stdout,
                                flags=re.MULTILINE))
        receipts.append({
            "method": method, "operation": "fixture_replay", "source_kind": "frozen_replay",
            "fixture": fixture, "scenario_ids": replayed["scenario_ids"],
            "reference": replayed.get("review", replayed["reference_metadata"]), "timing": None,
            "test": {"suite": "n4m_tests", "case": test, "preset": preset,
                     "source": replayed["source"]},
            "status": "pass" if passed else "missing_or_failed",
        })
    hdbscan = FIXTURES / "hdbscan_v1.json"
    cases = json.loads((REPO / hdbscan).read_bytes())
    hdbscan_rows = re.findall(r"hdbscan gate\s+(\S+)\s+clusters=\d+ ok", result.stdout)
    receipts.extend([
        {
            "method": "diagnostics.hdbscan", "operation": "fit_cluster",
            "source_kind": "frozen_external", "fixture": fixture_metadata(hdbscan),
            "reference": cases["reference"], "scenario_ids": [case["name"] for case in cases["cases"]],
            "test": {"suite": "n4m_hdbscan_tests", "preset": preset},
            "metric": "label-bijective partition and aligned hierarchy, membership and persistence",
            "timing": None,
            "status": ("pass" if {case["name"] for case in cases["cases"]} == set(hdbscan_rows)
                       else "missing_or_failed"),
        },
        {
            "method": "models.neural.multibranch_regressor", "operation": "differentiate",
            "source_kind": "analytic_original",
            "test": {"suite": "n4m_multibranch_gradient_tests", "preset": preset,
                     "source": "cpp/tests/test_multibranch_gradients.cpp"},
            "witness": "central finite differences plus joint training updates to both branches",
            "timing": None,
            "status": ("native_invariant" if re.search(
                r"Test\s+#\d+: n4m_multibranch_gradient_tests\s+\.+\s+Passed", result.stdout)
                       else "missing_or_failed"),
        },
    ])
    receipts.append(statistical_result("diagnostics.pca_monitor", {
        "suite": "n4m_domain_shift_tests", "case": "analytic_cases", "fixture": None,
        "operation": "qualify", "profile_id": "analytic_diagnostic_v1", "kind": "analytic_witness",
        "source": "cpp/tests/test_domain_shift.cpp", "success_marker": "domain shift kernels ok",
        "metric": "Exact perpendicular Q residuals, alarm and undecided counts",
    }, preset, result.stdout))
    quantiles = "n4m_finite_column_quantiles_tests"
    receipts.append({
        "method": "utilities.finite_column_quantiles", "operation": "quantiles",
        "source_kind": "analytic_original", "scenario": {"id": "finite_type7_c_v1"},
        "test": {"suite": quantiles, "preset": preset,
                 "source": "cpp/tests/test_finite_column_quantiles.c"},
        "witness": "Type-7 finite-only quantiles, exact counts, output atomicity on refusal",
        "timing": None,
        "status": ("native_invariant" if re.search(
            rf"Test\s+#\d+: {quantiles}\s+\.+\s+Passed", result.stdout)
                   else "missing_or_failed"),
    })
    if result.returncode:
        receipts.append({"status": "suite_error", "exit_code": result.returncode})
    return receipts


def rolling_ball_result() -> dict:
    """Run the full declared R grid, beyond the first-case adapter smoke test."""
    from benchmarks.cross_binding.model_references import common, rolling_ball

    measurements = [
        common.run_case(case) for case in rolling_ball.cases()
        if case.reference_id == rolling_ball.R_REFERENCE_ID
    ]
    passed = len({row["id"] for row in measurements}) == len(measurements) == 12 and all(
        row["status"] == "within" and row["reference_versions"]["baseline"] == "1.3-7"
        and row["checks"]["corrected"]["within_budget"] and row["max_abs_diff"] <= 1e-12
        for row in measurements
    )
    return {
        "method": rolling_ball.METHOD, "operation": "transform", "source_kind": "independent_reference",
        "test": {"path": "benchmarks/cross_binding/model_references/rolling_ball.py:liland_case"},
        "scenario": {"id": "rolling_ball_r_baseline_v1"}, "witness": rolling_ball.R_REFERENCE,
        "measurements": [{
            "label": row["scenario"], "test_case": row["id"], "parameters": row["parameters"],
            "reference": {"name": rolling_ball.R_REFERENCE, "language": "R", "version": "1.3-7"},
            "metrics": [{"name": "Max absolute error", "value": row["max_abs_diff"], "tolerance": 1e-12}],
            "status": "pass" if row["status"] == "within" and row["max_abs_diff"] <= 1e-12 else "fail",
        } for row in measurements if "max_abs_diff" in row],
        "failures": [row.get("error", row.get("reason", row["id"])) for row in measurements
                     if row["status"] != "within"],
        "status": "pass" if passed else "fail",
    }


def selector_results() -> list[dict]:
    # The existing generic-role tests assert selected indices, deterministic
    # replay and invalid-domain handling. This is native invariant evidence.
    test = "bindings/python/tests/test_generic_selector.py"
    import sys
    import tempfile
    from xml.etree import ElementTree

    with tempfile.TemporaryDirectory() as work:
        xml = Path(work) / "selector.xml"
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", test, "-k",
             "native_fit_and_replay or refuses_nonportable_params", f"--junitxml={xml}"],
            cwd=REPO, check=False, capture_output=True, text=True, timeout=300,
        )
        if not xml.exists():
            return [{"status": "suite_error", "test": test, "exit_code": result.returncode}]
        cases = ElementTree.parse(xml).iterfind(".//testcase")
        rows = []
        for case in cases:
            name = case.get("name", "")
            selector = name.partition("[")[2].removesuffix("]").split("-", 1)[0]
            is_refusal = name.startswith("test_generic_selector_refuses")
            method = f"selection.{selector.removesuffix('_select')}"
            if is_refusal and selector == "ridge":
                # This one case exercises the selector gateway's unknown-method refusal.
                method = "selection.variable_select"
            if not (REPO / "catalog/methods" / f"{method}.yaml").exists():
                raise ValueError(f"unmapped selector test: {name}")
            status = ("missing_or_failed" if len(case) else
                      "expected_refusal" if is_refusal else "native_invariant")
            rows.append({"method": method, "operation": "fit_transform",
                         "scenario": {"id": name}, "source_kind": "native_invariant",
                         "test": {"path": test, "case": name}, "status": status, "timing": None})
    if result.returncode or not rows:
        rows.append({"status": "suite_error", "test": test, "exit_code": result.returncode})
    return rows


def statistics_witnesses(crosswalk: dict, preset: str, transcript: str) -> list[dict]:
    """Collect the named analytic cases executed in the native statistics suite."""
    source = "cpp/tests/test_statistics_procedures.cpp"
    receipts = []
    for method, declaration in crosswalk["methods"].items():
        for profile in declaration["evidence"]["profiles"]:
            path, _, name = profile.get("test", "").partition(":test_")
            if path != source or not name or profile["kind"] != "analytic_witness":
                continue
            receipts.append(statistical_result(method, {
                **profile, "profile_id": profile["id"], "suite": "n4m_statistics_procedure_tests",
                "source": source, "case": name, "fixture": None,
                "success_marker": rf"\[statistics\] {re.escape(name)} \.\.\. ok",
            }, preset, transcript))
    return receipts


def _witness_measurement(property_value: str) -> dict:
    """Read the exact per-dataset metrics recorded by an executed pytest witness."""
    measurement = json.loads(property_value)
    ref = measurement["reference"]
    if (not measurement["label"] or not all(isinstance(ref[key], str) and ref[key]
                                            for key in ("name", "language", "version"))
            or not measurement["metrics"]):
        raise ValueError("Missing parity witness identity, version, or measurements")
    for metric in measurement["metrics"]:
        if not isinstance(metric["name"], str) or not metric["name"]:
            raise ValueError("Missing parity metric name")
        if any(type(metric[key]) not in (int, float) or not math.isfinite(metric[key])
               or metric[key] < 0 for key in ("value", "tolerance")):
            raise ValueError(f"Invalid parity result for {metric['name']}")
    return measurement


def _witness_cases(xml: Path) -> dict[str, list[dict]]:
    """Include explicit failures and portable numerical metadata from JUnit."""
    from xml.etree import ElementTree

    cases = {}
    for case in ElementTree.parse(xml).iterfind(".//testcase"):
        module = case.get("file", "")
        testcase = case.get("name", "")
        function = testcase.split("[", 1)[0]
        key = f"{module}:{function}"
        measurements = [
            _witness_measurement(entry.attrib["value"])
            for entry in case.findall("./properties/property[@name='n4m_case']")
        ]
        failure = case.find("failure")
        error = case.find("error")
        skipped = case.find("skipped")
        reason = next(
            (entry.get("message", "") for entry in (failure, error, skipped) if entry is not None),
            None,
        )
        status = "pass"
        if failure is not None or any(
            metric["value"] > metric["tolerance"]
            for measurement in measurements for metric in measurement["metrics"]
        ):
            status = "fail"
        elif error is not None or skipped is not None:
            status = "missing_or_failed"
        for measurement in measurements:
            measurement.update(test_case=testcase, status=status, reason=reason)
        cases.setdefault(key, []).append({
            "status": status, "reason": reason, "test_case": testcase, "measurements": measurements,
        })
    return cases


# These parametrized functions use the catalog id as the first case field.
# One failing or missing method must not be attributed to every sibling.
_METHOD_CASES = {
    "test_adapter_matches_its_declared_status",
    "test_partial_output_reference",
    "test_published_diagnostic",
    "test_published_profile",
}


def _profile_cases(cases: dict, method: str, test: str) -> list[dict]:
    selected = cases.get(test, [])
    function = test.split(":")[-1]
    if function not in _METHOD_CASES:
        return selected
    return [case for case in selected
            if case["test_case"].partition("[")[2].split("/")[0].rstrip("]") == method]


def _profile_runtime(node: str) -> tuple[str, str]:
    """Select the pinned interpreter and optional separate R library for a case."""
    import sys

    suite = Path(node.split("::")[0]).stem
    python = sys.executable
    r_lib = ""
    if suite in {"test_s17a_published", "test_published_diagnostics"}:
        r_lib = os.getenv("CAMPAIGN_R_MDAT016_LIBS", "")
    if suite == "test_registry_reference_adapters" and "::test_ikpls" in node:
        python = os.getenv("N4M_IKPLS6_PYTHON", python)
    elif suite in {
        "test_augmentation_attestation", "test_registry_qualification", "test_stock_fanova",
        "test_hosted_reference", "test_registry_reference_adapters",
    }:
        python = os.getenv("N4M_REGISTRY_PYTHON", python)
    elif node.endswith("::test_weighted_ikpls") or "/python-ikpls/" in node:
        python = os.getenv("N4M_IKPLS_PYTHON", python)
    elif suite in {
        "test_aom_pls_da", "test_aom_ridge_classifier", "test_training_projections",
        "test_paired_bootstrap", "test_koopman_pls",
    } or (suite == "test_model_references" and node.partition("[")[2].split("/")[0] in {
        "diagnostics.classification_metrics", "augmentation.scattering.instrument_broaden",
    }):
        python = os.getenv("N4M_CURRENT_REFERENCES_PYTHON", os.getenv("CAMPAIGN_PYTHON", python))
    elif "models.transfer.di_pls/" in node:
        python = os.getenv("CAMPAIGN_DIPLS_PYTHON", python)
    elif "imgaug" in node or "random_x_op" in node:
        python = os.getenv("CAMPAIGN_IMGAUG_PYTHON", python)
    elif "models.multiblock.on_pls/" in node or (
        suite == "test_s17a_published" and any(method in node for method in (
            "derivatives.derivate/", "derivatives.first_derivative/", "resampling.crop/",
            "resampling.range_discretizer/", "scatter.area_normalization/",
        ))
    ):
        python = os.getenv("CAMPAIGN_NUMPY126_PYTHON", python)
    elif suite in {
        "test_model_references", "test_published_diagnostics", "test_published_references_alignment",
        "test_published_references_baselines", "test_published_references_splitters",
        "test_published_references_orthogonalization",
        "test_published_spectral_augmentation", "test_s17a_published", "test_s20b_published",
        "test_shap_exact_reference", "test_stochastic_augmentation_references",
        "test_stochastic_defect_references",
    }:
        python = os.getenv("CAMPAIGN_PYTHON", python)
    return python, r_lib


def _profile_batches(nodes: list[str], env: dict[str, str]) -> dict[tuple[str, str], list[str]]:
    """Expand multi-runtime functions before assigning each case exactly once."""
    import sys

    split = [node for node in nodes if Path(node.split("::")[0]).stem in {
        "test_s17a_published", "test_model_references", "test_published_spectral_augmentation",
        "test_stochastic_augmentation_references",
    }]
    if split:
        result = subprocess.run(
            [env.get("CAMPAIGN_PYTHON", sys.executable), "-m", "pytest", "-q",
             "--collect-only", f"--rootdir={REPO}", *split],
            cwd=REPO, check=True, stdout=subprocess.PIPE, text=True, timeout=180, env=env,
        )
        expanded = [line.strip() for line in result.stdout.splitlines()
                    if line.partition("[")[0] in split]
        if {node.partition("[")[0] for node in expanded} != set(split) or len(set(expanded)) != len(expanded):
            raise ValueError("Missing or repeated parametrized scientific witnesses")
        nodes = sorted(set(nodes) - set(split)) + expanded
    batches = {}
    for node in nodes:
        batches.setdefault(_profile_runtime(node), []).append(node)
    return batches


def declared_python_results(junit_path: Path | None = None, *, include_baseline: bool = False,
                            primary_out: Path | None = None, revision: str | None = None) -> list[dict]:
    """Run the exact owner-declared Python scientific witness functions."""
    import sys
    import tempfile
    from xml.etree import ElementTree

    import yaml

    from benchmarks.cross_binding.qualify_dedicated_bindings import OPTIONAL_BACKENDS

    accepted = {"analytic_witness", "analytic_original", "independent_reference", "frozen_output", "self_regression"}
    declarations = []
    baseline = set((REPO / "catalog/baseline_1_5_2_method_ids.txt").read_text().split())
    for path in sorted((REPO / "catalog/methods").glob("*.yaml")):
        method = yaml.safe_load(path.read_bytes())
        if method["method_id"] in OPTIONAL_BACKENDS:
            continue
        for profile in method.get("parity", {}).get("profiles", []):
            test = profile.get("test", "")
            required_benchmark = (
                (include_baseline or method["method_id"] not in baseline)
                and test.startswith("benchmarks/cross_binding/tests/")
                and profile["kind"] != "self_regression"
            )
            if (test.startswith("bindings/python/tests/") or required_benchmark) and profile["kind"] in accepted:
                fixtures = method["parity"].get("fixtures", [])
                declarations.append((method["method_id"], profile, fixtures))
    if not declarations:
        return [{"status": "suite_error", "reason": "no declared Python scientific witnesses"}]
    nodes = sorted({profile["test"].replace(":", "::", 1) for _, profile, _ in declarations})
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(REPO / "bindings/python/src"), os.environ.get("PYTHONPATH", "")]
    )}
    batches = _profile_batches(nodes, env)
    with tempfile.TemporaryDirectory() as work:
        xml = junit_path if junit_path is not None else Path(work) / "declared.xml"
        plugin = []
        if primary_out is not None:
            plugin = ["-p", "benchmarks.cross_binding.family_primaries"]
            env["N4M_FAMILY_INPUTS"] = work
        suites = ElementTree.Element("testsuites")
        exit_code = 0
        for index, ((interpreter, r_lib), selected) in enumerate(batches.items()):
            receipt = Path(work) / f"declared-{index}.xml"
            result = subprocess.run(
                [interpreter, "-m", "pytest", "-q", "-o", "junit_family=xunit1",
                 f"--rootdir={REPO}", f"--junitxml={receipt}", *plugin, *selected],
                cwd=REPO, check=False, capture_output=True, text=True, timeout=1800,
                env={**env, "R_LIBS": r_lib} if r_lib else env,
            )
            if result.returncode or not receipt.exists():
                sys.stderr.write(result.stdout + result.stderr)
                exit_code = result.returncode or 1
            if receipt.exists():
                suites.extend(ElementTree.parse(receipt).getroot())
        ElementTree.ElementTree(suites).write(xml)
        cases = _witness_cases(xml)
        rows = []
        if primary_out is not None and not exit_code:
            from benchmarks.cross_binding.family_primaries import measure

            rows.extend(measure(Path(work), primary_out, revision))

    for method, profile, fixtures in declarations:
        tested = _profile_cases(cases, method, profile["test"])
        status = "missing_or_failed"
        if tested:
            statuses = {case["status"] for case in tested}
            status = ("fail" if "fail" in statuses
                      else "missing_or_failed" if "missing_or_failed" in statuses
                      else "native_invariant" if profile["kind"] == "self_regression"
                      else "pass")
        row = {
            "method": method, "operation": profile["operation"],
            "scenario": {"id": profile["id"], "description": profile["scenario"]},
            "source_kind": profile["kind"], "test": {"path": profile["test"]},
            "witness": profile["reference"], "metric": profile["metric"],
            "expected_output": profile["output"], "timing": None,
            "status": status,
        }
        if measured := [item for case in tested for item in case["measurements"]]:
            row["measurements"] = measured
        if failures := [case["reason"] or case["test_case"] for case in tested if case["status"] != "pass"]:
            row["failures"] = failures
        if profile["kind"] == "frozen_output" and fixtures:
            row["fixtures"] = [fixture_metadata(Path(path)) for path in fixtures]
            if len(fixtures) == 1:
                row["fixture"] = row["fixtures"][0]
        rows.append(row)
    if exit_code:
        rows.append({"status": "suite_error", "exit_code": exit_code})
    return rows


def append_live_spectral_supplements(receipt: Path, supplements: list[Path]) -> None:
    """Combine measured scenario cells from the same native build and producer."""
    base = json.loads(receipt.read_bytes())
    excluded = {"cells", "diagnostic_reference_sources"}
    metadata = {key: value for key, value in base.items() if key not in excluded}
    ids = {row["scenario"]["id"] for row in base["cells"]}
    reference_sources = base["diagnostic_reference_sources"]
    for directory in supplements:
        component = directory / receipt.name
        added = json.loads(component.read_bytes())
        if {key: value for key, value in added.items() if key not in excluded} != metadata:
            raise ValueError(f"{component}: the spectral producer or native build differs")
        for source, digest in added["diagnostic_reference_sources"].items():
            if reference_sources.setdefault(source, digest) != digest:
                raise ValueError(f"{component}: the diagnostic reference source differs: {source}")
        for row in added["cells"]:
            scenario_id = row["scenario"]["id"]
            if scenario_id in ids:
                raise ValueError(f"{component}: repeated scenario {scenario_id}")
            ids.add(scenario_id)
            base["cells"].append(row)

    for directory in supplements:
        arrays = directory / "arrays"
        for source in arrays.rglob("*"):
            if not source.is_file():
                continue
            destination = receipt.parent / "arrays" / source.relative_to(arrays)
            if destination.exists():
                if destination.read_bytes() != source.read_bytes():
                    raise ValueError(f"{source}: the array differs from the previously measured array")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    temporary = receipt.with_suffix(".tmp")
    temporary.write_text(json.dumps(base, indent=2, allow_nan=False) + "\n")
    temporary.replace(receipt)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preset", default="dev-release")
    parser.add_argument("--crosswalk", type=Path)
    parser.add_argument("--live-spectral-python", type=Path,
                        help="Interpreter from the separate live spectral reference environment")
    parser.add_argument("--live-spectral-supplement", type=Path, action="append", default=[],
                        help="Directory holding a separately measured live-spectral-v1.json and its arrays; repeat as needed")
    parser.add_argument("--include-baseline", action="store_true",
                        help="Also run the historical benchmark profiles in the release sweep")
    parser.add_argument("--python-junit", type=Path, help="Keep the declared Python witness test report")
    args = parser.parse_args()
    spectral = args.out / "live-spectral-v1.json"
    if args.live_spectral_supplement and args.live_spectral_python is None and not spectral.is_file():
        parser.error("--live-spectral-supplement requires a live-spectral-v1.json in --out or --live-spectral-python")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.crosswalk is None:
        import sys
        import tempfile

        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "crosswalk.json"
            subprocess.run(
                [sys.executable, "catalog/scripts/render_profile_crosswalk.py", "--output", output],
                cwd=REPO, check=True, capture_output=True, timeout=120,
            )
            crosswalk = json.loads(output.read_bytes())
    else:
        crosswalk = json.loads(args.crosswalk.read_bytes())
    release_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    rows = [*spectral_results(args.out), *adjustment_results(args.out), *native_results(args.preset, crosswalk),
            *selector_results(), *declared_python_results(args.python_junit, include_baseline=args.include_baseline,
                                                               primary_out=args.out if args.include_baseline else None,
                                                               revision=release_sha)]
    if args.include_baseline:
        rows.append(rolling_ball_result())
    if args.live_spectral_python is not None:
        previous = spectral.stat().st_mtime_ns if spectral.is_file() else None
        measured = subprocess.run(
            [str(args.live_spectral_python.absolute()), "-m",
             "benchmarks.cross_binding.spectral_live_evidence", "--out", str(args.out.resolve())],
            cwd=REPO, check=False,
        )
        if (measured.returncode not in (0, 1) or not spectral.is_file()
                or spectral.stat().st_mtime_ns == previous):
            raise RuntimeError(f"Live spectral evidence did not run (exit {measured.returncode})")
    if args.live_spectral_supplement:
        append_live_spectral_supplements(spectral, args.live_spectral_supplement)
    if args.live_spectral_python is not None or args.live_spectral_supplement:
        rows.extend(json.loads(spectral.read_bytes())["cells"])
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True))
    payload = {"schema_version": 1, "release_sha": release_sha, "source_dirty": dirty, "host": execution_host(), "cells": rows}
    (args.out / "family-evidence-v1.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(Counter(row["status"] for row in rows))
    return int(any(row["status"] not in {"pass", "native_invariant", "expected_refusal"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
