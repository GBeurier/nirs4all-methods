"""Qualify MB-PLS fit and prediction on identical held-out scenarios."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.qualification_scenarios import Scenario, generate
from benchmarks.cross_binding.qualify_compute_variants import (
    VARIANTS,
    environment,
    linked_libraries,
)
from benchmarks.cross_binding.qualify_predict import (
    REPO,
    decode_native_response,
    digest,
    native_request,
    rmse,
    store_array,
)
from benchmarks.cross_binding.qualify_predict import timing as prediction_timing
from benchmarks.cross_binding.replay_evidence import read_output
from benchmarks.parity_timing._comparator import reference_parity
from benchmarks.parity_timing.registry import (
    R_PACKAGE_VERSIONS,
    get_method,
    iter_reference_factories,
    reference_id,
)

ARTIFACT = "mb-pls-r-heldout-evidence-v1.json"
EQUAL_BLOCK_METHOD = "models.multiblock.mb_pls"
EQUAL_BLOCK_EXTERNAL_NOTE = "multiblock::mbpls defaults are the declared operation"
CATALOG_IDS = {
    "mb_pls": "models.multiblock.mb_pls",
    "mb_pls_standardized_simpls": "models.multiblock.mb_pls_standardized_simpls",
}
PRESET = "mbanalysis_2_1_1"
NATIVE = "native_c_abi"
BINDING = "registry_pls4all"
FIT_SYMBOL = "n4m_estimators_mb_pls_fit"
PREDICT_SYMBOL = "n4m_model_predict"
NATIVE_TIMING_SCOPE = "C ABI MB-PLS fit, affine predictor promotion and held-out prediction"
BINDING_ROUTES = {
    "python": "Python", "r": "R", "js_wasm": "JS/WASM", "octave": "Octave",
    "rust_linked": "Rust", "rust_dynamic": "Rust",
}
DESIGNS = ((80, 61, 3, 1, "normal", 612), (73, 31, 3, 2, "student_t", 2953),
           (60, 10, 1, 1, "bounded_uniform", 9811))


def timing(started: int, measurement_source: str, scope: str) -> dict | None:
    if measurement_source == "ci":
        return None
    return {"unit": "ms", "value": (perf_counter_ns() - started) / 1e6,
            "scope": scope,
            "statistic": "single", "sample_count": 1, "warmup_included": False}


def valid_timing_summary(record: dict, scope: str) -> bool:
    """Recalculate the displayed duration and dispersion from recorded samples."""
    warmup = record["warmup_ms"]
    samples = record["samples"]
    return (
        bool(samples)
        and all(math.isfinite(value) and value > 0 for value in (warmup, *samples))
        and record == prediction_timing([warmup, *samples], scope)
    )


def scenarios():
    for key in CATALOG_IDS:
        for n, p, blocks, q, distribution, seed in DESIGNS:
            for k in (1, 3):
                yield Scenario(f"{key}-{distribution}-seed{seed}-components{k}-v1",
                               key, n, p, q, k, distribution, seed), blocks


def paired_data(scenario: Scenario) -> dict[str, np.ndarray]:
    x = generate(scenario)
    width = scenario.features
    scale = np.linspace(0.35, 4.0, width)
    offset = np.linspace(-4.0, 3.5, width)
    x["x_train"] = x["x_train"] * scale + offset
    x["x_eval"] = x["x_eval"] * scale + offset + 2.0
    return x


def block_widths(features: int, n_blocks: int) -> list[int]:
    width, tail = divmod(features, n_blocks)
    return [width] * (n_blocks - 1) + [width + tail]


def standalone_runs(
    scenario: Scenario, inputs: dict, widths: list[int], binaries: dict[str, Path], repeats: int,
) -> dict:
    header, _, matrices = native_request(scenario, inputs, repeats).partition("\n")
    partition = " ".join(map(str, (len(widths), *widths)))
    request = f"{header}\n{partition}\n{matrices}"
    runs = {}
    for key, variant in VARIANTS.items():
        binary = binaries[key]
        env = environment(variant)
        # Each endpoint's RUNPATH selects its own libn4m. Retain external
        # runtime paths while excluding overrides for another Methods build.
        if "LD_LIBRARY_PATH" in env:
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                entry for entry in env["LD_LIBRARY_PATH"].split(os.pathsep)
                if not any(Path(entry).glob("libn4m.so*"))
            )
        library, linkage = linked_libraries(binary, env)
        completed = subprocess.run(
            [binary], input=request, text=True, capture_output=True, timeout=180, env=env, check=False,
        )
        if completed.returncode:
            raise ValueError(f"{scenario.id}/{key}: {completed.stderr.strip()}")
        output, runtime = decode_native_response(completed.stdout, inputs)
        runtime["timing"]["scope"] = NATIVE_TIMING_SCOPE
        runs[key] = (output, {
            **runtime, "library": variant.name, "language": "C++", "kind": "native",
            "versions": {"libn4m": runtime["version"]},
            "native_library_sha256": digest(library.read_bytes()),
            "endpoint_sha256": digest(binary.read_bytes()), "linked_libraries": linkage,
            "fit_symbol": FIT_SYMBOL,
        })
    return runs


def score(output: np.ndarray, target: np.ndarray) -> dict:
    return {"metric": "heldout_rmse", "unit": "synthetic target units",
            "sample_count": len(target), "target_count": target.shape[1],
            "value": rmse(output, target)}


def comparison(left: str, right: str, outputs: dict, tolerance: float | None) -> dict:
    result = reference_parity(outputs[left], outputs[right], tolerance or 1e-8)
    return {
        "left": left, "right": right, "metric": "rmse_rel",
        "value": result.rmse_rel, "rmse_abs": result.rmse_abs,
        "direction": "lower_is_better", "tolerance": tolerance,
        "status": ("invalid_output" if result.note else "related_comparison" if tolerance is None
                   else "pass" if result.ok else "divergence"),
    }


def profile_comparison(scenario, widths, left, right, outputs, tolerance, reference):
    """Keep the original limit on both arms and identify only known procedure differences."""
    edge = comparison(left, right, outputs, tolerance)
    if right != reference or left == PRESET or edge["status"] != "divergence":
        return edge
    if scenario.method == "mb_pls" and len(set(widths)) > 1:
        reason = "mbpls-mbanalysis-block-width"
    elif (scenario.method == "mb_pls_standardized_simpls"
          and scenario.targets > 1 and scenario.components > 1):
        reason = "mbpls-standardized-mbanalysis-deflation"
    else:
        return edge
    return {**edge, "status": "reference_variant", "register_id": reason}


def qualify(
    method, scenario: Scenario, n_blocks: int, out: Path, measurement_source: str,
    binaries: dict[str, Path], repeats: int,
    binding_runner=None,
) -> dict:
    import pls4all
    from pls4all._ffi import lib

    x = paired_data(scenario)
    params = {"n_components": scenario.components, "n_blocks": n_blocks,
              "standardized": method.cell_params["standardized"]}
    widths = block_widths(scenario.features, n_blocks)
    runs = standalone_runs(scenario, x, widths, binaries, repeats)
    if binding_runner:
        runs.update(binding_runner(scenario, x, params))
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        ctx.num_threads = 1
        start = perf_counter_ns()
        with method.pls4all_fn(ctx, cfg, x["x_train"], x["y_train"], **params) as fit:
            predicted = x["x_eval"] @ fit.matrix("coefficients") + fit.matrix("intercept")
        runs[BINDING] = (predicted, {
            "status": "measured", "language": "Python", "kind": "pls4all_binding",
            "build_slot": "dev-release", "requested_threads": 1,
            "versions": {"libn4m": lib.n4m_get_version_string().decode()},
            "native_library_sha256": digest(Path(lib._name).read_bytes()),
            "library_revision": lib.n4m_get_git_revision().decode(),
            "timing": timing(start, measurement_source, "Fit and held-out prediction in a loaded Methods binding"),
        })
    from benchmarks.cross_binding.mb_pls_binding_routes import python_binding_run

    prediction, metadata = python_binding_run(scenario, x, params, repeats, preset=PRESET)
    runs[PRESET] = (prediction, {
        **metadata, "kind": "binding", "preset": PRESET, "library": f"n4m · {PRESET}",
        "timing": metadata["timing"] if measurement_source == "local" else None,
    })
    reference_notes = {}
    diagnostics = []
    canonical = None
    for index, (role, factory) in enumerate(iter_reference_factories(method)):
        reference = factory(**params)
        backend = "ref_" + reference_id(reference.library_name, reference.language)
        if index == 0:
            canonical = backend
        start = perf_counter_ns()
        reference.fit(x["x_train"], x["y_train"])
        expected = reference.predict(x["x_eval"])
        scope = ("Fit and held-out prediction through Rscript, including process startup and I/O"
                 if reference.language == "R" else "Fit and held-out prediction in a loaded Python driver")
        elapsed = timing(start, measurement_source, scope)
        package_version = reference.library_version
        runtime = None
        if reference.language == "R":
            package_version = R_PACKAGE_VERSIONS[reference.library_name.lower()]
            runtime = "R " + R_PACKAGE_VERSIONS["base"]
        runs[backend] = (expected, {
            "status": "measured", "kind": "external", "language": reference.language,
            "version": package_version, "timing": elapsed,
            "versions": {"reference_library": reference.library_name, "reference_role": role,
                         "reference_profile": reference.profile_label, "runtime": runtime},
        })
        reference_notes[backend] = reference.notes
        if index != 0:
            diagnostics.append(backend)
    outputs = {key: output for key, (output, _) in runs.items()}
    for key, output in outputs.items():
        if output.shape != x["y_eval"].shape or not np.isfinite(output).all():
            raise ValueError(f"{scenario.id}/{key}: invalid held-out outputs")
    operands = {
        key: {**meta, "output": store_array(out, output), "score": score(output, x["y_eval"])}
        for key, (output, meta) in runs.items()
    }
    comparisons = []
    for key, operand in operands.items():
        if operand["kind"] == "external":
            continue
        comparisons.append(profile_comparison(
            scenario, widths, key, canonical, outputs, method.rmse_rel_tol, canonical,
        ))
        if key not in (NATIVE, PRESET):
            comparisons.append(comparison(key, NATIVE, outputs, method.rmse_rel_tol))
    for backend in diagnostics:
        comparisons.append(comparison(NATIVE, backend, outputs, None))
    for edge in comparisons:
        if edge["right"] in reference_notes:
            edge["reason"] = reference_notes[edge["right"]]
    return {"method": method.name, "catalog_id": CATALOG_IDS[method.name], "operation": "fit_predict",
            "scenario": {"id": scenario.id, "profile_label": method.profile_label,
                         "rows": scenario.train_rows, "features": scenario.features, "seed": scenario.seed,
                         "parameters": params, "block_widths": widths, "distribution": scenario.distribution,
                         "fit_scope": "disjoint calibration and prediction rows",
                         "inputs": {name: store_array(out, value) for name, value in x.items()}},
            "status": ("pass" if all(edge["status"] in {"pass", "related_comparison", "reference_variant"}
                                     for edge in comparisons) else "divergence"),
            "canonical_reference": canonical,
            "operands": operands, "comparisons": comparisons}


def verify(
    path: Path, revision: str, native_sha: str | None, binaries: dict[str, tuple[str, str]],
    *, wasm_sha: str,
) -> list[str]:
    """Replay both MB-PLS profiles and each measured R/Python comparator."""
    try:
        data = json.loads(path.read_bytes())
        if (data.get("schema_version") != 1 or data.get("profile") != "mb-pls-r-heldout-v1"
                or data.get("release_sha") != revision or data.get("source_dirty") is not False
                or not native_sha or data.get("native_library_sha256") != native_sha):
            raise ValueError("required clean source revision and portable native digest")
        if set(binaries) != VARIANTS.keys() or binaries[NATIVE][0] != native_sha or not wasm_sha:
            raise ValueError("required verified C ABI library and endpoint inventory")
        expected = {scenario.id: (scenario, blocks) for scenario, blocks in scenarios()}
        actual = {row["scenario"]["id"]: row for row in data["cells"]}
        if actual.keys() != expected.keys() or len(actual) != len(data["cells"]):
            raise ValueError("missing or duplicate held-out scenarios")
        metadata = json.loads((REPO / "docs/_extras/method_truth_sources.json").read_bytes())["methods"]
        for ident, (scenario, n_blocks) in expected.items():
            row = actual[ident]
            method = get_method(scenario.method)
            inputs = paired_data(scenario)
            case = row["scenario"]
            declared = {"ref_" + info["id"]: info for info in metadata[method.name].values()}
            reference = next(backend for backend, info in declared.items()
                             if info.get("comparison") != "diagnostic")
            params = {"n_components": scenario.components, "n_blocks": n_blocks,
                      "standardized": method.cell_params["standardized"]}
            if (row["method"] != method.name or row["catalog_id"] != CATALOG_IDS[method.name] or row["operation"] != "fit_predict"
                    or row["canonical_reference"] != reference or row["status"] != "pass"
                    or case["rows"] != scenario.train_rows or case["features"] != scenario.features
                    or case["seed"] != scenario.seed or case["distribution"] != scenario.distribution
                    or case["profile_label"] != method.profile_label
                    or case["fit_scope"] != "disjoint calibration and prediction rows"
                    or case["parameters"] != params
                    or case["block_widths"] != block_widths(scenario.features, n_blocks)
                    or case["inputs"].keys() != inputs.keys()
                    or any(not np.allclose(read_output(path.parent, case["inputs"][key]), value,
                                           rtol=1e-13, atol=1e-12) for key, value in inputs.items())):
                raise ValueError(f"{ident}: held-out input or profile mismatch")
            operands = row["operands"]
            non_reference = VARIANTS.keys() | {BINDING} | BINDING_ROUTES.keys()
            if operands.keys() != (declared.keys() | non_reference | {PRESET}):
                raise ValueError(f"{ident}: incomplete native, binding or independent operand inventory")
            outputs = {}
            for key, operand in operands.items():
                output = read_output(path.parent, operand["output"])
                if (operand["status"] != "measured" or output.shape != inputs["y_eval"].shape
                        or not np.isfinite(output).all()):
                    raise ValueError(f"{ident}/{key}: invalid held-out outputs")
                recorded = operand["score"]
                expected_score = score(output, inputs["y_eval"])
                if (any(recorded.get(field) != value for field, value in expected_score.items()
                        if field != "value")
                        or not math.isclose(recorded["value"], expected_score["value"], rel_tol=1e-13)):
                    raise ValueError(f"{ident}/{key}: held-out score does not replay")
                outputs[key] = output
            for key, variant in VARIANTS.items():
                operand = operands[key]
                library_sha, endpoint_sha = binaries[key]
                flags = f";blas={variant.blas};openmp={variant.openmp};cuda=0"
                resolved = [entry["sha256"] for entry in operand["linked_libraries"]
                            if entry["soname"].startswith("libn4m.so")]
                if not valid_timing_summary(operand["timing"], NATIVE_TIMING_SCOPE):
                    raise ValueError(f"{ident}/{key}: native timing summary does not replay")
                if (operand["kind"] != "native" or operand["language"] != "C++"
                        or operand["fit_symbol"] != FIT_SYMBOL
                        or operand["predict_symbol"] != PREDICT_SYMBOL
                        or operand["library_revision"] != revision
                        or operand["native_library_sha256"] != library_sha
                        or operand["endpoint_sha256"] != endpoint_sha
                        or resolved != [library_sha]
                        or not operand["build_capabilities"].endswith(flags)
                        or operand["effective_threads"] != variant.threads):
                    raise ValueError(f"{ident}/{key}: mismatched C ABI build or execution")
            binding = operands[BINDING]
            if (binding["kind"] != "pls4all_binding" or binding["language"] != "Python"
                    or binding["library_revision"] != revision
                    or binding["native_library_sha256"] != native_sha):
                raise ValueError(f"{ident}: Python binding differs from the portable native library")
            if operands[PRESET].get("preset") != PRESET:
                raise ValueError(f"{ident}: missing MBAnalysis preset")
            for key, language in {**BINDING_ROUTES, PRESET: "Python"}.items():
                operand = operands[key]
                if (operand["kind"] != "binding" or operand["language"] != language
                        or operand["library_revision"] != revision):
                    raise ValueError(f"{ident}/{key}: wrong binding route or source revision")
                timing_data = operand["timing"]
                if data["host"]["measurement_source"] == "local":
                    scope = ("Python generic role fit and held-out prediction" if key in ("python", PRESET)
                             else f"{key} binding fit and predict")
                    if not timing_data or not valid_timing_summary(timing_data, scope):
                        raise ValueError(f"{ident}/{key}: binding timing summary does not replay")
                elif timing_data is not None:
                    raise ValueError(f"{ident}/{key}: unexpected hosted binding timing")
                if key == "js_wasm":
                    if operand["wasm_sha256"] != wasm_sha:
                        raise ValueError(f"{ident}/{key}: wrong WASM module")
                elif operand["native_library_sha256"] != native_sha:
                    raise ValueError(f"{ident}/{key}: wrong portable native binary")
                if key.startswith("rust_") and operand["linkage"] != key.removeprefix("rust_"):
                    raise ValueError(f"{ident}/{key}: wrong Rust linkage")
            for backend, info in declared.items():
                operand = operands[backend]
                versions = operand["versions"]
                if (operand["kind"] != "external" or versions["reference_library"] != info["library"]
                        or versions["reference_role"] != info["role"]
                        or operand["language"].lower() != info["language"].lower()
                        or operand["version"].replace("-", ".") != info["version"].replace("-", ".")
                        or (info["language"].lower() == "r" and versions["runtime"] != "R 4.3.3")):
                    raise ValueError(f"{ident}/{backend}: unqualified independent reference")
            expected_edges = {(key, reference): method.rmse_rel_tol for key in non_reference | {PRESET}}
            expected_edges.update({(key, NATIVE): method.rmse_rel_tol for key in non_reference - {NATIVE}})
            expected_edges.update({(NATIVE, key): None for key in declared.keys() - {reference}})
            comparisons = {(edge["left"], edge["right"]): edge for edge in row["comparisons"]}
            if comparisons.keys() != expected_edges.keys() or len(comparisons) != len(row["comparisons"]):
                raise ValueError(f"{ident}: missing or duplicate comparisons")
            for (left, right), tolerance in expected_edges.items():
                edge = comparisons[left, right]
                replayed = profile_comparison(
                    scenario, case["block_widths"], left, right, outputs, tolerance, reference,
                )
                if (replayed["status"] not in {"pass", "related_comparison", "reference_variant"}
                        or edge.get("register_id") != replayed.get("register_id")
                        or any(edge[field] != replayed[field]
                               for field in ("metric", "status", "direction", "tolerance"))
                        or not math.isclose(edge["value"], replayed["value"], rel_tol=1e-13)
                        or not math.isclose(edge["rmse_abs"], replayed["rmse_abs"], rel_tol=1e-13)):
                    raise ValueError(f"{ident}/{left}/{right}: numerical comparison does not replay")
        return []
    except (OSError, KeyError, TypeError, ValueError, StopIteration) as error:
        return [str(error)]


def main() -> int:
    from pls4all._ffi import lib

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    for flag in ("portable", "blas", "openmp", "blas-openmp"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--rust-linked", type=Path, required=True)
    parser.add_argument("--rust-dynamic", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    binaries = dict(zip(VARIANTS, (args.portable, args.blas, args.openmp, args.blas_openmp), strict=True))
    host = execution_host()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO))
    if lib.n4m_get_git_revision().decode() != revision:
        raise ValueError("The MB-PLS release profile requires a native build from this checkout")
    from benchmarks.cross_binding.mb_pls_binding_routes import binding_runs

    def binding_runner(case, inputs, params):
        return binding_runs(case, inputs, params, repeats=args.samples,
                            rust={"rust_linked": args.rust_linked, "rust_dynamic": args.rust_dynamic},
                            measurement_source=host["measurement_source"])

    rows = [qualify(get_method(case.method), case, blocks, args.out, host["measurement_source"],
                    binaries, args.samples, binding_runner)
            for case, blocks in scenarios()]
    report = {"schema_version": 1, "release_sha": revision, "source_dirty": dirty,
              "profile": "mb-pls-r-heldout-v1", "host": host,
              "native_library_sha256": digest(Path(lib._name).read_bytes()), "cells": rows}
    (args.out / ARTIFACT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    passed = sum(row["status"] == "pass" for row in rows)
    print(f"{passed}/{len(rows)} MB-PLS held-out profiles passed")
    return int(passed != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
