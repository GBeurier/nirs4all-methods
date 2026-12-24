"""Fresh CLI operands and anchored projection for the qualification driver."""

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
from campaign import (
    ARCHIVE,
    ROOT,
    SMOKE,
    WASM,
    library,
    module,
    read,
    runner,
    runtime,
    sha,
    write,
)

from benchmarks.cross_binding import fixture_domain, reference_model
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.qualification_validation import (
    POLICY,
    observation_fields,
    score_output,
)
from benchmarks.cross_binding.report_anchored_campaign import VERSION, project_scope

HOST = execution_host()
CLI_ONLY = "Phase 2 will execute and attest a separate SDK recipe."


def document(cases=(), gaps=(), **extra):
    return {"cases": list(cases), "gaps": list(gaps), **extra}


def fixture(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        values = np.ascontiguousarray(array, dtype="<f8")
        digest.update(json.dumps(values.shape).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def source_version():
    """Version that a build of this checkout reports: `X.Y.Z+abi.A.B.C`."""
    header = (ROOT / "cpp/include/n4m/n4m_version.h").read_text()
    numbers = [
        re.search(rf"define N4M_{kind}_VERSION_{part}\s+(\d+)", header)[1]
        for kind in ("PROJECT", "ABI")
        for part in ("MAJOR", "MINOR", "PATCH")
    ]
    return ".".join(numbers[:3]) + "+abi." + ".".join(numbers[3:])


def elapsed(fn, *args, **kwargs):
    started = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - started) * 1000


def fields(outputs):
    return [
        {
            "name": name,
            "dtype": array.dtype.name,
            "shape": list(array.shape),
            "values": array.tolist(),
        }
        for name, value in outputs.items()
        if (array := np.asarray(value)).dtype.kind in "biuf"
    ]


def observation(identifier, role, implementation, language, output, ms, **kwargs):
    return {
        "id": identifier,
        "mode": "cli",
        "role": role,
        "implementation": implementation,
        "language": language,
        "output": output,
        "elapsed_ms": ms,
        "timing_scope": kwargs.pop("timing_scope", "CLI call plus output capture"),
        **kwargs,
    }


def native_run(output, ms, profile="dev-release", baseline="dev-release", **metadata):
    return observation(
        f"cli-cpp-{profile}",
        "native" if profile == baseline else "variant",
        "n4m C++",
        "C++",
        output,
        ms,
        build=profile,
        native_library_sha256=sha(library(profile)),
        **metadata,
    )


def case(
    method,
    scenario,
    digest,
    revision,
    runs,
    gaps=(),
    *,
    fit=None,
    comparisons=None,
    **extra,
):
    return {
        "method": method,
        "scenario": scenario,
        "fixture_sha256": digest,
        "fixture_domain": fixture_domain.classify(fit),
        "revision": revision,
        "host": HOST,
        "runs": {"cli": runs, "sdk": []},
        "comparisons": edges(method, runs) if comparisons is None else comparisons,
        "gaps": list(gaps),
        **extra,
    }


def edges(method, runs):
    anchor = next((run for run in runs if run["role"] == "native"), None)
    if anchor is None:
        return []
    result = []
    for other in runs:
        if other is anchor:
            continue
        left, right = (
            (anchor, other) if other["role"] == "reference" else (other, anchor)
        )
        result.extend(field_edges(method, left, right))
    return result


def field_edges(method, left, right):
    common = (
        observation_fields(left["output"]).keys()
        & observation_fields(right["output"]).keys()
    )
    if common:
        return [edge(method, left, right, metric) for metric in sorted(common)]
    return [
        {
            "mode": "cli",
            "left": left["id"],
            "right": right["id"],
            "metric": "Output contract",
            "atol": 0,
            "delta": None,
            "status": "fail",
            "validation": {
                "rule": "output-contract",
                "reason": "The outputs have no common fields",
            },
            "timing_paired": False,
        }
    ]


def edge(method, left, right, metric):
    if left["role"] in ("variant", "binding") and right["role"] == "native":
        from benchmarks.cross_binding.qualification_validation import COORDINATES

        actual, expected = (
            observation_fields(run["output"]).get(metric, {}) for run in (left, right)
        )
        if "values" in actual and "values" in expected:
            a, b = (
                np.asarray(block["values"], dtype=float) for block in (actual, expected)
            )
            # The floating-point budget has no denominator on undefined
            # outputs. Test the returned structure and non-finite pattern,
            # without treating an undefined value as a scientific match.
            empty_persistence = (
                method == "diagnostics.hdbscan"
                and metric == "persistence"
                and not b.size
            )
            if (b.size and not np.isfinite(b).any()) or empty_persistence:
                same_shape = (
                    actual.get("shape") == expected.get("shape") and a.size == b.size
                )
                same_axes = all(actual.get(k) == expected.get(k) for k in COORDINATES)
                invalid = int(not (same_shape and same_axes))
                if not invalid:
                    identical = (a.ravel() == b.ravel()) | (
                        np.isnan(a.ravel()) & np.isnan(b.ravel())
                    )
                    invalid = int(np.count_nonzero(~identical))
                return dict(
                    mode="cli",
                    left=left["id"],
                    right=right["id"],
                    metric=f"Nonfinite output mismatches · {metric}",
                    delta=invalid,
                    atol=0,
                    status="fail" if invalid else "pass",
                    timing_paired=False,
                )
    row = {
        "mode": "cli",
        "left": left["id"],
        "right": right["id"],
        "metric": metric,
        "atol": 1e-12,
        "status": "pass",
        "timing_paired": False,
    }
    try:
        validation = score_output(row, left, right, metric)
        row["delta"] = validation.get("max_abs_diff")
    except (ValueError, KeyError, TypeError):
        row["delta"] = None
    return row


def verify_build(args):
    build = ROOT / "build" / args.profile
    if args.profile in WASM:
        files = [build / "bindings/js" / name for name in ("n4m.js", "n4m.wasm")]
        if not files[1].read_bytes().startswith(b"\x00asm"):
            raise ValueError(f"{files[1]} is not WebAssembly")
        identity = {"preset": args.profile, "configured_revision": args.revision}
    else:
        files = [
            library(args.profile),
            runner(args.profile),
            build / "bench/cpp/n4m_spectral_estimator_probe",
            build / "bench/cpp/n4m_diagnostics_live_native",
            build / "bench/cpp/n4m_qualify_predict",
            build / "cpp/cli/n4m_cli",
        ]
        env = runtime(args.profile)
        identity = json.loads(
            subprocess.check_output([runner(args.profile), "--identity"], env=env)
        )["identity"]
        if (
            identity["git_revision"] != args.revision
            or identity["version"] != source_version()
            or Path(identity["library_path"]).resolve()
            != library(args.profile).resolve()
        ):
            raise ValueError(f"{args.profile}: unexpected loaded binary: {identity}")
        subprocess.run([files[-1], "--selfcheck"], env=env, check=True)
    digests = {str(path): sha(path) for path in files}
    frozen = {
        "dev-release": ("CAMPAIGN_NATIVE_SHA256", files[0]),
        "emscripten": ("CAMPAIGN_WASM_SHA256", files[1]),
    }
    if args.profile in frozen:
        variable, path = frozen[args.profile]
        if variable in os.environ and digests[str(path)] != os.environ[variable]:
            raise ValueError(f"{path} differs from the frozen cohort")
    return {**identity, "files": digests}


def smoke(args):
    from n4m import roles

    from benchmarks.cross_binding.model_references import pls, snv
    from benchmarks.cross_binding.spectral_estimator_probe import (
        find_probe,
        probe_transform,
    )

    released = library("dev-release").resolve()
    probe = find_probe(released)
    identity = json.loads(
        subprocess.check_output([runner("dev-release"), "--identity"])
    )["identity"]
    result = []
    width = 7
    x = np.random.default_rng(width).normal(size=(8, width))
    x = x * np.arange(1, 9)[:, None] + np.arange(8)[:, None]
    snv_case = snv.snv_case(width, 1)
    reference, reference_ms = elapsed(snv_case.reference)
    binding, binding_ms = elapsed(snv_case.native)
    observed, native_ms = probe_transform(
        probe,
        released,
        args.revision,
        identity["version"],
        snv_case.method,
        snv_case.parameters,
        x,
        x,
        None,
        None,
        False,
    )
    result.append(
        case(
            snv_case.method,
            snv_case.scenario,
            fixture(x),
            args.revision,
            [
                native_run(fields({"spectra": observed}), native_ms),
                observation(
                    "python-binding",
                    "binding",
                    "n4m.roles.SNV",
                    "Python",
                    fields(binding),
                    binding_ms,
                    native_library_sha256=sha(released),
                ),
                observation(
                    "reference-prospectr",
                    "reference",
                    "prospectr::standardNormalVariate",
                    "R",
                    fields(reference["outputs"]),
                    reference_ms,
                    version=reference["versions"]["prospectr"],
                ),
            ],
        )
    )
    _, rows, cols, rank, responses, components = pls.SCENARIOS[0]
    x, y, query = pls.data(10, rows, cols, rank, responses)
    pcr, secondary = list(pls.pcr_cases())[:2]
    predictions, native_ms = probe_transform(
        probe,
        released,
        args.revision,
        identity["version"],
        pcr.method,
        pcr.parameters,
        x,
        query,
        y,
        None,
        False,
        role="predict",
        threads=1,
    )
    observed, binding_ms = elapsed(
        lambda: roles.PCR(**pcr.parameters).fit(x, y).predict(query)
    )
    runs = [
        native_run(
            fields({"predictions": np.asarray(predictions).reshape(len(query), -1)}),
            native_ms,
        ),
        observation(
            "python-binding",
            "binding",
            "n4m.roles.PCR",
            "Python",
            fields({"predictions": np.asarray(observed).reshape(len(query), -1)}),
            binding_ms,
            native_library_sha256=sha(released),
        ),
    ]
    for spec, label, implementation, language, package in [
        (pcr, "r-pls", "pls::pcr", "R", "pls"),
        (
            secondary,
            "scikit-learn",
            "sklearn.pipeline.Pipeline",
            "Python",
            "scikit-learn",
        ),
    ]:
        reference, ms = elapsed(spec.reference)
        runs.append(
            observation(
                label,
                "reference",
                implementation,
                language,
                fields({"predictions": reference["outputs"]["predictions"]}),
                ms,
                version=reference["versions"][package],
            )
        )
    result.append(
        case(pcr.method, pcr.scenario, fixture(x, y, query), args.revision, runs)
    )
    return document(result)


def published(args):
    result = subprocess.run(args.extra, check=False)
    if not args.artifact.is_file():
        raise ValueError(f"Runner exit {result.returncode} produced no artifact")
    data = read(args.artifact)
    if (
        data["source_revision"]
        != subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    ):
        raise ValueError("Published runner used the wrong source revision")
    gaps = [
        {
            "method": cell["method"],
            "scenario": cell["id"],
            "reason": cell.get("reason", cell.get("error")),
            "status": cell["status"],
        }
        for cell in data["cells"]
        if cell["status"] in {"error", "skipped"}
    ]
    folder = args.artifact.parent / "projected"
    folder.mkdir(exist_ok=True)
    for path in folder.glob("[0-9][0-9][0-9][0-9].json"):
        path.unlink()
    converter = subprocess.run(
        module(args.projector, args.artifact, "--out", folder), check=False
    )
    projected = [
        read(path) for path in sorted(folder.glob("[0-9][0-9][0-9][0-9].json"))
    ]
    joined = {identifier for scope in projected for identifier in scope["source_cells"]}
    gaps.extend(
        {
            "method": cell["method"],
            "scenario": cell["id"],
            "required": True,
            "reason": "A measured published-reference cell has no projected scope",
        }
        for cell in data["cells"]
        if cell["status"] in {"pass", "fail", "measured"} and cell["id"] not in joined
    )
    for scope in projected:
        scope["revision"] = args.revision
        for comparison in scope["comparisons"]:
            comparison["timing_paired"] = False
    if converter.returncode:
        gaps.append({"reason": f"Projector exit {converter.returncode}"})
    if not projected:
        gaps.append({"reason": "Projector returned zero anchored cases"})
    return document(
        projected,
        gaps,
        subprocess_exit=result.returncode,
        projector_exit=converter.returncode,
        executed_cells=len(data["cells"]),
    )


# Only these profiles have equation controls in place of a stock implementation.
ORIGINAL_CONTROLS = {
    "aom_pop.aom_chain_ridge_pls": "tests.test_catalog_aom_campaign_references::test_chain_ridge_pls_external_fold_oracle",
    "aom_pop.aom_chain_screen_refit": "tests.test_catalog_aom_campaign_references::test_screen_refit_external_fold_oracles",
    "aom_pop.aom_pls": "tests.test_catalog_aom_profiles::test_global_aom_selects_the_minimum_of_independent_validation_grid",
    "aom_pop.aom_preprocessing": "tests.test_catalog_aom_profiles::test_aom_preprocessing_gates_match_independent_operator_outputs",
    "aom_pop.aom_ridge_pls_superblock": "tests.test_catalog_aom_profiles::test_ridge_pls_superblock_zero_penalty_matches_pls1_fold_fits",
    "aom_pop.aom_staged_chain_campaign": "tests.test_catalog_aom_campaign_references::test_staged_campaign_external_fold_oracles",
    "aom_pop.aom_sweep": "tests.test_catalog_aom_profiles::test_preset_sweep_selects_identity_for_planted_raw_linear_response",
    "aom_pop.linear_ridge_stack": "tests.test_linear_ridge_stack::test_stack_against_independent_sklearn_fixed_alpha",
    "aom_pop.operator_pls_stack": "tests.test_catalog_aom_campaign_references::test_operator_pls_stack_compact_external_oracle",
    "aom_pop.pop_pls": "tests.test_catalog_aom_profiles::test_pop_pls_uses_paired_validation_predictions_for_single_target",
    "aom_pop.ridge_active_superblock": "tests.test_catalog_aom_profiles::test_active_superblock_single_unscaled_block_matches_fold_fits",
    "aom_pop.ridge_blender": "tests.test_catalog_aom_campaign_references::test_ridge_blender_compact_external_oracle",
    "aom_pop.ridge_mkl_superblock": "tests.test_catalog_aom_profiles::test_mkl_superblock_single_unscaled_block_matches_fold_fits",
    "aom_pop.robust_hpo": "tests.test_catalog_aom_campaign_references::test_robust_hpo_compact_bank_external_oracle",
    "augmentation.drift.path_length": "tests.test_catalog_augmentation_references::test_path_length_numpy",
    "augmentation.edge_artifacts.detector_rolloff": "tests.test_catalog_augmentation_references::test_detector_rolloff_model",
    "augmentation.edge_artifacts.edge_artifacts": "tests.test_catalog_augmentation_references::test_edge_artifacts_composition",
    "augmentation.edge_artifacts.edge_curvature": "tests.test_catalog_augmentation_references::test_edge_curvature_model",
    "augmentation.edge_artifacts.stray_light": "tests.test_catalog_augmentation_references::test_stray_light_model",
    "augmentation.edge_artifacts.truncated_peak": "tests.test_catalog_augmentation_references::test_truncated_peak_model",
    "augmentation.environmental.moisture": "tests.test_catalog_augmentation_references::test_moisture_model",
    "augmentation.environmental.temperature": "tests.test_catalog_augmentation_references::test_temperature_model",
    "augmentation.mixup.local_mixup": "tests.test_catalog_augmentation_references::test_local_mixup_neighbor_law",
    "augmentation.noise.gaussian_noise": "tests.test_catalog_augmentation_references::test_gaussian_noise_numpy",
    "augmentation.noise.hetero_noise": "tests.test_catalog_augmentation_references::test_hetero_noise_numpy",
    "augmentation.noise.spike_noise": "tests.test_catalog_augmentation_references::test_spike_noise_numpy",
    "augmentation.random.rotate_translate": "tests.test_catalog_augmentation_references::test_rotate_translate_numpy",
    "augmentation.scattering.batch_effect": "tests.test_catalog_augmentation_references::test_batch_effect_numpy",
    "augmentation.scattering.dead_band": "tests.test_catalog_augmentation_references::test_dead_band_numpy",
    "augmentation.scattering.emsc_distort": "tests.test_catalog_augmentation_references::test_emsc_distort_model",
    "augmentation.scattering.particle_size": "tests.test_catalog_augmentation_references::test_particle_size_model",
    "augmentation.spectral.band_mask": "tests.test_catalog_augmentation_references::test_band_mask_numpy",
    "augmentation.spectral.band_perturb": "tests.test_catalog_augmentation_references::test_band_perturb_numpy",
    "augmentation.spectral.local_clip": "tests.test_catalog_augmentation_references::test_local_clip_numpy",
    "augmentation.spectral.magnitude_warp": "tests.test_catalog_augmentation_references::test_magnitude_warp_numpy",
    "augmentation.splines.spline_curve_simplification": "tests.test_catalog_augmentation_references::test_spline_curve_simplification_scipy",
    "augmentation.splines.spline_x_perturbations": "tests.test_catalog_augmentation_references::test_spline_x_perturbations_scipy",
    "augmentation.splines.spline_x_simplification": "tests.test_catalog_augmentation_references::test_spline_x_simplification_scipy",
    "augmentation.splines.spline_y_perturbations": "tests.test_catalog_augmentation_references::test_spline_y_perturbations_scipy",
    "augmentation.wavelength.local_warp": "tests.test_catalog_augmentation_references::test_local_warp_numpy",
    "augmentation.wavelength.wavelength_shift": "tests.test_catalog_augmentation_references::test_wavelength_shift_numpy",
    "augmentation.wavelength.wavelength_stretch": "tests.test_catalog_augmentation_references::test_wavelength_stretch_numpy",
    "models.ensembles.boosting_pls": "tests.test_s17a_analytic_witnesses::test_boosting_pls_geometric_shrinkage_on_an_exact_rank_one_design",
    "models.neural.multibranch_regressor": "ctest::n4m_multibranch_gradient_tests",
    "models.regularized.ridge_pls": "tests.test_s17a_analytic_witnesses::test_ridge_pls_rank_one_shrinks_the_slope",
    "models.specialized.recursive": "tests.test_s17a_analytic_witnesses::test_recursive_pls_uses_only_the_final_window",
    "preprocessing.scatter.weighted_snv": "tests.test_catalog_analytic_profiles::test_weighted_snv_respects_nonuniform_weights",
    "selection.emcuve": "tests.test_emcuve::test_emcuve_members_vote_on_their_own_calibration_subsets",
    "selection.pso": "::test_pso_minimum_size_repair",
    "splitters.binned_strat_group_kfold": "tests.test_catalog_splitter_references::test_binned_group_folds_match_independent_group_allocation",
    "splitters.kmeans": "tests.test_catalog_splitter_references::test_kmeans_representatives_with_shared_initial_centroids",
    "splitters.spxy_fold": "tests.test_catalog_splitter_references::test_spxy_fold_matches_independent_distance_assignment",
    "splitters.spxy_g_fold": "tests.test_catalog_splitter_references::test_spxy_group_fold_matches_independent_group_representatives",
    "splitters.systematic_circular": "tests.test_catalog_splitter_references::test_systematic_circular_uses_pcg64_offset_and_even_spacing",
    "utilities.signal_type_detector": "tests.test_catalog_preprocessing_references::test_signal_detector_scoring_contract",
    "models.ensembles.moment_stack": "tests.test_catalog_aom_profiles::test_moment_stack_matches_independent_foldwise_bases_and_oof_meta_fit",
    "models.multiblock.mir_pls": "tests.test_catalog_analytic_profiles::test_mir_pls_inverts_one_dimensional_calibration_with_regularization",
    "models.sparse.fused_sparse_pls": "tests.test_catalog_analytic_profiles::test_fused_sparse_pls_three_feature_fusion_has_closed_form",
    "selection.scars": "tests.test_catalog_analytic_profiles::test_scars_stability_and_fold_error_with_recorded_draws",
}


def remove_archived_self_references(case):
    """Keep the original binding checks when projecting a pre-cleanup receipt."""
    runs = case["runs"]["cli"]
    internal = {
        run["id"]
        for run in runs
        if run["role"] == "reference"
        and reference_model.internal_implementation(run["implementation"])
    }
    if internal:
        case["runs"]["cli"] = [run for run in runs if run["id"] not in internal]
        case["comparisons"] = [
            edge for edge in case["comparisons"]
            if edge["left"] not in internal and edge["right"] not in internal
        ]


def assemble(args):
    from reference_routes import missing_primary_lanes

    plan = read(args.receipt_root / "plan.json")
    if not args.smoke and (unmapped := missing_primary_lanes(plan)):
        write(
            args.receipt_root / "coverage.json",
            {
                "revision": args.revision,
                "missing_primary_lanes": unmapped,
            },
        )
        print(
            f"Assembly refused: {len(unmapped)} current primary declarations lack a lane"
        )
        return 2
    files = sorted((args.receipt_root / "raw").glob("*.json"))
    cases, gaps, duplicates, patches = {}, [], [], []
    passed_controls = set()
    for path in files:
        receipt = read(path)
        if path.stem == "original-witnesses" and receipt["subprocess_exit"] == 0:
            passed_controls.update(
                row["test"].split("[")[0]
                for row in receipt["witnesses"]
                if row["status"] == "pass"
            )
        gaps.extend({"lane": path.stem, **row} for row in receipt["gaps"])
        patches.extend((path.stem, patch) for patch in receipt.get("patches", ()))
        for row in receipt["cases"]:
            if row["revision"] != args.revision or row["runs"].get("sdk"):
                raise ValueError(f"{path}: wrong revision or SDK data")
            key = row["method"], row["scenario"], row["fixture_sha256"]
            gaps.extend(
                {"lane": path.stem, "method": key[0], "scenario": key[1], **gap}
                for gap in row["gaps"]
                if isinstance(gap, dict)
            )
            if key in cases:
                duplicates.append({"key": key, "lane": path.stem})
                continue
            cases[key] = row
    for lane, patch in patches:
        key = patch["method"], patch["scenario"], patch["fixture_sha256"]
        if key not in cases:
            gaps.append(
                {
                    "lane": lane,
                    "method": key[0],
                    "scenario": key[1],
                    "required": True,
                    "reason": "A binding output has no same-fixture anchor",
                }
            )
            continue
        target = cases[key]
        if target.get("archived_parameter_contract"):
            gaps.append(
                {
                    "lane": lane,
                    "method": key[0],
                    "scenario": key[1],
                    "required": True,
                    "reason": "A binding accepted a recipe rejected by the current native manifest",
                }
            )
            continue
        runs = target["runs"]["cli"]
        anchor = next((run for run in runs if run["role"] == "native"), None)
        if anchor is None:
            gaps.append(
                {
                    "lane": lane,
                    "method": key[0],
                    "scenario": key[1],
                    "required": True,
                    "reason": "A same-fixture binding output has no portable anchor",
                }
            )
            continue
        operand = patch["run"]
        if any(run["id"] == operand["id"] for run in runs):
            raise ValueError(f"{key}: duplicate binding run {operand['id']}")
        runs.append(operand)
        cohort = patch.get("cohort")
        typed = {
            "folds": "folds",
            "classification": "classification",
            "diagnostics": "diagnostics",
        }
        if cohort == "retention-selection":
            typed[cohort] = (
                "selection" if key[0].startswith("selection.") else "retention"
            )
        if cohort in typed:
            from lanes import typed_edges

            target["comparisons"].extend(
                typed_edges(key[0], typed[cohort], [anchor, operand])
            )
        elif cohort == "published-selection":
            actual = observation_fields(operand["output"])
            expected = observation_fields(anchor["output"])
            if operand.get("restored_selector_state"):
                if operand["binding_route"] != "octave" or set(
                    operand["omitted_fit_fields"]
                ) != expected.keys() - {"selected"}:
                    raise ValueError(f"{key}: inconsistent restored state projection")
                expected = {"selected": expected["selected"]}
            if actual.keys() != expected.keys():
                raise ValueError(
                    f"{key}: the selector binding omitted an observed field"
                )
            for name in sorted(expected):
                if name == "selected":
                    # Preserve the selected order when the selector declares ranked output.
                    mismatch = int(actual[name]["values"] != expected[name]["values"])
                    target["comparisons"].append(
                        {
                            "mode": "cli",
                            "left": operand["id"],
                            "right": anchor["id"],
                            "metric": "Selected column differences",
                            "delta": mismatch,
                            "atol": 0,
                            "status": "fail" if mismatch else "pass",
                            "timing_paired": False,
                        }
                    )
                else:
                    target["comparisons"].append(edge(key[0], operand, anchor, name))
        else:
            target["comparisons"].extend(field_edges(key[0], operand, anchor))
    declared = reference_model.load()["methods"]
    catalog = {path.stem for path in (ROOT / "catalog/methods").glob("*.yaml")}
    wanted = SMOKE if args.smoke else catalog
    missing, pending, failures, projection_errors = [], [], [], []
    equations = {}
    for method, test in ORIGINAL_CONTROLS.items():
        if method not in wanted:
            continue
        if test in passed_controls:
            equations[method] = test
        else:
            missing.append(
                {"method": method, "reason": f"Missing equation control {test}"}
            )
    secondary_scored = defaultdict(set)
    discrepancy_entries = read(ROOT / "parity/discrepancy_register.json")["entries"]
    discrepancies_by_reference = defaultdict(set)
    for entry in discrepancy_entries:
        if identity := entry.get("reference_id"):
            discrepancies_by_reference[entry["method_id"], identity].add(entry["id"])
    for method, declaration in declared.items():
        for entry in declaration["secondaries"]:
            discrepancies_by_reference[method, entry["id"]].update(
                entry.get("register_ids", ())
            )
    secondary_divergences = []
    primary_scored = defaultdict(set)
    coverage = defaultdict(Counter)
    from benchmarks.cross_binding.campaign_binding_matrix import (
        MATRIX_SCHEMA,
        audit_fixture,
    )

    host_plan = (
        read(args.receipt_root / "host-matrix-plan.json") if not args.smoke else None
    )
    if host_plan and host_plan["schema"] != MATRIX_SCHEMA:
        raise ValueError("Unsupported CLI host-matrix plan")
    matrix_missing = []
    scopes, archived_refusals = [], []
    archived_controls = []
    for key, raw in sorted(cases.items()):
        if key[0] not in wanted:
            gaps.append(
                {
                    "method": key[0],
                    "scenario": key[1],
                    "reason": "Historical or out-of-scope method ID",
                }
            )
            continue
        remove_archived_self_references(raw)
        if not raw["runs"]["cli"] and raw.get("gaps"):
            # A refused archive replay has no operand to score. Its actual
            # refusal remains in the per-lane gaps and the refusal inventory.
            archived_refusals.append(
                dict(
                    method=key[0],
                    scenario=key[1],
                    fixture_sha256=key[2],
                    reason=raw["gaps"][0]["reason"],
                )
            )
            continue
        if key[0] in {
            "diagnostics.approximate_press",
            "diagnostics.pls_diagnostics",
            "utilities.transfer_metrics",
            "model_selection.relative_gain",
        }:
            controls = {
                r["id"]: r["implementation"]
                for r in raw["runs"]["cli"]
                if r["role"] == "reference"
                and reference_model.classify_reference(key[0], r)[0]
                == reference_model.UNQUALIFIED
            }
            if controls:
                # Archived analytic controls are independent of today's
                # declared references. Keep their edges as separate evidence.
                archived_controls.append(
                    dict(
                        method=key[0],
                        scenario=key[1],
                        fixture_sha256=key[2],
                        controls=controls,
                        comparisons=[
                            e
                            for e in raw["comparisons"]
                            if {e["left"], e["right"]} & controls.keys()
                        ],
                    )
                )
                raw = dict(
                    raw,
                    runs=dict(
                        raw["runs"],
                        cli=[r for r in raw["runs"]["cli"] if r["id"] not in controls],
                    ),
                    comparisons=[
                        e
                        for e in raw["comparisons"]
                        if not {e["left"], e["right"]} & controls.keys()
                    ],
                )
        try:
            raw.setdefault("fixture_domain", fixture_domain.OTHER)
            scope = project_scope(
                deepcopy(raw), validate_outputs=True, preserve_retired_controls=True
            )
        except (ValueError, KeyError, TypeError) as error:
            projection_errors.append({"key": key, "reason": str(error)})
            continue
        method = scope["method"]
        if method == "models.pls.kernel" and "kernel" in (raw.get("parameters") or {}):
            scope["kernel"] = raw["parameters"]["kernel"]
        if method not in wanted:
            projection_errors.append(
                {"key": key, "reason": f"Projection resolved out-of-scope ID {method}"}
            )
            continue
        scopes.append(scope)
        counts = coverage[method]
        counts["scopes"] += 1
        if contract := raw.get("archived_parameter_contract"):
            archived_refusals.append(
                {"method": method, "scenario": scope["scenario"], **contract}
            )
            scope["archived_parameter_contract"] = contract
            counts["archived_parameter_refusals"] += 1
        else:
            counts["native"] += sum(run["role"] == "native" for run in scope["runs"])
        if host_plan and not raw.get("archived_parameter_contract"):
            matrix = audit_fixture(scope, host_plan["methods"][method]["feature_build"])
            scope["host_matrix"] = matrix
            if matrix["missing"]:
                matrix_missing.append(
                    {
                        "method": method,
                        "scenario": scope["scenario"],
                        "fixture_sha256": scope["fixture_sha256"],
                        "missing": matrix["missing"],
                    }
                )
        counts["reference_scopes"] += int(
            any(
                row["relation"] == reference_model.PRIMARY
                and row["validation"]["rule"] != "measurement-only"
                for row in scope["comparisons"]
            )
        )
        reference_model.document_reference_discrepancies(scope)
        identity = {run["id"]: run.get("reference_id") for run in scope["runs"]}
        for row in scope["comparisons"]:
            if (
                row["relation"] == reference_model.PRIMARY
                and row["validation"]["rule"]
                not in {"measurement-only", "output-contract"}
                and row["status"] != reference_model.PENDING
            ):
                primary_scored[method].add(
                    identity[row["right"]] or identity[row["left"]]
                )
            elif (
                row["relation"] == reference_model.SECONDARY
                and row["validation"]["rule"] != "output-contract"
                and row.get("equivalence") in {"within", "outside"}
            ):
                secondary_scored[method].add(identity[row["left"]])
                if row["equivalence"] == "outside":
                    secondary_divergences.append(
                        {
                            "method": method,
                            "scenario": scope["scenario"],
                            "reference": identity[row["left"]],
                            "register_ids": sorted(
                                discrepancies_by_reference[
                                    method, identity[row["left"]]
                                ]
                            ),
                            "metric": row["metric"],
                            "delta": row["delta"],
                        }
                    )
            counts[row["relation"]] += 1
            if row["status"] == reference_model.PENDING:
                pending.append(
                    {"method": method, "scenario": scope["scenario"], "comparison": row}
                )
            if (
                row["relation"] in reference_model.VERDICT_RELATIONS
                and row["status"] == "fail"
            ):
                failures.append(
                    {"method": method, "scenario": scope["scenario"], "comparison": row}
                )
        if "cli" in scope.get("requalification_modes", ()):
            pending.append({"method": method, "scenario": scope["scenario"]})
        if not any(run["role"] == "native" for run in scope["runs"]):
            pending.append(
                {
                    "method": method,
                    "scenario": scope["scenario"],
                    "reason": "The CLI scope has no portable observation",
                }
            )
    for method in sorted(wanted):
        if method not in declared:
            missing.append(
                {"method": method, "reason": "Missing reference-model declaration"}
            )
        elif not coverage[method]["native"]:
            missing.append({"method": method, "reason": "No fresh portable operand"})
        else:
            for spec in (
                declared[method]["primary"],
                *declared[method].get("additional_primaries", ()),
            ):
                if (
                    spec
                    and (not spec.get("modes") or "cli" in spec["modes"])
                    and spec["id"] not in primary_scored[method]
                ):
                    missing.append(
                        {
                            "method": method,
                            "reference": spec["id"],
                            "reason": "No scored current primary",
                        }
                    )
    matlab_gap = any(
        gap.get("reference_id") == "matlab-wden"
        and gap.get("gap_kind") == "measurement-gap"
        and gap.get("register_id") == "wavelet-wden-matlab-runtime-gap"
        for gap in gaps
    )
    reference_gaps = [
        {
            "method": method,
            "reference": item["id"],
            "reason": "No scored comparison matched this current secondary",
            "accepted_measurement_gap": (item["id"] == "matlab-wden" and matlab_gap),
        }
        for method in sorted(wanted)
        if method in declared
        for item in declared[method]["secondaries"]
        if item["id"] not in secondary_scored[method]
        and (not item.get("modes") or "cli" in item["modes"])
    ]
    missing_lanes = []
    for name, outputs in plan.items():
        marker = args.receipt_root / "state" / f"{name}.json"
        if (
            not marker.is_file()
            or any(not Path(path).is_file() for path in outputs)
            or read(marker)["outputs"] != {path: sha(path) for path in outputs}
        ):
            missing_lanes.append(name)
    if not args.smoke and read(args.receipt_root / "identity.json")["dirty"]:
        gaps.append(
            {
                "required": True,
                "reason": "The release artifact requires a clean source candidate",
            }
        )
    from cohort import check, host_proofs

    cohort = (
        check(args.catalog_evidence, args.revision, args.transfer)
        if args.catalog_evidence
        else None
    )
    proofs, unmatched = (
        host_proofs(cohort, cases, wanted) if not args.smoke else ({}, [])
    )
    unexplained = [
        item
        for item in failures
        if not item["comparison"].get("reference_discrepancy_ids")
    ]
    report = {
        "unexplained_failures": unexplained,
        "equation_controls": equations,
        "host_identity": proofs,
        "host_identity_missing": unmatched,
        "incomplete_lanes": missing_lanes,
        "additional_reference_gaps": reference_gaps,
        "revision": args.revision,
        "scopes": len(scopes),
        "methods": len(wanted),
        "coverage": dict(coverage),
        "missing": missing,
        "pending_cli": pending,
        "duplicate_inputs": duplicates,
        "gaps": gaps,
        "projection_errors": projection_errors,
        "scientific_failures": failures,
        "secondary_divergences": secondary_divergences,
        "archived_parameter_refusals": archived_refusals,
        "archived_controls": archived_controls,
        "host_matrix_missing": matrix_missing,
    }
    write(args.receipt_root / "coverage.json", report)
    candidate = args.out.with_name("anchored-campaign.candidate.json.gz")
    with (
        candidate.open("wb") as stream,
        gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as zipped,
    ):
        zipped.write(
            (
                json.dumps(
                    {
                        "schema": VERSION,
                        "validation_policy": POLICY,
                        "reference_model": reference_model.SCHEMA,
                        "reference_model_sha256": sha(reference_model.PATH),
                        "equivalence_budget": reference_model.load()[
                            "equivalence_budget"
                        ],
                        "pending_modes": {"sdk": CLI_ONLY},
                        "scopes": scopes,
                    },
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            ).encode()
        )
    blocked = (
        missing
        or pending
        or duplicates
        or projection_errors
        or unmatched
        or unexplained
        or missing_lanes
        or (
            not args.smoke
            and any(not gap["accepted_measurement_gap"] for gap in reference_gaps)
        )
        or any(not item["register_ids"] for item in secondary_divergences)
        or any(gap.get("required") for gap in gaps)
        or (args.smoke and (gaps or failures))
    )
    if blocked:
        print(f"Projection gate blocked. Inspect {args.receipt_root / 'coverage.json'}")
        return 2
    candidate.replace(args.out)
    print(
        f"{len(scopes)} scopes, {len(wanted)} methods, {len(failures)} failed scientific comparisons"
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "build",
            "smoke",
            "published",
            "archive",
            "special",
            "checks",
            "bindings",
            "backend",
            "assemble",
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--profile", action="append", default=[])
    parser.add_argument("--label")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--projector")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--receipt-root", type=Path)
    parser.add_argument("--catalog-evidence", type=Path)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--operation")
    parser.add_argument("--smoke", action="store_true")
    parameters, separator, extra = sys.argv[1:], "--", []
    if separator in parameters:
        index = parameters.index(separator)
        parameters, extra = parameters[:index], parameters[index + 1 :]
    args = parser.parse_args(parameters)
    args.extra = extra
    if args.command in {"build", "bindings", "backend"}:
        (args.profile,) = args.profile
    if args.command == "assemble":
        return assemble(args)
    if args.command in {"build", "smoke", "published"}:
        func = {"build": verify_build, "smoke": smoke, "published": published}[
            args.command
        ]
    else:
        import lanes

        func = getattr(lanes, args.command)
    write(args.out, func(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
