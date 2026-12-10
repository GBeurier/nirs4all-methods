"""Attach local SDK execution receipts to the method catalog and replay page."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile

from comparison_archive_timings import project_archive_timings
from comparison_direct import (
    augmentation_reference_identity,
    live_diagnostic_identity,
    wavelet_reference_identity,
)
from comparison_matched_direct import project_matched_direct
from comparison_reference import (
    attach_canonical_reference,
    expose_absorbance_reference,
    expose_crop_reference,
    expose_domain_reference,
    expose_spectral_quality_reference,
)

from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    apply_cpp_pipeline_runs,
)
from benchmarks.cross_binding.dag_classification_evidence import (
    project_classification_hosts,
)
from benchmarks.cross_binding.diagnostic_external_boundaries import r_cohort_library_row
from benchmarks.cross_binding.diagnostic_external_boundaries import (
    DIRECT_FIELD as STANDALONE_DIAGNOSTIC_LIBRARIES,
)
from benchmarks.cross_binding.diagnostic_external_boundaries import (
    FIELD as DIAGNOSTIC_BOUNDARIES,
)
from benchmarks.cross_binding.diagnostic_external_boundaries import (
    library_rows as diagnostic_boundary_rows,
)
from benchmarks.cross_binding.diagnostic_external_boundaries import (
    standalone_rows as standalone_diagnostic_library_rows,
)
from benchmarks.cross_binding.diagnostic_host_evidence import (
    project_refreshed_diagnostics,
)
from benchmarks.cross_binding.hosted_reference import expose_hosted_reference
from benchmarks.cross_binding.latent_reference_scope import expose_latent_reference
from benchmarks.cross_binding.matched_classification_evidence import (
    expose_discriminant_reference,
    expose_port_control,
)
from benchmarks.cross_binding.mdatools_monitoring import FIELD as MDATOOLS_MONITORING
from benchmarks.cross_binding.mdatools_monitoring import (
    library_rows as mdatools_monitoring_rows,
)
from benchmarks.cross_binding.pipeline_qualification import MIXED_CALIBRATION
from benchmarks.cross_binding.pipeline_reference_checks import add_reference_checks
from benchmarks.cross_binding.qualify_mb_pls_r import (
    EQUAL_BLOCK_EXTERNAL_NOTE,
    EQUAL_BLOCK_METHOD,
)
from benchmarks.cross_binding.retime_matched_predictions import (
    RECEIPT,
    verify_projected_timings,
)
from benchmarks.cross_binding.sdk_cpu_build_evidence import apply_sdk_cpu_builds
from benchmarks.cross_binding.stock_prediction_reference import (
    FIELD as STOCK_PREDICTION,
)
from benchmarks.cross_binding.stock_prediction_reference import (
    project_stock_prediction,
)
from benchmarks.cross_binding.wrapped_reference import (
    expose_proven_reference,
    expose_wrapped_reference,
)


def _annotate_pipeline_references(root, entries, revision=None):
    direct = {}
    for method, entry in entries.items():
        cases = {case["id"]: case for case in entry["cases"]}
        for scenario in entry["scenarios"]:
            case = cases[scenario["id"]]
            reference = scenario.get("reference")
            if not reference:
                continue
            path = (root / case["reference"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Reference archive leaves SDK evidence directory: {case['reference']}")
            with ZipFile(path) as archive:
                runtime = json.loads(archive.read("run.json"))["runtime"]
                recipe = json.loads(archive.read("recipe.json"))
            language = recipe["language"]
            expose_domain_reference(reference, method, recipe, runtime)
            if (method == "models.local.lw_pls" and language == "Python"
                    and recipe["pipeline"][-1].get("operator") == "sklearn_reference.WeightedLocalPLS"):
                reference.update(symbol="sklearn.cross_decomposition.PLSRegression", displaySymbol="PLSRegression")
                reference["note"] = " ".join(filter(None, (reference.get("note"),
                    "The reference uses query-local weighted centering before a scikit-learn PLSRegression fit.")))
            if method == "preprocessing.resampling.crop":
                expose_crop_reference(reference, recipe, runtime)
            if method == "filters.spectral_quality":
                expose_spectral_quality_reference(reference, recipe, runtime)
            if method == "preprocessing.wavelets.wavelet_denoise" and language == "Python":
                step = next((node for node in recipe["pipeline"] if node["id"] == "transform"), {})
                attestation = runtime.get("execution_attestation", {})
                packages = {name: package["version"] for name, package in attestation.get("packages", {}).items()
                            if package.get("record_verified") is True and package.get("version") == runtime.get(name)}
                reference.update(wavelet_reference_identity(
                    method, step.get("operator"), packages, attested_calls=attestation.get("callables", {}),
                ))
            if case.get("kind") == "diagnostics":
                versions = runtime.get("reference_versions", {})
                implementation = recipe["pipeline"][0].get("implementation")
                reference.update(live_diagnostic_identity(method, implementation, versions)
                                 or live_diagnostic_identity(method, reference.get("symbol"), versions))
            if case.get("partition") == "generated_calibration":
                step = next((node for node in recipe["pipeline"] if node["id"] == "augmenter"), {})
                seed = runtime.get("seed")
                if (language == "Python" and type(seed) is int and step.get("params", {}).get("seed") == seed
                        and step.get("shared_profile", [])[:1] == [method]):
                    reference.update(augmentation_reference_identity(method, step.get("reference_symbol"), runtime))
            if method == "augmentation.mixup.local_mixup" and case.get("partition") == MIXED_CALIBRATION:
                step = next((node for node in recipe["pipeline"] if node["id"] == "augmenter"), {})
                if language == "Python" and type(step.get("params", {}).get("seed")) is int:
                    reference.update(augmentation_reference_identity(method, step.get("operator"), runtime))
            if (method == EQUAL_BLOCK_METHOD and language == "R"
                    and recipe["pipeline"][-1].get("call") == "multiblock::mbpls"
                    and recipe["pipeline"][-1].get("params", {}).get("blockScale") == "none"):
                reference["externalWarning"] = True
                reference["note"] = " · ".join(filter(None, (reference.get("note"), EQUAL_BLOCK_EXTERNAL_NOTE)))
            # The SciPy callable behind an audited SDK wrapper is published only when this archive proves it.
            expose_wrapped_reference(reference, recipe, runtime)
            # A third-party identity proven by execution replaces the archived label and version, never by assumption.
            expose_proven_reference(reference, root, method, case, runtime)
            # The R package behind a Python-hosted selector reference is published only when this archive proves it.
            expose_hosted_reference(reference, recipe, runtime)
            # The R program behind MIR-PLS, fused sparse PLS and kernel PLS is an adapted primitive, never the canonical reference.
            expose_latent_reference(reference, method, recipe, runtime)
            # A harness port of the Methods algorithm is a control, never the canonical reference.
            expose_port_control(reference, method, recipe)
            expose_discriminant_reference(reference, method, recipe, runtime)
            if method == "preprocessing.signal_conversion.to_absorbance":
                expose_absorbance_reference(reference, recipe, runtime)
            if case.get("kind") == "selection" and language == "R":
                policy = next((step for node in recipe["pipeline"] for step in node.get("steps", ())
                               if step.get("call") == reference.get("symbol") and step.get("r_source")), None)
                if policy and policy["library"] == reference["name"]:
                    package = re.escape(policy["library"])
                    calls = set(re.findall(rf"\b{package}::[A-Za-z][A-Za-z0-9._]*", policy["r_source"]))
                    if len(calls) == 1:
                        reference["displaySymbol"] = calls.pop()
            if runtime.get("evidence_basis") == "analytical-witness" or any(
                node.get("operator", "").startswith("numpy_reference.") for node in recipe.get("pipeline", ())
            ):
                reference["analyticalControl"] = True
            if (
                runtime.get("sdk") == "Independent scientific reference"
                or runtime.get("engine") == "standalone"
                or runtime.get("evidence_basis") in {"standalone-owner-conformance", "analytical-witness"}
            ):
                reference["standaloneControl"] = True
                case["standaloneControl"] = True
            elif language != reference.get("language"):
                reference["executionHost"] = language
            if revision and (not reference.get("standaloneControl") or
                             (case.get("cppReference") and
                              any(case.get(field) for field in
                                  ("spectralDirectReceipt", "predictionDirectReceipt", "diagnosticDirectReceipt")))):
                cli = project_matched_direct(root, method, case, scenario, recipe, runtime, revision)
                if cli:
                    if "standaloneBuildReceipt" in case:
                        from benchmarks.cross_binding import standalone_build_evidence

                        cli["variants"].extend(standalone_build_evidence.project(root, method, case, revision))
                    if "standaloneBindingReceipt" in case:
                        from benchmarks.cross_binding import (
                            run_shared_spectral_bindings,
                        )

                        cli["variants"].extend(run_shared_spectral_bindings.project(root, method, case, revision))
                    if "standaloneFoldBindingsReceipt" in case:
                        from benchmarks.cross_binding import standalone_fold_bindings

                        cli["variants"].extend(standalone_fold_bindings.project(root, method, case, revision))
                    if "standaloneClassificationBindingsReceipt" in case:
                        from benchmarks.cross_binding import (
                            standalone_classification_bindings,
                        )

                        cli["variants"].extend(standalone_classification_bindings.project(root, method, case, revision))
                    if "standaloneClassificationLibrariesReceipt" in case:
                        from benchmarks.cross_binding import (
                            standalone_classification_bindings,
                        )

                        cli["libraries"].extend(standalone_classification_bindings.project_libraries(
                            root, method, case, scenario, revision))
                    if "standaloneDiagnosticBindingsReceipt" in case:
                        from benchmarks.cross_binding import (
                            standalone_diagnostic_bindings,
                        )

                        cli["variants"].extend(standalone_diagnostic_bindings.project(root, method, case, revision))
                    if "standaloneLibrariesReceipt" in case:
                        from benchmarks.cross_binding import (
                            standalone_prediction_libraries,
                        )

                        cli["libraries"].extend(standalone_prediction_libraries.project(root, method, case, scenario, revision))
                    if "standaloneSpectralLibrariesReceipt" in case:
                        from benchmarks.cross_binding import (
                            standalone_spectral_libraries,
                        )

                        cli["libraries"].extend(standalone_spectral_libraries.project(root, method, case, scenario, revision))
                    # The direct call runs the same R program as the SDK archive, so its row carries the same scope.
                    expose_latent_reference(cli["reference"], method, recipe)
                    expose_port_control(cli["reference"], method, recipe)
                    with ZipFile(path) as archive:
                        if "dataset.json" in archive.namelist():
                            cli["pairedPipelineCase"] = case["id"]
                            cli["pairedDatasetSha256"] = hashlib.sha256(archive.read("dataset.json")).hexdigest()
                    direct.setdefault(method, []).append(cli)
    return direct


def configure_pipeline_preview(views, public_revision=None, evidence_revision=None):
    root = os.environ.get("N4M_PIPELINE_PREVIEW_ROOT")
    public = os.environ.get("N4M_PIPELINE_EVIDENCE_ROOT")
    if public_revision:
        if root or not public:
            raise ValueError("The qualified site requires N4M_PIPELINE_EVIDENCE_ROOT and no preview assets")
        root = public
    elif public or (root and os.environ.get("N4M_COMPARISON_PREVIEW") != "1"):
        raise ValueError("SDK evidence requires a qualified release site or an explicit local preview")
    root = Path(root).resolve() if root else None
    cases = json.loads((root / "index.json").read_bytes()) if root else {}
    if root and verify_projected_timings(root, cases) and "predict" in views:
        views["predict"]["sources"].append({"name": "Local SDK prediction timings", "path": f"pipeline-preview/{RECEIPT}"})
    if root and evidence_revision:
        project_refreshed_diagnostics(root, cases)
    direct = _annotate_pipeline_references(root, cases, evidence_revision) if root else {}
    if root and evidence_revision:
        apply_cpp_pipeline_runs(root, cases, public_revision)
        project_classification_hosts(root, cases)
        apply_sdk_cpu_builds(root, cases, public_revision)
        sdk = root / "runtime/core/src/index.js"
        for method, entry in cases.items():
            scenarios = {row["id"]: index for index, row in enumerate(entry["scenarios"])}
            for index, case in enumerate(entry["cases"]):
                position = scenarios[case["id"]]
                external_rows, external_links = [], []
                if MDATOOLS_MONITORING in case:
                    rows, links = mdatools_monitoring_rows(root, case, sdk, "node")
                    external_rows.extend(rows)
                    external_links.extend(links)
                if DIAGNOSTIC_BOUNDARIES in case:
                    rows, links = diagnostic_boundary_rows(root, method, case, sdk, "node")
                    external_rows.extend(rows)
                    external_links.extend(links)
                if external_rows:
                    entry["scenarios"][position].setdefault("libraries", []).extend(external_rows)
                    case.setdefault("libraryArchives", []).extend(external_links)
                if STANDALONE_DIAGNOSTIC_LIBRARIES in case:
                    [counterpart] = [row for row in direct.get(method, ())
                                     if row.get("pairedPipelineCase") == case["id"]]
                    scenario = entry["scenarios"][position]
                    if "libraries" in scenario:
                        scenario["libraries"] = [r_cohort_library_row(row, method) for row in scenario["libraries"]]
                    counterpart["libraries"].extend(standalone_diagnostic_library_rows(
                        root, method, case, scenario.get("libraries", []),
                        case.get("libraryArchives", []), evidence_revision))
                if STOCK_PREDICTION not in case:
                    continue
                projected, scenario, cli = project_stock_prediction(
                    root, method, case, entry["scenarios"][position], sdk, "node", evidence_revision,
                )
                entry["cases"][index] = projected
                entry["scenarios"][position] = scenario
                cli["pairedPipelineCase"] = case["id"]
                with ZipFile(root / projected["native"]) as archive:
                    cli["pairedDatasetSha256"] = hashlib.sha256(archive.read("dataset.json")).hexdigest()
                direct.setdefault(method, []).append(cli)
    for view in views.values():
        extra = 0
        for method in view["methods"]:
            method_id = method["id"]
            for scenario in method["scenarios"]:
                if reference := scenario.get("reference"):
                    expose_latent_reference(reference, method_id)
            method["pipelineReplay"] = "pipeline-replay.html?" + urlencode({"method": method_id})
            if method_id in cases:
                scenarios = method["pipelineScenarios"] = cases[method_id]["scenarios"]
                failures = [scenario for scenario in scenarios if (scenario.get("native") or {}).get("referenceCheck") == "fail"]
                if (failures and all(scenario.get("reviewedLimit") for scenario in failures)
                        and any((scenario.get("native") or {}).get("referenceCheck") == "pass" for scenario in scenarios)):
                    method["pipelineValidation"] = {
                        "status": "partial",
                        "reason": " ".join(dict.fromkeys(scenario["reviewedLimit"] for scenario in failures)),
                    }
            if rows := direct.get(method_id):
                refreshed = {row["id"]: row for row in rows}
                previous = method["scenarios"]
                method["scenarios"] = [row for row in previous if row["id"] not in refreshed] + list(refreshed.values())
                view["scenarioCount"] += len(method["scenarios"]) - len(previous)
                extra += len(refreshed.keys() - {row["id"] for row in previous})
            attach_canonical_reference(method)
        if extra:
            view["caption"] += f" · {extra} matched CLI runs"
    if root:
        add_reference_checks(root, cases)
        project_archive_timings(root, cases, (method for view in views.values() for method in view["methods"]))
    return root, cases


def pipeline_index_bytes(entries, methods):
    """Serialize the projected index for both the release audit and the site."""
    for method, entry in entries.items():
        metadata = methods.get(method, {})
        if metadata.get("documentation"):
            entry["documentation"] = metadata["documentation"]
        if metadata.get("validation"):
            entry["category"] = metadata["validation"]["category"]
        if metadata.get("canonicalReference"):
            entry["canonicalReference"] = metadata["canonicalReference"]
        if metadata.get("sdkRecipe"):
            entry["sdkRecipe"] = metadata["sdkRecipe"]
    return (json.dumps(entries, separators=(",", ":"), allow_nan=False) + "\n").encode()


def stage_pipeline_preview(root, entries, repository, out, methods):
    if root is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "pipeline-preview"
    same_filesystem = root.stat().st_dev == out.stat().st_dev

    def stage_archive(source, target):
        # Sealed archives are immutable. Copy the other resources, including the
        # projected index and browser modules, because this step rewrites them.
        if same_filesystem and Path(source).suffix == ".n4a" and not Path(source).is_symlink():
            try:
                return os.link(source, target)
            except FileExistsError:
                # Incremental builds already hold the same sealed archive.
                if os.path.samefile(source, target):
                    return target
                Path(target).unlink()
                try:
                    return os.link(source, target)
                except OSError:
                    pass
            except OSError:
                pass
        return shutil.copy2(source, target)

    shutil.copytree(root, destination, copy_function=stage_archive, dirs_exist_ok=True)
    (destination / "index.json").write_bytes(pipeline_index_bytes(entries, methods))
    for name in ("sdk_pipeline_prediction.mjs", "pipeline_archive_evidence.mjs", "named_fit_inputs.mjs"):
        shutil.copyfile(repository / "benchmarks/cross_binding" / name, destination / name)
