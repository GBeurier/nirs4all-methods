"""Publish comparison records alongside Sphinx's stock static resources."""
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

from anchored_campaign import (
    AUGMENTATION_SDK_TIMINGS,
    CANDIDATE_REPLAY,
    CLI_TIMINGS,
    FAMILY_LABELS,
    FIXTURE_LABELS,
    FIXTURE_SETTINGS,
    OPERATOR_TIMING_FILES,
    SDK_TIMINGS,
    VALIDATION_STUDIES,
    build_catalog,
    case_file,
    catalog_families,
    matrix_columns,
    present_verdicts,
    publish_details,
)
from comparison_bindings import (
    DEDICATED,
    ROLES,
    add_binding_evidence,
    add_dedicated_evidence,
    add_missing_bindings,
    add_named_workflow_scenarios,
    add_portable_binding_profiles,
    add_portable_stack_scenarios,
)
from comparison_data import (
    build_catalog_comparison,
    build_predict_comparison,
)
from comparison_direct import (
    SCOPED_PROFILES,
    add_direct_evidence,
    direct_check,
    load_direct_qualification,
    verified_cases,
)
from comparison_display import expose_audited_comparisons
from comparison_families import add_family_evidence, add_spectral_cpu_evidence
from comparison_hardware import add_thread_scaling, attach_hardware, timing_hardware
from comparison_inventory import (
    SDK_VALIDATION_ROUTES,
    VALIDATION_ROUTES,
    apply_audited_validation,
    native_binding_gaps,
    validation_inventory,
    write_validation_csv,
)
from comparison_matched_spectral import (
    MATCHED_DIRECT_SPECTRAL,
    add_matched_direct_spectral,
    admitted_spectral_cells,
    load_matched_direct_spectral,
    matched_direct_spectral_protocols,
)
from comparison_pipeline import (
    configure_pipeline_preview,
    pipeline_index_bytes,
    stage_pipeline_preview,
)
from comparison_registry import (
    MB_PLS_RECEIPT,
    VARIANT_RECEIPT,
    add_registry_evidence,
    add_registry_variants,
    add_role_cpu_builds,
)
from comparison_standalone import (
    ARTIFACT as STANDALONE,
)
from comparison_standalone import (
    MATCHED_DIAGNOSTICS,
    MATCHED_WITNESSES,
    add_matched_diagnostics,
    add_standalone_evidence,
    diagnostic_protocols,
    exact_role_fixtures,
    load_matched_diagnostics,
    load_matched_witnesses,
    load_standalone,
    standalone_protocols,
)
from method_parity_protocols import protocol_sections, sdk_protocol_section
from sdk_campaign import load_companions

from benchmarks.cross_binding.category_timing_receipts import (
    DIRECTORY as CATEGORY_TIMINGS,
)
from benchmarks.cross_binding.category_timing_receipts import read_reviews
from benchmarks.cross_binding.qualify_compute_variants import (
    CUDA_ARTIFACT,
    verify_cuda_receipt,
)
from benchmarks.cross_binding.qualify_role_cpu_builds import ARTIFACT as ROLE_CPU
from benchmarks.cross_binding.qualify_role_cpu_builds import (
    summarize as summarize_cpu_builds,
)
from catalog.scripts.report_profile_execution import REFERENCE_POLICY

SPECTRAL_CPU = "spectral-cpu-variants-evidence-v1.json"


def qualification_passed(companions):
    catalog = companions.get("catalog-execution-v1.json", ({}, None))[0]
    coverage = companions.get("coverage-v1.json", ({}, None))[0]
    return (catalog.get("reference_policy") == REFERENCE_POLICY
            and catalog.get("status") == "qualified" and coverage.get("errors") == []
            and coverage.get("missing_methods") == [])


def apply_reviewed_limits(method, report_row):
    """Carry the release gate's reviewed numerical limits from the catalog report onto the displayed scenarios.

    The report copies a limit only for a scenario the gate itself recognized (exact input, parameters, tolerance and
    reference); this projection adds nothing of its own and leaves every recorded verdict and delta untouched.
    """
    limits = {item["scenario_id"]: item["reviewed_limit"] for item in report_row.get("observations", ())
              if item.get("reviewed_limit")}
    for case in method["scenarios"]:
        if case["id"] in limits:
            case["reviewedLimit"] = limits[case["id"]]


def _write(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


def _merge_compute_variants(predictions, builds, *, include_timing_baseline=True):
    """Join independently timed runs only when their inputs, configuration and common outputs agree."""
    cells = list(predictions["cells"])
    by_id = {(c["catalog_id"], c["scenario"]["id"]): i for i, c in enumerate(cells)}
    for variant in builds["cells"]:
        case = variant["scenario"]
        position = by_id.get((variant["catalog_id"], case["id"]))
        if position is None:
            cells.append(variant)
            continue
        original = cells[position]
        base = original["scenario"]
        if variant["operation"] != original["operation"] or case != base:
            raise ValueError(f"Different parameters or input arrays for shared scenario {case['id']}")
        shared = original["operands"].keys() & variant["operands"].keys()
        if "native_c_abi" not in shared:
            raise ValueError(f"No common portable operand for {case['id']}")
        for key in shared:
            original_output = original["operands"][key].get("output")
            repeated_output = variant["operands"][key].get("output")
            if not original_output or original_output != repeated_output:
                raise ValueError(f"Different {key} output in compute profile for {case['id']}")
        operands = {**variant["operands"], **original["operands"]}
        if include_timing_baseline:
            baseline = dict(variant["operands"]["native_c_abi"])
            baseline["library"] = f'{baseline["library"]} (variant timing run)'
            operands["variant_portable"] = baseline
        # Both raw files retain their own baseline timings. Output equality
        # above permits the same numerical operand for the published deltas.
        edges = original["comparisons"] + [edge for edge in variant["comparisons"] if edge["left"] not in shared]
        status = original["status"] if original["status"] == variant["status"] else f'{original["status"]} / {variant["status"]}'
        cells[position] = {**original, "operands": operands, "comparisons": edges, "status": status}
    return {**predictions, "cells": cells}


def presentation(docs, raw, key, companions=None):
    """Build the same labelled view for standalone export and the Sphinx site."""
    if key == "predict":
        variants = (companions or {}).get("compute-variants-evidence-v1.json")
        if variants and timing_hardware(variants[0]) != timing_hardware(raw):
            alternate = {**variants[0], "cells": [
                {**cell, "operands": {key: {k: v for k, v in operand.items() if k != "timing"}
                                     for key, operand in cell["operands"].items()}}
                for cell in variants[0]["cells"]
            ]}
            display = _merge_compute_variants(raw, alternate)
        else:
            display = _merge_compute_variants(raw, variants[0]) if variants else raw
        if cuda := (companions or {}).get(CUDA_ARTIFACT):
            receipt = cuda[0]
            device = receipt["cuda_device"]
            rows = [
                {**cell, "operands": {**cell["operands"], "native_cuda": {
                    **cell["operands"]["native_cuda"], "cuda_device": device,
                }}}
                for cell in receipt["cells"]
            ]
            display = _merge_compute_variants(display, {**receipt, "cells": rows}, include_timing_baseline=False)
        data = build_predict_comparison(docs, display)
        attach_hardware(data, raw)
        data["sources"] = []
        spectral = (companions or {}).get("live-spectral-v1.json")
        spectral_cells = []
        if spectral:
            receipt, path = spectral
            spectral_cells = verified_cases(path.name, receipt, path, companions["coverage-v1.json"][0])
        for source, (receipt, path) in (companions or {}).items():
            if source == "family-evidence-v1.json":
                add_family_evidence(data, receipt, scoped_cases=spectral_cells)
                label = "Family receipts"
            elif source == "registry-evidence-v1.json":
                add_registry_evidence(data, receipt, path.parent)
                label = "Registry receipts"
            elif source == "synthetic-registry-evidence-v1.json":
                add_registry_evidence(data, receipt, path.parent)
                label = "Synthetic challenge measurements"
            elif source == MB_PLS_RECEIPT:
                add_registry_evidence(data, receipt, path.parent, featured_reference="ref_r_multiblock")
                label = "MB-PLS held-out predictions"
            elif source == "compute-variants-evidence-v1.json":
                label = "CPU build variant receipts"
            elif source == CUDA_ARTIFACT:
                label = "CUDA build comparisons"
            elif source == SPECTRAL_CPU:
                label = "Spectral C++ CPU build receipts"
            elif source == VARIANT_RECEIPT:
                add_registry_variants(data, receipt)
                label = "Registry CPU build matrix"
            elif source == "thread-scaling-evidence-v1.json":
                add_thread_scaling(data, receipt)
                label = "Pinned CPU timing protocol"
            elif source == ROLES:
                standalone = companions.get(STANDALONE)
                add_binding_evidence(data, receipt, exact_role_fixtures(standalone[0], receipt) if standalone else None)
                continue
            elif source == DEDICATED:
                add_dedicated_evidence(data, receipt)
                continue
            elif source in SCOPED_PROFILES:
                coverage = companions["coverage-v1.json"][0]
                cells = spectral_cells if source == "live-spectral-v1.json" else verified_cases(
                    source, receipt, path, coverage,
                )
                add_direct_evidence(data, source, receipt, cells)
                label = SCOPED_PROFILES[source]
            elif source == STANDALONE:
                add_standalone_evidence(data, receipt)
                label = "Standalone C++ and exact shared binding fixtures"
            elif source in {MATCHED_DIAGNOSTICS, MATCHED_WITNESSES}:
                add_matched_diagnostics(data, receipt)
                label = "Matched diagnostic binding results"
            elif source == MATCHED_DIRECT_SPECTRAL:
                add_matched_direct_spectral(data, receipt, admitted_spectral_cells(companions))
                label = "Matched direct spectral binding results"
            else:
                label = "Catalog qualification report"
            if source in {"family-evidence-v1.json", "registry-evidence-v1.json", "synthetic-registry-evidence-v1.json", VARIANT_RECEIPT, MB_PLS_RECEIPT}:
                attach_hardware(data, receipt)
            data["sources"].append({"name": label, "path": source})
        if cpu := (companions or {}).get(SPECTRAL_CPU):
            receipt, path = cpu
            families = ({**spectral[0], "cells": spectral_cells} if spectral else companions["family-evidence-v1.json"][0])
            add_spectral_cpu_evidence(data, receipt, path, families)
        catalog_report = (companions or {}).get("catalog-execution-v1.json")
        if catalog_report:
            entries = catalog_report[0]["methods"]
            for method in data["methods"]:
                row = entries.get(method["id"], {})
                if "validation" in row:
                    method["validation"] = row["validation"]
                    add_missing_bindings(method, row.get("missing_bindings", ()))
                    add_portable_binding_profiles(method, row.get("portable_binding_profiles", ()))
                    add_named_workflow_scenarios(method, row.get("named_workflow_scenarios", ()))
                    add_portable_stack_scenarios(method, row.get("portable_stack_scenarios", ()))
                    apply_reviewed_limits(method, row)
        data["methods"].sort(key=lambda m: (m["id"] != "models.pls.pls_regression", not m["scenarios"], m["name"], m["id"]))
        prefix = "Development preview" if raw["source_dirty"] else f"Source {raw['release_sha'][:12]}"
        data["caption"] = f"{prefix} · {data['date'][:10]} · {raw.get('profile', 'unspecified')} profile · {data['scenarioCount']} scenario records"
        challenge = (companions or {}).get("synthetic-registry-evidence-v1.json")
        if challenge and challenge[0].get("status") != "complete":
            data["caption"] += " · synthetic challenge in progress"
        coverage = (companions or {}).get("coverage-v1.json")
        if coverage:
            report = coverage[0]
            accepted = report["qualified_method_count"]
            total = report["catalog_method_count"]
            qualified_ids = set(report["qualified_methods"])
            catalog_ids = {method["id"] for method in data["methods"]}
            report_ids = qualified_ids | set(report["missing_methods"])
            ahead_of_report = (os.environ.get("N4M_COMPARISON_PREVIEW") == "1"
                               and os.environ.get("N4M_REQUIRE_RELEASE_EVIDENCE") != "1"
                               and report_ids < catalog_ids)
            if (len(qualified_ids) != accepted or len(report_ids) != total
                    or (report_ids != catalog_ids and not ahead_of_report)):
                raise ValueError("Coverage report and catalog disagree")
            result = (
                "baseline evidence verified" if qualification_passed(companions)
                else "baseline qualification incomplete"
            )
            catalog_validation = (catalog_report[0].get("validation_summary") if catalog_report else None)
            if catalog_validation and qualification_passed(companions):
                validated = catalog_validation["by_status"].get("validated", 0)
                partial = catalog_validation["by_status"].get("partial", 0)
                data["caption"] += f" · {validated}/{total} methods passed the baseline tests"
                if partial:
                    data["caption"] += f" · {partial} partially validated"
                data["caption"] += f" · {result}"
            elif catalog_report:
                direct = sum(bool(method.get("direct_native_reference")) for method in catalog_report[0]["methods"].values())
                data["caption"] += f" · {direct} methods with direct C++ reference comparisons · {result}"
            else:
                data["caption"] += f" · {accepted}/{total} methods with qualifying evidence · {result}"
            if ahead_of_report:
                data["caption"] += f" · C++ report covers {total}/{len(catalog_ids)} current catalog entries"
        data["source"] = "predict-evidence-v1.json"
    elif key == "catalog":
        data = build_catalog_comparison(docs)
        data["caption"] = f"{data['catalogCount']} catalog methods · No measurements available in this build."
        data["source"] = None
    else:
        raise ValueError(f"Unknown comparison data set: {key}")
    return data


def _render_documentation_tables(renderer, scenarios):
    """Render the scientific-page summaries in one shared UI invocation."""
    if not renderer.is_file():
        raise RuntimeError(
            f"Missing shared documentation table renderer at {renderer}. "
            "Stage the UI package with scripts/stage_comparison_ui.sh or set N4M_UI_PACKAGE_DIR."
        )
    program = """
        import {readFileSync} from "node:fs";
        const {renderComparisonFrame} = await import(process.argv[1]);
        const methods = JSON.parse(readFileSync(0, "utf8"));
        process.stdout.write(JSON.stringify(methods.map(method => {
            const category = method.validation?.category;
            const analytical = category === "nonreplayable_reference" || category === "original";
            const cli = renderComparisonFrame(method.scenarios, analytical, "native", method.canonicalReference);
            const sdk = method.pipelineScenarios?.length
                ? renderComparisonFrame(method.pipelineScenarios, analytical, "n4a", method.canonicalReference) : "";
            return '<div class="n4-comparison-frames">' + cli + sdk + '</div>';
        })));
    """
    result = subprocess.run(
        ["node", "--input-type=module", "-e", program, renderer.resolve().as_uri()],
        input=json.dumps(scenarios, ensure_ascii=False, allow_nan=False),
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Unable to render documentation evidence tables:\n{result.stderr}")
    return json.loads(result.stdout)


def _raw_html(markup):
    return f"```{{raw}} html\n{markup}\n```"


def _install_method_evidence(app, views, protocols, renderer, anchor_details=None):
    """Render the same recorded operands on scientific pages, including absent evidence."""
    from method_benchmark_tables import replace_benchmark_section
    from validation_panels import validation_panel

    by_page = {}
    method_scenarios = {}
    for key, view in views.items():
        for method in view["methods"]:
            if method.get("documentation"):
                page = method["documentation"][:-5]
                by_page.setdefault(page, []).append((key, view["date"], method))
                if method["scenarios"]:
                    method_scenarios[(key, method["id"])] = method

    tables = {}

    def prepare(builder_app):
        if builder_app.builder.format == "html" and method_scenarios:
            tables.update(zip(
                method_scenarios,
                _render_documentation_tables(renderer, list(method_scenarios.values())),
                strict=True,
            ))

    def inject(_, docname, source):
        if docname not in by_page:
            return
        if anchor_details is not None:
            links = [
                _raw_html(validation_panel(anchor_details[method["id"]]))
                for _, _, method in by_page[docname]
            ]
            block = "\n\n".join(links) + "\n"
            source[0] = (replace_benchmark_section(source[0], block) if "### Benchmarks" in source[0]
                         else source[0] + "\n" + block)
            return
        blocks = ["In-n4a SDK · pending: SDK update", "",
                  ("Native C++ and the in-n4a SDK run are validated against primary references. "
                   "Every binding and build variant is validated against native C++.")]
        blocks.append('<p><a href="../benchmarks/local-qualification-1-6-1.html">Reference campaign measurements</a></p>')
        for key, date, method in by_page[docname]:
            query = urlencode({"method": method["id"], "evidence": key})
            link = "../matrix.html?" + html.escape(query, quote=True)
            scenarios = method["scenarios"]
            if date is None and not scenarios:
                blocks.append(f'<p>No measurements available in this build. <a href="{link}">Method catalog</a></p>')
            else:
                timestamp = f" · {html.escape(date)}" if date else ""
                blocks.append(f'<p><a href="{link}">Candidate qualification</a>{timestamp} · {len(scenarios)} scenarios</p>')
            if replay := method.get("pipelineReplay"):
                blocks.append(f'<p><a href="../{html.escape(replay, quote=True)}">Replay nirs4all comparisons</a></p>')
            table = tables.get((key, method["id"]))
            if table:
                ident = html.escape(method["id"], quote=True)
                if study := VALIDATION_STUDIES.get(method["id"]):
                    title, page = study
                    blocks.append(f'<p>See the <a href="../parity/{page}.html">{title}</a>.</p>')
                payload = json.dumps(method, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
                blocks.append(_raw_html(
                    f'<details class="comparison-fold"><summary>Comparison tables</summary>'
                    f'<div data-comparison-summary="{ident}">{table}'
                    f'<script type="application/json">{payload}</script></div></details>'
                    f'<p><a href="{link}">Full details →</a></p>'
                ))
        methods = {method["id"]: method for _, _, method in by_page[docname]}
        blocks.extend(["### Parity test protocols", ""])
        for method_id, method in methods.items():
            sections = protocols.get(method_id)
            if sections:
                blocks.append(f'<p>Tests recorded for <code>{html.escape(method_id)}</code>.</p>')
                blocks.append(_raw_html("\n".join(sections)))
            else:
                blocks.append(f'<p>No executed parity test protocol is documented for <code>{html.escape(method_id)}</code> in this build.</p>')
            if sdk_protocols := sdk_protocol_section(method):
                blocks.append(_raw_html(sdk_protocols))
        block = "\n\n".join(blocks) + "\n"
        source[0] = (replace_benchmark_section(source[0], block) if "### Benchmarks" in source[0]
                     else source[0] + "\n" + block)

    app.connect("builder-inited", prepare)
    app.connect("source-read", inject)


def _stage_arrays(evidence, raw_dir, out):
    """Publish only the content-addressed arrays referenced by this run."""
    descriptors = {}

    def visit(value):
        if isinstance(value, dict):
            if "sha256" in value and "shape" in value:
                sha = value["sha256"]
                if not re.fullmatch(r"[a-f0-9]{64}", sha) or value["path"] != f"arrays/{sha}.npy":
                    raise ValueError("Invalid content-addressed array descriptor")
                descriptors[sha] = value["path"]
            else:
                for child in value.values():
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(evidence["cells"])
    if evidence.get("schema") in {
        "nirs4all-methods.matched-diagnostic-hosts.v1", "nirs4all-methods.witness-binding-replay.v1",
    }:
        visit(evidence["scenarios"])
    (out / "arrays").mkdir(exist_ok=True)
    for sha, path in descriptors.items():
        contents = (raw_dir / path).read_bytes()
        if hashlib.sha256(contents).hexdigest() != sha:
            raise ValueError(f"Prediction evidence array digest mismatch for {path}")
        (out / path).write_bytes(contents)


def candidate_library(companions):
    """SHA-256 of the portable libn4m that the evidence root's native receipts are bound to, or None.

    The binding-role receipt names it. A root without that receipt still records it in every portable cell of the CPU build
    variants; several digests, or none, leave the root without an identity and its standalone receipts unread.
    """
    if ROLES in companions:
        return companions[ROLES][0]["native"]["sha256"]
    variants = companions.get("compute-variants-evidence-v1.json")
    digests = {cell["operands"]["native_c_abi"].get("native_library_sha256") for cell in variants[0]["cells"]
               if "native_c_abi" in cell["operands"]} if variants else set()
    return next(iter(digests)) if len(digests) == 1 and None not in digests else None


def load_qualification(path, families=None, registry=None):
    """Read the prediction manifest and same-revision companion receipts."""
    primary = path.read_bytes()
    evidence = json.loads(primary)
    hashes = {"predict-evidence-v1.json": hashlib.sha256(primary).hexdigest()}
    companions = {}
    sources = (
        ("family-evidence-v1.json", families),
        ("registry-evidence-v1.json", registry),
        ("compute-variants-evidence-v1.json", None),
        ("coverage-v1.json", None),
        ("catalog-execution-v1.json", None),
        ("synthetic-registry-evidence-v1.json", None),
        ("thread-scaling-evidence-v1.json", None),
        (VARIANT_RECEIPT, None),
        (MB_PLS_RECEIPT, None),
        (SPECTRAL_CPU, None),
        (ROLES, None),
        (DEDICATED, path.parent / "dedicated" / DEDICATED if (path.parent / "dedicated" / DEDICATED).is_file() else None),
        (CUDA_ARTIFACT, None),
        *((name, None) for name in SCOPED_PROFILES),
    )
    for filename, explicit in sources:
        source = Path(explicit) if explicit else path.with_name(filename)
        if not explicit and not source.is_file():
            continue
        if filename in SCOPED_PROFILES and not direct_check(filename, companions.get("coverage-v1.json", ({}, None))[0]):
            continue
        blob = source.read_bytes()
        hashes[filename] = hashlib.sha256(blob).hexdigest()
        receipt = json.loads(blob)
        source_revision = receipt.get("source_revision") if filename in {ROLES, DEDICATED} else receipt.get("release_sha")
        if evidence["release_sha"] != source_revision or (
            "source_dirty" in receipt and evidence["source_dirty"] != receipt["source_dirty"]
        ):
            raise ValueError(f"{filename} and prediction evidence have different source provenance")
        if filename == CUDA_ARTIFACT:
            verify_cuda_receipt(source, receipt, candidate_library(companions))
        companions[filename] = (receipt, source)
    catalog = companions.get("catalog-execution-v1.json")
    if catalog:
        recorded = catalog[0]["artifacts"]
        inputs = ("predict-evidence-v1.json", "family-evidence-v1.json", "registry-evidence-v1.json",
                  "compute-variants-evidence-v1.json", "synthetic-registry-evidence-v1.json", ROLES, DEDICATED,
                  VARIANT_RECEIPT, MB_PLS_RECEIPT, CUDA_ARTIFACT, *(name for name in SCOPED_PROFILES if name in companions))
        stale = [name for name in inputs if hashes.get(name) != recorded.get(name, {}).get("sha256")]
        if stale:
            if os.environ.get("N4M_COMPARISON_PREVIEW") == "1":
                companions.pop("catalog-execution-v1.json")
            else:
                raise ValueError("Catalog report does not match the evidence bytes: " + ", ".join(stale))
    standalone = path.parent / "standalone-native"
    library = candidate_library(companions)
    if library and "catalog-execution-v1.json" in companions:
        if (standalone / STANDALONE).is_file():
            companions[STANDALONE] = load_standalone(standalone, evidence["release_sha"], library)
        matched = path.parent / "matched-diagnostic-hosts"
        if (matched / MATCHED_DIAGNOSTICS).is_file():
            companions[MATCHED_DIAGNOSTICS] = load_matched_diagnostics(matched, evidence["release_sha"], library)
        if (matched / MATCHED_WITNESSES).is_file():
            companions[MATCHED_WITNESSES] = load_matched_witnesses(matched, evidence["release_sha"], library)
    direct_spectral = path.parent / "matched-direct-spectral-hosts"
    if (direct_spectral / MATCHED_DIRECT_SPECTRAL).is_file():
        if not {"coverage-v1.json", "catalog-execution-v1.json"} <= companions.keys():
            raise ValueError("Matched direct spectral evidence needs the coverage and catalog reports that admitted its scenarios")
        companions[MATCHED_DIRECT_SPECTRAL] = load_matched_direct_spectral(direct_spectral, evidence["release_sha"], companions)
    return evidence, companions


def _copy_receipt(source, receipt, destination, expected_sha=None):
    blob = source.read_bytes()
    if json.loads(blob) != receipt or (expected_sha and hashlib.sha256(blob).hexdigest() != expected_sha):
        raise ValueError(f"{source.name} changed during the documentation build")
    destination.write_bytes(blob)


def _link_campaign_recipes(details, source):
    """Attach verified recipe downloads to the SDK operands that used them."""
    if not source.is_dir():
        raise ValueError(f"Campaign recipe directory does not exist: {source}")
    files = {}
    for path in sorted(source.iterdir()):
        if path.is_file() and re.fullmatch(r"[a-f0-9]{64}\.(?:json|ya?ml)", path.name):
            files.setdefault(path.stem, path)
    assets = {}
    for detail in details.values():
        runs = [run for row in detail["rows"] for run in (row["left"], row["right"])]
        runs.extend(detail["unpaired"])
        for run in runs:
            path = files.get(run.get("recipe_sha256")) if run["mode"] == "sdk" else None
            if path is None:
                continue
            if path.name not in assets:
                payload = path.read_bytes()
                if hashlib.sha256(payload).hexdigest() != path.stem:
                    raise ValueError(f"Campaign recipe differs from its recorded digest: {path.name}")
                assets[path.name] = payload
            run["recipe_download"] = f"_static/anchored-campaign/recipes/{path.name}"
    return assets


def configure_comparison(app, docs):
    views = {}
    protocols = {}
    companions = {}
    predict_path = os.environ.get("N4M_PREDICT_EVIDENCE")
    direct_path = os.environ.get("N4M_DIRECT_PREVIEW_ROOT")
    if direct_path and (predict_path or os.environ.get("N4M_COMPARISON_PREVIEW") != "1"):
        raise ValueError("Direct-only evidence requires the local comparison preview and its own revision")
    if predict_path:
        evidence, companions = load_qualification(Path(predict_path), os.environ.get("N4M_FAMILY_EVIDENCE"),
                                                 os.environ.get("N4M_REGISTRY_EVIDENCE"))
        if evidence["source_dirty"] and os.environ.get("N4M_COMPARISON_PREVIEW") != "1":
            raise ValueError("Dirty-source prediction evidence is only valid for a local preview")
        expected = os.environ.get("N4M_EVIDENCE_SHA")
        if expected and (evidence["release_sha"] != expected or evidence["source_dirty"]):
            raise ValueError("Prediction evidence does not qualify the selected source SHA")
        recorded = {"predict-evidence-v1.json": evidence}
        for name, (receipt, path) in companions.items():
            formatter = {STANDALONE: standalone_protocols, MATCHED_DIAGNOSTICS: diagnostic_protocols,
                         MATCHED_WITNESSES: diagnostic_protocols,
                         MATCHED_DIRECT_SPECTRAL: matched_direct_spectral_protocols}.get(name)
            recorded[name] = formatter(receipt) if formatter else receipt
            if name in SCOPED_PROFILES:
                cells = verified_cases(name, receipt, path, companions["coverage-v1.json"][0])
                recorded[name] = {**receipt, "cells": cells}
        protocols = protocol_sections(recorded, link_source=os.environ.get("N4M_COMPARISON_PREVIEW") != "1")
        views["predict"] = presentation(docs, evidence, "predict", companions)
    qualified = qualification_passed(companions)
    release_site = os.environ.get("N4M_REQUIRE_RELEASE_EVIDENCE") == "1"
    if release_site and (not qualified or os.environ.get("N4M_EVIDENCE_SHA") != evidence["release_sha"]):
        raise ValueError("Publishing Methods documentation requires a qualified exact-revision report")
    site_source = None
    if release_site:
        from scripts.stage_qualified_site import (
            SITE_SOURCE_RECEIPT,
            site_source_receipt,
        )

        measured = evidence["release_sha"]
        revision = os.environ.get("N4M_SITE_SHA", measured)
        if revision != measured:
            checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=docs).decode().strip()
            dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=docs)
            if checkout != revision or dirty:
                raise ValueError("Publication requires a clean checkout of N4M_SITE_SHA")
        site_source = site_source_receipt(revision, measured)
        if revision != measured:
            views["predict"]["caption"] = f"Release {revision[:12]} · {views['predict']['caption']}"
            views["predict"]["sources"].append({"name": "Release and measurement revisions", "path": SITE_SOURCE_RECEIPT})
    if direct_path:
        companions = load_direct_qualification(Path(direct_path))
        coverage = companions["coverage-v1.json"][0]
        report = companions["catalog-execution-v1.json"][0]
        data = build_catalog_comparison(docs)
        verified = {}
        for name in SCOPED_PROFILES:
            if name not in companions:
                continue
            receipt, path = companions[name]
            cells = verified_cases(name, receipt, path, coverage)
            add_direct_evidence(data, name, receipt, cells)
            verified[name] = {**receipt, "cells": cells}
        for method in data["methods"]:
            result = report["methods"][method["id"]]
            method["validation"] = result["validation"]
            add_missing_bindings(method, result.get("missing_bindings", ()))
            add_portable_binding_profiles(method, result.get("portable_binding_profiles", ()))
            add_named_workflow_scenarios(method, result.get("named_workflow_scenarios", ()))
            add_portable_stack_scenarios(method, result.get("portable_stack_scenarios", ()))
            apply_reviewed_limits(method, result)
        protocols = protocol_sections(verified, link_source=False)
        data["source"] = "coverage-v1.json"
        data["caption"] = (f"Development preview · {coverage['release_sha'][:12]} · "
                           f"{data['scenarioCount']} verified direct comparison scenarios")
        views["predict"] = data
    elif not predict_path:
        views["catalog"] = presentation(docs, None, "catalog")
    role_cpu = None
    if predict_path:
        role_cpu_path = Path(predict_path).parent / "cpu-roles-verified" / ROLE_CPU
        if role_cpu_path.is_file():
            role_cpu = json.loads(role_cpu_path.read_bytes())
            if role_cpu != summarize_cpu_builds(role_cpu_path.parent, role_cpu["fixtures"], evidence["release_sha"]):
                raise ValueError("Public-role CPU variant results differ from the measured outputs")
            add_role_cpu_builds(views["predict"], role_cpu)
            views["predict"]["sources"].append({"name": "Public-role CPU build measurements", "path": ROLE_CPU})
    public_revision = evidence["release_sha"] if release_site else None
    evidence_revision = evidence["release_sha"] if predict_path else None
    pipeline_preview, pipeline_entries = configure_pipeline_preview(views, public_revision, evidence_revision)
    app.config.html_context["pipeline_preview"] = pipeline_preview is not None
    labels = {"predict": "Current validation results", "catalog": "Method catalog"}
    app.config.html_context["comparison_sets"] = [(key, labels[key]) for key in views]
    app.config.html_context["comparison_primary_file"] = next(iter(views.values()))["source"]
    reports = companions.get("catalog-execution-v1.json", ({}, None))[0].get("methods", {})
    from scripts import sdk_release_matrix as release_matrix

    methods = {method["id"]: method for view in views.values() for method in view["methods"]}
    matrix = None
    routes = []
    if pipeline_preview is not None and predict_path:
        index_bytes = pipeline_index_bytes(pipeline_entries, methods)
        matrix = release_matrix.build_matrix(
            pipeline_preview, views["predict"], Path(predict_path).parent,
            reports, evidence["release_sha"], evidence["source_dirty"], projected_index=index_bytes,
        )
        if public_revision and not matrix["release_ready"]:
            raise ValueError(release_matrix.gap_message(matrix))
        apply_audited_validation(views["predict"], matrix, reports)
        alignment = release_matrix.shared_fixture_alignment(views["predict"], matrix)
        paired, required = alignment["paired"], alignment["required"]
        views["predict"]["caption"] += f" · C++ verified on {paired}/{required} shared CLI/n4a fixtures"
        routes = release_matrix.missing_cli_routes(views["predict"], matrix)
        pending_routes = Counter(row["method"] for row in routes)
        if not matrix["release_ready"]:
            views["predict"]["caption"] += " · n4a matrix qualification incomplete"
        if routes:
            views["predict"]["caption"] += f" · {len(routes)} shared CLI route comparisons open"
        for method in views["predict"]["methods"]:
            if (fixtures := alignment["methods"].get(method["id"])) and fixtures["missing"]:
                method["validation"] = {**method["validation"], "status": "pending",
                                        "reason": "Shared CLI and n4a fixtures remain to be verified."}
            elif count := pending_routes[method["id"]]:
                method["validation"] = {**method["validation"], "status": "pending",
                                        "reason": f"Shared fixtures still require {count} standalone route comparisons."}
        if public_revision and paired != required:
            raise ValueError(f"Shared CLI and n4a fixtures need {required - paired} verified CLI counterparts")
        if public_revision and routes:
            raise ValueError(f"{len(routes)} standalone route comparisons remain open on the shared fixtures")
    inventory = validation_inventory(views.get("predict", {"methods": []}), reports, matrix, routes)
    anchor_details = None
    landing_details = None
    campaign_recipes = {}
    timing_reviews = {}
    recipe_root = os.environ.get("N4M_CAMPAIGN_RECIPE_DIR")
    campaign = case_file(docs)
    if not (os.environ.get("N4M_ANCHORED_CAMPAIGN") or predict_path or direct_path):
        campaign = docs / "benchmarks/mf1/anchored-campaign.json.gz"
    cohort = None
    if campaign.parent == docs / "benchmarks/mf1" or campaign.with_name("reference-problems.json.gz").is_file():
        cohort, problems = load_companions(campaign)
        # The campaign records the register it attributed cells to. The current register may
        # update descriptions and compatibility or drop entries, but not re-identify them.
        recorded = {entry["id"]: entry for entry in problems["register"]["entries"]}
        register = json.loads((docs.parent / "parity/discrepancy_register.json").read_bytes())["entries"]
        for entry in register:
            before = recorded.get(entry["id"])
            if not before or (before["method_id"], before.get("reference_id")) != (entry["method_id"], entry.get("reference_id")):
                raise ValueError(f"The campaign and discrepancy register differ for {entry['id']}")
        current = {entry["id"] for entry in register}
        issues = {}
        for cell in problems["discrepancies"]:
            for entry in cell["register_ids"]:
                if entry in current:
                    issues.setdefault(entry, []).append(cell)
        app.config.html_context["sdk_campaign"] = True
        problem_context = dict(
            issue_cells=issues, issue_count=len(problems["discrepancies"]),
            wasm_controls=[(key, host) for key, evidence in cohort.items() for host in evidence["hosts"]
                           if host.get("cross_runtime")],
        )
    if os.environ.get("N4M_ANCHORED_CAMPAIGN") and not campaign.is_file():
        raise FileNotFoundError(f"Reference campaign does not exist: {campaign}")
    if campaign.is_file() or not (predict_path or direct_path):
        if not cohort and campaign.is_file() and not os.environ.get("N4M_ANCHORED_CAMPAIGN"):
            timing_reviews = read_reviews(docs / "benchmarks" / CATEGORY_TIMINGS)
        cards, anchor_details = build_catalog(docs, methods.values(), timing_reviews, sdk_pending=True,
                                              cohort=cohort, campaign=campaign)
        if cohort:
            problem_context["outside_pairs"] = {
                method: [row for row in detail["reference_pairs"] if row.get("equivalence") == "outside"]
                for method, detail in anchor_details.items() if detail["reference_pairs"]
            }
            for card in cards:
                if card["status"] != problems["methods"][card["id"]]["status"]:
                    raise ValueError(f"Method verdict differs from campaign for {card['id']}")
            present_verdicts(cards)
            # Keep large per-cell descriptions out of the global Sphinx config.
            # Ordinary article pages only need the injected validation panel.
            families = catalog_families(cards)
            columns = matrix_columns(cards)

            def campaign_context(_, name, template, context, doctree):
                if name in {"index", "matrix", "validation"}:
                    context.update(anchored_catalog=cards, anchored_families=families, anchored_columns=columns,
                                   landing_catalog=cards, landing_families=families)
                elif name == "divergence-register":
                    context.update(problem_context)

            app.connect("html-page-context", campaign_context)
        elif campaign.is_file():
            # The catalogue browses the archived campaign in both modes. Keep the
            # current qualification views on their existing SDK update policy.
            landing_cards, landing_details = build_catalog(docs, methods.values(), {}, browse_archive=True)
            verdict_fields = ("status", "evidence", "notes", "study", "verdict_summary", "reference_discrepancy_ids")
            for card in cards:
                archived_card = landing_details[card["id"]]["method"]
                for field in verdict_fields:
                    if field in card:
                        archived_card[field] = card[field]
                    else:
                        archived_card.pop(field, None)
            present_verdicts(landing_cards)
            app.config.html_context["landing_catalog"] = landing_cards
            app.config.html_context["landing_families"] = catalog_families(landing_cards)
        if recipe_root:
            campaign_recipes = _link_campaign_recipes(anchor_details, Path(recipe_root))
        if not cohort:
            present_verdicts(cards)
            app.config.html_context["anchored_catalog"] = cards
            app.config.html_context["anchored_families"] = catalog_families(cards)
            app.config.html_context["anchored_columns"] = matrix_columns(cards)
        app.config.html_context["anchored_download"] = campaign.is_file() and campaign.suffix == ".gz"
        progress = {}
        for card in cards:
            category = card["id"].partition(".")[0]
            row = progress.setdefault(category, Counter())
            row["fixtures"] += card["fixtures"]
            if card["timing_review"] == "sampled":
                detail = anchor_details[card["id"]]
                row["sampled"] += 1
                row["cli"] += card["scores"]["cli"]["timed"]
                row["cli_reference_only"] += card["scores"]["cli"].get("reference_calls_only", 0)
                row["sdk"] += card["scores"]["sdk"]["timed"]
                row["sdk_reference_only"] += card["scores"]["sdk"].get("reference_calls_only", 0)
                row["method"] += card["scores"]["sdk"].get("operator_timed", 0)
                row["excluded"] += len(detail["timing_gaps"])
                expected = {
                    (run["mode"], run["fixture"]) for run in detail["rows"] if run["relation"] == "primary"
                }
                reported = {
                    (mode, pair["fixture"])
                    for mode in ("cli", "sdk") for pair in detail[f"{mode}_timing_pairs"]
                }
                reported.update(
                    ("cli" if gap["profile"] == "CLI timing" else "sdk", gap["fixture"])
                    for gap in detail["timing_gaps"]
                )
                row["pending"] += len(expected - reported)
        app.config.html_context["timing_review_progress"] = [
            (category, FAMILY_LABELS.get(category, category.replace("_", " ").capitalize()), timing)
            for category, timing in sorted(progress.items()) if not cohort
        ]
    direct_binding_gaps = {row["id"]: missing for group in inventory for row in group["rows"]
                           if (missing := native_binding_gaps(row))}
    if public_revision and direct_binding_gaps:
        count = sum(map(len, direct_binding_gaps.values()))
        examples = ", ".join(sorted(direct_binding_gaps)[:5])
        raise ValueError(f"{count} standalone binding checks remain on {len(direct_binding_gaps)} methods. "
                         f"Examples include {examples}.")
    if any(group["rows"] for group in inventory):
        app.config.html_context["validation_inventory"] = inventory
        app.config.html_context["validation_routes"] = VALIDATION_ROUTES
        app.config.html_context["sdk_validation_routes"] = SDK_VALIDATION_ROUTES
        app.config.html_context["native_binding_pending_methods"] = len(direct_binding_gaps)
    if matrix is not None:
        expose_audited_comparisons(views["predict"]["methods"], pipeline_entries, matrix)
    package = Path(os.environ.get("N4M_UI_PACKAGE_DIR") or docs / "_build/ui/node_modules/nirs4all-ui")
    renderer = package / "dist/methodComparison/comparisonSummaryTable.js"
    # Recorded evidence, source injection and the table layout affect output.
    digest = hashlib.sha256(json.dumps((views, protocols), sort_keys=True, ensure_ascii=True).encode())
    digest.update(Path(__file__).read_bytes())
    if anchor_details is not None:
        digest.update(campaign.read_bytes() if campaign.is_file() else b"")
        digest.update(Path(__file__).with_name("anchored_campaign.py").read_bytes())
        digest.update(Path(__file__).with_name("validation_panels.py").read_bytes())
        if cohort:
            digest.update(Path(__file__).with_name("sdk_campaign.py").read_bytes())
            for path in sorted(campaign.parent.glob("reference-*.json.gz")):
                digest.update(path.read_bytes())
        digest.update((docs.parent / "scripts" / "campaign_reference_warning.py").read_bytes())
        for name in (FIXTURE_SETTINGS, FIXTURE_LABELS, SDK_TIMINGS, CLI_TIMINGS, AUGMENTATION_SDK_TIMINGS, *OPERATOR_TIMING_FILES):
            evidence_path = docs / "benchmarks" / name
            if evidence_path.is_file():
                digest.update(evidence_path.read_bytes())
        for name, receipt in timing_reviews.items():
            digest.update(name.encode())
            digest.update(receipt)
        replay_path = docs / CANDIDATE_REPLAY
        if replay_path.is_file():
            digest.update(replay_path.read_bytes())
        digest.update(json.dumps(sorted(campaign_recipes)).encode())
        assets = digest.copy()
        for name in ("anchored-catalog.js", "campaign.css", "campaign-ui.js", "comparison.css",
                     "fixture-labels.css", "fixture-labels.js", "method-results.js", "validation-matrix.js"):
            assets.update((docs / "_static" / name).read_bytes())
        browser_bundle = package / "dist/browser/nirs4all-ui-browser.iife.js"
        if browser_bundle.is_file():
            assets.update(browser_bundle.read_bytes())
        app.config.html_context["anchored_cache_key"] = assets.hexdigest()[:12]
    if renderer.is_file():
        digest.update(renderer.read_bytes())
    app.add_config_value("methods_evidence_digest", digest.hexdigest(), "env")
    app.add_css_file("comparison-ui/methodEvidence.css")
    app.add_js_file("method-summary.js", loading_method="defer")
    _install_method_evidence(app, views, protocols, renderer, anchor_details)

    def publish(_, exception):
        if exception or app.builder.format != "html":
            return
        out = Path(app.outdir) / "_static"
        out.mkdir(exist_ok=True)
        _stage_ui(package, out)
        if anchor_details is not None:
            publish_details(out, anchor_details)
            if landing_details is not None:
                publish_details(out, landing_details, directory_name="catalogue-campaign")
            if campaign_recipes:
                recipe_dir = out / "anchored-campaign" / "recipes"
                recipe_dir.mkdir(exist_ok=True)
                for name, blob in campaign_recipes.items():
                    (recipe_dir / name).write_bytes(blob)
            if campaign.is_file() and campaign.suffix == ".gz":
                shutil.copyfile(campaign, out / "anchored-campaign" / "measurements.json.gz")
            if cohort:
                for path in campaign.parent.glob("reference-*.json.gz"):
                    shutil.copyfile(path, out / "anchored-campaign" / path.name)
            if not cohort and replay_path.is_file() and not os.environ.get("N4M_ANCHORED_CAMPAIGN"):
                shutil.copyfile(replay_path, out / "anchored-campaign" / replay_path.name)
            for name in (CLI_TIMINGS, SDK_TIMINGS, AUGMENTATION_SDK_TIMINGS, *OPERATOR_TIMING_FILES):
                timing_path = docs / "benchmarks" / name
                if not cohort and timing_path.is_file() and not os.environ.get("N4M_ANCHORED_CAMPAIGN"):
                    shutil.copyfile(timing_path, out / "anchored-campaign" / name)
            for name, receipt in timing_reviews.items():
                target = out / "anchored-campaign" / CATEGORY_TIMINGS / name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(receipt)
        stage_pipeline_preview(pipeline_preview, pipeline_entries, docs.parent, out, methods)
        from scripts.stage_qualified_site import SITE_SOURCE_RECEIPT

        (out / SITE_SOURCE_RECEIPT).unlink(missing_ok=True)
        if public_revision:
            from scripts.stage_qualified_site import SDK_SITE_RECEIPT, sdk_site_receipt

            sdk_receipt = sdk_site_receipt(out / "pipeline-preview", public_revision, set(reports))
            _write(out / SDK_SITE_RECEIPT, sdk_receipt)
            _write(out / SITE_SOURCE_RECEIPT, site_source)
        (out / release_matrix.MATRIX_RECEIPT).unlink(missing_ok=True)
        if matrix is not None:
            published = (out / "pipeline-preview" / "index.json").read_bytes()
            if hashlib.sha256(published).hexdigest() != matrix["sdk_index_sha256"]:
                raise ValueError("The published pipeline index differs from the audited index")
            _write(out / release_matrix.MATRIX_RECEIPT, matrix)
        if role_cpu is not None:
            _write(out / ROLE_CPU, role_cpu)
        for name in ("bench-data.json", "comparison-archive.json"):
            (out / name).unlink(missing_ok=True)
        for key in {"catalog", "predict"} - views.keys():
            (out / f"comparison-{key}.json").unlink(missing_ok=True)
        for key, view in views.items():
            _write(out / f"comparison-{key}.json", view)
        if predict_path:
            path = Path(predict_path)
            _stage_arrays(evidence, path.parent, out)
            catalog = companions.get("catalog-execution-v1.json")
            digests = catalog[0]["artifacts"] if catalog else {}
            _copy_receipt(path, evidence, out / views["predict"]["source"],
                          digests.get(path.name, {}).get("sha256"))
        if predict_path or direct_path:
            catalog = companions.get("catalog-execution-v1.json")
            digests = catalog[0]["artifacts"] if catalog else {}
            if any(group["rows"] for group in inventory):
                write_validation_csv(out / "method-validation.csv", inventory, matrix)
            for name, (receipt, source) in companions.items():
                if name in {ROLES, DEDICATED}:
                    continue
                if "cells" in receipt:
                    _stage_arrays(receipt, source.parent, out)
                _copy_receipt(source, receipt, out / name, digests.get(name, {}).get("sha256"))

    app.connect("build-finished", publish)


def _stage_ui(package, out):
    script = package / "dist/browser/nirs4all-ui-browser.iife.js"
    if not script.is_file() or b"mountMethodComparison" not in script.read_bytes():
        raise RuntimeError("Stage nirs4all-ui for the documentation build with scripts/stage_comparison_ui.sh, or set N4M_UI_PACKAGE_DIR to its built package.")
    vendor = out / "comparison-ui"
    vendor.mkdir(exist_ok=True)
    for path in (script, script.parent / "browser.css", package / "assets/methodEvidence.css",
                 package / "LICENSE", package / "LICENSING.md", package / "THIRD_PARTY_NOTICES.md"):
        shutil.copyfile(path, vendor / path.name)
    shutil.copytree(package / "assets/method-languages", vendor / "method-languages", dirs_exist_ok=True)
    # Official marks for the campaign pages: Methods identifies n4m, nirs4all the n4a mode.
    brand = vendor / "brand"
    brand.mkdir(exist_ok=True)
    shutil.copyfile(package / "assets/brands/nirs4all-methods/icon.svg", brand / "methods-icon.svg")
    shutil.copyfile(package / "assets/brand/nirs4all/icon.svg", brand / "nirs4all-icon.svg")
    shutil.copyfile(package / "assets/styles/nirs4all-default.css", vendor / "nirs4all-default.css")
    shutil.copytree(package / "LICENSES", vendor / "LICENSES", dirs_exist_ok=True)
