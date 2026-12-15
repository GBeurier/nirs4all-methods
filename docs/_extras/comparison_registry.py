"""Project registry fit-output evidence, keeping each operand's version and timing."""

import re

from comparison_data import check_outcome, seed_fields

from benchmarks.cross_binding.qualify_mb_pls_r import (
    EQUAL_BLOCK_EXTERNAL_NOTE,
    EQUAL_BLOCK_METHOD,
    PRESET,
)
from benchmarks.cross_binding.replay_evidence import read_output
from benchmarks.parity_timing._comparator import (
    NEAR_ZERO_REFERENCE_RMSE,
    reference_parity,
)
from benchmarks.parity_timing.reference_identity import is_owner_reference

VARIANT_RECEIPT = "native-variant-registry-diagnostics-v1.json"
MB_PLS_RECEIPT = "mb-pls-r-heldout-evidence-v1.json"
BUILD_LABELS = {"dev-release": "Portable", "blas-on": "BLAS", "omp-on": "OpenMP",
                "blas-omp": "BLAS + OpenMP"}


def _implementation_type(key, operand):
    if key == "native_c_abi" or operand.get("kind") == "native":
        return "build"
    if key == "registry_pls4all" or operand.get("kind") in {"binding", "pls4all_binding"}:
        return "binding"
    return None


def _operand(key, data):
    versions = data.get("versions", {})
    implementation = _implementation_type(key, data)
    backend = key.removeprefix("ref_")
    package_key = backend.removeprefix("r_").removeprefix("python_").lower()
    package = next((name for name in versions if name.lower() == package_key), None)
    if key == "registry_pls4all":
        name = "Methods · " + data["build_slot"]
        version = versions.get("pls4all") or versions.get("libn4m") or data.get("version")
    else:
        name = versions.get("reference_library") or data.get("library") or package or backend
        version = (data.get("version") or data.get("library_version") or versions.get("libn4m")
                   or data.get("native_version") or (versions.get(package) if package else None))
    if data.get("linkage"):
        name += f' ({data["linkage"]})'
    runtime = versions.get("language") or ""
    language = "Octave" if runtime.startswith("GNU Octave ") else data.get("language", "Unrecorded")
    record = {"name": name, "language": language, "version": version, "status": data["status"]}
    if key == "ref_python_numpy" and versions.get("reference_profile") == "Equal block scores":
        record.update(symbol="EqualBlockMBPLS", analyticalControl=True)
    if key == "native_c_abi":
        record["executionRoute"] = "native_c_abi"
    if symbol := data.get("fit_symbol") or data.get("predict_symbol") or data.get("symbol"):
        record["symbol"] = symbol
    notes = [versions.get("reference_profile"), versions.get("runtime"), data.get("reason")]
    if language == "Octave":
        notes.append(runtime)
    if implementation:
        record["implementationType"] = implementation
        if implementation == "binding":
            record["bindingRoute"] = key
        if key == "registry_pls4all":
            notes.append(f"Registry binding · requested threads {data['requested_threads']}")
        else:
            notes.extend([data.get("fit_symbol"), data.get("predict_symbol")])
            if data.get("language_version"):
                notes.append(f'{record["language"]} {data["language_version"]}')
            if data.get("effective_threads") is not None:
                notes.append(f'Context threads {data["effective_threads"]}')
    timing = data.get("timing")
    if timing:
        if timing["unit"] != "ms":
            raise ValueError(f"Unknown timing unit for {key}")
        record.update(milliseconds=timing["value"], statistic=timing["statistic"], samples=timing["sample_count"])
        record["timingScope"] = timing["scope"]
        if timing.get("comparability") == "backend-specific boundaries":
            record["timingComparable"] = False
        notes.append(timing["scope"])
        if timing.get("warmup_included"):
            notes.append("warm-up included")
    score = data.get("score")
    if score and score.get("value") is not None:
        record["score"] = {"value": score["value"], "metric": f'{score["metric"]} ({score["unit"]})'}
    record["note"] = " · ".join(filter(None, notes))
    return record


def _active_reference(cell, native_key):
    canonical = cell.get("canonical_reference")
    candidates = [
        edge["right"] for edge in cell["comparisons"]
        if edge["left"] == native_key and edge["right"] is not None
        and check_outcome(edge["status"]) in {"pass", "fail"}
        and cell["operands"][edge["right"]]["status"] == "measured"
        and not _implementation_type(edge["right"], cell["operands"][edge["right"]])
        and not is_owner_reference(edge["right"], cell["operands"][edge["right"]].get("library"),
                                   cell["operands"][edge["right"]].get("versions", {}).get("reference_library"))
    ]
    if canonical in candidates:
        return canonical
    return None if native_key == "native_c_abi" else next(iter(candidates), None)


def _annotate_recorded_references(measurements, diagnostics):
    for diagnostic in diagnostics:
        operand = measurements.get(diagnostic.get("backend"))
        note = diagnostic.get("note")
        if not operand or operand["status"] != "measured" or not note:
            continue
        operand["note"] = " · ".join(filter(None, (operand.get("note"), note)))
        if diagnostic["backend"] == "ref_python_numpy" and note.startswith(
            "In-tree NumPy port of Liquet et al. 2016 group sparse PLS "
        ):
            operand.update(name="sgpls_numpy_port", symbol="Group-sparse NumPy control", analyticalControl=True)
        package = diagnostic["library"]
        if package == "scikit-learn":
            package = "sklearn"
        pattern = rf"^(?:R |Bioconductor )?({re.escape(package)}(?:::|\.)[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)"
        if "symbol" not in operand and (match := re.match(pattern, note, flags=re.IGNORECASE)):
            operand["symbol"] = match[1]


def _aligned_output_tolerance(policy, difference):
    if not policy or policy.get("tolerance") is None:
        return None
    metric = difference["metric"]
    policy_metric = policy["metric"]
    if metric == "RMSE" and policy_metric == "rmse_rel":
        tolerance, bound = NEAR_ZERO_REFERENCE_RMSE, "maximum"
    elif metric == "relative RMSE" and policy_metric == "rmse_rel":
        tolerance, bound = policy["tolerance"], "maximum"
    elif metric == "Jaccard overlap" and policy_metric == "jaccard_overlap":
        tolerance, bound = policy["tolerance"], "minimum"
    else:
        return None
    value = difference["value"]
    if (value >= tolerance if bound == "minimum" else value <= tolerance):
        return {"tolerance": tolerance, "acceptance": bound}
    return None


def add_registry_evidence(view, evidence, evidence_dir=None, *, featured_reference=None):
    if evidence["schema_version"] != 1:
        raise ValueError("Unsupported registry evidence schema")
    if evidence_dir is not None:
        from benchmarks.cross_binding.registry_pairwise import (
            compare_third_party_outputs,
        )

    methods = {m["id"]: m for m in view["methods"]}
    featured_methods = set()
    pages = {m["documentation"].removeprefix("methods/").removesuffix(".html"): m
             for m in methods.values() if m.get("documentation")}
    for cell in evidence["cells"]:
        key = cell["method"]
        method = methods.get(cell.get("catalog_id")) or methods.get(f"registry.{key}")
        if not method:
            # Keep an unmapped operation visible without attaching its result to a different API.
            method = {"id": f"registry.{key}", "name": key, "family": "Registry operations",
                      "scenarios": [], "evidenceNote": "Registry operation without a unique catalog attribution."}
            if key in pages:
                method["documentation"] = pages[key]["documentation"]
            view["methods"].append(method)
            methods[method["id"]] = method
        case = cell["scenario"]
        measurements = {k: _operand(k, data) for k, data in cell["operands"].items()}
        _annotate_recorded_references(measurements, cell.get("reference_diagnostics", ()))
        standalone = "native_c_abi" in measurements
        native_key = "native_c_abi" if standalone else "registry_pls4all"
        canonical = _active_reference(cell, PRESET if PRESET in measurements else native_key)
        if featured_reference == "ref_r_multiblock" and featured_reference in measurements:
            reference = measurements[featured_reference]
            reference["symbol"] = "multiblock::mbpls"
            if standalone and any(edge["left"] == native_key and edge["right"] == featured_reference
                                  and edge.get("tolerance") is not None and edge.get("value") is not None
                                  for edge in cell["comparisons"]):
                canonical = featured_reference
            if (standalone and method["id"] == EQUAL_BLOCK_METHOD and featured_reference != canonical
                    and evidence_dir is not None and any(edge["left"] == native_key
                        and edge["right"] == featured_reference and edge["status"] == "related_comparison"
                        for edge in cell["comparisons"])):
                recorded = cell["operands"]
                candidate = read_output(evidence_dir, recorded[featured_reference]["output"])
                baseline = read_output(evidence_dir, recorded[native_key]["output"])
                difference = reference_parity(candidate, baseline, 0)
                reference.update(nativeDelta={"metric": "Relative RMSE", "value": difference.rmse_rel},
                                 nativeCheck="informational", externalWarning=True,
                                 note=" · ".join((reference["note"], EQUAL_BLOCK_EXTERNAL_NOTE)))
        former = cell.get("canonical_reference")
        if former and former != canonical and former in measurements:
            measurements[former]["note"] += " · Recorded reference is not qualified as a comparison basis for this scenario."
        native = measurements.get(native_key)
        if native and not standalone:
            native["primaryBinding"] = True
        diagnostic = former if not canonical and former in measurements and not is_owner_reference(
            former, measurements[former]["name"],
        ) and any(
            edge.get("right") == former and edge["status"] == "related_comparison"
            and edge.get("value") is not None
            for edge in cell["comparisons"]
        ) else None
        reference_policy = next((edge for edge in cell["comparisons"]
                                 if canonical and edge["left"] == native_key and edge.get("right") == canonical), None)
        for comp in cell["comparisons"]:
            row = measurements[comp["left"]]
            row["note"] = " · ".join(filter(None, [row["note"], comp.get("reason")]))
            right = comp.get("right")
            if right == canonical and canonical and comp["left"] != canonical:
                if comp["status"] == "reference_variant":
                    row["referenceCheck"] = "informational"
                    row["note"] += f" · Reference variant. Compare MBAnalysis with the {PRESET} preset."
                else:
                    row["referenceCheck"] = check_outcome(comp["status"])
                field = "referenceDelta"
            elif standalone and right == native_key and comp["left"] != native_key:
                row["nativeCheck"] = check_outcome(comp["status"])
                field = "nativeDelta"
            elif diagnostic and right == diagnostic and comp["status"] == "related_comparison":
                row["diagnosticCheck"] = "informational"
                field = "diagnosticDelta"
            else:
                continue
            if comp.get("value") is not None:
                metric = comp["metric"]
                if comp.get("direction") == "higher_is_better":
                    metric += " (higher is better)"
                row[field] = {"value": comp["value"], "metric": metric}
                if field != "diagnosticDelta" and check_outcome(comp["status"]) in {"pass", "fail"}:
                    row[field].update(
                        tolerance=comp.get("tolerance"),
                        acceptance="minimum" if comp.get("direction") == "higher_is_better" else "maximum",
                    )
        pairs = compare_third_party_outputs(evidence_dir, cell) if evidence_dir is not None else []
        for pair in pairs:
            row = measurements[pair["left"]]
            if pair["right"] == canonical and row.get("referenceCheck") in {None, "informational"}:
                difference = row["referenceDelta"] = dict(pair["difference"])
                if bound := _aligned_output_tolerance(reference_policy, difference):
                    row["referenceCheck"] = "pass"
                    difference.update(bound)
                    row["note"] += " · Output agrees within the recorded reference tolerance on this input."
                else:
                    row["referenceCheck"] = "informational"
                    row["note"] += " · Separate protocol or comparison without a compatible acceptance rule."
        names = {key: record["name"] for key, record in measurements.items()}
        for operand, name in names.items():
            if sum(value == name for value in names.values()) > 1:
                measurements[operand]["name"] = f"{name} ({operand.removeprefix('ref_')})"
        libraries = []
        variants = [native] if native and not standalone else []
        for operand, record in measurements.items():
            if operand in (canonical, native_key):
                continue
            if "implementationType" in record or is_owner_reference(operand, record["name"]):
                record.setdefault("implementationType", "binding")
                variants.append(record)
            else:
                libraries.append(record)
        profile = case.get("distribution")
        experiment = f"Synthetic {profile.replace('_', ' ')}" if profile else "Registry"
        if case.get("profile_label"):
            experiment = f"{case['profile_label']} · {experiment}"
        units = (
            f" · X × {case['input_scale']:g} + {case['input_offset']:g}"
            if case.get("input_scale", 1) != 1 or case.get("input_offset", 0) != 0
            else ""
        )
        scenario = {
            **seed_fields(method, case.get("parameters"), case.get("seed")),
            "id": case["id"], "label": f"{experiment} {key} · {case['rows']} × {case['features']}{units} · seed {case['seed']} · {cell['status']}",
            "reference": measurements.get(canonical),
            "diagnosticReferenceName": measurements[diagnostic]["name"] if diagnostic else None,
            "status": cell["status"],
            "comparisonProtocol": (f"{evidence['profile']} · {case.get('profile_label') or cell['operation']}"
                                   if case.get("distribution") else None),
            "libraries": libraries, "variants": variants,
            "thirdPartyPairs": [{**pair, "left": measurements[pair["left"]]["name"], "right": measurements[pair["right"]]["name"]}
                                for pair in pairs if not any(is_owner_reference(pair[side], measurements[pair[side]]["name"])
                                                             for side in ("left", "right"))],
            "basisNote": ("Each operand uses the recorded calibration and held-out prediction rows." if standalone
                          else "This registry run used the Methods Python binding." if native
                          else "Methods measurement missing.")
        }
        if standalone:
            scenario["native"] = native
        # A combined catalog method may have multiple numerical profiles. Let
        # an explicitly chosen held-out reference lead without hiding the rest.
        featured = canonical and (canonical == featured_reference or (standalone and featured_reference))
        if (featured and cell["status"] == "pass"
                and method["id"] not in featured_methods):
            method["scenarios"].insert(0, scenario)
            featured_methods.add(method["id"])
        else:
            method["scenarios"].append(scenario)
    view["scenarioCount"] += len(evidence["cells"])


def add_registry_variants(view, evidence):
    """Show exact inputs through the Python binding over the four CPU builds."""
    methods = {method["id"]: method for method in view["methods"]}
    for cell in evidence["cells"]:
        method = methods.get(cell["catalog_id"])
        if method is None:
            continue
        measurements = {}
        for key, operand in cell["operands"].items():
            build, threads = key.split("@", 1)
            label = f"Methods Python · {BUILD_LABELS[build]} · {threads} thread" + ("" if threads == "1" else "s")
            row = (_operand("registry_pls4all", operand) if operand.get("build_slot")
                   else {"status": operand["status"], "language": "Python"})
            measurements[key] = {**row, "name": label, "implementationType": "build"}
        reference = cell["canonical_reference_operand"]
        for field, edges in (("native", cell["same_input_native_build_parity"]),
                             ("reference", cell["canonical_reference_comparisons"])):
            for edge in edges:
                row = measurements[edge["left"]]
                row[field + "Check"] = check_outcome(edge["status"])
                if edge.get("value") is not None:
                    metric = "Jaccard overlap" if edge["metric"] == "jaccard_overlap" else edge["metric"]
                    row[field + "Delta"] = {"value": edge["value"], "metric": metric, "tolerance": edge["tolerance"],
                                            "acceptance": "minimum" if metric == "Jaccard overlap" else "maximum"}
        case = cell["scenario"]
        baseline = evidence["native_baseline"]
        method["scenarios"].append({
            "id": "cpu-builds/" + case["id"],
            "label": f"CPU builds · {cell['method']} · {case['rows']} × {case['features']}",
            "status": cell["status"], "native": measurements[baseline],
            "reference": _operand(reference["backend"], reference) if reference else None,
            "basisNote": "Each build processes the same registry input through the Methods Python binding.",
            "libraries": [], "variants": [row for key, row in measurements.items() if key != baseline],
        })
        view["scenarioCount"] += 1


def add_role_cpu_builds(view, report):
    """Project role-suite build results where the same operation has no existing variant evidence."""
    for method in view["methods"]:
        builds = report["methods"].get(method["id"])
        if builds is None:
            continue
        existing = any(row.get("implementationType") == "build" and row.get("nativeCheck") == "pass"
                       for case in method["scenarios"] for row in case["variants"])
        failed = any(build["status"] == "fail" for build in builds.values())
        observed_difference = any(field.get("max_absolute_difference", 0) > 0
                                  for build in builds.values() for field in build["fields"])
        # Equal results on globally enabled builds do not prove that a method has a separate accelerated path.
        if not failed and (existing or not observed_difference):
            continue
        native = {"name": "Methods Python · Portable", "language": "Python", "status": "measured",
                  "version": report["fixtures"]["dev-release"]["version"]}
        variants = []
        for preset, build in builds.items():
            fields = build["fields"]
            observed = [field["max_absolute_difference"] for field in fields if "max_absolute_difference" in field]
            row = {"name": f"Methods Python · {BUILD_LABELS[preset]}", "language": "Python", "status": "measured",
                   "implementationType": "build", "nativeCheck": build["status"],
                   "version": report["fixtures"][preset]["version"],
                   "note": " · ".join(f"{field['field']} {field['status']}" for field in fields)}
            if observed:
                row["nativeDelta"] = {"metric": "Maximum absolute output difference", "value": max(observed)}
            variants.append(row)
        method["scenarios"].append({"id": "role-cpu-builds-v1", "label": "CPU builds · public role suite",
                                    "comparisonProtocol": "role-cpu-builds-v1", "native": native, "variants": variants,
                                    "libraries": [], "basisNote": "Each build executes the same role fixture through the Python binding. Build comparison does not imply that every parameter choice uses the accelerated path."})
        view["scenarioCount"] += 1
