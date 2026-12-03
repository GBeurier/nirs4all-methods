"""Project registry fit-output evidence, keeping each operand's version and timing."""


from comparison_data import check_outcome, seed_fields

from benchmarks.parity_timing.reference_identity import is_owner_reference


def _operand(key, data):
    versions = data.get("versions", {})
    native = key == "registry_pls4all"
    backend = key.removeprefix("ref_")
    package_key = backend.removeprefix("r_").removeprefix("python_").lower()
    package = next((name for name in versions if name.lower() == package_key), None)
    if native:
        name = "Methods · " + data["build_slot"]
        version = versions.get("pls4all") or data.get("version")
    else:
        name = versions.get("reference_library") or data.get("library") or package or backend
        version = data.get("version") or (versions.get(package) if package else None)
    record = {"name": name, "language": data.get("language", "Unrecorded"), "version": version, "status": data["status"]}
    notes = [data.get("reason")]
    if native:
        notes.append(f"Registry binding · requested threads {data['requested_threads']}")
    timing = data.get("timing")
    if timing:
        if timing["unit"] != "ms":
            raise ValueError(f"Unknown timing unit for {key}")
        record.update(milliseconds=timing["value"], statistic=timing["statistic"], samples=timing["sample_count"])
        notes.append(timing["scope"])
        if timing["warmup_included"]:
            notes.append("warm-up included")
    record["note"] = " · ".join(filter(None, notes))
    return record


def _active_reference(cell, native_key):
    canonical = cell.get("canonical_reference")
    candidates = [
        edge["right"] for edge in cell["comparisons"]
        if edge["left"] == native_key and edge["right"] is not None
        and check_outcome(edge["status"]) in {"pass", "fail"}
        and cell["operands"][edge["right"]]["status"] == "measured"
        and not is_owner_reference(edge["right"], cell["operands"][edge["right"]].get("library"),
                                   cell["operands"][edge["right"]].get("versions", {}).get("reference_library"))
    ]
    if canonical in candidates:
        return canonical
    return next(iter(candidates), None)


def add_registry_evidence(view, evidence, evidence_dir=None):
    if evidence["schema_version"] != 1:
        raise ValueError("Unsupported registry evidence schema")
    if evidence_dir is not None:
        from benchmarks.cross_binding.registry_pairwise import compare_third_party_outputs

    methods = {m["id"]: m for m in view["methods"]}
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
        native_key = "registry_pls4all"
        canonical = _active_reference(cell, native_key)
        former = cell.get("canonical_reference")
        if former and former != canonical and former in measurements:
            measurements[former]["note"] += " · Recorded reference is not qualified as a comparison basis for this scenario."
        native = measurements.get(native_key)
        if native:
            native["implementationType"] = "binding"
            native["primaryBinding"] = True
        diagnostic = former if not canonical and former in measurements and not is_owner_reference(
            former, measurements[former]["name"],
        ) and any(
            edge.get("right") == former and edge["status"] == "related_comparison"
            and edge.get("value") is not None
            for edge in cell["comparisons"]
        ) else None
        for comp in cell["comparisons"]:
            row = measurements[comp["left"]]
            row["note"] = " · ".join(filter(None, [row["note"], comp.get("reason")]))
            right = comp.get("right")
            if right == canonical and canonical and comp["left"] != canonical:
                row["referenceCheck"] = check_outcome(comp["status"])
                field = "referenceDelta"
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
                if field == "referenceDelta" and row["referenceCheck"] in {"pass", "fail"}:
                    row[field].update(
                        tolerance=comp.get("tolerance"),
                        acceptance="minimum" if comp.get("direction") == "higher_is_better" else "maximum",
                    )
        pairs = compare_third_party_outputs(evidence_dir, cell) if evidence_dir is not None else []
        for pair in pairs:
            row = measurements[pair["left"]]
            if pair["right"] == canonical and "referenceDelta" not in row:
                row["referenceDelta"] = pair["difference"]
                row["referenceCheck"] = "informational"
        names = {key: record["name"] for key, record in measurements.items()}
        for operand, name in names.items():
            if sum(value == name for value in names.values()) > 1:
                measurements[operand]["name"] = f"{name} ({operand.removeprefix('ref_')})"
        libraries = []
        variants = [native] if native else []
        for operand, record in measurements.items():
            if operand in (canonical, native_key):
                continue
            if is_owner_reference(operand, record["name"]):
                record["implementationType"] = "binding"
                variants.append(record)
            else:
                libraries.append(record)
        profile = case.get("distribution")
        experiment = f"Synthetic {profile.replace('_', ' ')}" if profile else "Registry"
        units = (
            f" · X × {case['input_scale']:g} + {case['input_offset']:g}"
            if case.get("input_scale", 1) != 1 or case.get("input_offset", 0) != 0
            else ""
        )
        method["scenarios"].append({
            **seed_fields(method, case.get("parameters"), case.get("seed")),
            "id": case["id"], "label": f"{experiment} {key} · {case['rows']} × {case['features']}{units} · seed {case['seed']} · {cell['status']}",
            "reference": measurements.get(canonical),
            "diagnosticReferenceName": measurements[diagnostic]["name"] if diagnostic else None,
            "status": cell["status"],
            "libraries": libraries, "variants": variants,
            "thirdPartyPairs": [{**pair, "left": measurements[pair["left"]]["name"], "right": measurements[pair["right"]]["name"]}
                                for pair in pairs if not any(is_owner_reference(pair[side], measurements[pair[side]]["name"])
                                                             for side in ("left", "right"))],
            "basisNote": "This registry run used the Methods Python binding." if native else "Methods measurement missing."
        })
    view["scenarioCount"] += len(evidence["cells"])
