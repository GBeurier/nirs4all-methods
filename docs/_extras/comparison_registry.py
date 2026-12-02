"""Project registry fit-output evidence, keeping each operand's version and timing."""


from comparison_data import check_outcome, seed_fields


def _operand(key, data):
    versions = data.get("versions", {})
    native = key == "registry_pls4all"
    name = "Methods · " + data["build_slot"] if native else versions.get("reference_library") or key.removeprefix("ref_")
    version = data.get("version") or (versions.get("pls4all") if native else None)
    if not version and not native:
        # Some R drivers report the package version under its own name.
        package = key.removeprefix("ref_r_").removeprefix("ref_python_").lower()
        version = next((v for k, v in versions.items() if k.lower() == package), None)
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


def add_registry_evidence(view, evidence):
    if evidence["schema_version"] != 1:
        raise ValueError("Unsupported registry evidence schema")
    methods = {m["id"]: m for m in view["methods"]}
    pages = {m["documentation"].removeprefix("methods/").removesuffix(".html"): m for m in methods.values()}
    for cell in evidence["cells"]:
        key = cell["method"]
        method = methods.get(cell.get("catalog_id"))
        if not method:
            # Keep an unmapped operation visible without attaching its result to a different API.
            method = {"id": f"registry.{key}", "name": key, "family": "Registry operations",
                      "scenarios": [], "evidenceNote": "Registry operation without a unique catalog attribution."}
            if key in pages:
                method["documentation"] = pages[key]["documentation"]
            view["methods"].append(method)
        case = cell["scenario"]
        measurements = {k: _operand(k, data) for k, data in cell["operands"].items()}
        native_key = "registry_pls4all"
        canonical = cell.get("canonical_reference")
        for comp in cell["comparisons"]:
            row = measurements[comp["left"]]
            row["status"] += " · " + comp["status"]
            row["note"] = " · ".join(filter(None, [row["note"], comp.get("reason")]))
            if comp.get("right") is not None and comp["left"] != comp["right"]:
                row["nativeCheck" if comp["right"] == native_key else "referenceCheck"] = check_outcome(comp["status"])
            if comp.get("value") is not None and comp.get("right") is not None:
                if comp["right"] not in (canonical, native_key):
                    raise ValueError(f"Unexpected comparison operand in {key}")
                field = "nativeDelta" if comp["right"] == native_key else "referenceDelta"
                metric = comp["metric"]
                if comp.get("direction") == "higher_is_better":
                    metric += " (higher is better)"
                row[field] = {
                    "value": comp["value"], "metric": metric, "tolerance": comp.get("tolerance"),
                    "acceptance": "minimum" if comp.get("direction") == "higher_is_better" else "maximum",
                }
        method["scenarios"].append({
            **seed_fields(method, case.get("parameters"), case.get("seed")),
            "id": case["id"], "label": f"Registry {key} · {case['rows']} × {case['features']} · seed {case['seed']} · {cell['status']}",
            "reference": measurements.get(canonical), "native": measurements.get(native_key),
            "libraries": [r for k, r in measurements.items() if k not in (canonical, native_key)], "variants": [],
        })
    view["scenarioCount"] += len(evidence["cells"])
