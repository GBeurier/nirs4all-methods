"""Project catalog metadata and explicit benchmark inputs into the comparison table."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from benchmarks.cross_binding import sdk_recipes
from benchmarks.parity_timing.reference_identity import is_owner_reference

BUILD_NAMES = {
    "pls4all.cpp.native": "Portable CPU", "pls4all.cpp.blas": "BLAS",
    "pls4all.cpp.omp": "OpenMP", "pls4all.cpp.blas+omp": "BLAS + OpenMP",
}
OUTCOMES = {
    "exact": "Match", "cross_check": "Informational", "not_run": "Not run",
    "not_available": "Unavailable", "divergent": "Diverged", "drift": "Drift",
    "error": "Error", "self": "Reference",
}


CHECKS = {
    "pass": "pass", "exact": "pass", "fail": "fail", "failure": "fail",
    "divergence": "fail", "divergent": "fail", "drift": "fail", "invalid_output": "fail",
    "cross_check": "informational", "related_comparison": "informational",
}


def check_outcome(status):
    return CHECKS.get(status, "unavailable")


def seed_fields(method, params=None, dataset_seed=None):
    """Distinguish dataset generation from the stochastic operation itself."""
    result = {"seed": dataset_seed} if isinstance(dataset_seed, int) else {}
    for key in method.get("seedParameters", []):
        value = (params or {}).get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            result.update(stochastic=True, algorithmSeed=value, seedPolicy="fixed")
            break
    return result


def _measurement(column, cell, version_metadata):
    key = column["id"]
    metadata = dict(part.strip().split("=", 1) for part in version_metadata.split(";") if "=" in part)
    named_library = metadata.get("reference_library") or column["short"]
    owner_column = column["kind"] == "external" and is_owner_reference(key, named_library)
    external = column["kind"] == "external" and not owner_column
    name = BUILD_NAMES.get(key, named_library if column["kind"] == "external" else column["short"])
    lang = column["lang"]
    gate = "reference_parity" if key in BUILD_NAMES or column["kind"] == "external" else "binding_parity"
    status = cell.get(gate) or cell.get("parity")
    if owner_column and status == "self":
        status = "Recorded"
    result = {"name": name, "language": lang, "status": OUTCOMES.get(status, status or "Unrecorded")}
    if not external:
        result["implementationType"] = "build" if key in BUILD_NAMES else "binding"
    version = (metadata.get("reference_version") if external else None) or metadata.get("libn4m") or metadata.get("pls4all")
    if version:
        result["version"] = f"{version} (column record)"
    if cell.get("ms") is not None:
        result["milliseconds"] = cell["ms"]
    if cell.get("timing_statistic"):
        result["statistic"] = cell["timing_statistic"]
    if cell.get("n_runs") is not None:
        result["samples"] = cell["n_runs"]
    if cell.get("reason") or cell.get("divergence_note"):
        result["note"] = cell.get("reason") or cell["divergence_note"]
    basis = cell.get("divergence_basis")
    if cell.get("divergence") is not None and basis in {"binding", "reference", "cross_check"}:
        metric = {"rmse": "rel. RMSE", "jaccard": "Jaccard"}.get(cell["divergence_metric"], cell["divergence_metric"])
        delta = {"value": cell["divergence"], "metric": metric}
        if basis == "reference" and cell.get("divergence_metric") != "jaccard" and cell.get("reference_parity_tolerance") is not None:
            delta["tolerance"] = cell["reference_parity_tolerance"]
        result["nativeDelta" if basis == "binding" else "referenceDelta"] = delta
        result["nativeCheck" if basis == "binding" else "referenceCheck"] = check_outcome(
            cell.get("binding_parity" if basis == "binding" else "reference_parity"))
    return result


def _scenario(row, columns, versions):
    cells = row["cells"]
    ref = cells.get("__reference", {})
    source = ref.get("ref_of")
    records = {key: _measurement(columns[key], cell, versions.get(key, ""))
               for key, cell in cells.items() if key != "__reference" and key in columns}
    # Select a named build with actual evidence. Never relabel a BLAS measurement as scalar.
    builds = [key for key in BUILD_NAMES if key in records]
    native = next((key for key in builds if cells[key].get("ok")), None)
    owner_source = source in records and is_owner_reference(source, records[source]["name"])
    usable_reference = source in records and not owner_source and ref.get("ok") and (
        native is None or records[native].get("referenceCheck") != "informational"
    )
    libraries = []
    variants = []
    for key, measure in records.items():
        if key == native or key == "pls4all.registry" or (usable_reference and key == source):
            continue
        (variants if "implementationType" in measure else libraries).append(measure)
    n, p, threads = row["n"], row["p"], row["threads"]
    s = {"id": f"{row['algo']}-{n}x{p}-t{threads}",
         "label": f"{row['algo']} · {n} × {p} · {threads} thread" + ("s" if threads != 1 else ""),
         "libraries": libraries, "variants": variants}
    if native:
        s["native"] = records[native]
    if usable_reference:
        merged = {**cells.get(source, {}), **ref}
        s["reference"] = {**_measurement(columns[source], merged, versions.get(source, "")), "status": "Reference"}
    # Historical binding deltas name only a gate, without preserving its exact build/thread operand.
    # An archived reference comparison is usable because the exact source column is recorded.
    if "reference" not in s:
        for record in records.values():
            record.pop("nativeDelta", None)
            record.pop("nativeCheck", None)
            record.pop("referenceDelta", None)
            record.pop("referenceCheck", None)
    if source in records and not owner_source and ref.get("ok"):
        s["thirdPartyPairs"] = [
            {"left": record["name"], "right": records[source]["name"], "difference": record["referenceDelta"]}
            for record in libraries if record is not records[source] and "referenceDelta" in record
        ]
    return s


def build_comparison(docs: Path, snapshot: dict) -> dict:
    """Join through the generated scientific page map, preserving archived operation IDs."""
    methods = _catalog_methods(docs)
    catalog_count = len(methods)
    by_page = defaultdict(list)
    for method in methods.values():
        by_page[method["documentation"]].append(method)
    cols = {col["id"]: col for col in snapshot["columns"]}
    for row in snapshot["rows"]:
        algo = row["algo"]
        page = snapshot["algo_has_doc"].get(algo)
        matching = by_page[f"methods/{page}.html"]
        if len(matching) == 1:
            method = matching[0]
        else:
            key = f"archive.{algo}"
            method = methods.setdefault(key, {"id": key, "name": algo, "family": "Archived operations", "scenarios": [],
                                              "evidenceNote": "Historical operation ID. A unique current catalog ID is unconfirmed."})
            if page:
                method["documentation"] = f"methods/{page}.html"
        scenario = _scenario(row, cols, snapshot["versions"])
        scenario.update(seed_fields(method))
        method["scenarios"].append(scenario)
    # Start with the project's headline PLS comparison, then measured methods and the catalog.
    ordered = sorted(methods.values(), key=lambda m: (m["id"] != "models.pls.pls_fit_simple", not m["scenarios"], m["name"], m["id"]))
    aliases = {s["id"].rsplit("-", 2)[0]: method["id"] for method in ordered for s in method["scenarios"]}
    return {"schema": 1, "aliases": aliases, "date": snapshot["generated_at"], "catalogCount": catalog_count,
            "scenarioCount": len(snapshot["rows"]), "methods": ordered}


def _display_family(method: dict) -> str:
    """Group adaptive operators by use without changing catalog IDs or validation categories."""
    if method["category"] != "aom_pop":
        return method["category"]
    if method["method_id"] == "aom_pop.linear_ridge_stack":
        # The nested-CV stack fits a predictor outside the estimator registry.
        return "models"
    estimator = method["estimator"]
    if estimator["kind"] == "procedure":
        return "utilities"
    return {
        "[transformer]": "preprocessing", "[regressor]": "models", "[classifier]": "models",
    }[estimator["roles"]]


def comparison_index(docs: Path) -> list[dict]:
    """Include generated stubs and use authored titles where available."""
    from build_methods import parse_methods_catalog
    from method_article import article

    directory = docs / "methods"
    entries = json.loads((directory / "comparison-index.json").read_text(encoding="utf-8"))
    indexed = {entry["id"] for entry in entries}
    declarations = docs.parent / "catalog" / "methods"
    if not declarations.is_dir():
        return entries
    families = {}
    for method in parse_methods_catalog(declarations):
        identifier = method["method_id"]
        families[identifier] = _display_family(method)
        if identifier in indexed:
            continue
        page = identifier.replace(".", "_")
        path = directory / f"{page}.md"
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        if f"_Catalog id_: `{identifier}`" not in source:
            continue
        name = source.splitlines()[0].partition(" — ")[2].strip("`")
        if not name or name.startswith("n4m."):
            name = identifier.rsplit(".", 1)[-1].replace("_", " ")
        seed_names = {"seed", "random_seed", "random_state"}
        params = (method.get("estimator") or {}).get("params", ())
        entries.append({"id": identifier, "family": method["category"], "page": page, "name": name,
                        "seedParameters": [param["name"] for param in params if param["name"] in seed_names]})
    for entry in entries:
        entry["family"] = families[entry["id"]]
        if title := article(entry["id"]).get("title"):
            entry["name"] = title
    return entries


def _catalog_methods(docs: Path) -> dict:
    entries = comparison_index(docs)
    methods = {
        entry["id"]: {
            "id": entry["id"], "name": entry["name"], "family": entry["family"],
            "seedParameters": entry.get("seedParameters", []),
            "documentation": f"methods/{entry['page']}.html", "scenarios": [],
        }
        for entry in entries
    }
    if len(methods) != len(entries):
        raise ValueError("Method catalog requires unique method IDs")
    return methods


def build_catalog_comparison(docs: Path) -> dict:
    """Present the full method index with no claims about execution."""
    methods = _catalog_methods(docs)
    for method_id in methods.keys() & sdk_recipes.RECIPES.keys():
        methods[method_id]["validation"] = {
            "category": sdk_recipes.catalog_surface(method_id)["category"],
            "status": "pending",
        }
    return {
        "schema": 1, "date": None, "catalogCount": len(methods), "scenarioCount": 0,
        "methods": sorted(methods.values(), key=lambda method: (method["name"], method["id"])),
    }


def build_predict_comparison(docs: Path, evidence: dict) -> dict:
    """Present the fit/predict protocol, retaining distinct reference and native comparisons."""
    if evidence["schema_version"] != 1:
        raise ValueError("Unsupported prediction evidence schema")
    methods = _catalog_methods(docs)
    for cell in evidence["cells"]:
        case = cell["scenario"]
        measurements = {}
        for key, op in cell["operands"].items():
            m = {"name": op.get("library", key), "language": op.get("language", "Unrecorded"), "status": op["status"]}
            if key == "sklearn" and op.get("predict_symbol"):
                m["symbol"] = op["predict_symbol"]
            if key == "native_c_abi":
                m["executionRoute"] = "native_c_abi"
            if key != "sklearn" and key != "native_c_abi":
                m["implementationType"] = "build" if key.startswith(("native_", "variant_")) else "binding"
                if m["implementationType"] == "binding":
                    m["bindingRoute"] = key
            if op.get("linkage"):
                m["name"] += f' ({op["linkage"]})'
            version = op.get("version") or op.get("library_version")
            if version:
                m["version"] = version
            elif op.get("native_version"):
                m["version"] = f'engine {op["native_version"]}'
            notes = [op.get("predict_symbol"), op.get("reason")]
            if (key == "sklearn" and cell["catalog_id"] == "models.pls.pcr"
                    and m.get("symbol") == "sklearn.decomposition.PCA(svd_solver=full) + sklearn.linear_model.LinearRegression"):
                # The direct runner fits this composition with sklearn.make_pipeline.
                m["symbol"] = "sklearn.pipeline.Pipeline"
            if op.get("native_abi_version"):
                notes.append(f'ABI {op["native_abi_version"]}')
            if op.get("language_version"):
                notes.append(f'{m["language"]} {op["language_version"]}')
            if "omp_num_threads" in op:
                notes.append(f'Context threads {op["effective_threads"]}, '
                             f'OpenMP limit {op["omp_num_threads"]}, BLAS limit {op["blas_num_threads"]}')
                if op.get("library_revision"):
                    notes.append(f'Source {op["library_revision"][:12]}')
            if op.get("kernel_witness"):
                witness = op["kernel_witness"]
                notes.append(f'{witness["symbol"]}: {witness["status"]}')
            if device := op.get("cuda_device"):
                notes.append(f'{device["name"]} · compute capability {device["compute_cap"]} · driver {device["driver_version"]}')
            timing = op.get("timing")
            if timing:
                if timing["unit"] != "ms":
                    raise ValueError("Unsupported timing unit")
                m.update(milliseconds=timing["value"], statistic=timing["statistic"], samples=timing["sample_count"])
                scope = timing["scope"]
                notes.append(scope)
                if (key in {"native_c_abi", "sklearn"} and op.get("effective_threads") == 1
                        and scope in {"native fit and predict", "reference fit and predict"}):
                    m["timingScope"] = "fit and held-out predict by a loaded process, one thread"

            if op.get("score") and op["score"].get("value") is not None:
                score = op["score"]
                m["score"] = {"value": score["value"], "metric": f"{score['metric']} ({score['unit']})"}
            m["note"] = " · ".join(filter(None, notes))
            measurements[key] = m
        for cmp in cell["comparisons"]:
            left = measurements[cmp["left"]]
            if cmp["right"] not in {"native_c_abi", "sklearn"}:
                raise ValueError(f"Unknown comparison operand {cmp['right']}")
            field = "nativeDelta" if cmp["right"] == "native_c_abi" else "referenceDelta"
            left["nativeCheck" if field == "nativeDelta" else "referenceCheck"] = check_outcome(cmp["status"])
            if cmp.get("value") is not None:
                left[field] = {"value": cmp["value"], "metric": cmp["metric"], "tolerance": cmp["tolerance"]}
        method = methods[cell["catalog_id"]]
        details = [case["distribution"], f'{case["train_rows"]} × {case["features"]}', f'seed {case["seed"]}']
        if case.get("input_scale", 1) != 1 or case.get("input_offset", 0) != 0:
            details.append(f'X × {case["input_scale"]:g} + {case["input_offset"]:g}')
        if case.get("layout") == "row-padded":
            details.append("row-padded")
        details.extend(["held-out prediction", cell["status"]])
        method["scenarios"].append({
            **seed_fields(method, case.get("parameters"), case["seed"]),
            "id": case["id"], "label": " · ".join(details), "status": cell["status"],
            "comparisonProtocol": "Held-out prediction",
            "reference": measurements.get("sklearn"), "native": measurements.get("native_c_abi"),
            "libraries": [], "variants": [value for key, value in measurements.items() if key not in {"sklearn", "native_c_abi"}],
        })
    ordered = sorted(methods.values(), key=lambda m: (m["id"] != "models.pls.pls_regression", not m["scenarios"], m["name"], m["id"]))
    return {"schema": 1, "date": evidence["generated_at"], "catalogCount": len(methods),
            "scenarioCount": len(evidence["cells"]), "methods": ordered}
