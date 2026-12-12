"""Add executed scientific reference comparisons and native test receipts."""
from pathlib import PurePosixPath

from comparison_data import check_outcome, seed_fields
from comparison_direct import (
    augmentation_reference_identity,
    wavelet_reference_identity,
)

from benchmarks.parity_timing.reference_identity import (
    independent_implementation,
    is_owner_reference,
)
from catalog.scripts.validation_status import archived_reference

SPECTRAL_LIBRARIES = {"pybaselines": "pybaselines", "prospectr": "prospectr", "mdatools_raw_default": "mdatools"}


def scientific_reference(cell):
    """Distinguish a scientific reference from regression-fixture provenance."""
    kind = cell["source_kind"]
    if kind == "frozen_replay":
        review = cell.get("reference")
        if isinstance(review, dict) and review.get("id"):
            return independent_implementation(review)
    declared = cell.get("profile_id") or cell.get("scenario", {}).get("id")
    if kind == "independent_reference" or (kind == "frozen_output" and declared):
        witness = cell.get("witness") or cell.get("reference")
        if isinstance(witness, str) and witness:
            return None if is_owner_reference(witness) else witness
    if "fixture" in cell and (
        kind == "frozen_external" or (kind == "frozen_output" and declared)
    ):
        return PurePosixPath(cell["fixture"]["path"]).name
    return None


def _reference_version(symbol, versions):
    if "::" in symbol:
        package = symbol.split("::", 1)[0]
        version = versions.get(package, versions.get("R") if package == "stats" else None)
        language = "R"
    else:
        package = symbol.split(".", 1)[0]
        version = versions.get(package)
        language = "Python"
    return language, ", ".join(version) if isinstance(version, list) else version


def _replay(cell):
    case = cell["scenario"]
    operands = cell["operands"]
    reference_key = cell.get("canonical_reference", "r_stats")
    reference = operands.get(reference_key)
    if reference is None:
        return {
            "id": case["id"], "label": f"{case['id']} · {cell['status']}", "libraries": [],
            "variants": [{"name": "Scientific comparison", "language": "Unrecorded",
                          "status": cell["status"], "note": cell.get("reason")}],
        }
    versions = reference.get("versions", {})
    language, version = _reference_version(reference["symbol"], versions)
    shape = " × ".join(str(n) for n in next(iter(case["inputs"].values()))["shape"])
    reference_row = {
        "name": reference["symbol"], "symbol": reference["symbol"], "language": reference.get("language", language),
        "version": version or "; ".join(f"{key} {value}" for key, value in versions.items()),
        "status": reference["status"],
        "note": " · ".join(filter(None, (case.get("description"), reference.get("reason")))),
    }
    method = cell.get("method", "")
    reference_row.update(wavelet_reference_identity(method, reference["symbol"], versions))
    if type(case.get("seed")) is int:
        reference_row.update(augmentation_reference_identity(method, reference["symbol"], versions))
    if reference.get("source_sha256") and reference.get("version"):
        reference_row["symbol"] = reference["symbol"]
        reference_row["note"] += f" · GNU Octave {reference['version']}"
    if reference.get("source_sha256"):
        reference_row["sourceSha256"] = reference["source_sha256"]   # the digest the verifier pinned and the run executed
    scenario = {
        "id": case["id"], "label": f"{case['id']} · {shape} · {cell['status']}",
        "reference": reference_row, "variants": [], "libraries": [],
    }
    if cell.get("profile_id"):
        scenario["comparisonProtocol"] = cell["profile_id"]
    measured = reference.get("timing")
    if measured:
        reference_row.update(milliseconds=measured["value"], statistic=measured["statistic"],
                             samples=measured["sample_count"])
        reference_row["note"] = " · ".join(filter(None, (reference_row["note"], measured["scope"])))
        if "pybaselines" in operands:
            reference_row["timingScope"] = measured["scope"]
    for comparison in cell["comparisons"]:
        product = comparison.get("output", "adjusted probabilities")
        operation = operands.get(comparison["left"], {})
        third_party = SPECTRAL_LIBRARIES.get(comparison["left"])
        direct_native = comparison["left"] == "native_c_abi"
        basis = "native" if comparison["right"] == "native_c_abi" else "reference"
        row = {
            "language": operation.get("language", "Python"),
            "status": comparison["status"],
            f"{basis}Check": check_outcome(comparison["status"]),
            "note": comparison.get("reason") or
                    f"Elementwise allclose · rtol {comparison['rtol']:g} · atol {comparison['atol']:g}",
        }
        if comparison.get("max_absolute_delta") is not None:
            row[f"{basis}Delta"] = {"value": comparison["max_absolute_delta"], "metric": "max. absolute error"}
        if (third_party or direct_native) and (measured := operation.get("timing")):
            row.update(milliseconds=measured["value"], statistic=measured["statistic"],
                       samples=measured["sample_count"], timingScope=measured["scope"])
        if third_party:
            row.update(name=third_party, implementationName=third_party, symbol=operation["symbol"],
                       version=operation.get("versions", {}).get(third_party))
            if comparison["left"] == "mdatools_raw_default":
                row.update(name="mdatools (raw)", canonicalEligible=False)
                if comparison["status"] == "divergence":
                    row.update(referenceCheck="informational", externalWarning=True)
                    row["note"] = "The raw call omits the canonical input floor. " + row["note"]
            elif third_party == "pybaselines" and comparison["status"] == "divergence":
                row.update(referenceCheck="informational", externalWarning=True)
                row["note"] = "Secondary reference output differs from the authors’ reference. " + row["note"]
            scenario["libraries"].append(row)
        elif direct_native:
            row.update(name="n4m", version=operation["library_version"], symbol=operation["symbol"],
                       executionRoute="native_c_abi")
            if product in {"output", "adjusted probabilities"}:
                scenario["native"] = row
            else:
                row["name"] += f" · {product}"
                row.pop("milliseconds", None)
                scenario["variants"].append(row)
        else:
            row.update(name=f"Methods Python · {product}", implementationName="Methods Python",
                       version=operation.get("library_version") or operation.get("version"),
                       implementationType="binding", bindingRoute="python", primaryBinding=basis == "reference")
            scenario["variants"].append(row)
    if not scenario["variants"]:
        scenario["variants"].append({
            "name": "Methods Python", "language": "Python", "primaryBinding": True,
            "status": cell["status"],
            "note": cell.get("reason") or " · ".join(
                f"{key}: {value['reason']}" for key, value in operands.items() if value.get("reason")
            ),
        })
    return scenario


def _receipt(cell):
    test = cell["test"]
    witness = test.get("case") or test.get("suite") or test["path"].split(":")[-1]
    kind = cell["source_kind"]
    notes = [cell.get("witness"), cell.get("expected_output"), cell.get("metric"), cell.get("fixture", {}).get("path"),
             ", ".join(cell.get("scenario_ids", [])), test.get("path")]
    native_test = "suite" in test
    row = {"name": test.get("suite") or "Methods Python binding", "language": "C++" if native_test else "Python",
           "status": cell["status"], "note": " · ".join(filter(None, notes))}
    scenario = {"id": f"test/{witness}", "label": f"{cell['operation']} · {witness}", "libraries": [], "variants": []}
    if native_test:
        scenario["native"] = row
    else:
        row["bindingRoute"] = "python"
        scenario["variants"].append(row)
    if reference := scientific_reference(cell):
        if cell["status"] in {"fail", "missing_or_failed"}:
            row["referenceCheck"] = check_outcome(cell["status"])
            row["primaryBinding"] = not native_test
        elif cell["status"] == "pass":
            row["status"] = "Assertions passed"
            row["note"] += " · Numerical differences were not recorded for this test."
            row["primaryBinding"] = not native_test
        language = ("R" if reference.startswith("R ") else "Python") if (
            cell.get("witness") or kind == "independent_reference"
        ) else "Fixture"
        scenario["reference"] = {"name": reference, "language": language, "status": kind.replace("_", " ")}
        if kind == "frozen_replay":
            scenario["reference"]["version"] = ", ".join(
                f"{name} {version}" for name, version in cell["reference"]["environment"].items()
            )
    return scenario



def _witness_scenarios(cell, method):
    """Project the measured per-dataset outcomes of the declared Python witness."""
    test = cell["test"]["path"]
    protocol = cell["scenario"]["id"]
    for index, result in enumerate(cell["measurements"]):
        reference = {**result["reference"], "status": "Executed witness",
                     "note": f"{cell['witness']} · {result['test_case']}"}
        formal = (cell["source_kind"] == "independent_reference"
                  and not is_owner_reference(reference["name"]))
        products = []
        native_probe = result.get("route") == "native_c_abi"
        native_label = "Methods C ABI" if native_probe else "Methods Python"
        for metric in result["metrics"]:
            status = "divergence" if metric["value"] > metric["tolerance"] else "pass"
            row = {
                "name": f"{native_label} · {metric['name']}", "implementationName": native_label,
                "language": "C++" if native_probe else "Python",
                "executionRoute": result.get("route"),
                "implementationType": "binding", "primaryBinding": True, "status": status,
                "note": " · ".join(filter(None, (test, result.get("reason")))),
            }
            if not native_probe:
                row["bindingRoute"] = "python"
            field = "reference" if formal else "diagnostic"
            row[f"{field}Check"] = check_outcome(status) if formal else "informational"
            row[f"{field}Delta"] = {"value": metric["value"], "metric": metric["name"],
                                    "tolerance": metric["tolerance"], "acceptance": "maximum"}
            products.append(row)
        shape = " × ".join(str(size) for size in result.get("shape", []))
        scenario = {
            "id": f"witness/{method['id']}/{protocol}/{index}",
            "label": " · ".join(filter(None, (result["label"], shape))),
            "status": result["status"], "comparisonProtocol": protocol,
            "variants": products, "libraries": [],
            **seed_fields(method, result.get("parameters"), result.get("seed")),
        }
        if formal:
            scenario["reference"] = reference
        else:
            scenario.update(libraries=[reference], diagnosticReferenceName=reference["name"])
        yield scenario

    if cell["status"] in {"fail", "missing_or_failed"}:
        witness = cell["measurements"][0]["reference"]
        formal = (cell["source_kind"] == "independent_reference"
                  and not is_owner_reference(witness["name"]))
        row = {
            "name": "Methods Python · witness verdict", "language": "Python",
            "implementationType": "binding", "bindingRoute": "python",
            "primaryBinding": True, "status": cell["status"],
            "note": " · ".join(cell.get("failures", [])) or cell["test"]["path"],
        }
        if formal:
            row["referenceCheck"] = check_outcome(cell["status"])
        yield {
            "id": f"witness/{method['id']}/{protocol}/verdict",
            "label": "Witness test failure", "status": cell["status"],
            "reference": {**witness, "status": "Executed witness"} if formal else None,
            "variants": [row], "libraries": [],
        }

def add_family_evidence(view, evidence, *, scoped_cases=()):
    if evidence["schema_version"] != 1:
        raise ValueError("Unsupported family evidence schema")
    methods = {m["id"]: m for m in view["methods"]}
    replacements = {(cell["method"], cell["scenario"]["id"]): cell for cell in scoped_cases}
    count = 0
    for cell in evidence["cells"]:
        if "method" not in cell:
            if cell["status"] == "suite_error":
                continue
            raise ValueError(f"Unattributed family evidence: {cell['status']}")
        if archived_reference(cell):
            continue
        if (case := cell.get("scenario")) and cell == replacements.get((cell["method"], case["id"])):
            continue
        method = methods[cell["method"]]
        if cell.get("measurements"):
            scenarios = list(_witness_scenarios(cell, method))
            method["scenarios"].extend(scenarios)
            count += len(scenarios)
            continue
        scenario = _replay(cell) if "operands" in cell else _receipt(cell)
        scenario["status"] = cell["status"]
        raw_case = cell.get("scenario", {})
        scenario.update(seed_fields(method, raw_case.get("parameters"), raw_case.get("seed")))
        method["scenarios"].append(scenario)
        count += 1
    view["scenarioCount"] += count


def add_spectral_cpu_evidence(view, receipt, path, families):
    """Attach verified build comparisons to the matching independent reference run."""
    from benchmarks.cross_binding.qualify_compute_variants import BASELINE, VARIANTS
    from benchmarks.cross_binding.qualify_spectral_variants import ATOL, RTOL
    from benchmarks.cross_binding.replay_evidence import replay

    originals = {
        (cell["method"], cell["scenario"]["id"]): cell
        for cell in families["cells"]
        if BASELINE in cell.get("operands", {})
    }
    scenarios = {
        (method["id"], case["id"]): case
        for method in view["methods"] for case in method["scenarios"]
        if (case.get("native") or {}).get("executionRoute") == BASELINE
    }
    visited = set()
    for cell in receipt["cells"]:
        key = cell["method"], cell["scenario"]["id"]
        original = originals.get(key)
        scenario = scenarios.get(key)
        baseline = cell["operands"][BASELINE]
        original_baseline = (original or {}).get("operands", {}).get(BASELINE, {})
        products = {"output", "axis"} if "axis" in original_baseline else {"output"}
        if (original is None or scenario is None or key in visited
                or cell["operation"] != original["operation"]
                or cell["scenario"] != original["scenario"]
                or any(baseline.get(product) != original_baseline.get(product) for product in products)
                or baseline["library_sha256"] != original_baseline["library_sha256"]):
            raise ValueError(f"Spectral CPU builds have no matching direct portable result for {key[1]}")
        expected = {(build, product) for build in VARIANTS if build != BASELINE for product in products}
        for edge in cell["comparisons"]:
            build, product = edge["left"], edge["output"]
            tolerance = (RTOL, ATOL) if product == "output" else (0, 0)
            if (edge["right"] != BASELINE or (build, product) not in expected
                    or edge["metric"] != "elementwise_allclose"
                    or (edge["rtol"], edge["atol"]) != tolerance):
                raise ValueError(f"Unexpected spectral CPU comparison for {key[1]}")
            expected.remove((build, product))
            operand = cell["operands"][build]
            numbers = replay(path.parent, cell, edge)
            if (numbers["status"] != edge["status"]
                    or numbers.get("max_absolute_delta") != edge.get("max_absolute_delta")):
                raise ValueError(f"Spectral CPU comparison does not replay for {key[1]}")
            title = VARIANTS[build].name
            row = {
                "name": title if product == "output" else f"{title} · {product}",
                "language": "C++",
                "implementationType": "build",
                "status": edge["status"],
                "symbol": operand["symbol"],
                "version": operand["library_version"],
                "nativeCheck": check_outcome(edge["status"]),
                "note": f"Elementwise allclose · rtol {edge['rtol']:g} · atol {edge['atol']:g}",
            }
            if "max_absolute_delta" in numbers:
                row["nativeDelta"] = {"value": numbers["max_absolute_delta"], "metric": "max. absolute error"}
            scenario["variants"].append(row)
        if expected:
            raise ValueError(f"Missing spectral CPU comparisons for {key[1]}")
        visited.add(key)
