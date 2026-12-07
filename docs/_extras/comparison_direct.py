"""Present standalone C++ comparisons admitted by the evidence verifier."""

import hashlib
import json

from comparison_data import check_outcome, seed_fields
from comparison_hardware import timing_hardware

from benchmarks.cross_binding.diagnostic_live_cases import diagnostic_reference_identity
from benchmarks.cross_binding.hdbscan_reference_evidence import ARTIFACT as HDBSCAN
from benchmarks.cross_binding.matched_classification_evidence import (
    discriminant_reference_identity,
)
from benchmarks.cross_binding.validation_limits import library_numerical_limit

SPECTRAL = "live-spectral-v1.json"
DIAGNOSTICS = "diagnostics-live-evidence-v1.json"
METRIC_LABELS = {"rmse_rel": "Relative RMSE"}
AUGMENTATION_REFERENCE_CALLS = {
    "NumPy PCG64 and scipy.ndimage.gaussian_filter1d (mirror)": ("scipy.ndimage.gaussian_filter1d(mode='mirror')",),
    "NumPy PCG64 and scipy.ndimage.gaussian_filter1d (reflect)": ("scipy.ndimage.gaussian_filter1d(mode='reflect')",),
    "NumPy PCG64 and scipy.interpolate.CubicSpline": ("scipy.interpolate.CubicSpline",),
    "NumPy PCG64 and scipy.interpolate.make_interp_spline and BSpline": (
        "scipy.interpolate.make_interp_spline", "scipy.interpolate.BSpline",
    ),
}
SCOPED_PROFILES = {
    SPECTRAL: "Spectral and diagnostic comparisons",
    "registry-heldout-evidence-v1.json": "Held-out prediction",
    "registry-selector-evidence-v1.json": "Selected feature indices",
    "registry-splitter-evidence-v1.json": "Ordered split indices",
    "registry-model-observation-evidence-v1.json": "Matched model outputs",
    HDBSCAN: "HDBSCAN partition and condensed tree",
    DIAGNOSTICS: "Live diagnostic and analysis results",
    "shap-reference-evidence-v1.json": "Grouped model-agnostic SHAP attributions",
}


def load_direct_qualification(directory):
    filenames = ("coverage-v1.json", "catalog-execution-v1.json", *SCOPED_PROFILES)
    sources = {name: (json.loads(path.read_bytes()), path) for name in filenames
               if (path := directory / name).is_file()}
    coverage, _ = sources["coverage-v1.json"]
    report, _ = sources["catalog-execution-v1.json"]
    if report["release_sha"] != coverage["release_sha"]:
        raise ValueError("Direct comparison report and coverage have different revisions")
    return sources


def verified_cases(filename, receipt, path, coverage):
    """Use only scenarios whose exact output artifacts were admitted."""
    check = direct_check(filename, coverage)
    if hashlib.sha256(path.read_bytes()).hexdigest() != check.get("sha256"):
        raise ValueError(f"{filename}: missing or stale direct comparison verification")
    if receipt["source_dirty"] or receipt["release_sha"] != coverage["release_sha"]:
        raise ValueError(f"{filename}: direct evidence has different source provenance")
    admitted = set(check["direct_reference_scenario_ids"])
    return [cell for cell in receipt["cells"] if cell["scenario"]["id"] in admitted]


def direct_check(filename, coverage):
    if filename == SPECTRAL:
        return coverage.get("spectral_check", {})
    return coverage.get("registry_checks", {}).get(filename, {})


def live_diagnostic_identity(method, symbol, versions):
    """Use a stock callable name for the same measured diagnostic in both modes."""
    if method == "diagnostics.preflight_qualification" and symbol == "NumPy centered SVD" and versions.get("numpy"):
        return {"name": "NumPy", "implementationName": "NumPy", "symbol": "numpy.linalg.svd",
                "version": versions["numpy"]}
    if (method == "diagnostics.explain.tree_shap"
            and symbol == "SHAP TreeExplainer and scikit-learn tree models" and versions.get("shap")):
        return {"name": "SHAP", "implementationName": "SHAP", "symbol": "shap.TreeExplainer",
                "version": versions["shap"]}
    if (method == "diagnostics.explain.model_agnostic"
            and symbol in {"SHAP ExactExplainer on the empirical background", "shap.ExactExplainer"}
            and (version := versions.get("shap") or versions.get("reference_library"))):
        return {"name": "SHAP", "implementationName": "SHAP", "symbol": "shap.ExactExplainer",
                "version": version}
    return diagnostic_reference_identity(method, symbol, versions)


def augmentation_reference_identity(method, symbol, versions):
    """Publish the seeded SciPy oracle shared by direct and SDK augmentation runs."""
    if (method == "augmentation.mixup.local_mixup"
            and symbol in {"scipy_reference.PCG64Mixup", "NumPy PCG64 beta and permutation; SciPy squared Euclidean neighbors"}
            and all(versions.get(package) for package in ("numpy", "scipy"))):
        calls = (("numpy", "numpy.random.PCG64"), ("scipy", "scipy.spatial.distance.cdist"),
                 ("numpy", "numpy.argsort"), ("numpy", "numpy.random.Generator.choice"),
                 ("numpy", "numpy.random.Generator.beta"))
        return {"name": "NumPy + SciPy", "implementationName": "NumPy + SciPy", "language": "Python",
                "symbol": "scipy.spatial.distance.cdist + seeded convex mixing",
                "version": f"numpy {versions['numpy']}, scipy {versions['scipy']}",
                "composition": {"scope": "Squared Euclidean neighbours excluding the calibration row itself, "
                                         "followed by seeded partner selection and beta-weighted mixing",
                                "components": [{"language": "Python", "package": package,
                                                "version": versions[package], "callable": call}
                                               for package, call in calls]}}
    if not (method.startswith("augmentation.") and (calls := AUGMENTATION_REFERENCE_CALLS.get(symbol))
            and versions.get("numpy") and versions.get("scipy")):
        return {}
    name = "NumPy + SciPy"
    components = [("numpy", "numpy.random.PCG64"), *(("scipy", call) for call in calls)]
    return {
        "name": name, "implementationName": name, "symbol": symbol.removeprefix("NumPy PCG64 and "),
        "version": f"numpy {versions['numpy']}, scipy {versions['scipy']}",
        "composition": {
            "scope": "The declared PCG64 seed and SciPy operations on one ordered calibration batch",
            "components": [
                {"language": "Python", "package": package, "version": versions[package], "callable": call}
                for package, call in components
            ],
        },
    }


def wavelet_reference_identity(method, symbol, versions, *, attested_calls=None):
    """Describe the measured PyWavelets denoising sequence in either execution mode."""
    calls = ("pywt.wavedec", "pywt.threshold", "pywt.waverec")
    if (method != "preprocessing.wavelets.wavelet_denoise"
            or symbol not in {"pywt.wavedec/threshold/waverec", "+".join(calls)}
            or not all(versions.get(package) for package in ("PyWavelets", "numpy"))
            or attested_calls is not None and not all(attested_calls.get(call, 0) > 0 for call in calls)):
        return {}
    return {
        "name": "PyWavelets", "implementationName": "PyWavelets", "language": "Python",
        "symbol": "pywt.wavedec → pywt.threshold → pywt.waverec",
        "version": f"PyWavelets {versions['PyWavelets']}, numpy {versions['numpy']}",
        "composition": {
            "scope": "Wavelet decomposition, median-based noise estimate, soft threshold and reconstruction",
            "components": [
                {"language": "Python", "package": package, "version": versions[package], "callable": call}
                for package, call in (("PyWavelets", calls[0]), ("numpy", "numpy.median"),
                                      ("PyWavelets", calls[1]), ("PyWavelets", calls[2]))
            ],
        },
    }


def _measurement(key, operand, build, hardware):
    versions = operand.get("versions", {})
    symbol = operand.get("symbol") or operand.get("implementation")
    if not symbol and operand.get("symbols"):
        symbol = " + ".join(operand["symbols"])
    language = operand.get("language") or ("R" if "R" in versions else "Python")
    owner = key in {"native_c_abi", "python_roles"}
    package = operand.get("library")
    if package and "::" in package and " " not in package:
        symbol = symbol or package
        package = package.split("::", 1)[0]
    if not package and not owner:
        short = (symbol or "").split("::", 1)[0].split(".", 1)[0].split(" ", 1)[0].lower()
        if short == "sklearn" or symbol == "query-local weighted sklearn PLSRegression":
            short = "scikit-learn"
        package = next((name for name in versions if name.lower() == short), None)
        package = package or next((name for name in versions if name not in {"python", "R", "Octave"}), None)
    version = (operand.get("library_version") or build.get("version") if owner
               else versions.get(package) or operand.get("version"))
    notes = [f"{name} {value}" for name, value in versions.items()]
    row = {"name": "n4m" if owner else package or symbol or language,
           "language": language, "version": version, "symbol": symbol,
           "status": operand["status"]}
    if source := operand.get("source_sha256"):
        # The digest of the external source that the verifier pinned and the run executed, not a label.
        row["sourceSha256"] = source
    if key == "native_c_abi":
        row["executionRoute"] = "native_c_abi"
    if key == "python_roles":
        row.update(implementationType="binding", bindingRoute="python")
    timing = operand.get("timing")
    if timing and key != "python_roles" and hardware["source"] == "local":
        if timing["unit"] != "ms":
            raise ValueError(f"Unexpected direct timing unit for {key}")
        notes.append(timing["scope"])
        row.update(milliseconds=timing["value"], statistic=timing["statistic"],
                   samples=timing["sample_count"], timingScope=timing["scope"])
    elif key == "native_c_abi" and hardware["source"] == "local":
        for field, scope in (
            ("fit_and_role_ms", "C++ probe fit and recorded output role"),
            ("split_ms", "C++ procedure, fold retrieval and index validation"),
            ("elapsed_ms", "C++ probe fit and recorded model output"),
        ):
            if field in operand:
                row.update(milliseconds=operand[field], statistic="single run", samples=1, timingScope=scope)
                notes.append(scope)
                break
    row["note"] = " · ".join(notes)
    return row


def heldout_prediction_reference_identity(method, symbol, versions):
    """Resolve the actual package of older, verified held-out receipts."""
    sklearn_profiles = {
        "models.regularized.ridge_pls": "ridge-augmented sklearn PLSRegression",
        "models.regularized.weighted_pls": "square-root weighted sklearn PLSRegression",
    }
    if sklearn_profiles.get(method) == symbol and symbol and versions.get("scikit-learn"):
        return {"name": "scikit-learn", "version": versions["scikit-learn"]}
    if (method == "models.specialized.ecr" and symbol == "Octave libPLS ecr(center)"
            and versions.get("libPLS") and versions.get("Octave") and versions.get("ecr_sha256")):
        return {"name": "libPLS", "language": "Octave", "symbol": "ecr",
                "version": f"{versions['libPLS']} / Octave {versions['Octave']}"}
    return {}


def _comparison(edge, cell):
    metric = edge["metric"]
    if metric != "elementwise_allclose":
        value = edge.get("value")
        if value is None and edge["left"] == "native_c_abi" and edge["right"] == cell["canonical_reference"]:
            value = cell.get("metrics", {}).get(metric, cell.get(metric))
        if value is None:
            return None
        result = {"value": value, "metric": METRIC_LABELS.get(metric, metric)}
        if "tolerance" in edge:
            result["tolerance"] = edge["tolerance"]
        return result
    output = edge.get("output")
    has_axis = any(item.get("output") == "axis" for item in cell["comparisons"])
    label = ("Max absolute axis difference" if output == "axis" else
             "Max absolute value difference" if has_axis else "Max absolute difference")
    value = edge.get("max_absolute_delta", edge.get("max_absolute_error"))
    if edge.get("field"):
        label = f"Maximum absolute difference · {edge['field'].replace('_', ' ')}"
    if value is None and edge["left"] == "native_c_abi":
        if "different_columns" in cell:
            label, value = "Different columns", cell["different_columns"]
        elif "index_mismatches" in cell:
            label, value = "Index mismatches", cell["index_mismatches"]
        else:
            value = cell.get("metrics", {}).get("max_abs")
    if value is None:
        return None
    result = {"value": value, "metric": label}
    if edge["rtol"] == 0:
        result["tolerance"] = edge["atol"]
    return result


def add_direct_evidence(view, filename, receipt, cells):
    methods = {method["id"]: method for method in view["methods"]}
    receipt_hardware = timing_hardware(receipt)
    for cell in cells:
        hardware = timing_hardware(cell) if "host" in cell else receipt_hardware
        method = methods[cell["method"]]
        case = cell["scenario"]
        canonical = cell["canonical_reference"]
        build = (receipt["native_builds"][cell["native_run"]["preset"]] if filename == DIAGNOSTICS
                 else receipt.get("native_build", {}))
        rows = {key: _measurement(key, value, build, hardware)
                for key, value in cell["operands"].items()}
        if filename in {SPECTRAL, DIAGNOSTICS, HDBSCAN, "shap-reference-evidence-v1.json"}:
            operand = cell["operands"][canonical]
            rows[canonical].update(live_diagnostic_identity(
                cell["method"], operand.get("symbol") or operand.get("library"), operand.get("versions", {}),
            ))
            if filename == SPECTRAL:
                rows[canonical].update(wavelet_reference_identity(
                    cell["method"], operand.get("symbol"), operand.get("versions", {}),
                ))
            if filename == SPECTRAL and type(case.get("seed")) is int:
                rows[canonical].update(augmentation_reference_identity(
                    cell["method"], operand.get("symbol"), operand.get("versions", {}),
                ))
        if filename == "registry-heldout-evidence-v1.json":
            operand = cell["operands"][canonical]
            symbol, versions = operand.get("implementation"), operand.get("versions", {})
            rows[canonical].update(discriminant_reference_identity(cell["method"], symbol, versions))
            rows[canonical].update(diagnostic_reference_identity(cell["method"], symbol, versions))
            rows[canonical].update(heldout_prediction_reference_identity(cell["method"], symbol, versions))
            if (cell["method"] == "models.classification.pls_logistic" and symbol == "SIMPLS + scipy.optimize.root"
                    and versions.get("scipy")):
                rows[canonical].update(name="SciPy", version=versions["scipy"])
        for edge in sorted(cell["comparisons"], key=lambda edge: edge.get("output") == "axis"):
            basis = {canonical: "reference", "native_c_abi": "native"}.get(edge["right"])
            if not basis:
                continue
            row = rows[edge["left"]]
            check = f"{basis}Check"
            if row.get(check) != "fail":
                row[check] = check_outcome(edge["status"])
            if delta := _comparison(edge, cell):
                field = f"{basis}Delta"
                if field in row:
                    detail = f"{delta['metric']} {delta['value']:.6g} ({edge['status']})"
                    row["note"] = " · ".join(filter(None, (row["note"], detail)))
                else:
                    row[field] = delta
        if filename == SPECTRAL:
            for key, row in rows.items():
                # A measured failure keeps its verdict and exact delta; only an exactly matching documented
                # configuration (versions, parameters, tolerance, input) gains the reviewed-limit pointer.
                if row.get("referenceCheck") == "fail" and (limit := library_numerical_limit(cell, key)):
                    row.update(reviewedReferenceLimit=limit[0], externalWarning=True)
                    row["note"] = " · ".join(filter(None, (row["note"], limit[1])))
        if related := cell.get("diagnostics", {}).get("rank_two_matrix_completion"):
            rows["softimpute"] = {
                "name": "softImpute", "symbol": "softImpute::softImpute + pls::plsr", "language": "R",
                "version": related["versions"]["softImpute"], "status": "measured",
                "referenceCheck": "informational", "externalWarning": True,
                "referenceDelta": {"value": related["rmse_rel"], "metric": "Relative RMSE"},
                "note": ("External discrepancy: rank-two matrix completion and calibration column-mean "
                         "imputation give different held-out predictions with the same SIMPLS solver."),
            }
        method["scenarios"].append({
            "id": case["id"], "label": case["id"].split(f"{method['id']}/", 1)[-1].replace("/", " · "),
            "status": cell["status"], "comparisonProtocol": SCOPED_PROFILES[filename],
            "reference": rows[canonical], "native": rows["native_c_abi"], "hardware": hardware,
            "variants": [rows["python_roles"]] if "python_roles" in rows else [],
            "libraries": [value for key, value in rows.items()
                          if key not in {canonical, "native_c_abi", "python_roles"}],
            **({"basisNote": case["description"]} if case.get("description") else {}),
            **seed_fields(method, case.get("parameters"), case.get("seed")),
        })
        view["scenarioCount"] += 1
