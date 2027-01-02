"""Join the public catalog to the portable C++ campaign receipts."""

import gzip
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import geometric_mean, mean
from urllib.parse import urlencode

from comparison_inventory import BINDING_VALIDATION_ROUTES
from sdk_campaign import SDK_NAMES, self_reference

from benchmarks.cross_binding import fixture_domain, method_verdict, reference_model
from benchmarks.cross_binding.campaign_binding_matrix import MATRIX_SCHEMA
from benchmarks.cross_binding.category_timing_receipts import (
    ABSOLUTE_QUALIFICATION_REFERENCES,
    verify_reviews,
)
from benchmarks.cross_binding.category_timing_receipts import (
    cli_spread as reviewed_cli_spread,
)
from benchmarks.cross_binding.pair_reference_sdk_timings import (
    SCHEMA as SDK_TIMING_SCHEMA,
)
from benchmarks.cross_binding.paired_operator_timing import (
    AUGMENTATION_SDK_SCHEMA,
    augmentation_cli_spread,
    sample_spread,
)
from benchmarks.cross_binding.report_anchored_campaign import LEGACY_VERSIONS, VERSION
from scripts.campaign_reference_warning import STOCK_SIGMOID_WARNING

VALIDATION_STUDIES = {
    "preprocessing.baselines.airpls": ("AirPLS precision study", "airpls_stopping"),
    "preprocessing.baselines.beads": ("BEADS solver study", "beads_solver_sensitivity"),
}
DIVERGENCE_SECTIONS = {
    "aom_pop.linear_ridge_stack": "aom-linear-ridge-stack",
    "models.pls.kernel": "kernel-pls",
    "models.heads.pls_glm": "pls-glm",
    "utilities.q_residuals": "q-residuals",
    "models.specialized.gpr_pls": "gpr-pls",
    "models.multiblock.on_pls": "onpls",
    "models.ensembles.moment_stack": "momentstack",
}
VERDICT_SUMMARIES = {
    "models.pls.kernel": STOCK_SIGMOID_WARNING,
}

WARNING_EXPLANATIONS = {
    "Roundoff changes the reference stopping iteration on a spectrum with two zero residuals. See the AirPLS precision study.":
        "pybaselines rounds two zero residuals below zero and takes an extra iteration. n4m agrees with the high-precision control.",
    "The authored Octave solver amplifies rounding on uniform spectra. See the BEADS solver study.":
        "The authors’ MATLAB code, run in GNU Octave, amplifies rounding in its sparse normal-equation solve. n4m agrees with the high-precision control.",
    "SciPy's sparse solve amplifies rounding on the uniform fixture. See the BEADS solver study.":
        "pybaselines’ SciPy sparse normal-equation solve amplifies rounding on the uniform fixture.",
}

PUBLIC_DATA = "anchored-campaign.json.gz"
CANDIDATE_REPLAY = "parity/campaign-failure-replay.json"
FIXTURE_SETTINGS = "reference-fixture-settings.json.gz"
FIXTURE_LABELS = "reference-fixture-labels.json.gz"
SDK_TIMINGS = "reference-sdk-timings.json.gz"
AUGMENTATION_SDK_TIMINGS = "augmentation-sdk-timings.json.gz"
# Instrumented replays that split each same-SDK clock into the tested operator's
# own calls and the pipeline work that both arms share.
OPERATOR_TIMING_FILES = (
    "reference-sdk-operator-timings.json.gz",
    "reference-sdk-operator-timings-drivers.json.gz",
    "reference-sdk-operator-timings-r.json.gz",
)
OPERATOR_TIMING_SCHEMA = "nirs4all-methods.sdk-timing-decomposition.v1"
CLI_TIMINGS = "reference-cli-timings.json.gz"
STATUS = {
    "pass": "Pass",
    "warning": "Warning",
    "fail": "Fail",
    "measured": "Outside parity scope",
    reference_model.PENDING: "Pending requalification",
}
NATIVE_CELL = (
    "Portable C++ anchor runs. They are validated against the primary reference, and every "
    "binding and build is validated against them."
)
# A pending mode is published without evidence or verdict and is not a coverage gap.
PENDING_LABEL = "Pending: {reason}"
PROFILES = [
    ("blas-on", "BLAS", "C++ with BLAS"),
    ("omp-on", "OMP", "C++ with OpenMP"),
    ("blas-omp", "B+O", "C++ with BLAS and OpenMP"),
    ("cuda-on", "CUDA", "C++ CUDA build"),
]
PROFILE_GROUPS = {
    "blas-on": "BLAS build",
    "omp-on": "OpenMP build",
    "blas-omp": "BLAS + OpenMP build",
    "cuda-on": "CUDA build",
}
# Presentation only: the icon names follow the shared nirs4all-ui language icons.
COLUMN_ICONS = {
    "native": "cplusplus",
    "python": "python",
    "r": "r",
    "js_wasm": "wasm",
    "octave": "octave",
    "rust_linked": "rust",
    "rust_dynamic": "rust",
}
# Presentation only: the matrix filters its columns by execution backend.
COLUMN_BACKENDS = {
    "python": "python",
    "r": "r",
    "js_wasm": "wasm",
    "octave": "octave",
    "rust_linked": "rust",
    "rust_dynamic": "rust",
}
SDK_SHORT = {"rust": "Rust", "python": "Py", "r": "R", "wasm": "WASM", "octave": "Oct"}
LANGUAGE_ICONS = {
    "python": "python",
    "r": "r",
    "gnu octave": "octave",
    "octave": "octave",
    "javascript": "javascript",
    "c++": "cplusplus",
    "rust": "rust",
    "matlab": "matlab",
}
# Display order shared by the catalogue, matrix and reference filters.
FAMILY_LABELS = {
    "models": "Models",
    "preprocessing": "Preprocessing",
    "selection": "Variable selection",
    "filters": "Filters",
    "augmentation": "Augmentation",
    "splitters": "Splitters",
    "diagnostics": "Diagnostics",
    "utilities": "Utilities",
}
# The shared nirs4all-ui category accent rotation.
FAMILY_ACCENTS = (
    "#0d9488", "#0891b2", "#4f46e5", "#d97706", "#10b981", "#0f766e", "#06b6d4", "#4338ca",
)
COLUMNS = [
    ("primary", "Ref", "Portable C++ versus the primary reference (verdict)"),
    ("native", "C++", "Portable C++ execution"),
    *BINDING_VALIDATION_ROUTES,
    *PROFILES,
    ("secondary", "Sec", "Secondary references versus portable C++ (no verdict)"),
]
LANGUAGE_COLUMN = {
    "python": "python",
    "r": "r",
    "gnu octave": "octave",
    "javascript": "js_wasm",
}
REFERENCE_CHOICES = {
    "diagnostics.local_density": ("Python", "sklearn.neighbors.LocalOutlierFactor"),
    "diagnostics.explain.model_agnostic": (
        "Python",
        "SHAP ExactExplainer on the empirical background",
    ),
    "selection.interval": ("Python", "numpy.concatenate (ordered interval slices)"),
}
PREFLIGHT = "diagnostics.preflight_qualification"
PREFLIGHT_REFERENCE = (
    "Python · NumPy / SciPy",
    "independent(entry, label, data, params)",
)
ANALYSIS_ONLY = {
    "model_selection.fanova": "fanova_backend_not_compiled",
    "model_selection.mixed_effects": "mixed_effects_backend_not_compiled",
}
# Headline outputs for procedures that report several different quantities.
# The remaining measured means stay available in the score tooltip.
HEADLINE_OUTPUTS = {
    "aom_pop.aom_chain_scores": "cv_rmse",
    "aom_pop.linear_ridge_grid": "alphas",
    "diagnostics.approximate_press": "press",
    "diagnostics.cluster_jaccard_matrix": "jaccard_scores",
    "diagnostics.correlation_test": "correlation",
    "diagnostics.energy_distance": "statistic",
    "diagnostics.explain.linear_shap": "attributions",
    "diagnostics.explain.model_agnostic": "attributions",
    "diagnostics.explain.tree_shap": "attributions",
    "diagnostics.factor_association_exact": "p_value",
    "diagnostics.group_means": "group_means",
    "diagnostics.hdbscan": "Maximum scaled numerical difference",
    "diagnostics.linear_sum_assignment": "assignment_columns",
    "diagnostics.local_density": "lof",
    "diagnostics.model_comparison": "p_value",
    "diagnostics.model_selection": "mean_rmse",
    "diagnostics.pca_monitor": "monitored_q",
    "diagnostics.pca_reference_qc": "q",
    "diagnostics.permanova": "pseudo_f",
    "diagnostics.paired_bootstrap": "interval",
    "diagnostics.permdisp": "f_statistic",
    "diagnostics.pls_diagnostics": "dmodx",
    "diagnostics.pls_monitoring": "t2",
    "diagnostics.preflight_qualification": "scores",
    "diagnostics.regression_metrics": "rmse",
    "diagnostics.regression_scores": "rmse",
    "diagnostics.spectral_events_qc": "global_spike_fraction",
    "diagnostics.spectral_noise_proxy": "global_noise_sigma",
    "diagnostics.spectral_population_events_qc": "global_spike_fraction",
    "diagnostics.spectral_reference_qc": "spectral_angle",
    "diagnostics.variance_components": "within_variance",
    "model_selection.fanova": "main_fractions",
    "model_selection.mixed_effects": "beta",
    "model_selection.normalize_loss": "loss_ratios",
    "model_selection.ranking": "average_ranks",
    "model_selection.relative_gain": "mean_gain",
    "utilities.concentration_sampler": "concentrations",
    "utilities.finite_column_quantiles": "quantiles",
    "utilities.hotelling_t2": "hotelling_t2",
    "utilities.moments": "cxx",
    "utilities.q_residuals": "q_residuals",
    "utilities.ragged_summary": "summary_features",
    "utilities.signal_type_detector": "confidence",
    "utilities.target_sampler": "y",
    "utilities.transfer_choice": "scores",
    "utilities.transfer_metrics": "cka_similarity",
}


def signature(method):
    name = method.get("fq_name")
    estimator = method.get("estimator") or {}
    if name and estimator.get("params"):
        params = ", ".join(
            f"{p['name']}={p['default']!r}" if "default" in p else p["name"]
            for p in estimator["params"]
        )
        return f"{name}({params})"
    if name:
        return name
    symbols = method.get("c_surface") or method.get("abi_symbols", [])
    return " · ".join(symbols) if isinstance(symbols, list) else ""


def identity(method):
    """Split the public n4m name into its package and method name, without parameters."""
    name = method.get("fq_name") or ""
    qualified = name.removeprefix("n4m.")
    package, _, leaf = qualified.rpartition(".")
    return {"fq_name": name, "package": package, "name": leaf or qualified}


_PACKAGE_CALL = re.compile(r"^([A-Za-z_][\w-]*)::([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)")
_DOTTED_CALL = re.compile(r"^([A-Za-z_]\w*)((?:\.[A-Za-z_]\w*)+)")
_TOOLBOX_CALL = re.compile(r"^(.+?) / ([A-Za-z_]\w*)")
_FUNCTION_CALL = re.compile(r"^([A-Za-z_]\w*)\(")
_IDENTIFIER = re.compile(r"^[A-Za-z_]\w*$")
_LIBRARY_WORDS = re.compile(
    r"^(NumPy|numpy|SciPy|scipy|scikit-learn|sklearn|statsmodels|SHAP)\s+", re.IGNORECASE
)


def _strip_note(text):
    """Drop a trailing parenthetical note, which stays in the full identity."""
    return re.sub(r"\s*\([^()]*\)\s*$", "", text).strip()


def _callable(part, library):
    part = part.strip()
    if match := _PACKAGE_CALL.match(part):
        return match[1], match[2]
    if match := _TOOLBOX_CALL.match(part):
        return match[1], match[2]
    if match := _DOTTED_CALL.match(part):
        path = match[2].split(".")[1:]
        leaf = path[-1]
        if len(path) > 1 and path[-2][:1].isupper():
            leaf = f"{path[-2]}.{leaf}"
        return match[1], leaf
    if match := _FUNCTION_CALL.match(part):
        return library, match[1]
    if library and _IDENTIFIER.match(_strip_note(part)):
        return library, _strip_note(part)
    return None


def reference_identity(reference, versions=()):
    """Compact library and callable for a recorded reference; the full identity is kept for the tooltip."""
    if not reference:
        return None
    language, implementation = reference
    spoken, _, hint = language.partition(" · ")
    full = " · ".join([language, implementation, *[f"version {version}" for version in versions]])
    if match := re.fullmatch(r"([A-Za-z][\w-]*) · ([A-Za-z_]\w*)", implementation.strip()):
        return {
            "language": spoken,
            "icon": LANGUAGE_ICONS.get(spoken.lower()),
            "library": match[1],
            "callable": match[2],
            "full": full,
        }
    text = implementation.split(" · ", 1)[0].strip()
    for prefix in (f"{spoken} ", "base R "):
        if text.startswith(prefix) and len(text) > len(prefix):
            text = text[len(prefix):]
    library, calls, libraries = hint or None, [], []
    for part in re.split(r"\s*\+\s*", text):
        found = _callable(part, library)
        if found is None:
            calls = []
            break
        library = found[0]
        if library and library not in libraries:
            libraries.append(library)
        calls.append(found[1])
    if calls:
        return {
            "language": spoken,
            "icon": LANGUAGE_ICONS.get(spoken.lower()),
            "library": " + ".join(libraries) or None,
            "callable": " + ".join(calls),
            "full": full,
        }
    description = _strip_note(text)
    library = hint or None
    if match := _LIBRARY_WORDS.match(description):
        library = library or match[1]
        description = description[match.end():] or description
    return {
        "language": spoken,
        "icon": LANGUAGE_ICONS.get(spoken.lower()),
        "library": library,
        "callable": None,
        "description": description,
        "full": full,
    }


def _number(value):
    """Three significant digits with a compact exponent, for display only."""
    text = f"{value:.3g}"
    return re.sub(r"e([+-])0*(\d)", lambda m: f"e{'' if m[1] == '+' else '-'}{m[2]}", text)


def multiplier(value):
    return f"{Decimal(f'{value:.3g}').normalize():f}×"


def _reference(run, method):
    language = run["language"]
    implementation = run["implementation"]
    if run.get("reference_role") == reference_model.PRIMARY:
        if method == PREFLIGHT and language.lower() == "python":
            return PREFLIGHT_REFERENCE
        if method == "diagnostics.local_density" and implementation in {
            "sklearn.neighbors.LocalOutlierFactor",
            "sklearn.neighbors.LocalOutlierFactor with zero-reachability check",
        }:
            return "Python · scikit-learn", "sklearn.neighbors.LocalOutlierFactor"
        if implementation == "spectral_encoding_reference":
            return "Python · NumPy / scikit-learn", "spectral_encoding_reference(kind, **params)"
        if method == "preprocessing.scatter.area_normalization" and implementation in {
            "numpy.sum", "numpy.abs+numpy.sum", "scipy.integrate.trapezoid",
        }:
            return "Python · NumPy / SciPy", "area_normalization_reference(X, *, method, axis)"
    return ("Python" if language == "python" else language), implementation


def _stats(records, identifier, paired, operators=(), *, matched=False):
    """Mean differences of portable C++ from the primary reference, and the paired clocks."""
    records = [row for row in records if row["status"] != "measured"]
    deltas_by_metric = defaultdict(list)
    for row in records:
        if row["delta"] is not None:
            deltas_by_metric[row["metric"]].append(row["delta"])
        elif matched and row.get("validation", {}).get("relative_metric") == "mismatch fraction":
            deltas_by_metric[row["metric"]].append(row["validation"]["relative_error"])
    primary = (
        "Relative RMSE",
        "Maximum absolute error",
        "Different class labels",
        "membership differences",
        "Selected column differences",
    )
    metric = next((name for name in primary if name in deltas_by_metric), None)
    headline = HEADLINE_OUTPUTS.get(identifier)
    if headline and metric is None:
        candidates = [name for name in deltas_by_metric if name.split(" · ", 1)[0] == headline]
        if candidates:
            metric = max(candidates, key=lambda name: len(deltas_by_metric[name]))
    if metric is None and len(deltas_by_metric) == 1:
        metric = next(iter(deltas_by_metric))
    if matched and metric is None and deltas_by_metric:
        metric = max(deltas_by_metric, key=lambda name: len(deltas_by_metric[name]))
    delta = mean(deltas_by_metric[metric]) if metric else None
    comparisons = [
        row["validation"] for row in records
        if row["metric"] == metric and (matched or row["delta"] is not None)
    ]
    relative = None
    relative_metric = None
    usable = [check for check in comparisons if "relative_error" in check]
    relative_excluded = sum("relative_unavailable" in check for check in comparisons)
    if usable and len(usable) + relative_excluded == len(comparisons):
        labels = {check["relative_metric"] for check in usable if check["relative_error"]}
        if not labels:
            labels = {usable[0]["relative_metric"]}
        if len(labels) == 1:
            relative = mean(check["relative_error"] for check in usable)
            relative_metric = labels.pop()
    speed = geometric_mean(paired) if paired else None
    operator_speed = geometric_mean(split["ratio"] for split in operators) if operators else None
    worst_budget = max(
        (score for row in records if (score := row.get("validation", {}).get("score")) is not None),
        default=None,
    )
    return {
        "delta": f"{delta:.3g}" if metric else None,
        "metric": metric,
        "speed": f"{speed:.2f}×" if speed is not None else None,
        "count": len({(row["fixture_sha256"], row["fixture"]) for row in records}),
        # Display forms of the same two values.
        "delta_display": _number(delta) if metric else None,
        "delta_value": delta,
        "relative_value": relative,
        "relative_display": f"{relative:.2e}" if relative is not None else None,
        "relative_metric": relative_metric,
        "relative_excluded": relative_excluded,
        "delta_samples": len(deltas_by_metric[metric]) if metric else 0,
        "delta_output": headline.replace("_", " ") if headline and metric and metric.split(" · ", 1)[0] == headline else None,
        "delta_by_metric": [
            {"metric": name, "delta": _number(mean(values)), "samples": len(values)}
            for name, values in sorted(deltas_by_metric.items())
        ] if len(deltas_by_metric) > 1 else [],
        "speed_display": multiplier(speed) if speed is not None else None,
        "speed_ratio": speed,
        "timed": len(paired),
        **({
            "operator_speed_display": multiplier(operator_speed),
            "operator_speed_ratio": operator_speed,
            "operator_timed": len(operators),
        } if operator_speed is not None else {}),
        "worst_budget": _number(worst_budget) if worst_budget is not None else None,
    }


def _historical_verdicts(scope):
    """Review archived primary warnings using evidence available in the receipt."""
    from benchmarks.cross_binding.qualification_validation import warning_justification

    runs = {run["id"]: run for run in scope["runs"]}
    for edge in scope["comparisons"]:
        if edge["relation"] != reference_model.PRIMARY or edge["status"] != "warning":
            continue
        validation = edge.get("validation", {})
        if edge["metric"] == "Maximum absolute error" and "max_abs_diff" not in validation:
            validation = {**validation, "max_abs_diff": edge.get("delta")}
        warning = warning_justification(
            scope["method"], scope["scenario"], edge["metric"], validation,
            runs[edge["right"]]["reference_id"], validation.get("convergence"),
        )
        if warning:
            edge["validation"] = {**validation, "justified_warning": warning}
        else:
            edge["recorded_status"] = edge["status"]
            edge["status"] = "fail"
            edge["reason"] = "The recorded comparison has no applicable bounded warning."
    return scope


def _same_reference_model(data, raw):
    return data.get("reference_model_sha256") == hashlib.sha256(raw).hexdigest()


def _campaign_model(path):
    """The five-host study carries the exact reference declarations used at measurement time."""
    if path.resolve() == Path(__file__).resolve().parents[1] / "benchmarks/mf1" / PUBLIC_DATA:
        return gzip.decompress(path.with_name("reference-model.json.gz").read_bytes())
    return reference_model.PATH.read_bytes()


def _load_campaign(path, *, browse_archive=False, register=None):
    """Scopes in the reference model, and the modes published as pending."""
    if not path.is_file():
        return [], {}, {}
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    data = json.loads(raw)
    if data["schema"] in LEGACY_VERSIONS:
        if browse_archive:
            return [
                _historical_verdicts(reference_model.qualify_scope_identities(
                    scope, legacy=True, preserve_retired_controls=True,
                ))
                for scope in data["scopes"]
            ], {}, {}
        return [_historical_verdicts(reference_model.upgrade_scope(scope)) for scope in data["scopes"]], {}, {}
    if data["schema"] != VERSION:
        raise ValueError(f"Unsupported measurement schema in {path}")
    attributions = reference_model.discrepancy_index(register) if register is not None else None
    model = _campaign_model(path) if register is not None else reference_model.PATH.read_bytes()
    preserve_controls = _same_reference_model(data, model)
    if register is not None:
        if not preserve_controls or not data.get("complete"):
            raise ValueError("Unsealed campaign or reference model mismatch")
        if (
            data.get("register_sha256")
            != hashlib.sha256(
                reference_model.PATH.with_name("discrepancy_register.json").read_bytes()
            ).hexdigest()
        ):
            raise ValueError("Campaign register digest mismatch")
        return data["scopes"], {}, json.loads(model)["methods"]
    return [
        _historical_verdicts(reference_model.qualify_scope_identities(
            scope, preserve_retired_controls=preserve_controls, attributions=attributions,
        ))
        for scope in data["scopes"]
    ], data.get("pending_modes", {}), {}


def _load_cases(path):
    return _load_campaign(path)[0]


def case_file(docs):
    configured = os.environ.get("N4M_ANCHORED_CAMPAIGN")
    return Path(configured) if configured else docs / "benchmarks" / PUBLIC_DATA


def _load_sdk_timings(docs, campaign):
    path = docs / "benchmarks" / SDK_TIMINGS
    if not path.is_file() or not campaign.is_file():
        return {}
    data = json.loads(gzip.decompress(path.read_bytes()))
    if data["schema"] != SDK_TIMING_SCHEMA:
        raise ValueError(f"Unsupported paired SDK timing schema in {path}")
    if data["campaign_sha256"] != hashlib.sha256(campaign.read_bytes()).hexdigest():
        if os.environ.get("N4M_ANCHORED_CAMPAIGN"):
            return {}
        raise ValueError(f"The SDK timing pairs in {path} name a different reference campaign")
    return {(case["method"], case["fixture"], case["fixture_sha256"]): case["pairs"] for case in data["cases"]}


def _load_operator_timings(docs, campaign):
    evidence = docs / "benchmarks"
    paths = [evidence / name for name in OPERATOR_TIMING_FILES if (evidence / name).is_file()]
    if not paths or not campaign.is_file():
        return {}
    campaign_digest = hashlib.sha256(campaign.read_bytes()).hexdigest()
    cases = {}
    for path in paths:
        data = json.loads(gzip.decompress(path.read_bytes()))
        if data["schema"] != OPERATOR_TIMING_SCHEMA:
            raise ValueError(f"Unsupported SDK timing decomposition schema in {path}")
        if data["campaign_sha256"] != campaign_digest:
            if os.environ.get("N4M_ANCHORED_CAMPAIGN"):
                continue
            raise ValueError(f"The decomposition in {path} names other campaign or SDK timing receipts")
        for case in data["cases"]:
            key = (case["method"], case["fixture"], case["fixture_sha256"], case["binding"], case["reference"])
            if key in cases:
                raise ValueError(f"Duplicate operator timing receipt for {key}")
            cases[key] = case
    return cases


def _operator_split(case):
    """The operator-only clocks of one instrumented pair and the pipeline time the arms share."""
    arms = case["arms"]
    binding, reference = (arms[arm]["operator_ms"] for arm in ("binding", "reference"))
    if not all(math.isfinite(value) and value > 0 for value in (binding, reference)):
        raise ValueError(f"Invalid operator clocks for {case['method']}/{case['fixture']}")
    shared = [data["receipt_window_ms"] - data["operator_ms"] - data.get("forced_gc_ms", 0) for data in arms.values()]
    return {
        "reference_ms": reference,
        "binding_ms": binding,
        "ratio": reference / binding,
        "shared_ms": mean(shared),
        **({"reference_forced_gc_ms": arms["reference"]["forced_gc_ms"]}
           if "forced_gc_ms" in arms["reference"] else {}),
        "calls": {
            arm: {name: call["calls"] for name, call in arms[arm]["operator_calls"].items()}
            for arm in arms
        },
        "samples": case["samples"],
    }


def _load_augmentation_sdk_timings(docs, campaign):
    evidence = docs / "benchmarks"
    path = evidence / AUGMENTATION_SDK_TIMINGS
    if not path.is_file() or not campaign.is_file():
        return {}
    data = json.loads(gzip.decompress(path.read_bytes()))
    if (
        data["schema"] != AUGMENTATION_SDK_SCHEMA
        or data["campaign_sha256"] != hashlib.sha256(campaign.read_bytes()).hexdigest()
    ):
        if os.environ.get("N4M_ANCHORED_CAMPAIGN"):
            return {}
        raise ValueError(f"The augmentation timing evidence in {path} names other archive receipts")
    keys = ("method", "fixture", "fixture_sha256", "binding", "reference")
    records = {tuple(case[key] for key in keys): {**case, "runtime": data["runtime"]}
               for case in (*data["cases"], *data["excluded"])}
    if len(records) != len(data["cases"]) + len(data["excluded"]):
        raise ValueError("Duplicate augmentation SDK timing fixture")
    return records


def _augmentation_sdk_pair(case, pair, runs):
    if any(
        case["executed"][arm]["output_sha256"] != runs[pair[arm]]["output_sha256"]
        or case["executed"][arm]["recipe_sha256"] != runs[pair[arm]]["recipe_sha256"]
        for arm in ("binding", "reference")
    ):
        raise ValueError(f"The augmentation timing replays other recipes or outputs for {case['method']}/{case['fixture']}")
    pipeline, method = case["pipeline"], case["operator"]
    return {
        **pipeline, "ratio": pipeline["reference_ms"] / pipeline["binding_ms"],
        "spread_ms": sample_spread(pipeline, ("binding", "reference")),
        "runtime": case["runtime"],
        "operator": {
            **method, "ratio": method["reference_ms"] / method["binding_ms"],
            "spread_ms": sample_spread(method, ("binding", "reference")),
            "shared_ms": case["shared_ms"],
        },
    }


def _sdk_timing_pairs(identifier, cases, canonical, timings, operators=None, augmentation=None):
    pairs = []
    for case in cases:
        runs = {run["id"]: run for run in case["runs"] if run["mode"] == "sdk"}
        for pair in timings.get((identifier, case["scenario"], case["fixture_sha256"]), ()):
            if pair["reference"] in case.get("retired_reference_operands", ()):
                continue
            reference = runs[pair["reference"]]
            binding = runs[pair["binding"]]
            if reference["role"] != "reference" or binding["role"] != "binding":
                raise ValueError(f"Invalid same-SDK timing pair for {identifier}/{case['scenario']}")
            if identifier.startswith("augmentation."):
                key = identifier, case["scenario"], case["fixture_sha256"], binding["id"], reference["id"]
                proof = (augmentation or {}).get(key)
                if proof and "reason" not in proof and _reference(reference, identifier) == canonical:
                    pairs.append({
                        "fixture": case["scenario"], "fixture_sha256": case["fixture_sha256"],
                        "binding": binding["id"], "reference": reference["id"], "language": "Python",
                        "entry_point": pair["entry_point"], **_augmentation_sdk_pair(proof, pair, runs),
                    })
                continue
            if "samples" in pair:
                language = pair["sdk"]
                reference_ms, binding_ms = pair["reference_ms"], pair["binding_ms"]
                if (
                    language.casefold() != binding["language"].casefold()
                    or pair["samples"] < 2
                    or not all(math.isfinite(value) and value > 0 for value in (reference_ms, binding_ms))
                ):
                    raise ValueError(f"Invalid SDK timing rerun for {identifier}/{case['scenario']}")
            else:
                language = reference["language"]
                reference_ms, binding_ms = reference["elapsed_ms"], binding["elapsed_ms"]
                if (
                    language.casefold() != binding["language"].casefold()
                    or reference["entry_point"] != binding["entry_point"]
                    or reference["timing_scope"] != binding["timing_scope"]
                    or reference["recipe_sha256"] != pair["reference_recipe"]
                    or binding["recipe_sha256"] != pair["binding_recipe"]
                    or min(reference_ms, binding_ms) <= 0
                ):
                    raise ValueError(f"Invalid recovered SDK timings for {identifier}/{case['scenario']}")
            if _reference(reference, identifier) == canonical:
                reads_expected_values = "reads precomputed " in reference.get("timing_scope", "")
                split = (operators or {}).get(
                    (identifier, case["scenario"], case["fixture_sha256"], pair["binding"], pair["reference"])
                )
                if split and any(
                    split["arms"][arm]["output_sha256"] != run["output_sha256"]
                    for arm, run in (("binding", binding), ("reference", reference))
                ):
                    raise ValueError(f"The decomposition replays other outputs for {identifier}/{case['scenario']}")
                pairs.append({
                    "fixture": case["scenario"],
                    "fixture_sha256": case["fixture_sha256"],
                    "binding": binding["id"],
                    "reference": reference["id"],
                    "language": language,
                    "entry_point": pair.get("entry_point", reference["entry_point"]),
                    "reference_ms": reference_ms,
                    "binding_ms": binding_ms,
                    "ratio": None if reads_expected_values else reference_ms / binding_ms,
                    **({"scope": "Reference reads expected values"} if reads_expected_values else {}),
                    "samples": pair.get("samples", 1),
                    **({"operator": _operator_split(split)} if split else {}),
                })
    return pairs


def _load_cli_timings(docs, campaign):
    path = campaign.with_name(CLI_TIMINGS)
    if not path.is_file() or not campaign.is_file():
        return {}
    data = json.loads(gzip.decompress(path.read_bytes()))
    if data["schema"] != "nirs4all-methods.reference-cli-timings.v1":
        raise ValueError(f"Unsupported paired CLI timing schema in {path}")
    if data["campaign_sha256"] != hashlib.sha256(campaign.read_bytes()).hexdigest():
        if os.environ.get("N4M_ANCHORED_CAMPAIGN"):
            return {}
        raise ValueError(f"The CLI times in {path} name another campaign")
    return data["methods"]


def _check_timing_reference(identifier, key, pair, timing):
    """A faster timed baseline must reproduce the archived reference within its declared tolerance.

    The archived reference digest stays bound to the compared output. The public
    library call that produced it keeps its own measured clock.
    """
    errors = (timing["max_abs_error"], timing["max_relative_error"])
    if (
        timing["route"] != pair.get("reference_route")
        or not timing.get("callable")
        or not timing.get("metric")
        or not all(math.isfinite(value) and value >= 0 for value in (*errors, timing["tolerance"]))
        or not (math.isfinite(timing["public_call_ms"]) and timing["public_call_ms"] > 0)
        or not timing.get("public_call_route")
    ):
        raise ValueError(f"Incomplete timing baseline for {identifier}/{key}")
    identical = timing["output_sha256"] == pair["reference_output"]
    if identical and any(errors):
        raise ValueError(f"An identical timing baseline reports differences for {identifier}/{key}")
    if not identical and timing["max_relative_error"] > timing["tolerance"]:
        raise ValueError(f"The timing baseline for {identifier}/{key} is outside the reference tolerance")


def _retired_timing_operands(cases):
    """Operands whose clocks are not published: retired controls and nirs4all SDK runs."""
    return {
        (case["scenario"], case["fixture_sha256"], run_id)
        for case in cases for run_id in case.get("retired_reference_operands", ())
    } | {
        (case["scenario"], case["fixture_sha256"], run["id"])
        for case in cases for run in case["runs"] if _self_run(run)
    }


def _cli_timing_pairs(identifier, rows, timings, *, reviewed=False, cases=(), include_secondary=False):
    retired = _retired_timing_operands(cases)
    superseded = {
        (row["fixture"], row["fixture_sha256"], frozenset({row["left"]["id"], row["right"]["id"]}))
        for row in rows
        if row["mode"] == "cli"
        and row["relation"] in {reference_model.SECONDARY, reference_model.UNQUALIFIED}
    }
    references = {
        (row["fixture"], row["fixture_sha256"], row["left"]["id"], row["right"]["id"]):
        (row["left"], row["right"])
        for row in rows if row["mode"] == "cli" and row["relation"] == "primary"
    }
    if include_secondary:
        # Descriptive edges record the reference on the left.
        references.update({
            (row["fixture"], row["fixture_sha256"], row["right"]["id"], row["left"]["id"]):
            (row["right"], row["left"])
            for row in rows if row["mode"] == "cli" and row["relation"] == reference_model.SECONDARY
        })
    pairs = {}
    for pair in timings.get(identifier, ()):
        if pair.get("native_binding") or "binding" in pair.get("native_route", "").lower():
            raise ValueError(f"{identifier} has a CLI receipt timed through a binding")
        key = pair["fixture"], pair["fixture_sha256"], pair["native"], pair["reference"]
        if (key[0], key[1], pair["reference"]) in retired:
            continue
        if key not in references and (*key[:2], frozenset(key[2:])) in superseded:
            continue
        if key in pairs or key not in references:
            raise ValueError(f"No unique reference comparison for {identifier}/{key}")
        native, reference = references[key]
        if (
            pair["native_output"] != native["output_sha256"]
            or pair["reference_output"] != reference["output_sha256"]
            or pair["samples"] < 3
            or not pair["scope"]
            or not all(math.isfinite(pair[name]) and pair[name] > 0
                       for name in ("native_ms", "reference_ms"))
        ):
            raise ValueError(f"Invalid paired CLI timing for {identifier}/{key}")
        if timing := pair.get("timing_reference"):
            _check_timing_reference(identifier, key, pair, timing)
        spread = {}
        if pair.get("protocol") == "n4m.cli-adapter-pair.v1":
            if pair["samples"] < 5 or not pair.get("native_library_sha256"):
                raise ValueError(f"Incomplete CLI adapter pair for {identifier}/{key}")
            spread["spread_ms"] = sample_spread(pair, ("native", "reference"), warmups=1)
        elif reviewed:
            spread["spread_ms"] = reviewed_cli_spread(pair)
        elif identifier.startswith("augmentation."):
            spread["spread_ms"] = augmentation_cli_spread(pair)
        ratio = None if pair.get("reference_limit") else pair["reference_ms"] / pair["native_ms"]
        pairs[key] = {**pair, **spread, "ratio": ratio}
    return pairs


def _reviewed_sdk_pairs(identifier, cases, canonical, receipts):
    runs_by_fixture = {
        (case["scenario"], case["fixture_sha256"]): {
            run["id"]: run for run in case["runs"] if run["mode"] == "sdk"
        }
        for case in cases
    }
    pairs = []
    retired = _retired_timing_operands(cases)
    for record in receipts.get(identifier, ()):
        fixture, digest = record["fixture"], record["fixture_sha256"]
        if (fixture, digest, record["reference"]) in retired:
            continue
        reference = runs_by_fixture[fixture, digest][record["reference"]]
        # A former primary can now be descriptive only. Preserve its measured
        # comparison, but never attribute its SDK clocks to the new primary.
        if (reference.get("recorded_reference_role") == "reference"
                and reference.get("reference_role") in {reference_model.SECONDARY, reference_model.UNQUALIFIED}):
            continue
        if _reference(reference, identifier) != canonical:
            raise ValueError(f"The measured SDK pair names a different selected reference for {identifier}/{fixture}")
        pairs.append({
            "fixture": fixture, "fixture_sha256": digest,
            "binding": record["binding"], "reference": record["reference"], **record["projection"],
        })
    return pairs


def _column(row):
    relation = row["relation"]
    if relation in {"binding", "variant"}:
        left = row["left"]
        route = left.get("binding_route")
        if route:
            route = route.replace("-", "_")
        elif relation == "variant":
            return left.get("build")
        else:
            route = LANGUAGE_COLUMN.get(left["language"].lower())
        build = left.get("build")
        if build and build not in {"dev-release", "analysis-all", "emscripten", "emscripten-analysis"}:
            return route, build
        return route
    return relation


def matrix_columns(catalog):
    """Group the matrix columns by build: portable comparisons first, then each measured build profile."""
    measured = {
        column
        for card in catalog
        for mode in card["matrix"].values()
        for column in mode
    }
    names = {key: (short, name) for key, short, name in COLUMNS}
    # The SDK cohort shows the primary reference per execution backend: CLI and each in-n4a SDK.
    sdk = any("sdk_matrix" in card for card in catalog)

    def column(key, short, name, mode="cli", build=None):
        route = key.split("/", 1)[0]
        backend = COLUMN_BACKENDS.get(route, "cli")
        return {"key": key, "short": short, "name": name, "icon": COLUMN_ICONS.get(route), "mode": mode,
                "backends": f"{backend} {build}" if build else backend}

    def sdk_column(key, sdk_key, name):
        return {"key": key, "sdk": sdk_key, "short": SDK_SHORT[sdk_key], "name": name,
                "icon": sdk_key, "backends": sdk_key}

    groups = []
    if sdk:
        sdks = " ".join(SDK_NAMES)
        groups += [
            {"key": "reference", "label": "Primary reference",
             "backends": [("cli", "CLI"), *SDK_NAMES.items()],
             "columns": [
                 column("primary", "CLI", "CLI · portable C++ versus the primary reference (verdict)"),
                 *(sdk_column("primary", key, f"n4a · n4m in the {name} SDK versus the primary reference in the same language (verdict)")
                   for key, name in SDK_NAMES.items()),
             ]},
            {"key": "n4a", "label": "In-n4a runs vs direct C++",
             "columns": [
                 sdk_column("runs", key, f"n4a · the {name} SDK pipeline reproduces direct portable C++")
                 for key, name in SDK_NAMES.items()
             ]},
            {"key": "secondary", "label": "Secondary references",
             "columns": [
                 column("secondary", "CLI", "CLI · secondary references versus portable C++ (no verdict)"),
                 {**column("secondary", "n4a", "n4a · secondary references in their own language (no verdict)", "sdk"),
                  "backends": sdks},
             ]},
        ]
    groups.append({
        "key": "portable",
        "label": "Portable build",
        "backends": [] if sdk else [("cli", "CLI"), *((COLUMN_BACKENDS[route], SDK_NAMES[COLUMN_BACKENDS[route]])
                                                     for route in ("rust_linked", "python", "r", "js_wasm", "octave"))],
        "columns": [
            column(key, short, name)
            for key, short, name in COLUMNS
            if key not in PROFILE_GROUPS and not (sdk and key in {"primary", "secondary"})
        ],
    })
    for build, _, build_name in PROFILES:
        columns = [column(build, "C++", build_name, build=build)]
        for route, _, _ in BINDING_VALIDATION_ROUTES:
            key = f"{route}/{build}"
            if key in measured:
                short, name = names[route]
                columns.append(column(key, short, f"{name} · {PROFILE_GROUPS[build]}", build=build))
        groups.append({"key": build, "label": PROFILE_GROUPS[build], "columns": columns,
                       "backends": [(build, PROFILE_GROUPS[build])]})
    return groups


SECONDARY_EQUIVALENCE = {
    "within": "Within the equivalence budget",
    "outside": "Outside the equivalence budget",
    "not-scored": "Measured, not scored for equivalence",
}
SECONDARY_STATUS = {
    "equivalent": "Equivalent",
    "equivalent-on-domain": "Equivalent on a declared domain",
    "known-divergence": "Known divergence",
    "unqualified": "Unqualified",
}
PRIMARY_BASIS = {
    "authors-code": "Authors' implementation of the cited method",
    "established-package": "Established published implementation",
    "published-source": "Published source implementation",
    "composed-primitives": "Reviewed composition of published primitives",
    "analytic-witness": "Independent calculation from the definition",
}


def reference_place(rows):
    """Say where the references of the language runs were called. Older campaigns have no record."""
    places = Counter()
    seen = set()
    for row in rows:
        for run in (row["left"], row["right"]):
            key = row["fixture_sha256"], run["id"], run.get("reference_id")
            if row["mode"] != "sdk" or run["role"] != "reference" or key in seen:
                continue
            seen.add(key)
            places[run.get("executed_in")] += 1
    direct, pipeline = places["direct"], places["sdk"]
    if direct and pipeline:
        return (f"In the language runs, the published packages were called directly in {direct} "
                f"run{'s' if direct != 1 else ''} and inside a nirs4all pipeline in {pipeline}.")
    if direct:
        return "In the language runs, the published packages were called directly, as in your own script."
    if pipeline:
        return "In the language runs, the published packages ran inside a nirs4all pipeline, as n4m did."
    return None


def _self_run(run):
    return run.get("role") == "reference" and self_reference(run.get("reference_id"), str(run.get("implementation") or ""))


def timed(item, *keys):
    """A copy without its clocks unless the measurement marks them valid (``timing_valid``)."""
    if item.get("timing_valid") is True:
        return item
    return {**item, **{key: None for key in keys if key in item}}


def reference_summary(declared, canonical, versions, rows, cases):
    """The primary reference and every declared or measured secondary reference of one method."""
    primary = declared.get("primary")
    measured = defaultdict(lambda: {"comparisons": 0, "within": 0, "outside": 0, "contradicted": 0, "fixtures": set()})
    executed = {}
    for row in rows:
        if row["relation"] not in {reference_model.SECONDARY, reference_model.UNQUALIFIED}:
            continue
        run = row["left"]
        executed.setdefault(run["reference_id"], run)
        entry = measured[run["reference_id"]]
        entry["comparisons"] += 1
        entry["fixtures"].add(row["fixture"])
        if row.get("equivalence") in {"within", "outside"}:
            entry[row["equivalence"]] += 1
        entry["contradicted"] += row.get("consistency") == "contradicted"
    for case in cases:
        for run in case["runs"]:
            if run.get("reference_role") in {reference_model.SECONDARY, reference_model.UNQUALIFIED}:
                executed.setdefault(run["reference_id"], run)
    secondaries = []
    seen = set()
    for item in [*declared["secondaries"], *(
        {"id": key, "language": run["language"], "implementation": run["implementation"], "status": "unqualified",
         "evidence": "campaign", "draws": "deterministic"}
        for key, run in executed.items()
    )]:
        if item["id"] in seen or self_reference(item["id"], item["implementation"]):
            continue
        seen.add(item["id"])
        run = executed.get(item["id"])
        counts = measured.get(item["id"])
        secondaries.append({
            "id": item["id"],
            "role": run["reference_role"] if run else reference_model.SECONDARY,
            "display": reference_identity((item["language"], run["implementation"] if run else item["implementation"]),
                                          [run["version"]] if run and run.get("version") else ()),
            "status": item["status"],
            "status_label": SECONDARY_STATUS[item["status"]],
            "executed": run is not None,
            "evidence": item.get("evidence", "campaign"),
            "draws": item.get("draws", "deterministic"),
            **{
                key: item[key]
                for key in ("domain", "divergence", "note", "modes", "implementation_kind")
                if item.get(key)
            },
            **({"measured": {**counts, "fixtures": len(counts["fixtures"])}} if counts else {}),
        })
    return {
        "primary": {
            "id": primary["id"],
            "display": reference_identity(canonical, versions) if canonical else None,
            "basis": primary["basis"],
            "basis_label": PRIMARY_BASIS[primary["basis"]],
            "draws": primary["draws"],
            "implementation": primary["implementation"],
            **({"version": primary["version"]} if primary.get("version") else {}),
            **({"provenance": primary["provenance"]} if primary.get("provenance") else {}),
        } if primary else None,
        "no_reference": declared.get("no_reference"),
        "secondaries": secondaries,
    }


def reference_agreement(rows, pairs, references):
    """Mean differences between portable C++ and each reference, and between references, by mode."""
    names = {item["id"]: item["display"]["full"] for item in references["secondaries"]}
    if references["primary"] and references["primary"]["display"]:
        names[references["primary"]["id"]] = references["primary"]["display"]["full"]
    cells = defaultdict(lambda: {"deltas": [], "fixtures": set(), "within": 0, "outside": 0})
    nodes = defaultdict(dict)
    for row in (*rows, *pairs):
        if row["relation"] not in {reference_model.PRIMARY, reference_model.SECONDARY, reference_model.UNQUALIFIED, reference_model.PAIR}:
            continue
        operands = []
        for run in (row["left"], row["right"]):
            key = "native" if run["role"] == "native" else run["reference_id"]
            nodes[row["mode"]].setdefault(key, {
                "id": key, "role": run.get("reference_role", "native"),
                "name": ("n4m via SDK" if row["mode"] == "sdk" else "Portable C++") if key == "native" else names.get(
                    key, f'{run["language"]} · {run["implementation"]}'),
            })
            operands.append(key)
        cell = cells[row["mode"], *sorted(operands, key=lambda key: (key != "native", key)), row["metric"]]
        if row["delta"] is not None:
            cell["deltas"].append(row["delta"])
        cell["fixtures"].add(row["fixture"])
        state = row.get("equivalence") or reference_model.equivalence(row.get("validation"))
        if state in {"within", "outside"}:
            cell[state] += 1
    result = {}
    for mode, members in nodes.items():
        ordered = sorted(members.values(), key=lambda node: ({"native": 0, "primary": 1}.get(node["role"], 2), node["id"]))
        result[mode] = {
            "nodes": ordered,
            "cells": [
                {
                    "left": left, "right": right, "fixtures": len(cell["fixtures"]),
                    "metric": metric,
                    "mean_delta": mean(cell["deltas"]) if cell["deltas"] else None,
                    "mean_delta_display": _number(mean(cell["deltas"])) if cell["deltas"] else None,
                    "within": cell["within"], "outside": cell["outside"],
                }
                for (cell_mode, left, right, metric), cell in sorted(cells.items())
                if cell_mode == mode
            ],
        }
    for secondary in references["secondaries"]:
        if "modes" not in secondary:
            continue
        for mode, declaration_mode in (("cli", "cli"), ("sdk", "in-n4a")):
            section = result.setdefault(mode, {"nodes": [], "cells": []})
            reference = secondary["id"]
            if any({cell["left"], cell["right"]} == {"native", reference} for cell in section["cells"]):
                continue
            missing = (
                {"id": "native", "role": "native", "name": "Portable C++"},
                {"id": reference, "role": "secondary", "name": secondary["display"]["full"]},
            )
            for node in missing:
                if not any(member["id"] == node["id"] for member in section["nodes"]):
                    section["nodes"].append(node)
            section["cells"].append({
                "left": "native", "right": reference, "fixtures": 0,
                "availability": (
                    "unmeasured" if declaration_mode in secondary["modes"] else "not-applicable"
                ),
            })
    return result


def _milliseconds(value):
    return f"{_number(value)} ms"


def _measurement_line(row):
    """Summarize the comparison and its recorded timing."""
    implementation, anchor = (
        (row["right"], row["left"]) if row["relation"] == "primary" else (row["left"], row["right"])
    )
    delta = f"Δ {_number(row['delta'])}" if row["delta"] is not None else "Δ unavailable"
    clocks = tuple(timed(run, "elapsed_ms").get("elapsed_ms") for run in (implementation, anchor))
    timing = (
        f" · Recorded run clocks {_milliseconds(clocks[0])} and C++ {_milliseconds(clocks[1])}"
        if None not in clocks else ""
    )
    return f"{row['fixture']} · {row['metric']} {delta}{timing} · {row['verdict']}"


TOOLTIP_LINES = 14


def _matrix_cells(rows, cases):
    cells = defaultdict(list)
    for row in rows:
        column = _column(row)
        cells[
            row["mode"], "/".join(column) if isinstance(column, tuple) else column
        ].append(row)
    result = {}
    for key, records in cells.items():
        status = next(
            state
            for state in ("fail", reference_model.PENDING, "warning", "pass", "measured")
            if any(row["status"] == state for row in records)
        )
        checked = len({(row["fixture_sha256"], row["fixture"]) for row in records})
        description = [f"Measured on {checked} of {len(cases)} campaign fixtures."]
        ordered = sorted(records, key=lambda row: (row["status"] == "pass", row["fixture"], row["metric"]))
        description.extend(_measurement_line(row) for row in ordered[:TOOLTIP_LINES])
        if len(ordered) > TOOLTIP_LINES:
            description.append(f"{len(ordered) - TOOLTIP_LINES} more comparisons in the method details.")
        result.setdefault(key[0], {})[key[1]] = {
            "status": status,
            "description": "\n".join(description),
        }
    for mode in ("cli", "sdk"):
        pending = sum(mode in case.get("requalification_modes", ()) for case in cases)
        if pending:
            cells = result.setdefault(mode, {})
            primary = cells.get("primary", {})
            message = f"{pending} campaign fixture{'s' if pending != 1 else ''} await the declared primary reference."
            cells["primary"] = {
                "status": "fail" if primary.get("status") == "fail" else reference_model.PENDING,
                "description": "\n".join(filter(None, (primary.get("description"), message))),
            }
        descriptions = [
            f"{case['scenario']} · portable C++" + (
                f" {_milliseconds(run['elapsed_ms'])}" if run.get("timing_valid") is True else " run recorded"
            )
            for case in cases
            for run in case["runs"]
            if run["role"] == "native" and run["mode"] == mode
        ]
        if descriptions:
            result.setdefault(mode, {})["native"] = {
                "status": "executed",
                "description": "\n".join([NATIVE_CELL, *descriptions]),
            }
    return result


def _sdk_matrix(rows, hosts):
    """Per SDK, the in-n4a primary comparison and the n4a run against direct portable C++."""
    primary = defaultdict(set)
    for row in rows:
        if row["mode"] == "sdk" and row["relation"] == reference_model.PRIMARY:
            native = next(run for run in (row["left"], row["right"]) if run.get("role") == "native")
            primary[native["language"].lower()].add(row["status"])
    keys = {name: key for key, name in SDK_NAMES.items()}
    parity = defaultdict(Counter)
    for cell in hosts:
        parity[keys[cell["sdk"]]][cell["parity"]] += 1
    result = {}
    for sdk in SDK_NAMES:
        entry = {}
        if primary[sdk]:
            entry["primary"] = next(
                state for state in ("fail", reference_model.PENDING, "warning", "pass", "measured")
                if state in primary[sdk]
            )
        if parity[sdk]:
            passed, total = parity[sdk]["pass"], sum(parity[sdk].values())
            entry["runs"] = {
                "status": "pass" if passed == total else "fail" if parity[sdk]["fail"] else "warning",
                "passed": passed,
                "total": total,
            }
        result[sdk] = entry
    return result


def _coverage_gaps(rows, cases, original, method, pending=()):
    # The language-matched campaign audits direct identity once per
    # shipped host. Its full fixture matrices remain available for review.
    summaries = [case["method_coverage"] for case in cases if "method_coverage" in case]
    if summaries:
        [summary] = summaries
        for host in summary["missing_hosts"]:
            yield {"fixture": method, "profile": host, "reason": "No bit-identical native fixture."}
        for reference in summary["unmeasured"]:
            yield {"fixture": method, "profile": reference, "reason": "No eligible reference comparison."}
        for reason in summary["required_gaps"]:
            yield {"fixture": method, "profile": "CLI", "reason": reason}
        return
    native_variants = {
        profile for profile, _, _ in PROFILES if method not in ANALYSIS_ONLY
    }
    bindings = {route for route, _, _ in BINDING_VALIDATION_ROUTES}
    required = (
        native_variants
        | bindings
        | {
            (route, profile)
            for route in bindings - {"js_wasm"}
            for profile in native_variants
        }
    )
    if not original:
        required.add("primary")
    coverage = defaultdict(set)
    for row in rows:
        if row["relation"] not in reference_model.VERDICT_RELATIONS:
            continue
        key = row["fixture"], row["fixture_sha256"], row["mode"]
        coverage[key].add(_column(row))
    names = {key: short for key, short, _ in COLUMNS}
    for case in cases:
        for mode, label in (("cli", "CLI"), ("sdk", "n4a")):
            if mode in pending:
                continue
            if mode == "cli" and case.get("archived_parameter_contract"):
                continue
            matrix = case.get("host_matrix") if mode == "cli" else None
            if matrix is not None:
                if matrix["schema"] != MATRIX_SCHEMA:
                    raise ValueError(f"{case['scenario']}: unsupported host matrix schema")
                if matrix["missing"]:
                    yield {
                        "fixture": case["scenario"], "profile": label,
                        "reason": "Awaiting comparison for " + ", ".join(matrix["missing"]) + ".",
                    }
                continue
            missing = required - coverage[case["scenario"], case["fixture_sha256"], mode]
            if missing:
                profiles = [
                    f"{names[key[0]]} {names[key[1]]}"
                    if isinstance(key, tuple) else names[key]
                    for key in missing
                ]
                yield {
                    "fixture": case["scenario"], "profile": label,
                    "reason": "Awaiting comparison for " + ", ".join(sorted(profiles)) + ".",
                }


def build_catalog(docs, methods, timing_reviews, *, sdk_pending=False, browse_archive=False, cohort=None, campaign=None, register=None):
    from catalog_loader import load_methods
    from validation_panels import reference_results

    campaign = campaign or case_file(docs)
    timings = {} if cohort else _load_sdk_timings(docs, campaign)
    operator_timings = {} if cohort else _load_operator_timings(docs, campaign)
    augmentation_timings = {} if cohort else _load_augmentation_sdk_timings(docs, campaign)
    cli_timings = {} if cohort else _load_cli_timings(docs, campaign)
    reviewed, reviewed_cli, reviewed_sdk, review_gaps = set(), {}, {}, {}
    if timing_reviews:
        reviewed, reviewed_cli, reviewed_sdk, review_gaps = verify_reviews(
            timing_reviews, campaign.read_bytes(), (docs / "benchmarks" / SDK_TIMINGS).read_bytes(),
        )
    groups = defaultdict(list)
    scopes, pending, sealed_methods = _load_campaign(campaign, browse_archive=browse_archive, register=register)
    # The archived comparison site defaults to a pending SDK. An explicit
    # language-matched campaign supplies its own per-arm receipts.
    matched_sdk = any(case.get("sdk") for case in scopes)
    if sdk_pending and not matched_sdk:
        pending = {**pending, "sdk": "SDK update"}
    for case in scopes:
        groups[case["method"]].append(case)
    settings_path = docs / "benchmarks" / FIXTURE_SETTINGS
    all_settings = (
        json.loads(gzip.decompress(settings_path.read_bytes()))
        if settings_path.is_file()
        else {}
    )
    labels_path = docs / "benchmarks" / FIXTURE_LABELS
    all_labels = (
        json.loads(gzip.decompress(labels_path.read_bytes())).get("methods", {})
        if labels_path.is_file()
        else {}
    )
    declarations = {method["method_id"]: method for method in load_methods()}
    catalog, details = [], {}
    for method in methods:
        identifier = method["id"]
        declaration = declarations[identifier]
        cases = groups[identifier]
        if cohort:
            # Newly catalogued methods have no comparator or host observations.
            observations = cohort[identifier] if cases else {"hosts": [], "comparators": []}
        cli_runs = [run for case in cases for run in case["runs"] if run["mode"] == "cli"]
        counts = Counter(
            _reference(run, identifier)
            for run in cli_runs if run.get("reference_role") == reference_model.PRIMARY
        )
        if browse_archive:
            counts = Counter(
                _reference(run, identifier)
                for run in cli_runs if run.get("recorded_reference_role") == "reference"
            ) or counts
        canonical = (
            REFERENCE_CHOICES.get(identifier)
            if len(counts) > 1
            else next(iter(counts), None)
        )
        rows, unpaired, pairs = [], [], []
        for case in cases:
            # The nirs4all SDK is not a reference of its own methods; its runs are not shown.
            # Clocks are published only when the measurement marks them valid.
            runs = {run["id"]: run for run in case["runs"] if not _self_run(run)}
            compared = {
                edge[operand]
                for edge in case["comparisons"]
                for operand in ("left", "right")
            }
            unpaired.extend(
                {
                    **run,
                    "fixture": case["scenario"],
                    "fixture_sha256": case["fixture_sha256"],
                    "hardware": case["host"]["cpu_model"],
                }
                for run in runs.values()
                if run["id"] not in compared
            )
            for edge in case["comparisons"]:
                if edge["mode"] in pending or not {edge["left"], edge["right"]} <= runs.keys():
                    continue
                left, right = (runs[edge[key]] for key in ("left", "right"))
                row = {
                    **edge,
                    "left": left,
                    "right": right,
                    "fixture": case["scenario"],
                    "fixture_sha256": case["fixture_sha256"],
                    "hardware": case["host"]["cpu_model"],
                }
                if edge["relation"] == reference_model.PAIR:
                    pairs.append(row)
                    continue
                if edge.get("validation", {}).get("rule") == "output-contract":
                    row["verdict"] = STATUS["fail"]
                elif edge["status"] == reference_model.PENDING:
                    row["verdict"] = STATUS[reference_model.PENDING]
                    row["reason"] = "Awaiting a comparison with the declared primary reference."
                elif edge["relation"] in {reference_model.SECONDARY, reference_model.UNQUALIFIED}:
                    row["recorded_status"], row["status"] = row["status"], "measured"
                    row["verdict"] = SECONDARY_EQUIVALENCE[edge.get("equivalence", "not-scored")]
                else:
                    row["verdict"] = STATUS[row["status"]]
                if row["status"] == "warning" and row.get("reason") in WARNING_EXPLANATIONS:
                    row["explanation"] = WARNING_EXPLANATIONS[row["reason"]]
                rows.append(row)
        score_rows = [row for row in rows if row["relation"] == reference_model.PRIMARY]
        matched_review = identifier.partition(".")[0] in reviewed
        declared = sealed_methods[identifier] if register is not None and cases else reference_model.declaration(identifier)
        headline = None
        if cohort:
            # One declared identity per card, even for multiple primary profiles.
            # A secondary-only comparison is descriptive and never decides the verdict.
            comparators = [ref for ref in observations["comparators"] if not self_reference(ref["reference_id"])]
            candidates = [ref for ref in comparators if ref["cli_scored"] and ref["sdk_scored"]]
            primary_id = (declared["primary"] or {}).get("id")
            headline = next((ref for ref in candidates if ref["reference_id"] == primary_id),
                            candidates[0] if candidates else None)
            cli_pairs, sdk_pairs = {}, []
            score_rows = []
            canonical = None
            if headline:
                for row in rows:
                    if row["relation"] != headline["role"]:
                        continue
                    if row["relation"] == reference_model.SECONDARY:
                        row = {**row, "right": row["left"], "left": row["right"], "status": row["recorded_status"]}
                    if row["right"].get("reference_id") == headline["reference_id"]:
                        score_rows.append(row)
                canonical = _reference(score_rows[0]["right"], identifier)
        elif browse_archive and canonical:
            # Use the archived operand for the headline measurement. Its current
            # classification stays on the detailed row and never supplies a verdict.
            archived_rows = [
                {**row, "left": row["right"], "right": row["left"], "relation": reference_model.PRIMARY,
                 "status": row.get("recorded_status", row["status"])}
                for row in rows if row["relation"] in {reference_model.SECONDARY, reference_model.UNQUALIFIED}
                and row["left"].get("recorded_reference_role") == "reference"
            ]
            timing_rows = score_rows + archived_rows
            score_rows = [row for row in timing_rows if _reference(row["right"], identifier) == canonical]
            absolute_reference = ABSOLUTE_QUALIFICATION_REFERENCES.get(identifier)
            if absolute_reference and canonical[1] == absolute_reference[0]:
                sdk_pairs, cli_pairs = [], {}
            else:
                sdk_pairs = _sdk_timing_pairs(identifier, cases, canonical, timings, operator_timings, augmentation_timings)
                cli_pairs = _cli_timing_pairs(identifier, timing_rows, cli_timings, cases=cases)
                selected_pairs = {
                    (row["fixture"], row["fixture_sha256"], row["left"]["id"], row["right"]["id"])
                    for row in score_rows if row["mode"] == "cli"
                }
                cli_pairs = {key: pair for key, pair in cli_pairs.items() if key in selected_pairs}
        elif matched_review:
            sdk_pairs = _reviewed_sdk_pairs(identifier, cases, canonical, reviewed_sdk)
            cli_pairs = _cli_timing_pairs(identifier, rows, reviewed_cli, reviewed=True, cases=cases)
        elif identifier.startswith("augmentation."):
            sdk_pairs = _sdk_timing_pairs(identifier, cases, canonical, timings, operator_timings, augmentation_timings)
            cli_pairs = _cli_timing_pairs(identifier, rows, cli_timings, cases=cases)
        else:
            sdk_pairs, cli_pairs = [], {}
        if "sdk" in pending:
            sdk_pairs = []
        # Only clocks the measurement marks valid are published; the others show as "—".
        sdk_pairs = [pair for pair in sdk_pairs if pair.get("timing_valid") is True]
        cli_pairs = {key: pair for key, pair in cli_pairs.items() if pair.get("timing_valid") is True}
        headline_clocks = sdk_pairs
        cli_clocks = cli_pairs.values()
        if cohort:
            headline_clocks = [pair for pair in sdk_pairs if headline and pair["reference_id"] == headline["reference_id"]]
            selected = {
                (r["fixture"], r["fixture_sha256"], r["left"]["id"], r["right"]["id"])
                for r in score_rows if r["mode"] == "cli"
            }
            cli_clocks = [pair for key, pair in cli_pairs.items() if key in selected]
        cli_ratios = [pair["ratio"] for pair in cli_clocks if not pair.get("reference_limit")]
        modes = {
            mode: _stats(
                [
                    row
                    for row in score_rows
                    if row["mode"] == mode
                ],
                identifier,
                [pair["ratio"] for pair in headline_clocks if pair["ratio"] is not None] if mode == "sdk" else cli_ratios,
                [pair["operator"] for pair in headline_clocks if "operator" in pair] if mode == "sdk" else (),
                matched=bool(cohort),
            )
            for mode in ("cli", "sdk")
        }
        timing_references = {pair["reference_route"] for pair in cli_pairs.values() if pair.get("reference_route")}
        if timing_references:
            modes["cli"]["timing_reference"] = " / ".join(sorted(timing_references))
        if any(pair.get("reference_limit") for pair in cli_pairs.values()):
            modes["cli"]["reference_calls_only"] = len(cli_pairs) - len(cli_ratios)
        if sdk_reference_only := sum(bool(pair.get("reference_limit")) for pair in sdk_pairs):
            modes["sdk"]["reference_calls_only"] = sdk_reference_only
        qualification = declaration.get("parity", {}).get("qualification", {})
        original = declared["primary"] is None and (
            qualification.get("category") == "original" or declared.get("no_reference") is not None
        )
        original_reason = (qualification.get("reason") or declared.get("no_reference")) if original else None
        gaps = [
            {"fixture": case["scenario"], **gap}
            for case in cases
            for gap in case["gaps"]
        ]
        matrix_gaps = list(_coverage_gaps(rows, cases, original, identifier, pending))
        gaps.extend(matrix_gaps)
        optional_backend = ANALYSIS_ONLY.get(identifier)
        planned = any(case.get("host_matrix") is not None for case in cases)
        if planned:
            coverage_gaps = matrix_gaps + [gap for gap in gaps if gap.get("required")]
        else:
            coverage_gaps = [
                gap for gap in gaps if not optional_backend or optional_backend not in gap["reason"]
            ]
        # Only the primary reference, the bindings and the builds decide the verdict.
        verdict_rows = [row for row in rows if row["relation"] in reference_model.VERDICT_RELATIONS]
        requalification = any(set(case.get("requalification_modes", ())) - pending.keys() for case in cases)
        if cohort and cases:
            declared_primary = declared["primary"]
            status = cohort[identifier]["verdict"]["status"]
            evidence = cohort[identifier]["verdict"]["evidence"]
        else:
            status, evidence = method_verdict.method_status(
                verdict_rows,
                has_primary=bool(
                    declared_primary := declared["primary"]
                ),
                realistic={
                    case["fixture_sha256"]
                    for case in cases
                    if case.get("fixture_domain") == fixture_domain.NIRS
                },
                probes=reference_model.probe_fixtures(identifier),
                complete=bool(cases) and not coverage_gaps,
            )
            if requalification and status != "fail":
                status = reference_model.PENDING
        for mode, reason in pending.items():
            modes[mode] = {**modes[mode], "pending": PENDING_LABEL.format(reason=reason)}
        versions = sorted({
            row["right"]["version"] for row in score_rows if row["right"].get("version")
        })
        card = {
            **method,
            "signature": signature(declaration),
            "identity": identity(declaration),
            "reference_display": reference_identity(canonical, versions),
            "family_label": FAMILY_LABELS.get(
                method["family"], method["family"].replace("_", " ").capitalize()
            ),
            "fixtures": len(cases),
            **({"headline": headline, "sdk_name": SDK_NAMES[headline["sdk"]] if headline else None,
                "cli_only": [r["reference_id"] for r in comparators if r["sdk"] == "cli-only"],
                "sdk_parity": Counter(cell["parity"] for cell in observations["hosts"]),
                "sdk_hosts": len({cell["sdk"] for cell in observations["hosts"]}),
                "sdk_matrix": _sdk_matrix(rows, observations["hosts"])} if cohort else {}),
            "timing_review": (
                "matched" if cohort else "sampled" if matched_review or identifier.startswith("augmentation.") else "historical"
            ),
            "notes": list(dict.fromkeys(
                row.get("explanation", row["reason"])
                for row in verdict_rows if row["status"] in {"warning", "fail"} and row.get("reason")
            )),
            "study": None,
            "reference": canonical,
            **({"archived_reference": True} if browse_archive and canonical else {}),
            "status": status,
            "evidence": evidence if declared_primary else None,
            "original": original,
            "original_reason": original_reason,
            "scores": modes,
            "references": reference_summary(declared, canonical, versions, rows, cases),
            "reference_place": reference_place(rows),
            "pending": {mode: PENDING_LABEL.format(reason=reason) for mode, reason in pending.items()},
            "matrix": _matrix_cells(rows, cases),
            "details": "method-results.html?" + urlencode({"method": identifier}),
        }
        if status == "warning" and (study := VALIDATION_STUDIES.get(identifier)):
            card["study"] = {"label": study[0], "url": f"parity/{study[1]}.html"}
        elif (section := DIVERGENCE_SECTIONS.get(identifier)) and (
            status == "fail"
        ):
            card["study"] = {
                "label": "Kernel PLS rounding study" if identifier == "models.pls.kernel" else "Divergence analysis",
                "url": f"parity/campaign_divergences.html#{section}",
            }
        if status in {"warning", "fail", "gap"}:
            card["verdict_summary"] = (status == "warning" and VERDICT_SUMMARIES.get(identifier)) or (
                "Some fixture comparisons are missing. See the run details for their scope."
                if coverage_gaps and not card["notes"]
                else "A recorded comparison has a numerical discrepancy. Open the run details to see the affected outputs."
            )
        elif status == method_verdict.INSUFFICIENT:
            card["verdict_summary"] = (
                f"{evidence['scored_fixtures']} scored clean primary fixtures, "
                f"{evidence['realistic_fixtures']} realistic NIRS; a pass needs "
                f"{method_verdict.MIN_FIXTURES}, including {method_verdict.MIN_REALISTIC} realistic."
            )
        discrepancy_ids = sorted({
            entry for row in rows for entry in row.get("reference_discrepancy_ids", ())
        })
        if cohort and status == "warning":
            card["verdict_summary"] = (
                "The optimizer stopped within a documented bound. See the independent score checks and raw differences."
            )
            card["study"] = {"label": "Optimizer evidence", "url": f"divergence-register.html#{identifier}"}
        if discrepancy_ids:
            card["reference_discrepancy_ids"] = discrepancy_ids
            if status == method_verdict.PASS_DOCUMENTED:
                count = evidence["documented_fixtures"]
                card["verdict_summary"] = (
                    f"Pass. The reference differs on {count} fixture{'s' if count != 1 else ''} "
                    "for a documented reason that an independent check confirms."
                )
        catalog.append(card)
        if not cohort and len(counts) > 1 and canonical is None:
            gaps.append(
                {
                    "reason": "A single reference callable has not yet been selected for this method."
                }
            )
        if cases and not counts and not original:
            gaps.append(
                {
                    "reason": "No independent reference was executed in both modes for this method."
                }
            )
        labels = {}
        for run in (
            *(operand for row in (*rows, *pairs) for operand in (row["left"], row["right"])),
            *unpaired,
        ):
            if run["role"] in {"reference", "control"}:
                key = f'{run["language"]}\u0000{run["implementation"]}'
                if key not in labels:
                    secondary = next((item for item in declared["secondaries"] if reference_model.matches(run, item)), None)
                    recorded = _reference(run, identifier) if run.get("reference_role") == "primary" else (
                        run["language"], secondary["implementation"] if secondary else run["implementation"],
                    )
                    labels[key] = reference_identity(recorded)
        fixture_settings = {}
        for case in cases:
            name = case["scenario"]
            saved = all_settings.get(identifier, {}).get(name, {})
            if saved.get("fixture_sha256") != case["fixture_sha256"]:
                continue
            native = saved.get("native")
            reference = saved.get("reference", {})
            measured_references = {
                run["implementation"]
                for run in case["runs"]
                if run.get("reference_role") == "primary" and _reference(run, identifier) == canonical
            }
            parameters = [
                {"implementation": name, "parameters": reference[name]}
                for name in sorted(measured_references & reference.keys())
            ]
            if native or parameters:
                fixture_settings[name] = {"native": native, "references": parameters}
        details[identifier] = {
            "method": card,
            **({
                **observations,
                "hosts": [timed(host, "cli_ns", "n4a_ns") for host in observations["hosts"]],
                "comparators": comparators,
                "reference_pairs": pairs,
            } if cohort else {}),
            # Run clocks are published only when the measurement marks them valid.
            "rows": [{**row, "left": timed(row["left"], "elapsed_ms"), "right": timed(row["right"], "elapsed_ms")}
                     for row in rows],
            "unpaired": [timed(run, "elapsed_ms") for run in unpaired if run["mode"] not in pending],
            "reference_agreement": reference_agreement(rows, pairs, card["references"]),
            "reference_results": reference_results(rows, pairs),
            **(
                {"sdk_reference_results": reference_results(rows, pairs, mode="sdk")}
                if matched_sdk and "sdk" not in pending else {}
            ),
            "pending_modes": card["pending"],
            "gaps": gaps,
            "timing_gaps": [
                {"fixture": record["fixture"], "profile": "n4a timing", "reason": record["reason"]}
                for key, record in augmentation_timings.items() if key[0] == identifier and "reason" in record
            ] + [
                {"fixture": record["fixture"], "profile": "CLI timing" if record["mode"] == "cli" else "n4a timing",
                 "reason": record["reason"]}
                for record in review_gaps.get(identifier, ())
            ],
            "host_matrix": [
                {"fixture": case["scenario"], **case["host_matrix"]}
                for case in cases if "host_matrix" in case
            ],
            "sdk_timing_pairs": sdk_pairs,
            "cli_timing_pairs": list(cli_pairs.values()),
            "fixture_settings": fixture_settings,
            # Display names and descriptions, keyed by the exact fixture identifier and checked by digest.
            "fixture_labels": {
                case["scenario"]: all_labels[identifier][case["scenario"]]
                for case in cases
                if all_labels.get(identifier, {}).get(case["scenario"], {}).get("sha256") == case["fixture_sha256"]
            },
            # Display names for independent implementations; the rows keep the recorded identities.
            "labels": labels,
        }
    families = ordered_families({card["family"] for card in catalog})
    accents = {name: FAMILY_ACCENTS[index % len(FAMILY_ACCENTS)] for index, name in enumerate(families)}
    for card in catalog:
        card["accent"] = accents[card["family"]]
    order = {family: position for position, family in enumerate(families)}
    catalog.sort(key=lambda card: (order[card["family"]], card["name"].casefold(), card["id"]))
    return catalog, details


def present_verdicts(cards):
    """Publish three verdicts: a pass explained by a documented reference difference shows as a pass."""
    for card in cards:
        if card["status"] == method_verdict.PASS_DOCUMENTED:
            card["status"] = "pass"
            card["documented_difference"] = True


def publish_details(out, details, *, directory_name="anchored-campaign"):
    directory = out / directory_name
    directory.mkdir(exist_ok=True)
    for method, data in details.items():
        (directory / f"{method}.json").write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )


STATUS_BADGES = {
    "deviates": ("✓", "Pass · reference variant"),
    "faulty": ("⚑", "Pass · faulty reference"),
    "original": ("○", "Original"),
    "pass": ("✓", "Pass"),
    method_verdict.INSUFFICIENT: ("–", "Insufficient evidence"),
    "warning": ("!", "Warning"),
    "fail": ("×", "Fail"),
    "gap": ("–", "Coverage gap"),
    reference_model.PENDING: ("", "Pending requalification"),
}
HOURGLASS = (
    '<svg class="n4c-hourglass" width="12" height="12" viewBox="0 0 16 16" fill="none" '
    'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M3.5 1.5h9M3.5 14.5h9M4.5 1.5c0 3.5 3.5 4.5 3.5 6.5S4.5 11 4.5 14.5M11.5 1.5c0 3.5-3.5 4.5-3.5 6.5'
    's3.5 3 3.5 6.5"/></svg>'
)


def time_display(score, mode):
    """One compact time ratio per mode, or "—" when no validated clock exists."""
    value = (score.get("operator_speed_display") if mode == "sdk" else None) or score.get("speed_display")
    return value or "—"


def campaign_summary(card, prefix="../"):
    """Folded campaign summary for a scientific page, with the catalog's delta and time rhythm."""
    from html import escape

    mark, label = STATUS_BADGES[card["status"]]
    reference = card.get("reference_display")
    if reference:
        icon = (
            f'<img class="n4c-doc-lang" src="{prefix}_static/comparison-ui/method-languages/{reference["icon"]}.svg" '
            f'alt="{escape(reference["language"])}" width="14" height="14">'
            if reference.get("icon") else f'<span>{escape(reference["language"])}</span> '
        )
        name = " · ".join(filter(None, (reference.get("library"), reference.get("callable") or reference.get("description"))))
        against = f'<span class="n4c-doc-ref" title="Primary reference: {escape(reference["full"])}">versus {icon}<code>{escape(name)}</code></span>'
    elif card["original"]:
        against = '<span class="n4c-doc-ref">Original n4m method without a published reference</span>'
    else:
        against = '<span class="n4c-doc-ref">Primary reference pending</span>'
    modes = []
    for key, mode in (("cli", "CLI"), ("sdk", "n4a")):
        score = card["scores"][key]
        if not reference:
            break
        if score.get("pending"):
            modes.append(
                f'<tr><th scope="row">{mode}</th><td class="n4c-doc-delta" colspan="2">'
                f'<span class="n4c-pending">{escape(score["pending"])}</span><small>No verdict for this mode</small></td></tr>'
            )
            continue
        delta = f'<b>{escape(score["delta_display"])}</b>' if score["delta_display"] is not None else "<b>—</b>"
        note = (
            f'{escape(score["metric"])} · {score["count"]} fixture{"s" if score["count"] != 1 else ""}'
            if score["delta_display"] is not None
            else "No common metric for a mean delta" if score["count"] else "No reference comparison"
        )
        modes.append(
            f'<tr><th scope="row">{mode}</th><td class="n4c-doc-delta">{delta}<small>{note}</small></td>'
            f'<td class="n4c-doc-delta"><span class="n4c-doc-time">{HOURGLASS} {escape(time_display(score, key))}</span></td></tr>'
        )
    if reference:
        meaning = (
            "Portable n4m C++ and n4m inside an SDK pipeline are validated against the primary reference, which alone gives "
            "the verdict. Bindings and build variants are validated against portable C++. Secondary references are "
            "measured against portable C++ and against each other and never change the verdict. "
            "Δ is the arithmetic mean difference between portable n4m C++ and the primary reference, separately for "
            "CLI and n4a. The time ratio divides the reference time by the n4m time; above 1×, n4m took less time. "
            "Timings are shown only once they are validated."
        )
        if place := card.get("reference_place"):
            meaning += f" {place}"
    else:
        meaning = escape(card.get("original_reason") or "No published reference comparison is recorded.")
    secondaries = (card.get("references") or {}).get("secondaries", ())
    secondary_html = ""
    if secondaries:
        items = "".join(
            f'<li><code>{escape(" · ".join(filter(None, (item["display"].get("library"), item["display"].get("callable") or item["display"].get("description")))) or item["display"]["full"])}</code> '
            f'<span class="n4c-ref-status is-{escape(item["status"])}">{escape(item["status_label"])}</span>'
            + (f' <small>{escape(item.get("domain") or item.get("divergence") or "")}</small>' if item.get("domain") or item.get("divergence") else "")
            + ("" if item["executed"] else " <small>Not executed in this campaign</small>")
            + "</li>"
            for item in secondaries
        )
        secondary_html = (
            '<p class="n4c-doc-meaning">Secondary references, measured without a verdict:</p>'
            f'<ul class="n4c-doc-secondaries">{items}</ul>'
        )
    details = escape(prefix + card["details"], quote=True)
    matrix = escape(f"{prefix}validation.html#{card['id']}", quote=True)
    notes = "".join(f"<li>{escape(note)}</li>" for note in card.get("notes", ()))
    if card.get("documented_difference"):
        notes += (
            f'<li>{escape(card.get("verdict_summary", ""))} '
            f'<a href="{escape(prefix, quote=True)}divergence-register.html#{escape(card["id"], quote=True)}">Reference problems</a></li>'
        )
    if study := card.get("study"):
        notes += f'<li><a href="{escape(prefix + study["url"], quote=True)}">{escape(study["label"])}</a></li>'
    return (
        f'<details class="n4c-doc-campaign" data-status="{card["status"]}">'
        f'<summary><span class="n4c-doc-title">Reference campaign</span> '
        f'<span class="n4c-doc-badge is-{card["status"]}"><span aria-hidden="true">{mark}</span> '
        f'{label}</span> '
        f'{against}</summary><div class="n4c-doc-body">'
        + (
            '<table class="n4c-doc-modes" aria-label="Reference comparison summary"><thead><tr>'
            '<th scope="col">Mode</th><th scope="col">Mean delta</th><th scope="col">Time ratio</th>'
            f'</tr></thead><tbody>{"".join(modes)}</tbody></table>' if modes else ""
        )
        + f'<p class="n4c-doc-meaning">{meaning}</p>{secondary_html}'
        + (f'<ul class="n4c-doc-notes">{notes}</ul>' if notes else "")
        + f'<p><a href="{details}">Run details</a> · <a href="{matrix}">Matrix row</a></p></div></details>'
    )


def ordered_families(families: set[str]) -> list[str]:
    """Keep archived categories after the current families."""
    return [key for key in FAMILY_LABELS if key in families] + sorted(families - FAMILY_LABELS.keys())


def catalog_families(catalog):
    """Family sections in catalog order, with their recorded verdict counts."""
    families = {}
    for card in catalog:
        family = families.setdefault(card["family"], {
            "key": card["family"], "label": card["family_label"], "accent": card["accent"],
            "methods": [], "counts": Counter(),
        })
        family["methods"].append(card)
        family["counts"][card["status"]] += 1
    return list(families.values())
