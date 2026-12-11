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

from benchmarks.cross_binding.pair_reference_sdk_timings import (
    SCHEMA as SDK_TIMING_SCHEMA,
)
from benchmarks.cross_binding.report_anchored_campaign import VERSION

VALIDATION_STUDIES = {
    "preprocessing.baselines.airpls": ("AirPLS precision study", "airpls_stopping"),
    "preprocessing.baselines.beads": ("BEADS solver study", "beads_solver_sensitivity"),
}
FAILURE_SECTIONS = {
    "aom_pop.linear_ridge_stack": "aom-linear-ridge-stack",
    "models.pls.kernel": "kernel-pls",
    "models.heads.pls_glm": "pls-glm",
    "utilities.q_residuals": "q-residuals",
    "models.specialized.gpr_pls": "gpr-pls",
    "models.multiblock.on_pls": "onpls",
    "models.ensembles.moment_stack": "momentstack",
}
VERDICT_SUMMARIES = {
    "aom_pop.linear_ridge_stack": (
        "Some predictions for samples held out of calibration folds exceeded the parity tolerance. "
        "The Python and C++ stacks used different ridge fitting and prediction paths."
    ),
    "models.pls.kernel": (
        "On a wide dataset, the sigmoid kernel values were close to saturation. Rounding then "
        "affected the centered kernel and moved some predictions outside the parity tolerance."
    ),
    "models.heads.pls_glm": (
        "On two count datasets, some calibration predictions differed because the Poisson fits "
        "stopped at different iterations. The held-out predictions passed the parity check."
    ),
    "utilities.q_residuals": (
        "The archived n4m build used an approximate normal quantile that shifted the upper "
        "Q-residual limit used to flag spectra. The updated calculation passes the affected fixtures."
    ),
    "models.specialized.gpr_pls": (
        "The reference added a small extra noise term to its Gaussian process on the PLS scores. "
        "That shifted some held-out predictions outside the parity tolerance."
    ),
    "models.multiblock.on_pls": (
        "The Python reference stopped its iterations earlier, leaving a small difference in the "
        "reconstruction of the first calibration block."
    ),
    "models.ensembles.moment_stack": (
        "The Python and C++ stacks combined their base predictions through different ridge fitting "
        "paths. Some out-of-fold predictions exceeded the parity tolerance."
    ),
    "preprocessing.baselines.airpls": (
        "In pybaselines, rounding moved two residuals just below zero. The reference ran an extra "
        "iteration and produced a slightly different baseline. n4m agreed with the high-precision check."
    ),
    "preprocessing.baselines.beads": (
        "On uniform spectra, the authors’ MATLAB code run in GNU Octave amplified rounding during "
        "baseline estimation. n4m agreed with the high-precision check."
    ),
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
SDK_TIMINGS = "reference-sdk-timings.json.gz"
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
}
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
FAMILY_LABELS = {
    "aom_pop": "AOM and POP",
    "augmentation": "Augmentation",
    "diagnostics": "Diagnostics",
    "filters": "Filters",
    "models": "Models",
    "preprocessing": "Preprocessing",
    "selection": "Variable selection",
    "splitters": "Splitters",
    "utilities": "Utilities",
}
# The shared nirs4all-ui category accent rotation.
FAMILY_ACCENTS = (
    "#0d9488", "#0891b2", "#4f46e5", "#d97706", "#10b981", "#0f766e", "#06b6d4", "#4338ca",
)
COLUMNS = [
    ("reference", "Ref", "Portable C++ versus external reference"),
    ("native", "C++", "Portable C++ execution"),
    *BINDING_VALIDATION_ROUTES,
    *PROFILES,
    ("third_party", "Third", "Other packages versus C++"),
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
    "diagnostics.model_selection": "mean_rmse",
    "diagnostics.pca_monitor": "monitored_q",
    "diagnostics.pca_reference_qc": "q",
    "diagnostics.permanova": "pseudo_f",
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
    "utilities.finite_column_quantiles": "quantiles",
    "utilities.hotelling_t2": "hotelling_t2",
    "utilities.moments": "cxx",
    "utilities.q_residuals": "q_residuals",
    "utilities.ragged_summary": "summary_features",
    "utilities.signal_type_detector": "confidence",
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
    if run["role"] == "reference":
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
        if method == "selection.variable_select" and language == "R" and implementation in {
            "pls::simpls.fit (_PlsCoefRankReference)",
            "pls::simpls.fit (_SelectivityRatioPlsReference)",
            "pls::kernelpls.fit (_VipKernelRankReference)",
        }:
            return "R · pls", "select_features(X, Y) · coefficient, SR or VIP"
    return ("Python" if language == "python" else language), implementation


def _stats(records, identifier, paired, operators=()):
    deltas_by_metric = defaultdict(list)
    for row in records:
        if row["delta"] is not None:
            deltas_by_metric[row["metric"]].append(row["delta"])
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
    delta = mean(deltas_by_metric[metric]) if metric else None
    speed = geometric_mean(paired) if paired else None
    operator_speed = (
        geometric_mean(split["ratio"] for split in operators)
        if paired and len(operators) == len(paired) else None
    )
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
        "delta_samples": len(deltas_by_metric[metric]) if metric else 0,
        "delta_output": headline.replace("_", " ") if headline and metric and metric.split(" · ", 1)[0] == headline else None,
        "delta_by_metric": [
            {"metric": name, "delta": _number(mean(values)), "samples": len(values)}
            for name, values in sorted(deltas_by_metric.items())
        ] if len(deltas_by_metric) > 1 else [],
        "speed_display": multiplier(speed) if speed is not None else None,
        "speed_ratio": speed,
        "timed": len(paired),
        # Only when every timed pair was decomposed, so both ratios cover the same fixtures.
        **({
            "operator_speed_display": multiplier(operator_speed),
            "operator_speed_ratio": operator_speed,
        } if operator_speed is not None else {}),
        "worst_budget": _number(worst_budget) if worst_budget is not None else None,
    }


def _load_cases(path):
    if not path.is_file():
        return []
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    data = json.loads(raw)
    if data["schema"] != VERSION:
        raise ValueError(f"Unsupported measurement schema in {path}")
    return data["scopes"]


def case_file(docs):
    configured = os.environ.get("N4M_ANCHORED_CAMPAIGN")
    return Path(configured) if configured else docs / "benchmarks" / PUBLIC_DATA


def _comparison_identity(row):
    return tuple(row[key] for key in ("mode", "left", "right", "metric"))


def _load_candidate_replay(docs, campaign, groups):
    """Project the attested candidate results onto the archived failures they reran."""
    path = docs / CANDIDATE_REPLAY
    if not path.is_file() or not campaign.is_file():
        return {}, {}
    receipt = json.loads(path.read_bytes())
    if receipt["schema"] != "nirs4all-methods.campaign-failure-replay.v1":
        raise ValueError(f"Unsupported candidate replay schema in {path}")
    if receipt["campaign_sha256"] != hashlib.sha256(campaign.read_bytes()).hexdigest():
        if os.environ.get("N4M_ANCHORED_CAMPAIGN"):
            return {}, {}
        raise ValueError(f"The candidate replay in {path} names a different reference campaign")
    archived = {
        (method, case["scenario"], case["fixture_sha256"], *_comparison_identity(row)):
        row["validation"]["score"]
        for method, cases in groups.items()
        for case in cases
        for row in case["comparisons"]
        if row["status"] == "fail"
    }
    results = {}
    counts = defaultdict(Counter)
    for scope in receipt["scopes"]:
        method = scope["method"]
        key = method, scope["scenario"], scope["fixture_sha256"]
        for row in scope["comparisons"]:
            identity = (*key, *_comparison_identity(row))
            if (
                identity in results
                or identity not in archived
                or row["archived"]["status"] != "fail"
                or row["archived"]["score"] != archived[identity]
            ):
                raise ValueError(f"Unmatched candidate replay comparison {identity}")
            result = row["candidate"]
            status = result["status"]
            if status not in {"pass", "fail", "not executed"}:
                raise ValueError(f"Unsupported candidate replay verdict {status}")
            results[identity] = result
            counts[method][status] += 1
    for identity in archived.keys() - results.keys():
        method = identity[0]
        if method in counts:
            results[identity] = {"status": "not executed"}
            counts[method]["not executed"] += 1
    summaries = {}
    for method, count in counts.items():
        passed, failed, pending = (count[key] for key in ("pass", "fail", "not executed"))
        summaries[method] = {
            "passed": passed,
            "failed": failed,
            "pending": pending,
            "state": "fail" if failed else "partial" if pending else "pass",
            "label": (
                "Failures in replay" if failed else "Tested comparisons passed" if passed else "Replay pending"
            ),
            "summary": " · ".join(
                f"{n} {label}"
                for n, label in ((passed, "passed"), (failed, "failed"), (pending, "pending"))
                if n
            ),
            "revision": receipt["candidate"].get("native_library_revision", "")[:8],
        }
    return results, summaries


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
    sdk_path = evidence / SDK_TIMINGS
    paths = [evidence / name for name in OPERATOR_TIMING_FILES if (evidence / name).is_file()]
    if not paths or not campaign.is_file() or not sdk_path.is_file():
        return {}
    campaign_digest = hashlib.sha256(campaign.read_bytes()).hexdigest()
    sdk_digest = hashlib.sha256(sdk_path.read_bytes()).hexdigest()
    cases = {}
    for path in paths:
        data = json.loads(gzip.decompress(path.read_bytes()))
        if data["schema"] != OPERATOR_TIMING_SCHEMA:
            raise ValueError(f"Unsupported SDK timing decomposition schema in {path}")
        if data["campaign_sha256"] != campaign_digest or data["sdk_timings_sha256"] != sdk_digest:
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
    shared = [arms[arm]["receipt_window_ms"] - arms[arm]["operator_ms"] for arm in arms]
    return {
        "reference_ms": reference,
        "binding_ms": binding,
        "ratio": reference / binding,
        "shared_ms": mean(shared),
        "calls": {
            arm: {name: call["calls"] for name, call in arms[arm]["operator_calls"].items()}
            for arm in arms
        },
        "samples": case["samples"],
    }


def _sdk_timing_pairs(identifier, cases, canonical, timings, operators=None):
    pairs = []
    for case in cases:
        runs = {run["id"]: run for run in case["runs"] if run["mode"] == "sdk"}
        for pair in timings.get((identifier, case["scenario"], case["fixture_sha256"]), ()):
            reference = runs[pair["reference"]]
            binding = runs[pair["binding"]]
            if reference["role"] != "reference" or binding["role"] != "binding":
                raise ValueError(f"Invalid same-SDK timing pair for {identifier}/{case['scenario']}")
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
                    "ratio": reference_ms / binding_ms,
                    "samples": pair.get("samples", 1),
                    **({"operator": _operator_split(split)} if split else {}),
                })
    return pairs


def _load_cli_timings(docs, campaign):
    path = docs / "benchmarks" / CLI_TIMINGS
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


def _cli_timing_pairs(identifier, rows, timings):
    references = {
        (row["fixture"], row["fixture_sha256"], row["left"]["id"], row["right"]["id"]):
        (row["left"], row["right"])
        for row in rows if row["mode"] == "cli" and row["relation"] == "reference"
    }
    bindings = defaultdict(list)
    for row in rows:
        if row["mode"] == "cli" and row["relation"] == "binding":
            key = row["fixture"], row["fixture_sha256"], row["left"]["id"], row["right"]["id"]
            bindings[key].append(row)
    pairs = {}
    for pair in timings.get(identifier, ()):
        key = pair["fixture"], pair["fixture_sha256"], pair["native"], pair["reference"]
        if key in pairs or key not in references:
            raise ValueError(f"No unique reference comparison for {identifier}/{key}")
        native, reference = references[key]
        if binding := pair.get("native_binding"):
            proof = bindings.get((pair["fixture"], pair["fixture_sha256"], binding, pair["native"]), ())
            if not proof or any(
                row["status"] != "pass" or row["left"]["output_sha256"] != pair.get("native_observed_output")
                for row in proof
            ):
                raise ValueError(f"Unqualified CLI timing binding for {identifier}/{key}")
        if (
            pair["native_output"] != native["output_sha256"]
            or pair["reference_output"] != reference["output_sha256"]
            or pair["samples"] < 3
            or not pair["scope"]
            or not all(math.isfinite(pair[name]) and pair[name] > 0
                       for name in ("native_ms", "reference_ms"))
        ):
            raise ValueError(f"Invalid paired CLI timing for {identifier}/{key}")
        pairs[key] = {**pair, "ratio": pair["reference_ms"] / pair["native_ms"]}
    return pairs


def _column(row):
    relation = row["relation"]
    if relation == "variant":
        return row["left"].get("build")
    if relation == "binding":
        left = row["left"]
        route = left.get("binding_route") or LANGUAGE_COLUMN.get(
            left["language"].lower()
        )
        build = left.get("build")
        if build and build not in {"dev-release", "analysis-all", "emscripten-analysis"}:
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

    def column(key, short, name):
        route = key.split("/", 1)[0]
        return {"key": key, "short": short, "name": name, "icon": COLUMN_ICONS.get(route)}

    groups = [{
        "key": "portable",
        "label": "Portable build",
        "columns": [
            column(key, short, name)
            for key, short, name in COLUMNS
            if key not in PROFILE_GROUPS
        ],
    }]
    for build, _, build_name in PROFILES:
        columns = [column(build, "C++", build_name)]
        for route, _, _ in BINDING_VALIDATION_ROUTES:
            key = f"{route}/{build}"
            if key in measured:
                short, name = names[route]
                columns.append(column(key, short, f"{name} · {PROFILE_GROUPS[build]}"))
        groups.append({"key": build, "label": PROFILE_GROUPS[build], "columns": columns})
    return groups


def _milliseconds(value):
    return f"{_number(value)} ms"


def _measurement_line(row):
    """One tooltip line: the measured implementation against portable C++, never a recalculated value."""
    implementation, anchor = (
        (row["right"], row["left"]) if row["relation"] == "reference" else (row["left"], row["right"])
    )
    delta = f"Δ {_number(row['delta'])}" if row["delta"] is not None else "Δ unavailable"
    timing = f"{_milliseconds(implementation['elapsed_ms'])} vs C++ {_milliseconds(anchor['elapsed_ms'])}"
    if row["mode"] == "cli" and row.get("timing_paired", True) and implementation["elapsed_ms"] > 0 and anchor["elapsed_ms"] > 0:
        timing += f" ({multiplier(implementation['elapsed_ms'] / anchor['elapsed_ms'])})"
    elif row["mode"] == "cli":
        timing += " (different timing boundaries)"
    return f"{row['fixture']} · {row['metric']} {delta} · {timing} · {row['verdict']}"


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
            for state in ("fail", "warning", "measured", "pass")
            if any(row["status"] == state for row in records)
        )
        checked = len({(row["fixture_sha256"], row["fixture"]) for row in records})
        if status == "pass" and checked < len(cases):
            status = "partial"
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
        descriptions = [
            f"{case['scenario']} · portable C++ {_milliseconds(run['elapsed_ms'])}"
            for case in cases
            for run in case["runs"]
            if run["role"] == "native" and run["mode"] == mode
        ]
        if descriptions:
            result.setdefault(mode, {})["native"] = {
                "status": "executed",
                "description": "\n".join(["Portable C++ anchor runs, the baseline of every comparison."]
                                         + descriptions),
            }
    return result


def _coverage_gaps(rows, cases, original, method):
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
        required.add("reference")
    coverage = defaultdict(set)
    for row in rows:
        key = row["fixture"], row["fixture_sha256"], row["mode"]
        coverage[key].add(_column(row))
    names = {key: short for key, short, _ in COLUMNS}
    for case in cases:
        for mode, label in (("cli", "CLI"), ("sdk", "n4a")):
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


def build_catalog(docs, methods):
    from catalog_loader import load_methods

    campaign = case_file(docs)
    timings = _load_sdk_timings(docs, campaign)
    operator_timings = _load_operator_timings(docs, campaign)
    cli_timings = _load_cli_timings(docs, campaign)
    groups = defaultdict(list)
    for case in _load_cases(campaign):
        groups[case["method"]].append(case)
    replay_rows, replay_summaries = _load_candidate_replay(docs, campaign, groups)
    settings_path = docs / "benchmarks" / FIXTURE_SETTINGS
    all_settings = (
        json.loads(gzip.decompress(settings_path.read_bytes()))
        if settings_path.is_file()
        else {}
    )
    declarations = {method["method_id"]: method for method in load_methods()}
    catalog, details = [], {}
    for method in methods:
        identifier = method["id"]
        declaration = declarations[identifier]
        cases = groups[identifier]
        counts = Counter(
            _reference(run, identifier)
            for case in cases
            for run in case["runs"]
            if run["mode"] == "cli" and run["role"] == "reference"
        )
        canonical = (
            REFERENCE_CHOICES.get(identifier)
            if len(counts) > 1
            else next(iter(counts), None)
        )
        rows, unpaired = [], []
        for case in cases:
            runs = {run["id"]: run for run in case["runs"]}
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
                replay = replay_rows.get(
                    (identifier, case["scenario"], case["fixture_sha256"], *_comparison_identity(edge))
                )
                left, right = (runs[edge[key]] for key in ("left", "right"))
                relation = (
                    "reference"
                    if left["role"] == "native" and _reference(right, identifier) == canonical
                    else ("third_party" if left["role"] == "native" else left["role"])
                )
                if relation == "third_party" and left["role"] == "native":
                    left, right = right, left
                rows.append(
                    {
                        **edge,
                        "left": left,
                        "right": right,
                        "relation": relation,
                        "fixture": case["scenario"],
                        "fixture_sha256": case["fixture_sha256"],
                        "hardware": case["host"]["cpu_model"],
                        "verdict": STATUS[edge["status"]],
                        **({"candidate_replay": replay} if replay is not None else {}),
                        **({"explanation": WARNING_EXPLANATIONS[edge["reason"]]}
                           if edge["status"] == "warning" and edge.get("reason") in WARNING_EXPLANATIONS else {}),
                    }
                )
        sdk_pairs = _sdk_timing_pairs(identifier, cases, canonical, timings, operator_timings)
        cli_pairs = _cli_timing_pairs(identifier, rows, cli_timings)
        cli_ratios = {
            (row["fixture"], row["fixture_sha256"], row["left"]["id"], row["right"]["id"]):
            row["right"]["elapsed_ms"] / row["left"]["elapsed_ms"]
            for row in rows
            if row["mode"] == "cli" and row["relation"] == "reference" and row["timing_paired"]
            and row["left"]["elapsed_ms"] > 0 and row["right"]["elapsed_ms"] > 0
        }
        if cli_pairs:
            cli_ratios = {key: pair["ratio"] for key, pair in cli_pairs.items()}
        modes = {
            mode: _stats(
                [
                    row
                    for row in rows
                    if row["mode"] == mode and row["relation"] == "reference"
                ],
                identifier,
                [pair["ratio"] for pair in sdk_pairs] if mode == "sdk" else list(cli_ratios.values()),
                [pair["operator"] for pair in sdk_pairs if "operator" in pair] if mode == "sdk" else (),
            )
            for mode in ("cli", "sdk")
        }
        qualification = declaration.get("parity", {}).get("qualification", {})
        original = canonical is None and qualification.get("category") == "original"
        original_reason = qualification.get("reason") if original else None
        gaps = [
            {"fixture": case["scenario"], **gap}
            for case in cases
            for gap in case["gaps"]
        ]
        gaps.extend(_coverage_gaps(rows, cases, original, identifier))
        optional_backend = ANALYSIS_ONLY.get(identifier)
        coverage_gaps = [
            gap for gap in gaps if not optional_backend or optional_backend not in gap["reason"]
        ]
        status = next(
            (
                state
                for state in ("fail", "warning")
                if any(row["status"] == state for row in rows)
            ),
            "pass"
            if cases and not coverage_gaps
            else "partial"
            if rows or unpaired
            else "pending",
        )
        versions = sorted({
            row["right"]["version"] for row in rows
            if row["relation"] == "reference" and row["right"].get("version")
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
            "notes": list(dict.fromkeys(
                row.get("explanation", row["reason"])
                for row in rows if row["status"] in {"warning", "fail"} and row.get("reason")
            )),
            "study": None,
            "reference": canonical,
            "status": status,
            "original": original,
            "original_reason": original_reason,
            "scores": modes,
            "matrix": _matrix_cells(rows, cases),
            "details": "method-results.html?" + urlencode({"method": identifier}),
        }
        if status == "warning" and (study := VALIDATION_STUDIES.get(identifier)):
            card["study"] = {"label": study[0], "url": f"parity/{study[1]}.html"}
        elif status == "fail" and (section := FAILURE_SECTIONS.get(identifier)):
            card["study"] = {
                "label": "Divergence analysis",
                "url": f"parity/campaign_divergences.html#{section}",
            }
        if status in {"warning", "fail"}:
            card["verdict_summary"] = VERDICT_SUMMARIES.get(
                identifier,
                "A recorded comparison has a numerical discrepancy. Open the run details to see the affected outputs.",
            )
        if identifier in replay_summaries:
            card["candidate_replay"] = replay_summaries[identifier]
        catalog.append(card)
        if len(counts) > 1 and canonical is None:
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
            *(operand for row in rows for operand in (row["left"], row["right"])),
            *unpaired,
        ):
            if run["role"] in {"reference", "third_party", "control"}:
                key = f'{run["language"]}\u0000{run["implementation"]}'
                if key not in labels:
                    recorded = _reference(run, identifier) if run["role"] == "reference" else (
                        run["language"], run["implementation"],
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
                if run["role"] == "reference" and _reference(run, identifier) == canonical
            }
            parameters = [
                {"implementation": name, "parameters": reference[name]}
                for name in sorted(measured_references & reference.keys())
            ]
            if native or parameters:
                fixture_settings[name] = {"native": native, "references": parameters}
        details[identifier] = {
            "method": card,
            "rows": rows,
            "unpaired": unpaired,
            "gaps": gaps,
            "sdk_timing_pairs": sdk_pairs,
            "cli_timing_pairs": list(cli_pairs.values()),
            "fixture_settings": fixture_settings,
            # Display names for independent implementations; the rows keep the recorded identities.
            "labels": labels,
        }
    families = sorted({card["family"] for card in catalog}, key=lambda name: (name == "aom_pop", name))
    accents = {name: FAMILY_ACCENTS[index % len(FAMILY_ACCENTS)] for index, name in enumerate(families)}
    for card in catalog:
        card["accent"] = accents[card["family"]]
    catalog.sort(key=lambda card: (card["family"] == "aom_pop", card["family"], card["name"].lower(), card["id"]))
    return catalog, details


def publish_details(out, details):
    directory = out / "anchored-campaign"
    directory.mkdir(exist_ok=True)
    for method, data in details.items():
        (directory / f"{method}.json").write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )


STATUS_BADGES = {
    "pass": ("✓", "Pass"),
    "warning": ("!", "Warning"),
    "fail": ("×", "Fail"),
    "partial": ("◐", "Coverage incomplete"),
    "pending": ("–", "Comparison pending"),
}
HOURGLASS = (
    '<svg class="n4c-hourglass" width="12" height="12" viewBox="0 0 16 16" fill="none" '
    'stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M3.5 1.5h9M3.5 14.5h9M4.5 1.5c0 3.5 3.5 4.5 3.5 6.5S4.5 11 4.5 14.5M11.5 1.5c0 3.5-3.5 4.5-3.5 6.5'
    's3.5 3 3.5 6.5"/></svg>'
)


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
        against = f'<span class="n4c-doc-ref" title="{escape(reference["full"])}">versus {icon}<code>{escape(name)}</code></span>'
    elif card["original"]:
        against = '<span class="n4c-doc-ref">Original n4m method without an external reference</span>'
    else:
        against = '<span class="n4c-doc-ref">External reference pending</span>'
    modes = []
    for key, mode in (("cli", "CLI"), ("sdk", "n4a")):
        score = card["scores"][key]
        delta = f'<b>{escape(score["delta_display"])}</b>' if score["delta_display"] is not None else "<b>—</b>"
        speed = escape(score["speed_display"]) if score["speed_display"] else "—"
        if score["delta_display"] is not None:
            note = f'{escape(score["metric"])} · {score["count"]} fixture{"s" if score["count"] != 1 else ""}'
        elif card["original"]:
            note = "No external reference, so no delta"
        else:
            note = "No common metric for a mean delta" if score["count"] else "No reference comparison"
        inside = ""
        if key == "sdk" and score["speed_display"]:
            inside = f"<small>{speed} pipeline</small>"
            speed = f'{escape(score.get("operator_speed_display") or "—")} operator'
        modes.append(
            f'<tr><th scope="row">{mode}</th><td class="n4c-doc-delta">{delta}<small>{note}</small></td>'
            f'<td class="n4c-doc-delta"><span class="n4c-doc-time">{HOURGLASS} {speed}</span>{inside}</td></tr>'
        )
    if reference:
        meaning = (
            "Δ is the arithmetic mean difference between portable n4m C++ and the reference, separately for "
            "CLI and n4a. The CLI time ratio compares the reference with portable C++. The n4a time ratio "
            "compares the reference with the n4m binding in the same SDK, end to end: both clocks include the "
            "pipeline work around the operator, so a fast operator ratio shrinks toward 1×. Where shown, the "
            "operator ratio times only the tested operator's own calls inside those runs. Above 1×, n4m took less time."
        )
    else:
        meaning = escape(card.get("original_reason") or "No external reference comparison is recorded.")
    details = escape(prefix + card["details"], quote=True)
    matrix = escape(f"{prefix}validation.html#{card['id']}", quote=True)
    notes = "".join(f"<li>{escape(note)}</li>" for note in card.get("notes", ()))
    if study := card.get("study"):
        notes += f'<li><a href="{escape(prefix + study["url"], quote=True)}">{escape(study["label"])}</a></li>'
    replay = card.get("candidate_replay")
    candidate = (
        f'<p><b>Candidate replay</b> · {escape(replay["summary"])}</p>' if replay else ""
    )
    return (
        f'<details class="n4c-doc-campaign" data-status="{card["status"]}">'
        f'<summary><span class="n4c-doc-title">Reference campaign</span> '
        f'<span class="n4c-doc-badge is-{card["status"]}"><span aria-hidden="true">{mark}</span> '
        f'{"Archived " if replay else ""}{label}</span> '
        f'{against}</summary><div class="n4c-doc-body">'
        '<table class="n4c-doc-modes" aria-label="Reference comparison summary"><thead><tr>'
        '<th scope="col">Mode</th><th scope="col">Mean delta</th><th scope="col">Time ratio</th>'
        f'</tr></thead><tbody>{"".join(modes)}</tbody></table><p class="n4c-doc-meaning">{meaning}</p>'
        + candidate
        + (f'<ul class="n4c-doc-notes">{notes}</ul>' if notes else "")
        + f'<p><a href="{details}">Run details</a> · <a href="{matrix}">Matrix row</a></p></div></details>'
    )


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
