# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Short, evidence-backed fixture names and descriptions for the run-details page.

Every statement is derived from one of three sources, in this order of authority:

* the frozen fixture dataset record (partition shapes, dtype, axis, declared signal domain);
* the data design that generated the fixture (``qualification_scenarios``), accepted only when the
  recorded shapes agree with the design;
* the recorded native parameters and the declared fixture name.

Nothing here changes a fixture identity: callers key the result by the exact scenario identifier
and the fixture digest.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

SCHEMA = "nirs4all-methods.fixture-labels.v1"

# ---------------------------------------------------------------------------------------------
# Partition evidence
# ---------------------------------------------------------------------------------------------

# Partition roles use the wording of the recorded timing boundaries ("calibration fit and held-out
# transform", "fold generation", "procedure and typed field capture").
ROLES = {
    "spectra": ("Calibration (fit)", "Held-out (transform)"),
    "prediction": ("Calibration (fit)", "Held-out (prediction)"),
    "classification": ("Calibration (fit)", "Held-out (prediction)"),
    "stack": ("Calibration (fit)", "Held-out (prediction)"),
    "multiblock": ("Calibration (fit)", "Held-out (projection)"),
    "selection": ("Calibration (fit)", "Held-out (projection)"),
    "retention": ("Calibration (fit and keep mask)", "Held-out"),
    "mixture": ("Calibration (training rows)", "Held-out"),
    "folds": ("Dataset to split", None),
    "diagnostics": ("Diagnostic input", "Evaluation rows"),
}
# Models run without an operation label are held-out predictions.
ROLES[None] = ROLES["prediction"]
AXIS_UNITS = {"cm-1": "cm⁻¹ axis", "nm": "nm axis", "index": "index axis"}


def shape_of(value):
    """Return the recorded array shape, or None when the value carries no array."""
    if isinstance(value, dict):
        shape = value.get("shape")
        return tuple(int(item) for item in shape) if shape else None
    if isinstance(value, list):
        if not value:
            return (0,)
        return (len(value), len(value[0])) if isinstance(value[0], list) else (len(value),)
    return None


def shape_text(shape):
    return " × ".join(f"{item:,}" for item in shape)


def count_missing(values):
    """Number of null (missing) entries in a nested list or a typed array record."""
    if isinstance(values, dict):
        values = values.get("values")
    if isinstance(values, list):
        return sum(count_missing(item) if isinstance(item, list) else item is None for item in values)
    return 0


def partition_evidence(partition):
    """Compact facts of one dataset partition."""
    facts = {"shape": shape_of(partition.get("x"))}
    if isinstance(partition.get("physical_sample_ids"), list):
        facts["physical"] = len(set(partition["physical_sample_ids"]))
    missing = count_missing(partition.get("x"))
    if missing:
        facts["missing"] = missing
    targets = shape_of(partition.get("y"))
    if targets and len(targets) == 2:
        facts["targets"] = targets[1]
    axis = shape_of(partition.get("axis"))
    if axis:
        facts["axis"] = axis[0]
    for source, target in (("axis_unit", "unit"), ("x_dtype", "dtype"), ("signal_domain", "domain")):
        if isinstance(partition.get(source), str):
            facts[target] = partition[source]
    return facts


def evidence(dataset, operation):
    """Shapes and declared types from a frozen dataset record."""
    result = {"operation": operation, "partitions": {}}
    for name in ("fit", "evaluate", "target_domain"):
        if isinstance(dataset.get(name), dict) and "x" in dataset[name]:
            result["partitions"][name] = partition_evidence(dataset[name])
    aux = dataset.get("auxiliary")
    if isinstance(aux, dict):
        result["auxiliary"] = {name: shape_of(value) for name, value in sorted(aux.items())}
    if isinstance(dataset.get("classes"), dict):
        result["classes"] = sorted(dataset["classes"])
    return result


# ---------------------------------------------------------------------------------------------
# Data designs (qualification_scenarios.py and the prediction driver that extends it)
# ---------------------------------------------------------------------------------------------

DISTRIBUTIONS = {
    "normal": ("Gaussian", "standard normal entries"),
    "student_t": ("Student-t", "Student t, 4 d.f., shifted by 2 (heavy tails)"),
    "bounded_uniform": ("Uniform", "entries uniform on [−1, 1]"),
    "latent_reflectance": (
        "Reflectance",
        "two Gaussian bands (centres 0.25, 0.6) on a 0.6 baseline, latent scores ±0.2, noise σ 0.005",
    ),
    "rank_one": ("Rank-one", "outer product of one score and one loading vector"),
}
# The anchor designs name their distribution loosely ("heavy" is the Student-t cell).
ANCHOR_DESIGNS = {
    "normal-tall": "normal", "reflectance-wide": "latent_reflectance", "normal-wide": "normal",
    "heavy-square": "student_t", "heavy-tall": "student_t", "collinear-wide": "rank_one",
    "normal-minimal": "normal",
}
# Input-unit cells of the release design: the same X and y, only the input units change.
UNIT_CELLS = {"small": (0.01, 0), "large": (100, 0), "offset": (1, 500)}
UNIT_WORDS = {"small": "inputs × 0.01", "large": "inputs × 100", "offset": "inputs + 500"}

DESIGN = re.compile(
    r"^(?P<method>[a-z0-9_]+?)-(?P<regime>tall|wide|square)-"
    r"(?P<dist>normal|bounded_uniform|student_t|latent_reflectance)(?:-(?P<units>small|large|offset))?"
    r"-seed(?P<seed>\d+)(?:-components(?P<components>\d+))?(?P<libraries>-libraries)?-v1(?P<rest>(?:-.*)?)$"
)
ANCHOR = re.compile(
    r"^(?P<method>pls|pcr|ridge|simple_pls)-(?P<design>"
    + "|".join(sorted(ANCHOR_DESIGNS, key=len, reverse=True))
    + r")(?:-(?P<solver>[a-z]+(?:-[a-z]+)*)-solver|(?P<libraries>-libraries))?-v1(?P<rest>(?:-.*)?)$"
)
# Kernel witnesses reuse the prediction design cells (run_prediction_qualification.KERNEL_WITNESSES).
KERNEL_WITNESS = re.compile(r"^kernel_pls-(?P<regime>tall|wide)-(?P<kernel>linear|sigmoid)-v1(?P<rest>(?:-.*)?)$")
KERNEL_CELLS = {"tall": ((72, 12), "normal", 7001), "wide": ((48, 64), "student_t", 7007)}
ROUTE_SUFFIXES = (("-matched-routes", "matched routes"), ("-libraries", "library routes"))



def anchor_table():
    """Seeds and sizes of the anchor designs, read from the generating module."""
    from benchmarks.cross_binding.qualification_scenarios import ANCHOR_SCENARIOS

    return {case.id: case for case in ANCHOR_SCENARIOS}


def match_design(scenario, ev, anchors=None):
    """Recognise a generated design when the recorded shapes agree with its generator.

    The generator draws ``n + max(2, n // 4)`` rows and splits them, so the held-out row count and the
    tall / square / wide regime in the identifier must both agree with the recorded shapes.
    """
    fit = ev["partitions"].get("fit", {}).get("shape")
    held = ev["partitions"].get("evaluate", {}).get("shape")
    if not fit or len(fit) != 2 or not held or held[0] != max(2, fit[0] // 4):
        return None
    route = [phrase for suffix, phrase in ROUTE_SUFFIXES if scenario.endswith(suffix)]
    for suffix, _ in ROUTE_SUFFIXES:
        scenario = scenario.removesuffix(suffix)
    regime_of = lambda rows, cols: "tall" if rows > cols else ("wide" if cols > rows else "square")
    common = {"route": route[0] if route else None, "solver": None, "units": None, "components": None}
    design = DESIGN.fullmatch(scenario)
    if design:
        info = design.groupdict()
        if regime_of(*fit) != info["regime"]:
            return None
        return {
            **common, "kind": info["dist"], "seed": int(info["seed"]), "units": info["units"],
            "components": int(info["components"]) if info["components"] else None,
            "route": "library routes" if info["libraries"] else common["route"],
            "source": "release design", "consumed": scenario[: len(scenario) - len(info["rest"] or "")],
        }
    anchor = ANCHOR.fullmatch(scenario)
    if anchor:
        info = anchor.groupdict()
        table = anchors if anchors is not None else anchor_table()
        reference = table.get(f"{'pcr' if info['method'] == 'pcr' else 'pls'}-{info['design']}-v1")
        if reference and tuple(fit) == (reference.train_rows, reference.features):
            return {
                **common, "kind": reference.distribution, "seed": reference.seed,
                "route": "library routes" if info["libraries"] else common["route"],
                "solver": info["solver"], "source": "anchor design",
                "consumed": scenario[: len(scenario) - len(info["rest"] or "")],
            }
    kernel = KERNEL_WITNESS.fullmatch(scenario)
    if kernel:
        info = kernel.groupdict()
        shape, distribution, seed = KERNEL_CELLS[info["regime"]]
        if tuple(fit) == shape:
            return {**common, "kind": distribution, "seed": seed, "source": "prediction design",
                    "consumed": scenario[: len(scenario) - len(info["rest"] or "")]}
    return None


# ---------------------------------------------------------------------------------------------
# Humanised parameter names and notes
# ---------------------------------------------------------------------------------------------

ACRONYMS = {
    "pls": "PLS", "pcr": "PCR", "cv": "CV", "snv": "SNV", "msc": "MSC", "vip": "VIP", "pca": "PCA",
    "svd": "SVD", "shap": "SHAP", "emsc": "EMSC", "glm": "GLM", "lda": "LDA", "qda": "QDA",
    "osc": "OSC", "epo": "EPO", "fwhm": "FWHM", "iqr": "IQR", "mad": "MAD", "ml": "ML",
    "reml": "REML", "hdbscan": "HDBSCAN", "eom": "EOM", "dtw": "DTW", "cow": "COW",
    "kmeans": "k-means", "spxy": "SPXY", "fanova": "fANOVA", "ids": "IDs", "id": "ID",
    "ari": "ARI", "qc": "QC", "ks": "KS", "x": "X", "y": "Y",
}
PARAM_NAMES = {
    "n_components": "Components", "center_x": "X centering", "scale_x": "X scaling",
    "center_y": "Y centering", "scale_y": "Y scaling", "with_mean": "Mean centering",
    "with_std": "Std scaling", "with_center": "Centering", "with_scale": "Scaling",
    "center": "Centering", "scale": "Scaling", "window_size": "Window", "window_length": "Window",
    "polyorder": "Polynomial order", "deriv": "Derivative order", "pad_mode": "Edge mode",
    "cval": "Constant value", "cv": "CV folds", "n_splits": "Splits", "n_folds": "Folds",
    "test_size": "Test fraction", "n_train": "Train rows", "n_iterations": "Iterations",
    "max_iter": "Max iterations", "tol": "Tolerance", "lam": "λ", "alpha": "α", "alphas": "α grid",
    "ridge_lambdas": "Ridge λ grid", "ridge_lambda": "Ridge λ", "gamma": "γ", "coef0": "Coefficient 0",
    "sigma": "σ", "is_percent": "Percent input", "as_percent": "Percent output",
    "reml": "REML", "n_neighbors": "Neighbours", "k_neighbors": "Neighbours",
    "min_cluster_size": "Min cluster size", "min_samples": "Min samples", "selection_method": "Cluster selection",
    "allow_single_cluster": "Single cluster allowed", "huber_k": "Huber k", "max_irls_iter": "Max IRLS iterations",
    "y_metric": "Y metric", "spectral_density": "Spectral density", "n_permutations": "Permutations",
    "ddof": "ddof", "seed": "Seed", "noise_seed": "Noise seed", "n_bins": "Bins",
}
# Parameters named first, because they define the algorithm rather than a stopping rule.
PARAM_PRIORITY = (
    "solver", "method", "kernel", "mode", "pad_mode", "scheme", "strategy", "y_metric", "aggregation",
    "n_components", "window_size", "window_length", "half_window", "deriv", "derivative_order", "order",
    "polyorder", "edge_order", "level", "base", "with_mean", "with_std", "center_x", "scale_x", "center_y",
    "scale_y", "ddof", "n_train", "test_size", "n_splits", "n_bins", "threshold", "k_neighbors", "seed",
)
# What a parameter does, in one sentence. Used only where a fixture records that parameter.
PARAM_NOTES = {
    "solver": "Selects the algorithm that extracts the components; the fitted model should not depend on it beyond tolerance.",
    "n_components": "Number of latent components kept; the held-out result depends on this rank.",
    "center_x": "Centres each X column on the calibration mean before fitting.",
    "scale_x": "Scales each X column to unit calibration standard deviation before fitting.",
    "center_y": "Centres the response on the calibration mean before fitting.",
    "scale_y": "Scales the response to unit calibration standard deviation before fitting.",
    "with_mean": "Subtracts the row mean before scaling; off keeps the original level.",
    "with_std": "Divides by the row standard deviation; off keeps the original spread.",
    "ddof": "Divisor n − ddof in the standard deviation: 0 is the population form, 1 the sample form.",
    "window_size": "Width of the local window, in channels.",
    "window_length": "Width of the smoothing window, in channels.",
    "half_window": "Half width of the local window, in channels.",
    "polyorder": "Order of the local polynomial fitted in each window.",
    "deriv": "Derivative order returned by the filter.",
    "pad_mode": "How the signal is extended where the window crosses an end of the spectrum.",
    "cv": "Number of cross-validation folds used inside the algorithm.",
    "n_splits": "Number of folds produced by the splitter.",
    "test_size": "Fraction of rows held out by the split.",
    "n_train": "Number of training rows chosen by the split.",
    "n_bins": "Number of bins the response is divided into before stratifying.",
    "level": "Decomposition depth.",
    "base": "Logarithm base.",
    "kernel": "Kernel that defines the sample similarity.",
    "is_percent": "Input values are percentages instead of fractions.",
    "reml": "1 estimates variance components by REML, 0 by maximum likelihood.",
    "permutations": "Number of permutations drawn for the p-value.",
    "scheme": "Permutation scheme used to build the null distribution.",
    "k_neighbors": "Number of nearest neighbours a row may be mixed with.",
    "min_cluster_size": "Smallest group of points that may form a cluster.",
    "min_samples": "Neighbourhood size that defines the core distance of each point.",
    "interval_size": "Width of each interval that is aligned or scored independently, in channels.",
    "max_shift": "Largest shift searched, in channels.",
    "huber_k": "Huber threshold: residuals beyond this multiple of the scale are down-weighted.",
    "max_irls_iter": "Cap on iteratively reweighted least-squares iterations.",
    "spectral_density": "Multiplies a density per source unit by the Jacobian of the axis change.",
    "ridge_lambdas": "Ridge penalties evaluated in the sweep.",
    "aggregation": "How the per-group values are combined.",
    "y_metric": "Distance applied to the response when forming the joint sample distance.",
}
HDBSCAN_SELECTION = {0: "excess of mass (EOM)", 1: "leaf"}

# Declared-name cases whose meaning follows from the algorithm; each restates the scenario name only
# where the recorded parameters agree with it.
NAME_NOTES = [
    (r"diagnostics\.hdbscan", r"separated_blobs", "Well separated clusters: the hierarchy should recover each cluster."),
    (r"diagnostics\.hdbscan", r"varying_density", "Clusters of different density, which a single density threshold cannot separate."),
    (r"diagnostics\.hdbscan", r"pure_noise", "Points without cluster structure."),
    (r"diagnostics\.hdbscan", r"continuum", "Points on a continuum, without a density gap between groups."),
    (r"diagnostics\.hdbscan", r"duplicates_ties", "Duplicated points give zero distances and tied core distances."),
    (r"diagnostics\.hdbscan", r"min_samples_gt_min_cluster_size", "min_samples larger than min_cluster_size."),
]
_NAME_NOTES = [(re.compile(method), re.compile(name), text) for method, name, text in NAME_NOTES]


def name_notes(method, scenario):
    found = []
    for method_pattern, name_pattern, text in _NAME_NOTES:
        if method_pattern.fullmatch(method) and name_pattern.search(scenario) and text not in found:
            found.append(text)
    return found


PHRASES = {"freedman_lane": "Freedman–Lane", "x_only": "X only"}


def humanize_token(token):
    if token in PHRASES:
        return PHRASES[token]
    words = token.replace("_", " ").replace("-", " ").split()
    return " ".join(ACRONYMS.get(word.lower(), word) for word in words)


def sentence_case(text):
    return text[:1].upper() + text[1:] if text else text


def param_name(name):
    if name in PARAM_NAMES:
        return PARAM_NAMES[name]
    return sentence_case(humanize_token(name.removeprefix("n_")))


def value_text(value, name=None):
    """Exact value in a compact form."""
    if name == "base" and value == 0:
        return "0 (natural)"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        shown = ", ".join(value_text(item) for item in value[:6])
        return f"[{shown}]" if len(value) <= 6 else f"[{shown}, … {len(value)} values]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{key}: {value_text(item)}" for key, item in list(value.items())[:4]) + "}"
    if value is None:
        return "none"
    return value.replace("_", " ") if isinstance(value, str) else str(value)


# On / off wording of boolean switches in fixture names.
BOOL_PHRASES = {
    "with_mean": ("centered", "uncentered"), "with_center": ("centered", "uncentered"),
    "center": ("centered", "uncentered"), "center_x": ("X centered", "X uncentered"),
    "center_y": ("Y centered", "Y uncentered"), "with_std": ("scaled", "unscaled"),
    "with_scale": ("scaled", "unscaled"), "scale": ("scaled", "unscaled"),
    "scale_x": ("X scaled", "X unscaled"), "scale_y": ("Y scaled", "Y unscaled"),
    "is_percent": ("percent input", "fraction input"), "uniform": ("uniform", "random"),
    "maximize": ("maximize", "minimize"),
}


def param_phrase(name, value):
    """Short phrase for a fixture name; boolean switches read as 'centered' or 'uncentered'."""
    label = param_name(name)
    shown = label if label[:2].isupper() or label[:1] in "αγσλ" else label[:1].lower() + label[1:]
    if isinstance(value, bool):
        if name in BOOL_PHRASES:
            return BOOL_PHRASES[name][0 if value else 1]
        return shown if value else f"no {shown}"
    return f"{shown} {value_text(value, name)}"


# ---------------------------------------------------------------------------------------------
# Scenario name tokens
# ---------------------------------------------------------------------------------------------

SHAPE_TOKEN = re.compile(r"^\d+x\d+(?:x\d+)?$")
VERSION_TOKEN = re.compile(r"^v\d+$")
NUMBER = re.compile(r"^-?\d+(?:\.\d+)?(?:e[+-]?\d+)?$")
GLUED = re.compile(r"^([A-Za-z_]+?)(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)$")
COUNT_WORDS = {"blocks", "pairs", "features", "groups", "folds", "clusters", "bands", "rows", "samples", "observations"}
# A word followed by a number reads as one setting only for these words ("seed 342", "width 5").
SETTING_WORDS = {
    "seed", "width", "degree", "window", "train", "ratio", "clusters", "neighbors", "threshold", "center",
    "scale", "shuffle", "level", "order", "step", "interval", "columns", "components", "folds", "base",
    "edge", "segment", "size", "fwhm", "ddof", "smooth", "lag", "detector", "fold", "n", "rank", "groups",
}
KINDS = {
    "normal": "Gaussian", "student": "Student-t", "student_t": "Student-t", "reflectance": "Reflectance",
    "bounded_uniform": "Uniform", "latent_reflectance": "Reflectance",
}


def declared_tokens(method, scenario):
    """Declared scenario words without the method prefix, version and size tokens."""
    leaf = method.split(".")[-1]
    text = re.sub(r"(?<=\d)e-(?=\d)", "e~", scenario)
    prefix = re.match(rf"^(?:{re.escape(leaf)}|{re.escape(leaf.replace('_', '-'))})(?:_select)?[-_]", text)
    if prefix:
        text = text[prefix.end():]
    tokens = [re.sub(r"_v\d+$", "", token.replace("~", "-")) for token in text.split("-") if token]
    return [token for token in tokens if token and not VERSION_TOKEN.match(token) and not SHAPE_TOKEN.match(token)]


def bare_number(token, native):
    """A bare number is named after the one recorded parameter that has the same value."""
    matches = [
        name for name, value in (native or {}).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value == float(token) and abs(value) > 4
    ]
    return param_phrase(matches[0], native[matches[0]]) if len(matches) == 1 else f"#{token}"


def split_tokens(tokens, sizes, native=None):
    """Separate descriptive words (name) from numeric settings (details)."""
    words, details = [], []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        glued = GLUED.match(token)
        if NUMBER.match(token):
            restated = float(token).is_integer() and int(float(token)) in sizes
            counted = following is not None and following.lower() in COUNT_WORDS
            if counted:
                index += 1
            if restated:
                pass  # restates a recorded dimension
            elif counted:
                noun = following.lower().rstrip("s") if token == "1" else following.lower()
                details.append((f"tok:{following.lower()}", f"{token} {noun}"))
            else:
                details.append(("tok:#", bare_number(token, native)))
        elif glued and glued.group(1).lower() in SETTING_WORDS | {"threshold"}:
            details.append((f"tok:{glued.group(1)}", f"{humanize_token(glued.group(1))} {glued.group(2)}"))
        elif following and NUMBER.match(following) and token.lower() in SETTING_WORDS:
            details.append((f"tok:{token}", f"{humanize_token(token)} {following}"))
            index += 1
        elif glued:
            words.append(glued.group(1))
            details.append(("tok:#", bare_number(glued.group(2), native)))
        else:
            words.append(token)
        index += 1
    return words, details


REGIME_WORDS = {"tall", "wide", "square"}


def drop_regime_words(words, shape, physical=None):
    """The tall / wide / square words of a declared name restate the recorded shape."""
    regimes = {regime_word(shape)}
    if physical and shape:
        regimes.add(regime_word((physical, shape[1])))
    return [word for word in words if word not in REGIME_WORDS or word not in regimes]


def dedupe(words):
    shown = []
    for word in words:
        if not shown or shown[-1] != word:
            shown.append(word)
    return shown


# ---------------------------------------------------------------------------------------------
# Label assembly
# ---------------------------------------------------------------------------------------------

def regime_word(shape):
    if not shape or len(shape) != 2:
        return None
    return "tall" if shape[0] > shape[1] else ("wide" if shape[1] > shape[0] else "square")


def shape_name(shape):
    return "×".join(str(item) for item in shape) if shape else "?"


def build_entry(method, scenario, ev, native, anchors):
    """The unique-before-disambiguation name core and the ordered details for one fixture."""
    partitions = ev["partitions"]
    fit = partitions.get("fit", {})
    shape = fit.get("shape") or ()
    held = partitions.get("evaluate", {}).get("shape")
    design = match_design(scenario, ev, anchors)
    sizes = set(shape)
    if held and ev["operation"] != "folds":
        sizes.add(shape[0] + held[0] if shape else 0)
    size = shape_name(shape)
    details = []
    if design:
        core = f"{size} {DISTRIBUTIONS[design['kind']][0]}"
        if design["route"]:
            details.append(("route", design["route"]))
        if design["units"]:
            details.append(("units", UNIT_WORDS[design["units"]]))
        if design["components"] is not None:
            details.append(("components", f"{design['components']} comp."))
        details.append(("seed", f"seed {design['seed']}"))
        details.extend(param_details(native, method))
        remaining = [token for token in declared_tokens(method, scenario)
                     if token not in design["consumed"].split("-")]
        leftover_words, token_details = split_tokens(remaining, sizes, native)
        details.extend(token_details[:2])
        if leftover_words:
            details.append(("id", " ".join(humanize_token(word) for word in leftover_words)))
    else:
        tokens = declared_tokens(method, scenario)
        route = [phrase for suffix, phrase in ROUTE_SUFFIXES if scenario.endswith(suffix)]
        if route:
            tokens = [token for token in tokens if token not in {"matched", "routes", "libraries"}]
        words, token_details = split_tokens(tokens, sizes, native)
        words = drop_regime_words(words, shape, fit.get('physical'))
        phrases = dedupe([KINDS.get(word, humanize_token(word)) for word in words])
        phrases = [phrase for phrase in phrases if phrase]
        if not phrases and (fit.get("unit") in ("cm-1", "nm")):
            phrases = ["spectra"]
        core = f"{size} {' '.join(phrases)}".strip()
        if route:
            details.append(("route", route[0]))
        details.extend(token_details)
        details.extend(param_details(native, method))
    return core, details, design


def param_details(native, method=None):
    if method == "preprocessing.resampling.crop" and native and {"start", "end"} <= set(native):
        return [("param:columns", f"columns {native['start']}–{native['end']}")]
    ordered = sorted(
        (native or {}).items(),
        key=lambda item: (PARAM_PRIORITY.index(item[0]) if item[0] in PARAM_PRIORITY else 99, item[0]),
    )
    return [(f"param:{name}", param_phrase(name, value)) for name, value in ordered
            if not isinstance(value, (list, dict)) or len(str(value)) < 24]


def disambiguate(entries):
    """Add only the details that separate fixtures sharing one core name (per method)."""
    groups = defaultdict(list)
    for key, entry in entries.items():
        groups[entry["core"]].append(key)
    for core, keys in groups.items():
        values = {key: dict(entries[key]["details"]) for key in keys}
        order = []
        for key in keys:
            for detail_key, _ in entries[key]["details"]:
                if detail_key not in order:
                    order.append(detail_key)
        classes, chosen = [keys], []
        for detail_key in order:
            if all(len(group) == 1 for group in classes):
                break
            refined, changed = [], False
            for group in classes:
                buckets = defaultdict(list)
                for key in group:
                    buckets[values[key].get(detail_key, "")].append(key)
                changed = changed or len(buckets) > 1
                refined.extend(buckets.values())
            if changed:
                chosen.append(detail_key)
                classes = refined
        for key in keys:
            phrases = [values[key][detail_key] for detail_key in chosen if values[key].get(detail_key)]
            entries[key]["name"] = f"{core} · {', '.join(phrases)}" if phrases else core
            entries[key]["varying"] = [detail_key for detail_key in chosen if detail_key.startswith("param:")]
    seen = defaultdict(list)
    for key, entry in entries.items():
        seen[entry["name"]].append(key)
    for name, keys in seen.items():
        if len(keys) > 1:
            for key in keys:
                entries[key]["name"] = f"{name} · #{hashlib.sha256(key.encode()).hexdigest()[:4]}"
                entries[key]["digest_suffix"] = True
    return entries


def role_rows(ev):
    """Partition rows with their operation roles."""
    fit_role, held_role = ROLES.get(ev["operation"], ROLES["prediction"])
    rows = []
    partitions = ev["partitions"]
    if partitions.get("fit", {}).get("shape"):
        rows.append([fit_role, shape_text(partitions["fit"]["shape"]) + _targets(partitions["fit"], ev["operation"])])
    if held_role and partitions.get("evaluate", {}).get("shape"):
        rows.append([held_role, shape_text(partitions["evaluate"]["shape"]) + _targets(partitions["evaluate"], ev["operation"])])
    if partitions.get("target_domain", {}).get("shape"):
        rows.append(["Target domain", shape_text(partitions["target_domain"]["shape"])])
    for name, shape in (ev.get("auxiliary") or {}).items():
        if shape:
            rows.append([f"Auxiliary · {humanize_token(name)}", shape_text(shape)])
    return rows


def _targets(partition, operation=None):
    targets = partition.get("targets")
    if operation == "folds":
        return ""
    return f" · {targets} response{'s' if targets != 1 else ''}" if targets else ""


def type_facts(ev, design):
    """Concise type and generation facts, only when recorded or verified."""
    fit = ev["partitions"].get("fit", {})
    facts = []
    storage = [fit["dtype"]] if fit.get("dtype") else []
    if fit.get("unit"):
        axis = AXIS_UNITS.get(fit["unit"], fit["unit"])
        storage.append(f"{axis} ({fit['axis']} points)" if fit.get("axis") else axis)
    if storage:
        facts.append(" · ".join(storage))
    if ev.get("classes"):
        facts.append(f"{len(ev['classes'])} classes: {', '.join(ev['classes'])}")
    physical = fit.get("physical")
    if physical and fit.get("shape") and physical != fit["shape"][0]:
        facts.append(f"{fit['shape'][0]} rows from {physical} physical specimens (repeated measurements)")
    missing = sum(part.get("missing", 0) for part in ev["partitions"].values())
    if missing:
        facts.append(f"{missing} missing entries")
    if design:
        _, text = DISTRIBUTIONS[design["kind"]]
        facts.append(f"Generated ({design['source']}): {text}; PCG64 seed {design['seed']}")
    return facts


def purpose_lines(method, scenario, ev, design, native, varying):
    """Short technical statements about what the fixture exercises, each tied to a record."""
    lines = []
    shape = ev["partitions"].get("fit", {}).get("shape")
    modelling = ev["operation"] in (None, "prediction", "classification", "stack", "multiblock")
    regime = regime_word(shape)
    if modelling and regime:
        # A property of the recorded shape alone, so it also applies to fixtures without a known generator.
        lines.append({
            "tall": "More samples than variables (n > p): the least-squares problem is overdetermined.",
            "wide": "More variables than samples (p > n): X is rank-deficient, so the fit is underdetermined.",
            "square": "As many variables as samples (n = p): the borderline between the two regimes.",
        }[regime])
    if design:
        lines.append({
            "student_t": "Heavy-tailed entries create outlying rows and high-leverage samples.",
            "latent_reflectance": "Neighbouring channels are strongly correlated: a few latent factors explain nearly all variance.",
            "rank_one": "Exactly collinear columns: components beyond the first have zero variance.",
            "bounded_uniform": "Bounded, light-tailed entries: no outliers dominate the fit.",
        }.get(design["kind"], ""))
        if design["units"]:
            lines.append(
                f"Same X and y as the Gaussian tall cell with {UNIT_WORDS[design['units']]}; "
                "only the input units change, so the held-out responses are unchanged."
            )
        elif design["source"] == "release design":
            lines.append("Shape and distribution are crossed with reused seeds, so a difference can be attributed to one factor.")
    lines.extend(name_notes(method, scenario))
    lines.extend(special_lines(method, ev, native))
    lines.extend(operation_lines(ev, native))
    domain = ev["partitions"].get("fit", {}).get("domain")
    if domain:
        lines.append(f"Input domain: {domain}.")
    for key in varying:
        name = key.split(":", 1)[1]
        if native and name in PARAM_NOTES and name in native:
            lines.append(f"{param_name(name)} {value_text(native[name])}: {PARAM_NOTES[name]}")
    if native and method == "diagnostics.hdbscan" and native.get("selection_method") in HDBSCAN_SELECTION:
        lines.append(f"Cluster selection by {HDBSCAN_SELECTION[native['selection_method']]}.")
    return [line for line in lines if line][:4]


def operation_lines(ev, native):
    """What the operation does with these partitions, computed from the recorded shapes."""
    fit = ev["partitions"].get("fit", {}).get("shape")
    held = ev["partitions"].get("evaluate", {}).get("shape")
    if not fit or len(fit) != 2:
        return []
    rows, cols = fit
    operation = ev["operation"]
    if operation == "folds":
        return [f"Assigns the {rows} rows ({cols} variables) to folds; the fold membership is the compared output."]
    if operation == "selection" and held:
        return [f"Fits on {rows} calibration rows over {cols} candidate variables, then projects {held[0]} held-out rows onto the selected variables."]
    if operation == "retention":
        return [f"Fits the exclusion rule on {rows} calibration rows ({cols} variables) and returns the keep mask."]
    if operation == "classification" and held and ev.get("classes"):
        return [f"Fits on {rows} calibration rows and predicts {held[0]} held-out rows into {len(ev['classes'])} classes."]
    return []


def special_lines(method, ev, native):
    """Statements computed from recorded values rather than from the name."""
    lines = []
    fit = ev["partitions"].get("fit", {}).get("shape")
    if method == "preprocessing.resampling.resampler" and native and native.get("target_wavelengths") and fit:
        lines.append(
            f"{fit[1]} source channels on a non-uniform axis are resampled to "
            f"{len(native['target_wavelengths'])} target wavelengths by {native.get('method', 'the declared')} interpolation."
        )
    if method == "preprocessing.resampling.axis_unit_conversion" and native:
        lines.append(f"Converts the axis from {native['source_unit']} to {native['target_unit']}; "
                     + ("intensities are rescaled by the Jacobian of the axis change."
                        if native.get("spectral_density") else "intensities are carried over unchanged."))
    return lines


def select_params(native, varying):
    """Most meaningful recorded parameters: the ones that distinguish the fixture first."""
    if not native:
        return [], 0
    ordered = sorted(
        native,
        key=lambda name: (
            0 if f"param:{name}" in varying else 1,
            PARAM_PRIORITY.index(name) if name in PARAM_PRIORITY else 99,
            name,
        ),
    )
    shown = ordered[:6]
    return [[param_name(name), value_text(native[name], name)] for name in shown], len(ordered) - len(shown)


def build_method(method, scopes, native_settings, anchors=None):
    """Labels for the fixtures of one method.

    ``scopes`` maps scenario -> (sha256, evidence); ``native_settings`` maps scenario -> native params.
    """
    entries = {}
    for scenario, (sha, ev) in scopes.items():
        native = native_settings.get(scenario)
        core, details, design = build_entry(method, scenario, ev, native, anchors)
        entries[scenario] = {"sha": sha, "core": core, "details": details, "design": design, "ev": ev, "native": native}
    disambiguate(entries)
    result = {}
    for scenario, entry in entries.items():
        ev, design, native = entry["ev"], entry["design"], entry["native"]
        params, more = select_params(native, entry.get("varying", []))
        result[scenario] = {
            "sha256": entry["sha"],
            "name": entry["name"],
            "operation": ev["operation"] or "prediction",
            "shape": role_rows(ev),
            "data": type_facts(ev, design),
            "params": params,
            "more_params": more,
            "purpose": purpose_lines(method, scenario, ev, design, native, entry.get("varying", [])),
        }
    return result
