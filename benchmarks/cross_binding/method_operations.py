# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Operations of one public Method id, the comparators that support each, and the proof of what a scope ran.

A catalog Method id can group separate, established C ABI operations. ``selection.interval``
(``catalog/methods/selection.interval.yaml``) holds two of them. They keep their symbols and their Method id; they
compute different things, so a stock package that supports one says nothing about the other:

``interval_generator``
    ``n4m_feature_selection_interval_generator_*`` (Python ``n4m.roles.IntervalGenerator``). A transform: it cuts the
    spectrum into half-open bands of ``interval_size`` columns every ``step`` columns, truncates the last band and
    concatenates every band in order. It reads no response, scores nothing and selects nothing. Its independent
    reference is NumPy concatenation of the ordered slices.

``interval_select``
    ``n4m_feature_selection_interval_select`` (registry cell ``interval_select``). A supervised selector: it scans
    fixed-width windows, fits PLS on each with cross-validation on the response and returns the band of lowest pooled
    held-out error. Its comparators are the cross-validated interval selectors ``mdatools::ipls`` and ``pls::simpls.fit``.

Each operation also names the generic Methods role that runs it (``role_method``): ``interval_generator`` is the
transformer role ``selection.interval`` itself; ``interval_select`` is the selector role ``selection.interval_select``,
a role-only Method id that declares no symbol (``n4m_feature_selection_interval_select`` stays with
``selection.interval``, so the card's ABI partition above is unchanged). The selector role takes the archived operand
parameters verbatim (``n_components``, ``interval_width``, ``interval_step``), reads the archived fold vector as its
``fold_ids`` fit input and otherwise ``cv`` contiguous folds of ``n // cv`` rows, the last absorbing the remainder.

``proven_operation`` decides which one a scope ran, from its primary archive only: a live SDK pipeline run of the Methods
binding whose digest-verified recipe holds the operation's exact pipeline step, under the operation's own comparison
protocol. A label, a scope name, an archive path, a substring or the absence of another archive proves nothing. Whatever
is not proven stays required.

``COMPARATORS`` declares which operations each third-party package supports. The release matrix excuses a declared
comparator only on a scope whose proven operation it does not support.
"""

from __future__ import annotations

SELECTION_PROTOCOL = "python-sdk-supervised-selection-v1"
FEATURE_PROTOCOL = "python-sdk-feature-output-v1"
CALIBRATION_PROTOCOL = "python-sdk-calibration-output-v1"
DIAGNOSTIC_PROTOCOL = "python-sdk-diagnostics-v1"
SPECTRAL_PROTOCOL = "python-sdk-spectra-v1"
AREA_NORMALIZATION = "preprocessing.scatter.area_normalization"
NORMALIZE = "preprocessing.scaling.normalize"
ENCODING = "preprocessing.feature_selection.spectral_encoding"
SO_PLS = "models.multiblock.so_pls"
AREA_RULES = {
    "sum": ("Divide by the signed sum of the spectral channels.", "numpy.sum"),
    "abs_sum": ("Divide by the sum of absolute channel values.", "numpy.abs + numpy.sum"),
    "trapz": ("Divide by the unit-spacing trapezoidal integral.", "numpy.trapezoid"),
}
PREFLIGHT = "diagnostics.preflight_qualification"
PREFLIGHT_OPERATIONS = {
    "pca": ("PCA scores and loadings", ("pca_compute",), "numpy.linalg.svd"),
    "pca_resolved": ("PCA scores, loadings and resolution", ("pca_compute_resolved",), "numpy.linalg.svd"),
    "repeatability": ("Pooled within-group repeatability", ("repeatability_compute",), "One-way ANOVA and pooled variance"),
    "summary": ("Masked finite-value summary", ("summary_compute",), "Masked NumPy moments and linear quantiles"),
    "neighbors_and_contrast": (
        "Nearest neighbours and local target contrast", ("nearest_neighbors", "local_contrast"),
        "SciPy distances and NumPy local contrast",
    ),
    "noise_proxy": ("Bandwise noise proxy", ("noise_proxy_compute",), "Savitzky–Golay residuals and masked RMS"),
    "grouped_snv": ("Group-wise standard normal variate", ("snv_compute",), "Row SNV and group means"),
    "tolerance_pairs": ("Pairs inside a distance tolerance", ("pairs_within_tolerance",), "Distance tolerance predicate"),
    "factor_association": (
        "Factor association and permutation test", ("factor_association",), "ANOVA or contingency test and PCG64 permutations",
    ),
}

OPERATIONS = {
    "selection.interval": {
        "interval_generator": {
            "role_method": "selection.interval",
            "abi": (
                "n4m_feature_selection_interval_generator_create",
                "n4m_feature_selection_interval_generator_destroy",
                "n4m_feature_selection_interval_generator_fit",
                "n4m_feature_selection_interval_generator_is_fitted",
                "n4m_feature_selection_interval_generator_output_cols",
                "n4m_feature_selection_interval_generator_transform",
            ),
            "summary": ("Transform: ordered interval slicing. Half-open bands of interval_size columns every step "
                        "columns, the last band truncated, concatenated in order. It reads no response, scores no "
                        "interval and selects none."),
            "protocol": FEATURE_PROTOCOL,
            "output_kind": "spectra",
            "step": {"id": "transform", "operator": "n4m.roles.IntervalGenerator"},
            "profile": None,
            "reference": "numpy.concatenate (ordered interval slices)",
        },
        "interval_select": {
            "role_method": "selection.interval_select",
            "abi": ("n4m_feature_selection_interval_select",),
            "summary": ("Supervised selector: fixed-width windows scored by the pooled cross-validated PLS error "
                        "against the response; the band of lowest error is returned."),
            "protocol": SELECTION_PROTOCOL,
            "output_kind": "selection",
            "step": {"id": "test", "kind": "selector", "method": "selection.interval", "registry_id": "interval_select",
                     "operator": "n4m.feature_selection.Selector(interval_select)", "operand": "binding"},
            "profile": SELECTION_PROTOCOL,
            "reference": "pls::simpls.fit",
        },
    },
    PREFLIGHT: {
        entry: {
            "role_method": PREFLIGHT,
            "abi": tuple(f"n4m_preflight_{symbol}" for symbol in symbols),
            "summary": summary,
            "protocol": DIAGNOSTIC_PROTOCOL,
            "output_kind": "diagnostics",
            "step": {"id": "diagnostic", "kind": "operator", "operator": "qualification_diagnostic",
                     "implementation": "Methods Python binding", "entry": entry},
            "profile": DIAGNOSTIC_PROTOCOL,
            "reference": reference,
        }
        for entry, (summary, symbols, reference) in PREFLIGHT_OPERATIONS.items()
    },
    AREA_NORMALIZATION: {
        rule: {
            "role_method": AREA_NORMALIZATION,
            "abi": tuple(f"n4m_transform_area_normalization_{call}" for call in ("create", "destroy", "transform")),
            "summary": summary,
            "protocol": SPECTRAL_PROTOCOL,
            "output_kind": "spectra",
            "step": {"id": "transform", "operator": "n4m.roles.AreaNormalization", "params": {"method": rule}},
            "profile": None,
            "reference": reference,
        }
        for rule, (summary, reference) in AREA_RULES.items()
    },
    NORMALIZE: {
        "calibration_minmax": {
            "role_method": NORMALIZE,
            "abi": ("n4m_transform_normalize_create", "n4m_transform_normalize_transform"),
            "summary": "Fit column extrema and transform held-out columns to the requested affine bounds.",
            "protocol": SPECTRAL_PROTOCOL,
            "output_kind": "spectra",
            "step": {"id": "transform", "operator": "n4m.roles.Normalize",
                     "params": {"feature_min": -1, "feature_max": 2}},
            "profile": None,
            "reference": "sklearn.preprocessing.MinMaxScaler",
        },
        "calibration_column_l2": {
            "role_method": NORMALIZE,
            "abi": ("n4m_transform_normalize_create", "n4m_transform_normalize_transform"),
            "summary": "Scale held-out columns by their frozen calibration L2 norms, with zero columns handled explicitly.",
            "protocol": SPECTRAL_PROTOCOL,
            "output_kind": "spectra",
            "step": {"id": "transform", "operator": "n4m.roles.Normalize",
                     "params": {"feature_min": -1, "feature_max": 1}},
            "profile": None,
            "reference": "numpy.linalg.norm",
        },
    },
    ENCODING: {
        name: {
            "role_method": ENCODING,
            "abi": ("n4m_decomposition_spectral_create", "n4m_decomposition_spectral_fit",
                    "n4m_decomposition_spectral_transform"),
            "summary": summary,
            "protocol": FEATURE_PROTOCOL,
            "output_kind": "spectra",
            "step": {"id": "domain-transform", "operator": f"n4m.decomposition.{symbol}",
                     "kind": "qualification_in_memory_encoding", "method": ENCODING,
                     "controller": "qualification_in_memory_encoding"},
            "profile": None,
            "reference": reference,
        }
        for name, symbol, summary, reference in (
            ("lvse", "LVSE", "Unconstrained SVD scores in independently standardized spectral windows.",
             "numpy.linalg.svd"),
            ("gcu", "GCU", "Held-out nonnegative codes in the fixed training basis.",
             "sklearn.decomposition.NMF"),
        )
    },
    SO_PLS: {
        name: {
            "role_method": SO_PLS,
            "abi": ("n4m_estimators_so_pls_fit",),
            "summary": summary,
            "protocol": protocol,
            "output_kind": "spectra",
            "step": {"id": "observer", "operator": symbol, "operation": name},
            "profile": None,
            "reference": reference,
        }
        for name, symbol, summary, protocol, reference in (
            ("calibration_fitted", "pls4all.so_pls_fit", "Fitted calibration values at the full component slice.",
             CALIBRATION_PROTOCOL, "multiblock::sopls"),
            ("heldout_predict", "n4m.roles.SOPLS", "Predict separate rows with the frozen sequential block model.",
             FEATURE_PROTOCOL, "multiblock::predict.sopls"),
        )
    },
}

COMPARATORS = {
    "selection.interval": {
        "python:numpy": {
            "callable": "numpy.concatenate",
            "operations": ("interval_generator",),
            "supports": "Ordered concatenation of the requested slices, without scoring windows against a response.",
        },
        "r:mdatools": {
            "callable": "mdatools::ipls",
            "operations": ("interval_select",),
            "supports": ("Cross-validated forward iPLS on Venetian-blinds segments against the response; it can "
                         "return a union of windows. It supports interval_select only: it neither slices intervals "
                         "in order nor runs without a response."),
        },
        "r:pls": {
            "callable": "pls::simpls.fit",
            "operations": ("interval_select",),
            "supports": ("Independent SIMPLS fits per window on identical contiguous folds against the response; the "
                         "first minimum of pooled held-out error selects one band. It supports interval_select only: "
                         "it neither slices intervals in order nor runs without a response."),
        },
    },
    PREFLIGHT: {
        "python:numpy": {
            "callable": "numpy.linalg.svd",
            "operations": ("pca", "pca_resolved"),
            "supports": "The centered-SVD reference of the two Preflight PCA operations.",
        },
    },
    AREA_NORMALIZATION: {
        "python:scipy": {
            "callable": "scipy.integrate.trapezoid", "operations": ("trapz",),
            "supports": "Trapezoidal integration on a regular grid with half weight at each endpoint.",
        },
    },
    NORMALIZE: {
        "python:scikit-learn": {
            "callable": "sklearn.preprocessing.MinMaxScaler", "operations": ("calibration_minmax",),
            "supports": "Fit column extrema and affine bounds. Normalizer scales each input row independently.",
        },
    },
    ENCODING: {
        "python:numpy": {
            "callable": "numpy.linalg.svd", "operations": ("lvse",),
            "supports": "The window score reference uses unconstrained singular vectors.",
        },
        "python:scikit-learn": {
            "callable": "sklearn.decomposition.NMF", "operations": ("gcu",),
            "supports": "The nonnegative code reference uses a fitted coordinate-descent basis.",
        },
    },
    SO_PLS: {
        "python:numpy": {
            "callable": "NumPy rank-one sequential block reconstruction", "operations": ("heldout_predict",),
            "supports": "The independent NumPy recipe is for held-out predictions of rank-one blocks.",
        },
    },
}


def describe() -> dict:
    """The operation boundary of every declared Method id, as published in the release matrix."""
    return {
        method: {
            "operations": {
                name: {
                    "role_method": operation["role_method"],
                    "abi": list(operation["abi"]),
                    "summary": operation["summary"],
                    "protocol": operation["protocol"],
                    "recipe_step": dict(operation["step"]),
                    "recipe_profile": operation["profile"],
                    "independent_reference": operation["reference"],
                    "comparators": sorted(key for key, row in COMPARATORS.get(method, {}).items()
                                          if name in row["operations"]),
                }
                for name, operation in operations.items()
            },
            "comparators": {
                key: {"callable": row["callable"], "operations": list(row["operations"]), "supports": row["supports"]}
                for key, row in COMPARATORS.get(method, {}).items()
            },
        }
        for method, operations in OPERATIONS.items()
    }


def role_method(method: str, step: dict) -> str:
    """The generic Methods role that runs an archived step: that of the operation whose exact step it is, else the Method id."""
    for operation in OPERATIONS.get(method, {}).values():
        if all(step.get(key) == value for key, value in operation["step"].items()):
            return operation["role_method"]
    return method


def _unproven(reason: str) -> dict:
    return {"name": None, "unproven": reason}


def proven_operation(method: str, protocol: str | None, primary: dict | None, recipe: dict | None) -> dict | None:
    """What a scope is proven to run, ``{"name": ..., "proof": ...}``, or ``{"name": None, "unproven": reason}``.

    ``primary`` is the matrix's record of the scope's primary archive (already read with its manifest digests verified)
    and ``recipe`` that archive's own ``recipe.json``. ``protocol`` is the comparison protocol the scope declares. Every
    comparison is an equality of a typed value. None is returned for a Method id that groups a single operation.
    """
    operations = OPERATIONS.get(method)
    if operations is None:
        return None
    if primary is None or not isinstance(recipe, dict):
        return _unproven("the primary archive is missing or unreadable")
    if primary.get("execution") != "sdk_pipeline" or primary.get("role") != "binding" or primary.get("method") != method:
        return _unproven("the primary archive is not a live SDK pipeline run of the Methods binding of this method")
    pipeline = recipe.get("pipeline")
    if not isinstance(pipeline, list):
        return _unproven("the archived recipe holds no pipeline")
    # An operation is a candidate when exactly one pipeline step equals its declared step. A recipe whose steps equal
    # those of several operations, or repeat one, is ambiguous and proves none.
    steps = {name: [step for step in pipeline if isinstance(step, dict)
                    and all(step.get(key) == value for key, value in operation["step"].items())]
             for name, operation in operations.items()}
    candidates = [name for name, found in steps.items() if found]
    if len(candidates) != 1 or len(steps[candidates[0]]) != 1:
        return _unproven("the archived recipe holds the exact pipeline step of "
                         + (f"{len(candidates)} operations, or repeats it" if candidates else "no declared operation"))
    (name,), (step,) = candidates, steps[candidates[0]]
    if operations[name]["profile"] is not None and recipe.get("profile") != operations[name]["profile"]:
        return _unproven(f"the archived recipe does not carry the {name} profile {operations[name]['profile']!r}")
    if protocol != operations[name]["protocol"]:
        return _unproven(f"the scope's comparison protocol {protocol!r} is not the {name} protocol "
                         f"{operations[name]['protocol']!r}")
    return {"name": name, "proof": {
        "archive": primary["path"], "archive_sha256": primary["sha256"], "protocol": protocol,
        "step": {key: step[key] for key in operations[name]["step"]},
        **({"recipe_profile": recipe["profile"]} if operations[name]["profile"] else {}),
    }}


def excused(method: str, party: str, operation: dict | None) -> dict | None:
    """Why a declared comparator is not applicable to the proven operation of a scope, or None when it stays required.

    A comparator the table does not declare, an operation that is not proven and an operation the comparator supports
    all stay required.
    """
    row = COMPARATORS.get(method, {}).get(party)
    if row is None or not operation or operation.get("name") is None or operation["name"] in row["operations"]:
        return None
    return {
        "reason": "not_applicable", "operation": operation["name"], "comparator": row["callable"],
        "supported_operations": list(row["operations"]),
        "detail": f"{row['callable']} supports {', '.join(row['operations'])}; this scope ran {operation['name']}.",
        "proof": operation["proof"],
    }
