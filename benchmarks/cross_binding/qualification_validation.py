# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Numerical acceptance from the arrays observed in a qualification run."""

import math

import numpy as np

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.conditioning_budget import QUALIFIER, conditioning_budget
from benchmarks.parity_timing._comparator import rms

POLICY = "nirs4all-methods.output-budgets.v1"
COORDINATES = (
    "sample_ids",
    "axis",
    "axis_unit",
    "selected_axis",
    "selected_axis_unit",
    "selected_columns",
)
DISCRETE_METRICS = {
    "membership differences",
    "order differences",
    "Selected column differences",
    "Different class labels",
    "Partition or condensed tree mismatches",
    "Nonfinite output mismatches",
}
def budget(
    actual, expected, *, exact=False, single_precision=False, tolerances=None,
):
    """Return the worst elementwise error as a fraction of its allowed error."""
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape:
        raise ValueError(f"Different output shapes: {a.shape} and {b.shape}")
    if a.dtype.kind in "biu" and b.dtype.kind in "biu":
        mismatches = np.count_nonzero(a != b)
        return {
            **exact_budget(mismatches == 0, "exact"),
            "relative_error": float(mismatches / a.size) if a.size else 0.0,
            "relative_metric": "mismatch fraction",
        }
    a, b = a.astype(np.float64), b.astype(np.float64)
    if not b.size or not np.isfinite(b).any():
        raise ValueError("Empty or entirely non-finite output")
    finite = np.isfinite(b)
    if not np.array_equal(np.isfinite(a), finite) or not np.array_equal(
        a[~finite], b[~finite], equal_nan=True
    ):
        raise ValueError("Different missing or non-finite output values")
    if exact:
        word = np.uint32 if single_precision else np.uint64
        storage = np.float32 if single_precision else np.float64
        return exact_budget(
            np.array_equal(
                a[finite].astype(storage).view(word),
                b[finite].astype(storage).view(word),
            ),
            "bitwise",
        )
    a, b = a[finite], b[finite]
    if tolerances is None:
        tolerances = (5e-7, 1e-6) if single_precision else (1e-12, 1e-10)
    atol, rtol = tolerances
    with np.errstate(over="ignore", invalid="ignore"):
        diff = np.abs(a - b)
        ratio = float((diff / (atol + rtol * np.abs(b))).max(initial=0))
    result = {"rule": "absolute-relative", "atol": atol, "rtol": rtol}
    result["agrees_1e12"] = bool(np.all(diff <= 1e-12 + 1e-12 * np.abs(b)))
    error, scale = (rms(diff), rms(b)) if b.size else (0.0, 0.0)
    result["max_abs_diff"] = finite_score(float(diff.max(initial=0)))
    if error and scale <= atol:
        result["relative_unavailable"] = "Reference RMS at or below absolute tolerance"
    elif error == 0 or scale > 0:
        relative = finite_score(error / scale if error else 0.0)
        if relative is not None:
            result.update(relative_error=relative, relative_metric="relative RMS")
    return {
        **result,
        "score": finite_score(ratio),
        "within_budget": math.isfinite(ratio) and ratio <= 1,
    }


def finite_score(score):
    return score if math.isfinite(score) else None


def exact_budget(passed, rule):
    return {
        "rule": rule,
        "score": 0.0 if passed else None,
        "within_budget": bool(passed),
    }


def declared_budget(edge):
    """Keep the original typed comparator for statistical or structural evidence."""
    limit = edge.get("atol")
    result = {
        "rule": "declared",
        "score": None,
        "within_budget": edge["status"] == "pass",
    }
    if limit is not None:
        result["atol"] = limit
    return result


def observation_fields(output):
    if isinstance(output, list):
        return {value["name"]: value for value in output}
    if "fields" in output:
        return {
            name: {**value, "sample_ids": output.get("field_sample_ids", {}).get(name)}
            for name, value in output["fields"].items()
        }
    if "linear_risk" in output:
        return {"linear_risk": {**output, "values": output["linear_risk"]}}
    return {output.get("name", "values"): output}


def field_pair(left, right, metric):
    if (
        isinstance(left, dict)
        and isinstance(right, dict)
        and left.get("operation") == right.get("operation")
        and left.get("operation")
        in {"pca", "pca_resolved", "summary", "factor_association"}
        and left.get("comparison_tolerance") is None
        and right.get("comparison_tolerance") is None
    ):
        from benchmarks.cross_binding.diagnostics_live_evidence import comparison_fields
        from benchmarks.cross_binding.pipeline_qualification import diagnostic_fields

        arrays = comparison_fields(
            left["operation"], diagnostic_fields(left), diagnostic_fields(right)
        )
        field = metric.split(" · ", 1)[0]
        if all(field in block for block in arrays):
            return [
                {"values": block[field], "dtype": block[field].dtype.name}
                for block in arrays
            ]
    fields = [observation_fields(output) for output in (left, right)]
    if metric.startswith("Linear risk score"):
        field = "linear_risk"
    elif metric in ("Mixed target absolute error", "Parent weight absolute error"):
        field = "y" if metric.startswith("Mixed target") else "parent_weights"
        return [
            {
                **output,
                "values": output[field],
                "dtype": output.get("dtype") if field == "y" else "float64",
            }
            for output in (left, right)
        ]
    elif metric.startswith("Maximum absolute error · "):
        field = metric.split(" · ", 1)[1]
    else:
        field = metric.split(" · ", 1)[0].removesuffix(" absolute error")
    if all(field in block for block in fields):
        return [block[field] for block in fields]
    if all(len(block) == 1 for block in fields):
        return [next(iter(block.values())) for block in fields]
    return None


def warning_justification(method, profile, metric, validation, reference_id, convergence=None):
    """Return a reviewed exception for this reference, profile, field and observed error."""
    delta = validation.get("max_abs_diff")
    if validation.get("rule") != "absolute-relative" or delta is None or validation.get("score") is None:
        return None
    for warning in reference_model.declaration(method).get("justified_warnings", ()):
        limits = warning.get("convergence_limits")
        if limits and not valid_convergence(convergence, limits):
            continue
        if (
            warning["reference_id"] == reference_id
            and profile in warning["profiles"]
            and (metric in warning["metrics"] or metric.split(" · ", 1)[0] in warning["metrics"])
            and delta <= warning["max_abs_diff"]
        ):
            return warning
    return None


def valid_convergence(evidence, limits):
    if isinstance(evidence, list):
        return bool(evidence) and all(valid_convergence(band, limits) for band in evidence)
    if not evidence or evidence.keys() != {"native", "reference"} or not all(evidence.values()):
        return False
    size = len(evidence["native"]["variance_score"])
    return size >= 2 and all(
        len(arm["variance_score"]) == size
        and all(abs(score) <= limits["variance_score_inf"] for score in arm["variance_score"])
        for arm in evidence.values()
    ) and abs(evidence["native"]["log_likelihood"] - evidence["reference"]["log_likelihood"]) <= limits["log_likelihood_delta"]


def convergence_record(layout, native, reference):
    """Optimizer certificates of both arms, as the method declares them.

    ``per-run``: one ``convergence`` record per arm; ``per-band``: one record per
    interval band, paired in order.
    """
    if layout == "per-run":
        return {"native": native.get("convergence"), "reference": reference.get("convergence")}
    native_bands = native.get("convergence", []) if isinstance(native, dict) else []
    reference_bands = reference.get("convergence", []) if isinstance(reference, dict) else []
    if native_bands and len(native_bands) == len(reference_bands):
        return [{"native": n, "reference": r} for n, r in zip(native_bands, reference_bands, strict=True)]
    return None


def qualified_edge(edge, left, right, *, method=None, profile=None):
    """Apply the output contract, strict budget and declared scientific exceptions."""
    status = edge["status"]
    metric = edge.get("metric", "Maximum absolute error")
    name = metric.split(" · ", 1)[0]
    primary = right.get("role") == "reference" and right.get("reference_role") == reference_model.PRIMARY
    declared = reference_model.declaration(method)
    conditioning = (
        declared.get("conditioning") if primary and left.get("role") == "native" else None
    )
    upstream = edge.get("validation", {})
    try:
        if upstream.get("rule") == "output-contract":
            raise ValueError(upstream.get("reason") or edge.get("reason") or "Output contract violation")
        typed = next(
            (item for item in declared.get("declared_comparators", ()) if item["metric"] in metric),
            None,
        )
        if (name in DISCRETE_METRICS or name == "degrees_and_label_counts") and edge.get("atol") == 0:
            result = exact_budget(edge.get("delta") == 0, "exact")
        elif typed:
            result = declared_budget(edge)
            if typed["relative"]:
                relative = score_output(edge, left, right, metric)
                result.update(
                    {
                        key: value
                        for key, value in relative.items()
                        if key.startswith("relative_") or key in {"agrees_1e12", "max_abs_diff"}
                    }
                )
        else:
            result = score_output(
                edge, left, right, metric, method=method, conditioning=conditioning
            )
            if status == "fail" and not conditioning and not declared.get("rescore_upstream_failures"):
                # Preserve failures of upstream semantic checks after checking the arrays.
                result["within_budget"] = False
    except (KeyError, TypeError, ValueError) as error:
        result = {**exact_budget(False, "output-contract"), "reason": str(error)}
    convergence = None
    evidence = declared.get("convergence_evidence")
    if (
        primary and result["rule"] == "absolute-relative" and evidence
        and right.get("reference_id") in evidence.get("reference_ids", (right.get("reference_id"),))
    ):
        convergence = convergence_record(evidence["layout"], left["output"], right["output"])
        if convergence is not None:
            result["convergence"] = convergence
    if conditioning:
        result["ratio"] = result["score"]
        result.setdefault("tol_cond", None)
    if result["rule"] == "output-contract":
        verdict = "fail"
    elif status == "measured":
        return {**edge, "validation": {"rule": "measurement-only"}}
    elif result["within_budget"]:
        verdict = "pass"
    elif (
        result.get("tol_cond") is not None
        and result.get("max_abs_diff") is not None
        and result["max_abs_diff"] <= result["tol_cond"]
    ):
        verdict = "pass"
        result["qualifier"] = QUALIFIER
    elif primary and (warning := warning_justification(
        method, profile, metric, result, right.get("reference_id"), convergence,
    )):
        verdict = "warning"
        result["justified_warning"] = warning
    else:
        verdict = "fail"
    reason = None if result.get("qualifier") == QUALIFIER else edge.get("reason")
    if verdict == "fail":
        reason = (
            result.get("reason")
            or reason
            or "The output exceeds the declared numerical budget."
        )
    if (
        "relative_error" not in result and "relative_unavailable" not in result
        and result["within_budget"] and edge.get("delta") == 0
    ):
        result.update(
            relative_error=0.0,
            relative_metric="mismatch fraction" if result["rule"] in {"exact", "bitwise"} else "relative RMS",
        )
    return {**edge, "status": verdict, "reason": reason, "validation": result}


def reference_pair_edge(left, right, metric):
    """Measure two references against each other on one metric, at the equivalence budget.

    The result is a measurement: it never decides a verdict. Outputs that cannot be
    aligned on the metric's field are reported as not comparable.
    """
    from benchmarks.cross_binding.reference_model import equivalence_budget

    edge = {"metric": metric, "status": "measured", "atol": equivalence_budget()[0]}
    pair = None
    if isinstance(left["output"], (dict, list)) and isinstance(right["output"], (dict, list)):
        try:
            pair = field_pair(left["output"], right["output"], metric)
        except (KeyError, TypeError, ValueError):
            pair = None
    if pair is None or not all(isinstance(block, dict) and "values" in block for block in pair):
        return {**edge, "delta": None, "reason": "The two references report this metric on different outputs.",
                "validation": {"rule": "measurement-only"}}
    a, b = (np.asarray(block["values"]) for block in pair)
    try:
        for key in COORDINATES:
            if key in pair[0] and key in pair[1] and pair[0][key] != pair[1][key]:
                raise ValueError(f"Different output coordinates: {key}")
        validation = budget(a, b, tolerances=equivalence_budget())
        finite = np.isfinite(a.astype(np.float64)) & np.isfinite(b.astype(np.float64))
        delta = float(np.max(np.abs(a.astype(np.float64)[finite] - b.astype(np.float64)[finite]), initial=0))
    except (TypeError, ValueError) as error:
        return {**edge, "delta": None, "reason": str(error),
                "validation": {**exact_budget(False, "output-contract"), "reason": str(error)}}
    return {**edge, "delta": delta, "reason": None, "validation": validation}


def score_output(edge, left, right, metric, *, method=None, conditioning=None):
    # Secondary edges list the external arm first. Keep its values as the
    # denominator of the relative tolerance, as for primary references.
    if left.get("role") == "reference" and right.get("role") == "native":
        left, right = right, left
    actual, expected = left["output"], right["output"]
    if metric == "Maximum fold relative RMSE":
        folds = [output.get("folds", ()) for output in (actual, expected)]
        if not folds[0] or len(folds[0]) != len(folds[1]):
            raise ValueError("Different calibration fold counts")
        scores = []
        for a, b in zip(*folds, strict=True):
            if a["sample_ids"] != b["sample_ids"]:
                raise ValueError("Different calibration fold identities")
            scores.append(budget(a["values"], b["values"]))
        peak = max(
            scores,
            key=lambda score: math.inf if score["score"] is None else score["score"],
        )
        peak = {key: value for key, value in peak.items() if not key.startswith("relative_")}
        peak["agrees_1e12"] = all(
            score.get("agrees_1e12", score["within_budget"]) for score in scores
        )
        peak["max_abs_diff"] = max(score["max_abs_diff"] for score in scores)
        relative = [score["relative_error"] for score in scores if "relative_error" in score]
        unavailable = [score for score in scores if "relative_unavailable" in score]
        if relative and len(relative) + len(unavailable) == len(scores):
            peak.update(
                relative_error=max(relative),
                relative_metric="maximum fold relative RMS",
            )
        elif len(unavailable) == len(scores):
            peak["relative_unavailable"] = unavailable[0]["relative_unavailable"]
        return peak
    if not isinstance(actual, (dict, list)) or not isinstance(expected, (dict, list)):
        raise ValueError("Missing observed output")  # noqa: TRY004 - an output-contract failure
    if isinstance(actual, dict) and isinstance(expected, dict):
        for key in ("name", "kind", "operation", "parent_ids", "origin_ids", "field_sample_ids"):
            if key in actual and key in expected and actual[key] != expected[key]:
                raise ValueError(f"Different output coordinates: {key}")
    pair = field_pair(actual, expected, metric)
    if pair is None:
        raise ValueError(f"Compared output field not found for {metric}")
    a, b = pair
    if "shape" in a and "shape" in b and tuple(a["shape"]) != tuple(b["shape"]):
        raise ValueError(f"Different declared output dimensions for {metric}")
    has_lineage = any(key in a and key in b for key in ("parent_ids", "origin_ids"))
    for key in COORDINATES:
        if key == "sample_ids" and has_lineage:
            continue
        if key in a and key in b and a[key] != b[key]:
            raise ValueError(f"Different output coordinates: {key}")
    if "values" not in a or "values" not in b:
        raise ValueError(f"Missing output values for {metric}")
    formats = [block.get("dtype") for block in pair]
    single = all(fmt in {"float32", "<f4", "f32"} for fmt in formats)
    left_binary, right_binary = map(library_digest, (left, right))
    exact = (
        left["role"] == "binding"
        and left_binary is not None
        and left_binary == right_binary
        and formats[0] is not None
        and formats[0] == formats[1]
        and edge.get("atol") == 0
    )
    result = budget(
        a["values"],
        b["values"],
        exact=exact,
        single_precision=single,
        tolerances=reference_model.equivalence_budget() if conditioning else None,
    )
    if conditioning and result["rule"] == "absolute-relative":
        result.update(conditioning_budget(method, conditioning, left, a, b))
    return result


def library_digest(run):
    runtime = run.get("runtime", {})
    return (
        run.get("native_library_sha256")
        or runtime.get("native_library_sha256")
        or runtime.get("native_sha256")
    )
