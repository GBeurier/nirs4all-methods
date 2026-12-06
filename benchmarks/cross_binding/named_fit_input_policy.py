# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Which archived Python SDK operands the Core WASM named fit-input route may take, and from where.

This module is the single owner of the named operand policy of the harness. The runner
(``run_archived_wasm_named_predictions``) only orchestrates around ``named_plan``.

Every operand is read from the archive and none is inferred:

* ``blocks`` and ``feature_groups`` move from the archived learner params to the fit inputs
  only where the executing Methods manifest declares them as a consumed fit input and not as
  a param.
* ``sample_weight`` is what the archived final estimator received, as recovered by the
  verified Python SDK refit replay (``archived_refit_sample_weight``): the clean pinned SDK
  and library rerun the case and must reproduce its archived effective inputs and
  predictions. The weights are not recomputed from sample identities.
* ``X_target`` is the archived ``target_domain`` calibration sidecar.
* JSON null spectra become NaN only under the archived ``na_policy: ignore``.

Anything else is a ``named_input_capability_gap`` with its reason. The JavaScript side
(``named_fit_inputs.mjs``) re-derives the operands from the sealed recipe and dataset alone in
a fresh process; it is deliberately a second implementation of the same rules, so the replay
check ``recipe == plan["recipe"]`` and the fit-input fingerprints compare two derivations.
"""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding import run_archived_wasm_predictions as baseline
from benchmarks.cross_binding import run_prediction_qualification
from benchmarks.cross_binding.pipeline_qualification import prediction_runtime_identity
from benchmarks.cross_binding.run_archived_wasm_transforms import sha

# The recipe profile of a sealed named-input run; named_fit_inputs.mjs states the same value.
NAMED_PROFILE = "archived-python-sdk-named-fit-inputs-v1"
GAP = "named_input_capability_gap"
# Archived learner params that are Methods fit inputs, with the manifest input that consumes them.
PARAM_FIT_INPUTS = {"blocks": "blocks", "feature_groups": "feature_groups"}
WEIGHT_POLICY = {
    "mode": "equal_sample_influence",
    "strict_weight_support": True,
    "allowed_fallbacks": [],
}
RECIPE_KEYS = {
    "language",
    "engine",
    "compute_dtype",
    "pipeline",
    "fit_influence",
    "na_policy",
    "target_domain",
}


class Refusal(Exception):
    """The archive needs an operand that the named route cannot take from the archive."""


def consumed(entry: dict, name: str) -> bool:
    """Whether the manifest entry reads the fit input, as required or optional."""
    return entry["inputs"].get(name) in ("required", "optional")


def moved_params(method: str, entry: dict, params: dict) -> tuple[dict, dict]:
    """Split the archived learner params into those the method declares and the fit inputs they name."""
    declared = {param["name"] for param in entry["params"]}
    named = {}
    for name, input_name in PARAM_FIT_INPUTS.items():
        if name in params and name not in declared:
            if not consumed(entry, input_name):
                raise Refusal(
                    f"the archived param {name} is neither a {method} param nor a consumed fit input"
                )
            named[name] = params.pop(name)
    if unknown := sorted(set(params) - declared):
        raise Refusal(f"archived params {unknown} are not in the manifest")
    return params, named


def archived_weights(
    entry: dict, influence: dict, source: dict, data: dict
) -> tuple[list[float], dict]:
    """Return the sample weights that the archived estimator received, with the refit attestation."""
    if influence != WEIGHT_POLICY or not consumed(entry, "sample_weight"):
        raise Refusal(f"unsupported fit influence {influence}")
    weights, attestation = run_prediction_qualification.archived_refit_sample_weight(
        source, data
    )
    return [float(weight) for weight in weights], attestation


def require_archived_inputs(method: str, entry: dict, named: dict) -> None:
    """Refuse a method that requires a fit input (besides y) that the archive did not supply."""
    supplied = {"target_domain" if name == "X_target" else name for name in named}
    if missing := sorted(
        name
        for name, level in entry["inputs"].items()
        if name != "y" and level == "required" and name not in supplied
    ):
        raise Refusal(
            f"{method} requires the unarchived {', '.join(missing)} fit input"
        )


def fit_operands(
    method: str, entry: dict, learner: dict, source: dict, data: dict
) -> tuple[dict, dict, dict | None]:
    """Return the learner params, the named fit inputs and the weight attestation that the archive yields."""
    recipe = source["recipe"]
    if "regressor" not in entry["roles"] or "predict" not in entry["capabilities"]:
        raise Refusal(f"{method} is not a predicting regressor")
    params, named = moved_params(method, entry, dict(learner.get("params") or {}))
    attestation = None
    if (influence := recipe.get("fit_influence")) is not None:
        named["sample_weight"], attestation = archived_weights(
            entry, influence, source, data
        )
    if (domain := recipe.get("target_domain")) is not None:
        if (
            domain != "calibration_sidecar"
            or "target_domain" not in data
            or not consumed(entry, "target_domain")
        ):
            raise Refusal(f"no archived {domain} target-domain sidecar")
        named["X_target"] = "target_domain"
    elif "target_domain" in data:
        raise ValueError(
            "The dataset carries a target domain that the recipe does not use"
        )
    if (policy := recipe.get("na_policy")) not in (None, "ignore"):
        raise Refusal(f"unsupported missing-value policy {policy}")
    require_archived_inputs(method, entry, named)
    return params, named, attestation


def check_missing_values(arrays: dict, policy: str | None) -> None:
    """Require missing spectra exactly when the archive declares ``na_policy: ignore``."""
    spectra = np.concatenate([arrays["x_train"].ravel(), arrays["x_eval"].ravel()])
    if (
        np.isinf(spectra).any()
        or not np.isfinite(arrays["y_train"]).all()
        or bool(np.isnan(spectra).any()) != (policy == "ignore")
    ):
        raise ValueError(
            "Missing values must occur exactly when the archive declares na_policy ignore"
        )


def fit_input_fingerprints(named: dict, data: dict, columns: int) -> dict[str, str]:
    """Fingerprint each named fit input as raw binary64, after checking the target-domain sidecar."""
    hashes = {
        name: sha(np.asarray(values, dtype="<f8").tobytes())
        for name, values in named.items()
        if name != "X_target"
    }
    if "X_target" in named:
        target = np.asarray(data["target_domain"]["x"], dtype="<f8")
        if (
            target.ndim != 2
            or target.shape[1] != columns
            or not np.isfinite(target).all()
            or not np.array_equal(target.astype("<f4").astype("<f8"), target)
        ):
            raise ValueError(
                "The target-domain sidecar is not finite binary32 rows of the fit width"
            )
        hashes["X_target"] = sha(target.tobytes())
    return hashes


def named_plan(
    method: str, source: dict, data: dict, manifest: dict, roles: dict, revision: str,
    sdk_runtime: dict | None = None,
):
    """Return a gap name, or None, with the named-input recipe and operands of one archived case."""
    recipe = source["recipe"]
    runtime = prediction_runtime_identity(source["run"]["runtime"])
    learner = baseline.archived_final_fit(method, source, roles)
    if set(recipe) - RECIPE_KEYS:
        raise ValueError(
            "Expected the archived final fit of one Methods role after fold selection"
        )
    if runtime.get("library_revision") != revision:
        return "other_revision", {"library_revision": runtime.get("library_revision")}
    try:
        params, named, attestation = fit_operands(
            method, manifest[method], learner, source, data
        )
    except Refusal as refusal:
        return GAP, {"reason": str(refusal)}
    arrays, effective, refit = baseline.attested_estimator_inputs(source, data, sdk_runtime)
    policy = recipe.get("na_policy")
    check_missing_values(arrays, policy)
    fit_hashes = fit_input_fingerprints(named, data, arrays["x_train"].shape[1])
    host_recipe = {
        "language": "JavaScript",
        "inputProfile": NAMED_PROFILE,
        "pipeline": [{"class": f"n4m:{method}", "params": params}],
        "fit_inputs": named,
        **({"na_policy": "ignore"} if policy == "ignore" else {}),
    }
    return None, {
        "recipe": host_recipe,
        "arrays": arrays,
        "effective": effective,
        "fit_hashes": fit_hashes,
        "attestation": attestation,
        "refit": refit,
        "learner": learner,
    }
