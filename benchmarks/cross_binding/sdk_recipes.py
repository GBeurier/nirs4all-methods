# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Methods whose only execution is an SDK recipe, and the scoped proof the release matrix requires of each one.

A catalog Method id normally names one native operation, and an original method owes the portable C++ run of that
operation as its canonical reference. ``models.ensembles.moment_stack`` does not name one. It is a composition: fold-local
out-of-fold fits of its base models, a refit of each base on all training rows, a Ridge meta-model fitted on the
out-of-fold columns and the terminal combination of the bases' held-out predictions. The owner fits are C ABI calls; the
out-of-fold columns, the held-out projections and the meta solve are host computations. The catalog declares
``c_surface: none`` and no ABI symbol for it, and the estimator manifest does not hold it, so there is no single native
operation for a C++ reference to run.

The maintainer decided to keep it as an SDK recipe. This module is that decision's one declaration. It does not turn the
missing C++ reference into a pass, and it gives no other method an exemption:

* An entry applies to its exact Method id only, and only while the catalog still declares no C ABI operation for it
  (``refusal``). A method that later gains a native role loses the exemption and owes its C++ reference again.
* The exemption removes the method-level canonical C++ obligation and nothing else. Every declared scope must hold its own
  qualifying SDK archive whose recorded recipe step, outputs and partitions are the declared role (``prove_scope``).
  Every route the matrix lists for the method that no archive measures stays missing.
* The routes that existing profiles state are published as declarations (``profiles``). They credit no cell, and the
  absence of an SDK archive on a route never marks that route unsupported.
* Running the owner fits directly in C++ (``constituent_checks``) is honest constituent evidence. It is published beside
  the recipe and never credits a scope, because the out-of-fold columns, the meta solve and the stacked held-out
  prediction are not part of it.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
METHOD = "models.ensembles.moment_stack"
FIXTURE = "parity/fixtures/moment_stack_fixed_roles_v1.json"
FIXTURE_SHA256 = "8845bb7469cf1aa03a2575907901be28b5ef223d4a5c27f7eb376a584bc09a02"
FIXED_PROFILE = "portable_fixed_ridge_pls_roles_v1"
# A fixed-role scope is checked against an independent NumPy reconstruction run as its own SDK pipeline. A default
# scope is checked against the standalone Methods estimator: a conformance control, never an independent reference.
INDEPENDENT = "independent_reference"
STANDALONE = "standalone_owner_conformance"

FIXED_STEP = {"operator": "n4m.ensemble.MomentStack"}
DEFAULT_STEP = {"id": "learner", "method": METHOD, "operator": "n4m._impl.native_sweeps.NativeMomentStackRegressor"}
DEFAULT_OUTPUTS = {"oof_prediction": "fit", "heldout_prediction": "evaluate"}

RECIPES = {
    METHOD: {
        "label": "SDK recipe",
        "category": "original",
        "summary": (
            "MomentStack is a composition, not one native operation. Each scope runs the declared base models "
            "fold by fold, refits them on all training rows and combines their held-out predictions with a Ridge "
            "meta-model, through the SDK. Each scope is checked against its own control."),
        "steps": (
            ("Fit every declared base model on the training rows of each outer fold and keep its out-of-fold "
             "predictions (owner Ridge fit and PLS sweep calls)."),
            "Refit each base model on all training rows.",
            ("Fit the Ridge meta-model on the out-of-fold columns, then combine the refit bases' held-out predictions "
             "(host NumPy; no C ABI call)."),
        ),
        "documentation": (
            {"label": "Method page", "href": "methods/models_ensembles_moment_stack.html"},
            {"label": "Fixed Ridge and PLS recipe", "href": "parity/portable_stack_recipes.html#fixed-ridge-and-pls-recipe"},
        ),
        "fixture": {"path": FIXTURE, "sha256": FIXTURE_SHA256},
        "scopes": {
            "fixed-moment-stack-oof-v1": {
                "role": "fold_local_oof_base_predictions",
                "summary": "Fold-local out-of-fold base columns over the four archived fold ids.",
                "kind": "spectra",
                "protocol": "python-sdk-calibration-output-v1",
                "step": {**FIXED_STEP, "operation": "base_oof"},
                "outputs": {"oof_base_predictions": "fit"},
                "fixture": True,
                "control": {"basis": INDEPENDENT, "operator": "numpy.fixed_moment_stack", "operation": "base_oof"},
            },
            "fixed-moment-stack-heldout-v1": {
                "role": "heldout_stacked_predictions",
                "summary": "Held-out predictions of the stack after the meta-model is fitted on the fixed out-of-fold columns.",
                "kind": "spectra",
                "protocol": "python-sdk-feature-output-v1",
                "step": {**FIXED_STEP, "operation": "heldout_predict"},
                "outputs": {"heldout_response_values": "evaluate"},
                "fixture": True,
                "control": {"basis": INDEPENDENT, "operator": "numpy.fixed_moment_stack", "operation": "heldout_predict"},
            },
            "default-single-response-sdk-v1": {
                "role": "default_stack_single_response",
                "summary": "Default six-head stack, one response: out-of-fold and held-out predictions.",
                "kind": "stack",
                "protocol": "python-sdk-stack-v1",
                "step": DEFAULT_STEP,
                "outputs": DEFAULT_OUTPUTS,
                "fixture": False,
                "responses": 1,
                "control": {"basis": STANDALONE, "operator": DEFAULT_STEP["operator"], "route": "standalone"},
            },
            "default-joint-response-sdk-v1": {
                "role": "default_stack_joint_response",
                "summary": "Default six-head stack, two responses fitted jointly: out-of-fold and held-out predictions.",
                "kind": "stack",
                "protocol": "python-sdk-stack-v1",
                "step": DEFAULT_STEP,
                "outputs": DEFAULT_OUTPUTS,
                "fixture": False,
                "responses": 2,
                "control": {"basis": STANDALONE, "operator": DEFAULT_STEP["operator"], "route": "standalone"},
            },
        },
        # Host routes that existing portable profiles state for the recipe. A statement about the profile, not a covered cell.
        "profiles": {
            FIXED_PROFILE: {
                "scopes": ("fixed-moment-stack-oof-v1", "fixed-moment-stack-heldout-v1"),
                "routes": ("python", "r", "js_wasm", "octave", "rust_linked", "rust_dynamic"),
                "source": "benchmarks/cross_binding/qualify_fixed_stack_roles.py",
            },
            "single": {
                "scopes": ("default-single-response-sdk-v1",),
                "routes": ("cpp", "python", "r", "octave", "rust_linked", "rust_dynamic", "wasm"),
                "source": "scripts/qualify_stack_hosts.py",
            },
            "joint": {
                "scopes": ("default-joint-response-sdk-v1",),
                "routes": ("cpp", "python", "r", "octave", "rust_linked", "rust_dynamic", "wasm"),
                "source": "scripts/qualify_stack_hosts.py",
            },
        },
        "profile_note": (
            "These host routes are the ones the named profiles declare. They are not covered SDK archive cells, and "
            "a route without an SDK archive is missing, never unsupported."),
        # The 20 owner fits of the two fixed-role scopes, run directly through their own manifest roles.
        "constituent_checks": {
            "count": 20,
            "per_scope": 10,
            "scopes": ("fixed-moment-stack-oof-v1", "fixed-moment-stack-heldout-v1"),
            "roles": ("models.regularized.ridge fit_result", "utilities.sweep procedure"),
            "result": "bit-identical to the SDK entries both publish",
            "credit": "none",
            "note": (
                "Each fixed-role scope makes 4 out-of-fold and 1 final Ridge fit and the same number of PLS sweep "
                "runs. Run directly in C++ they equal the SDK entries bit for bit. The out-of-fold columns, the "
                "meta-model and the stacked held-out prediction remain host computations, so this is a check of "
                "the owner kernels. It is not a C++ run of MomentStack and credits none of its scopes."),
        },
    },
}


def declared(method: str) -> dict | None:
    """The declaration of an SDK recipe, or None for every other Method id."""
    return RECIPES.get(method)


def catalog_surface(method: str, root: Path = REPO) -> dict:
    """The C ABI surface the catalog declares for a method: ``{"abi_symbols": ..., "c_surface": ...}``."""
    import yaml

    document = yaml.safe_load((root / "catalog" / "methods" / f"{method}.yaml").read_text(encoding="utf-8"))
    return {"method_id": document.get("method_id"), "abi_symbols": document.get("abi_symbols"),
            "c_surface": document.get("c_surface"),
            "category": ((document.get("parity") or {}).get("qualification") or {}).get("category")}


def refusal(method: str, category: str | None, root: Path = REPO) -> str | None:
    """Why the declaration does not apply to this method, or None when it does.

    The recipe exemption needs all of: a declaration for this exact id, the declared validation category, and a catalog
    that still declares no C ABI operation. Any other method, a changed category and a catalog that gained an ABI symbol
    all refuse it, so the method owes its canonical reference again.
    """
    recipe = declared(method)
    if recipe is None:
        return f"{method} has no SDK recipe declaration"
    if category != recipe["category"]:
        return f"the validation category is {category!r}, not the declared {recipe['category']!r}"
    try:
        surface = catalog_surface(method, root)
    except (ImportError, OSError, ValueError) as error:
        return f"the catalog entry cannot be read ({error})"
    if surface["method_id"] != method:
        return f"the catalog entry names {surface['method_id']!r}"
    if surface["abi_symbols"] != [] or surface["c_surface"] != "none":
        return (f"the catalog declares a C ABI surface (abi_symbols {surface['abi_symbols']!r}, "
                f"c_surface {surface['c_surface']!r})")
    if surface["category"] != recipe["category"]:
        return f"the catalog qualification category is {surface['category']!r}"
    return None


def public(method: str) -> dict | None:
    """The browser-facing description of a recipe: what the composition card and the replay page publish."""
    recipe = declared(method)
    if recipe is None:
        return None
    return {
        "label": recipe["label"],
        "summary": recipe["summary"],
        "steps": list(recipe["steps"]),
        "documentation": [dict(link) for link in recipe["documentation"]],
        "fixture": dict(recipe["fixture"]),
        "scopes": [{"id": name, "role": row["role"], "summary": row["summary"], "control": row["control"]["basis"]}
                   for name, row in recipe["scopes"].items()],
        "profiles": {name: {"scopes": list(row["scopes"]), "routes": list(row["routes"])}
                     for name, row in recipe["profiles"].items()},
        "profileNote": recipe["profile_note"],
        "constituentChecks": {key: (list(value) if isinstance(value, tuple) else value)
                              for key, value in recipe["constituent_checks"].items()},
    }


def _step_matches(step: object, wanted: dict) -> bool:
    return isinstance(step, dict) and all(step.get(key) == value for key, value in wanted.items())


def _single_step(recipe: object, wanted: dict) -> dict | str:
    pipeline = recipe.get("pipeline") if isinstance(recipe, dict) else None
    if not isinstance(pipeline, list):
        return "the archived recipe holds no pipeline"
    found = [step for step in pipeline if _step_matches(step, wanted)]
    if len(found) != 1:
        return f"the archived recipe holds {len(found)} steps equal to the declared step, not one"
    return found[0]


def _outputs(result: object) -> dict | None:
    rows = result.get("outputs") if isinstance(result, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) and row.get("name") for row in rows):
        return None
    return {row["name"]: row.get("input_partition") for row in rows}


def prove_scope(method: str, name: str, scope: dict | None, primary: dict | None, control: dict | None) -> dict:
    """The proof that one declared scope ran its declared role, or the reason it did not.

    ``scope`` is the matrix record of the SDK scope. ``primary`` and ``control`` are the digest-verified evidence of its
    primary and reference archives (``run``, ``recipe``, ``result``, ``datasetSha256``, ``sha256``). Nothing is read from a
    label, a path or a scope name beyond the exact declared id.
    """
    row = RECIPES[method]["scopes"][name]

    def unproven(reason: str) -> dict:
        return {"status": "unproven", "role": row["role"], "reason": reason}

    if scope is None:
        return unproven("the declared scope is not a qualifying SDK scope of the method")
    if scope["operation"] != row["kind"] or scope["protocol"] != row["protocol"]:
        return unproven(f"the scope declares kind {scope['operation']!r} and protocol {scope['protocol']!r}, "
                        f"not {row['kind']!r} and {row['protocol']!r}")
    if scope["portable"]["status"] != "covered":
        return unproven(f"the primary SDK run is {scope['portable']['status']}, not an accepted run on the baseline build")
    if primary is None or scope["primary"] is None:
        return unproven("the primary archive is missing or unreadable")
    if scope["primary"]["role"] != "binding" or scope["primary"]["method"] != method:
        return unproven("the primary archive is not the Methods binding run of this method")
    step = _single_step(primary["recipe"], row["step"])
    if isinstance(step, str):
        return unproven(step)
    outputs = _outputs(primary["result"])
    if outputs != row["outputs"]:
        return unproven(f"the archived result holds outputs {outputs!r}, not the declared {row['outputs']!r}")
    if row["fixture"] and primary["recipe"].get("data_fixture_sha256") != FIXTURE_SHA256:
        return unproven("the archive was not run on the declared fixture")
    if "responses" in row and any(len(output.get("response_ids") or ()) != row["responses"]
                                  for output in primary["result"]["outputs"]):
        return unproven(f"the archived outputs do not hold exactly {row['responses']} response(s)")
    wanted, shown = row["control"], scope["reference"]
    if control is None or shown["archive"] is None:
        return unproven("the control archive is missing or unreadable")
    if control["run"].get("role") != "reference" or control["datasetSha256"] != primary["datasetSha256"]:
        return unproven("the control is not a reference run on the primary's exact dataset")
    control_step = _single_step(control["recipe"], {"operator": wanted["operator"],
                                                    **({"operation": wanted["operation"]} if "operation" in wanted else {})})
    if isinstance(control_step, str):
        return unproven(f"control: {control_step}")
    if wanted["basis"] == INDEPENDENT:
        if shown["status"] != "covered":
            return unproven(f"the independent control is {shown['status']}, not an accepted SDK run")
    elif control_step.get("qualification_route") != wanted["route"] or shown["status"] != "standalone_engine":
        return unproven("the control is not the standalone Methods estimator")
    return {
        "status": "proven",
        "role": row["role"],
        "summary": row["summary"],
        "primary": {"archive": scope["primary"]["path"], "sha256": scope["primary"]["sha256"],
                    "engine": scope["primary"]["engine"], "step": dict(row["step"])},
        "outputs": dict(outputs),
        "control": {"basis": wanted["basis"], "archive": shown["archive"], "sha256": control["sha256"],
                    "independent": wanted["basis"] == INDEPENDENT},
        **({"fixture_sha256": FIXTURE_SHA256} if row["fixture"] else {}),
    }
