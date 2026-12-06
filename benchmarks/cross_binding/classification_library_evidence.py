# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify a sealed third-party classifier run against the Python SDK archives of the same matched case.

``run_classification_third_party`` runs installed packages of their own languages (scikit-learn compositions, stock R
``spls::splsda``, and the equivalence chains ``pls::simpls.fit`` -> scikit-learn heads, ``pls::simpls.fit`` ->
``mgcv::gam(family = multinom)`` and ``spls::spls`` with the Methods class rule) through the Python SDK graph of the
portable pipeline and seals each run as a ``third_party`` archive. This module holds the structural contract of such a
run before its row is displayed:

* the archive holds the exact dataset of the portable archive, its recipe with only the tested classifier node replaced by
  the declared third-party operand and its labelled stages, the declared fields in the portable archive's identities
  and class order, and a clean SDK and qualification checkout;
* the package and library versions come from the processes that computed the numbers (the R process for R packages);
* every recorded comparison is recomputed field by field with the shared check at the case's declared tolerance: with the
  portable Methods pipeline, with the live reference and, for an equivalence chain, with the n4m C++ pipeline run that is
  the canonical reference of the scope (the same reference for the CLI and the SDK archives);
* an equivalence chain also records the digest of a freshly executed direct run of the same chain, which must equal the
  archived SDK outputs byte for byte.

A result outside the tolerance is shown as measured. It becomes a documented external difference (``informational``,
numeric row kept) only when the evidence proves the cause: the independent equivalence chain of the same scope reproduces
the canonical output while the declared composition does not, and for stock ``splsda`` the R process that produced the
labels also records the class of the same stock sparse PLS fit under the Methods classification rule (largest
dummy-response fit), which reproduces the Methods labels on every held-out row. A difference cannot conceal a failing
canonical reference: it is only confirmed when the scope's canonical comparison passes.
"""

from __future__ import annotations

import math
import re

from benchmarks.cross_binding.classification_third_party import (
    DESIGN_LIMIT,
    KKT_LIMIT,
    LINK_LIMIT,
    MGCV_LOGISTIC,
    OBSERVATION_KEYS,
    PROFILES_BY_RUN,
    SIMPLS_CALL_TEXT,
    SPARSE,
    SPLS_ARGMAX,
    RPlsMgcvBaseline,
    outputs_sha256,
    splsda_call,
    third_party_recipe,
)
from benchmarks.cross_binding.pipeline_qualification import (
    classification_check,
    describe_classification,
)

HEX40 = re.compile(r"[0-9a-f]{40}")
PORTABLE_RUN = "python-dev-release"
REFERENCE_RUN = "python-reference"
CPP_RUN = "n4m-cpp-pipeline"
SCOPE = "full calibration refit and ordered held-out classification"
RECORD_KEYS = ("left", "right", "fields", "tolerance", "max_absolute_difference", "status")


def _need(where: str, condition, message: str) -> None:
    if not condition:
        raise ValueError(f"{where}: incompatible third-party classification run ({message})")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_observation(where: str, profile, observation, params: dict, classes: list, ids: list, outputs: list,
                       portable: dict) -> dict | None:
    """Check what the chain's own process recorded; return the sparse attribution when the profile has one."""
    keys = OBSERVATION_KEYS[profile.slug]
    _need(where, isinstance(observation, dict) and set(observation) == keys, "the observation fields")
    k = params["n_components"]
    slug = profile.slug
    if slug == "spls":
        index = {name: position for position, name in enumerate(classes)}
        labels = [index[value] for value in outputs[0]["values"]]
        _need(where, observation["call"] == splsda_call(params), "the R receipt does not record the stock splsda call")
        lda, argmax = observation["lda_labels"], observation["spls_argmax_labels"]
        _need(where, lda == labels and len(argmax) == len(ids)
              and all(type(value) is int and 0 <= value < len(classes) for value in argmax)
              and type(observation["active_variables"]) is int and observation["active_variables"] > 0,
              "the R receipt's labels are not the archived labels")
        methods = [index[value] for value in portable["result"]["outputs"][0]["values"]]
        return {"heldout": len(ids), "active_variables": observation["active_variables"],
                "lda_vs_methods": sum(a != b for a, b in zip(lda, methods, strict=True)),
                "argmax_vs_methods": sum(a != b for a, b in zip(argmax, methods, strict=True)),
                "lda_vs_argmax": sum(a != b for a, b in zip(lda, argmax, strict=True))}
    _need(where, observation["call"] == profile.call, "the call chain is not the declared one")
    if "simpls_call" in keys:
        _need(where, observation["simpls_call"] == SIMPLS_CALL_TEXT.format(k=k), "the R receipt's pls call")
    if slug == MGCV_LOGISTIC:
        # The independent fit is accepted only when its own score equations hold at the returned coefficients.
        _need(where, type(observation["iterations"]) is int and 0 < observation["iterations"] < RPlsMgcvBaseline.MAXIT
              and all(_number(observation[key]) for key in ("design_residual", "kkt_residual", "link_recompute_residual"))
              and observation["design_residual"] <= DESIGN_LIMIT and observation["kkt_residual"] <= KKT_LIMIT
              and observation["link_recompute_residual"] <= LINK_LIMIT, "the mgcv fit did not converge")
    if slug == SPLS_ARGMAX:
        active = observation["active_set"]
        _need(where, observation["K"] == k and float(observation["eta"]) == float(params["sparsity_lambda"])
              and isinstance(active, list) and active == sorted(set(active))
              and all(type(value) is int and value >= 1 for value in active)
              and type(observation["active_variables"]) is int and observation["active_variables"] == len(active) > 0,
              "the R receipt does not match the recipe's K, eta and active set")
    return None


def verify_third_party_run(label: str, method: str, control: dict, run: dict, record: dict, portable: dict,
                           reference: dict, tolerance: float, portable_sha: str, reference_sha: str,
                           cpp: dict | None = None, cpp_sha: str | None = None) -> dict:
    """Check one sealed third-party run and return the facts a displayed row states.

    ``control`` is the receipt case of the run, ``run`` its receipt run, ``record`` the Core-verified archive. ``portable``
    and ``reference`` are the Core-verified records of the portable Methods pipeline and the live reference, with the
    digests of their archives. ``cpp`` is the Core-verified record of the n4m C++ pipeline run of the scope (the canonical
    reference) with the digest of its archive, required for an equivalence chain.
    """
    profile = PROFILES_BY_RUN.get((method, run["id"]))
    where = f"{label}/{run['id']}"
    _need(where, profile is not None and profile.method == method, "unknown third-party run")
    archived, recipe, result = record["run"], record["recipe"], record["result"]
    runtime = archived["runtime"]
    scenario = portable["run"]["scenario"].removesuffix("-matched-routes")
    _need(where, run["role"] == "third_party" and run["mode"] == "in-n4a" and control["id"] == profile.case_id(scenario)
          and (archived["method"], archived["scenario"], archived["mode"], archived["role"])
          == (method, control["id"], "in-n4a", "third_party"), "role, mode or identity")
    _need(where, record["datasetSha256"] == portable["datasetSha256"] and record["dataset"] == portable["dataset"],
          "dataset differs from the portable archive")
    _need(where, recipe == third_party_recipe(portable["recipe"], profile),
          "recipe is not the portable recipe with the declared third-party operand")
    step = recipe["pipeline"][1]
    declared = step["observation"]
    expected = ["prediction_labels"] + ([] if declared == "prediction_labels" else [declared])
    outputs = result["outputs"]
    dataset = portable["dataset"]
    ids, classes = dataset["evaluate"]["sample_ids"], dataset["classes"]
    _need(where, [output["name"] for output in outputs] == expected
          and all(output["sample_ids"] == ids and output["classes"] == classes and len(output["values"]) == len(ids)
                  for output in outputs), "fields, identities or class order differ from the portable archive")

    # Which stack ran it.
    _need(where, runtime.get("sdk") == "nirs4all" and runtime.get("entrypoint") == "nirs4all.run"
          and runtime.get("engine") == recipe["engine"]
          and (runtime.get("engine_receipt") or {}).get("engine") == recipe["engine"], "SDK route")
    _need(where, bool(HEX40.fullmatch(str(runtime.get("sdk_git_commit")))) and runtime.get("sdk_source_dirty") is False
          and bool(HEX40.fullmatch(str(runtime.get("qualification_git_commit"))))
          and runtime.get("qualification_source_dirty") is False, "the SDK or qualification checkout is not recorded clean")
    versions = runtime.get("reference_versions")
    _need(where, isinstance(versions, dict) and set(versions) == set(profile.identity)
          and all(isinstance(value, str) and value for value in versions.values())
          and (not profile.sklearn_version or versions.get("scikit-learn") == profile.sklearn_version), "package versions")
    _need(where, runtime.get("dataset_sha256") == portable["datasetSha256"], "runtime declares another dataset")
    attribution = _check_observation(where, profile, runtime.get("third_party_observation"), step["params"], classes, ids,
                                     outputs, portable)
    if profile.stages:
        _need(where, runtime.get("direct_outputs_sha256") == outputs_sha256(outputs),
              "the freshly executed direct run did not produce the archived bytes")
    if profile.equivalent:
        _need(where, cpp is not None and cpp_sha is not None and cpp["datasetSha256"] == portable["datasetSha256"]
              and cpp["run"]["method"] == method, "the n4m C++ pipeline reference of the scope is required")

    # The recorded comparisons are the shared per-field check, recomputed.
    rows = {row["comparison_kind"]: row for row in control["comparisons"]}
    _need(where, sorted(rows) == sorted(profile.kinds) and len(control["comparisons"]) == len(profile.kinds),
          "recorded comparisons")
    operands = {"third_party_vs_pipeline": (portable, PORTABLE_RUN, "left_archive_sha256", portable_sha),
                "third_party_vs_reference": (reference, REFERENCE_RUN, "reference_archive_sha256", reference_sha),
                "third_party_vs_cpp_reference": (cpp, CPP_RUN, "cpp_reference_archive_sha256", cpp_sha)}
    checks = {}
    for kind in profile.kinds:
        other, other_id, key, digest = operands[kind]
        row = rows[kind]
        check = classification_check(other["result"], result, tolerance, other_id, run["id"])
        _need(where, {name: row[name] for name in RECORD_KEYS} == check and row.get(key) == digest
              and row["dataset_sha256"] == portable["datasetSha256"] and row["comparison_scope"] == SCOPE,
              f"recorded {kind} differs from the archives")
        checks[kind] = check
    status = "pass" if all(check["status"] == "pass" for check in checks.values()) else "fail"
    return {"run": run["id"], "profile": profile, "versions": versions, "pipeline": checks["third_party_vs_pipeline"],
            "reference": checks["third_party_vs_reference"], "cpp": checks.get("third_party_vs_cpp_reference"),
            "status": status, "attribution": attribution, "tolerance": tolerance, "scope": SCOPE,
            "confirmed": False, "confirmation": None}


def confirm_differences(rows: list[dict], canonical_ok: bool) -> None:
    """Mark the failing declared compositions whose difference the evidence of the scope proves.

    A declared composition is a confirmed structural external difference when it fails, the scope's canonical comparison
    passes, every equivalence chain named in ``confirmed_by`` is present and reproduces the canonical output (against the
    portable pipeline, the live reference and the C++ pipeline), and, for stock ``splsda``, the archive's own attribution
    shows that its classifier stage alone changes the labels. A failing equivalence chain, a missing one, or a failing
    canonical comparison confirms nothing, so the row stays ``fail``.
    """
    by_slug = {row["profile"].slug: row for row in rows}
    for row in rows:
        profile = row["profile"]
        row["confirmed"], row["confirmation"] = False, None
        if profile.equivalent or row["status"] == "pass" or not profile.confirmed_by or not canonical_ok:
            continue
        siblings = [by_slug.get(slug) for slug in profile.confirmed_by]
        present = [sibling for sibling in siblings if sibling is not None]
        if any(not sibling["profile"].equivalent or sibling["status"] != "pass" for sibling in present):
            continue
        cause = row["attribution"]
        if profile.method == SPARSE:
            proven = bool(cause and cause["argmax_vs_methods"] == 0 and cause["lda_vs_methods"] > 0)
        else:
            proven = len(present) == len(siblings) and bool(present)
            if profile.hybrid:
                proven = proven and all(sibling["versions"]["R"] == row["versions"]["R"]
                                        and sibling["versions"]["pls"] == row["versions"]["pls"] for sibling in present)
        if proven:
            row["confirmed"] = True
            row["confirmation"] = {"cause": profile.cause,
                                   "chains": [{"run": sibling["run"], "call": sibling["profile"].call,
                                               "maximum_absolute_difference": sibling["cpp"]["max_absolute_difference"]}
                                              for sibling in present]}


def _stack(profile, runtime: dict, versions: dict) -> str:
    """The labelled language/package chain of a row, each stage with its version."""
    if not profile.stages:
        return (f"R {versions['R']} · MASS {versions['MASS']}" if profile.package == "spls"
                else f"Python {runtime['python']} · NumPy {versions['numpy']} · SciPy {versions['scipy']}")
    parts = []
    for stage in profile.stages:
        version = versions[stage.package]
        language = f"R {versions['R']}" if stage.language == "R" else f"Python {runtime['python']}"
        parts.append(f"{stage.language} stage: {stage.package} {version} ({language})")
    chain = " -> ".join(parts)
    if profile.hybrid:
        return f"Hybrid {' to '.join(stage.language for stage in profile.stages)} chain · {chain}"
    return chain


def third_party_row(record: dict, facts: dict, delta: dict) -> dict:
    """The displayed library row of a verified third-party run."""
    profile, runtime = facts["profile"], record["run"]["runtime"]
    versions = facts["versions"]
    warning = facts["confirmed"]
    note = (f"{profile.call} ran in the nirs4all {runtime['sdk_version']} Python SDK pipeline ({runtime['engine']} engine) "
            f"on the portable pipeline's dataset, stratified folds, calibration refit and held-out rows · "
            f"{_stack(profile, runtime, versions)} · "
            f"Compared with the portable Methods pipeline: {describe_classification(facts['pipeline'])} · "
            f"Compared with the live reference: {describe_classification(facts['reference'])} · "
            f"Tolerance {facts['tolerance']:g} on the declared field, labels exact")
    if profile.equivalent:
        note += (" · Independent equivalence chain: a freshly executed direct run of the same chain produced the "
                 "archived SDK outputs byte for byte")
    cause = facts["attribution"]
    if warning:
        confirmation = facts["confirmation"]
        note += f" · Documented external difference: {confirmation['cause']}"
        if cause:
            note += (f" · The same stock sparse PLS fit classified with the Methods rule (largest dummy-response fit) "
                     f"reproduces the Methods labels on all {cause['heldout']} held-out rows, and stock splsda's LDA stage "
                     f"changes {cause['lda_vs_methods']} of them ({cause['active_variables']} active variables)")
        for chain in confirmation["chains"]:
            note += (f" · The independent chain {chain['run']} ({chain['call']}) reproduces the canonical output "
                     f"(max |Δ| {chain['maximum_absolute_difference']:.3g})")
        note += f" · {'; '.join(profile.differences)}"
    elif facts["status"] == "fail" and profile.differences:
        note += " · Unmatched by the mapping: " + "; ".join(profile.differences)
    return {
        "name": profile.package, "symbol": profile.call, "version": versions[profile.package],
        "language": profile.language, "status": "measured", "referenceDelta": delta,
        "referenceCheck": "pass" if facts["status"] == "pass" else "informational" if warning else "fail",
        "externalWarning": warning, "note": note,
    }
