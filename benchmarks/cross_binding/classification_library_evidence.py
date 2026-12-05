# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify a sealed third-party classifier run against the Python SDK archives of the same matched case.

``run_classification_third_party`` runs an installed package of its own language (scikit-learn compositions, stock R
``spls::splsda``) through the Python SDK graph of the portable pipeline and seals the run as a ``third_party`` archive.
This module holds the structural contract of such a run before its row is displayed:

* the archive holds the exact dataset of the portable archive, its recipe with only the tested classifier node replaced by
  the declared third-party operand, the declared fields in the portable archive's identities and class order, and a
  clean SDK and qualification checkout;
* the package and library versions come from the process that computed the numbers (the R process for R packages);
* both recorded comparisons, with the portable Methods pipeline and with the live reference, are recomputed field by
  field with the shared check at the case's declared tolerance.

A result outside the tolerance is shown as measured. It is a documented external difference (``informational``) only when
the archive itself proves the cause. For stock ``splsda`` the R process that produced the labels also records the class of
the same stock sparse PLS fit under the Methods classification rule (largest dummy-response fit); when that rule reproduces
the Methods labels on every held-out row, the labels that differ are exactly splsda's own classifier stage.
"""

from __future__ import annotations

import re

from benchmarks.cross_binding.classification_third_party import (
    PROFILES,
    SPARSE,
    splsda_call,
    third_party_recipe,
)
from benchmarks.cross_binding.pipeline_qualification import classification_check

HEX40 = re.compile(r"[0-9a-f]{40}")
PORTABLE_RUN = "python-dev-release"
REFERENCE_RUN = "python-reference"
SCOPE = "full calibration refit and ordered held-out classification"
KINDS = ("third_party_vs_pipeline", "third_party_vs_reference")
RECORD_KEYS = ("left", "right", "fields", "tolerance", "max_absolute_difference", "status")
IDENTITIES = {"scikit-learn": {"scikit-learn", "numpy", "scipy"}, "spls": {"R", "spls", "MASS"}}
OBSERVATION_KEYS = {"call", "active_variables", "lda_labels", "spls_argmax_labels"}


def _need(where: str, condition, message: str) -> None:
    if not condition:
        raise ValueError(f"{where}: incompatible third-party classification run ({message})")


def verify_third_party_run(label: str, method: str, control: dict, run: dict, record: dict, portable: dict,
                           reference: dict, tolerance: float, portable_sha: str, reference_sha: str) -> dict:
    """Check one sealed third-party run and return the facts a displayed row states.

    ``control`` is the receipt case of the run, ``run`` its receipt run, ``record`` the Core-verified archive. ``portable``
    and ``reference`` are the Core-verified records of the portable Methods pipeline and the live reference, with the
    digests of their archives.
    """
    profile = PROFILES.get(method)
    where = f"{label}/{run['id']}"
    _need(where, profile is not None and run["id"] == profile.run_id, "unknown third-party run")
    archived, recipe, result = record["run"], record["recipe"], record["result"]
    runtime = archived["runtime"]
    scenario = control["id"].removesuffix("-third-party")
    _need(where, run["role"] == "third_party" and run["mode"] == "in-n4a" and control["id"] == f"{scenario}-third-party"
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
    _need(where, isinstance(versions, dict) and set(versions) == IDENTITIES[profile.package]
          and all(isinstance(value, str) and value for value in versions.values()), "package versions")
    _need(where, runtime.get("dataset_sha256") == portable["datasetSha256"], "runtime declares another dataset")
    observation = runtime.get("third_party_observation")
    attribution = None
    if method == SPARSE:
        index = {name: position for position, name in enumerate(classes)}
        labels = [index[value] for value in outputs[0]["values"]]
        _need(where, isinstance(observation, dict) and set(observation) == OBSERVATION_KEYS
              and observation["call"] == splsda_call(step["params"]), "the R receipt does not record the stock splsda call")
        lda, argmax = observation["lda_labels"], observation["spls_argmax_labels"]
        _need(where, lda == labels and len(argmax) == len(ids)
              and all(type(value) is int and 0 <= value < len(classes) for value in argmax)
              and type(observation["active_variables"]) is int and observation["active_variables"] > 0,
              "the R receipt's labels are not the archived labels")
        methods = [index[value] for value in portable["result"]["outputs"][0]["values"]]
        attribution = {"heldout": len(ids), "active_variables": observation["active_variables"],
                       "lda_vs_methods": sum(a != b for a, b in zip(lda, methods, strict=True)),
                       "argmax_vs_methods": sum(a != b for a, b in zip(argmax, methods, strict=True)),
                       "lda_vs_argmax": sum(a != b for a, b in zip(lda, argmax, strict=True))}
    else:
        _need(where, observation == {"call": profile.call}, "the call chain is not the declared one")

    # The recorded comparisons are the shared per-field check, recomputed.
    rows = {row["comparison_kind"]: row for row in control["comparisons"]}
    _need(where, sorted(rows) == sorted(KINDS) and len(control["comparisons"]) == len(KINDS), "recorded comparisons")
    checks = {}
    for kind, other, other_id, key, digest in (
            ("third_party_vs_pipeline", portable, PORTABLE_RUN, "left_archive_sha256", portable_sha),
            ("third_party_vs_reference", reference, REFERENCE_RUN, "reference_archive_sha256", reference_sha)):
        row = rows[kind]
        check = classification_check(other["result"], result, tolerance, other_id, run["id"])
        _need(where, {name: row[name] for name in RECORD_KEYS} == check and row.get(key) == digest
              and row["dataset_sha256"] == portable["datasetSha256"] and row["comparison_scope"] == SCOPE,
              f"recorded {kind} differs from the archives")
        checks[kind] = check
    status = "pass" if all(check["status"] == "pass" for check in checks.values()) else "fail"
    return {"run": run["id"], "profile": profile, "versions": versions, "pipeline": checks["third_party_vs_pipeline"],
            "reference": checks["third_party_vs_reference"], "status": status, "attribution": attribution,
            "tolerance": tolerance, "scope": SCOPE}


def documented(facts: dict) -> bool:
    """Whether the archive itself proves why a differing result differs (stock splsda's own classifier stage)."""
    cause = facts["attribution"]
    return bool(facts["status"] == "fail" and cause and cause["argmax_vs_methods"] == 0 and cause["lda_vs_methods"] > 0)


def _summary(check: dict) -> str:
    parts = []
    for field in check["fields"]:
        parts.append(f"{field['different_labels']} different labels" if "different_labels" in field
                     else f"{field['field'].replace('_', ' ')} max |Δ| {field['maximum_absolute_difference']:.3g}")
    return ", ".join(parts)


def third_party_row(record: dict, facts: dict, delta: dict) -> dict:
    """The displayed library row of a verified third-party run."""
    profile, runtime = facts["profile"], record["run"]["runtime"]
    versions = facts["versions"]
    warning = documented(facts)
    stack = (f"R {versions['R']} · MASS {versions['MASS']}" if profile.package == "spls"
             else f"Python {runtime['python']} · NumPy {versions['numpy']} · SciPy {versions['scipy']}")
    note = (f"{profile.call} ran in the nirs4all {runtime['sdk_version']} Python SDK pipeline ({runtime['engine']} engine) "
            f"on the portable pipeline's dataset, stratified folds, calibration refit and held-out rows · {stack} · "
            f"Compared with the portable Methods pipeline: {_summary(facts['pipeline'])} · Compared with the live reference: "
            f"{_summary(facts['reference'])} · Tolerance {facts['tolerance']:g} on the declared field, labels exact")
    cause = facts["attribution"]
    if warning:
        note += (f" · Documented external difference: the same stock sparse PLS fit classified with the Methods rule "
                 f"(largest dummy-response fit) reproduces the Methods labels on all {cause['heldout']} held-out rows, "
                 f"and stock splsda's LDA stage changes {cause['lda_vs_methods']} of them "
                 f"({cause['active_variables']} active variables); {profile.differences[0]}")
    elif facts["status"] == "fail":
        note += " · Unmatched by the mapping: " + "; ".join(profile.differences)
    return {
        "name": profile.package, "symbol": profile.call, "version": facts["versions"][profile.package],
        "language": profile.language, "status": "measured", "referenceDelta": delta,
        "referenceCheck": "pass" if facts["status"] == "pass" else "informational" if warning else "fail",
        "externalWarning": warning, "note": note,
    }
