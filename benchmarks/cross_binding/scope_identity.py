# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Decide from sealed archives whether SDK scopes of one method are the same analysis scope.

The release matrix declares one scope per qualifying case of the SDK index. A later
recording of an analysis reaches the index as another case that carries other routes of
it: a matched-route receipt holds the host bindings, a build receipt holds the CPU and
CUDA conformance records. Counting every case as its own scope asks the same analysis
for every route again. This module says when two cases are one analysis, and says why
when they are not.

A scope is one sealed pair of archives, the primary SDK pipeline and its paired
reference. Two scopes are the same analysis only when their own archives prove all of:

- the method, the operation and the comparison design (verdict, reviewed limit and
  tolerance), both scopes qualifying;
- the exact dataset bytes (the digest of ``dataset.json``) in all four archives, which
  fixes the fit rows, the features and the held-out rows, and the same ordered
  held-out identity in the outputs;
- the same owner recipe (algorithm, parameters, engine, fit inputs) and the same Methods
  library, and the same effective estimator inputs where both record them;
- the same external callable and version: the same reference recipe, the same displayed
  reference identity and no conflicting version pin;
- the same roles and modes, and outputs of both archives that agree under the scope's
  own tolerance. Outputs are paired by position and must be equal in number, except for a
  classifier scope. A classifier archive records its predicted class labels, then the per-class
  fields its recording captured (decision scores, probabilities): the labels are required in
  both and compared exactly, a field both record is compared by name under the tolerance, and
  a per-class field only one recording captured is listed in the basis and never credited.
  Any other output, a name recorded twice in one archive or a field each archive holds without
  the other makes the scopes distinct.

An identifier, a suffix or a shared dataset digest alone never qualifies. A field
recorded by one archive only is not evidence, so the pair stays ``unproven``; a field
recorded by both with different values makes it ``distinct``. Three or more scopes are
folded only when every pair among them is the same analysis.

The checks mirror ``build_conformance.require_same_scope`` (a build archive is accepted
only for the exact scope of its portable archive) and
``diagnostic_host_evidence.require_same_diagnostic_experiment`` (a regenerated cohort keeps
the dataset, recipe, result and reference versions), and compare outputs with the
``build_conformance.compare`` of the SDK build conformance records.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

from benchmarks.cross_binding.build_conformance import compare

SAME, DISTINCT, UNPROVEN = "same", "distinct", "unproven"
# Fields of a displayed reference that name the external callable, its version and how it ran.
# Scores, notes and timings describe one measurement and are not identity.
REFERENCE_IDENTITY = (
    "name", "language", "symbol", "version", "executionRoute", "executionHost", "standaloneControl",
    "analyticalControl", "canonicalImplementation", "referenceOtherVersion", "composition",
)
# Runtime fields that pin a version of the reference. A runner records the pins of its own
# callable, so one archive may hold a superset of the other: only pins both archives record
# are compared, and a pin recorded by one alone is listed, never credited.
VERSION_PINS = (
    "python", "numpy", "scipy", "scikit_learn", "r_latent_reference", "r_kernel_reference", "octave", "diplslib",
)
# A classifier result is its predicted class labels and, per recording, the per-class fields the binding exposes.
CLASSIFICATION = "classification"
CLASS_LABELS = "prediction_labels"
OPTIONAL_CLASS_FIELDS = ("decision_scores", "prediction_probabilities")
INPUT_FINGERPRINTS = ("effective_input_sha256", "effective_input_raw_f64le_sha256")
LIBRARY_DIGESTS = ("native_library_sha256", "methods_library_sha256", "native_sha256")
LIBRARY_REVISIONS = ("library_revision", "methods_revision")
READ_ERRORS = (KeyError, TypeError, ValueError)


@dataclass(frozen=True)
class Side:
    """One scope as its sealed archives and index rows state it.

    ``native`` and ``reference`` are sealed records holding ``run``, ``recipe``, ``result``,
    ``datasetSha256`` and the ``sha256`` of the archive bytes, as Core or the matrix reader
    return them. A record that could not be read is ``None``.
    """

    id: str
    method: str
    operation: str
    qualifying: bool
    verdict: str | None
    reviewed_limit: str | None
    tolerance: float | None
    displayed_reference: Mapping
    native: Mapping | None
    reference: Mapping | None


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _runtime(record: Mapping) -> Mapping:
    return record["run"].get("runtime") or {}


def _conflicts(left: Mapping, right: Mapping, keys) -> tuple[list[str], list[str]]:
    """Pins recorded by both with different values, and pins recorded by one side only."""
    conflicting, one_sided = [], []
    for key in keys:
        a, b = left.get(key), right.get(key)
        if a is None and b is None:
            continue
        if a is None or b is None:
            one_sided.append(key)
        elif isinstance(a, Mapping) and isinstance(b, Mapping):
            conflicting += [f"{key}.{name}" for name in sorted(set(a) & set(b)) if a[name] != b[name]]
            one_sided += [f"{key}.{name}" for name in sorted(set(a) ^ set(b))]
        elif a != b:
            conflicting.append(key)
    return conflicting, one_sided


def _library(record: Mapping) -> tuple[str | None, str | None]:
    runtime = _runtime(record)
    return (next((runtime[key] for key in LIBRARY_DIGESTS if runtime.get(key)), None),
            next((runtime[key] for key in LIBRARY_REVISIONS if runtime.get(key)), None))


def _identity(displayed: Mapping) -> dict:
    return {key: displayed[key] for key in REFERENCE_IDENTITY if displayed.get(key) is not None}


def _learner(recipe: Mapping) -> str | None:
    pipeline = recipe.get("pipeline") or ()
    node = pipeline[-1] if pipeline and isinstance(pipeline[-1], Mapping) else {}
    return node.get("operator") or node.get("call") or node.get("class")


def _compare_output(first: Mapping, second: Mapping, tolerance: float) -> tuple[float, bool]:
    """Compare one named output: class labels exactly, numeric values with the build conformance comparison."""
    values = first.get("values")
    if isinstance(values, list) and values and isinstance(values[0], str):
        if {key: item for key, item in first.items() if key != "values"} != {
                key: item for key, item in second.items() if key != "values"}:
            raise ValueError("Builds returned different output identities")
        return 0.0, all(a == b for a, b in zip(values, second["values"], strict=True))
    check = compare({"outputs": [first]}, {"outputs": [second]}, tolerance, "left", "right")
    return check["max_absolute_difference"], check["status"] == "pass"


def _classifier_fields(outputs: list, owner: str) -> dict[str, Mapping]:
    """The outputs of one classifier archive by name: the labels, then per-class fields of the same predictions."""
    fields: dict[str, Mapping] = {}
    for output in outputs:
        name = output["name"]
        if name in fields:
            raise ValueError(f"the {owner} archive records {name} twice")
        if name != CLASS_LABELS and name not in OPTIONAL_CLASS_FIELDS:
            raise ValueError(f"the {owner} archive records {name}, which is not a classifier output")
        fields[name] = output
    labels = fields.get(CLASS_LABELS)
    if labels is None:
        raise ValueError(f"the {owner} archive records no predicted class labels")
    for name in OPTIONAL_CLASS_FIELDS:
        if name in fields and any(fields[name].get(key) != labels.get(key) for key in ("sample_ids", "classes")):
            raise ValueError(f"the {owner} archive's {name} is not for the labels' samples and class order")
    return fields


def _compare_classifier_results(a: list, b: list, tolerance: float) -> dict:
    """Compare two classifier results by field name.

    The class labels are required in both and compared exactly; a per-class field both archives record is compared
    under the tolerance. A per-class field only one archive records (a binding field the other recording did not
    capture) is listed in ``one_sided`` and never credited. Archives that each hold a field the other lacks are not
    the same predictions.
    """
    first, second = _classifier_fields(a, "first"), _classifier_fields(b, "second")
    if (set(first) - set(second)) and (set(second) - set(first)):
        raise ValueError("each archive holds outputs the other does not")
    worst, passed = 0.0, True
    for name in (name for name in first if name in second):
        difference, agrees = _compare_output(first[name], second[name], tolerance)
        worst, passed = max(worst, difference), passed and agrees
    one_sided = sorted(set(first) ^ set(second))
    return {"status": "pass" if passed else "fail", "outputs": len(set(first) & set(second)), "max_abs": worst,
            "bit_identical": a == b, **({"one_sided": one_sided} if one_sided else {})}


def _compare_results(left: Mapping, right: Mapping, tolerance: float, classifier: bool = False) -> dict:
    """Compare two archived results with the build conformance comparison.

    Outputs are paired by position and must be equal in number: an extra output is another result, never an
    optional one. Only a classifier result has outputs a recording may leave out.
    """
    a, b = left.get("outputs"), right.get("outputs")
    if classifier and isinstance(a, list) and isinstance(b, list) and a and b:
        return _compare_classifier_results(a, b, tolerance)
    if not isinstance(a, list) or not a or not isinstance(b, list) or len(a) != len(b):
        raise ValueError("the archives hold a different number of outputs")
    worst, passed = 0.0, True
    for first, second in zip(a, b, strict=True):
        check = compare({"outputs": [first]}, {"outputs": [second]}, tolerance, "left", "right")
        worst, passed = max(worst, check["max_absolute_difference"]), passed and check["status"] == "pass"
    return {"status": "pass" if passed else "fail", "outputs": len(a), "max_abs": worst, "bit_identical": a == b}


def _verdict(left: Side, right: Side, distinct: list[str], unproven: list[str], basis: dict | None = None) -> dict:
    status = DISTINCT if distinct else UNPROVEN if unproven else SAME
    verdict = {"status": status, "left": left.id, "right": right.id}
    if distinct:
        verdict["differs"] = distinct
    if unproven:
        verdict["unproven"] = unproven
    if status == SAME and basis is not None:
        verdict["basis"] = basis
    return verdict


def compare_scopes(left: Side, right: Side) -> dict:
    """Return ``same``, ``distinct`` or ``unproven`` for two scopes, with every reason found."""
    distinct: list[str] = []
    unproven: list[str] = []
    sealed = {"first primary": left.native, "first reference": left.reference,
              "second primary": right.native, "second reference": right.reference}
    unreadable = [label for label, record in sealed.items() if record is None]
    if unreadable:
        return _verdict(left, right, distinct, [f"the {label} archive could not be read" for label in unreadable])
    try:
        return _compare_sealed(left, right, distinct, unproven)
    except READ_ERRORS as error:
        unproven.append(f"an archive lacks a field the comparison needs ({type(error).__name__}: {error})")
        return _verdict(left, right, distinct, unproven)


def _compare_sealed(left: Side, right: Side, distinct: list[str], unproven: list[str]) -> dict:
    records = (left.native, left.reference, right.native, right.reference)
    methods = {left.method, right.method, *(record["run"].get("method") for record in records)}
    if len(methods) != 1:
        distinct.append(f"methods differ: {sorted(str(method) for method in methods)}")
    if not (left.qualifying and right.qualifying):
        distinct.append("an exploratory or informational scope never shares obligations")
    if left.operation != right.operation:
        distinct.append(f"operations differ: {left.operation} and {right.operation}")
    for label, a, b in (("verdicts", left.verdict, right.verdict),
                        ("reviewed limits", left.reviewed_limit, right.reviewed_limit),
                        ("tolerances", left.tolerance, right.tolerance)):
        if a != b:
            distinct.append(f"{label} differ: {a!r} and {b!r}")
    for field in ("role", "mode"):
        for label, a, b in (("primary", left.native, right.native), ("reference", left.reference, right.reference)):
            if a["run"].get(field) != b["run"].get(field):
                distinct.append(f"{label} {field}s differ: {a['run'].get(field)!r} and {b['run'].get(field)!r}")
    if any(record["run"].get("mode") != "in-n4a" for record in records):
        distinct.append("an archive is not an in-n4a run")

    datasets = {record["datasetSha256"] for record in records}
    if len(datasets) != 1:
        distinct.append("the archives hold different dataset bytes")
    for record in records:
        declared = _runtime(record).get("dataset_sha256")
        if declared not in (None, record["datasetSha256"]):
            unproven.append(f"an archive declares dataset {declared[:12]} but holds {record['datasetSha256'][:12]}")

    if left.native["recipe"] != right.native["recipe"]:
        distinct.append(f"the owner recipes differ ({_learner(left.native['recipe'])} and "
                        f"{_learner(right.native['recipe'])})")
    if left.reference["recipe"] != right.reference["recipe"]:
        a, b = _learner(left.reference["recipe"]), _learner(right.reference["recipe"])
        distinct.append(f"the external reference callables differ ({a} and {b})" if a != b
                        else f"the external reference parameters differ ({a})")
    shown = (_identity(left.displayed_reference), _identity(right.displayed_reference))
    if shown[0] != shown[1]:
        fields = sorted(key for key in {*shown[0], *shown[1]} if shown[0].get(key) != shown[1].get(key))
        distinct.append("the displayed reference differs in " + ", ".join(
            f"{key} ({shown[0].get(key)!r} and {shown[1].get(key)!r})" for key in fields))
    pins, pins_one_sided = _conflicts(_runtime(left.reference), _runtime(right.reference), VERSION_PINS)
    if pins:
        distinct.append("the reference version pins conflict: " + ", ".join(pins))

    libraries = [_library(record) for record in (left.native, right.native)]
    if any(sha is None for sha, _ in libraries):
        unproven.append("a primary archive does not record its Methods library")
    elif libraries[0][0] != libraries[1][0]:
        distinct.append("the primary archives ran different Methods libraries")
    elif libraries[0][1] and libraries[1][1] and libraries[0][1] != libraries[1][1]:
        distinct.append("the primary archives ran different Methods revisions")
    inputs, inputs_one_sided = [], []
    for a, b in ((left.native, right.native), (left.reference, right.reference)):
        found = _conflicts(_runtime(a), _runtime(b), INPUT_FINGERPRINTS)
        inputs += found[0]
        inputs_one_sided += found[1]
    if inputs:
        distinct.append("the effective estimator inputs differ: " + ", ".join(inputs))

    tolerance = left.tolerance if isinstance(left.tolerance, (int, float)) and math.isfinite(left.tolerance) \
        and left.tolerance >= 0 else 0.0
    outputs = {}
    classifier = left.operation == right.operation == CLASSIFICATION
    for label, a, b in (("primary", left.native, right.native), ("reference", left.reference, right.reference)):
        try:
            outputs[label] = _compare_results(a["result"], b["result"], tolerance, classifier)
        except READ_ERRORS as error:
            distinct.append(f"the {label} outputs are not the same predictions: {error}")
        else:
            if outputs[label]["status"] != "pass":
                distinct.append(f"the {label} outputs differ beyond {tolerance:g}")

    left_runtime, right_runtime = _runtime(left.native), _runtime(right.native)
    basis = {
        "method": left.method, "operation": left.operation, "verdict": left.verdict,
        "dataset_sha256": left.native["datasetSha256"],
        "owner_recipe": {"learner": _learner(left.native["recipe"]), "sha256": _digest(left.native["recipe"])},
        "reference": {**_identity(left.displayed_reference), "recipe_sha256": _digest(left.reference["recipe"])},
        "methods_library_sha256": libraries[0][0], "methods_revision": libraries[0][1],
        "outputs": outputs, "tolerance": tolerance,
        "lineage": {"second_names_first_primary": right_runtime.get("input_archive_sha256") == left.native["sha256"],
                    "first_names_second_primary": left_runtime.get("input_archive_sha256") == right.native["sha256"]},
        "recorded_by_one_archive_only": sorted({
            *pins_one_sided, *inputs_one_sided,
            *(f"{label} output {name}" for label, found in outputs.items() for name in found.get("one_sided", ()))}),
        "primary_archives": [left.native["sha256"], right.native["sha256"]],
        "reference_archives": [left.reference["sha256"], right.reference["sha256"]],
    }
    return _verdict(left, right, distinct, unproven, basis)


def partition(sides: Mapping[str, Side | None]) -> dict:
    """Group one method's scopes into analysis scopes.

    Only scopes whose primary archives hold the same dataset bytes are candidates; the
    comparison of every candidate pair decides. A group is folded only when every pair in
    it is the same analysis. Scopes linked through a pair that is not (for example A is the
    same as B, B as C, and A differs from C) are ambiguous and none of them is folded.

    Returns ``groups`` (lists of scope identifiers with two or more members), their
    ``proofs`` (the verdict and basis of every pair inside a group), ``refused`` (the verdict
    of every candidate pair that is not the same analysis) and ``ambiguous``.
    """
    candidates: dict[str, list[str]] = defaultdict(list)
    for identifier, side in sides.items():
        if side is not None and side.native is not None:
            candidates[side.native["datasetSha256"]].append(identifier)
    groups, proofs, refused, ambiguous = [], [], [], []
    for _, identifiers in sorted(candidates.items()):
        identifiers.sort()
        if len(identifiers) < 2:
            continue
        pairs = {(a, b): compare_scopes(sides[a], sides[b]) for a, b in combinations(identifiers, 2)}
        refused += [verdict for verdict in pairs.values() if verdict["status"] != SAME]
        parent = {identifier: identifier for identifier in identifiers}

        def root(identifier, parent=parent):
            while parent[identifier] != identifier:
                parent[identifier] = parent[parent[identifier]]
                identifier = parent[identifier]
            return identifier

        for (a, b), verdict in pairs.items():
            if verdict["status"] == SAME:
                parent[root(a)] = root(b)
        components: dict[str, list[str]] = defaultdict(list)
        for identifier in identifiers:
            components[root(identifier)].append(identifier)
        for members in components.values():
            if len(members) < 2:
                continue
            if all(pairs[pair]["status"] == SAME for pair in combinations(members, 2)):
                groups.append(members)
                proofs += [pairs[pair] for pair in combinations(members, 2)]
            else:
                ambiguous.append({"members": members, "pairs": [
                    {"left": a, "right": b, "status": pairs[(a, b)]["status"]} for a, b in combinations(members, 2)]})
    return {"groups": sorted(groups), "proofs": proofs, "refused": refused, "ambiguous": ambiguous}
