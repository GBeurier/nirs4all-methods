"""Aggregate already staged SDK previews into one local preview, and audit the result.

``stage_spectral_sdk_preview`` verifies every archive it projects, so a preview it wrote is already checked. Running the stager
again over a larger base re-opens every archive of that base through Core. This tool instead *combines* previews that were each
checked by their own stager run, byte for byte, and refuses to guess:

* A (method, case) pair found in two sources is accepted only as an **extension** (the later preview holds every file of the
  earlier one unchanged, adds rows or archives, and keeps every scientific field) or as an explicitly **adjudicated** replacement
  (``--supersede METHOD/CASE=SOURCE``). Both require the same dataset, recipe and result digests, read from the archive manifests,
  for the primary and the reference archive. Anything else raises: nothing is overwritten by name.
* A **retirement** (``--retire METHOD/CASE=SOURCE``) is the one explicit way to replace an earlier measurement by a re-recording of
  the same scenario: same dataset and recipe for both archives, the primary result unchanged, the reference result within the
  case tolerance (the difference is computed and recorded), the same comparison claim; the rows bound to archive digests may change.
  ``--decisions FILE`` carries every supersession, retirement and adoption with its written reason into the merge report.
* An **adoption** (``--adopt METHOD/CASE=SOURCE``) is the one explicit way to replace the *reference* of a case by an independently
  verified one (a declared stock-package chain, the authors' package): same dataset for both archives, the primary result unchanged,
  the earlier reference result reproduced by the new one within the tolerance the case declares (computed, recorded), every host,
  variant, library and identity row kept, the earlier files all present. The rows measured against the reference (comparison,
  C++ pipeline, direct controls) are re-derived by the later staging; they may change but not disappear.
  A case that carries ``referenceAdoption`` (a stock R SDK run promoted to the scope's reference, see ``reference_adoption``) is
  adopted under that proof instead: the proof binds the old and the new archives and the original case row for row, the earlier
  NumPy reference, its identity proof and its links are kept, the declared parameters and adapter are identical, and the rows are
  compared within the case's own typed spectral tolerance (absolute, never the proof's). Without a valid proof it is refused.
* A matched receipt that only **grows** (the earlier host groups present and equal, new groups added) is an extension.
* Cases with different ids stay separate scopes, even when they describe the same scenario.
* The packaged ``runtime/`` and the registered ``runtimes/<id>/`` come from one named source (more can be added with
  ``--wasm-runtime ID=DIR``). Which packaged runtime a WASM archive replays on is never copied from a source: ``wasmRuntime`` is
  derived again after the merge by the owner's ``wasm_replay_runtimes.route`` from the five digests each archive recorded, and
  ``verify`` re-checks it with the same helper (the stager's Core-based check is ``stager-verify``).
* ``--link`` hardlinks the (immutable) files of the sources that share a volume with the output instead of copying them.

``verify`` needs only the standard library: archive manifests are re-hashed, every referenced file must exist, every ``run.json``
that records a revision or library digest must match the candidate, and forbidden strings (an older candidate) must not occur.
``stager-verify`` additionally runs the stager's own Core-based verifiers once over the aggregate.

    merge  --source NAME=DIR ... --runtime-from NAME --out DIR --report FILE [--supersede METHOD/CASE=SOURCE ...]
           [--retire METHOD/CASE=SOURCE ...] [--adopt METHOD/CASE=SOURCE ...] [--decisions FILE] [--wasm-runtime ID=DIR ...] [--link]
    verify --preview DIR --revision SHA [--library-sha NAME=SHA ...] [--forbid TEXT ...]
    stager-verify --preview DIR --core-sdk index.js --node NODE [--lineage FILE] [--workers N]
"""

import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from benchmarks.cross_binding import reference_adoption, wasm_replay_runtimes
from benchmarks.cross_binding.diagnostic_direct_evidence import (
    FIELD as DIAGNOSTIC_DIRECT,
)
from benchmarks.cross_binding.diagnostic_external_boundaries import (
    FIELD as DIAGNOSTIC_BOUNDARIES,
)
from benchmarks.cross_binding.diagnostic_procedure_routes import (
    RECEIPT as PROCEDURE_HOST_RECEIPT,
)
from benchmarks.cross_binding.mdatools_monitoring import FIELD as MDATOOLS_MONITORING
from benchmarks.cross_binding.retention.publication import FIELD as RETENTION_HOSTS
from benchmarks.cross_binding.spectral_direct_evidence import FIELD as SPECTRAL_DIRECT
from benchmarks.cross_binding.stack_host_evidence import FIELD as STACK_HOSTS

RECEIPT = "comparison-index.json"
IDENTITY_MEMBERS = ("dataset.json", "recipe.json", "result.json")
# Case fields that a richer later staging of the same case may add to (a list may only grow, a scalar may only appear).
ADDITIVE_CASE_KEYS = frozenset({"variantArchives", "cppNative", "cppReference", "wasmReplay", "spectralHostReceipt",
                                "predictionHostReceipt", "selectionHostReceipt", "diagnosticHostReceipt",
                                "diagnosticProcedureHostReceipt",
                                "classificationBuilds", "classificationHostRuns", "classificationLibraryReceipt",
                                "diagnosticReferenceRefresh", "stockPredictionReference",
                                "buildConformance", "diagnosticBuilds", "partitionBuilds", "selectionBuilds",
                                "hostChecks", "libraryArchives", "referenceIdentity", "directControls",
                                DIAGNOSTIC_DIRECT, DIAGNOSTIC_BOUNDARIES, MDATOOLS_MONITORING, RETENTION_HOSTS,
                                SPECTRAL_DIRECT, STACK_HOSTS})
# Scenario fields that a richer later staging of the same case may add to: a list may only grow, every earlier entry kept
# (``variants`` is checked on its own; ``libraries`` lists the third-party results a re-staging attached to the same archives).
ADDITIVE_SCENARIO_KEYS = frozenset({"libraries"})
# Case fields that must never differ between two stagings of one case, adjudicated or not.
SCIENTIFIC_CASE_KEYS = frozenset({"id", "label", "kind", "language", "comparison", "tolerance", "exploratory", "outputKind",
                                  "native", "reference", "archiveScenario", "orderDifferences", "matchedReceipt",
                                  "reviewedLimit"})
# What a retirement may re-derive: rows computed from the re-recorded archives (the claim itself is compared separately).
# ``directControls`` is additive for an extension (a later staging may add direct C++ controls to a case) and re-derivable here.
RETIRABLE_ROWS = frozenset({"comparison", "directControls"})
COMPARISON_CLAIM = ("left", "right", "metric", "tolerance", "status")
# Scenario fields that are read off the re-recorded archives (the reference's version and score, the measured delta, the notes that
# quote them). A retirement records their change; every other field of the scenario, the reference's name and symbol included, must stay.
RETIRABLE_SCENARIO_FIELDS = {"reference": frozenset({"version", "score", "note"}), "native": frozenset({"referenceDelta", "note"})}
# The recipe parameters that state the shape of the fitted matrix. A third-party archive that asserted a wrong shape may be replaced
# by its re-run with the true one (``refreshed_library_archives``); no other recipe field may move.
SHAPE_PARAMS = ("n_samples", "n_features")
# Run-environment fields that record a measurement of time, never a version: left out of the recorded environment changes.
TIMING_MARKERS = ("elapsed", "timing")
# Files a later staging may legitimately rewrite when it adds host rows (they list archives, they are not evidence themselves).
REWRITABLE_FILES = frozenset({"spectral-hosts.json", "prediction-hosts.json"})
# Files that may grow when a later staging adds measured routes to them (see ``receipt_growth``).
GROWING_FILES = frozenset({"matched-receipt.json", PROCEDURE_HOST_RECEIPT})
# What an adoption may re-state: the reference and the comparison made with it; the rows computed from the archives of the case.
ADOPTED_ROWS = frozenset({"reference", "comparison"})
RESTATED_CASE_KEYS = frozenset({"classOutputs", "diagnosticFields", "archiveSha256", "referenceScenario", "scientificControl"})
# Rows measured against the reference: re-measured by the later staging, they may change but must not disappear.
REMEASURED_CASE_KEYS = frozenset({"cppReference", "cppNative", "directControls"})
# The C++ pipeline row is ``cppReference`` while the C++ SDK is the canonical reference and ``cppNative`` once an independent
# reference is canonical (``adopt_reference_chain``): one operand under two names, either keeps it.
C_PLUS_PLUS_OPERANDS = frozenset({"cppReference", "cppNative"})
# Rows bound to the digest of the primary archive or to the reference identity: kept, only growing.
HOST_BOUND_CASE_KEYS = ADDITIVE_CASE_KEYS - REMEASURED_CASE_KEYS - {"libraryArchives"}
ADOPTION_NATIVE_FIELDS = frozenset({"referenceCheck", "referenceDelta", "note"})
# The identity an archive records depends on its host: Python SDK prediction runs record methods_revision /
# methods_library_sha256 (see pipeline_qualification.prediction_runtime_identity), native C++ pipeline runs also library_sha256.
REVISION_FIELDS = ("library_revision", "methods_revision")
LIBRARY_FIELDS = ("native_library_sha256", "methods_library_sha256", "library_sha256")
# Case fields derived from the archives and the packaged runtimes of the preview that holds the case: never compared between two
# stagings, routed again for the aggregate (``route_runtimes``).
DERIVED_CASE_KEYS = frozenset({wasm_replay_runtimes.FIELD})


class ConflictError(ValueError):
    """Two sources disagree about a case and no rule or adjudication admits the later one."""


def dump(value) -> str:
    """The stager's own JSON convention (``pipeline_qualification.write_json``): the sources round-trip byte for byte."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def tree(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): digest(path) for path in sorted(root.rglob("*")) if path.is_file()}


def archive_members(path: Path) -> dict[str, str]:
    """Member digests of an ``.n4a`` container; every member is re-hashed against its manifest."""
    with zipfile.ZipFile(path) as container:
        manifest = json.loads(container.read("manifest.json"))
        members = {}
        for member in manifest["members"]:
            data = container.read(member["path"])
            if len(data) != member["byte_length"] or sha256(data).hexdigest() != member["sha256"]:
                raise ConflictError(f"{path}: member {member['path']} does not match its manifest")
            members[member["path"]] = member["sha256"]
        return members


def identity(root: Path, relative: str) -> dict[str, str | None]:
    members = archive_members(root / relative)
    return {name: members.get(name) for name in IDENTITY_MEMBERS}


class Source:
    def __init__(self, name: str, root: Path):
        self.name, self.root = name, root
        self.index = json.loads((root / "index.json").read_bytes())
        self.receipts: dict[str, dict] = {}
        for method in self.index:
            path = root / method / RECEIPT
            if path.is_file():
                self.receipts[method] = json.loads(path.read_bytes())

    def cases(self):
        for method, entry in self.index.items():
            scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
            identifiers = [case["id"] for case in entry["cases"]]
            if len(scenarios) != len(entry["scenarios"]) or set(scenarios) != set(identifiers) or len(set(identifiers)) != len(identifiers):
                raise ConflictError(f"{self.name}: {method} has inconsistent scenarios and cases")
            for case in entry["cases"]:
                yield method, case, scenarios[case["id"]]

    def receipt_case(self, method: str, identifier: str):
        return next((case for case in self.receipts.get(method, {}).get("cases", []) if case["id"] == identifier), None)


class Choice:
    def __init__(self, source: Source, method: str, case: dict, scenario: dict):
        self.source, self.method, self.case, self.scenario = source, method, case, scenario
        self.receipt = source.receipt_case(method, case["id"])

    @property
    def directory(self) -> Path:
        return self.source.root / self.method / self.case["id"]


def comparable(case: dict) -> dict:
    """The case row without the fields that are derived for the preview that holds it."""
    return {key: value for key, value in case.items() if key not in DERIVED_CASE_KEYS}


def _grows(earlier, later) -> bool:
    if isinstance(earlier, list) and isinstance(later, list):
        return all(item in later for item in earlier)
    if isinstance(earlier, dict) and isinstance(later, dict) and set(earlier) == set(later) == {"operands", "comparisons"}:
        return all(isinstance(earlier[key], list) and isinstance(later[key], list)
                   and _grows(earlier[key], later[key]) for key in earlier)
    return earlier == later


def _members(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as container:
        return {name: container.read(name) for name in ("dataset.json", "recipe.json", "result.json")}


def _restates_params(step: dict) -> bool:
    """``ambient_parameters`` of a recipe step that only repeats entries its own ``params`` already hold."""
    ambient, params = step.get("ambient_parameters"), step.get("params")
    return isinstance(ambient, dict) and isinstance(params, dict) and all(key in params and params[key] == value
                                                                          for key, value in ambient.items())


def _without_shape(recipe):
    """The recipe without its shape parameters and without any ``ambient_parameters`` that only restate ``params``."""
    if isinstance(recipe, dict):
        skipped = SHAPE_PARAMS + (("ambient_parameters",) if _restates_params(recipe) else ())
        return {key: _without_shape(value) for key, value in recipe.items() if key not in skipped}
    if isinstance(recipe, list):
        return [_without_shape(item) for item in recipe]
    return recipe


def _shape_params(recipe) -> list:
    if isinstance(recipe, dict):
        return [(key, value) for key, value in sorted(recipe.items()) if key in SHAPE_PARAMS] + [
            item for value in recipe.values() for item in _shape_params(value)]
    return [item for value in recipe for item in _shape_params(value)] if isinstance(recipe, list) else []


def refreshed_library_archives(earlier: Choice, later: Choice) -> tuple[list[dict], list[str]]:
    """Which library archives of ``earlier`` ``later`` replaced by a re-run, and what is wrong with each replacement.

    A replacement is admitted only when it keeps the archive's path and label, has the same dataset and result bytes, differs
    in the recipe by nothing but its shape parameters (and an ``ambient_parameters`` block that restates ``params``), and states
    the shape of the fitted matrix of its dataset."""
    kept = {json.dumps(item, sort_keys=True) for item in later.case.get("libraryArchives", [])}
    successors = {(item["path"], item.get("label")): item for item in later.case.get("libraryArchives", [])}
    refreshed, problems = [], []
    for old in earlier.case.get("libraryArchives", []):
        if json.dumps(old, sort_keys=True) in kept:
            continue
        new = successors.get((old["path"], old.get("label")))
        if new is None:
            problems.append(f"library archive {old['path']} is lost")
            continue
        before, after = _members(earlier.source.root / old["path"]), _members(later.source.root / new["path"])
        for member in ("dataset.json", "result.json"):
            if before[member] != after[member]:
                problems.append(f"library archive {old['path']}: {member} differs")
        old_recipe, new_recipe = json.loads(before["recipe.json"]), json.loads(after["recipe.json"])
        if _without_shape(old_recipe) != _without_shape(new_recipe):
            problems.append(f"library archive {old['path']}: the recipe differs beyond its shape parameters")
        fit = json.loads(after["dataset.json"]).get("fit", {}).get("x")
        true_shape = {"n_samples": len(fit), "n_features": len(fit[0])} if fit and isinstance(fit[0], list) else None
        stated = _shape_params(new_recipe)
        if true_shape is None or not stated or any(true_shape[key] != value for key, value in stated):
            problems.append(f"library archive {old['path']}: the recipe does not state the shape of its fitted matrix {true_shape}")
        refreshed.append({"path": old["path"], "label": old.get("label"), "earlier_sha256": old.get("sha256"),
                          "later_sha256": new.get("sha256"), "recipe_shape": {"earlier": _shape_params(old_recipe),
                                                                              "later": stated}})
    return refreshed, problems


def _appended_receipt_rows(earlier: dict, later: dict) -> tuple[list, list] | None:
    """Return appended runs and comparisons when the entire earlier case is preserved."""
    if not isinstance(earlier, dict) or not isinstance(later, dict):
        return None
    keys = {"runs", "comparisons"}
    if {key: value for key, value in earlier.items() if key not in keys} != {
        key: value for key, value in later.items() if key not in keys
    }:
        return None
    for key in keys:
        old, new = earlier.get(key), later.get(key)
        if not isinstance(old, list) or not isinstance(new, list) or new[:len(old)] != old:
            return None
    return later["runs"][len(earlier["runs"]):], later["comparisons"][len(earlier["comparisons"]):]


def _fold_receipt_routes(earlier: dict, later: dict) -> list[str] | None:
    """Recognize a fold receipt that appends one comparison per new binding run."""
    if (added := _appended_receipt_rows(earlier, later)) is None:
        return None
    runs, comparisons = added
    if any(not isinstance(run, dict) or run.get("role") != "binding" or not isinstance(run.get("id"), str)
           for run in runs) or any(not isinstance(row, dict) for row in comparisons):
        return None
    ids = [run["id"] for run in runs]
    if (len(set(ids)) != len(ids) or set(ids) & {run.get("id") for run in earlier["runs"]}
            or [row.get("route") for row in comparisons] != ids):
        return None
    return ids


def _direct_prediction_routes(earlier: dict, later: dict) -> list[str] | None:
    """Recognize new standalone operands without changing the paired SDK measurements."""
    if (added := _appended_receipt_rows(earlier, later)) is None:
        return None
    runs, comparisons = added
    if (not runs or any(not isinstance(run, dict) or not isinstance(run.get("id"), str)
                        or run.get("mode") != "out-n4a" or run.get("role") not in {"reference", "direct"}
                        for run in runs)):
        return None
    ids = {run["id"] for run in runs}
    old_ids = {run["id"] for run in earlier["runs"]}
    if len(ids) != len(runs) or ids & old_ids:
        return None
    operands = ids | old_ids
    covered = set()
    for row in comparisons:
        if not isinstance(row, dict) or any(not isinstance(row.get(side), str) for side in ("left", "right")):
            return None
        pair = {row["left"], row["right"]}
        if not pair <= operands or not pair & ids:
            return None
        covered.update(pair & ids)
    return sorted(ids) if covered == ids else None


def receipt_growth(before: Path, after: Path) -> list[str] | None:
    """Return added measurement groups or routes, or ``None`` if earlier evidence changed.

    Match host groups as a multiset because one scenario ID labels several groups. Preserve all earlier runs and
    comparisons in order when adding routes to a case."""
    old, new = json.loads(before.read_bytes()), json.loads(after.read_bytes())
    if before.name == PROCEDURE_HOST_RECEIPT:
        if (set(old) != set(new) or set(old) != {"id", "runs", "comparisons"} or old["id"] != new["id"]
                or any(old[key] != new[key][:len(old[key])] for key in ("runs", "comparisons"))):
            return None
        added = new["runs"][len(old["runs"]):]
        ids = [run["id"] for run in added]
        if not ids or len(ids) != len(set(ids)) or set(ids) & {run["id"] for run in old["runs"]}:
            return None
        return ids
    added_routes = []
    if old.get("type") == new.get("type") == "folds":
        added_routes = _fold_receipt_routes(old.pop("case", None), new.pop("case", None))
    elif ("type" not in old and "type" not in new and old.get("case") != new.get("case")
          and old.get("schema") == new.get("schema") == "nirs4all-methods.matched-route-case.v1"):
        added_routes = _direct_prediction_routes(old.pop("case", None), new.pop("case", None))
    if added_routes is None:
        return None
    if not isinstance(old.get("hosts"), list) or not isinstance(new.get("hosts"), list):
        return None
    if {key: value for key, value in old.items() if key != "hosts"} != {key: value for key, value in new.items() if key != "hosts"}:
        return None
    left = [(json.dumps(group, sort_keys=True, ensure_ascii=False), group) for group in new["hosts"]]
    for group in old["hosts"]:
        key = json.dumps(group, sort_keys=True, ensure_ascii=False)
        match = next((position for position, (candidate, _) in enumerate(left) if candidate == key), None)
        if match is None:
            return None
        del left[match]
    return sorted([*added_routes, *(str(group.get("id")) if isinstance(group, dict) else str(group) for _, group in left)])


def adjudicate(earlier: Choice, later: Choice, winner: str | None) -> dict:
    """Decide between two stagings of one (method, case). Returns the decision record, or raises ConflictError."""
    label = f"{earlier.method}/{earlier.case['id']}"
    problems: list[str] = []
    ids = {}
    for role in ("native", "reference"):
        ids[role] = (identity(earlier.source.root, earlier.case[role]), identity(later.source.root, later.case[role]))
        if ids[role][0] != ids[role][1]:
            raise ConflictError(f"{label}: the {role} archives of {earlier.source.name} and {later.source.name} disagree on "
                                f"dataset, recipe or result digests: {ids[role]}")
    for key in sorted(SCIENTIFIC_CASE_KEYS):
        if earlier.case.get(key) != later.case.get(key):
            problems.append(f"case field {key} differs")
    for key in sorted(set(earlier.case) | set(later.case)):
        if key not in SCIENTIFIC_CASE_KEYS | ADDITIVE_CASE_KEYS | DERIVED_CASE_KEYS and earlier.case.get(key) != later.case.get(key):
            problems.append(f"case field {key} differs")
    refreshed: list[dict] = []
    for key in sorted(ADDITIVE_CASE_KEYS & set(earlier.case)):
        if _grows(earlier.case[key], later.case.get(key)):
            continue
        if key == "libraryArchives" and winner == later.source.name:  # only an explicit decision replaces an archive by its re-run
            refreshed, refresh_problems = refreshed_library_archives(earlier, later)
            problems += refresh_problems
        else:
            problems.append(f"case field {key} is not preserved")
    if earlier.scenario.get("comparisonProtocol") != later.scenario.get("comparisonProtocol"):
        problems.append("comparison protocol differs")
    if problems:  # scientific claims are never adjudicated away
        raise ConflictError(f"{label}: {', '.join(problems)}")
    before, after = tree(earlier.directory), tree(later.directory)
    changed = sorted(name for name in before if name in after and before[name] != after[name])
    missing = sorted(name for name in before if name not in after)
    grown = {name: added for name in changed if Path(name).name in GROWING_FILES
             and (added := receipt_growth(earlier.directory / name, later.directory / name)) is not None}
    binding_changed = sorted(name for name in changed if Path(name).name not in REWRITABLE_FILES and name not in grown)
    scenario_changed = sorted(key for key in set(earlier.scenario) | set(later.scenario)
                              if key != "variants" and earlier.scenario.get(key) != later.scenario.get(key))
    scenario_grown = [key for key in scenario_changed if key in ADDITIVE_SCENARIO_KEYS
                      and _grows(earlier.scenario.get(key) or [], later.scenario.get(key) or [])]
    variants_grow = _grows(earlier.scenario.get("variants", []), later.scenario.get("variants", []))
    extension = (not missing and not binding_changed and all(key in scenario_grown for key in scenario_changed)
                 and variants_grow)
    record = {"method": earlier.method, "case": earlier.case["id"], "earlier": earlier.source.name, "later": later.source.name,
              "identity_sha256": {role: ids[role][0] for role in ids}, "files_changed": changed, "files_missing_in_later": missing,
              "files_added": sorted(name for name in after if name not in before), "scenario_fields_changed": scenario_changed,
              "identical": before == after and comparable(earlier.case) == comparable(later.case)
                           and earlier.scenario == later.scenario}
    if grown:
        record["matched_receipt_added_hosts"] = grown
    if record["identical"]:
        return {**record, "decision": "identical", "kept": later.source.name}
    if extension:
        return {**record, "decision": "extension", "kept": later.source.name}
    if winner is None:
        raise ConflictError(f"{label}: competing provenance between {earlier.source.name} and {later.source.name} "
                            f"(changed {binding_changed or 'rows'}, scenario fields {scenario_changed}, missing {missing}); "
                            f"decide explicitly with --supersede {earlier.method}/{earlier.case['id']}=SOURCE")
    if winner not in (earlier.source.name, later.source.name):
        raise ConflictError(f"{label}: --supersede names {winner}, which is neither {earlier.source.name} nor {later.source.name}")
    record = {**record, "decision": "adjudicated", "kept": winner, "differences": {"binding_files": binding_changed}}
    if refreshed:
        record["refreshed_library_archives"] = refreshed
    return record


def _flatten(value, path=""):
    if isinstance(value, list):
        for position, item in enumerate(value):
            yield from _flatten(item, f"{path}[{position}]")
    else:
        yield path, value


def _output_values(output: dict) -> dict[str, list]:
    """The (path, value) leaves of one result output by part: ``""`` for its ``values`` and one entry per named field of a diagnostic
    output (``controls`` and every other key are not part of the compared result)."""
    parts = {"": list(_flatten(output["values"]))} if "values" in output else {}
    fields = output.get("fields")
    if isinstance(fields, dict):
        for name in sorted(fields):
            field = fields[name]
            parts[name] = list(_flatten(field.get("values") if isinstance(field, dict) else field))
    return parts


def result_difference(earlier: Choice, later: Choice, role: str, *, superset: bool = False) -> dict:
    """Largest absolute difference between the outputs of two result.json files of one role, relative to the earlier output's scale.

    The sample identities and the shapes must agree exactly; anything not numeric must be equal. With ``superset`` the later result
    may expose more outputs than the earlier one (each earlier output is compared with the later output of its name)."""
    results = []
    for choice in (earlier, later):
        with zipfile.ZipFile(choice.source.root / choice.case[role]) as container:
            results.append(json.loads(container.read("result.json")))
    names = [[output.get("name") for output in result.get("outputs", ())] for result in results]
    if not names[0] or (names[0] != names[1] and not (superset and set(names[0]) <= set(names[1]))):
        raise ConflictError(f"{earlier.method}/{earlier.case['id']}: the {role} result outputs differ ({names})")
    later_outputs = {output.get("name"): output for output in results[1]["outputs"]}
    largest, scale, compared = 0.0, 0.0, 0
    for before, after in ((output, later_outputs[output.get("name")]) for output in results[0]["outputs"]):
        if before.get("sample_ids") != after.get("sample_ids"):
            raise ConflictError(f"{earlier.method}/{earlier.case['id']}: the {role} sample identities of {before.get('name')} differ")
        old, new = _output_values(before), _output_values(after)
        if (not set(old) <= set(new) if superset else set(old) != set(new)) or any(
                [path for path, _ in leaves] != [path for path, _ in new[part]] for part, leaves in old.items()):
            raise ConflictError(f"{earlier.method}/{earlier.case['id']}: the {role} output shape of {before.get('name')} differs")
        for part, leaves in old.items():
            for (_, x), (_, y) in zip(leaves, new[part]):
                if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and not isinstance(y, bool):
                    largest, scale, compared = max(largest, abs(x - y)), max(scale, abs(x)), compared + 1
                elif x != y:
                    raise ConflictError(f"{earlier.method}/{earlier.case['id']}: a non-numeric {role} output value differs")
    if not compared:
        raise ConflictError(f"{earlier.method}/{earlier.case['id']}: the {role} result holds no numeric value to compare")
    return {"outputs": len(names[0]), "values_compared": compared, "max_abs_difference": largest,
            "earlier_scale": scale, "relative_to_scale": largest / scale if scale else (0.0 if largest == 0 else float("inf"))}


def _environment_changes(earlier: Choice, later: Choice, role: str) -> dict:
    """Versions and revisions that differ between the run.json files of one role (timing fields are not versions)."""
    runs = []
    for choice in (earlier, later):
        with zipfile.ZipFile(choice.source.root / choice.case[role]) as container:
            runs.append(json.loads(container.read("run.json")).get("runtime", {}))
    return {key: [runs[0].get(key), runs[1].get(key)] for key in sorted(set(runs[0]) | set(runs[1]))
            if runs[0].get(key) != runs[1].get(key) and not any(marker in key for marker in TIMING_MARKERS)}


def retirement(earlier: Choice, later: Choice, reason: str | None) -> dict:
    """Replace an earlier measurement of a scenario by its re-recording, or raise ConflictError.

    The scenario must be the same measurement of the same data: equal dataset and recipe digests for the primary and the reference
    archive, an unchanged primary result, the same comparison claim (the measured value may move), every scientific field equal. The
    reference result may differ only within the case tolerance (computed here, recorded). The rows that are computed from the archives
    (``comparison`` value, ``directControls``, host rows bound to archive digests, C++ pipeline rows) are re-derived by the later
    staging; they may change but must not disappear."""
    label = f"{earlier.method}/{earlier.case['id']}"
    if not reason:
        raise ConflictError(f"{label}: a retirement needs a written reason")
    problems: list[str] = []
    for key in sorted(SCIENTIFIC_CASE_KEYS - RETIRABLE_ROWS):
        if earlier.case.get(key) != later.case.get(key):
            problems.append(f"case field {key} differs")
    claims = [{name: choice.case.get("comparison", {}).get(name) for name in COMPARISON_CLAIM} for choice in (earlier, later)]
    if claims[0] != claims[1]:
        problems.append(f"the comparison claim differs ({claims[0]} vs {claims[1]})")
    for key in sorted(set(earlier.case) | set(later.case)):
        if key not in SCIENTIFIC_CASE_KEYS | ADDITIVE_CASE_KEYS | DERIVED_CASE_KEYS and earlier.case.get(key) != later.case.get(key):
            problems.append(f"case field {key} differs")
    for key in sorted(ADDITIVE_CASE_KEYS & set(earlier.case)):
        before, after = earlier.case[key], later.case.get(key)
        if after is None or (isinstance(before, (list, dict)) and len(after) < len(before)):
            problems.append(f"case field {key} is lost")
    if earlier.scenario.get("comparisonProtocol") != later.scenario.get("comparisonProtocol"):
        problems.append("comparison protocol differs")
    scenario_changes = {}
    for key in sorted(set(earlier.scenario) | set(later.scenario)):
        before, after = earlier.scenario.get(key), later.scenario.get(key)
        if key == "variants" or before == after or (
            key in ADDITIVE_SCENARIO_KEYS and _grows(before or [], after or [])
        ):
            continue
        allowed = RETIRABLE_SCENARIO_FIELDS.get(key)
        if not (allowed and isinstance(before, dict) and isinstance(after, dict)):
            problems.append(f"scenario field {key} differs")
            continue
        moved = {name for name in set(before) | set(after) if before.get(name) != after.get(name)}
        if moved - allowed:
            problems.append(f"scenario field {key}.{sorted(moved - allowed)} differs")
        scenario_changes.update({f"{key}.{name}": [before.get(name), after.get(name)] for name in sorted(moved & allowed)
                                 if name != "note"})
    if len(later.scenario.get("variants", [])) < len(earlier.scenario.get("variants", [])):
        problems.append("scenario variants are lost")
    identities = {}
    for role in ("native", "reference"):
        identities[role] = (identity(earlier.source.root, earlier.case[role]), identity(later.source.root, later.case[role]))
        for member in ("dataset.json", "recipe.json"):
            if identities[role][0][member] != identities[role][1][member]:
                problems.append(f"the {role} {member} differs")
    if identities["native"][0]["result.json"] != identities["native"][1]["result.json"]:
        problems.append("the native result.json differs")
    if problems:
        raise ConflictError(f"{label}: not a retirement of the same measurement: {', '.join(problems)}")
    tolerance = (later.case.get("comparison") or {}).get("tolerance")
    reference = {"result_identical": identities["reference"][0]["result.json"] == identities["reference"][1]["result.json"]}
    if not reference["result_identical"]:
        reference.update(result_difference(earlier, later, "reference"))
        if not isinstance(tolerance, (int, float)) or not reference["relative_to_scale"] <= tolerance:
            raise ConflictError(f"{label}: the reference result moved by {reference['relative_to_scale']:.3e} of its scale, "
                                f"outside the case tolerance {tolerance}")
    before, after = tree(earlier.directory), tree(later.directory)
    if before == after and comparable(earlier.case) == comparable(later.case) and earlier.scenario == later.scenario:
        raise ConflictError(f"{label}: nothing to retire, the two stagings are identical")
    return {"method": earlier.method, "case": earlier.case["id"], "earlier": earlier.source.name, "later": later.source.name,
            "decision": "retired", "kept": later.source.name, "reason": reason,
            "identity_sha256": {role: identities[role][1] for role in identities},
            "archive_sha256": {role: [digest(earlier.source.root / earlier.case[role]), digest(later.source.root / later.case[role])]
                               for role in ("native", "reference")},
            "environment_changes": {role: _environment_changes(earlier, later, role) for role in ("native", "reference")},
            "reference_result": reference, "scenario_changes": scenario_changes,
            "comparison": [earlier.case.get("comparison"), later.case.get("comparison")],
            "files_changed": sorted(name for name in before if name in after and before[name] != after[name]),
            "files_missing_in_later": sorted(name for name in before if name not in after),
            "files_added": sorted(name for name in after if name not in before)}


def declared_tolerance(case: dict) -> float | None:
    """The largest non-zero tolerance a case declares for the fields it compares (``atol`` / ``rtol`` of its field rows)."""
    values = [row[key] for name in ("classOutputs", "diagnosticFields") for row in case.get(name, ())
              for key in ("atol", "rtol") if isinstance(row.get(key), (int, float)) and not isinstance(row.get(key), bool)]
    values = [value for value in values if value > 0]
    return max(values) if values else None


PROOF_ERRORS = (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile, json.JSONDecodeError)


def adoption_proof(earlier: Choice, later: Choice) -> tuple[dict | None, list[str]]:
    """The checked ``referenceAdoption`` of a later case, as ``(proof, problems)``.

    ``(None, [])`` is an adoption without a proof (the generic rule applies). A later reference archive that derives from another
    archive must have a proof, an invalid proof is a problem, and so is an earlier case the proof does not describe row for row."""
    root = later.source.root
    try:
        derived = reference_adoption.derived_from(root / later.case["reference"])
    except PROOF_ERRORS as error:
        return None, [f"the later reference archive cannot be read: {error}"]
    if "referenceAdoption" not in later.case:
        return None, ["the later reference archive derives from another archive but the case carries no referenceAdoption"] if derived else []
    problems = ["an adopted reference is not adopted again"] if "referenceAdoption" in earlier.case else []
    try:
        record = reference_adoption.check_case(root, later.method, later.case, later.scenario)
        proof = reference_adoption.check_proof(root, later.method, later.case)
        if error := reference_adoption.previous_state_error(proof, earlier.case, earlier.scenario):
            problems.append(error)
        previous = proof["previous"]
        if digest(earlier.source.root / earlier.case["reference"]) != previous["reference_archive_sha256"]:
            problems.append("the earlier reference archive is not the one the adoption proof names")
        pinned = earlier.case.get("referenceIdentity")
        if pinned and (not (earlier.source.root / pinned["proof"]).is_file() or digest(earlier.source.root / pinned["proof"]) != pinned["sha256"]):
            problems.append("the earlier case's reference identity proof does not match its recorded sha256")
        if (wanted := previous.get("reference_identity_sha256")) is not None:
            kept = earlier.source.root / earlier.method / reference_adoption.IDENTITY_PROOF
            if not kept.is_file() or digest(kept) != wanted:
                problems.append("the earlier reference identity proof is not the one the adoption proof names")
        problems += receipt_links_problems(earlier, later)
    except PROOF_ERRORS as error:
        return None, problems + [f"referenceAdoption: {error}"]
    if problems:
        return None, [f"referenceAdoption: {item}" for item in problems]
    summary = {key: record[key] for key in ("proof_sha256", "tolerance", "adapter", "source_archive_sha256", "adopted_archive_sha256",
                                            "earlier_reference_archive_sha256", "earlier_reference_rows")}
    summary["tolerance_source"] = "the case's typed absolute spectral tolerance, equal in both stagings"
    return {"record": record, "proof": proof, "summary": summary}, []


def receipt_links_problems(earlier: Choice, later: Choice) -> list[str]:
    """Every run and comparison link of the earlier receipt is still in the later one (a link may only gain its two routing keys)."""
    if not earlier.receipt:
        return []
    if not later.receipt:
        return ["the later staging dropped the comparison receipt of the case"]
    old, new = earlier.receipt, later.receipt
    problems = []
    if {key: value for key, value in old.items() if key not in ("runs", "comparisons")} != {
            key: value for key, value in new.items() if key not in ("runs", "comparisons")}:
        problems.append("the comparison receipt changed beyond its runs and comparisons")
    if not all(run in new.get("runs", []) for run in old.get("runs", [])):
        problems.append("a run of the earlier comparison receipt is not kept")
    if not all(reference_adoption.link_retained(row, new.get("comparisons", [])) for row in old.get("comparisons", [])):
        problems.append("a comparison link of the earlier receipt is not kept")
    return problems


def adopted_files_problems(earlier: Choice, before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Files of the earlier case an adoption may not rewrite (a missing one is refused by the generic rule): only the C++ archive
    measured against the old reference is re-sealed."""
    remeasured = bool(earlier.case.get("cppNative"))
    rewritten = sorted(name for name in before if name in after and before[name] != after[name]
                       and not (remeasured and name.startswith(reference_adoption.REMEASURED_PREFIX)))
    return [f"archives or files of the earlier case were rewritten: {rewritten[:5]}"] if rewritten else []


def reference_role_exchange(earlier: Choice, later: Choice) -> tuple[dict, dict] | None:
    """Find a library promoted to reference while the former reference is retained as a live library run."""
    if earlier.case.get("kind") != "spectra" or later.case.get("kind") != "spectra":
        return None
    before = earlier.case.get("libraryArchives", [])
    after = later.case.get("libraryArchives", [])
    old_rows = earlier.scenario.get("libraries") or []
    new_rows = later.scenario.get("libraries") or []
    if len(before) != len(old_rows) or len(after) != len(new_rows):
        return None
    dropped = [(link, row) for link, row in zip(before, old_rows) if link not in after]
    if len(dropped) != 1:
        return None
    promoted, old_row = dropped[0]
    successors = [(link, row) for link, row in zip(after, new_rows) if link not in before]

    def replayed(old_path: str, new_path: str, old_measurement: dict, new_measurement: dict, role: str) -> bool:
        for field in ("language", "name", "symbol", "version"):
            if not old_measurement.get(field) or old_measurement[field] != new_measurement.get(field):
                return False
        old = earlier.source.root / old_path
        new = later.source.root / new_path
        with zipfile.ZipFile(new) as archive:
            run = json.loads(archive.read("run.json"))
        return (run.get("role") == role and run.get("mode") == "in-n4a"
                and run.get("runtime", {}).get("source_reference_archive_sha256") == digest(old)
                and _members(old) == _members(new))

    try:
        if (replayed(promoted["path"], later.case["reference"], old_row, later.scenario["reference"], "reference")
                and any(replayed(earlier.case["reference"], link["path"], earlier.scenario["reference"], row, "third_party")
                        for link, row in successors)):
            return promoted, old_row
    except PROOF_ERRORS:
        return None
    return None


def adoption(earlier: Choice, later: Choice, reason: str | None) -> dict:
    """Replace the reference of an earlier staging by an independently verified one, or raise ConflictError.

    The primary archive must be the same measurement of the same data (equal dataset, recipe and result; a re-recording may differ in
    ``run.json`` only, which is recorded) and the reference archives must hold the same dataset. The earlier reference result must be
    reproduced by the new reference within the tolerance the case declares for its fields (computed here, recorded; the later result
    may expose more outputs). Every file of the earlier case stays; the host, variant, library and identity rows stay, only growing;
    rows measured against the reference (comparison, C++ pipeline, direct controls) are re-derived and must not disappear. The
    scenario may change its ``reference`` row, grow its ``libraries``, variants and basis note, and re-state the reference check of
    its ``native`` row. A spectral library may exchange roles with the previous reference when the new archives retain the earlier
    data, recipe and results and name the runs they replayed. A re-recorded primary archive cannot carry host rows bound to its digest."""
    label = f"{earlier.method}/{earlier.case['id']}"
    if not reason:
        raise ConflictError(f"{label}: an adoption needs a written reason")
    problems: list[str] = []
    proof, proof_problems = adoption_proof(earlier, later)
    if proof_problems:  # a refused proof is final: the generic rules below would read archives the proof already found unreadable
        raise ConflictError(f"{label}: not an adoption of an independent reference: {', '.join(proof_problems)}")
    exchange = None if proof else reference_role_exchange(earlier, later)
    for key in sorted(SCIENTIFIC_CASE_KEYS - ADOPTED_ROWS):
        if earlier.case.get(key) != later.case.get(key):
            problems.append(f"case field {key} differs")
    free = SCIENTIFIC_CASE_KEYS | ADDITIVE_CASE_KEYS | DERIVED_CASE_KEYS | RESTATED_CASE_KEYS | (
        {"referenceAdoption"} if proof else frozenset())
    for key in sorted(set(earlier.case) | set(later.case)):
        if key not in free and earlier.case.get(key) != later.case.get(key):
            problems.append(f"case field {key} differs")
    # The proof states the earlier reference identity and binds the file; the later case may then carry the pin or leave it to the proof.
    for key in sorted((HOST_BOUND_CASE_KEYS - ({"referenceIdentity"} if proof else frozenset())) & set(earlier.case)):
        if not _grows(earlier.case[key], later.case.get(key)):
            problems.append(f"case field {key} is not preserved")
    if "libraryArchives" in earlier.case:
        preserved = [link for link in earlier.case["libraryArchives"] if exchange is None or link != exchange[0]]
        if not _grows(preserved, later.case.get("libraryArchives")):
            problems.append("case field libraryArchives is not preserved")
    for key in sorted(REMEASURED_CASE_KEYS & set(earlier.case) - C_PLUS_PLUS_OPERANDS):
        if not later.case.get(key):
            problems.append(f"case field {key} is lost")
    if any(earlier.case.get(key) for key in C_PLUS_PLUS_OPERANDS) and not any(later.case.get(key) for key in C_PLUS_PLUS_OPERANDS):
        problems.append("the C++ operand (cppReference or cppNative) is lost")
    if earlier.scenario.get("comparisonProtocol") != later.scenario.get("comparisonProtocol"):
        problems.append("comparison protocol differs")
    scenario_changes: dict = {}
    for key in sorted(set(earlier.scenario) | set(later.scenario)):
        before, after = earlier.scenario.get(key), later.scenario.get(key)
        if before == after:
            continue
        if key == "reference":
            scenario_changes[key] = [before, after]
        elif key in ("libraries", "variants"):
            if key == "libraries" and exchange:
                before = [row for row in before if row != exchange[1]]
            if not _grows(before or [], after or []):
                problems.append(f"scenario {key} are not preserved")
        elif key == "basisNote":
            if not (isinstance(before, str) and isinstance(after, str) and after.startswith(before)):
                problems.append("scenario basisNote does not extend the earlier one")
        elif key == "native" and isinstance(before, dict) and isinstance(after, dict):
            moved = {name for name in set(before) | set(after) if before.get(name) != after.get(name)}
            if moved - ADOPTION_NATIVE_FIELDS:
                problems.append(f"scenario native.{sorted(moved - ADOPTION_NATIVE_FIELDS)} differs")
        else:
            problems.append(f"scenario field {key} differs")
    native = (identity(earlier.source.root, earlier.case["native"]), identity(later.source.root, later.case["native"]))
    if native[0] != native[1]:
        problems.append("the native dataset, recipe or result differs")
    reference = (identity(earlier.source.root, earlier.case["reference"]), identity(later.source.root, later.case["reference"]))
    if reference[0]["dataset.json"] != reference[1]["dataset.json"]:
        problems.append("the reference archives hold different datasets")
    before, after = tree(earlier.directory), tree(later.directory)
    missing = sorted(name for name in before if name not in after)
    if missing:
        problems.append(f"files of the earlier case are missing: {missing[:5]}")
    prefix = f"{earlier.method}/{earlier.case['id']}/"
    bound = {path.removeprefix(prefix) for key in HOST_BOUND_CASE_KEYS | {"libraryArchives"} for path in
             referenced_paths(earlier.case.get(key), earlier.method) if path.startswith(prefix)}
    changed = sorted(name for name in before if name in after and before[name] != after[name])
    grown = {name: added for name in changed if Path(name).name in GROWING_FILES
             and (added := receipt_growth(earlier.directory / name, later.directory / name)) is not None}
    stale = sorted(name for name in changed if name in bound and name not in grown)
    if stale:
        problems.append(f"files bound to host or library rows changed: {stale[:5]}")
    other = sorted(name for name in changed if Path(name).name in GROWING_FILES and name not in grown)
    if other:
        problems.append(f"matched receipt is not a growth of the earlier one: {other}")
    recorded = digest(earlier.source.root / earlier.case["native"]) != digest(later.source.root / later.case["native"])
    if recorded and (bound or any(earlier.case.get(key) for key in HOST_BOUND_CASE_KEYS)):
        problems.append("the native archive was re-recorded under rows bound to its digest")
    if proof:
        problems += adopted_files_problems(earlier, before, after)
        tolerance = proof["record"]["tolerance"]
    elif exchange:
        try:
            tolerance = reference_adoption.typed_tolerance(later.case)
            if tolerance != reference_adoption.typed_tolerance(earlier.case):
                problems.append("the absolute spectral tolerance differs")
        except ValueError as error:
            problems.append(str(error))
    else:
        tolerance = declared_tolerance(later.case)
        if tolerance is None:
            problems.append("the later case declares no field tolerance to check the reference result against")
    if problems:
        raise ConflictError(f"{label}: not an adoption of an independent reference: {', '.join(problems)}")
    if proof:  # the rows were compared at the typed absolute tolerance by the contract; nothing is re-derived with another rule
        difference = {**proof["record"]["earlier_reference_rows"]}
    else:
        difference = result_difference(earlier, later, "reference", superset=True)
        if exchange and not difference["max_abs_difference"] <= tolerance:
            raise ConflictError(f"{label}: the adopted reference is outside the absolute spectral tolerance")
        if not exchange and not difference["relative_to_scale"] <= tolerance:
            raise ConflictError(f"{label}: the adopted reference moves the earlier reference result by "
                                f"{difference['relative_to_scale']:.3e} of its scale, outside the declared tolerance {tolerance}")
    record = {"method": earlier.method, "case": earlier.case["id"], "earlier": earlier.source.name, "later": later.source.name,
              "decision": "adopted", "kept": later.source.name, "reason": reason,
              "identity_sha256": {"native": native[1], "reference_earlier": reference[0], "reference_later": reference[1]},
              "archive_sha256": {role: [digest(earlier.source.root / earlier.case[role]), digest(later.source.root / later.case[role])]
                                 for role in ("native", "reference")},
              "native_environment_changes": _environment_changes(earlier, later, "native") if recorded else {},
              "earlier_reference_result": {**difference, "declared_tolerance": tolerance},
              "scenario_changes": scenario_changes, "comparison": [earlier.case.get("comparison"), later.case.get("comparison")],
              "files_changed": changed, "files_added": sorted(name for name in after if name not in before)}
    if grown:
        record["matched_receipt_added_hosts"] = grown
    if proof:
        record["reference_adoption"] = proof["summary"]
    if exchange:
        record["promoted_library_archive"] = exchange[0]["path"]
    return record


def proof_file(choice: Choice) -> tuple[str, str] | None:
    """The method-level proof file a case pins with ``referenceIdentity`` (path and sha256), checked against its bytes.

    The file sits directly under the method directory, is shared by the cases of that method, and is carried byte for byte."""
    pinned = choice.case.get("referenceIdentity")
    if not pinned:
        return None
    path, expected = pinned.get("proof"), pinned.get("sha256")
    label = f"{choice.method}/{choice.case['id']}"
    if not isinstance(path, str) or not path.startswith(choice.method + "/") or "/" in path[len(choice.method) + 1:] or ".." in path:
        raise ConflictError(f"{label}: the reference identity proof {path!r} is not a file directly under the method directory")
    file = choice.source.root / path
    if not file.is_file() or digest(file) != expected:
        raise ConflictError(f"{label}: the reference identity proof {path} is missing or does not match its recorded sha256")
    return path, expected


def proof_files(choice: Choice) -> list[tuple[str, str]]:
    """Every method-level proof file a case pins, each with its sha256 checked against its bytes: the reference identity proof, the
    reference adoption proof, and the earlier identity proof an adoption proof names (the adopted case no longer pins it)."""
    files = [pinned] if (pinned := proof_file(choice)) else []
    adopted = choice.case.get("referenceAdoption")
    if adopted:
        label = f"{choice.method}/{choice.case['id']}"
        try:
            proof = reference_adoption.check_proof(choice.source.root, choice.method, choice.case)
        except PROOF_ERRORS as error:
            raise ConflictError(f"{label}: referenceAdoption: {error}") from error
        files.append((adopted["proof"], adopted["sha256"]))
        if (wanted := proof["previous"].get("reference_identity_sha256")) is not None:
            files.append((f"{choice.method}/{reference_adoption.IDENTITY_PROOF}", wanted))
    return list(dict.fromkeys(files))


def route_runtimes(preview: Path, index: dict, *, assign: bool) -> dict[str, int]:
    """Route every WASM archive of ``index`` to the packaged runtime that measured it, with the owner's helper.

    ``assign`` records ``wasmRuntime`` for the cases measured on a registered ``runtimes/<id>/``; without it the existing
    routing is only checked. Raises ``ValueError`` as ``wasm_replay_runtimes`` does. Returns the cases per runtime."""
    paths = sorted({path for entry in index.values() for case in entry["cases"] for path in wasm_replay_runtimes.wasm_archives(case)})
    packaged = wasm_replay_runtimes.load(preview, bool(paths))
    recorded = {path: wasm_replay_runtimes.recorded_runtime(preview / path) for path in paths}
    return wasm_replay_runtimes.route(index, packaged, recorded, assign=assign)


class Linker:
    """``copy_function`` for ``shutil.copytree``: hardlink an immutable file, copy it where the volume refuses a link."""

    def __init__(self):
        self.linked = self.copied = 0

    def __call__(self, source, destination):
        try:
            os.link(source, destination)
            self.linked += 1
        except OSError:
            shutil.copyfile(source, destination)
            self.copied += 1
        return destination


def _publish(partial: Path, out: Path, *, attempts: int = 8, pause: float = 5.0) -> None:
    """Move the finished merge into place. On a Windows-backed volume the move is refused while any process (an indexer, a
    ``find`` or ``du`` somebody started inside the tree) holds a handle in it, so a refusal is retried with a growing pause;
    the finished tree is kept for a manual move if every attempt fails."""
    for attempt in range(1, attempts + 1):
        try:
            partial.rename(out)
            return
        except PermissionError as error:
            if attempt == attempts:
                raise ConflictError(f"{partial} is complete but could not be moved to {out} ({error}); something holds a "
                                    "handle inside it. The merge report is lost: run the merge again") from error
            time.sleep(pause * attempt)


def merge(sources: list[Source], runtime_from: str, out: Path, supersede: dict[str, str],
          sums: dict[str, dict[str, str]], retire: dict[str, str] | None = None,
          reasons: dict[str, str] | None = None, wasm_runtimes: dict[str, Path] | None = None,
          link: bool = False, adopt: dict[str, str] | None = None) -> tuple[dict, dict]:
    if out.exists():
        raise FileExistsError(out)
    retire, adopt, reasons = retire or {}, adopt or {}, reasons or {}
    if set(retire) & set(supersede):
        raise ConflictError(f"decided both as retirement and supersession: {sorted(set(retire) & set(supersede))}")
    if set(adopt) & (set(retire) | set(supersede)):
        raise ConflictError(f"decided twice, as adoption and as retirement or supersession: "
                            f"{sorted(set(adopt) & (set(retire) | set(supersede)))}")
    chosen: dict[tuple[str, str], Choice] = {}
    names: dict[str, str] = {}
    decisions = []
    for source in sources:
        for method, case, scenario in source.cases():
            if names.setdefault(method, source.index[method]["name"]) != source.index[method]["name"]:
                raise ConflictError(f"{method}: sources disagree on the method name")
            new = Choice(source, method, case, scenario)
            key = (method, case["id"])
            if key not in chosen:
                chosen[key] = new
                continue
            name = f"{method}/{case['id']}"
            if retire.get(name) == new.source.name:
                decision = retirement(chosen[key], new, reasons.get(name))
            elif adopt.get(name) == new.source.name:
                decision = adoption(chosen[key], new, reasons.get(name))
            else:
                decision = adjudicate(chosen[key], new, supersede.get(name))
                if name in reasons:
                    decision["reason"] = reasons[name]
            decisions.append(decision)
            if decision["kept"] == new.source.name:
                chosen[key] = new
    unused = set(supersede) - {f"{d['method']}/{d['case']}" for d in decisions if d["decision"] == "adjudicated"}
    if unused:
        raise ConflictError(f"--supersede names pairs that were not adjudicated: {sorted(unused)}")
    unused = set(retire) - {f"{d['method']}/{d['case']}" for d in decisions if d["decision"] == "retired"}
    if unused:
        raise ConflictError(f"--retire names pairs that were not retired: {sorted(unused)}")
    unused = set(adopt) - {f"{d['method']}/{d['case']}" for d in decisions if d["decision"] == "adopted"}
    if unused:
        raise ConflictError(f"--adopt names pairs that were not adopted: {sorted(unused)}")
    with_receipt = {method for (method, _), choice in chosen.items() if choice.receipt}
    for (method, identifier), choice in chosen.items():
        # Plain predictions carry their comparison in the paired archives. A method can also have
        # typed observations that require their own comparison or matched receipt.
        if (method in with_receipt and choice.case.get("kind") not in {None, "prediction"}
                and not choice.receipt and "matchedReceipt" not in choice.case):
            raise ConflictError(f"{method}/{identifier}: the method has comparison receipts but this case has neither one nor a "
                                f"matched receipt")
    by_name = {source.name: source for source in sources}
    mismatched = {}
    for source_name, listing in sums.items():
        root = by_name[source_name].root
        for relative, expected in listing.items():
            if not (root / relative).is_file() or digest(root / relative) != expected:
                mismatched.setdefault(source_name, []).append(relative)
    if mismatched:
        raise ConflictError(f"source files disagree with their recorded checksums: { {k: v[:5] for k, v in mismatched.items()} }")
    runtime = by_name[runtime_from].root / wasm_replay_runtimes.DEFAULT_ROOT
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        raise FileExistsError(partial)
    partial.mkdir(parents=True)
    place = Linker() if link else shutil.copyfile
    try:
        index: dict[str, dict] = {}
        lineage: dict[str, dict] = {}
        proofs: dict[str, tuple[str, str]] = {}
        for (method, identifier), choice in chosen.items():
            entry = index.setdefault(method, {"name": names[method], "scenarios": [], "cases": []})
            entry["scenarios"].append(choice.scenario)
            entry["cases"].append(comparable(choice.case))
            target = partial / method / identifier
            shutil.copytree(choice.directory, target, copy_function=place)
            for relative, value in tree(target).items():
                lineage[f"{method}/{identifier}/{relative}"] = {"sha256": value, "source": choice.source.name}
            for proof in proof_files(choice):
                previous = proofs.setdefault(proof[0], (choice.source.name, proof[1]))
                if previous[1] != proof[1]:  # two sources may carry one proof file, byte for byte
                    raise ConflictError(f"{proof[0]}: cases of one proof file come from {previous[0]} and {choice.source.name}")
                if not (partial / proof[0]).exists():
                    place(choice.source.root / proof[0], partial / proof[0])
                    lineage[proof[0]] = {"sha256": proof[1], "source": choice.source.name}
        for method, entry in index.items():
            receipts = [chosen[(method, case["id"])].receipt for case in entry["cases"]]
            if any(receipts):
                head = next(chosen[(method, case["id"])].source.receipts[method]
                            for case, receipt in zip(entry["cases"], receipts, strict=True) if receipt)
                (partial / method / RECEIPT).write_text(dump({**head, "cases": [item for item in receipts if item]}), encoding="utf-8")
        shutil.copytree(runtime, partial / wasm_replay_runtimes.DEFAULT_ROOT, copy_function=shutil.copyfile)
        inherited = by_name[runtime_from].root / wasm_replay_runtimes.EXTRA_ROOT
        if inherited.is_dir():
            shutil.copytree(inherited, partial / wasm_replay_runtimes.EXTRA_ROOT, copy_function=shutil.copyfile)
        try:
            if wasm_runtimes:
                wasm_replay_runtimes.stage_runtimes(partial, wasm_runtimes)
            routed = route_runtimes(partial, index, assign=True)
        except ValueError as error:
            raise ConflictError(f"WASM replay runtimes: {error}") from error
        (partial / "index.json").write_text(dump(index), encoding="utf-8")
        lineage_files = {name: lineage[name] for name in sorted(lineage)}
        packaged_roots = (wasm_replay_runtimes.DEFAULT_ROOT + "/", wasm_replay_runtimes.EXTRA_ROOT + "/")
        for path in sorted(partial.rglob("*")):
            name = path.relative_to(partial).as_posix()
            if path.is_file() and name not in lineage_files and not name.startswith(packaged_roots) and not name.endswith(RECEIPT) \
                    and name != "index.json":
                raise ConflictError(f"{name}: not a file of any chosen case")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)  # a refused merge leaves nothing that blocks the retry
        raise
    _publish(partial, out)
    totals = Counter(source.name for source in (choice.source for choice in chosen.values()))
    return {
        "sources": [{"name": s.name, "root": str(s.root), "index_sha256": digest(s.root / "index.json"),
                     "methods": len(s.index), "cases": sum(len(e["cases"]) for e in s.index.values()),
                     "checksummed_files_verified": len(sums.get(s.name, {}))} for s in sources],
        "runtime_from": runtime_from,
        "aggregate": {"methods": len(index), "cases": sum(len(e["cases"]) for e in index.values()),
                      "cases_by_source": dict(sorted(totals.items())), "index_sha256": digest(out / "index.json")},
        "decisions": {kind: sum(1 for d in decisions if d["decision"] == kind)
                      for kind in ("identical", "extension", "adjudicated", "retired", "adopted")},
        "overlaps": decisions,
        "lineage_files": len(lineage_files),
        "wasm_cases_by_runtime": routed,
        "files_placed": {"linked": place.linked, "copied": place.copied} if link else "copied",
    }, lineage_files


def referenced_paths(value, method: str):
    if isinstance(value, str):
        if value.startswith(method + "/"):
            yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from referenced_paths(item, method)
    elif isinstance(value, list):
        for item in value:
            yield from referenced_paths(item, method)


def verify(preview: Path, revision: str, library_shas: dict[str, str], forbid: list[str], lineage: dict | None) -> dict:
    index = json.loads((preview / "index.json").read_bytes())
    problems: list[str] = []
    archives: Counter = Counter()
    revisions: Counter = Counter()
    libraries: Counter = Counter()
    forbidden: Counter = Counter()
    unidentified: Counter = Counter()
    known_libraries = {value: name for name, value in library_shas.items()}
    scopes = Counter()
    wasm_paths: set[str] = set()
    adopted_references: set[str] = set()
    derived_archives: set[str] = set()
    for method, entry in index.items():
        scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
        if set(scenarios) != {case["id"] for case in entry["cases"]} or len(scenarios) != len(entry["cases"]):
            problems.append(f"{method}: scenarios and cases disagree")
        for case in entry["cases"]:
            scopes[(case.get("kind") or "prediction", scenarios[case["id"]].get("comparisonProtocol"))] += 1
            for relative in referenced_paths(case, method):
                if not (preview / relative).is_file():
                    problems.append(f"{method}/{case['id']}: missing {relative}")
            pinned = case.get("referenceIdentity")
            if pinned and (preview / str(pinned.get("proof"))).is_file() and digest(preview / pinned["proof"]) != pinned.get("sha256"):
                problems.append(f"{method}/{case['id']}: the reference identity proof does not match its recorded sha256")
            if case.get("referenceAdoption") is not None:
                try:
                    reference_adoption.check_case(preview, method, case, scenarios[case["id"]])
                except PROOF_ERRORS as error:
                    problems.append(f"{method}/{case['id']}: referenceAdoption: {error}")
                adopted_references.add(case["reference"])
            wasm_paths.update(wasm_replay_runtimes.wasm_archives(case))
        listed = {case["id"] for case in entry["cases"]}
        for child in sorted((preview / method).iterdir()):
            if child.is_dir() and child.name not in listed:
                problems.append(f"{method}/{child.name}: directory of no indexed case")
    for path in sorted(preview.rglob("*.n4a")):
        relative = path.relative_to(preview).as_posix()
        if relative.startswith((wasm_replay_runtimes.DEFAULT_ROOT + "/", wasm_replay_runtimes.EXTRA_ROOT + "/")):
            continue
        try:
            members = archive_members(path)
            with zipfile.ZipFile(path) as container:
                run = json.loads(container.read("run.json")) if "run.json" in members else {}
        except (ConflictError, zipfile.BadZipFile, KeyError, json.JSONDecodeError) as error:
            problems.append(f"{relative}: {error}")
            continue
        runtime = run.get("runtime", {})
        archives[(run.get("mode"), run.get("role"))] += 1
        if isinstance(runtime.get("derived_from"), dict) and runtime["derived_from"].get("schema") == reference_adoption.SCHEMA:
            derived_archives.add(relative)
        recorded_revisions = {key: runtime[key] for key in REVISION_FIELDS if runtime.get(key)}
        recorded_libraries = {key: runtime[key] for key in LIBRARY_FIELDS if runtime.get(key)}
        if not recorded_revisions and not recorded_libraries:
            unidentified[f"{run.get('mode')}/{run.get('role')}/{runtime.get('sdk')}"] += 1
        for key, recorded in recorded_revisions.items():
            revisions[recorded] += 1
            if recorded != revision:
                problems.append(f"{relative}: {key} {recorded} is not the candidate")
        for key, library in recorded_libraries.items():
            libraries[known_libraries.get(library, "UNKNOWN")] += 1
            if library_shas and library not in known_libraries:
                problems.append(f"{relative}: {key} {library} is not a declared build of the candidate")
        text = json.dumps(run)
        for needle in forbid:
            if needle in text:
                forbidden[needle] += 1
                problems.append(f"{relative}: records forbidden text {needle[:12]}")
    problems += [f"{relative}: derives from another archive but no case adopts it as its reference"
                 for relative in sorted(derived_archives - adopted_references)]
    missing_wasm = sorted(path for path in wasm_paths if not (preview / path).is_file())
    problems += [f"{path}: WASM archive missing" for path in missing_wasm]
    # Which packaged runtime each WASM replay was measured on: the stager's and the publisher's own routing, read from run.json.
    wasm_cases: dict[str, int] = {}
    if not missing_wasm:
        try:
            wasm_cases = route_runtimes(preview, index, assign=False)
        except (ValueError, zipfile.BadZipFile) as error:
            problems.append(f"WASM replay runtimes: {error}")
    lineage_checked = 0
    if lineage is not None:
        actual = tree(preview)
        for relative, record in lineage.items():
            lineage_checked += 1
            if actual.get(relative) != record["sha256"]:
                problems.append(f"{relative}: differs from the merge lineage")
    return {"preview": str(preview), "methods": len(index), "cases": sum(len(e["cases"]) for e in index.values()),
            "scopes_by_kind_protocol": {f"{kind}|{protocol}": count for (kind, protocol), count in sorted(scopes.items(), key=str)},
            "archives_by_mode_role": {f"{mode}/{role}": count for (mode, role), count in sorted(archives.items(), key=str)},
            "archives": sum(archives.values()), "archives_recording_revision": dict(revisions),
            "archives_recording_library": dict(libraries), "archives_recording_no_n4m_identity": dict(unidentified),
            "wasm_cases_by_runtime": wasm_cases,
            "forbidden_hits": dict(forbidden), "lineage_files_checked": lineage_checked, "problems": problems,
            "ok": not problems}


class _Serial:
    """The ``executor`` the stager's verifiers expect, running inline: the parallelism is one level up, across cases."""

    @staticmethod
    def map(function, iterable):
        return map(function, iterable)


DIRECT_RECEIPT_FIELDS = ("comparison_kind", "left", "right", "status")


def direct_receipt_error(preview: Path, method: str, case_id: str, direct: dict, reference: str | None = None) -> str | None:
    """Check the receipt form of ``directControls`` (a classifier's direct C++ CLI rows), which the stager has no verifier for.

    The case records the receipt's path and sha256 and the comparison rows of its ``cli-cpp-*`` runs; all three must be
    exactly what the receipt beside the case holds. Returns the first disagreement, or ``None``."""
    filename = "direct-receipt.json"
    if method == "models.classification.pls_logistic" and reference == f"{method}/{case_id}/r-reference.n4a":
        filename = "direct-receipt-r-reference.json"
    expected = f"{method}/{case_id}/native-cpp/{filename}"
    if direct.get("receipt") != expected:
        return f"directControls receipt is {direct.get('receipt')!r}, not {expected!r}"
    path = preview / expected
    if not path.is_file():
        return f"directControls receipt {expected} is missing"
    if sha256(path.read_bytes()).hexdigest() != direct.get("sha256"):
        return f"directControls receipt {expected} does not match its recorded sha256"
    (source,) = json.loads(path.read_bytes())["cases"]
    rows = [{key: row[key] for key in DIRECT_RECEIPT_FIELDS} for row in source["comparisons"]
            if row["left"].startswith("cli-cpp-")]
    if not rows or rows != direct.get("comparisons"):
        return "directControls comparisons differ from the rows of their receipt"
    return None


def stager_verify(preview: Path, core_sdk: Path, node: str, lineage: dict | None = None, workers: int = 6) -> dict:
    """Run the stager's own Core-based verifiers over the aggregate, one case at a time so that every failure is reported.

    Each case goes through ``verify_preview_results`` (its recorded claims re-derived from its sealed archives) and
    ``verify_sdk_numerical_limits``; then Core reads each WASM archive's recorded runtime and ``verify_wasm_replay_runtime``
    routes it to a packaged runtime (``assign`` is off: the aggregate must already name it). Nothing is relaxed: a case that
    the current stager refuses is a failure, whatever staging produced it. With ``lineage`` each failure names the source
    that supplied the case's files.

    Two fields are the only ones kept out of the stager's comparison, each checked on its own: the derived ``wasmRuntime``
    routing (by ``verify_wasm_replay_runtime``) and the receipt form of ``directControls`` (by ``direct_receipt_error``)."""
    from concurrent.futures import ThreadPoolExecutor

    from benchmarks.cross_binding import stage_spectral_sdk_preview as stager
    from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
        apply_cpp_pipeline_runs,
    )

    catalog = json.loads((preview / "index.json").read_bytes())
    source_of = {}
    for name, record in (lineage or {}).items():
        parts = name.split("/", 2)
        if len(parts) == 3:
            source_of[(parts[0], parts[1])] = record["source"]

    def one(job):
        method, case_id = job
        entry = catalog[method]
        (case,) = [dict(c) for c in entry["cases"] if c["id"] == case_id]
        for key in DERIVED_CASE_KEYS:
            case.pop(key, None)
        direct = case.get("directControls")
        if isinstance(direct, dict) and "receipt" in direct:
            case.pop("directControls")
            if problem := direct_receipt_error(preview, method, case_id, direct, case.get("reference")):
                return {"method": method, "case": case_id, "source": source_of.get((method, case_id)), "error": problem}
        subset = {method: {"name": entry["name"], "scenarios": [s for s in entry["scenarios"] if s["id"] == case_id],
                           "cases": [case]}}
        if case.get("referenceAdoption") is not None:  # the contract of an adopted reference, beside the stager's own checks
            try:
                reference_adoption.check_case(preview, method, case, subset[method]["scenarios"][0])
            except PROOF_ERRORS as error:
                return {"method": method, "case": case_id, "source": source_of.get((method, case_id)),
                        "error": f"referenceAdoption: {error}"[:600]}
        before = deepcopy(subset)
        try:
            stager.verify_preview_results(preview, subset, core_sdk, node, _Serial)
            stager.verify_sdk_numerical_limits(preview, subset, core_sdk, node)
        except Exception as error:  # noqa: BLE001 - every refusal of the stager is a finding, not a crash
            return {"method": method, "case": case_id, "source": source_of.get((method, case_id)),
                    "error": f"{type(error).__name__}: {error}"[:600]}
        return {"method": method, "case": case_id, "index_changed": subset != before}

    jobs = [(method, case["id"]) for method, entry in catalog.items() for case in entry["cases"]]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(one, jobs))
        runtime_error = None
        try:
            runtimes = stager.verify_wasm_replay_runtime(preview, catalog, core_sdk, node, executor, assign=False)
        except Exception as error:  # noqa: BLE001
            runtimes, runtime_error = {}, f"{type(error).__name__}: {error}"[:600]
    failures = [row for row in results if "error" in row]
    changed = [f"{row['method']}/{row['case']}" for row in results if row.get("index_changed")]
    cpp_error = None
    try:
        # Share the site's batched archive checks. Its projection may update the
        # in-memory catalog after the other checks have finished.
        apply_cpp_pipeline_runs(preview, catalog, None, node=node)
    except Exception as error:  # noqa: BLE001 - report the evidence refusal
        cpp_error = f"{type(error).__name__}: {error}"[:600]
    sources = Counter(row["source"] for row in failures)
    verified_by_source = Counter(source_of.get((row["method"], row["case"])) for row in results if "error" not in row)
    return {"cases": len(jobs), "cases_verified": len(jobs) - len(failures), "failures": failures,
            "failures_by_source": dict(sorted(sources.items(), key=str)),
            "verified_by_source": dict(sorted(verified_by_source.items(), key=str)),
            "wasm_cases_by_runtime": runtimes, "wasm_runtime_error": runtime_error,
            "cpp_pipeline_error": cpp_error,
            "index_changed_by_verifiers": changed,
            "ok": not failures and not changed and runtime_error is None and cpp_error is None}


def _pairs(values: list[str], what: str) -> dict[str, str]:
    result = {}
    for value in values or []:
        name, _, rest = value.partition("=")
        if not name or not rest:
            raise SystemExit(f"{what} wants NAME=VALUE, got {value!r}")
        if name in result:
            raise SystemExit(f"{what} {name} given twice")
        result[name] = rest
    return result


def read_sums(spec: str) -> dict[str, str]:
    """``FILE:PREFIX``: sha256sum lines whose path starts with PREFIX; returned relative to the preview (PREFIX stripped)."""
    file, _, prefix = spec.rpartition(":")
    listing = {}
    for line in Path(file).read_text(encoding="utf-8").splitlines():
        value, _, name = line.partition("  ")
        name = name.removeprefix("./")
        if name.startswith(prefix):
            listing[name.removeprefix(prefix)] = value
    return listing


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    merging = commands.add_parser("merge")
    merging.add_argument("--source", action="append", default=[], help="NAME=DIR, in increasing priority")
    merging.add_argument("--runtime-from", required=True)
    merging.add_argument("--supersede", action="append", default=[], help="METHOD/CASE=SOURCE")
    merging.add_argument("--retire", action="append", default=[], help="METHOD/CASE=SOURCE (re-recording of the same scenario)")
    merging.add_argument("--adopt", action="append", default=[], help="METHOD/CASE=SOURCE (an independently verified reference replaces the earlier one)")
    merging.add_argument("--decisions", type=Path, help="JSON list of {kind: supersede|retire|adopt, method, case, source, reason}")
    merging.add_argument("--sums", action="append", default=[], help="NAME=FILE:PREFIX recorded sha256sum lines of a source preview")
    merging.add_argument("--wasm-runtime", action="append", default=[], help="ID=DIR measured runtime (core/ and methods/) to package")
    merging.add_argument("--link", action="store_true", help="hardlink the files of the sources instead of copying them")
    merging.add_argument("--out", type=Path, required=True)
    merging.add_argument("--report", type=Path, required=True)
    merging.add_argument("--lineage", type=Path, required=True)
    checking = commands.add_parser("verify")
    checking.add_argument("--preview", type=Path, required=True)
    checking.add_argument("--revision", required=True)
    checking.add_argument("--library-sha", action="append", default=[], help="NAME=SHA256 of a declared libn4m build")
    checking.add_argument("--forbid", action="append", default=[])
    checking.add_argument("--lineage", type=Path)
    checking.add_argument("--report", type=Path, required=True)
    staging = commands.add_parser("stager-verify")
    staging.add_argument("--preview", type=Path, required=True)
    staging.add_argument("--core-sdk", type=Path, required=True)
    staging.add_argument("--node", default="node")
    staging.add_argument("--lineage", type=Path, help="merge lineage: names the source of every failing case")
    staging.add_argument("--workers", type=int, default=6)
    staging.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "merge":
        paths = _pairs(args.source, "--source")
        sources = [Source(name, Path(path)) for name, path in paths.items()]
        if args.runtime_from not in paths:
            raise SystemExit("--runtime-from must name a --source")
        sums = {name: read_sums(spec) for name, spec in _pairs(args.sums, "--sums").items()}
        supersede, retire, adopt = _pairs(args.supersede, "--supersede"), _pairs(args.retire, "--retire"), _pairs(args.adopt, "--adopt")
        reasons = {}
        for item in json.loads(args.decisions.read_bytes()) if args.decisions else []:
            name, kind = f"{item['method']}/{item['case']}", item["kind"]
            if kind not in ("supersede", "retire", "adopt") or not item.get("source") or not item.get("reason"):
                raise SystemExit(f"decision {name}: kind supersede|retire|adopt, a source and a written reason are required")
            target = {"supersede": supersede, "retire": retire, "adopt": adopt}[kind]
            if name in supersede or name in retire or name in adopt:
                raise SystemExit(f"decision {name} given twice")
            target[name], reasons[name] = item["source"], item["reason"]
        runtimes = {name: Path(path) for name, path in _pairs(args.wasm_runtime, "--wasm-runtime").items()}
        report, lineage = merge(sources, args.runtime_from, args.out, supersede, sums, retire, reasons, runtimes, args.link, adopt)
        args.report.write_text(dump(report), encoding="utf-8")
        args.lineage.write_text(dump(lineage), encoding="utf-8")
        print(json.dumps({k: report[k] for k in ("aggregate", "decisions")}, indent=1))
        return 0
    if args.command == "verify":
        lineage = json.loads(args.lineage.read_bytes()) if args.lineage else None
        report = verify(args.preview, args.revision, _pairs(args.library_sha, "--library-sha"), args.forbid, lineage)
    else:
        lineage = json.loads(args.lineage.read_bytes()) if args.lineage else None
        report = stager_verify(args.preview, args.core_sdk, args.node, lineage, args.workers)
    args.report.write_text(dump(report), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("problems", "failures")}, indent=1))
    for problem in report.get("problems", [])[:30]:
        print("PROBLEM", problem, file=sys.stderr)
    for failure in report.get("failures", [])[:30]:
        print("FAILURE", failure["method"], failure["case"], failure["error"][:200], file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
