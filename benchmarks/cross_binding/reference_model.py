# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Primary and secondary references of the qualification campaign.

Each method profile has at most one *primary* reference: the published implementation of
the algorithm the profile claims to follow. Portable C++ and the in-n4a SDK run are validated
against it, and it alone gives the verdict. *Secondary* references are other published
implementations. Each carries a declared status (``parity/reference_model.json``):

* ``equivalent``: exact parity within the equivalence budget, a conversion target;
* ``equivalent-on-domain``: parity only inside the declared domain;
* ``known-divergence``: a documented difference, conversion refused;
* ``unqualified``: no campaign evidence yet.

Secondary comparisons and reference-versus-reference comparisons are measurements. They
never change the verdict. Bindings and build variants are validated against portable C++.
"""

import functools
import hashlib
import json
import re
from pathlib import Path

SCHEMA = "nirs4all-methods.reference-model.v1"
PATH = Path(__file__).resolve().parents[2] / "parity" / "reference_model.json"
STATUSES = ("equivalent", "equivalent-on-domain", "known-divergence", "unqualified")
PRIMARY = "primary"
SECONDARY = "secondary"
UNQUALIFIED = "unqualified"
PENDING = "pending-requalification"
PAIR = "reference-pair"
# Status of documented reference-defect cells in receipts before the witness rule.
# It is read as a failure and never written.
REFERENCE_DEFECT = "reference-defect"
# Relations whose comparisons decide a method verdict.
VERDICT_RELATIONS = frozenset({PRIMARY, "binding", "variant"})
# The earlier campaign role of secondary references. Sealed receipts of older lanes
# still carry it; it is read as a secondary reference and never written.
LEGACY_SECONDARY_ROLE = "third_party"


@functools.cache
def load(path=PATH):
    data = json.loads(Path(path).read_bytes())
    if data.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported reference model schema in {path}")
    for method, entry in data["methods"].items():
        for secondary in entry["secondaries"]:
            if secondary["status"] not in STATUSES:
                raise ValueError(f"{method}: unknown secondary status {secondary['status']}")
    return data


@functools.cache
def published_declarations():
    """Present active references without recorded controls for other methods."""
    excluded = {
        (e["method_id"], e["reference_id"]) for e in _register_entries() if e.get("problem_only")
    }
    return {
        method: dict(
            entry,
            secondaries=[s for s in entry["secondaries"] if (method, s["id"]) not in excluded],
        )
        for method, entry in load()["methods"].items()
    }


def equivalence_budget():
    budget = load()["equivalence_budget"]
    return budget["atol"], budget["rtol"]


def declaration(method):
    return load()["methods"].get(method, {"stochastic": False, "primary": None, "secondaries": []})


def slug(*parts):
    return re.sub(r"[^a-z0-9]+", "-", " ".join(filter(None, parts)).lower()).strip("-")[:60]


def matches(run, reference):
    """Match an exact recorded callable (or declared alias) and any declared version."""
    # Some display labels append the package after a middle dot.
    runtime = run["language"].partition(" · ")[0].casefold()
    declared = reference.get("language", "").partition(" · ")[0].casefold()
    if runtime != declared:
        return False
    if run["implementation"] not in (reference["implementation"], *reference.get("match", ())):
        return False
    return "version" not in reference or run.get("version") == reference["version"]


def declared_secondary(method, run):
    return next(
        (item for item in declaration(method)["secondaries"] if matches(run, item)), None
    )


def internal_implementation(label):
    """Identify SDK and Methods callables in historical operator recipes."""
    return label.casefold().split(".", 1)[0] in {"nirs4all", "n4m", "pls4all"}


def classify_reference(method, run):
    """Identify a reference from recorded execution metadata and explicit declarations."""
    if run["role"] not in {"reference", LEGACY_SECONDARY_ROLE}:
        return None
    entry = declaration(method)
    primary = entry["primary"]
    if primary:
        for reference in (primary, *entry.get("additional_primaries", ())):
            if matches(run, reference):
                return PRIMARY, reference["id"]
    if secondary := declared_secondary(method, run):
        return SECONDARY, secondary["id"]
    # Preserve distinct measurements, even when a label exceeds the slug limit.
    identity = (run["language"], run["implementation"], run.get("version"))
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:12]
    return UNQUALIFIED, f"unqualified-{slug(*identity)}-{digest}"


def assign_reference_roles(method, runs):
    """Classify runs in place while preserving all recorded execution metadata."""
    for run in runs:
        found = classify_reference(method, run)
        if found is not None:
            if run["role"] == "reference" and run.get("reference_role") is None:
                run.setdefault("recorded_reference_role", "reference")
            if "reference_id" in run and run["reference_id"] != found[1]:
                run.setdefault("recorded_reference_id", run["reference_id"])
            run["role"] = "reference"
            run["reference_role"], run["reference_id"] = found


def remove_retired_composed_references(scope):
    """Exclude superseded local calculations and every edge involving them."""
    labels = set(declaration(scope["method"]).get("retired_composed_references", ()))
    retired = {
        run["id"] for run in scope["runs"]
        if run["role"] in {"reference", LEGACY_SECONDARY_ROLE}
        and run["implementation"] in labels
    }
    if not retired:
        return set()
    modes = {run["mode"] for run in scope["runs"] if run["id"] in retired}
    scope["retired_reference_operands"] = sorted(
        {*scope.get("retired_reference_operands", ()), *retired}
    )
    scope["runs"] = [run for run in scope["runs"] if run["id"] not in retired]
    scope["comparisons"] = [
        edge for edge in scope["comparisons"]
        if not retired.intersection((edge["left"], edge["right"]))
    ]
    return modes


def relation(left, right):
    """The relation of a comparison between two runs of one mode and fixture."""
    roles = {left["role"], right["role"]}
    if roles == {"reference"}:
        return PAIR
    if roles == {"native", "reference"}:
        reference = left if left["role"] == "reference" else right
        return reference.get("reference_role", UNQUALIFIED)
    if right["role"] == "native" and left["role"] in {"binding", "variant"}:
        return left["role"]
    raise ValueError(f"Invalid comparison operands: {left['id']} versus {right['id']}")


def equivalence(validation):
    """Whether a scored comparison lies within the equivalence budget."""
    if not validation or validation.get("rule") in {None, "measurement-only", "declared"}:
        return "not-scored"
    if validation["rule"] in {"exact", "bitwise"}:
        return "within" if validation.get("within_budget") else "outside"
    if validation.get("rule") == "output-contract":
        return "outside"
    atol, rtol = equivalence_budget()
    strict = validation.get("atol", 0) <= atol and validation.get("rtol", 0) <= rtol
    if not validation.get("within_budget"):
        return "outside"
    return "within" if strict else "not-scored"


def consistency(status, measured):
    """Compare a declared secondary status with one measured equivalence."""
    if measured == "not-scored" or status in {"unqualified", "equivalent-on-domain"}:
        return "unchecked"
    if status == "equivalent":
        return "consistent" if measured == "within" else "contradicted"
    return "consistent" if measured == "outside" else "agrees-on-fixture"


def scope_references(method, runs):
    """Describe the reference runs of one scope with their declared model."""
    entry = declaration(method)
    secondaries = {secondary["id"]: secondary for secondary in entry["secondaries"]}
    primaries = {reference["id"]: reference for reference in entry.get("additional_primaries", ())}
    if entry["primary"]:
        primaries[entry["primary"]["id"]] = entry["primary"]
    described = {}
    for run in runs:
        if run["role"] != "reference" or run["reference_id"] in described:
            continue
        if run["reference_role"] == PRIMARY:
            primary = primaries.get(run["reference_id"], {})
            described[run["reference_id"]] = {
                "id": run["reference_id"],
                "role": PRIMARY,
                "language": run["language"],
                "implementation": run["implementation"],
                "basis": primary["basis"],
                "draws": primary["draws"],
            }
            continue
        declared = secondaries.get(run["reference_id"], {})
        described[run["reference_id"]] = {
            "id": run["reference_id"],
            "role": run["reference_role"],
            "language": run["language"],
            "implementation": run["implementation"],
            "status": declared.get("status", "unqualified"),
            "draws": declared.get("draws", "deterministic"),
            **{key: declared[key] for key in ("domain", "divergence") if key in declared},
        }
    return sorted(described.values(), key=lambda item: (item["role"] != PRIMARY, item["id"]))


def annotate_comparison(edge, left, right, declared):
    """Add the relation and, for reference comparisons, the equivalence of one edge."""
    kind = relation(left, right)
    edge["relation"] = kind
    edge.pop("equivalence", None)
    edge.pop("consistency", None)
    if kind in {SECONDARY, UNQUALIFIED, PAIR}:
        measured = equivalence(edge.get("validation"))
        edge["equivalence"] = measured
        if kind == SECONDARY:
            reference = left if left["role"] == "reference" else right
            status = declared.get(reference["reference_id"], {}).get("status", "unqualified")
            edge["consistency"] = consistency(status, measured)
    return edge


WITNESS_DIGITS = 50


def valid_witness(entry, fixture=None):
    """Whether a register entry carries an independent witness that n4m is right.

    A witness is a second published implementation (another package than the
    reference of the entry) or a high-precision control of at least
    ``WITNESS_DIGITS`` significant digits, within the budget on the cells. With
    ``fixture``, the witness must also cover that cell's fixture.
    """
    witness = entry.get("reference_discrepancy", {}).get("witness")
    if not witness or witness.get("within_budget") is not True:
        return False
    if fixture is not None and fixture not in witness.get("fixtures", (fixture,)):
        return False
    if witness["kind"] == "second-published-implementation":
        return witness["implementation"]["package"] != entry["implementation"]["package"]
    return witness["kind"] == "high-precision-control" and witness.get("digits", 0) >= WITNESS_DIGITS


@functools.cache
def _register_entries():
    return json.loads(PATH.with_name("discrepancy_register.json").read_bytes())["entries"]


@functools.cache
def _discrepancy_attributions():
    return discrepancy_index(_register_entries())


def discrepancy_index(entries):
    """Failed cells keyed exactly, mapped to the register entries that explain them."""
    indexed = {}
    for entry in entries:
        if not entry.get("reference_discrepancy", {}).get("mechanism"):
            continue
        for claim in entry.get("affected_comparisons", ()):
            key = (
                entry["method_id"], entry["reference_id"], claim["mode"], claim["scenario"],
                claim["fixture_sha256"], claim["metric"], claim["rule"],
                claim.get("reason") if claim["rule"] == "output-contract" else None,
            )
            indexed.setdefault(key, []).append(entry)
    return indexed


def probe_fixtures(method):
    """Digests of fixtures built to exhibit a registered defect of ``method``."""
    return {
        digest
        for entry in _register_entries() if entry["method_id"] == method
        for digest in entry.get("reference_discrepancy", {}).get("probe_fixtures", ())
    }


def document_reference_discrepancies(scope, *, attributions=None):
    """Annotate failed reference cells whose exact measurement a register entry explains.

    The cell keeps its failure and its deltas. ``reference_discrepancy_ids`` lists
    the entries with a demonstrated mechanism and a valid witness;
    ``unwitnessed_discrepancy_ids`` those whose mechanism lacks a witness.
    """
    by_id = {run["id"]: run for run in scope["runs"]}
    for row in scope["comparisons"]:
        if row["status"] == REFERENCE_DEFECT:
            row["status"] = "fail"
        for key in ("reference_defect_ids", "reference_discrepancy_ids", "unwitnessed_discrepancy_ids"):
            row.pop(key, None)
        if row["status"] != "fail" or row["relation"] not in {PRIMARY, SECONDARY}:
            continue
        reference = by_id[row["right"] if row["relation"] == PRIMARY else row["left"]]
        check = row.get("validation", {})
        if check.get("within_budget") is not False:
            continue
        rule = check.get("rule")
        reason = check.get("reason") if rule == "output-contract" else None
        key = (
            scope["method"], reference.get("reference_id"), row["mode"], scope.get("scenario"),
            scope.get("fixture_sha256"), row.get("metric"), rule, reason,
        )
        entries = (attributions if attributions is not None else _discrepancy_attributions()).get(key, ())
        fixture = scope.get("fixture_sha256")
        if witnessed := sorted(entry["id"] for entry in entries if valid_witness(entry, fixture)):
            row["reference_discrepancy_ids"] = witnessed
        if unwitnessed := sorted(
            entry["id"] for entry in entries if not valid_witness(entry, fixture)
        ):
            row["unwitnessed_discrepancy_ids"] = unwitnessed
    return scope


def digest_pairs(mode, runs):
    """Reference pairs whose recorded outputs are byte-identical, from public digests only."""
    references = [run for run in runs if run["role"] == "reference" and run["mode"] == mode]
    pairs = []
    for index, left in enumerate(references):
        for right in references[index + 1:]:
            if left["output_sha256"] == right["output_sha256"]:
                pairs.append({
                    "mode": mode, "left": left["id"], "right": right["id"], "relation": PAIR,
                    "metric": "Output digest", "delta": 0.0, "atol": 0, "status": "measured",
                    "reason": "Identical output digests", "timing_paired": False,
                    "validation": {"rule": "bitwise", "score": 0.0, "within_budget": True},
                    "equivalence": "within",
                })
    return pairs


def scope_method(scope):
    """Resolve the current method of a recorded campaign scope."""
    # The historical NumPy witness identifies the correlation algorithm in
    # sealed campaigns produced before the VSN catalog split.
    if scope["method"] == "preprocessing.scatter.vsn" and any(
        run["role"] == "reference" and run["implementation"] == "numpy.corrcoef+numpy.average (VSN)"
        for run in scope["runs"]
    ):
        return "preprocessing.scatter.correlation_weighted_snv"
    return scope["method"]


def qualify_scope_identities(scope, *, legacy=False, preserve_retired_controls=False, attributions=None):
    """Classify a scope against today’s declarations without rewriting the receipt."""
    scope["method"] = scope_method(scope)
    if preserve_retired_controls:
        retired_controls = set(
            declaration(scope["method"]).get("retired_composed_references", ())
        )
        retired_modes = set()
    else:
        retired_controls = set()
        retired_modes = remove_retired_composed_references(scope)
    runs = scope["runs"]
    former_anchors = {
        run["id"] for run in runs
        if run["role"] == "reference" and run["implementation"] not in retired_controls and (
            run.get("reference_role") != SECONDARY or run.get("recorded_reference_role") == "reference"
        )
    }
    former_anchors.update(
        operand
        for edge in scope["comparisons"] if edge["status"] == PENDING
        for operand in (edge["left"], edge["right"])
    )
    method = scope["method"]
    assign_reference_roles(method, runs)
    by_id = {run["id"]: run for run in runs}
    declared = {item["id"]: item for item in scope_references(method, runs)}
    primary_modes = {
        edge["mode"] for edge in scope["comparisons"]
        if relation(by_id[edge["left"]], by_id[edge["right"]]) == PRIMARY
    }
    pending_modes = set()
    if declaration(method)["primary"]:
        executed_modes = {run["mode"] for run in runs}
        prior_pending = set(scope.get("requalification_modes", ())) & executed_modes
        pending_modes = (retired_modes | prior_pending) - primary_modes
    for edge in scope["comparisons"]:
        if edge["status"] == REFERENCE_DEFECT:
            edge["status"] = "fail"
        left, right = by_id[edge["left"]], by_id[edge["right"]]
        kind = relation(left, right)
        if (left["role"] == "native" and kind in {SECONDARY, UNQUALIFIED}) or (
            right["role"] == "native" and kind == PRIMARY
        ):
            edge["left"], edge["right"], left, right = edge["right"], edge["left"], right, left
        if kind == PRIMARY and edge["status"] == PENDING:
            edge["status"] = edge.pop("recorded_status")
        annotate_comparison(edge, left, right, declared)
        structural_failure = edge.get("validation", {}).get("rule") == "output-contract"
        if structural_failure:
            edge["status"] = "fail"
        if kind in {SECONDARY, UNQUALIFIED}:
            if (
                left["id"] in former_anchors and edge["mode"] not in primary_modes
                and declaration(method)["primary"]
            ):
                pending_modes.add(edge["mode"])
                if not structural_failure and edge["status"] != PENDING:
                    edge["recorded_status"] = edge["status"]
                    edge["status"] = PENDING
            elif edge["status"] == PENDING:
                edge["status"] = edge.pop("recorded_status")
    if legacy:
        for mode in ("cli", "sdk"):
            scope["comparisons"].extend(digest_pairs(mode, runs))
    scope["references"] = list(declared.values())
    if pending_modes:
        scope["requalification_modes"] = sorted(pending_modes)
    else:
        scope.pop("requalification_modes", None)
    return document_reference_discrepancies(scope, attributions=attributions)


def upgrade_scope(scope):
    """Upgrade a v1 receipt, adding pairs only where recorded digests match."""
    return qualify_scope_identities(scope, legacy=True)
