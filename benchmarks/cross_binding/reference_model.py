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
import json
import re
from pathlib import Path

SCHEMA = "nirs4all-methods.reference-model.v1"
PATH = Path(__file__).resolve().parents[2] / "parity" / "reference_model.json"
STATUSES = ("equivalent", "equivalent-on-domain", "known-divergence", "unqualified")
PRIMARY = "primary"
SECONDARY = "secondary"
PAIR = "reference-pair"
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


def equivalence_budget():
    budget = load()["equivalence_budget"]
    return budget["atol"], budget["rtol"]


def declaration(method):
    return load()["methods"].get(method, {"stochastic": False, "primary": None, "secondaries": []})


def slug(*parts):
    return re.sub(r"[^a-z0-9]+", "-", " ".join(filter(None, parts)).lower()).strip("-")[:60]


def declared_secondary(method, run):
    implementation = run["implementation"]
    for secondary in declaration(method)["secondaries"]:
        if implementation in secondary["match"] or implementation == secondary["implementation"]:
            return secondary
    return None


def classify_reference(method, run):
    """Return (reference role, reference id) of a reference run, or None for other runs.

    A run recorded as the campaign reference is the primary unless the model declares
    its implementation as a secondary. A legacy third-party run is a secondary.
    """
    role = run["role"]
    if role not in {"reference", LEGACY_SECONDARY_ROLE}:
        return None
    secondary = declared_secondary(method, run)
    if secondary is not None:
        return SECONDARY, secondary["id"]
    entry = declaration(method)
    primary = entry["primary"]
    for variant in entry.get("additional_primaries", ()):
        if run["implementation"] == variant["implementation"] and role == "reference":
            return PRIMARY, variant["id"]
    if primary and run["implementation"] in primary.get("match", ()):
        # A swapped primary: older campaign records of the published implementation.
        return PRIMARY, primary["id"]
    if role == LEGACY_SECONDARY_ROLE or run.get("reference_role") == SECONDARY:
        return SECONDARY, slug(run["language"], run["implementation"])
    if entry.get("additional_primaries") and run["implementation"] != primary["implementation"]:
        return SECONDARY, slug(run["language"], run["implementation"])
    return PRIMARY, primary["id"] if primary else slug(run["language"], run["implementation"])


def assign_reference_roles(method, runs):
    """Rewrite reference runs in place: role ``reference`` with ``reference_role`` and ``reference_id``."""
    for run in runs:
        found = classify_reference(method, run)
        if found is not None:
            run["role"] = "reference"
            run["reference_role"], run["reference_id"] = found


def relation(left, right):
    """The relation of a comparison between two runs of one mode and fixture."""
    roles = {left["role"], right["role"]}
    if roles == {"reference"}:
        return PAIR
    if roles == {"native", "reference"}:
        reference = left if left["role"] == "reference" else right
        return reference.get("reference_role", PRIMARY)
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
                "basis": primary.get("basis", "composed-primitives"),
                "draws": primary.get("draws", "deterministic"),
            }
            continue
        declared = secondaries.get(run["reference_id"], {})
        described[run["reference_id"]] = {
            "id": run["reference_id"],
            "role": SECONDARY,
            "language": run["language"],
            "implementation": declared.get("implementation", run["implementation"]),
            "status": declared.get("status", "unqualified"),
            "draws": declared.get("draws", "deterministic"),
            **{key: declared[key] for key in ("domain", "divergence") if key in declared},
        }
    return sorted(described.values(), key=lambda item: (item["role"] != PRIMARY, item["id"]))


def annotate_comparison(edge, left, right, declared):
    """Add the relation and, for reference comparisons, the equivalence of one edge."""
    kind = relation(left, right)
    edge["relation"] = kind
    if kind in {SECONDARY, PAIR}:
        measured = equivalence(edge.get("validation"))
        edge["equivalence"] = measured
        if kind == SECONDARY:
            reference = left if left["role"] == "reference" else right
            status = declared.get(reference["reference_id"], {}).get("status", "unqualified")
            edge["consistency"] = consistency(status, measured)
    return edge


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


def upgrade_scope(scope):
    """Read a published v1 scope (third-party role, no relations) in the reference model.

    The v1 records carry no outputs, so reference-versus-reference differences are
    known only when two output digests are identical.
    """
    runs = scope["runs"]
    # This sealed campaign qualified airPLS against pybaselines. Keep the
    # archived stopping verdict when the current model uses the authors' code.
    historical_primary = [
        run for run in runs
        if scope["method"] == "preprocessing.baselines.airpls"
        and run["role"] == "reference"
        and run["implementation"] == "pybaselines.Baseline.airpls"
    ]
    assign_reference_roles(scope["method"], runs)
    for run in historical_primary:
        run["reference_role"] = PRIMARY
    by_id = {run["id"]: run for run in runs}
    declared = {item["id"]: item for item in scope_references(scope["method"], runs)}
    for run in historical_primary:
        declared[run["reference_id"]]["basis"] = "established-package"
        scope["historical_primary"] = declared[run["reference_id"]]
    for edge in scope["comparisons"]:
        left, right = by_id[edge["left"]], by_id[edge["right"]]
        if left["role"] == "native" and right["role"] == "reference" and right["reference_role"] == SECONDARY:
            edge["left"], edge["right"], left, right = edge["right"], edge["left"], right, left
        annotate_comparison(edge, left, right, declared)
    for mode in ("cli", "sdk"):
        scope["comparisons"].extend(digest_pairs(mode, runs))
    scope["references"] = list(declared.values())
    return scope
