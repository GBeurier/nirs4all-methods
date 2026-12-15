# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Method verdict from its qualified comparisons.

The coverage gate below retains the original measurements. The published verdict
uses the stricter elementwise budget in ``reference_status`` and the primary alone
in ``published_status``, after coverage passes.

* Any failed binding or variant comparison, or a failed primary comparison that no
  witnessed register entry explains, makes the method **fail**.
* A method with a primary needs evidence: at least ``MIN_FIXTURES`` scored clean
  fixtures, ``MIN_REALISTIC`` of them realistic NIRS-domain fixtures
  (``fixture_domain``). A clean fixture has scored primary comparisons that all pass or
  carry a justified warning. Probe fixtures, built to exhibit a registered defect, never
  count. Below the minimum the method has **insufficient evidence**, never pass.
* Failed primary cells explained by register entries with a demonstrated mechanism and
  a valid witness (``reference_model.valid_witness``) stay failures in the matrix, with
  their deltas. With enough clean fixtures the method is then **pass with documented
  reference discrepancies**.
* Otherwise a justified warning gives **warning**, and the method passes.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict

from benchmarks.cross_binding import reference_model

MIN_FIXTURES = 2
MIN_REALISTIC = 1
PASS_DOCUMENTED = "pass-documented"
INSUFFICIENT = "insufficient-evidence"
SCORED = {"pass", "warning", "fail"}


def scored(row):
    return (
        row["status"] in SCORED
        and row.get("validation", {}).get("rule") != "measurement-only"
    )


def primary_evidence(rows, *, realistic=(), probes=()):
    """Fixture counts of the scored primary comparisons of one method.

    ``rows`` carry ``relation``, ``status``, ``mode``, ``fixture_sha256`` and the
    annotations of ``reference_model.document_reference_discrepancies``.
    """
    fixtures = defaultdict(list)
    for row in rows:
        if row["relation"] == reference_model.PRIMARY and scored(row):
            fixtures[row["mode"], row["fixture_sha256"]].append(row)
    clean, documented, unexplained, probe = set(), set(), set(), set()
    for key, cells in fixtures.items():
        if key[1] in probes:
            probe.add(key)
        failed = [row for row in cells if row["status"] == "fail"]
        if any(not row.get("reference_discrepancy_ids") for row in failed):
            unexplained.add(key)
        elif failed:
            documented.add(key)
        elif key[1] not in probes:
            clean.add(key)
    return {
        "scored_fixtures": len(clean),
        "realistic_fixtures": sum(key[1] in realistic for key in clean),
        "documented_fixtures": len(documented),
        "probe_fixtures": len(probe),
        "unexplained_failures": len(unexplained),
    }


def method_status(rows, *, has_primary, realistic=(), probes=(), complete=True):
    """Status of one method and its primary evidence.

    ``complete`` is false when required coverage (fixtures, bindings, hosts) is missing.
    """
    evidence = primary_evidence(rows, realistic=realistic, probes=probes)
    others_failed = any(
        row["status"] == "fail"
        for row in rows
        if row["relation"]
        in reference_model.VERDICT_RELATIONS - {reference_model.PRIMARY}
    )
    if others_failed or evidence["unexplained_failures"]:
        return "fail", evidence
    if has_primary and (
        evidence["scored_fixtures"] < MIN_FIXTURES
        or evidence["realistic_fixtures"] < MIN_REALISTIC
    ):
        return INSUFFICIENT, evidence
    if any(
        row["status"] == "warning"
        for row in rows
        if row["relation"] in reference_model.VERDICT_RELATIONS
    ):
        return "warning", evidence
    if evidence["documented_fixtures"]:
        return PASS_DOCUMENTED, evidence
    return ("pass" if complete else "gap"), evidence


# The coverage gate above is independent of the scientific reporting threshold.
PUBLISHED = {"pass", "original", "deviates", "faulty", "warning"}
# One independently proven defect makes the reference faulty even if other
# fixtures have smaller, ordinary rounding differences. Keep their row flags.
SEVERITY = ("fail", "faulty", "warning", "deviates", "pass")


def agrees(row):
    """Test every value against the publication budget, including discrete outputs."""
    validation = row["validation"]
    if validation["rule"] in {"bitwise", "exact"}:
        return validation["within_budget"]
    if validation["rule"] == "declared" and "agrees_1e12" not in validation:
        return validation["within_budget"] and row.get("delta") == 0
    return validation.get("agrees_1e12", False)


def difference(row):
    """Report maximum absolute error, or the fraction of different discrete values."""
    check = row["validation"]
    return (
        check.get("max_abs_diff", check.get("relative_error", row.get("delta"))) or 0.0
    )


# Relative errors in binary64, recomputed from registered controls.
BACKWARD_LIMIT = 10 * sys.float_info.epsilon
FORWARD_FACTOR = 8
REFERENCE_FACTOR = 2


def comparison_row(scope, edge):
    runs = {r["id"]: r for r in scope["runs"]}
    return dict(
        edge,
        scenario=scope["scenario"],
        fixture_sha256=scope["fixture_sha256"],
        outputs=[runs[edge[side]].get("output_sha256") for side in ("left", "right")],
    )


def comparison_digest(rows):
    """Bind the proof to both output buffers and every scored CLI/SDK field."""
    payload = sorted(
        (r["mode"], r["metric"], r["outputs"], difference(r)) for r in rows
    )
    return hashlib.sha256(json.dumps(payload, allow_nan=False).encode()).hexdigest()


def conditioning_state(kappa, backward, native, stock):
    """Classify a finite, paired high-precision measurement."""
    bound = FORWARD_FACTOR * kappa * sys.float_info.epsilon
    if backward > BACKWARD_LIMIT or native > bound or native > REFERENCE_FACTOR * stock:
        return "warning"
    if stock > bound and stock > native:
        return "faulty"
    return "pass"


def conditioning_states(rows, claim):
    """Require a paired independent control on every fixture of this reference."""
    witness = claim.get("reference_discrepancy", {}).get("witness", {})
    if witness.get("kind") != "high-precision-control" or witness.get("digits", 0) < 80:
        return {}
    grouped = defaultdict(list)
    for row in rows:
        if not row.get("outputs") or not all(row["outputs"]):
            return {}
        grouped[row["scenario"], row["fixture_sha256"]].append(row)
    states = {}
    for proof in claim["assessment"].get("controls", ()):
        key = proof["scenario"], proof["fixture_sha256"]
        if (
            key in states
            or key not in grouped
            or not reference_model.valid_witness(claim, key[1])
            or proof.get("digits") != [50, 80]
            or proof.get("matched") is not True
            or proof.get("comparison_sha256") != comparison_digest(grouped[key])
        ):
            return {}
        k, backward, native, stock = (
            proof.get(name)
            for name in ("kappa", "backward", "native_error", "reference_error")
        )
        if (
            any(
                v is None or not math.isfinite(v) or v < 0
                for v in (k, backward, native, stock)
            )
            or k <= 0
        ):
            return {}
        states[key] = conditioning_state(k, backward, native, stock)
    return states if states.keys() == grouped.keys() else {}


def reference_status(rows, entries, presets):
    """Decide one reference independently and annotate the scored comparison cells.

    A preset must cover all compared fixtures, including those on which the default
    already agreed. Proof of a faulty reference must cover the actual discrepancy.
    Mere presence of a compatibility option or register link proves neither.
    """
    if not rows:
        return dict(state="unmeasured", comparisons=0)
    claims = [entry for entry in entries if "assessment" in entry]
    if len(claims) > 1:
        raise ValueError("Ambiguous assessment for one reference")
    claim = claims[0] if claims else {}
    assessment = claim.get("assessment", {})
    kind = assessment.get("kind")
    fixtures = {(r["scenario"], r["fixture_sha256"]) for r in rows}
    reproduced = {k for k, proof in presets.items() if proof["agrees"]}
    variant = kind == "variant" and all(
        (agrees(r) and r["status"] != "fail")
        or (r["scenario"], r["fixture_sha256"]) in reproduced
        for r in rows
    )
    if assessment.get("replay"):
        variant = variant and fixtures <= reproduced
    controls = conditioning_states(rows, claim) if kind == "conditioning" else {}
    states = []
    for row in rows:
        check = row["validation"]
        documented = set(row.get("reference_discrepancy_ids", ()))
        if check["rule"] == "output-contract":
            # A package may define a previously undefined statistic or choose a
            # fixed support size. No other contract error is waived by a preset.
            reason = check.get("reason", "")
            convention = assessment.get("contract_difference")
            expected = (
                convention == "support-size"
                and row["metric"] == "selected"
                and reason.startswith("Different output shapes:")
            ) or (
                convention == "undefined-index"
                and row["metric"] == "ari"
                and reason == "Different missing or non-finite output values"
            )
            state = (
                "deviates"
                if variant and expected and fixtures <= reproduced
                else "fail"
            )
        elif variant:
            state = "deviates"
        elif agrees(row) and row["status"] != "fail":
            state = "pass"
        elif kind == "faulty" and (
            documented
            or (
                row["fixture_sha256"] in assessment.get("fixtures", ())
                and reference_model.valid_witness(claim, row["fixture_sha256"])
            )
        ):
            state = "faulty"
        elif check["rule"] in {"exact", "bitwise"} or (
            row["status"] == "fail"
            and not documented
            and not (
                kind == "rounding"
                and row["fixture_sha256"] in assessment.get("fixtures", ())
                and difference(row) <= assessment["bound"]
            )
        ):
            state = "fail"
        elif kind == "conditioning":
            state = controls.get((row["scenario"], row["fixture_sha256"]), "warning")
        else:
            state = "warning"
        row["display_status"] = state
        states.append(state)
    state = next(key for key in SEVERITY if key in states)
    if kind == "conditioning" and "warning" in states and state != "fail":
        state = "warning"
    explain = state != "pass" or bool(controls)
    peak = max(rows, key=difference)
    return dict(
        state=state,
        comparisons=len(rows),
        largest=difference(peak),
        metric=peak["metric"],
        note=assessment.get("sentence") if explain else None,
        explained=[claim["id"]] if claim and explain else [],
    )


def published_status(coverage, references, *, original=False):
    """Use only the primary references for the method. Coverage remains mandatory."""
    if coverage not in ("pass", PASS_DOCUMENTED, "warning"):
        return "fail", None, []
    if original:
        return "original", None, []
    primaries = [r for r in references if r["role"] == reference_model.PRIMARY]
    if not primaries or any(r["state"] == "unmeasured" for r in primaries):
        return "fail", None, []
    worst = min(primaries, key=lambda r: SEVERITY.index(r["state"]))
    return worst["state"], worst["note"], worst["explained"]
