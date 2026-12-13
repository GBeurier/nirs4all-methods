# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Method verdict from its qualified comparisons.

Only primary, binding and variant comparisons decide a verdict (``reference_model``).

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

from collections import defaultdict

from benchmarks.cross_binding import reference_model

MIN_FIXTURES = 2
MIN_REALISTIC = 1
PASS_DOCUMENTED = "pass-documented"
INSUFFICIENT = "insufficient-evidence"
SCORED = {"pass", "warning", "fail"}


def scored(row):
    return row["status"] in SCORED and row.get("validation", {}).get("rule") != "measurement-only"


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
        row["status"] == "fail" for row in rows
        if row["relation"] in reference_model.VERDICT_RELATIONS - {reference_model.PRIMARY}
    )
    if others_failed or evidence["unexplained_failures"]:
        return "fail", evidence
    if has_primary and (
        evidence["scored_fixtures"] < MIN_FIXTURES or evidence["realistic_fixtures"] < MIN_REALISTIC
    ):
        return INSUFFICIENT, evidence
    if any(row["status"] == "warning" for row in rows if row["relation"] in reference_model.VERDICT_RELATIONS):
        return "warning", evidence
    if evidence["documented_fixtures"]:
        return PASS_DOCUMENTED, evidence
    return ("pass" if complete else "gap"), evidence
