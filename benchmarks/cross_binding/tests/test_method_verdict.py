# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The pass rule: fixture minimum, realistic NIRS fixture, probes and witnessed discrepancies."""

import numpy as np

from benchmarks.cross_binding import fixture_domain, method_verdict
from benchmarks.cross_binding.qualification_scenarios import ANCHOR_SCENARIOS, generate


def row(digest, status="pass", relation="primary", **extra):
    return {
        "relation": relation, "status": status, "mode": "cli", "fixture_sha256": digest,
        "validation": {"rule": "absolute-relative"}, **extra,
    }


def status(rows, **kwargs):
    return method_verdict.method_status(rows, has_primary=True, **kwargs)[0]


def test_pass_needs_two_clean_fixtures_one_realistic():
    assert status([row("a")], realistic={"a"}) == method_verdict.INSUFFICIENT
    assert status([row("a"), row("b")]) == method_verdict.INSUFFICIENT
    assert status([row("a"), row("b")], realistic={"b"}) == "pass"
    # Measurement-only rows are not scored evidence.
    measured = row("b", validation={"rule": "measurement-only"})
    assert status([row("a"), measured], realistic={"a", "b"}) == method_verdict.INSUFFICIENT


def test_probe_fixtures_never_count():
    rows = [row("a"), row("probe")]
    assert status(rows, realistic={"a", "probe"}, probes={"probe"}) == method_verdict.INSUFFICIENT


def test_failures_stay_failures_unless_every_cell_is_witnessed():
    clean = [row("a"), row("b")]
    unexplained = row("c", "fail")
    assert status([*clean, unexplained], realistic={"a"}) == "fail"
    unwitnessed = row("c", "fail", unwitnessed_discrepancy_ids=["entry"])
    assert status([*clean, unwitnessed], realistic={"a"}) == "fail"
    witnessed = row("c", "fail", reference_discrepancy_ids=["entry"])
    verdict, evidence = method_verdict.method_status(
        [*clean, witnessed], has_primary=True, realistic={"a"},
    )
    assert verdict == method_verdict.PASS_DOCUMENTED
    assert evidence["documented_fixtures"] == 1 and evidence["scored_fixtures"] == 2
    # The documented fixture is not a clean fixture.
    assert status([row("a"), witnessed], realistic={"a"}) == method_verdict.INSUFFICIENT
    # A failed binding comparison always fails the method.
    assert status([*clean, row("a", "fail", relation="binding")], realistic={"a"}) == "fail"


def test_methods_without_primary_keep_coverage_rule():
    rows = [row("a", relation="binding")]
    assert method_verdict.method_status(rows, has_primary=False)[0] == "pass"
    assert method_verdict.method_status(rows, has_primary=False, complete=False)[0] == "gap"


def test_fixture_domain_recognises_spectra_only():
    anchors = {case.id: case for case in ANCHOR_SCENARIOS}
    reflectance = generate(anchors["pls-reflectance-wide-v1"])["x_train"]
    assert fixture_domain.classify(reflectance) == fixture_domain.NIRS
    for name in ("pls-normal-tall-v1", "pcr-heavy-square-v1", "pls-normal-wide-v1"):
        assert fixture_domain.classify(generate(anchors[name])["x_train"]) == fixture_domain.OTHER
    rng = np.random.default_rng(1)
    random_loadings = rng.normal(size=(30, 1)) @ rng.normal(size=(1, 200))
    assert fixture_domain.classify(random_loadings) == fixture_domain.OTHER
    assert fixture_domain.classify(derived=True) == fixture_domain.NIRS
