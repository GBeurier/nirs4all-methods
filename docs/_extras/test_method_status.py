"""The site status rule: Pass, Pass with a deviating reference, Warning and Fail."""

import pytest
from method_status import NOTES, drop_timings, method_status

REFERENCE = {"id": "ref-run", "role": "reference", "reference_id": "pkg-fn"}
NATIVE = {"id": "native", "role": "native"}


def row(value, *, status="pass", rule="absolute-relative", relation="primary", within=True, fixture="f1"):
    validation = {"rule": rule, "within_budget": within}
    if rule == "exact":
        validation["relative_error"] = value
    else:
        validation.update(max_abs_diff=value, relative_error=value)
    return {"relation": relation, "status": status, "validation": validation, "left": NATIVE,
            "right": REFERENCE, "mode": "cli", "fixture": fixture, "fixture_sha256": "sha", "metric": "values"}


def status(rows, *, cells=None, register=None, campaign="pass", method="preprocessing.baselines.airpls"):
    return method_status({"id": method, "status": campaign}, rows, cells or {}, register or {})[0]


def test_agreement_within_1e_12_is_a_pass():
    assert status([row(0.0), row(1e-12), row(0.0, rule="exact")]) == "pass"


def test_any_larger_difference_is_never_a_plain_pass():
    assert status([row(0.0), row(2e-12)]) == "warning"
    # A secondary reference carries only the campaign budget, and still counts.
    assert status([row(0.0), row(3e-11, status="measured", relation="secondary")]) == "warning"
    # One mismatching discrete output is enough.
    assert status([row(0.25, rule="exact")]) == "warning"


def test_a_difference_outside_the_budget_without_explanation_fails():
    assert status([row(0.3, status="fail", within=False)]) == "fail"
    assert status([row(0.3, status="measured", relation="secondary", within=False)]) == "fail"
    # The campaign already qualified the method as a warning (bounded optimizer differences).
    assert status([row(0.3, status="fail", within=False)], campaign="warning") == "warning"


def test_documented_departures_reproduced_exactly_are_a_deviating_pass():
    cells = {("f1", "sha", "cli", "values", "pkg-fn"): {"entry"}}
    exact = {"entry": {"compatibility_status": "reproducible", "nature": "reference-default"}}
    assert status([row(0.3, status="fail", within=False)], cells=cells, register=exact) == "deviates"
    for entry in ({"compatibility_status": "reproducible-on-domain", "nature": "reference-default"},
                  {"compatibility_status": "reproducible", "nature": "reference-numerical-precision"}):
        assert status([row(0.3, status="fail", within=False)], cells=cells, register={"entry": entry}) == "warning"


def test_measurement_only_probes_do_not_count():
    assert status([row(0.0), row(5.0, status="measured", rule="measurement-only", within=False)]) == "pass"


def test_every_other_status_needs_a_plain_language_note():
    assert "preprocessing.baselines.airpls" in NOTES
    with pytest.raises(ValueError, match="without a plain-language note"):
        status([row(1.0)], method="no.such.method")


def test_published_records_carry_no_timing():
    details = {"m": {"cli_timing_pairs": [], "rows": [{"left": {"elapsed_ms": 1.0, "id": "a"}}],
                     "method": {"scores": {"cli": {"speed_display": "2×", "delta_display": "0"}}},
                     "fixture_settings": {"f": {"timed": True}}}}
    drop_timings(details)
    assert details == {"m": {"rows": [{"left": {"id": "a"}}], "method": {"scores": {"cli": {"delta_display": "0"}}},
                             "fixture_settings": {"f": {"timed": True}}}}
