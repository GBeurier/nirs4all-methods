"""Cross-check the reporting threshold independently of the qualification budget."""

from benchmarks.cross_binding import method_verdict as engine
from benchmarks.cross_binding.qualification_validation import budget


def cell(value, expected=0.0, status="pass", fixture="f"):
    return dict(
        validation=budget([value], [expected]),
        status=status,
        scenario="design",
        fixture_sha256=fixture,
        metric="predictions",
        relation="primary",
    )


def test_elementwise_absolute_plus_relative():
    # A large channel must not mask a disagreement on a weak channel.
    assert engine.agrees(cell(1e-12))
    assert engine.agrees(cell(10 + 9e-12, 10.0))
    assert not engine.agrees({"validation": budget([1e8, 2e-12], [1e8, 0.0])})
    assert engine.reference_status([cell(2e-12)], [], {})["state"] == "warning"
    assert engine.reference_status([cell(1, 0, "fail")], [], {})["state"] == "fail"


def test_reproduction_must_cover_every_fixture():
    a, b = cell(1, 0, "fail"), cell(3, 3, fixture="g")
    entry = dict(
        id="profile",
        assessment=dict(kind="variant", sentence="Package convention.", replay=True),
    )
    proofs = {("design", "f"): dict(agrees=True)}
    assert engine.reference_status([a, b], [entry], proofs)["state"] == "fail"
    proofs["design", "g"] = dict(agrees=True)
    assert engine.reference_status([a, b], [entry], proofs)["state"] == "deviates"


def test_fault_requires_an_independent_witness():
    bad = cell(1, 0, "fail")
    entry = dict(id="defect", assessment=dict(kind="faulty", fixtures=["f"]))
    assert engine.reference_status([bad], [entry], {})["state"] == "fail"
    entry["reference_discrepancy"] = dict(
        witness=dict(
            kind="high-precision-control", digits=80, within_budget=True, fixtures=["f"]
        )
    )
    assert engine.reference_status([bad], [entry], {})["state"] == "faulty"
    bad["fixture_sha256"] = "elsewhere"
    assert engine.reference_status([bad], [entry], {})["state"] == "fail"


def test_conditioning_requires_explicit_choice_and_a_bounded_control():
    entry = dict(
        id="proof", assessment=dict(kind="ill-conditioned", fixtures=["f"], bound=1e-9)
    )
    rows = [cell(1e-10)]
    assert engine.reference_status(rows, [entry], {})["state"] == "warning"
    assert (
        engine.reference_status(rows, [entry], {}, conditioning_aware=True)["state"]
        == "pass"
    )
    assert (
        engine.reference_status([cell(2e-9)], [entry], {}, conditioning_aware=True)[
            "state"
        ]
        == "warning"
    )
    assert (
        engine.reference_status(
            [cell(1e-10, fixture="g")], [entry], {}, conditioning_aware=True
        )["state"]
        == "warning"
    )


def test_only_primary_decides_but_coverage_must_pass():
    refs = [
        dict(role="primary", state="pass", note=None, explained=[]),
        dict(role="secondary", state="fail"),
    ]
    assert engine.published_status("pass", refs)[0] == "pass"
    assert engine.published_status("fail", refs)[0] == "fail"
    assert engine.published_status("pass", refs[1:])[0] == "fail"
    assert engine.published_status("pass", refs[1:], original=True)[0] == "original"
    assert engine.published_status("gap", [], original=True)[0] == "fail"


def test_reassigned_reference_is_measured_on_destination():
    import json

    from benchmarks.cross_binding import reference_model

    methods = json.loads(reference_model.PATH.read_bytes())["methods"]
    for entry in reference_model._register_entries():
        if target := entry.get("reassignment"):
            declared = methods[target["method"]]
            assert target["method"] != entry["method_id"]
            assert target["reference_id"] in {
                ref["id"]
                for ref in [declared["primary"], *declared["secondaries"]]
                if ref
            }


def test_secondary_uses_the_same_relative_scale_as_the_primary():
    from benchmarks.cross_binding.qualification_validation import score_output

    def run(role, value):
        return dict(role=role, output=[dict(name="value", values=[value])])

    native = run("native", 1.0000000000005e-12)
    stock = run("reference", 0.0)
    assert not score_output({}, native, stock, "value")["agrees_1e12"]
    assert not score_output({}, stock, native, "value")["agrees_1e12"]


def test_a_matching_number_does_not_override_a_failed_contract():
    bad = cell(0, status="fail")
    entry = dict(
        id="profile", assessment=dict(kind="variant", sentence="Changed convention.")
    )
    assert engine.reference_status([bad], [entry], {})["state"] == "fail"


def test_only_declared_contract_difference_can_be_replayed():
    row = cell(0, status="fail")
    row.update(
        metric="ari",
        validation={
            "rule": "output-contract",
            "reason": "Different missing or non-finite output values",
        },
    )
    entry = dict(
        id="ari",
        assessment=dict(
            kind="variant", replay=True, contract_difference="undefined-index"
        ),
    )
    proofs = {("design", "f"): dict(agrees=True)}
    assert engine.reference_status([row], [entry], {})["state"] == "fail"
    assert engine.reference_status([row], [entry], proofs)["state"] == "deviates"
    row["validation"]["reason"] = "Different sample identities"
    assert engine.reference_status([row], [entry], proofs)["state"] == "fail"
