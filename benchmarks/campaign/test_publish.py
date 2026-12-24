"""Evidence requirements for profiles without a stock implementation."""

from publish import original_profile


def test_original_requires_executed_equations_and_five_hosts():
    method = "selection.scars"
    spec = dict(primary=None, no_reference="original (no external reference)")
    proof = dict(
        equation_controls={method: "tests.test_example::test_scars"},
        coverage={method: dict(native=1)},
        host_identity={
            method: dict.fromkeys(("rust", "r", "octave", "python", "wasm"), "verified")
        },
    )
    assert original_profile(method, spec, proof)
    assert not original_profile(method, dict(spec, primary={"id": "stock"}), proof)
    assert not original_profile(method, spec, dict(proof, equation_controls={}))
    proof["host_identity"][method].pop("wasm")
    assert not original_profile(method, spec, proof)


def test_paired_trials_require_stable_operands_and_complete_budget(tmp_path):
    import json

    import pytest
    from paired_cli import trials

    path = tmp_path / "lane"
    records = [
        dict(
            method="example",
            scenario="fixed",
            fixture_sha256="a" * 64,
            library="b" * 64,
            revision="owner",
            trial=i,
            runs=[
                dict(id=arm, role=arm, sha256=arm, elapsed_ms=i + 1, version="1")
                for arm in ("native", "reference")
            ],
        )
        for i in range(6)
    ]

    def replay():
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return list(trials(tmp_path, 5))

    [(_, _, clocks, _, _, _)] = replay()
    assert clocks["native"]["warmup_ms"] == [1]
    assert clocks["reference"]["samples_ms"] == [2, 3, 4, 5, 6]
    records[0]["runs"][0]["sha256"] = "other"
    assert not replay()
    records[0]["runs"][0]["sha256"] = "native"
    records[-1]["runs"][1]["version"] = "2"
    assert not replay()
    records.pop()
    with pytest.raises(ValueError, match="incomplete set"):
        replay()


def test_replay_can_only_append_separately_measured_secondaries():
    import json

    import pytest
    from campaign import check_reference_extension

    def model(*refs, primary="stock"):
        data = {"methods": {"fit": {"primary": primary, "secondaries": list(refs)}}}
        return (json.dumps(data, indent=1) + "\n").encode()

    old = dict(id="old", lane="archive")
    new = dict(id="new", lane="extended")
    frozen = model(old)
    check_reference_extension(frozen, model(old, new))
    for changed in (
        model(old, primary="different"),
        model(new),
        model(old, old),
        model(old, dict(new, lane="archive")),
        model(),
    ):
        with pytest.raises(ValueError):
            check_reference_extension(frozen, changed)


def test_replay_preserves_science_when_removing_internal_catalog_notes():
    import pytest
    from campaign import check_catalog_documentation

    old = """
notes: Internal comparison.
alpha: 1
parity:
  profiles:
    - {kind: related_comparison, reference: nirs4all 1.6.1}
    - {kind: analytic_witness, reference: equation}
"""
    current = old.replace("Internal comparison.", "Equation.").replace(
        "    - {kind: related_comparison, reference: nirs4all 1.6.1}\n", ""
    )
    check_catalog_documentation(old, current)
    for change in (current.replace("alpha: 1", "alpha: 2"), current.replace("equation", "other")):
        with pytest.raises(ValueError):
            check_catalog_documentation(old, change)


def test_archived_sdk_operator_is_removed_without_losing_binding_evidence():
    from measure import remove_archived_self_references

    runs = [
        dict(id="stock", role="reference", implementation="scipy.interpolate.interp1d"),
        dict(id="self", role="reference", implementation="nirs4all.operators.transforms.Resampler"),
        dict(id="cpp", role="native"),
        dict(id="py", role="binding", implementation="n4m.Resampler"),
    ]
    edges = [dict(left="cpp", right=entry) for entry in ("stock", "py", "self")]
    case = dict(runs=dict(cli=runs), comparisons=edges)
    remove_archived_self_references(case)
    assert case["comparisons"] == edges[:2]
    assert [r["id"] for r in case["runs"]["cli"]] == ["stock", "cpp", "py"]


def test_publish_keeps_the_hosted_references_without_their_outputs(tmp_path):
    import json

    from publish import hosted_references

    assert hosted_references(tmp_path) == []
    judgement = {"reference direct = pipeline": {"max_abs": 0.0, "within": True}}
    pair = dict(method="example", reference_id="stock", errors={}, judgement=judgement)
    (tmp_path / "nodes-r.json").write_text(
        json.dumps({"versions": {}, "pairs": [dict(pair, runs=[{"output": [1.0]}])]})
    )
    assert hosted_references(tmp_path) == [dict(pair, sdk="r")]
