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
