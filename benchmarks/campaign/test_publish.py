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
