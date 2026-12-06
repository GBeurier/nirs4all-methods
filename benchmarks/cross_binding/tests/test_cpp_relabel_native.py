"""A C++ method operand becomes the canonical operand only when the method's canonical reference is the C++ SDK."""

from benchmarks.cross_binding.run_cpp_pipeline_reference import _select

CASE = {
    "id": "scope",
    "language": "Python",
    "comparison": {"metric": "rmse_rel", "value": 0.0, "status": "pass", "tolerance": 1e-8},
}


def test_a_case_with_a_method_operand_is_relabeled_only_on_request_and_for_a_native_canonical_reference():
    held = {**CASE, "cppNative": {"archive": "m/scope/native-cpp/cpp-sdk-method.n4a"}}
    assert not _select(held, {}, True, "prediction")
    assert _select(held, {}, True, "prediction", relabel=True)
    # An external canonical reference keeps the C++ run as the method operand.
    assert not _select(held, {}, False, "prediction", relabel=True)


def test_a_case_that_already_holds_the_reference_operand_is_never_measured_again():
    done = {**CASE, "cppReference": {"archive": "m/scope/native-cpp/cpp-sdk-reference.n4a"}}
    assert not _select(done, {}, True, "prediction", relabel=True)
    assert _select(CASE, {}, True, "prediction")


def test_an_external_reference_switch_requires_the_verified_reference_operand():
    held = {**CASE, "kind": "classification", "cppReference": {"archive": "m/scope/native-cpp/ref.n4a"}}
    external = {"canonicalReferenceOperand": "reference"}
    assert not _select(held, external, False, "classification")
    assert not _select(held, {}, False, "classification", relabel=True)
    assert _select(held, external, False, "classification", relabel=True)
