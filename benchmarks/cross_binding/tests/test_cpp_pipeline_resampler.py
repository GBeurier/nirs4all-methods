"""Check the resampler profile of the C++ pipeline campaign without a native build."""

import numpy as np
import pytest

pytest.importorskip("n4m")

from benchmarks.cross_binding import cpp_pipeline_spectral as spectral
from benchmarks.cross_binding.run_cpp_pipeline_reference import (
    _eligible,
    _select,
)
from benchmarks.cross_binding.run_reference_transform_fixtures import direct_transform
from benchmarks.cross_binding.run_transform_qualification import transform_estimator

REVISION = "e" * 40
SDK_REFERENCE = "nirs4all.operators.transforms.Resampler"
PARAMS = {"target_wavelengths": [4050.0, 5000.0, 5900.0], "method": "linear", "bounds_error": True, "axis_unit": "cm-1"}
AXIS = np.array([4000.0, 4400.0, 5450.0, 6200.0])
ROWS = np.array([[1.0, 2.0, 4.0, 8.0], [2.0, 3.0, 5.0, 7.0]])
CASE = {"id": "c", "kind": "spectra", "language": "Python", "tolerance": 5e-7,
        "comparison": {"metric": "Max absolute spectral difference", "status": "pass"}}


def archive(params=PARAMS, operator="MethodsSdkResampler"):
    return {
        "run": {"mode": "in-n4a", "role": "binding", "runtime": {"library_revision": REVISION}},
        "result": {"outputs": [{}]},
        "recipe": {"language": "Python", "pipeline": [
            {"operator": operator, "params": dict(params), "id": "transform"},
            {"id": "capture", "operator": "qualification_capture_spectra", "params": {}},
        ]},
    }


def fake_probe(offset=0.0):
    """Stand in for the native probe: interpolate and publish the grid it was asked for, shifted."""
    calls = []

    def probe(_exe, _library, _revision, _version, method, params, calibration, evaluation, target, axis,
              output_axis, **_):
        calls.append({"method": method, "params": params, "axis": axis, "output_axis": output_axis})
        grid = np.asarray(params["target_wavelengths"]) + offset
        values = np.stack([np.interp(grid, axis, row) for row in evaluation])
        return (values, grid), 0.0

    return probe, calls


def resampler(**overrides):
    cpp = {"method": "preprocessing.resampling.resampler", "library": "libn4m.so", "probe": "probe",
           "revision": REVISION, "version": "1.6.0"}
    return spectral.CppProbeResampler(**{**PARAMS, **overrides}, cpp=cpp)


def test_resampler_recipe_must_record_every_native_option():
    assert spectral.missing_resampler_options(PARAMS) == []
    assert spectral.missing_resampler_options({"target_wavelengths": [1.0]}) == ["method", "bounds_error", "axis_unit"]
    assert _eligible({"kind": "spectra"}, archive(), REVISION)
    assert not _eligible({"kind": "spectra"}, archive({k: v for k, v in PARAMS.items() if k != "axis_unit"}), REVISION)
    assert not _eligible({"kind": "spectra"}, archive(operator=SDK_REFERENCE), REVISION)
    assert not _eligible({"kind": "spectra"}, archive(), "f" * 40)
    assert spectral.uses_specialized_spectral_adapter(archive())


def test_a_resampler_row_is_selected_only_through_the_composition_operand():
    # No caller-controlled widening: the wrapper symbol alone never qualifies, only the canonical operand does.
    wrapped = {"reference": {"symbol": SDK_REFERENCE}}
    assert not _select(CASE, wrapped, False, "spectra")
    assert not _select(CASE, {"reference": {"symbol": "scipy.interpolate.interp1d"}}, False, "spectra")
    assert _select(CASE, {**wrapped, "canonicalReferenceOperand": "reference"}, False, "spectra")
    assert not _select({**CASE, "cppNative": {"archive": "x.n4a"}},
                       {**wrapped, "canonicalReferenceOperand": "reference"}, False, "spectra")
    with pytest.raises(TypeError):
        _select(CASE, wrapped, False, "spectra", SDK_REFERENCE)


def test_resampler_labels_the_dataset_from_the_owner_axis_not_the_recipe(monkeypatch):
    probe, calls = fake_probe(offset=0.5)
    monkeypatch.setattr(spectral, "probe_transform", probe)
    estimator = resampler().fit(ROWS, wavelengths=AXIS)
    assert not hasattr(estimator, "interpolator_params_")  # no label before the owner publishes one
    values = estimator.transform(ROWS)
    labels = estimator.interpolator_params_["target_wavelengths"]
    np.testing.assert_array_equal(labels, np.asarray(PARAMS["target_wavelengths"]) + 0.5)
    assert values.shape == (2, 3)
    (call,) = calls
    assert call["output_axis"] is True
    np.testing.assert_array_equal(call["axis"], AXIS)
    assert call["params"]["axis_unit"] == "cm-1" and call["params"]["bounds_error"] is True


def test_resampler_refuses_missing_wavelengths_and_a_mismatched_declared_unit(monkeypatch):
    probe, _ = fake_probe()
    monkeypatch.setattr(spectral, "probe_transform", probe)
    with pytest.raises(ValueError, match="no fit wavelengths"):
        resampler().fit(ROWS)
    with pytest.raises(ValueError, match="axis_unit 'nm'"):
        resampler(axis_unit="nm").fit(ROWS, wavelengths=AXIS)


def test_an_unspecified_unit_is_not_inferred(monkeypatch):
    probe, calls = fake_probe()
    monkeypatch.setattr(spectral, "probe_transform", probe)
    resampler(axis_unit=None).fit(ROWS, wavelengths=AXIS).transform(ROWS)
    assert "axis_unit" not in calls[0]["params"]


def test_current_sdk_uses_the_registered_role_without_replacing_the_scipy_reference(monkeypatch):
    from n4m import roles
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "nirs4all.operators", SimpleNamespace(transforms=SimpleNamespace()))
    with pytest.raises(ValueError, match="audited SciPy reference"):
        transform_estimator(SDK_REFERENCE, PARAMS)
    assert roles.method_class("preprocessing.resampling.resampler") is roles.Resampler
    assert type(transform_estimator("MethodsSdkResampler", PARAMS)) is roles.Resampler
    assert not isinstance(resampler(), roles.Resampler)
    with pytest.raises(ValueError, match="axis_unit 'nm'"):
        transform_estimator("MethodsSdkResampler", {**PARAMS, "axis_unit": "nm"})


def test_direct_methods_recipe_preserves_evaluation_ids_and_axis():
    block = {"x": ROWS.tolist(), "axis": AXIS.tolist(), "axis_unit": "cm-1"}
    inputs = {
        "fit": {**block, "sample_ids": ["fit-a", "fit-b"]},
        "evaluate": {**block, "sample_ids": ["test-b", "test-a"], "x": ROWS[::-1].tolist()},
    }
    output, _ = direct_transform(inputs, archive()["recipe"])
    assert output["sample_ids"] == ["test-b", "test-a"]
    assert output["axis"] == PARAMS["target_wavelengths"]
    assert output["axis_unit"] == "cm-1"
    np.testing.assert_allclose(output["values"], [np.interp(output["axis"], AXIS, row) for row in ROWS[::-1]])

    inputs["evaluate"]["axis"] = AXIS[::-1].tolist()
    with pytest.raises(ValueError, match="shared cm-1 axis"):
        direct_transform(inputs, archive()["recipe"])
