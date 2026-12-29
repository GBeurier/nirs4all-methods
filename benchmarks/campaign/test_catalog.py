"""Campaign fixture contracts independent of the installed SDKs."""

import pytest
from catalog.fixtures import OPTIONS, fixture, procedure
from catalog.run import compare, materialize


@pytest.mark.parametrize(
    ("method", "role"),
    [
        ("models.pls.pls_canonical", "regressor"),
        ("models.pls.pls_canonical", "transformer"),
        ("models.pls.pls_svd", "transformer"),
    ],
)
def test_two_response_pls(method, role):
    request, fits = materialize([{"method_id": method, "role": role, "params": {}}])
    data = request["dataset"]["dataset"]
    assert len(data["target_names"]) == 2
    targets = dict(zip(data["sample_ids"], data["y"]["values"], strict=True))
    for fit in fits:
        assert fit["y"] == [v for key in fit["train_ids"] for v in targets[key]]
    if role == "transformer":
        return
    blocks = [
        {"sample_ids": f["sample_ids"], "values": [[1, 2]] * len(f["probe"])}
        for f in fits
    ]
    arm = {"status": "pass", "output": blocks}
    assert compare({"cli": arm, "n4a": arm}, fits, 2)
    assert not compare({"cli": arm, "n4a": arm}, fits, 1)


def test_synthetic_inputs():
    (step,) = fixture(
        {
            "method_id": "preprocessing.signal_conversion.component_mixture",
            "role": "transformer",
            "retention": False,
            "inputs": {},
            "required_params": [
                "wavelengths",
                "band_centers",
                "band_sigmas",
                "band_amplitudes",
            ],
        }
    )
    _, fits = materialize([step])
    for key in ("band_centers", "band_sigmas", "band_amplitudes", "band_components"):
        assert len(step["params"][key]) == len(fits[0]["x"][0])
    for scope in range(3):
        for name, param in (("concentration", "n_samples"), ("target", "coefficients")):
            case, (fit,) = procedure(
                {
                    "method_id": f"utilities.{name}_sampler",
                    "required_params": [param],
                    "inputs": {},
                    "defaults": {},
                },
                scope,
            )
            value = case["operation"]["params"][param]
            if name == "concentration":
                assert value > 0 and case["source"]["cols"] == 1
            else:
                assert len(value) == len(fit["x"][0])


def test_normal_augmenters():
    assert {
        name.split(".")[-1]
        for name, params in OPTIONS.items()
        if params.get("distribution") == "normal"
    } == {
        "linear_drift",
        "poly_drift",
        "local_warp",
        "wavelength_shift",
        "wavelength_stretch",
    }


def test_bagging_defaults_keep_empty_fit_inputs():
    (step,) = fixture(
        {
            "method_id": "models.ensembles.bagging_pls",
            "role": "regressor",
            "inputs": {"draws": "optional"},
            "required_params": [],
            "retention": False,
        }
    )
    assert step["fit_inputs"] == {}
