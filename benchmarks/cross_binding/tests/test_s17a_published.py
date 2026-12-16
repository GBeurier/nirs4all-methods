# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Portable CLI qualification against the pinned published S17a calls."""

import numpy as np
import pytest

from benchmarks.cross_binding.s17a_published import CLI, cases, measure, model_profiles

pytestmark = pytest.mark.skipif(
    not CLI.is_file(), reason="build the portable role runner first"
)

PROFILES = list(cases())


@pytest.mark.parametrize(
    "case",
    [case for case in PROFILES if not case.method.endswith("componentwise_boosting")],
    ids=lambda case: f"{case.method}/{case.fixture}",
)
def test_published_profile(case):
    result = measure(case)
    if "unavailable" in result:
        pytest.skip(result["unavailable"])
    if case.method == "models.pls.kernel" and case.fixture in {
        "seed-91-sigmoid-k2",
        "seed-91-sigmoid-k3",
    }:
        print(result)
        assert result["qualified"], result
        assert (
            result["control"]["reference_max_abs_error"]
            > result["control"]["native_max_abs_error"]
        )
        return
    assert result["within_budget"], result


def test_faulty_reference_does_not_excuse_a_shared_error():
    from benchmarks.campaign.rounding_controls import paired_control

    target = np.ones(2)
    stock = target + 3e-12
    proof = paired_control(target, target, np.eye(2), stock.copy(), stock)
    assert proof["state"] == "warning"
    assert not proof["reference_less_accurate"]


@pytest.mark.parametrize(
    "case",
    [
        case
        for case in model_profiles()
        if case.method.endswith("componentwise_boosting")
    ],
    ids=lambda case: case.fixture,
)
def test_componentwise_boosting(case):
    result = measure(case)
    if "unavailable" in result:
        pytest.skip(result["unavailable"])
    assert result["within_budget"], result


def test_componentwise_paper_profile_and_archive():
    from n4m import roles

    x = np.array([[-1.0, -2.0], [1.0, -2.0], [-1.0, 2.0], [1.0, 2.0]])
    y = 4 + 3 * x[:, 0] + x[:, 1]
    # The first update picks column 0 (correlation score 6 rather than 4).
    # At nu=1/2, column 1 wins the next step (score 4 versus 3).
    model = roles.ComponentwiseBoosting(mstop=2, nu=0.5).fit(x, y)
    expected = [4.5, 6.5]
    query = [[1.0, -2.0], [1.0, 2.0]]
    np.testing.assert_array_equal(model.predict(query), expected)
    restored = roles.NativeRegressor.from_n4me(model.to_n4me())
    np.testing.assert_array_equal(restored.predict(query), expected)


@pytest.mark.parametrize(
    "case",
    list(
        {
            (
                case.method,
                case.params.get("preset", case.params.get("profile")),
                case.params.get("segments"),
            ): case
            for case in PROFILES
            if any(name in case.params for name in ("profile", "preset", "segments"))
        }.values()
    ),
    ids=lambda case: f"{case.method}/{case.fixture}",
)
def test_profile_binding_and_archive_agree_with_the_cli(case):
    from n4m.roles import NativeEstimator
    from n4m.roles._base import method_class

    from benchmarks.cross_binding.s17a_published import native

    inputs = dict(case.inputs)
    y = inputs.pop("Y", inputs.pop("labels", None))
    fitted = method_class(case.method)(**case.params).fit(case.fit, y, **inputs)
    method = "predict" if case.role == "predict_labels" else case.role
    archived = NativeEstimator.from_n4me(fitted.to_n4me(allow_training_rows=True))
    expected = native(case, CLI)
    for model in (fitted, archived):
        received = np.asarray(getattr(model, method)(case.query)).reshape(
            expected.shape
        )
        np.testing.assert_array_equal(received, expected)


def test_norris_presets_own_their_formulations():
    profiles = [c.params for c in PROFILES if c.method.endswith(".norris_williams")]
    assert {p["preset"] for p in profiles} == {"prospectr", "chemotools"}
    assert all("formulation" not in p for p in profiles)


@pytest.mark.parametrize(
    "case",
    [case for case in PROFILES if case.method == "models.pls.kernel" and case.params["kernel"] == "sigmoid"],
    ids=lambda case: case.fixture,
)
def test_column_centered_sigmoid_control_and_reload(case):
    from n4m import roles

    from benchmarks.campaign.model_precision import control, prediction
    from benchmarks.cross_binding.s17a_published import native, native_request

    expected = control(prediction, native_request(case))
    observed = native(case, CLI)
    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)

    model = roles.KernelPLS(**case.params).fit(case.fit, case.inputs["Y"])
    restored = roles.KernelPLS.from_n4me(model.to_n4me(allow_training_rows=True))
    for query in (case.query, -case.query):
        np.testing.assert_array_equal(
            restored.predict(query).ravel(), model.predict(query).ravel()
        )
    np.testing.assert_array_equal(restored.predict(case.query).ravel(), observed.ravel())
