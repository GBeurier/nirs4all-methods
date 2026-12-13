# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Numerical budgets and verdicts for declared conditioning systems."""

import numpy as np
import pytest

from benchmarks.cross_binding.conditioning_budget import (
    EXACT_CHANNEL_LIMIT,
    QUALIFIER,
    RELATIVE_ALLOWANCE_CAP,
    UNIT_ROUNDOFF,
    whittaker_condition,
)
from benchmarks.cross_binding.published_references.baselines import (
    pybaselines_transform,
)
from benchmarks.cross_binding.qualification_validation import qualified_edge
from benchmarks.cross_binding.report_anchored_campaign import project_scope

ASLS = "preprocessing.baselines.asls"
AIRPLS = "preprocessing.baselines.airpls"
ARPLS = "preprocessing.baselines.arpls"
IASLS = "preprocessing.baselines.iasls"
VSN = "preprocessing.scatter.vsn"


@pytest.mark.parametrize("order", [1, 2, 3])
def test_analytic_bound_covers_exact_condition_number(order):
    weights = np.array([[0.02, 0.02, 0.98, 0.02, 0.98], [0.98, 0.02, 0.98, 0.98, 0.02]])
    lam = 100.0
    differences = np.diff(np.eye(weights.shape[-1]), n=order, axis=0)
    expected = max(
        np.linalg.cond(np.diag(row) + lam * differences.T @ differences, p=2)
        for row in weights
    )
    exact = whittaker_condition(weights, lam, order, exact=True)
    bound = whittaker_condition(weights, lam, order, exact=False)
    assert exact == pytest.approx(expected)
    assert exact <= bound == pytest.approx((0.98 + lam * 4**order) / 0.02)


def operands(delta, *, channels=5, weights=True):
    reference = np.ones((1, channels))
    actual = reference.copy()
    actual[0, 0] += delta
    native = {
        "role": "native",
        "output": {"values": actual.tolist(), "dtype": "float64"},
        "conditioning_inputs": {
            "params": {"lam": 50_000, "p": 0.02},
            "input_max_abs": 2.0,
        },
    }
    if weights:
        native["output"]["final_weights"] = np.full((1, channels), 0.02).tolist()
    return native, {
        "role": "reference",
        "reference_role": "primary",
        "output": {"values": reference.tolist(), "dtype": "float64"},
    }


@pytest.mark.parametrize(
    ("delta", "upstream", "status", "qualifier"),
    [
        (1e-12, "fail", "pass", None),
        (1e-9, "fail", "pass", QUALIFIER),
        (1e-6, "pass", "fail", None),
    ],
)
def test_three_verdict_regimes(delta, upstream, status, qualifier):
    edge = qualified_edge({"status": upstream}, *operands(delta), method=ASLS)
    check = edge["validation"]
    assert edge["status"] == status
    assert check["qualifier"] == qualifier
    assert check["max_abs_diff"] == pytest.approx(delta, abs=1e-15)
    assert check["max_rel_diff"] == check["max_abs_diff"]
    assert check["kappa_method"] == "exact"
    assert check["kappa_source"] == "native_final_weights"
    assert check["weights_source"] == "final"
    assert check["achievable_accuracy"] == check["kappa"] * UNIT_ROUNDOFF
    assert check["tol_cond"] == 4 * check["achievable_accuracy"] * 2
    assert check["within_budget"] is (delta == 1e-12)


@pytest.mark.parametrize(("delta", "status"), [(1.9e-6, "pass"), (2.1e-6, "fail")])
def test_allowance_never_exceeds_the_relative_cap(delta, status):
    # lam 1e12 gives 4 kappa u far above the cap; the allowance stays at
    # RELATIVE_ALLOWANCE_CAP times the scale (input_max_abs 2.0).
    native, reference = operands(delta)
    native["conditioning_inputs"]["params"]["lam"] = 1e12
    edge = qualified_edge({"status": "fail"}, native, reference, method=ASLS)
    check = edge["validation"]
    assert 4 * check["achievable_accuracy"] > RELATIVE_ALLOWANCE_CAP
    assert check["allowance_capped"] is True
    assert check["tol_cond"] == pytest.approx(RELATIVE_ALLOWANCE_CAP * 2)
    assert edge["status"] == status


@pytest.mark.parametrize(("multiple", "status"), [(0.99, "pass"), (1.01, "fail")])
def test_vsn_polynomial_verdict_uses_the_fitted_weighted_gram(multiple, status):
    channels = np.arange(1, 34, dtype=float)
    weights = np.linspace(0, 1, channels.size) ** 2
    basis = np.column_stack([channels**degree for degree in range(3)])
    gram = basis.T @ np.diag(weights / weights.sum()) @ basis
    kappa = np.linalg.cond(gram, p=2)
    delta = multiple * (4 * kappa * UNIT_ROUNDOFF * 2)
    native, reference = operands(delta, channels=channels.size, weights=False)
    native["conditioning_inputs"]["n_parameters"] = 4
    native["output"]["effective_weights"] = weights[None, :]

    edge = qualified_edge({"status": "pass"}, native, reference, method=VSN)
    check = edge["validation"]
    assert edge["status"] == status
    assert check["qualifier"] == (QUALIFIER if status == "pass" else None)
    assert not check["within_budget"]
    assert (check["atol"], check["rtol"]) == (1e-12, 1e-10)
    assert check["kappa_method"] == "exact"
    assert check["kappa_source"] == "native_effective_weights"
    assert check["kappa"] == pytest.approx(kappa)
    assert check["tol_cond"] == pytest.approx(4 * kappa * UNIT_ROUNDOFF * 2)

    del native["output"]["effective_weights"]
    edge = qualified_edge({"status": "pass"}, native, reference, method=VSN)
    assert edge["status"] == "fail"
    assert edge["validation"]["tol_cond"] is None


def test_large_system_uses_bound(monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("A large system should use the analytic bound")

    monkeypatch.setattr(np.linalg, "cond", unexpected)
    native, reference = operands(1e-9, channels=EXACT_CHANNEL_LIMIT + 1)
    check = qualified_edge({"status": "fail"}, native, reference, method=ASLS)[
        "validation"
    ]
    assert check["kappa_method"] == "bound"
    assert check["kappa_source"] == "analytic_bound"
    assert check["weights_source"] == "final"
    assert check["kappa"] == pytest.approx((0.02 + 50_000 * 16) / 0.02)


@pytest.mark.parametrize(("method", "floor"), [(ASLS, 0.02), (IASLS, 0.02**2)])
def test_missing_weights_use_the_parameter_floor(method, floor):
    edge = qualified_edge(
        {"status": "fail"}, *operands(1e-9, weights=False), method=method
    )
    check = edge["validation"]
    assert check["kappa_method"] == "bound"
    assert check["kappa_source"] == "analytic_bound"
    assert check["weights_source"] == "parameter-floor"
    assert check["kappa"] == pytest.approx((1 + 50_000 * 16) / floor)


def test_missing_weights_cannot_pass_without_a_finite_bound():
    native, reference = operands(1e-9, weights=False)
    edge = qualified_edge({"status": "pass"}, native, reference, method=ARPLS)
    assert edge["status"] == "fail"
    assert edge["validation"]["kappa"] is None
    assert edge["validation"]["tol_cond"] is None


def test_pybaselines_reference_zero_weights_allow_an_exact_condition_number():
    pybaselines = pytest.importorskip("pybaselines")
    pytest.importorskip("nirs4all")
    pytest.importorskip("n4m")
    from benchmarks.cross_binding.run_anchored_spectral_fixtures import (
        record_reference_weights,
    )

    x = np.arange(30, dtype=np.float64)
    spectrum = 0.1 * np.sin(x) + np.exp(-0.2 * (x - 15) ** 2)
    params = {"lam": 100.0}
    corrected, weights = pybaselines_transform(
        "airpls", spectrum[None, :], params, final_weights=True
    )
    baseline, fitted = pybaselines.Baseline(x).airpls(spectrum, **params)
    np.testing.assert_array_equal(corrected[0], spectrum - baseline)
    np.testing.assert_array_equal(weights[0], fitted["weights"])
    assert (weights == 0).any()
    native, reference = operands(1e-9, channels=len(x), weights=False)
    native["conditioning_inputs"]["params"] = params
    actual = corrected.copy()
    actual[0, np.argmin(np.abs(corrected[0]))] += 2e-12
    native["output"]["values"] = actual.tolist()
    reference["output"].update(values=corrected.tolist(), sample_ids=["test"])
    recipe = {
        "pipeline": [{"operator": "pybaselines.Baseline.airpls", "params": params}]
    }
    query = {"x": [spectrum.tolist()], "sample_ids": ["test"]}
    run = {
        **reference,
        "recipe": recipe,
        "mode": "out-n4a",
        "outputs": [reference["output"]],
    }
    record_reference_weights({"method": AIRPLS}, query, recipe, {"runs": [run]})
    np.testing.assert_array_equal(reference["output"]["final_weights"], weights)
    differences = np.diff(np.eye(len(x)), n=2, axis=0)
    expected = np.linalg.cond(
        np.diag(weights[0]) + params["lam"] * (differences.T @ differences)
    )
    edge = qualified_edge({"status": "fail"}, native, reference, method=AIRPLS)
    check = edge["validation"]
    assert edge["status"] == "pass"
    assert check["qualifier"] == QUALIFIER
    assert check["kappa_source"] == "reference_final_weights"
    assert check["kappa_method"] == "exact"
    assert check["kappa"] == pytest.approx(expected)
    assert check["tol_cond"] == pytest.approx(4 * expected * UNIT_ROUNDOFF * 2)


@pytest.mark.parametrize("smallest", [0.0, 1e-20])
@pytest.mark.parametrize(("delta", "status"), [(1e-9, "fail"), (1e-12, "pass")])
def test_singular_reference_system_uses_strict_budget(smallest, delta, status):
    native, reference = operands(delta, weights=False)
    native["conditioning_inputs"]["params"]["lam"] = 0.0
    reference["output"]["final_weights"] = [[smallest, 1.0, 1.0, 1.0, 1.0]]
    edge = qualified_edge({"status": "pass"}, native, reference, method=ARPLS)
    check = edge["validation"]
    assert edge["status"] == status
    assert check["kappa_source"] == "singular"
    assert check["kappa"] == (1 / smallest if smallest else None)
    assert check["tol_cond"] is None
    assert check["qualifier"] is None


@pytest.mark.parametrize(("order", "expected"), [(1, "fail"), (2, "pass")])
@pytest.mark.parametrize("weights", [False, True])
def test_audit_delta_is_checked_against_the_actual_penalty_order(order, expected, weights):
    native, reference = operands(5e-8, weights=weights)
    native["conditioning_inputs"] = {
        "params": {"lam": 1e5, "p": 0.01, "diff_order": order}, "input_max_abs": 1.0,
    }
    if weights:
        native["output"]["final_weights"] = [[0.01] * 5]
    edge = qualified_edge({"status": "warning"}, native, reference, method=ASLS)
    check = edge["validation"]
    assert check["ratio"] == pytest.approx(495.0495)
    assert check["within_budget"] is False
    assert check["tol_cond"] == pytest.approx(4 * check["kappa"] * UNIT_ROUNDOFF)
    assert (check["max_abs_diff"] <= check["tol_cond"]) == (expected == "pass")
    assert edge["status"] == expected


def test_non_declared_methods_and_secondary_references_use_the_standard_budget():
    native, reference = operands(1e-9)
    edge = {"status": "pass"}
    unchanged = qualified_edge(
        edge, native, reference, method="preprocessing.baselines.modpoly"
    )
    assert unchanged == qualified_edge(edge, native, reference)
    assert unchanged["status"] == "fail"
    assert "kappa" not in unchanged["validation"]
    reference["reference_role"] = "secondary"
    assert qualified_edge(edge, native, reference, method=ASLS) == unchanged


def test_campaign_records_conditioning_in_the_projected_cell():
    native, reference = operands(1e-9, weights=False)
    reference["output"]["final_weights"] = [[0.02] * 5]
    for arm, name in [(native, "native"), (reference, "pybaselines.Baseline.asls")]:
        arm.update(
            id=arm["role"],
            mode="cli",
            implementation=name,
            language="Python",
            elapsed_ms=1.0,
            timing_scope="Transform",
        )
    scope = project_scope(
        {
            "method": ASLS,
            "scenario": "test-asls",
            "fixture_sha256": "test-digest",
            "revision": "test-revision",
            "host": {},
            "gaps": [],
            "runs": {"cli": [native, reference]},
            "comparisons": [
                {
                    "left": "native",
                    "right": "reference",
                    "mode": "cli",
                    "status": "fail",
                }
            ],
        },
        validate_outputs=True,
    )
    [edge] = scope["comparisons"]
    assert edge["status"] == "pass"
    assert edge["validation"]["qualifier"] == QUALIFIER
    assert edge["validation"]["kappa_source"] == "reference_final_weights"
    assert all(
        "conditioning_inputs" not in run and "output" not in run
        for run in scope["runs"]
    )
