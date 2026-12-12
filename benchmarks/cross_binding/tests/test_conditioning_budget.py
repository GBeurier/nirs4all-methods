# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Numerical budgets and verdicts for declared Whittaker comparisons."""

import numpy as np
import pytest

from benchmarks.cross_binding.conditioning_budget import (
    EXACT_CHANNEL_LIMIT,
    QUALIFIER,
    UNIT_ROUNDOFF,
    whittaker_condition,
)
from benchmarks.cross_binding.qualification_validation import qualified_edge
from benchmarks.cross_binding.report_anchored_campaign import project_scope

ASLS = "preprocessing.baselines.asls"
AIRPLS = "preprocessing.baselines.airpls"
ARPLS = "preprocessing.baselines.arpls"
IASLS = "preprocessing.baselines.iasls"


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
    assert check["weights_source"] == "final"
    assert check["achievable_accuracy"] == check["kappa"] * UNIT_ROUNDOFF
    assert check["tol_cond"] == 4 * check["achievable_accuracy"] * 2
    assert check["within_budget"] is (delta == 1e-12)


def test_large_system_uses_bound(monkeypatch):
    def unexpected(*_args, **_kwargs):
        pytest.fail("A large system should use the analytic bound")

    monkeypatch.setattr(np.linalg, "cond", unexpected)
    native, reference = operands(1e-9, channels=EXACT_CHANNEL_LIMIT + 1)
    check = qualified_edge({"status": "fail"}, native, reference, method=ASLS)[
        "validation"
    ]
    assert check["kappa_method"] == "bound"
    assert check["weights_source"] == "final"
    assert check["kappa"] == pytest.approx((0.02 + 50_000 * 16) / 0.02)


@pytest.mark.parametrize(("method", "floor"), [(ASLS, 0.02), (IASLS, 0.02**2)])
def test_missing_weights_use_the_parameter_floor(method, floor):
    edge = qualified_edge(
        {"status": "fail"}, *operands(1e-9, weights=False), method=method
    )
    check = edge["validation"]
    assert check["kappa_method"] == "bound"
    assert check["weights_source"] == "parameter-floor"
    assert check["kappa"] == pytest.approx((1 + 50_000 * 16) / floor)


def test_zero_weight_bound_cannot_pass_and_warning_takes_precedence():
    native, reference = operands(1e-9, weights=False)
    edge = qualified_edge({"status": "pass"}, native, reference, method=ARPLS)
    assert edge["status"] == "fail"
    assert edge["validation"]["kappa"] is None
    assert edge["validation"]["tol_cond"] is None

    native, reference = operands(1e-9)
    edge = qualified_edge(
        {"status": "warning", "reason": "Path flip"}, native, reference, method=AIRPLS
    )
    assert edge["status"] == "warning"
    assert edge["reason"] == "Path flip"
    assert edge["validation"]["max_abs_diff"] < edge["validation"]["tol_cond"]
    assert edge["validation"]["qualifier"] is None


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
    assert all(
        "conditioning_inputs" not in run and "output" not in run
        for run in scope["runs"]
    )
