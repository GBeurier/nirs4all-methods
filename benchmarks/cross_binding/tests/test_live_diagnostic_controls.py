"""Cross-check live diagnostic attribution and the independent variance control."""

import json

import numpy as np
import pytest

from benchmarks.cross_binding import diagnostics_live_evidence as live
from catalog.scripts.report_profile_execution import PREFLIGHT_LEAVES


def test_preflight_leaves_only_receive_their_own_abi_measurements():
    import yaml

    for entry, leaf in PREFLIGHT_LEAVES.items():
        spec = yaml.safe_load((live.REPO / f"catalog/methods/{leaf}.yaml").read_bytes())
        _, operation, profile, _, symbols, _ = live.declaration(entry)
        assert set(symbols) <= set(spec["abi_symbols"])
        assert any(
            p["id"] == profile and p["operation"] == operation
            for p in spec["parity"]["profiles"]
            if p["kind"] == "independent_reference"
        )


def test_lme4_warning_requires_strict_agreement_with_both_precision_controls():
    import mpmath as mp

    from benchmarks.campaign.optimizer_precision import mixed

    case = json.loads(
        (live.REPO / "parity/fixtures/mixed_effects_reference_v1.json").read_bytes()
    )["cases"][0]
    inputs = {
        "X": np.array(case["X"]),
        "Y": np.array(case["y"]),
        "group_matrix": np.array(case["groups"]),
    }
    stock = {k: np.array(v) for k, v in case["expected"].items() if k != "versions"}
    op = {
        "response": {"y": inputs["Y"]},
        "group_columns": [{"values": g} for g in inputs["group_matrix"].T],
        "reml": case["reml"],
    }
    with mp.workdps(80):
        actual = mixed(inputs["X"], op, (stock, stock))
    edges = [{"field": "variances", "status": "warning"}]
    params = {"reml": case["reml"]}
    result = live.optimum_control(inputs, params, actual, stock, edges)
    assert result["stock_status"] == "warning"
    assert result["max_absolute_errors"]["variances"]["native"] == 0
    actual["variances"][0] += 1e-8
    with pytest.raises(ValueError, match="score-root control"):
        live.optimum_control(inputs, params, actual, stock, edges)
    assert (
        live.optimum_control(
            inputs, params, actual, stock, edges + [{"status": "divergence"}]
        )
        is None
    )
