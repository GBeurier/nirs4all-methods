# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import json

import pytest

from benchmarks.cross_binding import sdk_diagnostic_supplements as supplements
from benchmarks.cross_binding.model_references.common import compare


@pytest.mark.parametrize("scenario", ["three-feature-exact_shap", "nonlinear-exact_shap"])
def test_stock_exact_explainer(scenario):
    shap = pytest.importorskip("shap")
    profile = supplements.profiles()[supplements.SHAP, scenario]
    assert shap.__version__ == profile.reference_versions["shap"]
    expected = supplements.shap_outputs(profile, profile.inputs, True)
    actual = supplements.shap_outputs(profile, profile.inputs, False)
    assert expected.keys() == actual.keys() == {"attributions", "expected", "predictions"}
    checks = {name: compare(expected[name], actual[name]) for name in expected}
    print(json.dumps({"scenario": scenario, "checks": checks}))
    assert all(check["within_budget"] for check in checks.values()), checks


def test_sampled_shap_has_no_exact_explainer_reference():
    profile = supplements.profiles()[supplements.SHAP, "nonlinear-sampled-permutation"]
    with pytest.raises(ValueError, match="requires exact_shap"):
        supplements.shap_outputs(profile, profile.inputs, True)
