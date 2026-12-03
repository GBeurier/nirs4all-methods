# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Exercise the distinct standardized MB-PLS generic role."""

import pytest
from n4m import roles

from benchmarks.cross_binding.mb_pls_binding_routes import block_sizes, method_id
from benchmarks.cross_binding.qualify_mb_pls_r import paired_data, scenarios
from benchmarks.parity_timing._comparator import reference_parity
from benchmarks.parity_timing.registry import R_PACKAGE_VERSIONS, get_method

_STANDARDIZED = "mb_pls_standardized_simpls"


@pytest.mark.parametrize(
    "case,n_blocks", [(case, blocks) for case, blocks in scenarios() if case.method == _STANDARDIZED],
    ids=[case.id for case, _ in scenarios() if case.method == _STANDARDIZED],
)
def test_standardized_mb_pls_matches_multiblock(case, n_blocks):
    if R_PACKAGE_VERSIONS.get("multiblock") != "0.8.10" or R_PACKAGE_VERSIONS.get("base") != "4.3.3":
        pytest.skip("This profile requires R 4.3.3 and multiblock 0.8.10")
    inputs = paired_data(case)
    train, target, evaluate = (inputs[name] for name in ("x_train", "y_train", "x_eval"))
    parameters = {"n_components": case.components, "n_blocks": n_blocks, "standardized": True}
    spec = get_method(case.method)
    reference = spec.r_reference(**parameters)
    reference.fit(train, target)
    expected = reference.predict(evaluate)
    fitted = roles.method_class(method_id(case))(n_components=case.components).fit(
        train, target, blocks=block_sizes(train.shape[1], n_blocks),
    )
    actual = fitted.predict(evaluate)
    assert actual.shape == inputs["y_eval"].shape
    result = reference_parity(actual, expected, spec.rmse_rel_tol)
    assert result.ok, result
