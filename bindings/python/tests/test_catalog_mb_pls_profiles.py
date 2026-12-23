# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Exercise the distinct standardized MB-PLS generic role."""

import numpy as np
import pytest
from n4m import N4MError, roles

from benchmarks.cross_binding.mb_pls_binding_routes import block_sizes, method_id
from benchmarks.cross_binding.model_references.common import ATOL, RTOL, SkipCell
from benchmarks.cross_binding.model_references.multiblock import block_data, r_multiblock
from benchmarks.cross_binding.qualify_mb_pls_r import paired_data, scenarios

_CASES = [
    (case, blocks)
    for case, blocks in scenarios()
    if case.method == "mb_pls_standardized_simpls" and case.targets == 1
]


@pytest.mark.parametrize("case,n_blocks", _CASES, ids=[case.id for case, _ in _CASES])
def test_standardized_mb_pls_matches_mbanalysis_pls1(case, n_blocks):
    inputs = paired_data(case)
    train, target, evaluate = (
        inputs[name] for name in ("x_train", "y_train", "x_eval")
    )
    blocks = block_sizes(train.shape[1], n_blocks)
    try:
        stock = r_multiblock(
            train,
            target,
            evaluate,
            kind="mbanalysis",
            ncomp=case.components,
            blocks=blocks,
            standardized=True,
        )
    except SkipCell as error:
        pytest.skip(str(error))
    assert stock["versions"]["MBAnalysis"] == "2.1.1"
    fitted = roles.method_class(method_id(case))(n_components=case.components).fit(
        train,
        target,
        blocks=blocks,
    )
    actual = fitted.predict(evaluate)
    assert actual.shape == inputs["y_eval"].shape
    np.testing.assert_allclose(
        actual, stock["outputs"]["predictions"], atol=ATOL, rtol=RTOL
    )


@pytest.mark.parametrize("components", [2, 3])
@pytest.mark.parametrize("cls", [roles.MBPLS, roles.MBPLSStandardizedSIMPLS])
def test_scaled_responses_match_mbanalysis(cls, components):
    sizes = [5, 8, 11]
    x, y, z = block_data(42, 2, sizes=sizes)
    y = y * [1.0, 100.0]
    standardized = cls is roles.MBPLSStandardizedSIMPLS
    predictions = {}
    for scale_y in (False, True):
        try:
            stock = r_multiblock(
                x, y, z, kind="mbanalysis", ncomp=components, blocks=sizes,
                standardized=standardized, scale_y=scale_y,
            )
        except SkipCell as error:
            pytest.skip(str(error))
        assert stock["versions"]["MBAnalysis"] == "2.1.1"
        model = cls(n_components=components, scale_y=scale_y, preset="mbanalysis_2_1_1")
        predictions[scale_y] = model.fit(x, y, blocks=sizes).predict(z)
        np.testing.assert_allclose(
            predictions[scale_y], stock["outputs"]["predictions"], atol=ATOL, rtol=RTOL
        )
    # The option has an effect on these data.
    assert np.abs((predictions[True] - predictions[False]) / y.std(axis=0)).max() > 1e-3


def test_mb_pls_reports_one_based_index_of_constant_block():
    train = np.arange(24.0).reshape(6, 4)
    train[:, 2:] = 1.0
    model = roles.method_class("models.multiblock.mb_pls")(
        n_components=1, block_weighting="sum_squares"
    )
    with pytest.raises(N4MError, match="MB-PLS block 2 has undefined scaling"):
        model.fit(train, train[:, 0], blocks=[2, 2])


@pytest.mark.parametrize("case,n_blocks", list(scenarios()), ids=lambda s: getattr(s, "id", None))
def test_mbanalysis_preset_and_default(case, n_blocks):
    from benchmarks.cross_binding.qualify_mb_pls_r import (
        NATIVE, PRESET, get_method, profile_comparison,
    )

    data = paired_data(case)
    x, y, z = (data[key] for key in ("x_train", "y_train", "x_eval"))
    widths = block_sizes(x.shape[1], n_blocks)
    method = get_method(case.method)
    stock = method.r_reference(n_components=case.components, n_blocks=n_blocks)
    stock.fit(x, y)
    cls = roles.method_class(method_id(case))

    def predict(**options):
        return cls(n_components=case.components, **options).fit(x, y, blocks=widths).predict(z)

    outputs = {"R": stock.predict(z), NATIVE: predict(), PRESET: predict(preset=PRESET)}
    assert method.rmse_rel_tol == 1e-10

    def verdict(left, right="R"):
        return profile_comparison(case, widths, left, right, outputs, 1e-10, "R")["status"]

    assert verdict(PRESET) == "pass"
    variant = (case.method == "mb_pls" and n_blocks > 1) or (
        case.targets > 1 and case.components > 1
    )
    assert verdict(NATIVE) == ("reference_variant" if variant else "pass")
    outputs[PRESET] += 1
    assert verdict(PRESET) == "divergence"
    assert verdict(PRESET, NATIVE) == "divergence"


@pytest.mark.parametrize("cls", [roles.MBPLS, roles.MBPLSStandardizedSIMPLS])
def test_mbanalysis_preset_survives_reload(cls):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(28, 9))
    y = rng.normal(size=(28, 2))
    model = cls(n_components=2, preset="mbanalysis_2_1_1").fit(x[:20], y[:20], blocks=[3, 6])
    restored = cls.from_n4me(model.to_n4me())
    assert restored.preset == "mbanalysis_2_1_1"
    np.testing.assert_array_equal(restored.predict(x[20:]), model.predict(x[20:]))
