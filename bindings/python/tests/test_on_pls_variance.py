# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Check OnPLS component selection through its public diagnostics."""

import numpy as np
import pls4all
import pytest
from n4m.roles import OnPLS
from pls4all.sklearn import on_pls


def test_on_pls_drops_weak_joint_tail_and_preserves_leading_reconstruction():
    strong = np.array([1.0, 1.0, -1.0, -1.0])
    weak = np.array([1.0, -1.0, 1.0, -1.0])
    blocks = np.column_stack((strong, 0.06 * weak, 2.0 * strong, 0.04 * weak))

    fit = on_pls(blocks, n_blocks=2, n_joint=2, n_unique_per_block=[0, 0])
    model = OnPLS(n_joint=2, n_unique_per_block=[0, 0]).fit(blocks, blocks=[2, 2])
    fit_result = model.fit_result_
    assert fit_result is not None
    transformed = model.transform(blocks)
    restored = OnPLS.from_n4me(model.to_n4me())
    assert restored.fit_result_ is None
    np.testing.assert_array_equal(restored.transform(blocks), transformed)

    for block, amplitude in enumerate((1.0, 2.0)):
        scores = fit[f"joint_scores_{block}"]
        assert scores.shape == (strong.size, 2)
        np.testing.assert_array_equal(scores[:, 1], 0.0)
        np.testing.assert_array_equal(fit_result[f"joint_scores_{block}"], scores)
        np.testing.assert_array_equal(
            fit_result[f"block_reconstruction_{block}"], fit[f"block_reconstruction_{block}"]
        )
        np.testing.assert_allclose(
            fit[f"block_reconstruction_{block}"],
            np.column_stack((amplitude * strong, np.zeros_like(strong))),
            atol=1e-12,
        )


def test_on_pls_drops_weak_unique_component():
    strong = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    weak = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    independent = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    blocks = np.column_stack((strong, 0.06 * weak, strong + 0.02 * weak, 0.05 * independent))

    fit = on_pls(blocks, n_blocks=2, n_joint=1, n_unique_per_block=[1, 1])
    without_unique = on_pls(blocks, n_blocks=2, n_joint=1, n_unique_per_block=[0, 0])

    np.testing.assert_array_equal(fit["unique_loadings_0"], np.zeros((2, 1)))
    np.testing.assert_array_equal(
        fit["block_reconstruction_0"], without_unique["block_reconstruction_0"]
    )


@pytest.mark.parametrize("empty", [0, 1])
def test_on_pls_refuses_a_block_without_columns(empty):
    blocks = [np.eye(6)[:, :3], np.eye(6)[:, 2:4]]
    blocks[empty] = np.empty((6, 0))
    with pytest.raises(pls4all.Pls4allError, match="at least one column"):
        pls4all.on_pls_fit(
            pls4all.Context(), pls4all.Config(), blocks, n_joint=1, n_unique_per_block=[1, 1]
        )
