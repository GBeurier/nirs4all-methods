# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Closed-form checks for selectors without a verified published selector."""

import numpy as np
import pytest
from n4m import roles


def test_st_select_unshrunk_orthogonal_single_component():
    x = np.tile([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], (6, 1))
    y = 2.0 + 3.0 * x[:, 0]
    fit = roles.ST(n_components=1, shrink=[0.0], n_segments=3, seed=2).fit(x, y)
    np.testing.assert_array_equal(fit.selected_indices_, [0])
    np.testing.assert_allclose(
        fit.fit_result_["coefficients"].ravel(), [3.0, 0.0], atol=1e-12
    )


@pytest.mark.parametrize("normalize", [False, True])
def test_wvc_top_k_single_component(normalize):
    x = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    y = 3.0 * x[:, 0] - 4.0 * x[:, 1]
    fit = roles.WVC(top_k=1, n_components=1, normalize=normalize).fit(x, y)
    score = np.array([0.75, 1.0]) if normalize else np.sqrt(2) * np.array([0.6, 0.8])
    np.testing.assert_allclose(
        fit.fit_result_["final_scores"].ravel(), score, atol=1e-12
    )
    np.testing.assert_array_equal(fit.selected_indices_, [1])
