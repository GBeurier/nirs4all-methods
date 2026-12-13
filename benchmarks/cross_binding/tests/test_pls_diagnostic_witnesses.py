# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import numpy as np
from n4m.roles import PLSDiagnostics, PLSMonitoring

X = np.array([[-2.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [2.0, 1.0]])
TARGET = np.array([[0.0, 2.0], [5.0, 0.0]])
OPTIONS = {
    "n_components": 1,
    "center_x": True,
    "center_y": True,
    "scale_x": False,
    "scale_y": False,
}


def test_pls_dmodx_rank_one():
    result = PLSDiagnostics(**OPTIONS).run(X, X[:, 0], X_target=TARGET)
    np.testing.assert_allclose(result["t2"].ravel(), [0.0, 7.5], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(result["q"].ravel(), [4.0, 0.0], atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(
        result["dmodx"].ravel(), [np.sqrt(2.0), 0.0], atol=1e-12, rtol=1e-10
    )


def test_empirical_pls_monitoring_limits_and_alarms():
    result = PLSMonitoring(**OPTIONS, limit_type="empirical", alpha=0.25).run(
        X, X[:, 0], X_target=TARGET
    )
    np.testing.assert_allclose(result["t2_threshold"], 1.2, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(result["q_threshold"], 1.0, atol=1e-12, rtol=1e-10)
    np.testing.assert_array_equal(result["t2_alarms"].ravel(), [0, 1])
    np.testing.assert_array_equal(result["q_alarms"].ravel(), [1, 0])
    np.testing.assert_array_equal(result["any_alarms"].ravel(), [1, 1])
