# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify the domain refusal for a strictly separated PLS-Cox fit."""

import numpy as np
import pytest
from n4m import N4MError, roles
from pls4all import Config, Context, Pls4allError, pls_cox_fit


def test_pls_cox_refuses_a_predictor_that_perfectly_orders_risk_sets():
    times = np.arange(1.0, 17.0)
    events = np.ones(times.size, dtype=np.int32)
    train = -times[:, None]

    with pytest.raises(N4MError, match="risk sets are strictly separated"):
        roles.PLSCox(n_components=1).fit(train, np.column_stack((times, events)))
    with Context() as ctx, Config() as cfg:
        cfg.n_components = 1
        with pytest.raises(Pls4allError, match="risk sets are strictly separated"):
            pls_cox_fit(ctx, cfg, train, times, events)
