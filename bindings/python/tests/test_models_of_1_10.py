# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""A model saved by nirs4all-methods 1.10.0 keeps its numbers.

``data/models_1_10_0.json`` holds models that the published 1.10.0 wheels
fitted with their default parameters, and the values that they predicted.
Defaults changed since then. They apply to new models only.
"""

from __future__ import annotations

import base64
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone

STORED = json.loads((Path(__file__).parent / "data" / "models_1_10_0.json").read_text(encoding="utf-8"))
X, Y, HELD = (np.array(STORED[key]) for key in ("X", "y", "held"))


def _values(name: str, model) -> np.ndarray:
    rows = X if "Weighted" in name or "Recursive" in name else HELD
    return np.ravel(model.decision_function(rows) if "DA" in name else model.predict(rows))


@pytest.mark.parametrize("name", sorted(STORED["cases"]))
def test_saved_model_predicts_and_refits_to_the_same_values(name: str) -> None:
    case = STORED["cases"][name]
    model = pickle.loads(base64.b64decode(case["pickle"]))
    np.testing.assert_allclose(_values(name, model), case["values"], rtol=0, atol=1e-12)

    fit = {"sample_weight": np.linspace(1, 2, 24)} if "Weighted" in name else {}
    again = clone(model).fit(X, (Y > 0).astype(int) if "DA" in name else Y, **fit)
    np.testing.assert_allclose(_values(name, again), case["values"], rtol=0, atol=1e-10)


def test_native_state_without_a_scaling_flag_was_fitted_with_scaling() -> None:
    """1.10.0 scaled in the native role and not in the wrapper of the same method."""
    from n4m.roles import NativeEstimator

    old = pickle.loads(base64.b64decode(STORED["cases"]["n4m.roles.SparseSIMPLS"]["pickle"]))
    read = NativeEstimator.from_n4me(old.to_n4me())
    assert (read.scale_x, read.scale_y) == (True, True)
