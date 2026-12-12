# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The deterministic campaign scenarios the published-reference adapters are measured on."""

from __future__ import annotations

import numpy as np

SCENARIO_IDS = ("pls-normal-tall-v1", "pls-reflectance-wide-v1", "pcr-heavy-square-v1")


def scenario_data(scenario_id: str) -> tuple[np.ndarray, np.ndarray]:
    """The calibration rows and held-out rows of a campaign scenario in binary64."""
    from benchmarks.cross_binding.qualification_scenarios import (
        ANCHOR_SCENARIOS,
        generate,
    )

    scenario = next(item for item in ANCHOR_SCENARIOS if item.id == scenario_id)
    data = generate(scenario)
    return np.asarray(data["x_train"], dtype=np.float64), np.asarray(
        data["x_eval"], dtype=np.float64
    )
