# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The animal model of LMMsolver when some animals have no record."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import breeding_references as breeding

SCRIPT = Path(__file__).resolve().parents[3] / "parity/genomic/lmmsolver.R"


@pytest.mark.parametrize("seed", breeding.SEEDS)
def test_animals_without_records(seed: int) -> None:
    from n4m.roles import MixedModel

    rscript = os.getenv("N4M_RSCRIPT", "Rscript")
    if not shutil.which(rscript):
        pytest.skip("requires the genomic R reference environment")
    params, inputs, _ = breeding.design("r-sommer-animal", seed)
    request = breeding.encode({"inputs": inputs})
    reply = subprocess.check_output(
        [rscript, "--vanilla", SCRIPT], input=request, text=True, timeout=60
    )
    fits = json.loads(reply)

    def variances(ids: list[str], entries: np.ndarray) -> np.ndarray:
        known = {**inputs, "precisions": {"A": (ids, entries)}}
        animal, pen, error = (
            MixedModel(**params).fit(**known).fit_result_["variance"].ravel()
        )
        return np.array([pen, animal, error])

    ids, entries = inputs["precisions"]["A"]
    whole = variances(ids, entries)
    recorded = [k for k, name in enumerate(ids) if name in set(inputs["data"]["animal"])]
    assert len(recorded) < len(ids)
    place = {k: i for i, k in enumerate(recorded)}
    cut = np.array([(place[i], place[j], v) for i, j, v in entries if i in place and j in place])
    conditional = variances([ids[k] for k in recorded], cut)

    # With the relationship of the recorded animals the packages agree.
    np.testing.assert_allclose(fits["recorded"], whole, atol=1e-4)
    # With the whole inverse LMMsolver fits its block of recorded animals.
    np.testing.assert_allclose(fits["whole"], conditional, atol=1e-4)
    print(seed, whole, conditional)
    assert np.max(np.abs(whole - conditional)) > 1e-2
