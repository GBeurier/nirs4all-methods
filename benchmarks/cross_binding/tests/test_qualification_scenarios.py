"""Crossed coverage and paired input-unit controls for the release design."""
from itertools import product

import numpy as np

from benchmarks.cross_binding.qualification_scenarios import DISTRIBUTIONS, SCENARIOS, SEEDS, SHAPES, generate


def test_crossed_shapes_and_distributions():
    cells = {s.id: s for s in SCENARIOS}
    assert len(cells) == len(SCENARIOS)
    for method, shape, distribution, seed in product(("pls", "pcr"), SHAPES, DISTRIBUTIONS, SEEDS):
        case = cells[f"{method}-{shape}-{distribution}-seed{seed}-v1"]
        assert (case.train_rows, case.features) == SHAPES[shape]
        data = generate(case)
        assert not np.intersect1d(data["train_ids"], data["evaluation_ids"]).size
        assert data["x_train"].shape == SHAPES[shape]
        assert data["x_eval"].shape[0] == data["y_eval"].shape[0]
        assert np.isfinite(data["y_train"]).all()


def test_input_unit_pairs_preserve_heldout_targets():
    cells = {s.id: s for s in SCENARIOS}
    for method, seed in product(("pls", "pcr"), SEEDS):
        base = generate(cells[f"{method}-tall-normal-seed{seed}-v1"])
        for units in ("small", "large", "offset"):
            case = cells[f"{method}-tall-normal-{units}-seed{seed}-v1"]
            converted = generate(case)
            for x in ("x_eval", "x_train"):
                np.testing.assert_array_equal(converted[x], base[x] * case.input_scale + case.input_offset)
            for y in ("y_eval", "y_train"):
                np.testing.assert_array_equal(converted[y], base[y])
