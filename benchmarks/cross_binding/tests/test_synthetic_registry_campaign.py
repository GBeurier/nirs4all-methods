"""Ensure matrix shape and unit controls feed the same data to each driver."""

from itertools import product

import numpy as np

from benchmarks.cross_binding.synthetic_registry_campaign import (
    CASES,
    DISTRIBUTIONS,
    SHAPES,
    stage_inputs,
)


def test_factorial_and_unit_stresses_use_declared_input_shapes(tmp_path):
    base = {(case.shape, case.distribution) for case in CASES if case.units == "base"}
    assert base == set(product(SHAPES, DISTRIBUTIONS))
    for case in CASES:
        case_dir = tmp_path / case.name
        stage_inputs(case, case_dir, seed=13, runs=2)
        rows, features = SHAPES[case.shape]
        matrix = np.loadtxt(
            case_dir / f"data_{rows}x{features}_seed13.csv", delimiter=",", skiprows=1
        )
        assert matrix.shape == (rows, features + 1)
        assert np.isfinite(matrix).all()
        alternate = np.loadtxt(
            case_dir / f"data_{rows}x{features}_seed14.csv", delimiter=",", skiprows=1
        )
        assert not np.array_equal(matrix, alternate)

    normal = np.loadtxt(
        tmp_path / "tall-normal" / "data_96x24_seed13.csv", delimiter=",", skiprows=1
    )
    for case in CASES:
        if case.units == "base":
            continue
        changed = np.loadtxt(
            tmp_path / case.name / "data_96x24_seed13.csv", delimiter=",", skiprows=1
        )
        np.testing.assert_array_equal(changed[:, -1], normal[:, -1])
        np.testing.assert_array_equal(
            changed[:, :-1], normal[:, :-1] * case.scale + case.offset
        )
