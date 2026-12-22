# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""New rows are scaled with the statistics of the training rows."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from n4m.transform.scaling import Normalize, SimpleScale


@pytest.fixture
def rows():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 24)) * np.linspace(0.2, 3.0, 24) + 1.5
    return X[:30], X[30:]


@pytest.mark.parametrize("operator, low, high", [
    (SimpleScale(), 0.0, 1.0), (Normalize(0.0, 1.0), 0.0, 1.0),
    (Normalize(-1.0, 2.0), -1.0, 2.0)])
def test_new_rows_use_the_training_minimum_and_maximum(rows, operator, low, high) -> None:
    train, new = rows
    smallest, largest = train.min(axis=0), train.max(axis=0)
    expected = low + (new - smallest) / (largest - smallest) * (high - low)
    operator.fit(train)
    np.testing.assert_allclose(operator.transform(new), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(operator.transform(new[:1]), expected[:1], rtol=1e-12, atol=1e-12)
    restored = pickle.loads(pickle.dumps(operator))
    np.testing.assert_array_equal(restored.transform(new), operator.transform(new))


def test_default_normalize_uses_the_training_norm(rows) -> None:
    train, new = rows
    expected = new / np.linalg.norm(train, axis=0)
    np.testing.assert_allclose(Normalize().fit(train).transform(new), expected, rtol=1e-12)


@pytest.mark.parametrize("operator", [SimpleScale(), Normalize(0.0, 1.0)])
def test_transform_without_fit_scales_the_given_rows(rows, operator) -> None:
    scaled = operator.transform(rows[1])
    np.testing.assert_allclose(scaled.min(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled.max(axis=0), 1.0, atol=1e-12)
