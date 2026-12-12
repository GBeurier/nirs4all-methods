# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import importlib.metadata
import json

import numpy as np
import pytest
from n4m.roles._base import method_class

from benchmarks.cross_binding.augmentation_spline_reference import spline_smoothing
from benchmarks.cross_binding.qualify_draws_published import band_data, numeric_check
from benchmarks.cross_binding.stochastic_augmentation_references import (
    UCHIDA_REV,
    ZHANG_REV,
    authors_mixup,
    keras_mixup,
    uchida_scaling,
)


def check(method, native, expected, version):
    checks = {
        name: numeric_check(value, native[name]) for name, value in expected.items()
    }
    print(json.dumps({"method": method, "version": version, "checks": checks}))
    assert all(value["within_tolerance"] for value in checks.values()), checks


@pytest.mark.parametrize(("shape", "alpha"), [((13, 30), 0.3), ((28, 12), 0.8)])
@pytest.mark.parametrize("per_batch", [False, True])
def test_mixup_published_draws(shape, alpha, per_batch):
    if per_batch:
        pytest.importorskip("torch")
        reference = authors_mixup
        version = ZHANG_REV
    else:
        pytest.importorskip("keras")
        reference = keras_mixup
        version = importlib.metadata.version("keras")
    x, y = band_data(40, *shape)
    y = np.column_stack((y, x[:, 2]))
    expected, records = reference(x, y, alpha, 19)
    native = method_class("augmentation.mixup.mixup")(
        alpha=alpha, per_batch=per_batch, return_lineage=True
    ).run(x, y, draws=records)
    check(f"Mixup per_batch={per_batch}", native, expected, version)


@pytest.mark.parametrize("sigma", [0.01, 0.4])
def test_multiplicative_noise_published_draws(sigma):
    x, _ = band_data(52, 13, 30)
    expected, records = uchida_scaling(x, sigma, 73)
    method = "augmentation.noise.multiplicative_noise"
    native = method_class(method)(sigma_gain=sigma).augment(x, draws=records)
    check(method, {"X": native}, {"X": expected}, UCHIDA_REV)


@pytest.mark.parametrize("n_features", [4, 33, 75])
def test_scipy_spline_smoothing(n_features):
    scipy = pytest.importorskip("scipy")
    x, _ = band_data(62, 10, n_features)
    method = "augmentation.splines.spline_smoothing"
    native = method_class(method)().augment(x)
    check(method, {"X": native}, {"X": spline_smoothing(x)}, scipy.__version__)
