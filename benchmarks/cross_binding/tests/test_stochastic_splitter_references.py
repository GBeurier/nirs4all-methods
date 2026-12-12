# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import json

import numpy as np
import pytest
from n4m.roles._base import method_class

from benchmarks.cross_binding.qualify_draws_published import SkipCell, numeric_check
from benchmarks.cross_binding.stochastic_diagnostic_references import run_draw_reference
from benchmarks.cross_binding.stochastic_splitter_references import kbins_stratified


def check_split(method, params, x, y, reference):
    [(train, test)] = method_class(f"splitters.{method}")(**params).split(
        x, y, draws=reference["records"]
    )
    checks = {
        key: numeric_check(reference["result"][key], actual)
        for key, actual in (("train", train), ("test", test))
    }
    print(
        json.dumps(
            {"method": method, "version": reference["version"], "checks": checks}
        )
    )
    assert all(check["within_tolerance"] for check in checks.values()), checks


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
@pytest.mark.parametrize("n", [47, 60])
def test_sklearn_kbins_draws(strategy, n):
    pytest.importorskip("sklearn")
    y = np.linspace(0.0, 1.0, n).reshape(-1, 1)
    params = {"n_bins": 4, "strategy": strategy, "test_size": 0.3}
    reference = kbins_stratified(y, **params, seed=13)
    check_split("kbins_stratified", params, y, y, reference)


@pytest.mark.parametrize(("n", "ratio"), [(30, 3), (49, 4)])
def test_r_twinning_draws(n, ratio):
    x = np.random.default_rng(42).normal(size=(n, 6))
    try:
        reference = run_draw_reference(
            "twinning.R", {"x": x.ravel().tolist(), "n": n, "ratio": ratio, "seed": 71}
        )
    except SkipCell as exc:
        pytest.skip(str(exc))
    check_split("split_splitter", {"test_size": 1 / ratio}, x, None, reference)
