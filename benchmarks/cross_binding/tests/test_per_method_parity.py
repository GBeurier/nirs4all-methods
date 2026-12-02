"""Regression cases for required comparisons in the public parity command."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding.check_reference_inventory import validate
from benchmarks.cross_binding.qualify_predict import SCENARIOS, encode_array, generate
from parity.scripts import per_method_parity as cli

REPO = Path(__file__).resolve().parents[3]
ARGS = ["pls", "--sizes", "40x8", "--reference", "ref_python_scikit_learn"]


@pytest.mark.parametrize(("actual", "expected", "code", "status"), [
    (np.ones((10, 1)), np.ones(10), 0, "PASS"),
    (np.ones((2, 5)), np.ones((5, 2)), 1, "INVALID_OUTPUT"),
    (np.ones((1, 10)), np.ones(10), 1, "INVALID_OUTPUT"),
    (np.ones(10), np.full(10, np.nan), 1, "INVALID_OUTPUT"),
    (np.ones(10), np.ones(10) + 1e-4, 1, "DIVERGENCE"),
])
def test_command_verdict(monkeypatch, capsys, actual, expected, code, status):
    monkeypatch.setattr(cli, "call_pls4all", lambda *args: (actual, True))

    def oracle(factory, x, y, x_output, params, extras):
        assert len(x) == len(y) == 40
        assert x_output.shape == (10, 8)
        return expected

    monkeypatch.setattr(cli, "call_reference", oracle)
    assert cli.main(ARGS) == code
    assert status in capsys.readouterr().out


def test_selected_oracle_exception_is_failed_cell(monkeypatch, capsys):
    monkeypatch.setattr(cli, "call_pls4all", lambda *args: (np.ones(10), True))

    def oracle(*_):
        raise RuntimeError("controlled failure")

    monkeypatch.setattr(cli, "call_reference", oracle)
    assert cli.main(ARGS) == 1
    assert "ORACLE_ERROR: RuntimeError: controlled failure" in capsys.readouterr().out


def test_registry_data_is_byte_stable_and_fit_ids_disjoint():
    for scenario in SCENARIOS:
        first = generate(scenario)
        second = generate(scenario)
        assert encode_array(first["x_train"]) == encode_array(second["x_train"])
        assert encode_array(first["y_eval"]) == encode_array(second["y_eval"])
        assert not set(first["train_ids"]) & set(first["evaluation_ids"])


def test_required_inventory_fails_without_all_cells():
    errors = validate([])
    assert len(errors) == 14
    assert all(error.startswith("missing cell") for error in errors)


def test_live_pls_contributor_command():
    if not os.environ.get("PLS4ALL_LIB_PATH"):
        pytest.skip("set PLS4ALL_LIB_PATH to exercise the installed native library")
    result = subprocess.run(
        [sys.executable, str(REPO / "parity/scripts/per_method_parity.py"), *ARGS],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "scope=held-out shape=(10, 1)" in result.stdout


@pytest.mark.parametrize(("fit_name", "params"), [
    ("bagging_pls_fit", {}),
    ("random_subspace_pls_fit", {"features_per_subspace": 5}),
])
def test_ensemble_retains_independent_affine_holdout(fit_name, params):
    """For rank-one spectra every nonempty feature subset determines the target."""
    if not os.environ.get("PLS4ALL_LIB_PATH"):
        pytest.skip("set PLS4ALL_LIB_PATH to exercise the installed native library")
    import pls4all

    rng = np.random.default_rng(20261202)
    latent = rng.uniform(-5, 5, (112, 1))
    spectra = latent @ np.linspace(0.5, 2.0, 12)[None, :]
    target = 3.0 - 4.0 * latent
    fit = getattr(pls4all, fit_name)
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        cfg.n_components = 1
        cfg.solver = pls4all.Solver.SIMPLS
        cfg.center_x = cfg.center_y = True
        cfg.scale_x = cfg.scale_y = False
        for seed in (2, 19, 53):
            with fit(ctx, cfg, spectra[:80], target[:80], n_estimators=7, seed=seed, **params) as result:
                predicted = ((spectra[80:] - result.matrix("x_mean"))
                             @ result.matrix("coefficients") + result.matrix("y_mean"))
            np.testing.assert_allclose(predicted, target[80:], rtol=1e-12, atol=1e-12)
