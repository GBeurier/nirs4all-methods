"""The fANOVA reference is the authors' stock package, run unmodified, with the NumPy integration kept as a control only."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import diagnostics_live_evidence as evidence
from benchmarks.cross_binding import stock_fanova

REPO = Path(__file__).resolve().parents[3]
needs_stock = pytest.mark.skipif(
    not os.environ.get(stock_fanova.ENVIRONMENT),
    reason=f"requires the stock fANOVA target built from parity/environments/fanova-references.lock ({stock_fanova.ENVIRONMENT})",
)


def cases():
    return list(evidence.fanova_control_cases())


def test_the_declared_reference_is_the_stock_package_and_the_numpy_integration_a_control():
    _method, operation, profile, reference, symbols, labels = evidence.declaration("fanova")
    assert profile == "stock_fanova_forest_v1" and reference == stock_fanova.LABEL
    assert evidence.versions("fanova") == {"numpy": evidence.REFERENCE_VERSIONS["numpy"], **stock_fanova.PINS}
    assert "n4m_fanova_fit_v1" in symbols and len(labels) == 4
    catalog = (REPO / "catalog/methods/model_selection.fanova.yaml").read_text()
    assert f'id: "{profile}"\n      operation: "{operation}"\n      kind: "independent_reference"' in catalog
    assert 'id: "uniform_factorial_integration_v1"\n      operation: "fit_integrate"\n      kind: "analytic_witness"' in catalog
    for source in ("benchmarks/cross_binding/stock_fanova.py", "parity/environments/fanova-references.lock"):
        assert source in evidence.SOURCE_FILES
    lock = (REPO / "parity/environments/fanova-references.lock").read_text()
    assert all(name.lower() in lock.lower() for name in stock_fanova.PINS) and "--hash=sha256:" in lock


def test_the_two_training_streams_are_recorded_as_different_and_the_methods_one_is_specified():
    assert stock_fanova.RNG["same_training_stream"] is False
    header = (REPO / "cpp/src/core/component_analysis/fanova_random.hpp").read_text()
    assert "std::mt19937_64" in header and "minstd_rand0" not in header and "default_random_engine" not in header
    assert "linear_congruential_engine" in stock_fanova.RNG["stock"]["libstdcxx_type"]


def test_the_numpy_theory_is_kept_as_the_control_of_the_archived_designs():
    for _label, _entry, data, _params, expected in cases():
        theory = stock_fanova.theory(data)
        for name in ("main_fractions", "pair_fractions", "total_variance", "remaining_fraction"):
            assert np.max(np.abs(np.asarray(theory[name]) - np.asarray(expected[name]))) < 1e-14
        assert theory["informative_trees"] == 16 and theory["validation_rmse"] == 0.0


def test_the_equality_guarantee_is_checked_not_assumed():
    _label, _entry, data, _params, _expected = cases()[0]
    guarantee = stock_fanova._design(data)["guarantee"]
    assert guarantee["complete_noiseless_categorical_factorial"] and guarantee["tree_misses_a_cell_at_most"] < 1e-30
    with pytest.raises(ValueError, match="complete factorial"):
        stock_fanova._design(_without_cell(data))
    with pytest.raises(ValueError, match="not constant within a design cell"):
        stock_fanova._design({**data, "Y": data["Y"] + np.arange(len(data["Y"])) * 1e-3})
    with pytest.raises(ValueError, match="integer category codes"):
        stock_fanova._design({**data, "X": data["X"] + 0.5})
    flat = np.repeat(np.arange(12, dtype=float) * 1e-7, 128)       # distinct cells closer than the fixed epsilon_purity
    ordered = {**data, "X": np.repeat(np.array(list(np.ndindex(2, 3, 2)), dtype=float), 128, axis=0), "Y": flat}
    with pytest.raises(ValueError, match="epsilon_purity"):
        stock_fanova._design(ordered)


def _without_cell(data):
    keep = ~np.all(data["X"] == data["X"][0], axis=1)
    return {**data, "X": data["X"][keep], "Y": data["Y"][keep]}


def test_controls_and_attestation_checks_refuse_what_they_should():
    block = {
        "design_guarantee": {"complete_noiseless_categorical_factorial": True, "tree_misses_a_cell_at_most": 1e-57},
        "max_abs_difference": {"a": 1e-15, "b": 3e-12},
    }
    with pytest.raises(ValueError, match="leave the theoretical integral"):
        stock_fanova.check_controls(block)
    block["max_abs_difference"]["b"] = 1e-15
    stock_fanova.check_controls(block)
    block["design_guarantee"]["tree_misses_a_cell_at_most"] = 1e-3
    with pytest.raises(ValueError, match="guarantee complete trees"):
        stock_fanova.check_controls(block)
    attestation = {
        "callables": dict.fromkeys(stock_fanova.CALLABLES, 1),
        "packages": {name: {"version": stock_fanova.PINS[name], "record_verified": True} for name in ("fanova", "pyrfr")},
    }
    stock_fanova.check_attestation(attestation)
    uncalled = {**attestation, "callables": {**attestation["callables"], stock_fanova.CALLABLES[2]: 0}}
    with pytest.raises(ValueError, match="not all called"):
        stock_fanova.check_attestation(uncalled)
    wrong = {**attestation, "packages": {**attestation["packages"], "pyrfr": {"version": "0.8.0", "record_verified": True}}}
    with pytest.raises(ValueError, match="pinned"):
        stock_fanova.check_attestation(wrong)


def test_a_partial_receipt_is_not_the_full_gate(tmp_path):
    """A fanova-only measurement verifies only for the caller that names the same entries; the release gate still needs all."""
    receipt = {
        "schema_version": 1,
        "release_sha": "r",
        "source_dirty": False,
        "source_sha256": evidence.source_hashes(),
        "reference_versions": evidence.PINS,
        "entries": ["fanova"],
        "native_builds": {"analysis-all": {"library": {}, "binary": {}}},
        "cells": [],
    }
    (tmp_path / evidence.ARTIFACT).write_text(json.dumps(receipt))
    _, full = evidence.verify(tmp_path, "r", "0" * 64, None)
    assert full == ["Diagnostics source, pinned references or portable binary differs"]
    _, partial = evidence.verify(tmp_path, "r", None, None, entries={"fanova"})
    assert partial and partial != full                     # it passes the identity gate and fails only on the missing artifact


@needs_stock
@pytest.mark.parametrize("case", cases(), ids=lambda case: case[0])
def test_the_stock_package_reproduces_the_surface_with_its_own_forest_and_every_control_holds(case):
    label, _entry, data, params, expected = case
    execution = evidence.fanova_execution(data, params, stock_fanova.reference(data, params))
    evidence.check_fanova_execution(label, execution)
    attestation = execution["attestation"]
    assert all(count >= 1 for count in attestation["callables"].values())
    assert attestation["callables"]["pyrfr.regression.fanova_forest.fit"] == 1
    differences = execution["controls"]["max_abs_difference"]
    assert max(differences.values()) < 1e-14                       # stock bootstrap, stock no-bootstrap and the NumPy theory agree
    stock = stock_fanova.reference(data, params)
    assert stock["informative_trees"] == expected["informative_trees"] == 16 and stock["validation_rmse"] == 0.0
    assert execution["identity"]["rng"]["same_training_stream"] is False
    assert execution["identity"]["rng"]["stock_engine_in_pyrfr_binary"] is True
    # the stock package is never patched: its install record verifies the file that ran
    assert execution["identity"]["code"]["fanova/fanova.py"]["record_verified"] is True


@needs_stock
def test_the_seed_changes_the_stock_forest_but_not_the_result_of_a_guaranteed_design():
    _label, _entry, data, _params, _expected = cases()[0]
    results = [stock_fanova.reference(data, {"seed": seed}) for seed in (1, 31, 4099)]
    for later in results[1:]:
        assert max(
            np.max(np.abs(np.asarray(results[0][name]) - np.asarray(later[name])))
            for name in ("main_fractions", "pair_fractions", "total_variance", "remaining_fraction")
        ) < 1e-14
