# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from n4m.roles import method_class

from benchmarks.campaign.pls_precision import enpls_control
from benchmarks.cross_binding import method_verdict, reference_model
from benchmarks.cross_binding.selector_references.recorded_r_selector import (
    ReferenceUnavailable,
    run,
)

RECORDED = Path(__file__).parents[1] / "selector_references/enpls_fs_531.json"


def check_control(x, y, reference, native):
    digest = hashlib.sha256()
    for array in (x, y):
        digest.update(json.dumps(array.shape).encode())
        digest.update(array.astype("<f8").tobytes())
    register = json.loads(
        reference_model.PATH.with_name("discrepancy_register.json").read_bytes()
    )
    (entry,) = [
        e for e in register["entries"] if e["id"] == "enpls-fs-accumulation-order"
    ]
    assert reference_model.valid_witness(entry, digest.hexdigest())
    recorded = json.loads(RECORDED.read_bytes())
    for name in ("draws", "components", "version", "pls_version"):
        np.testing.assert_array_equal(reference[name], recorded[name])
    stock = {key: np.asarray(reference[key]) for key in native}
    for arm in (native, stock):
        coefficients = arm["coefficients"]
        np.testing.assert_allclose(
            arm["importance"],
            np.abs(coefficients.mean(axis=0)) / coefficients.std(axis=0, ddof=1),
            atol=1e-12,
            rtol=1e-10,
        )
    controls = enpls_control(
        x, y, reference["draws"][:10], reference["components"], native, stock
    )
    for field in native:
        target, metrics = controls[field]
        np.testing.assert_allclose(native[field].ravel(), target, atol=1e-12, rtol=1e-10)
        print("EnPLS", field, "kappa, backward, native, reference", metrics)
        assert np.isfinite(metrics).all() and metrics[0] > 0
        assert method_verdict.conditioning_state(*metrics) in {"pass", "faulty"}


def test_enpls_fs_recorded_control():
    """Replay the serial R 4.3.3 enpls 6.1.1 / pls 2.8-5 witness on every build."""
    check_fit(42, "mc", 0, 7, 531, None)


@pytest.mark.parametrize(
    ("sampling", "limit", "folds", "rows", "seed"),
    [("mc", 3, 5, 44, 271), ("boot", 5, 4, 33, 952), ("mc", 0, 7, 42, 531)],
)
def test_enpls_fs_live_reference(
    tmp_path: Path, sampling: str, limit: int, folds: int, rows: int, seed: int
) -> None:
    check_fit(rows, sampling, limit, folds, seed, tmp_path)


def check_fit(rows, sampling, limit, folds, seed, tmp_path):
    rng = np.random.default_rng(5155)
    x = rng.normal(size=(rows, 8)) * np.arange(1, 9)
    y = 2 * x[:, 1] - x[:, 4] + 0.7 * x[:, 0] + 0.45 * rng.normal(size=len(x))
    ratio = 0.75
    options = {"method": sampling, "cvfolds": folds, "reptimes": 10, "ratio": ratio}
    if limit:
        options["maxcomp"] = limit
    if tmp_path is None:
        reference = json.loads(RECORDED.read_bytes())
    else:
        try:
            reference = run("enpls_fs", "enpls", x, y, options, seed, tmp_path)
        except ReferenceUnavailable as error:
            pytest.skip(str(error))
    selector = method_class("selection.enpls_fs")
    fitted = selector(
        top_k=4,
        max_components=limit,
        cv_folds=folds,
        ratio=ratio,
        n_runs=10,
        resampling=sampling,
        seed=22,
    ).fit(x, y, draws=reference["draws"])
    result = fitted.fit_result_
    if os.getenv("N4M_FAMILY_INPUTS") and seed == 271:
        from benchmarks.cross_binding.family_primaries import record

        record("selection.enpls_fs", reference["order"][:4])
    np.testing.assert_array_equal(fitted.selected_indices_, reference["order"][:4])
    np.testing.assert_array_equal(result["variable_order"], reference["order"])
    np.testing.assert_array_equal(
        result["n_components_by_run"].ravel(), reference["components"]
    )
    native = {
        "coefficients": result["coefficients_by_run"],
        "importance": result["variable_importance"].ravel(),
    }
    if seed == 531:
        check_control(x, y, reference, native)
    for field, actual in native.items():
        expected = reference[field]
        error = np.abs(actual - expected)
        print(
            f"enpls {sampling}/{limit}/{folds} {field} {error.max():.17g} "
            f"{np.max(error / np.maximum(np.abs(expected), 1e-300)):.17g}"
        )
        if seed != 531:
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)
    np.testing.assert_array_equal(
        fitted.transform(x), x[:, sorted(reference["order"][:4])]
    )
    restored = selector.from_n4me(fitted.to_n4me())
    np.testing.assert_array_equal(restored.selected_indices_, fitted.selected_indices_)
