# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent qualification operands for the numerical defect regressions."""

import shutil
import subprocess

import numpy as np
import pytest
from n4m import roles

from benchmarks.cross_binding.qualify_mixup_law import nonself_neighbors
from benchmarks.cross_binding.reference_identity_worker import _sklearn_normalize
from benchmarks.cross_binding.reference_model import PRIMARY, classify_reference
from benchmarks.cross_binding.run_matched_transform_routes import (
    SCENARIOS,
    arrays,
    cohort,
    materialize,
    reference_run,
)
from benchmarks.cross_binding.run_mixup_qualification import independent_mix
from benchmarks.cross_binding.run_splitter_qualification import (
    GroupedMethodsSplitter,
    binned_group_folds,
)
from benchmarks.cross_binding.run_transform_qualification import local_snv_reference
from benchmarks.cross_binding.spectral_live_evidence import scaling_cases
from benchmarks.parity_timing.registry import _FusedPlsRReference

NORMALIZE = "preprocessing.scaling.normalize"


@pytest.mark.parametrize(
    ("variant", "implementation", "reference_id"),
    [
        (
            "column-l2",
            "sklearn.preprocessing.normalize",
            "python-sklearn-preprocessing-normalize-axis-0",
        ),
        (
            "range-0-1",
            "sklearn.preprocessing.MinMaxScaler",
            "python-sklearn-preprocessing-minmaxscaler",
        ),
        (
            "range-minus1-2",
            "sklearn.preprocessing.MinMaxScaler",
            "python-sklearn-preprocessing-minmaxscaler",
        ),
    ],
)
def test_normalize_variants_have_matched_reference_outputs(
    variant: str, implementation: str, reference_id: str
) -> None:
    profile = next(
        p for p in cohort() if p.method == NORMALIZE and p.variant == variant
    )
    assert profile.reference == implementation
    if variant != "column-l2":
        assert classify_reference(
            NORMALIZE,
            {"role": "reference", "implementation": implementation + " (fitted range)",
             "language": "Python", "version": "1.9.1"},
        ) == (PRIMARY, reference_id)
    inputs = materialize(SCENARIOS[0], profile)
    train, x = arrays(inputs)
    np.testing.assert_array_equal(train[:, 0], 0)
    np.testing.assert_array_equal(train[:, 1], 2)
    expected = reference_run(profile, inputs)["outputs"][0]["values"]
    native = roles.Normalize(**profile.binding_params).fit(train).transform(x)
    np.testing.assert_allclose(native, expected, atol=1e-12, rtol=1e-10)
    if variant == "column-l2":
        np.testing.assert_array_equal(
            expected, _sklearn_normalize(train, x, {"axis": 0})
        )


def test_local_snv_reference_preserves_small_variance() -> None:
    x = 1 + 1e-8 * np.arange(5.0)[None, :]
    expected = local_snv_reference(
        x, window=3, pad_mode="reflect", constant_value=0, axis=1
    )
    np.testing.assert_allclose(expected[0, 0], -np.sqrt(2.0), atol=0, rtol=1e-8)
    np.testing.assert_allclose(
        roles.LSNV(window=3).fit_transform(x), expected, atol=1e-12, rtol=1e-10
    )


def test_simple_scale_live_reference_has_near_constant_band() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(8, 4))
    case = next(
        case
        for case in scaling_cases(x, rng)
        if case.variant == "constant-and-near-constant-calibration-bands"
    )
    assert np.ptp(case.x[:, 2]) == np.finfo(float).eps
    np.testing.assert_allclose(
        roles.SimpleScale().fit(case.x).transform(case.evaluation),
        case.reference(),
        atol=1e-12,
        rtol=1e-10,
    )


def test_local_mixup_reference_excludes_query_before_selecting_neighbors() -> None:
    np.testing.assert_array_equal(
        nonself_neighbors(np.array([[2.0], [2.0]]), 1), [[1], [0]]
    )
    np.testing.assert_array_equal(
        nonself_neighbors(np.array([[0.0], [2.0], [1.0], [3.0]]), 1),
        [[2], [2], [0], [1]],
    )

    x = np.array([[2.0], [2.0]])
    y = np.array([[10.0], [20.0]])
    params = {"alpha": 0.65, "k_neighbors": 1, "seed": 42}
    _, expected, partners, _ = independent_mix(x, y, params)
    native = roles.LocalMixup(**params, return_lineage=True).run(x, y)
    np.testing.assert_array_equal(partners, [1, 0])
    np.testing.assert_allclose(native["Y"], expected, atol=1e-12, rtol=1e-10)


def test_fused_reference_agrees_on_a_symmetric_smoothing_operator() -> None:
    rscript = shutil.which("Rscript")
    if rscript is None:
        pytest.skip("Rscript is unavailable")
    dependency = subprocess.run(
        [
            rscript,
            "--vanilla",
            "-e",
            'if (!requireNamespace("pls", quietly=TRUE)) quit(status=42)',
        ],
        check=False,
        capture_output=True,
    )
    if dependency.returncode == 42:
        pytest.skip("R package pls is unavailable")
    dependency.check_returncode()
    rng = np.random.default_rng(42)
    train = rng.normal(size=(40, 7))
    y = rng.normal(size=40)
    heldout = rng.normal(size=(11, 7))
    params = {"n_components": 1, "l1_lambda": 0.0, "fusion_lambda": 1.0}
    reference = _FusedPlsRReference(**params)
    reference.fit(train, y)
    expected = reference.predict(heldout)
    reference.fit(train[:, ::-1], y)
    np.testing.assert_allclose(
        reference.predict(heldout[:, ::-1]), expected, atol=1e-12, rtol=0
    )
    native = roles.FusedSparsePLS(**params).fit(train, y).predict(heldout)
    np.testing.assert_allclose(native.ravel(), expected.ravel(), atol=1e-12, rtol=1e-10)


def test_grouped_split_reference_maintains_global_round_robin() -> None:
    y = np.arange(5.0)
    groups = 100 + np.arange(len(y))
    options = {
        "n_bins": 5,
        "n_splits": 5,
        "strategy": "uniform",
        "shuffle": True,
        "seed": 0,
    }
    folds = list(binned_group_folds(y, groups, options))
    assert [test.tolist() for _, test in folds] == [[0], [1], [2], [3], [4]]


def test_grouped_split_adapter_preserves_sdk_group_ids() -> None:
    y = np.arange(5.0)
    groups = [100, 101, 102, 103, 104]
    adapter = GroupedMethodsSplitter(roles.BinnedStratifiedGroupKFold(), groups)
    sdk_groups = np.array([3, 0, 4, 1, 2])  # Core gives a code for each group
    folds = list(adapter.split(y[:, None], y, sdk_groups))
    assert [test.tolist() for _, test in folds] == [[0], [1], [2], [3], [4]]
    with pytest.raises(ValueError, match="different calibration groups"):
        list(adapter.split(y[:, None], y, np.array([0, 0, 1, 2, 3])))
