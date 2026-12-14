"""Published-reference smoke profiles for the S3 numerical corrections."""

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding.mcd_profiles import compare, sklearn_reference
from benchmarks.cross_binding.stochastic_defect_references import (
    ATOL,
    RTOL,
    authors_linear_cka,
    isolation_case,
    isolation_reference,
    lof_case,
    lof_reference,
    mcd_case,
    robustbase_mcd,
    score_bracket,
    sklearn_mcd,
    transfer_cases,
)


@pytest.mark.parametrize("metric", ["trustworthiness", "cka_similarity"])
def test_transfer_published(metric):
    pytest.importorskip("sklearn")
    from n4m.domain_adaptation.metrics import transfer_metrics
    from sklearn.manifold import trustworthiness

    if metric == "cka_similarity":
        notebook = os.environ.get("N4M_CKA_NOTEBOOK")
        reference, _ = authors_linear_cka(Path(notebook) if notebook else None)
    else:

        def reference(source, target):
            return trustworthiness(source, target, n_neighbors=2)

    for seed, source, target in transfer_cases():
        expected = reference(source, target)
        actual = transfer_metrics(source, target, 2, 2, paired=True)[metric]
        print(
            metric, seed, abs(actual - expected), abs(actual - expected) / abs(expected)
        )
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)


def test_mcd_s3_recorded_starts():
    pytest.importorskip("sklearn")
    data, starts = mcd_case()
    compare(data, preset="sklearn_1_9", reference=sklearn_reference(data, None, starts=starts))


def test_robustbase_mcd_recorded_supports():
    pytest.importorskip("sklearn")
    rscript = shutil.which(os.environ.get("N4M_REFERENCE_RSCRIPT", "Rscript"))
    if rscript is None:
        pytest.skip("Rscript is unavailable")
    installed = subprocess.run(
        [
            rscript,
            "-e",
            'quit(status=as.integer(!all(sapply(c("robustbase", "jsonlite"), requireNamespace, quietly=TRUE))))',
        ],
        check=False,
        capture_output=True,
    )
    if installed.returncode == 1:
        pytest.skip("robustbase or jsonlite is unavailable in R")
    installed.check_returncode()
    data, starts = mcd_case()
    model, h_sets = sklearn_mcd(data, starts)
    result = robustbase_mcd(data, h_sets, rscript)
    assert np.asarray(result["corrected"]).shape == model.dist_.shape
    assert np.all(np.isfinite(result["corrected"]))
    assert not np.allclose(
        result["corrected"], result["uncorrected"], atol=ATOL, rtol=RTOL
    )


def test_isolation_score_published():
    pytest.importorskip("sklearn")
    data = isolation_case()
    score_bracket("isolation_forest", data, isolation_reference(data), n_estimators=16)


def test_lof_duplicates_published():
    pytest.importorskip("sklearn")
    data = lof_case()
    with pytest.warns(UserWarning, match="Duplicate values"):
        expected = lof_reference(data)
    score_bracket("lof", data, expected, preset="sklearn_1_9")


def test_lof_uses_transductive_neighbours_for_the_fitted_matrix():
    pytest.importorskip("sklearn")
    from n4m.roles import XOutlierFilter
    from sklearn.neighbors import LocalOutlierFactor

    data = np.r_[np.zeros(4), np.arange(1, 23, dtype=float) ** 1.37, 180][:, None]
    fitted = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(data)
    threshold = 3.47
    expected = -fitted.negative_outlier_factor_ < threshold
    assert not expected[-1]
    assert -fitted.score_samples(data[-1:])[0] < threshold
    ours = XOutlierFilter(method="lof", threshold=threshold, preset="sklearn_1_9").fit(data)
    np.testing.assert_array_equal(ours.get_mask(data), expected)
    assert ours.get_mask(data[-1:])[0]
