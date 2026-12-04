"""Verify that third-party prediction evidence retains scope and output axes."""

from copy import deepcopy

import pytest

from benchmarks.cross_binding.prediction_library_evidence import (
    IKPLS_SYMBOL,
    compare_library,
    library_implementation,
    library_row,
)


def test_r_pls_projection_checks_the_pair_and_declared_recipe():
    method = "models.pls.pls_regression"
    canonical = {
        "recipe": {
            "language": "Python",
            "pipeline": [
                {"id": "folds", "params": {"n_splits": 2}},
                {
                    "id": "learner",
                    "operator": "sklearn.cross_decomposition.PLSRegression",
                    "params": {"n_components": 2, "scale": False},
                },
            ],
        },
        "datasetSha256": "same",
        "result": {
            "outputs": [
                {"name": "prediction", "sample_ids": ["one"], "values": [[0.0]]}
            ]
        },
    }
    library = deepcopy(canonical)
    library["recipe"]["pipeline"][-1].update(
        library_implementation(method, canonical["recipe"])
    )
    library["run"] = {
        "mode": "in-n4a",
        "role": "third_party",
        "runtime": {"r_latent_reference": {"r": "4.3.3", "pls": "2.8.5"}},
    }
    row = library_row(method, library, canonical)
    assert row["referenceCheck"] == "pass"
    assert row["referenceDelta"] == {"metric": "RMSE", "value": 0.0, "tolerance": 1e-9}
    library["recipe"]["pipeline"][0]["params"]["n_splits"] = 3
    with pytest.raises(ValueError, match="unpaired third-party"):
        library_row(method, library, canonical)


def test_distinct_multiblock_protocol_remains_informational():
    method = "models.multiblock.mb_pls"
    reference = {"name": "prediction", "sample_ids": ["one"], "values": [[1.0]]}
    library = {**reference, "values": [[2.0]]}
    delta, status = compare_library(method, library, reference)
    assert status == "informational"
    assert delta == {"metric": "Relative RMSE", "value": 1.0}
    library["sample_ids"] = ["other"]
    with pytest.raises(ValueError, match="axes differ"):
        compare_library(method, library, reference)


def test_ikpls_columnwise_multiresponse_does_not_claim_joint_pls2_parity():
    method = "models.pls.pls_regression"
    reference = {"name": "prediction", "sample_ids": ["one"], "values": [[1.0, 2.0]]}
    library = {**reference, "values": [[1.0, 3.0]]}
    delta, status = compare_library(method, library, reference, IKPLS_SYMBOL)
    assert status == "informational"
    assert delta["value"] > 0
    assert "tolerance" not in delta

    reference["values"] = [[1.0]]
    library["values"] = [[1.0]]
    delta, status = compare_library(method, library, reference, IKPLS_SYMBOL)
    assert status == "pass"
    assert delta["value"] == 0
    assert "tolerance" in delta


def test_ikpls_rows_report_the_recorded_profile_only():
    method = "models.pls.pls_regression"
    canonical = {
        "recipe": {
            "language": "Python",
            "pipeline": [
                {
                    "id": "learner",
                    "operator": "sklearn.cross_decomposition.PLSRegression",
                    "params": {"n_components": 2, "scale": False},
                }
            ],
        },
        "datasetSha256": "same",
        "result": {
            "outputs": [
                {"name": "prediction", "sample_ids": ["one"], "values": [[1.0]]}
            ]
        },
    }
    library = deepcopy(canonical)
    library["recipe"]["pipeline"][-1].update(
        library_implementation(method, canonical["recipe"], IKPLS_SYMBOL)
    )
    library["run"] = {"mode": "in-n4a", "role": "third_party", "runtime": {}}
    expected = {
        ("6.1.2", "2.4.6"): "ikpls.numpy.PLS (algorithm 1)",
        ("1.2.2.post1", "1.26.4"): "ikpls.numpy_ikpls.PLS (algorithm 1)",
    }
    for (ikpls, numpy), call in expected.items():
        library["run"]["runtime"] = {"ikpls": ikpls, "numpy": numpy}
        row = library_row(method, library, canonical, IKPLS_SYMBOL)
        assert (row["version"], row["symbol"], row["referenceCheck"]) == (
            ikpls,
            call,
            "pass",
        )
    for pins in (("6.1.2", "1.26.4"), ("1.2.2.post1", "2.4.6")):
        library["run"]["runtime"] = dict(zip(("ikpls", "numpy"), pins, strict=True))
        with pytest.raises(ValueError, match="expected ikpls 6.1.2 with NumPy 2.4.6"):
            library_row(method, library, canonical, IKPLS_SYMBOL)
