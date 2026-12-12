"""Verify that third-party prediction evidence retains scope and output axes."""

from copy import deepcopy

import pytest

from benchmarks.cross_binding import prediction_library_evidence as libraries
from benchmarks.cross_binding.prediction_library_evidence import (
    IKPLS_SYMBOL,
    MBPLS_SYMBOL,
    block_widths,
    compare_library,
    library_implementation,
    library_profile,
    library_profiles,
    library_row,
)


def test_matched_slots_project_against_the_current_reference(monkeypatch, tmp_path):
    method = "models.pls.pls_regression"
    directory = tmp_path / method / "matched"
    directory.mkdir(parents=True)
    (directory / "python-third-party-ikpls.n4a").touch()
    reference = directory / "python-reference.n4a"
    original = {"name": "R pls"}
    original_link = {"path": f"{method}/matched/r-pls.n4a"}
    slot = {"name": "ikpls"}
    slot_link = {"path": f"{method}/matched/python-third-party-ikpls.n4a"}
    canonical = object()

    def open_reference(path, sdk, node):
        assert path == reference
        return canonical

    def project(source, method_id, relative, operand, sdk, node):
        assert (source, method_id, source / relative, operand) == (tmp_path, method, directory, canonical)
        return [slot], [slot_link]

    monkeypatch.setattr(libraries, "read_archive", open_reference)
    monkeypatch.setattr(libraries, "prediction_libraries", project)
    case = {"reference": reference.relative_to(tmp_path).as_posix(), "libraryArchives": [original_link]}
    scenario = {"libraries": [original]}
    assert libraries.project_matched_prediction_slots(tmp_path, method, case, scenario, None, "node") == 1
    assert libraries.project_matched_prediction_slots(tmp_path, method, case, scenario, None, "node") == 0
    assert case["libraryArchives"] == [original_link, slot_link]
    assert scenario["libraries"] == [original, slot]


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


def test_westerhuis_multiblock_reference_is_checked_against_the_gate():
    reference = {"name": "prediction", "sample_ids": ["one"], "values": [[1.0]]}
    library = {**reference, "values": [[2.0]]}
    delta, status = compare_library(WESTERHUIS, library, reference)
    assert status == "fail"
    assert delta["metric"] == "Relative RMSE"
    assert delta["value"] == 1.0 > delta["tolerance"]
    assert compare_library(WESTERHUIS, reference, reference)[1] == "pass"
    library["sample_ids"] = ["other"]
    with pytest.raises(ValueError, match="axes differ"):
        compare_library(WESTERHUIS, library, reference)


def test_stock_ensemble_uses_the_archived_seed_and_reports_the_measured_delta():
    method = "models.ensembles.random_subspace_pls"
    values = {"n_components": 2, "n_estimators": 9, "features_per_subspace": 6, "seed": 813}
    reference = {"pipeline": [{"id": "learner", "operator": "r_reference.RandomSubspacePLS", "params": values}]}
    assert library_implementation(method, reference) == {"operator": libraries.SUBSPACE_SKLEARN, "params": values}
    with pytest.raises(ValueError, match="unexpected canonical recipe"):
        library_implementation(method, {"pipeline": [{**reference["pipeline"][0], "params": {"seed": 813}}]})
    expected = {"name": "prediction", "sample_ids": ["one"], "values": [[1.0]]}
    near, status = compare_library(method, {**expected, "values": [[1.0 + 1e-14]]}, expected, libraries.SUBSPACE_SKLEARN)
    assert status == "pass" and 0 < near["value"] < near["tolerance"]
    distant, status = compare_library(method, {**expected, "values": [[2.0]]}, expected, libraries.SUBSPACE_SKLEARN)
    assert status == "informational" and distant == {"metric": "Relative RMSE", "value": 1.0}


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


WESTERHUIS = "models.multiblock.mb_pls"
STANDARDIZED = "models.multiblock.mb_pls_standardized_simpls"


def mb_canonical(method, features, blocks=3):
    operator, params = (
        ("r_reference.CovarianceMBPLS", {"n_components": 2, "n_blocks": blocks, "standardized": False})
        if method == WESTERHUIS
        else (
            "r_reference.StandardizedMBPLS",
            {"n_components": 2, "n_blocks": blocks, "standardized": True},
        )
    )
    return {
        "recipe": {
            "language": "Python",
            "pipeline": [
                {"id": "folds", "params": {"n_splits": 2}},
                {"id": "learner", "operator": operator, "params": params},
            ],
        },
        "datasetSha256": "same",
        "dataset": {"fit": {"x": [[0.0] * features]}},
        "result": {
            "outputs": [
                {"name": "prediction", "sample_ids": ["one"], "values": [[1.0]]}
            ]
        },
    }


def test_mbpls_slots_are_declared_for_both_mb_pls_profiles_beside_the_r_slot():
    assert set(library_profiles(WESTERHUIS)) == {
        "python-third-party",
        "python-third-party-mbpls",
    }
    assert set(library_profiles(STANDARDIZED)) == {"python-third-party-mbpls"}
    assert library_profile(STANDARDIZED, MBPLS_SYMBOL)[1:4] == (
        "mbpls",
        "1.0.4",
        "mbpls.MBPLS (NIPALS)",
    )
    assert block_widths(mb_canonical(WESTERHUIS, 64)["recipe"], mb_canonical(WESTERHUIS, 64)["dataset"]) == [
        21,
        21,
        22,
    ]
    assert block_widths(mb_canonical(WESTERHUIS, 12, 2)["recipe"], None) is None


@pytest.mark.parametrize(
    "method, features, status, warned",
    [
        (WESTERHUIS, 12, "pass", False),
        (WESTERHUIS, 64, "informational", True),
        (STANDARDIZED, 12, "pass", False),
        (STANDARDIZED, 64, "informational", True),
    ],
)
def test_python_mbpls_is_an_exact_counterpart_for_equal_widths(
    method, features, status, warned
):
    canonical = mb_canonical(method, features)
    library = deepcopy(canonical)
    library["recipe"]["pipeline"][-1].update(
        library_implementation(method, canonical["recipe"], MBPLS_SYMBOL)
    )
    library["run"] = {"mode": "in-n4a", "role": "third_party", "runtime": {"mbpls": "1.0.4"}}
    if warned:
        library["result"]["outputs"][0]["values"] = [[1.5]]
    else:
        library["result"] = canonical["result"]
    row = library_row(method, library, canonical, MBPLS_SYMBOL)
    assert (row["referenceCheck"], row["externalWarning"], row["language"]) == (status, warned, "Python")
    assert ("tolerance" in row["referenceDelta"]) is (not warned)
    assert library["recipe"]["pipeline"][-1]["params"].get("standardized") is (method == STANDARDIZED)
    with pytest.raises(ValueError, match="expected mbpls 1.0.4"):
        library["run"]["runtime"] = {"mbpls": "1.0.3"}
        library_row(method, library, canonical, MBPLS_SYMBOL)


def test_mbpls_refuses_an_unstandardized_standardized_reference():
    canonical = mb_canonical(STANDARDIZED, 12)
    canonical["recipe"]["pipeline"][-1]["params"]["standardized"] = False
    with pytest.raises(ValueError, match="requires a component count"):
        library_implementation(STANDARDIZED, canonical["recipe"], MBPLS_SYMBOL)


def test_mbpls_adapter_is_the_pls_of_the_concatenated_blocks():
    """With one response mbpls is PLS on the concatenated blocks: centered, or column-standardized without a block weight."""
    import numpy as np

    pytest.importorskip("mbpls")
    from sklearn.cross_decomposition import PLSRegression

    from benchmarks.parity_timing.registry import MbPlsPackageReference

    generator = np.random.default_rng(3)
    X, query = generator.normal(size=(30, 10)), generator.normal(size=(7, 10))
    y = X[:, :3].sum(axis=1, keepdims=True) + 0.1 * generator.normal(size=(30, 1))
    unscaled = MbPlsPackageReference(2, 3)
    unscaled.fit(X, y)
    centered = PLSRegression(n_components=2, scale=False).fit(X - X.mean(0), y - y.mean(0))
    expected = centered.predict(query - X.mean(0)) + y.mean(0)
    assert np.allclose(unscaled.predict(query), expected, rtol=0, atol=1e-10)
    standardized = MbPlsPackageReference(2, 3, standardized=True)
    standardized.fit(X, y)
    scaled = (X - X.mean(0)) / X.std(0)
    reference = PLSRegression(n_components=2, scale=False).fit(scaled, y - y.mean(0))
    expected = reference.predict((query - X.mean(0)) / X.std(0)) + y.mean(0)
    assert np.allclose(standardized.predict(query), expected, rtol=0, atol=1e-10)
