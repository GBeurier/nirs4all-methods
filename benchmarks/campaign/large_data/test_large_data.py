"""Offline checks for the catalogue and its numerical comparisons."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.campaign.large_data import cases, measure


def test_catalogue() -> None:
    assert cases.MODEL.keys() == {
        path.stem for path in (cases.ROOT / "catalog/methods").glob("*.yaml")
    }
    assert list(cases.manifest()) == sorted(cases.manifest())
    published = set()
    for method, entry in cases.MODEL.items():
        data = cases.prepare(method, 40, 20)
        assert data.x.shape == (40, cases.WIDTHS.get(method, 20))
        params, _ = cases.options(method, data)
        assert callable(cases.native(method, data))
        if method in cases.manifest():
            spec = cases.manifest()[method]
            assert {p["name"] for p in spec["params"] if p["required"]} <= params.keys()
            assert params.keys() <= {p["name"] for p in spec["params"]}
        if entry["primary"] or entry["secondaries"]:
            published.add(method)
            assert cases.reference_spec(method) in [
                entry["primary"],
                *entry["secondaries"],
            ]
    assert set(cases.PACKAGES) == published


@pytest.mark.parametrize(
    "method",
    [
        "aom_pop.aom_chain_scores",
        "augmentation.noise.gaussian_noise",
        "diagnostics.bh_adjust",
        "diagnostics.genomic.panel_stability",
        "diagnostics.model_comparison",
        "models.genomic.gblup",
        "models.genomic.hybrid_gblup",
        "models.genomic.rkhs",
        "models.genomic.two_stage",
        "models.mixed.mixed_model",
        "selection.genomic.ld_prune",
        "selection.genomic.marker_qc",
        "utilities.genomic.candidate_rank",
        "utilities.genomic.inbred_parents",
        "utilities.genomic.parent_probabilities",
        "utilities.genomic.pedigree",
        "utilities.genomic.single_step",
        "diagnostics.explain.linear_shap",
        "diagnostics.preflight_qualification",
        "filters.high_leverage",
        "models.classification.pls_da",
        "models.regularized.ridge",
        "models.regularized.weighted_pls",
        "models.transfer.ds",
        "preprocessing.scatter.snv",
        "selection.variable_select",
        "splitters.kennard_stone",
        "utilities.finite_column_quantiles",
    ],
)
def test_native(method: str) -> None:
    assert cases.native(method, cases.prepare(method, 40, 20))() is not None


def test_notes() -> None:
    for method in [
        "diagnostics.preflight_pca",
        "models.regularized.continuum_regression",
        "models.regularized.robust_pls",
        "utilities.transfer_metrics",
    ]:
        assert "only" in cases.note(method, 200, 200)
    for method, search in cases.SEARCHES.items():
        params, _ = cases.options(method, cases.prepare(method, 40, 20))
        assert search.items() <= params.items()
        assert cases.note(method, 40, 20)


def test_json_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "results.json"
    method = "models.regularized.ridge"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "measure.py",
            "--out",
            str(path),
            "--sizes",
            "40x20",
            "--methods",
            method,
            "--arms",
            "native",
        ],
    )
    measure.main()
    doc = json.loads(path.read_bytes())
    assert doc["schema"] == measure.SCHEMA
    assert doc["date"] and doc["processor"] and doc["version"] and doc["commit"]
    assert len(doc["sha256"]) == 64 and doc["limit_s"] == 20
    assert doc["sizes"] == ["40x20"]
    assert doc["methods"].keys() == cases.MODEL.keys()
    for sizes in doc["methods"].values():
        row = sizes["40x20"]
        assert isinstance(row["note"], str)
        fields = {"status", "cpu_s", "reason"}
        assert row["native"].keys() == fields
        assert row["reference"].keys() == fields | {"package", "id", "version"}
        for arm in measure.ARMS:
            outcome = row[arm]
            if outcome["status"] == "ok":
                assert 0 < outcome["cpu_s"] <= 20 and outcome["reason"] is None
            else:
                assert outcome["cpu_s"] is None and outcome["reason"]
    row = doc["methods"][method]["40x20"]
    assert row["native"]["status"] == "ok"
    assert row["reference"]["id"] == cases.MODEL[method]["primary"]["id"]
    assert row["reference"]["status"] == "pending"
    assert doc["methods"]["diagnostics.bh_adjust"]["40x20"]["p"] == 1
    assert doc["methods"]["aom_pop.aom_pls"]["40x20"]["reference"]["id"] is None
    measure.main()
    assert json.loads(path.read_bytes()) == doc
    with pytest.raises(ValueError, match="CPU limit"):
        measure.document(path, ["40x20"], 1)


def test_unavailable_is_not_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cases,
        "native",
        lambda *args: (
            lambda: {"state": "unavailable", "reason": "backend_not_compiled"}
        ),
    )
    with pytest.raises(ValueError, match="backend not compiled"):
        measure.python_case("model_selection.fanova", "native", 40, 20, 1)
    assert not (tmp_path / "cpu").exists()


def test_standard_shapes(tmp_path: Path) -> None:
    doc = measure.document(tmp_path / "new.json", ["5000x200", "200x2000"], 20)
    for method, sizes in doc["methods"].items():
        assert list(sizes) == doc["sizes"]
        for size, row in sizes.items():
            n, p = map(int, size.split("x"))
            assert (row["n"], row["p"]) == (n, cases.WIDTHS.get(method, p))
            if method in cases.SETTINGS or method in cases.SEARCHES:
                assert row["note"]
    assert (
        doc["methods"]["selection.cars"]["200x2000"]["reference"]["id"]
        == "python-auswahl-cars"
    )
    assert (
        doc["methods"]["diagnostics.explain.model_agnostic"]["5000x200"]["reference"][
            "status"
        ]
        == "unavailable"
    )


def test_refusal_and_limit(tmp_path: Path) -> None:
    (tmp_path / "ready").write_text("1.0")
    timeout = measure.read_result(tmp_path, "reference", -9, True, 3)
    assert timeout == {
        "status": "timeout",
        "version": "1.0",
        "cpu_s": None,
        "reason": "above the limit of 3 s of CPU",
    }
    (tmp_path / "log").write_text(f"ValueError: refused input in {tmp_path}/file")
    failed = measure.read_result(tmp_path, "native", 1, False, 3)
    assert "refused input" in failed["reason"]
    assert str(tmp_path) not in failed["reason"]
    assert failed["cpu_s"] is None


@pytest.mark.parametrize(
    "method",
    [
        "aom_pop.aom_pls_superblock",
        "aom_pop.ridge_superblock",
        "diagnostics.genomic.panel_stability",
        "models.genomic.two_stage",
        "utilities.genomic.candidate_rank",
        "utilities.genomic.inbred_parents",
        "utilities.genomic.parent_probabilities",
        "diagnostics.spectral_noise_proxy",
        "diagnostics.spectral_reference_qc",
        "diagnostics.spectral_events_qc",
        "diagnostics.preflight_snv",
        "diagnostics.preflight_noise_proxy",
        "diagnostics.preflight_factor_association",
        "diagnostics.preflight_repeatability",
        "diagnostics.preflight_qualification",
        "preprocessing.scaling.block_rms",
        "preprocessing.specialized.fck_static",
        "utilities.finite_column_quantiles",
        "utilities.target_sampler",
        "utilities.ragged_summary",
        "diagnostics.paired_distances",
        "diagnostics.repetition_spread",
        "preprocessing.feature_selection.spectral_descriptors",
    ],
)
def test_reference_outputs(method: str) -> None:
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from benchmarks.campaign.large_data.references import reference

    data = cases.prepare(method, 60, 40)
    actual = cases.native(method, data)()
    expected = reference(method, data)()
    if method == "utilities.genomic.candidate_rank":
        # The stock call returns positions, while the role returns candidate IDs.
        ids = cases.options(method, data)[1]["factors"]["id"]
        np.testing.assert_array_equal(actual["selected"], ids[expected.pop("selected")])
    if isinstance(expected, dict):
        assert expected.keys() <= actual.keys()
        for key, value in expected.items():
            np.testing.assert_allclose(
                actual[key], value, atol=1e-12, rtol=1e-10, err_msg=key
            )
    elif isinstance(expected, tuple):
        assert len(expected) == len(actual)
        for out, value in zip(actual, expected, strict=True):
            np.testing.assert_allclose(out, value, atol=1e-12, rtol=1e-10)
    else:
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("probs", [[0, 0.25, 0.25, 1], [0.7, 0.1], [0.1, 0.11, 0.9]])
def test_quantiles_with_missing_and_repeated_ranks(probs: list[float]) -> None:
    from n4m import roles

    x = np.random.default_rng(42).normal(size=(129, 5))
    x[1:, 0] = np.nan
    x[::4, 2] = np.inf
    x[:, 4] = np.nan
    out = roles.FiniteColumnQuantiles(probabilities=probs).run(x)
    finite = np.isfinite(x)
    np.testing.assert_array_equal(out["finite_counts"], finite.sum(0))
    for j in range(4):
        np.testing.assert_allclose(
            out["quantiles"][:, j], np.quantile(x[finite[:, j], j], probs)
        )
    assert np.isnan(out["quantiles"][:, -1]).all()


@pytest.mark.parametrize(
    "structure", ["us(treatment)", "fa(treatment,1)", "fa(treatment,2)"]
)
@pytest.mark.parametrize("related", [False, True])
def test_mixed_network(structure: str, related: bool) -> None:
    report = cases.mixed_network(structure, related=related)()
    assert report["solver"] == ["Kronecker" if related else "Block"]
    assert report["covariance"].shape == (6, 6)
    assert report["projected_score"] < 1e-8
    assert report["required_bytes"] < 8 * (300 * 6) ** 2
