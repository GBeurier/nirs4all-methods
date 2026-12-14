"""The reference model: one primary reference decides, secondary references are measured."""

import json

import jsonschema
import pytest

from benchmarks.cross_binding import reference_model


def test_declarations_follow_the_schema_and_cover_every_catalog_method():
    from pathlib import Path

    import yaml

    root = Path(reference_model.PATH).parents[1]
    data = reference_model.load()
    schema = json.loads((root / "parity" / "schema" / "reference_model_v1.json").read_bytes())
    jsonschema.validate(data, schema)
    catalog = {
        yaml.safe_load(path.read_text())["method_id"] for path in (root / "catalog" / "methods").glob("*.yaml")
    }
    assert set(data["methods"]) == catalog
    assert data["equivalence_budget"] == {"atol": 1e-12, "rtol": 1e-10}


def test_original_families_have_no_published_reference():
    methods = reference_model.load()["methods"]
    for method in ("aom_pop.aom_pls", "models.ensembles.moment_stack", "models.neural.multibranch_regressor"):
        assert methods[method]["primary"] is None and methods[method]["no_reference"]


def test_stock_compositions_are_explicit_and_search_reimplementations_are_excluded():
    methods = reference_model.load()["methods"]
    for method in ("aom_pop.aom_chain_scores", "preprocessing.scaling.log_transform",
                   "splitters.kbins_stratified", "preprocessing.wavelets.wavelet_pca"):
        spec = methods[method]["primary"]
        assert spec["basis"] == "composed-primitives"
        assert "composed stock primitives" in spec["provenance"].lower()
    for method in ("selection.pso", "selection.scars", "models.multiblock.mir_pls",
                   "models.sparse.fused_sparse_pls", "models.ensembles.moment_stack"):
        assert methods[method]["primary"] is None and methods[method]["no_reference"]


def test_existing_evidence_migrates_into_secondary_statuses():
    methods = reference_model.load()["methods"]
    status = {
        (method, item["implementation"]): item["status"]
        for method, entry in methods.items()
        for item in entry["secondaries"]
    }
    assert status["models.pls.pls_regression", "mixOmics::pls"] == "equivalent"
    so_pls = "models.multiblock.so_pls"
    run = {"role": "reference", "language": "R", "implementation": "multiblock::sopls"}
    role, _ = reference_model.classify_reference(so_pls, run)
    assert role in {reference_model.PRIMARY, reference_model.SECONDARY}
    if role == reference_model.SECONDARY:
        assert status[so_pls, "multiblock::sopls"] == "equivalent-on-domain"
    beads = methods["preprocessing.baselines.beads"]
    assert beads["primary"]["id"] == "python-pybaselines-baseline-beads"
    assert beads["primary"]["version"] == "1.2.1"
    assert "pybaselines.Baseline.beads" in beads["retired_composed_references"]
    # libPLS carspls became the primary of CARS (draw-injected parity).
    assert reference_model.declaration("selection.cars")["primary"]["implementation"] == "libPLS 1.95 carspls"
    assert beads["primary"]["basis"] == "established-package"


def _v1_scope():
    def run(identifier, role, implementation, digest, language="Python", version=None):
        return {"id": identifier, "role": role, "mode": "cli", "implementation": implementation,
                "language": language, "elapsed_ms": 1.0, "timing_scope": "t",
                "output_sha256": digest, "version": version}

    return {
        "method": "models.pls.pls_regression",
        "runs": [
            run("cli-native", "native", "n4m", "a", "C++"),
            run("cli-reference", "reference", "sklearn.cross_decomposition.PLSRegression", "b", version="1.9.1"),
            run("cli-r-pls", "third_party", "pls::plsr", "b", "R", "2.8.5"),
            run("cli-r-mixomics", "third_party", "mixOmics::pls", "c", "R", "6.26.0"),
        ],
        "comparisons": [
            {"mode": "cli", "left": "cli-native", "right": "cli-reference", "status": "pass",
             "validation": {"rule": "absolute-relative", "atol": 1e-12, "rtol": 1e-10, "within_budget": True}},
            {"mode": "cli", "left": "cli-native", "right": "cli-r-pls", "status": "pass",
             "validation": {"rule": "absolute-relative", "atol": 1e-12, "rtol": 1e-10, "within_budget": True}},
            {"mode": "cli", "left": "cli-r-mixomics", "right": "cli-native", "status": "pass",
             "validation": {"rule": "absolute-relative", "atol": 5e-7, "rtol": 1e-6, "within_budget": True}},
        ],
    }


def test_published_v1_scopes_upgrade_to_primary_secondary_relations():
    # pls::plsr replaced scikit-learn as the primary: the older v1 runs follow the swap.
    scope = reference_model.upgrade_scope(_v1_scope())
    roles = {run["id"]: (run["role"], run.get("reference_role")) for run in scope["runs"]}
    assert roles["cli-reference"] == ("reference", "secondary")
    assert roles["cli-r-pls"] == ("reference", "primary")
    edges = {(edge["left"], edge["right"]): edge for edge in scope["comparisons"]}
    assert edges["cli-native", "cli-r-pls"]["relation"] == "primary"
    secondary = edges["cli-reference", "cli-native"]
    assert secondary["relation"] == "secondary"
    # scikit-learn is declared equivalent on a domain: no consistency verdict.
    assert (secondary["equivalence"], secondary["consistency"]) == ("within", "unchecked")
    # A pass at a looser budget is not evidence of equivalence.
    assert edges["cli-r-mixomics", "cli-native"]["equivalence"] == "not-scored"
    # Byte-identical outputs give a reference-versus-reference row without raw arrays.
    [pair] = [edge for edge in scope["comparisons"] if edge["relation"] == "reference-pair"]
    assert (pair["left"], pair["right"], pair["equivalence"]) == ("cli-reference", "cli-r-pls", "within")


def test_a_declared_equivalence_contradicted_by_a_measurement_is_flagged():
    assert reference_model.consistency("equivalent", "outside") == "contradicted"
    assert reference_model.consistency("known-divergence", "outside") == "consistent"
    assert reference_model.consistency("known-divergence", "within") == "agrees-on-fixture"
    assert reference_model.consistency("unqualified", "within") == "unchecked"


@pytest.mark.parametrize(
    ("method", "language", "implementation"),
    [
        ("preprocessing.scatter.snv", "R", "unknown_snv"),
        ("models.ensembles.moment_stack", "Python", "unregistered stack oracle"),
        ("selection.cars", "R", "pls::simpls.fit (_CarsPathPlsReference)"),
    ],
)
def test_unknown_reference_does_not_acquire_the_primary_identity(method, language, implementation):
    run = {"role": "reference", "language": language, "implementation": implementation}
    role, identity = reference_model.classify_reference(method, run)
    assert role == reference_model.UNQUALIFIED
    assert identity.startswith("unqualified-")
    assert role not in reference_model.VERDICT_RELATIONS


def test_a_declared_version_must_match_the_recorded_version():
    method = "model_selection.mixed_effects"
    run = {"role": "reference", "language": "R", "implementation": "R lme4 lmer (bobyqa), vcov and summary"}
    assert reference_model.classify_reference(method, run)[0] == reference_model.UNQUALIFIED
    assert reference_model.classify_reference(method, {**run, "version": "2.0.0"})[0] == reference_model.UNQUALIFIED
    assert reference_model.classify_reference(method, {**run, "version": "2.0.1"}) == ("primary", "r-lme4-lmer")


@pytest.mark.parametrize("legacy", [False, True])
def test_requalification_retains_the_historical_operand_and_its_original_result(legacy):
    scope = _v1_scope()
    scope["runs"] = scope["runs"][:2]
    scope["comparisons"] = scope["comparisons"][:1]
    reference = scope["runs"][1]
    if not legacy:
        reference.update(reference_role="primary", reference_id="historical-primary")
    reference_model.qualify_scope_identities(scope, legacy=legacy)
    assert scope["requalification_modes"] == ["cli"]
    assert reference["implementation"] == "sklearn.cross_decomposition.PLSRegression"
    [edge] = scope["comparisons"]
    assert edge["status"] == "pending-requalification"
    assert edge["recorded_status"] == "pass"
    assert edge["relation"] == "secondary"


def test_historical_structural_failure_remains_fail_while_the_primary_is_pending():
    scope = _v1_scope()
    scope["runs"] = scope["runs"][:2]
    scope["comparisons"] = scope["comparisons"][:1]
    scope["comparisons"][0]["validation"] = {"rule": "output-contract", "within_budget": False}
    scope = reference_model.upgrade_scope(scope)
    assert scope["requalification_modes"] == ["cli"]
    assert scope["comparisons"][0]["status"] == "fail"


def test_fresh_retired_control_remains_visible_without_becoming_a_primary():
    scope = _v1_scope()
    scope["method"] = "preprocessing.wavelets.wavelet_denoise"
    scope["runs"] = scope["runs"][:2]
    scope["runs"][1]["implementation"] = "pywt.wavedec+pywt.threshold+pywt.waverec"
    scope["comparisons"] = scope["comparisons"][:1]
    result = reference_model.qualify_scope_identities(
        scope, preserve_retired_controls=True
    )
    assert "requalification_modes" not in result
    assert result["runs"][1]["reference_role"] == reference_model.UNQUALIFIED
    assert result["comparisons"][0]["equivalence"] == "within"
