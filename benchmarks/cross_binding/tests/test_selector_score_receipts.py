"""plsVarSel::RC ranks a stock score on the matched fit of the canonical coefficient ranking; the archive carries the scores.

Also the shape refresh of the earlier third-party archives and the explicit reasons the VIP and biPLS alternatives are not
promoted to the canonical reference.
"""

import copy
import inspect
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding import stage_spectral_sdk_preview as stager
from benchmarks.cross_binding.hosted_reference import (
    HostedReferenceError,
    alternative_identity,
    alternative_row,
    refusal,
    score_check,
)
from benchmarks.cross_binding.selector_library_evidence import (
    ADAPTED_PRIMITIVE,
    ALTERNATIVES,
    CELL_ALTERNATIVES,
    EXPECTED_VERSIONS,
    WHOLE_METHOD,
    alternatives,
    scope_of,
)
from benchmarks.cross_binding.tests.test_hosted_reference import recipe, runtime

METHOD, CELL = "selection.variable_select", "variable_select_coef"
RC = "plsVarSel::RC"
FIT = "pls::simpls.fit(center=TRUE, stripped=TRUE)"
VERSIONS = {"R": "4.3.3", "plsVarSel": "0.10.0"}


def receipt(scores=(0.9, 0.5, 0.5, 0.1, 0.7), canonical=None, top_k=2, components=2):
    """A receipt as the adapter writes it: rankings derived from the scores by R's order(-x, seq_along(x))."""
    canonical = list(scores if canonical is None else canonical)
    def order(values):
        return sorted(range(len(values)), key=lambda i: (-values[i], i))

    return {
        "callable": RC, "fit": FIT, "components": components, "responses": 1, "top_k": top_k,
        "scores": [float(v) for v in scores], "ranking": order(scores),
        "canonical_scores": [float(v) for v in canonical], "canonical_ranking": order(canonical),
    }


def rc_recipe(**params):
    return recipe(RC, "third_party", METHOD, CELL, alternative="plsvarsel", params={"n_components": 2, "top_k": 2, **params})


def rc_runtime(scores=None, **overrides):
    value = {"reference_scores": scores} if scores is not None else {}
    return runtime(VERSIONS, alternative="plsvarsel", **value, **overrides)


# --- declaration and status -------------------------------------------------------------------------------------------

def test_rc_is_the_declared_stock_counterpart_of_the_coefficient_cell_and_an_adapted_primitive():
    ((package, symbol, language, difference),) = alternatives(METHOD, CELL).values()
    assert (package, symbol, language) == ("plsVarSel", RC, "R")
    assert difference.startswith("Stock plsVarSel::RC") and "first response" in difference and "canonical" in difference
    assert "identical" not in difference.casefold() and "equivalent" not in difference.casefold()
    assert "plsvarsel" in EXPECTED_VERSIONS
    # RC returns one score per column and defines no selection: the top k around it is harness code, so the row is a primitive.
    assert scope_of(METHOD, "plsvarsel", CELL) == ADAPTED_PRIMITIVE


def test_the_plsvarsel_scores_of_the_variable_select_cells_are_adapted_primitives_and_the_other_methods_are_unchanged():
    # VIP and SR are scores too (the registry adapter takes the top k itself), so no variable_select row is a whole selector.
    assert {scope_of(METHOD, "plsvarsel", cell) for cell in CELL_ALTERNATIVES[METHOD]} == {ADAPTED_PRIMITIVE}
    assert scope_of("selection.spa", "plsvarsel") == scope_of("selection.bipls", "mdatools") == WHOLE_METHOD
    assert reference_model.declaration("selection.pso")["primary"] is None
    assert "pyswarms" not in alternatives("selection.pso")
    assert all(scope_of(m, a) == WHOLE_METHOD for m, found in ALTERNATIVES.items() for a in found)
    with pytest.raises(KeyError):
        scope_of(METHOD, "plsvarsel")  # a cell must be named: three registry cells, three stock scores


def test_a_score_row_says_the_package_supplies_only_the_score():
    identity = alternative_identity(METHOD, rc_recipe(), rc_runtime(receipt()))
    assert (identity["symbol"], identity["implementationScope"], identity["algorithmEquivalence"]) == (
        RC, ADAPTED_PRIMITIVE, "not qualified")
    assert "Only the score is plsVarSel code, the top k and its tie-break are harness code, so this row is not a raw plsVarSel " \
           "implementation of the selector." in identity["note"]
    assert "optimizer" not in identity["note"]


# --- the adapter ------------------------------------------------------------------------------------------------------

def adapter(**params):
    registry = pytest.importorskip("benchmarks.parity_timing.registry")
    values = {"n_components": 2, "top_k": 5, **params}
    return registry._PlsCoefRankReference, registry._PlsRcRankReference(**values)


def test_the_adapter_runs_the_canonical_fit_verbatim_and_calls_only_the_stock_score_on_it():
    spec, rc = adapter()
    if rc is None:
        pytest.skip("plsVarSel is not installed in this R environment")
    canonical = spec(n_components=2, top_k=5)
    body = rc._r_call(40, 16)
    # The fit, its centring, its component count and its coefficient magnitude are the canonical's own R text ...
    assert canonical._r_selection() in body
    assert "pls::simpls.fit(X, Y, ncomp=2, center=TRUE, stripped=TRUE)" in body
    # ... the score is the stock function on that very object, and nothing else is fitted or called.
    assert "plsVarSel::RC(fit, opt.comp=2)" in body
    assert "plsr(" not in body and not re.search(r"\b(?:library|require)\(", body)
    assert {f"{pkg}::{name}" for pkg, name in re.findall(r"\b([A-Za-z]+)::([A-Za-z.]+)", body)} == {
        "pls::simpls.fit", RC}
    # The columns are the top k of the stock score with the canonical's tie-break.
    assert "selected <- head(order(-score, seq_along(score)), 5)" in body


def test_a_multi_response_fit_is_refused_because_rc_reads_the_first_response_only():
    _, rc = adapter()
    if rc is None:
        pytest.skip("plsVarSel is not installed in this R environment")
    with pytest.raises(ValueError, match="first response only"):
        rc.fit(np.zeros((6, 4)), np.zeros((6, 2)))


def test_the_receipt_needs_a_fit_and_names_the_columns_r_selected():
    _, rc = adapter()
    if rc is None:
        pytest.skip("plsVarSel is not installed in this R environment")
    with pytest.raises(RuntimeError, match="not been fitted"):
        rc.score_receipt()
    rc._scores, rc._indices, rc._top_k = np.array([[0.2, 0.2], [0.9, 0.9], [0.5, 0.5]]), np.array([1, 2]), 2
    assert rc.score_receipt()["ranking"] == [1, 2, 0]
    rc._indices = np.array([0, 1])  # R would have selected a column the score ranks below the top k
    with pytest.raises(RuntimeError, match="not the first top_k of the RC ranking"):
        rc.score_receipt()


def qualification_cases():
    qualify = pytest.importorskip("benchmarks.cross_binding.qualify_registry_selectors")
    return [case for case in qualify.cases() if case.registry_method == CELL and not case.variant]


def test_rc_equals_the_canonical_magnitudes_of_the_matched_fit_on_both_scopes_in_r():
    registry = pytest.importorskip("benchmarks.parity_timing.registry")
    if not registry._R_HAS.get("plsVarSel"):
        pytest.skip("plsVarSel is not installed in this R environment")
    cases = qualification_cases()
    assert [case.inputs["X"].shape for case in cases] == [(48, 16), (58, 20)]
    for case in cases:
        spec, rc = adapter(**case.reference_parameters)
        x, y = case.inputs["X"], case.inputs["Y"]
        canonical = spec(**case.reference_parameters)
        canonical.fit(x, y)
        rc.fit(x, y)
        evidence = rc.score_receipt()
        # Bitwise: RC is abs() of the first response of the very array the canonical maximises over one response.
        assert evidence["scores"] == evidence["canonical_scores"]
        assert evidence["ranking"] == evidence["canonical_ranking"] and len(evidence["ranking"]) == x.shape[1]
        assert np.array_equal(rc.predict(x), canonical.predict(x))
        assert sorted(evidence["ranking"][: evidence["top_k"]]) == np.flatnonzero(rc.predict(x).ravel()).tolist()
        # The receipt the runner writes satisfies the gate that stages it.
        node = {"params": {"n_components": evidence["components"], "top_k": evidence["top_k"]}}
        from benchmarks.cross_binding.hosted_reference import _score_refusal

        assert _score_refusal(RC, node, {"reference_scores": evidence}) is None


# --- the receipt is proven, not trusted -------------------------------------------------------------------------------

def test_a_proven_receipt_publishes_the_identity_and_a_stable_ranking_breaks_ties_by_column():
    good = receipt()
    assert good["ranking"][:3] == [0, 4, 1]  # 0.9, 0.7, then the 0.5 tie in column order
    assert refusal(rc_recipe(), rc_runtime(good), "third_party", METHOD) is None
    identity = alternative_identity(METHOD, rc_recipe(), rc_runtime(good))
    assert identity["scoreReceipt"] == good and identity["language"] == "R" and identity["version"] == "0.10.0"


@pytest.mark.parametrize("name,mutate,reason", [
    ("no receipt", lambda r: None, "no score receipt"),
    ("an unknown field", lambda r: {**r, "extra": 1}, "no score receipt"),
    ("a missing field", lambda r: {k: v for k, v in r.items() if k != "canonical_ranking"}, "no score receipt"),
    ("another callable", lambda r: {**r, "callable": "plsVarSel::VIP"}, "is not plsVarSel::RC on"),
    ("another fit", lambda r: {**r, "fit": "pls::kernelpls.fit(center=TRUE)"}, "is not plsVarSel::RC on"),
    ("two responses", lambda r: {**r, "responses": 2}, "is not plsVarSel::RC on"),
    ("other components", lambda r: {**r, "components": 3}, "components and top k are not the recipe's"),
    ("another top k", lambda r: {**r, "top_k": 3}, "components and top k are not the recipe's"),
    ("a boolean top k", lambda r: {**r, "top_k": True}, "components and top k are not the recipe's"),
    ("a non finite score", lambda r: {**r, "scores": [float("nan"), 0.5, 0.5, 0.1, 0.7]}, "not finite non-negative"),
    ("a negative score", lambda r: {**r, "canonical_scores": [-0.1, 0.5, 0.5, 0.1, 0.7]}, "not finite non-negative"),
    ("a string score", lambda r: {**r, "scores": ["0.9", 0.5, 0.5, 0.1, 0.7]}, "not finite non-negative"),
    ("scores of two lengths", lambda r: {**r, "canonical_scores": r["canonical_scores"][:4]}, "differ in length"),
    ("fewer columns than top k", lambda r: receipt(scores=(0.4,), top_k=2), "differ in length or fewer columns"),
    ("an unsorted ranking", lambda r: {**r, "ranking": [4, 0, 1, 2, 3]}, "not the stable descending order of its scores"),
    ("a ranking that breaks ties backwards", lambda r: {**r, "ranking": [0, 4, 2, 1, 3]}, "stable descending order"),
    ("a doctored canonical ranking", lambda r: {**r, "canonical_ranking": [1, 0, 2, 3, 4]}, "canonical_ranking is not"),
])
def test_a_score_receipt_that_does_not_prove_its_ranking_is_refused(name, mutate, reason):
    bad = mutate(receipt())
    why = refusal(rc_recipe(), rc_runtime(bad), "third_party", METHOD)
    assert why and reason in why, (name, why)
    assert alternative_identity(METHOD, rc_recipe(), rc_runtime(bad)) is None


def test_the_receipt_is_checked_against_the_recipe_parameters_not_the_other_way_round():
    assert "components and top k are not the recipe's" in refusal(
        rc_recipe(top_k=3), rc_runtime(receipt()), "third_party", METHOD)
    assert "components and top k are not the recipe's" in refusal(
        rc_recipe(n_components=4), rc_runtime(receipt()), "third_party", METHOD)


def test_an_alternative_that_ranks_no_stock_score_needs_no_receipt():
    plain = recipe("plsVarSel::spa_pls", "third_party", alternative="plsvarsel")
    assert refusal(plain, runtime(VERSIONS, alternative="plsvarsel"), "third_party", "selection.spa") is None


# --- the score comparison ---------------------------------------------------------------------------------------------

def test_the_score_check_ties_the_receipt_to_both_archived_selections_and_reports_the_measured_difference():
    good = receipt()
    check = score_check(good, [0, 4], [0, 4])
    assert check == {"metric": "Maximum absolute score difference", "value": 0.0, "rankingEqual": True,
                     "selectedColumnsEqual": True, "columns": 5}
    with pytest.raises(HostedReferenceError, match="is not the archived selection"):
        score_check(good, [0, 1], [0, 4])  # the receipt describes another selection than the third-party archive's
    with pytest.raises(HostedReferenceError, match="not the canonical archive's selection"):
        score_check(good, [0, 4], [0, 1])  # the matched fit is not the fit the canonical archive selected from
    drift = receipt(canonical=(0.9, 0.5, 0.5, 0.1, 0.7 + 2e-9))
    check = score_check(drift, [0, 4], [0, 4])
    assert check["value"] == pytest.approx(2e-9) and check["rankingEqual"] is True
    swapped = receipt(canonical=(0.9, 0.5, 0.5, 0.1, 0.4))
    check = score_check(swapped, [0, 4], [0, 1])
    assert (check["rankingEqual"], check["selectedColumnsEqual"]) == (False, False)


def test_a_row_words_the_score_comparison_from_the_measured_numbers_and_keeps_the_warning():
    identity = alternative_identity(METHOD, rc_recipe(), rc_runtime(receipt()))
    exact = alternative_row(identity, 0, score_check(identity["scoreReceipt"], [0, 4], [0, 4]))
    assert exact["scoreDelta"]["value"] == 0.0 and exact["referenceDelta"] == {"metric": "Different selected columns", "value": 0}
    assert "equal the canonical coefficient magnitudes of the same fit exactly (maximum absolute difference 0)" in exact["note"]
    assert "rank all 5 columns identically" in exact["note"]
    # The scenario observation, the declared difference and the warning are those of any alternative.
    assert "does not qualify the algorithm as equivalent" in exact["note"] and identity["difference"] in exact["note"]
    assert (exact["externalWarning"], exact["referenceCheck"], exact["algorithmEquivalence"]) == (True, "informational", "not qualified")
    drift = receipt(canonical=(0.9, 0.5, 0.5, 0.1, 0.7 + 2e-9))
    inexact = alternative_row(alternative_identity(METHOD, rc_recipe(), rc_runtime(drift)), 0,
                              score_check(drift, [0, 4], [0, 4]))
    assert "differ from the canonical coefficient magnitudes of the same fit by at most 2e-09" in inexact["note"] or \
        "differ from the canonical coefficient magnitudes of the same fit by at most 2.0" in inexact["note"]
    assert "is identical and the top 2 columns are the same" in inexact["note"]


def test_a_score_ranked_row_needs_its_check_and_no_other_row_may_carry_one():
    identity = alternative_identity(METHOD, rc_recipe(), rc_runtime(receipt()))
    with pytest.raises(HostedReferenceError, match="needs its score check"):
        alternative_row(identity, 0)
    plain = alternative_identity("selection.spa", recipe("plsVarSel::spa_pls", "third_party", alternative="plsvarsel"),
                                 runtime(VERSIONS, alternative="plsvarsel"))
    with pytest.raises(HostedReferenceError, match="needs its score check"):
        alternative_row(plain, 0, score_check(receipt(), [0, 4], [0, 4]))
    assert "scoreDelta" not in alternative_row(plain, 1)


# --- staging --------------------------------------------------------------------------------------------------------

AXIS = [1000.0, 1007.0, 1014.0, 1021.0, 1028.0]
EVALUATE = {"sample_ids": ["e0", "e1"], "axis": AXIS, "axis_unit": "cm-1", "x": [[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 1.0]]}
SCENARIO = "variable_select_coef-48x16-1089"


def output(columns):
    return {
        "name": "selected-spectra", "sample_ids": EVALUATE["sample_ids"], "selected_columns": columns,
        "selected_axis": [AXIS[c] for c in columns], "selected_axis_unit": "cm-1",
        "values": [[row[c] for c in columns] for row in EVALUATE["x"]],
    }


def archive(role, recipe_value, runtime_value, columns):
    return {
        "run": {"method": METHOD, "scenario": SCENARIO, "role": role, "mode": "in-n4a", "runtime": runtime_value},
        "recipe": recipe_value, "dataset": {"evaluate": EVALUATE}, "datasetSha256": "d" * 64,
        "result": {"outputs": [output(columns)]}, "sha256": f"{role:0<64}"[:64],
    }


def stage(monkeypatch, tmp_path, scores, columns=(0, 4), canonical_columns=(0, 4)):
    reference = recipe("_PlsCoefRankReference", "reference", METHOD, CELL, params={"n_components": 2, "top_k": 2})
    binding = copy.deepcopy(reference)
    binding["pipeline"][0].update(operator="n4m.roles.VariableSelect", operand="binding")
    binding_runtime = runtime({}, methods_version="1.6.0+abi.2.26.0")
    del binding_runtime["reference_versions"]
    third = rc_runtime(scores)
    records = {
        "python-binding.n4a": archive("binding", binding, binding_runtime, list(canonical_columns)),
        "python-reference.n4a": archive("reference", reference, runtime({"R": "4.3.3", "pls": "2.8-5"}), list(canonical_columns)),
        "python-third-party-plsvarsel.n4a": archive("third_party", rc_recipe(), third, list(columns)),
    }
    monkeypatch.setattr(stager, "read_archive", lambda path, sdk, node: records[path.name])
    case = {
        "id": SCENARIO,
        "runs": [{"id": "python-third-party-plsvarsel", "role": "third_party", "mode": "in-n4a",
                  "archive": f"{SCENARIO}/python-third-party-plsvarsel.n4a", "runtime": third}],
        "comparisons": [{"different_columns": [], "membership_differences": 0, "passed": True},
                        {"route": "python-third-party-plsvarsel", "status": "informational",
                         "different_columns": sorted(set(columns) ^ set(canonical_columns))}],
    }
    return stager.selection_pair(tmp_path, METHOD, case, None, "node")


def test_the_staged_rc_row_carries_the_measured_score_comparison(monkeypatch, tmp_path):
    scenario, _ = stage(monkeypatch, tmp_path, receipt())
    (library,) = scenario["libraries"]
    assert (library["name"], library["symbol"], library["language"], library["version"]) == ("plsVarSel", RC, "R", "0.10.0")
    assert (library["implementationScope"], library["algorithmEquivalence"]) == (ADAPTED_PRIMITIVE, "not qualified")
    assert library["scoreDelta"] == {"metric": "Maximum absolute score difference", "value": 0.0, "rankingEqual": True,
                                     "selectedColumnsEqual": True, "columns": 5}
    assert library["referenceDelta"] == {"metric": "Different selected columns", "value": 0}
    assert library["externalWarning"] is True
    json.dumps(library, allow_nan=False)


def test_staging_refuses_a_receipt_that_contradicts_an_archived_selection(monkeypatch, tmp_path):
    with pytest.raises(HostedReferenceError, match="is not the archived selection"):
        stage(monkeypatch, tmp_path, receipt(), columns=(0, 1))
    with pytest.raises(HostedReferenceError, match="not the canonical archive's selection"):
        stage(monkeypatch, tmp_path, receipt(), canonical_columns=(0, 1))
    with pytest.raises(ValueError, match="no score receipt"):
        stage(monkeypatch, tmp_path, None)


# --- the earlier third-party archives asserted the registry cell's shape ------------------------------------------------

def test_carsalgo_uses_the_reference_model_for_the_new_selector():
    method = "selection.cars"
    symbol = "carsAlgo::fit"
    candidate = recipe(symbol, "third_party", method, "cars_select", alternative="carsalgo",
                       params={"seed": 1089, "monte_carlo_runs": 50})
    measured = runtime(EXPECTED_VERSIONS["carsalgo"], alternative="carsalgo")
    measured["reference_provenance"] = {"carsAlgo": {"dependencies": {"pls": "2.8-5"}}}
    assert "not a declared alternative" in refusal(candidate, measured, "third_party", method)
    assert reference_model.classify_reference(
        method, {"role": "reference", "language": "R", "implementation": symbol, "version": "0.5.0"}
    ) == (reference_model.SECONDARY, "r-carsalgo-fit")


def test_staging_appends_a_selector_alternative_without_replacing_existing_archives(tmp_path):
    from benchmarks.cross_binding.stage_spectral_sdk_preview import (
        extend_selection_archives,
    )

    staged, source = tmp_path / "staged", tmp_path / "source"
    for folder in (staged, source):
        (folder / "s").mkdir(parents=True)
        (folder / "s/python-binding.n4a").write_bytes(b"original sealed archive")
    previous = {"id": "s", "runs": [{"role": "binding", "archive": "s/python-binding.n4a"}],
                "comparisons": [{"passed": True}]}
    row = {"role": "third_party", "archive": "s/python-third-party-carsalgo.n4a"}
    incoming = {**previous, "runs": [*previous["runs"], row], "comparisons": [*previous["comparisons"], {"different_columns": [1]}]}
    (source / row["archive"]).write_bytes(b"new sealed archive")
    extend_selection_archives(staged, source, previous, incoming)
    assert (staged / row["archive"]).read_bytes() == b"new sealed archive"
    (source / "s/python-binding.n4a").write_bytes(b"different sealed archive")
    with pytest.raises(ValueError, match="selector extension changes s/python-binding.n4a"):
        extend_selection_archives(staged, source, previous, incoming)


def test_a_third_party_recipe_of_the_true_shape_replaces_only_the_shape_and_names_the_ambient_defaults():
    runner = pytest.importorskip("benchmarks.cross_binding.run_selector_qualification")
    registry = pytest.importorskip("benchmarks.parity_timing.registry")
    for case in (c for c in qualification_cases()):
        spec = registry.get_method(case.registry_method)
        legacy = recipe(RC, "third_party", METHOD, CELL, alternative="plsvarsel",
                        params={**spec.cell_params, **case.reference_parameters})
        assert runner.asserted_shape(legacy) == (200, 40)
        true, params = runner.true_shape_recipe(legacy, spec, case, case.inputs["X"].shape)
        assert runner.asserted_shape(true) == case.inputs["X"].shape == (params["n_samples"], params["n_features"])
        assert legacy["pipeline"][0]["params"]["n_samples"] == 200  # the legacy recipe is untouched
        assert {k: v for k, v in true["pipeline"][0]["params"].items() if k not in {"n_samples", "n_features"}} == {
            k: v for k, v in legacy["pipeline"][0]["params"].items() if k not in {"n_samples", "n_features"}}
        assert true["pipeline"][1] == legacy["pipeline"][1] and "ambient_parameters" not in true["pipeline"][0]


@pytest.fixture
def fake_runner(monkeypatch):
    """The runner with the SDK, the native library and R replaced by deterministic fakes: only its bookkeeping runs."""
    runner = pytest.importorskip("benchmarks.cross_binding.run_selector_qualification")
    if not pytest.importorskip("benchmarks.parity_timing.registry")._R_HAS.get("plsVarSel"):
        pytest.skip("plsVarSel is not installed in this R environment")
    from dataclasses import replace

    registry = runner.registry
    get_method = registry.get_method
    controls = {
        "variable_select_coef": (registry._PlsCoefRankReference, registry._PlsRcRankReference),
        "variable_select_vip": (registry._VipKernelRankReference, registry._PlsVipRankReference),
        "variable_select_sr": (registry._SelectivityRatioPlsReference, registry._PlsSrRankReference),
    }

    def historical_registry(name):
        spec = get_method(name)
        if name in controls:
            reference, alternative = controls[name]
            def fit_alternative(n_samples, n_features, **options):
                return alternative(**options)

            return replace(spec, r_reference=reference, extra_references=(("plsvarsel", fit_alternative),))
        return spec

    monkeypatch.setattr(registry, "get_method", historical_registry)
    state = {"third_party_columns": None, "calls": []}

    def sdk_select(scenario, inputs, recipe_value, **_):
        step = recipe_value["pipeline"][0]
        state["calls"].append((scenario, step["operand"], step["params"].get("n_samples")))
        columns = list(state["third_party_columns"] or [0, 1]) if step["operand"] == "third_party" else [0, 1]
        evaluate = inputs["evaluate"]
        out = {
            "name": "selected-spectra", "sample_ids": evaluate["sample_ids"],
            "values": [[row[c] for c in columns] for row in evaluate["x"]], "dtype": "float32",
            "selected_columns": columns, "selected_axis": [evaluate["axis"][c] for c in columns],
            "selected_axis_unit": evaluate["axis_unit"], "axis_provenance": "fake",
        }
        runner.MeasuredSelector.score_receipt = None
        return out, {"engine": "dag-ml", "lane": "host_callback", "execution_profile": "strict"}, 1.0

    monkeypatch.setattr(runner, "sdk_select", sdk_select)
    monkeypatch.setattr(runner, "runtime_versions", lambda library: ({"native": "fake"}, {"sdk_version": "fake"}))
    return runner, state


def archived_base(runner, results, legacy_third_party=True):
    """The sealed form of earlier runs, as ``load_base`` reads them: third-party recipes assert the registry cell's shape."""
    registry = runner.registry
    base = {}
    for case in results["cases"]:
        for run in case["runs"]:
            run_recipe = copy.deepcopy(run["recipe"])
            step = run_recipe["pipeline"][0]
            if run["role"] == "third_party" and legacy_third_party:
                cell = registry.get_method(step["registry_id"]).cell_params
                step["params"] = {**step["params"], "n_samples": cell["n_samples"], "n_features": cell["n_features"]}
                step.pop("ambient_parameters", None)
            base[(case["id"], run.get("id", f"python-{run['role']}"))] = {
                "dataset": json.loads(json.dumps(case["inputs"])), "recipe": run_recipe,
                "run": {"scenario": case["id"], "role": run["role"], "mode": "in-n4a", "runtime": run["runtime"]},
                "result": {"outputs": run["outputs"], "metrics": {}}, "sha256": f"{case['id']}/{run['role']}"[:60].ljust(64, "0"),
            }
    return base


def test_a_refresh_replaces_a_false_shape_only_when_the_live_run_selects_the_same_columns(fake_runner):
    runner, state = fake_runner
    fresh = runner.experiment(METHOD, "library", secondary_references=True)
    # The three variable_select cells x two shapes, each with one stock alternative.
    assert len(fresh["cases"]) == 6 and all(len(case["runs"]) == 3 for case in fresh["cases"])
    base = archived_base(runner, fresh)
    shapes = {case["id"]: runner.asserted_shape(base[(case["id"], "python-third-party-plsvarsel")]["recipe"])
              for case in fresh["cases"]}
    assert set(shapes.values()) == {(200, 40)}

    # Without the flag every archive is replayed verbatim and nothing runs live.
    state["calls"].clear()
    replayed = runner.experiment(METHOD, "library", secondary_references=True, base=base)
    assert state["calls"] == [] and all("reused_archive_sha256" in run for case in replayed["cases"] for run in case["runs"])
    assert replayed["shape_refresh"] == []

    # With the flag only the third-party runs execute, with the true shape, and agree with the archive.
    refreshed = runner.experiment(METHOD, "library", secondary_references=True, base=base, refresh_shape=True)
    assert sorted(operand for _, operand, _ in state["calls"]) == ["third_party"] * 6
    assert {shape for *_, shape in state["calls"]} == {48, 58}
    assert {entry["status"] for entry in refreshed["shape_refresh"]} == {"refreshed"}
    for case in refreshed["cases"]:
        binding, reference, third = case["runs"]
        assert "reused_archive_sha256" in binding and "reused_archive_sha256" in reference
        assert "reused_archive_sha256" not in third
        shape = case["inputs"]["fit"]["x"]
        assert runner.asserted_shape(third["recipe"]) == (len(shape), len(shape[0]))
    entry = refreshed["shape_refresh"][0]
    assert entry["asserted_shape"] == [200, 40] and entry["asserted_params"]["n_samples"] == 200
    assert entry["true_shape"] in ([48, 16], [58, 20]) and len(entry["archived_sha256"]) == 64

    # A live run that selects other columns never replaces the archive: it is replayed unchanged and isolated, with the
    # parameters it asserted.
    state["third_party_columns"] = [2, 3]
    isolated = runner.experiment(METHOD, "library", secondary_references=True, base=base, refresh_shape=True)
    assert {entry["status"] for entry in isolated["shape_refresh"]} == {"isolated"}
    assert all("selected different columns" in entry["reason"] for entry in isolated["shape_refresh"])
    for case in isolated["cases"]:
        third = case["runs"][2]
        assert "reused_archive_sha256" in third and runner.asserted_shape(third["recipe"]) == (200, 40)
        assert third["outputs"][0]["selected_columns"] == [0, 1]


def test_a_run_that_already_records_the_true_shape_is_replayed_and_never_refreshed(fake_runner):
    runner, state = fake_runner
    fresh = runner.experiment(METHOD, "library", secondary_references=True)
    base = archived_base(runner, fresh, legacy_third_party=False)
    state["calls"].clear()
    again = runner.experiment(METHOD, "library", secondary_references=True, base=base, refresh_shape=True)
    assert state["calls"] == [] and again["shape_refresh"] == []
    assert all("reused_archive_sha256" in run for case in again["cases"] for run in case["runs"])


def test_a_live_failure_isolates_the_archive_instead_of_losing_it(fake_runner, monkeypatch):
    runner, _ = fake_runner
    base = archived_base(runner, runner.experiment(METHOD, "library", secondary_references=True))
    real = runner.sdk_select

    def failing(scenario, inputs, recipe_value, **kwargs):
        if recipe_value["pipeline"][0]["operand"] == "third_party":
            raise RuntimeError("Octave is not available")
        return real(scenario, inputs, recipe_value, **kwargs)

    monkeypatch.setattr(runner, "sdk_select", failing)
    outcome = runner.experiment(METHOD, "library", secondary_references=True, base=base, refresh_shape=True)
    assert {e["status"] for e in outcome["shape_refresh"]} == {"isolated"}
    assert all("the live run with the true shape failed: RuntimeError: Octave is not available" == e["reason"]
               for e in outcome["shape_refresh"])
    # The same failure without an archive to fall back on is an error, not a silent skip.
    with pytest.raises(RuntimeError, match="Octave is not available"):
        runner.experiment(METHOD, "library", secondary_references=True)


# --- explicit reasons the VIP and biPLS alternatives stay alternatives ---------------------------------------------------

def test_the_vip_and_bipls_alternatives_are_not_the_same_recipe_as_their_canonical_and_stay_warned():
    registry = pytest.importorskip("benchmarks.parity_timing.registry")
    qualify = pytest.importorskip("benchmarks.cross_binding.qualify_registry_selectors")
    vip = alternatives(METHOD, "variable_select_vip")["plsvarsel"]
    bipls = alternatives("selection.bipls")["mdatools"]
    # biPLS: the stock backward iPLS validates with three Venetian-blinds segments of its own, the canonical on the shared
    # contiguous folds, so the two do not evaluate the same subsets on the same samples: the recipe differs by construction.
    source = inspect.getsource(registry._IplsBackwardReference)
    assert "cv=list('ven', 3)" in source and "fold" not in source.replace("fold_ids", "")
    assert "Venetian-blinds" in bipls[3] and "shared contiguous folds" in bipls[3]
    assert "fold_size <- nrow(X) %/%" in inspect.getsource(registry._ValidationPlsReference)  # contiguous blocks
    # VIP: the stock score is taken from a plsr kernel-PLS fit, the canonical from pls::kernelpls.fit; the receipt of a
    # third-party archive records the host and the package only, so the package that did the fit (pls) is not on record.
    assert "plsr(y ~ X" in inspect.getsource(registry._PlsVipRankReference) and "kernelpls.fit" in inspect.getsource(
        registry._VipKernelRankReference)
    assert set(EXPECTED_VERSIONS["plsvarsel"]) == {"R", "plsVarSel"} and "pls" not in EXPECTED_VERSIONS["plsvarsel"]
    assert "computes VIP from pls::kernelpls.fit loading weights" in vip[3] and vip[3].startswith("Stock plsVarSel::VIP")
    # The CLI (direct C ABI) campaign compares the ranked selectors with plsVarSel as separate variant cells.
    assert {case.extra_reference for case in qualify.cases() if case.variant} == {None, "plsvarsel"}
    # Both keep the warning and an unqualified algorithm in every staged row.
    for method, cell, alternative in (("selection.bipls", None, "mdatools"), (METHOD, "variable_select_vip", "plsvarsel")):
        declared = alternatives(method, cell)[alternative]
        node = recipe(declared[1], "third_party", method, cell or "bipls_select", alternative=alternative)
        versions = EXPECTED_VERSIONS[alternative]
        identity = alternative_identity(method, node, runtime(versions, alternative=alternative))
        row = alternative_row(identity, 0)
        assert (row["externalWarning"], row["referenceCheck"], row["algorithmEquivalence"]) == (True, "informational", "not qualified")
        assert row["referenceDelta"]["value"] == 0 and "does not qualify the algorithm as equivalent" in row["note"]


# --- the interval transform scopes are not selector scopes ----------------------------------------------------------------

INTERVAL_TRANSFORM = {
    "language": "Python", "engine": "legacy", "compute_dtype": "float64",
    "pipeline": [{"operator": "n4m.roles.IntervalGenerator", "params": {"interval_size": 7, "step": 0}, "id": "transform"},
                 {"id": "observer", "operator": "qualification_capture_spectra", "params": {"output": "positional_features"}}],
}
INTERVAL_SCOPES = Path(os.environ.get(
    "N4M_INTERVAL_SCOPES",
    "/mnt/d/workspace/n4m-candidate-e1168a37.IRcSCz/aggregate-current-preview/preview-merged/selection.interval"))


def test_the_runner_attributes_both_fixed_window_cases_to_the_selector_role():
    qualify = pytest.importorskip("benchmarks.cross_binding.qualify_registry_selectors")
    scopes = {f"{c.registry_method}-{c.inputs['X'].shape[0]}x{c.inputs['X'].shape[1]}-{c.seed}"
              for c in qualify.cases() if c.method == "selection.interval_select"}
    assert scopes == {"interval_select-48x16-1089", "interval_select-58x20-1193"}
    assert all(c.method != "selection.interval" for c in qualify.cases())


def test_the_hosted_gate_refuses_an_interval_generator_transform_as_a_selector_alternative():
    """mdatools::ipls and pls::simpls.fit select intervals by cross-validated error; IntervalGenerator only slices them in order,
    without the response. The selector gate has no way to attach either package to a transform archive."""
    for operand in ("reference", "third_party"):
        why = refusal(INTERVAL_TRANSFORM, runtime({"R": "4.3.3", "mdatools": "0.15.0"}, alternative="mdatools"), operand, "selection.interval")
        assert "is not a Python-hosted" in why and "python-sdk-supervised-selection-v1" in why
    assert alternative_identity("selection.interval", INTERVAL_TRANSFORM, runtime(EXPECTED_VERSIONS["mdatools"], alternative="mdatools")) is None
    relabelled = {**INTERVAL_TRANSFORM, "profile": "python-sdk-supervised-selection-v1", "language": "python"}
    assert "is not a Python-hosted" in refusal(relabelled, runtime(EXPECTED_VERSIONS["mdatools"], alternative="mdatools"),
                                               "third_party", "selection.interval")


@pytest.mark.skipif(not INTERVAL_SCOPES.is_dir(), reason="the aggregate's interval archives are not mounted")
def test_the_six_recorded_interval_scopes_are_transforms_the_selector_gate_refuses():
    from zipfile import ZipFile

    seen = 0
    for scope in sorted(INTERVAL_SCOPES.glob("*-interval*-step*")):
        for role in ("python-binding", "python-reference"):
            with ZipFile(scope / f"{role}.n4a") as archive:
                real_recipe, real_run = json.loads(archive.read("recipe.json")), json.loads(archive.read("run.json"))
            assert real_recipe["pipeline"][0]["operator"] in {"n4m.roles.IntervalGenerator", "numpy.concatenate (ordered interval slices)"}
            assert "profile" not in real_recipe and "reference_versions" not in real_run["runtime"]
            assert "is not a Python-hosted" in refusal(real_recipe, real_run["runtime"], "reference", "selection.interval")
            seen += 1
    assert seen == 12  # six scopes, binding and reference
