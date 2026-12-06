"""The R programs behind MIR-PLS, fused sparse PLS and kernel PLS are adapted primitives, and the canonical reference stays C++."""

import copy

import numpy as np
import pytest

from benchmarks.cross_binding.kernel_pls_controls import (
    centered_grams,
    gram,
    gram_design_pls1,
    kernel_pls_predictions,
    rosipal_trejo_pls1,
)
from benchmarks.cross_binding.latent_reference_scope import (
    CANDIDATES,
    GROUP_SPARSE,
    SCOPES,
    adapter_node,
    expose_latent_reference,
    qualified_candidates,
)
from benchmarks.cross_binding.selector_library_evidence import ADAPTED_PRIMITIVE

METHODS = ("models.multiblock.mir_pls", "models.sparse.fused_sparse_pls", "models.pls.kernel", GROUP_SPARSE)


def recipe(method):
    return {"language": "Python", "pipeline": [
        {"id": "folds", "operator": "sklearn.model_selection.KFold", "params": {"n_splits": 2}},
        {"id": "learner", "operator": SCOPES[method].adapter, "params": {"n_components": 1}},
    ]}


def row():
    return {"name": "pls", "symbol": "simpls.fit", "version": "2.8.5", "language": "R", "status": "measured",
            "note": "Recorded recipe operator"}


def test_each_adapted_method_declares_its_candidates():
    assert set(SCOPES) == set(CANDIDATES) == set(METHODS)


def test_no_implementation_considered_replaces_the_canonical_cpp_reference():
    for method in METHODS:
        assert qualified_candidates(method) == ()
        assert CANDIDATES[method], method
    kernel = {candidate.package: candidate for candidate in CANDIDATES["models.pls.kernel"]}
    # An independent whole implementation exists, but it computes another estimator; the composition is the same
    # estimator but adapted primitives. Neither qualifies.
    assert kernel["bigPLSR"].scope == "whole-method" and not kernel["bigPLSR"].same_estimator
    assert kernel["kernlab and pls"].scope == ADAPTED_PRIMITIVE and kernel["kernlab and pls"].same_estimator


@pytest.mark.parametrize("method", METHODS)
def test_a_reference_row_naming_the_adapter_is_an_adapted_primitive_that_cannot_be_canonical_and_is_not_warned(method):
    measured = {**row(), "referenceCheck": "pass", "referenceDelta": {"metric": "Relative RMSE", "value": 1.4e-15}}
    marked = expose_latent_reference(dict(measured), method, recipe(method))
    assert marked["implementationScope"] == ADAPTED_PRIMITIVE
    assert marked["adaptedPolicy"] == SCOPES[method].adapter
    assert marked["canonicalEligible"] is False
    # A warning publishes a measured divergence. These rows measure none, so the passing comparison is not coloured.
    assert "externalWarning" not in marked
    assert SCOPES[method].statement in marked["note"]
    assert "canonical reference is the portable n4m C++ implementation" in marked["note"]
    assert "cannot replace it" in marked["note"]
    # The measurement itself is untouched: identity, check and observed delta.
    assert {key: marked[key] for key in measured if key != "note"} == {key: measured[key] for key in measured if key != "note"}
    assert expose_latent_reference(copy.deepcopy(marked), method, recipe(method)) == marked


def test_the_kernel_row_names_the_estimator_it_is_not_and_leaves_the_measured_difference_to_the_method_page():
    note = expose_latent_reference(row(), "models.pls.kernel", recipe("models.pls.kernel"))["note"]
    assert "centred Gram matrix as the design" in note and "not the Rosipal and Trejo (2001) algorithm" in note
    assert "differently" not in note and "%" not in note


def test_kernel_library_identity_comes_from_the_sealed_r_runtime():
    method = "models.pls.kernel"
    versions = {"r": "4.3.3", "kernlab": "0.9.33", "pls": "2.8.5"}
    measured = {**row(), "referenceDelta": {"metric": "RMSE", "value": 4e-15}}
    evidence = expose_latent_reference(dict(measured), method, recipe(method), {"r_kernel_reference": versions})
    assert evidence["name"] == "kernlab" and evidence["version"] == "0.9.33"
    assert evidence["symbol"] == "kernlab::kernelMatrix + pls::plsr"
    assert "pls 2.8.5" in evidence["note"]
    assert evidence["referenceDelta"] == measured["referenceDelta"] and evidence["canonicalEligible"] is False
    absent = expose_latent_reference(dict(measured), method, recipe(method), {"r_kernel_reference": {"kernlab": "0.9.33"}})
    assert absent["name"] == measured["name"] and absent["version"] == measured["version"]


def test_rows_that_are_not_an_audited_r_program_are_left_alone():
    standalone = {"language": "Python", "pipeline": [{"id": "learner", "operator": "n4m_cpp.standalone_fit_predict"}]}
    for method in METHODS:
        control = {"name": "n4m", "language": "C++", "symbol": method}
        assert expose_latent_reference(dict(control), method, standalone) == control
    # A method without a declared program, and another method's adapter, mark nothing.
    assert expose_latent_reference(row(), "models.pls.pcr", recipe(METHODS[0])) == row()
    assert expose_latent_reference(row(), METHODS[1], recipe(METHODS[0])) == row()


def test_group_sparse_direct_fit_names_the_adapted_primitive():
    measured = {**row(), "symbol": "pls::simpls.fit and group coefficient shrinkage", "referenceCheck": "pass"}
    assert expose_latent_reference(measured, GROUP_SPARSE)["canonicalEligible"] is False
    separate = {**row(), "name": "sgPLS", "symbol": "sgPLS::gPLS"}
    assert expose_latent_reference(separate, GROUP_SPARSE) == separate


@pytest.mark.parametrize("method", METHODS)
def test_the_mark_needs_only_the_recipe_so_archives_of_every_vintage_are_marked(method):
    # Older archives carry no engine, entrypoint or dirty-tree receipt. The mark is a caveat, not an identity claim.
    assert adapter_node(method, recipe(method)) is not None
    assert expose_latent_reference(row(), method, recipe(method))["canonicalEligible"] is False


@pytest.mark.parametrize("method", METHODS)
def test_a_recipe_that_is_not_the_python_hosted_adapter_is_not_marked(method):
    other_host = {**recipe(method), "language": "R"}
    two_learners = {**recipe(method), "pipeline": recipe(method)["pipeline"] + [recipe(method)["pipeline"][-1]]}
    renamed = {**recipe(method), "pipeline": [{"id": "learner", "operator": "sklearn.cross_decomposition.PLSRegression"}]}
    for unmarked in (other_host, two_learners, renamed, {}):
        assert adapter_node(method, unmarked) is None
        assert expose_latent_reference(row(), method, unmarked) == row()


def test_the_adapters_are_the_qualification_drivers_reference_operators():
    pytest.importorskip("nirs4all")
    from benchmarks.cross_binding.run_prediction_qualification import (
        KERNEL_CONTINUUM_MODELS,
        MATCHED_MODELS,
    )

    declared = {spec["id"]: spec for spec in MATCHED_MODELS.values()}
    for method, scope in SCOPES.items():
        assert declared[method]["reference"] == scope.adapter
    assert KERNEL_CONTINUUM_MODELS["kernel_pls"]["reference"] == SCOPES["models.pls.kernel"].adapter


def _data(rows=36, features=9, seed=11):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows + 12, features))
    y = x[:, :3] @ np.array([1.5, -2.0, 0.7]) + 0.3 * np.sin(x[:, 3]) + 0.05 * rng.normal(size=rows + 12)
    return x[:rows], y[:rows], x[rows:]


@pytest.mark.parametrize("kernel", ["linear", "rbf", "polynomial", "sigmoid"])
def test_gram_design_pls_is_not_the_rosipal_trejo_estimator(kernel):
    x, y, evaluate = _data()
    options = {"kernel": kernel, "gamma": 0.03, "coef0": 0.5, "degree": 2, "components": 2}
    trejo, design = kernel_pls_predictions(x_fit=x, y=y, x_eval=evaluate, **options)
    spread = np.sqrt(np.mean((trejo - design) ** 2)) / np.sqrt(np.mean(trejo**2))
    assert spread > 0.01, kernel


def test_a_linear_kernel_rosipal_trejo_is_ordinary_pls_and_the_gram_design_is_not():
    from sklearn.cross_decomposition import PLSRegression

    x, y, evaluate = _data()
    trejo, design = kernel_pls_predictions("linear", 1.0, 0.0, 1, 2, x, y, evaluate)
    pls = PLSRegression(n_components=2, scale=False).fit(x, y).predict(evaluate).reshape(-1, 1)
    np.testing.assert_allclose(trejo, pls, rtol=0, atol=1e-10)
    assert np.max(np.abs(design - pls)) > 1e-2


def test_the_two_estimators_coincide_when_the_centred_gram_matrix_is_a_projector():
    x, y, evaluate = _data(rows=30, features=60)
    centred, cross = centered_grams(gram("rbf", 50.0, 0.0, 1, x, x), gram("rbf", 50.0, 0.0, 1, evaluate, x))
    n = len(x)
    np.testing.assert_allclose(centred, np.eye(n) - 1.0 / n, atol=1e-12)
    np.testing.assert_allclose(rosipal_trejo_pls1(centred, cross, y, 1), gram_design_pls1(centred, cross, y, 1), atol=1e-9)


def test_methods_kernel_pls_is_ordinary_pls_on_the_centred_gram_design():
    try:
        import n4m
        from n4m import roles

        n4m.version()
    except (ImportError, OSError) as error:  # the native library is not loadable in this environment
        pytest.skip(f"libn4m unavailable: {error}")
    x, y, evaluate = _data()
    for options in ({"kernel": "polynomial", "gamma": 0.03, "coef0": 1.0, "degree": 2},
                    {"kernel": "rbf", "gamma": 0.06, "coef0": 0.0, "degree": 3}):
        estimator = roles.KernelPLS(n_components=2, **options).fit(x, y)
        prediction = np.asarray(estimator.predict(evaluate), dtype=np.float64).reshape(-1, 1)
        trejo, design = kernel_pls_predictions(
            options["kernel"], options["gamma"], options["coef0"], options["degree"], 2, x, y, evaluate)
        np.testing.assert_allclose(prediction, design, rtol=0, atol=1e-9)
        assert np.max(np.abs(prediction - trejo)) > 1e-2
