"""Check the third-party classifier comparators: adapters, recipe, receipt contract and displayed row."""

from copy import deepcopy

import numpy as np
import pytest

from benchmarks.cross_binding import classification_third_party as third
from benchmarks.cross_binding.classification_library_evidence import (
    documented,
    third_party_row,
    verify_third_party_run,
)
from benchmarks.cross_binding.classification_third_party import (
    EVIDENCE_PROFILE,
    LDA,
    LOGISTIC,
    PROFILES,
    QDA,
    SPARSE,
    Recorder,
    SklearnPlsHead,
    splsda_call,
    third_party_recipe,
)
from benchmarks.cross_binding.cpp_pipeline_reference_evidence import _rebase_third_party
from benchmarks.cross_binding.pipeline_qualification import classification_check

DATASET = "d" * 64
IDS, CLASSES = ["e1", "e2", "e3", "e4"], ["cedar", "fir", "oak"]
DATA = {"fit": {"sample_ids": [f"f{i}" for i in range(9)], "y": [0, 1, 2] * 3,
                "x": [[0.1 * i, 1.0 - 0.1 * i, (i % 3) * 0.5] for i in range(9)]},
        "evaluate": {"sample_ids": IDS, "x": [[0.2, 0.9, 0.0], [0.4, 0.6, 0.5], [0.6, 0.4, 1.0], [0.8, 0.2, 0.0]]},
        "classes": CLASSES}
SCOPE = "full calibration refit and ordered held-out classification"
PORTABLE_SHA, REFERENCE_SHA = "a" * 64, "b" * 64
TOLERANCE = 1e-6


def blocks(labels, field=None, shift=0.0):
    out = [{"name": "prediction_labels", "sample_ids": IDS, "classes": CLASSES, "values": list(labels)}]
    if field:
        scores = [[0.5 + shift, 0.25 - shift, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5], [0.5, 0.25, 0.25]]
        out.append({"name": field, "sample_ids": IDS, "classes": CLASSES, "values": scores})
    return out


def portable_recipe(method, observation, params):
    return {"language": "python", "profile": EVIDENCE_PROFILE, "engine": "legacy",
            "pipeline": [{"id": "folds", "kind": "cross_validation", "folds": 3},
                         {"id": "test", "kind": "classifier", "method": method, "operator": "n4m.roles.X",
                          "params": params, "operand": "binding", "observation": observation}]}


def runtime(profile, observation, **extra):
    versions = ({"R": "4.3.3", "spls": "2.3-2", "MASS": "7.3-60"} if profile.package == "spls"
                else {"scikit-learn": "1.4.2", "numpy": "1.26.4", "scipy": "1.11.4"})
    return {"sdk": "nirs4all", "entrypoint": "nirs4all.run", "engine": "legacy", "engine_receipt": {"engine": "legacy"},
            "sdk_version": "1.4.15", "python": "3.11.14", "sdk_git_commit": "1" * 40, "sdk_source_dirty": False,
            "qualification_git_commit": "2" * 40, "qualification_source_dirty": False,
            "reference_versions": versions, "dataset_sha256": DATASET, "third_party_observation": observation, **extra}


def sealed(method, scenario, *, observation_field, params, labels, field, shift=0.0, reference_shift=1e-9,
           methods_labels=None, observation=None):
    """A portable record, a reference record and the third-party record and control of one synthetic case."""
    profile = PROFILES[method]
    recipe = portable_recipe(method, observation_field, params)
    portable = {"dataset": DATA, "datasetSha256": DATASET, "recipe": recipe,
                "result": {"outputs": blocks(methods_labels or labels, field)}}
    reference = {"result": {"outputs": blocks(methods_labels or labels, field, reference_shift)}}
    out = blocks(labels, field, shift)
    if observation is None:
        if method == SPARSE:
            lda, argmax = [CLASSES.index(value) for value in labels], [CLASSES.index(value) for value in labels]
            observation = {"call": splsda_call(params), "active_variables": 3, "lda_labels": lda,
                           "spls_argmax_labels": argmax}
        else:
            observation = {"call": profile.call}
    record = {"dataset": DATA, "datasetSha256": DATASET, "recipe": third_party_recipe(recipe, profile),
              "result": {"outputs": out}, "sha256": "c" * 64,
              "run": {"method": method, "scenario": f"{scenario}-third-party", "mode": "in-n4a", "role": "third_party",
                      "runtime": runtime(profile, observation)}}
    rows = []
    for kind, other, other_id, key, digest in (
            ("third_party_vs_pipeline", portable, "python-dev-release", "left_archive_sha256", PORTABLE_SHA),
            ("third_party_vs_reference", reference, "python-reference", "reference_archive_sha256", REFERENCE_SHA)):
        rows.append({**classification_check(other["result"], record["result"], TOLERANCE, other_id, profile.run_id),
                     "comparison_kind": kind, "dataset_sha256": DATASET, "comparison_scope": SCOPE, key: digest})
    control = {"id": f"{scenario}-third-party", "comparisons": rows}
    run = {"id": profile.run_id, "role": "third_party", "mode": "in-n4a"}
    return control, run, record, portable, reference


def verify(parts, method):
    control, run, record, portable, reference = parts
    return verify_third_party_run("case", method, control, run, record, portable, reference, TOLERANCE, PORTABLE_SHA,
                                  REFERENCE_SHA)


@pytest.fixture
def qda():
    return sealed(QDA, "holdout-1", observation_field="prediction_probabilities", params={"n_components": 2},
                  labels=["cedar", "fir", "oak", "cedar"], field="prediction_probabilities")


@pytest.fixture
def sparse():
    return sealed(SPARSE, "sparse-1", observation_field="prediction_labels",
                  params={"n_components": 2, "sparsity_lambda": 0.25}, labels=["cedar", "fir", "oak", "cedar"],
                  field=None)


def test_every_declared_comparator_has_one_profile_with_its_call_chain():
    assert set(PROFILES) == {LDA, LOGISTIC, QDA, SPARSE}
    assert {profile.package for profile in PROFILES.values()} == {"scikit-learn", "spls"}
    for method, profile in PROFILES.items():
        assert profile.method == method and profile.run_id == f"python-third-party-{profile.slug}"
        assert profile.differences and profile.call
    assert "PLSRegression" in PROFILES[LDA].call and "LinearDiscriminantAnalysis(solver='svd')" in PROFILES[LDA].call
    assert "QuadraticDiscriminantAnalysis(reg_param=0.0)" in PROFILES[QDA].call
    assert "tol=1e-24" in third.PLS_CALL and "scale=False" in third.PLS_CALL
    assert "LogisticRegression(C=10000" in PROFILES[LOGISTIC].call and "spls::splsda" in PROFILES[SPARSE].call


def synthetic_rows():
    rng = np.random.default_rng(7)
    centers = np.array([[0.0, 0.0, 0.0, 0.0], [3.0, 0.0, 1.0, 0.0], [0.0, 3.0, 0.0, 1.0]])
    labels = np.repeat([0, 1, 2], 12)
    return centers[labels] + rng.normal(scale=0.5, size=(36, 4)), labels


@pytest.mark.parametrize("method", [LDA, QDA, LOGISTIC])
def test_the_scikit_learn_composition_fits_and_returns_the_declared_per_class_field(method):
    pytest.importorskip("sklearn")
    x, labels = synthetic_rows()
    head = SklearnPlsHead(method, 2, 3)
    head.fit(x, np.eye(3)[labels], y_labels=labels)
    field = head.predict(x)
    assert field.shape == (36, 3) and np.all(np.isfinite(field))
    assert np.mean(np.argmax(field, axis=1) == labels) > 0.9
    if method == QDA:
        assert np.allclose(field.sum(axis=1), 1.0) and field.min() >= 0.0
    if method == LOGISTIC:
        assert np.all(field[:, 0] == 0.0)


def test_the_scikit_learn_composition_refuses_a_missing_class_and_an_unknown_method():
    pytest.importorskip("sklearn")
    x, labels = synthetic_rows()
    head = SklearnPlsHead(LDA, 2, 4)
    with pytest.raises(ValueError, match="every class code"):
        head.fit(x, np.eye(4)[labels], y_labels=labels)
    with pytest.raises(ValueError, match="no scikit-learn composition"):
        SklearnPlsHead(SPARSE, 2, 3)


def test_the_third_party_recipe_replaces_only_the_tested_node():
    base = portable_recipe(QDA, "prediction_probabilities", {"n_components": 2})
    recipe = third_party_recipe(base, PROFILES[QDA])
    assert recipe["pipeline"][0] == base["pipeline"][0]
    assert {key: value for key, value in recipe.items() if key != "pipeline"} == {
        key: value for key, value in base.items() if key != "pipeline"}
    step = recipe["pipeline"][1]
    assert (step["operand"], step["operator"], step["observation"], step["params"]) == (
        "third_party", PROFILES[QDA].call, "prediction_probabilities", {"n_components": 2})
    assert step["external"]["package"] == "scikit-learn" and step["external"]["differences"]
    assert base["pipeline"][1]["operand"] == "binding"


@pytest.mark.parametrize("mutate", [
    lambda recipe: recipe.__setitem__("profile", "other-profile"),
    lambda recipe: recipe["pipeline"][1].__setitem__("operand", "reference"),
    lambda recipe: recipe["pipeline"][1].__setitem__("id", "other"),
    lambda recipe: recipe["pipeline"].pop(),
])
def test_the_third_party_recipe_refuses_a_recipe_that_is_not_a_portable_classification(mutate):
    base = portable_recipe(QDA, "prediction_probabilities", {"n_components": 2})
    mutate(base)
    with pytest.raises(ValueError):
        third_party_recipe(base, PROFILES[QDA])


def test_the_spls_call_string_is_the_one_the_r_process_records():
    assert splsda_call({"n_components": 2, "sparsity_lambda": 0.25}) == (
        'spls::splsda(K=2, eta=0.25, kappa=0.5, classifier="lda", scale.x=TRUE)')
    script = third._splsda_script("X", "L", "XP", "P", "R", 2, 0.25, 3)
    assert "splsda(X, labels, K=2, eta=0.25, kappa=0.5, classifier='lda', scale.x=TRUE)" in script
    assert "predict(fit$spls.fit, newx=newx)" in script and "newx <- scale(Xn, fit$meanx, fit$normx)" in script


class FakeStock:
    def __init__(self, rows, evaluated):
        self.training_rows, self.receipt = rows, {"evaluated_rows": evaluated}


def test_the_recorder_keeps_the_adapter_fitted_on_the_full_calibration_rows(monkeypatch):
    fit = np.arange(12.0).reshape(6, 2)
    recorder = Recorder(PROFILES[SPARSE], fit, np.zeros((2, 2)))
    recorder.created += [FakeStock(fit[:4], 2), FakeStock(fit, 5), FakeStock(fit, 2)]
    assert recorder.final() is recorder.created[2]
    recorder.created.pop()
    with pytest.raises(ValueError, match="no stock splsda fit"):
        recorder.final()
    sklearn_side = Recorder(PROFILES[QDA], fit, np.zeros((2, 2)))
    assert sklearn_side(3, n_components=2).__class__ is SklearnPlsHead and sklearn_side.final() is None


def test_a_matching_run_states_its_facts_and_a_passing_row(qda):
    facts = verify(qda, QDA)
    assert facts["status"] == "pass" and not documented(facts) and facts["attribution"] is None
    row = third_party_row(qda[2], facts, {"status": "pass"})
    assert (row["name"], row["version"], row["language"], row["status"]) == ("scikit-learn", "1.4.2", "Python",
                                                                          "measured")
    assert row["referenceCheck"] == "pass" and row["externalWarning"] is False
    assert PROFILES[QDA].call in row["symbol"] and "NumPy 1.26.4" in row["note"]
    assert "Unmatched by the mapping" not in row["note"]


def test_a_labelled_difference_without_proof_is_a_plain_failure(qda):
    parts = sealed(QDA, "holdout-1", observation_field="prediction_probabilities", params={"n_components": 2},
                   labels=["cedar", "fir", "fir", "cedar"], field="prediction_probabilities",
                   methods_labels=["cedar", "fir", "oak", "cedar"])
    facts = verify(parts, QDA)
    assert facts["status"] == "fail" and not documented(facts)
    row = third_party_row(parts[2], facts, {"status": "fail"})
    assert row["referenceCheck"] == "fail" and row["externalWarning"] is False
    assert "Unmatched by the mapping" in row["note"] and "1 different labels" in row["note"]


def test_stock_splsda_labels_are_a_documented_difference_only_when_the_argmax_rule_reproduces_methods(sparse):
    methods = ["cedar", "fir", "oak", "cedar"]
    stock = ["cedar", "oak", "oak", "cedar"]
    observation = {"call": splsda_call({"n_components": 2, "sparsity_lambda": 0.25}), "active_variables": 5,
                   "lda_labels": [CLASSES.index(value) for value in stock],
                   "spls_argmax_labels": [CLASSES.index(value) for value in methods]}
    parts = sealed(SPARSE, "sparse-1", observation_field="prediction_labels",
                   params={"n_components": 2, "sparsity_lambda": 0.25}, labels=stock, field=None,
                   methods_labels=methods, observation=observation)
    facts = verify(parts, SPARSE)
    assert facts["attribution"] == {"heldout": 4, "active_variables": 5, "lda_vs_methods": 1, "argmax_vs_methods": 0,
                                    "lda_vs_argmax": 1}
    assert documented(facts)
    row = third_party_row(parts[2], facts, {"status": "fail", "tolerance": 0.0})
    assert row["referenceCheck"] == "informational" and row["externalWarning"] is True
    assert "Documented external difference" in row["note"] and "R 4.3.3 · MASS 7.3-60" in row["note"]
    assert row["version"] == "2.3-2" and row["language"] == "R"
    # The same labels are no documentation when the argmax rule does not reproduce the Methods labels either.
    wrong = deepcopy(observation)
    wrong["spls_argmax_labels"] = [CLASSES.index(value) for value in stock]
    other = sealed(SPARSE, "sparse-1", observation_field="prediction_labels",
                   params={"n_components": 2, "sparsity_lambda": 0.25}, labels=stock, field=None,
                   methods_labels=methods, observation=wrong)
    assert not documented(verify(other, SPARSE))


def test_a_passing_stock_splsda_run_states_attribution_without_a_warning(sparse):
    facts = verify(sparse, SPARSE)
    assert facts["status"] == "pass" and facts["attribution"]["lda_vs_methods"] == 0 and not documented(facts)
    assert third_party_row(sparse[2], facts, {"status": "pass"})["referenceCheck"] == "pass"


MUTATIONS = [
    ("another dataset", lambda p: p[2].__setitem__("datasetSha256", "e" * 64), "dataset differs"),
    ("a recipe with another operator", lambda p: p[2]["recipe"]["pipeline"][1].__setitem__("operator", "x"),
     "recipe is not the portable recipe"),
    ("another class order", lambda p: p[2]["result"]["outputs"][0].__setitem__("classes", CLASSES[::-1]),
     "fields, identities or class order"),
    ("another held-out order", lambda p: p[2]["result"]["outputs"][0].__setitem__("sample_ids", IDS[::-1]),
     "fields, identities or class order"),
    ("a missing declared field", lambda p: p[2]["result"]["outputs"].pop(), "fields, identities or class order"),
    ("a dirty SDK checkout", lambda p: p[2]["run"]["runtime"].__setitem__("sdk_source_dirty", True), "recorded clean"),
    ("a dirty qualification checkout",
     lambda p: p[2]["run"]["runtime"].__setitem__("qualification_source_dirty", True), "recorded clean"),
    ("an unrecorded commit", lambda p: p[2]["run"]["runtime"].__setitem__("sdk_git_commit", None), "recorded clean"),
    ("another SDK route", lambda p: p[2]["run"]["runtime"].__setitem__("entrypoint", "other"), "SDK route"),
    ("a package missing from the versions",
     lambda p: p[2]["run"]["runtime"]["reference_versions"].pop("scipy"), "package versions"),
    ("an empty package version",
     lambda p: p[2]["run"]["runtime"]["reference_versions"].__setitem__("numpy", ""), "package versions"),
    ("another declared call", lambda p: p[2]["run"]["runtime"].__setitem__("third_party_observation", {"call": "x"}),
     "call chain"),
    ("a runtime that declares another dataset",
     lambda p: p[2]["run"]["runtime"].__setitem__("dataset_sha256", "f" * 64), "another dataset"),
    ("another role", lambda p: p[1].__setitem__("role", "reference"), "role, mode or identity"),
    ("another run identity", lambda p: p[1].__setitem__("id", "python-third-party-other"), "unknown third-party run"),
    ("a case that is not the third-party case", lambda p: p[0].__setitem__("id", "holdout-1-other"),
     "role, mode or identity"),
    ("a changed recorded score", lambda p: p[0]["comparisons"][0]["fields"][1].__setitem__(
        "maximum_absolute_difference", 0.5), "recorded third_party_vs_pipeline differs"),
    ("a recorded tolerance that was loosened",
     lambda p: p[0]["comparisons"][1].__setitem__("tolerance", 1e-3), "recorded third_party_vs_reference differs"),
    ("a comparison with another portable archive",
     lambda p: p[0]["comparisons"][0].__setitem__("left_archive_sha256", "0" * 64),
     "recorded third_party_vs_pipeline differs"),
    ("a comparison with another reference archive",
     lambda p: p[0]["comparisons"][1].__setitem__("reference_archive_sha256", "0" * 64),
     "recorded third_party_vs_reference differs"),
    ("a comparison on another scope", lambda p: p[0]["comparisons"][0].__setitem__("comparison_scope", "other"),
     "recorded third_party_vs_pipeline differs"),
    ("a missing comparison", lambda p: p[0]["comparisons"].pop(), "recorded comparisons"),
    ("a repeated comparison", lambda p: p[0]["comparisons"].append(deepcopy(p[0]["comparisons"][0])),
     "recorded comparisons"),
]


@pytest.mark.parametrize("name, mutate, message", MUTATIONS, ids=[item[0] for item in MUTATIONS])
def test_a_run_that_is_not_the_declared_comparison_is_refused(qda, name, mutate, message):
    mutate(qda)
    with pytest.raises(ValueError, match=message):
        verify(qda, QDA)


SPARSE_MUTATIONS = [
    ("another recorded call", lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("call", "x"),
     "stock splsda call"),
    ("labels that are not the archived labels",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("lda_labels", [2, 2, 2, 2]),
     "not the archived labels"),
    ("an argmax vector of another length",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("spls_argmax_labels", [0, 1]),
     "not the archived labels"),
    ("an argmax class outside the classes",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("spls_argmax_labels", [0, 1, 2, 7]),
     "not the archived labels"),
    ("no active variable", lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__(
        "active_variables", 0), "not the archived labels"),
    ("an unexpected key", lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("extra", 1),
     "stock splsda call"),
    ("R versions of another package set",
     lambda p: p[2]["run"]["runtime"]["reference_versions"].pop("MASS"), "package versions"),
]


@pytest.mark.parametrize("name, mutate, message", SPARSE_MUTATIONS, ids=[item[0] for item in SPARSE_MUTATIONS])
def test_a_stock_splsda_receipt_that_does_not_prove_its_call_or_labels_is_refused(sparse, name, mutate, message):
    mutate(sparse)
    with pytest.raises(ValueError, match=message):
        verify(sparse, SPARSE)


def cpp_row(parts, *, warning=False, shift=0.0, labels=None):
    """A displayed third-party row, the C++ record of the same scope and the sealed third-party record."""
    cpp = {"datasetSha256": DATASET, "result": {"outputs": blocks(labels or ["cedar", "fir", "oak", "cedar"],
                                                                   "prediction_probabilities", shift)}}
    row = {"note": "measured", "externalWarning": warning, "name": "scikit-learn"}
    record = {**parts[2], "run": {**parts[2]["run"], "method": QDA}}
    return row, record, cpp


def test_a_third_party_row_is_recomputed_against_the_cpp_operand_that_becomes_canonical(qda):
    row, record, cpp = cpp_row(qda)
    _rebase_third_party(QDA, {"id": "case"}, row, record, cpp, 1e-8)
    assert row["referenceCheck"] == "pass" and row["referenceDelta"] == {
        "metric": "Maximum per-class output difference vs the n4m C++ pipeline", "value": 0.0, "tolerance": 1e-8}
    assert row["note"].endswith("Compared with the n4m C++ pipeline run: 0 different labels, "
                                "prediction probabilities max |Δ| 0")
    row, record, cpp = cpp_row(qda, shift=1e-3)
    _rebase_third_party(QDA, {"id": "case"}, row, record, cpp, 1e-8)
    assert row["referenceCheck"] == "fail" and row["referenceDelta"]["value"] == pytest.approx(1e-3)


def test_a_documented_difference_stays_informational_against_the_cpp_operand_and_makes_no_tolerance_claim(sparse):
    record = {**sparse[2], "run": {**sparse[2]["run"], "method": SPARSE}}
    cpp = {"datasetSha256": DATASET, "result": {"outputs": blocks(["cedar", "fir", "fir", "cedar"])}}
    row = {"note": "measured", "externalWarning": True}
    _rebase_third_party(SPARSE, {"id": "case"}, row, record, cpp, 0.0)
    assert row["referenceCheck"] == "informational" and row["externalWarning"] is True
    assert row["referenceDelta"] == {"metric": "Different predicted class labels vs the n4m C++ pipeline", "value": 1}


@pytest.mark.parametrize("mutate", [
    lambda record, cpp: record["run"].__setitem__("role", "reference"),
    lambda record, cpp: record["run"].__setitem__("method", SPARSE),
    lambda record, cpp: cpp.__setitem__("datasetSha256", "e" * 64),
])
def test_a_library_archive_that_is_not_a_third_party_run_of_the_cpp_scope_is_refused(qda, mutate):
    row, record, cpp = cpp_row(qda)
    mutate(record, cpp)
    with pytest.raises(ValueError, match="not a run of the C\\+\\+ scope's dataset"):
        _rebase_third_party(QDA, {"id": "case"}, row, record, cpp, 1e-8)
