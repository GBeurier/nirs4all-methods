"""Check the third-party classifier comparators: adapters, recipe, receipt contract and displayed row."""

from copy import deepcopy

import numpy as np
import pytest

from benchmarks.cross_binding import classification_third_party as third
from benchmarks.cross_binding.classification_library_evidence import (
    classification_library_row,
    confirm_differences,
    verify_classification_library_run,
)
from benchmarks.cross_binding.classification_third_party import (
    EVIDENCE_PROFILE,
    HYBRID_LDA,
    LDA,
    LOGISTIC,
    MGCV_LOGISTIC,
    PROFILES,
    PROFILES_BY_RUN,
    QDA,
    SIMPLS_CALL_TEXT,
    SKLEARN_POPULATION,
    SPARSE,
    SPLS_ARGMAX,
    Recorder,
    RPlsMgcvBaseline,
    RPlsSklearnHead,
    RSplsArgmax,
    SklearnPlsHead,
    build_adapter,
    classification_library_recipe,
    declared_profile,
    direct_blocks,
    identity_of,
    observation_of,
    outputs_sha256,
    splsda_call,
)
from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    _rebase_classification_library,
)
from benchmarks.cross_binding.pipeline_qualification import classification_check

DATASET = "d" * 64
IDS, CLASSES = ["e1", "e2", "e3", "e4"], ["cedar", "fir", "oak"]
DATA = {"fit": {"sample_ids": [f"f{i}" for i in range(9)], "y": [0, 1, 2] * 3,
                "x": [[0.1 * i, 1.0 - 0.1 * i, (i % 3) * 0.5] for i in range(9)]},
        "evaluate": {"sample_ids": IDS, "x": [[0.2, 0.9, 0.0], [0.4, 0.6, 0.5], [0.6, 0.4, 1.0], [0.8, 0.2, 0.0]]},
        "classes": CLASSES}
SCOPE = "full calibration refit and ordered held-out classification"
PORTABLE_SHA, REFERENCE_SHA, CPP_SHA = "a" * 64, "b" * 64, "9" * 64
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


VERSIONS = {"R": "4.3.3", "spls": "2.3-2", "MASS": "7.3-60", "pls": "2.8-5", "mgcv": "1.9-3",
            "scikit-learn": "1.4.2", "numpy": "1.26.4", "scipy": "1.11.4"}


def runtime(profile, observation, outputs, **extra):
    direct = {"direct_outputs_sha256": outputs_sha256(outputs)} if profile.stages else {}
    versions = {key: VERSIONS[key] for key in profile.identity}
    if profile.sklearn_version:
        versions["scikit-learn"] = profile.sklearn_version
    return {"sdk": "nirs4all", "entrypoint": "nirs4all.run", "engine": "legacy", "engine_receipt": {"engine": "legacy"},
            "sdk_version": "1.4.15", "python": "3.11.14", "sdk_git_commit": "1" * 40, "sdk_source_dirty": False,
            "qualification_git_commit": "2" * 40, "qualification_source_dirty": False,
            "reference_versions": versions, "dataset_sha256": DATASET,
            "third_party_observation": observation, **direct, **extra}


def default_observation(profile, params, labels):
    slug = profile.slug
    if slug == "spls":
        codes = [CLASSES.index(value) for value in labels]
        return {"call": splsda_call(params), "active_variables": 3, "lda_labels": codes, "spls_argmax_labels": codes}
    found = {"call": profile.call}
    if slug in {HYBRID_LDA, SKLEARN_POPULATION, MGCV_LOGISTIC}:
        found["simpls_call"] = SIMPLS_CALL_TEXT.format(k=params["n_components"])
    if slug == MGCV_LOGISTIC:
        found.update(iterations=15, design_residual=0, kkt_residual=5.3e-15, link_recompute_residual=4.4e-16)
    if slug == SPLS_ARGMAX:
        found.update(K=params["n_components"], eta="0.25", active_variables=3, active_set=[1, 4, 7])
    return found


def sealed(method, scenario, *, observation_field, params, labels, field, shift=0.0, reference_shift=1e-9,
           methods_labels=None, observation=None, profile=None, cpp_shift=0.0):
    """A portable record, a reference record, the third-party record and control, and the C++ record of one case."""
    profile = profile or declared_profile(method)
    recipe = portable_recipe(method, observation_field, params)
    portable = {"dataset": DATA, "datasetSha256": DATASET, "recipe": recipe, "run": {"scenario": f"{scenario}-matched-routes"},
                "result": {"outputs": blocks(methods_labels or labels, field)}}
    reference = {"result": {"outputs": blocks(methods_labels or labels, field, reference_shift)}}
    cpp = {"datasetSha256": DATASET, "run": {"method": method},
           "result": {"outputs": blocks(methods_labels or labels, field, cpp_shift)}}
    out = blocks(labels, field, shift)
    if observation is None:
        observation = default_observation(profile, params, labels)
    case_id = profile.case_id(scenario)
    record = {"dataset": DATA, "datasetSha256": DATASET, "recipe": classification_library_recipe(recipe, profile),
              "result": {"outputs": out}, "sha256": "c" * 64,
              "run": {"method": method, "scenario": case_id, "mode": "in-n4a", "role": "third_party",
                      "runtime": runtime(profile, observation, out)}}
    rows = []
    operands = [("third_party_vs_pipeline", portable, "python-dev-release", "left_archive_sha256", PORTABLE_SHA),
                ("third_party_vs_reference", reference, "python-reference", "reference_archive_sha256", REFERENCE_SHA)]
    if profile.equivalent:
        operands.append(("third_party_vs_cpp_reference", cpp, "n4m-cpp-pipeline", "cpp_reference_archive_sha256", CPP_SHA))
    for kind, other, other_id, key, digest in operands:
        rows.append({**classification_check(other["result"], record["result"], TOLERANCE, other_id, profile.run_id),
                     "comparison_kind": kind, "dataset_sha256": DATASET, "comparison_scope": SCOPE, key: digest})
    control = {"id": case_id, "comparisons": rows}
    run = {"id": profile.run_id, "role": "third_party", "mode": "in-n4a"}
    return control, run, record, portable, reference, cpp


def verify(parts, method):
    control, run, record, portable, reference, cpp = parts
    equivalent = PROFILES_BY_RUN[(method, run["id"])].equivalent if (method, run["id"]) in PROFILES_BY_RUN else False
    return verify_classification_library_run("case", method, control, run, record, portable, reference, TOLERANCE, PORTABLE_SHA,
                                  REFERENCE_SHA, cpp if equivalent else None, CPP_SHA if equivalent else None)


def equivalent_profile(method):
    (profile,) = (item for item in PROFILES[method] if item.equivalent)
    return profile


@pytest.fixture
def qda():
    return sealed(QDA, "holdout-1", observation_field="prediction_probabilities", params={"n_components": 2},
                  labels=["cedar", "fir", "oak", "cedar"], field="prediction_probabilities")


@pytest.fixture
def hybrid():
    return sealed(QDA, "holdout-1", observation_field="prediction_probabilities", params={"n_components": 2},
                  labels=["cedar", "fir", "oak", "cedar"], field="prediction_probabilities",
                  profile=equivalent_profile(QDA))


@pytest.fixture
def mgcv():
    return sealed(LOGISTIC, "holdout-1", observation_field="decision_scores", params={"n_components": 2},
                  labels=["cedar", "fir", "oak", "cedar"], field="decision_scores",
                  profile=equivalent_profile(LOGISTIC))


@pytest.fixture
def sparse():
    return sealed(SPARSE, "sparse-1", observation_field="prediction_labels",
                  params={"n_components": 2, "sparsity_lambda": 0.25}, labels=["cedar", "fir", "oak", "cedar"],
                  field=None)


@pytest.fixture
def spls_argmax():
    return sealed(SPARSE, "sparse-1", observation_field="prediction_labels",
                  params={"n_components": 2, "sparsity_lambda": 0.25}, labels=["cedar", "fir", "oak", "cedar"],
                  field=None, profile=equivalent_profile(SPARSE))


def test_every_method_declares_one_composition_and_one_independent_equivalence_chain():
    assert set(PROFILES) == {LDA, LOGISTIC, QDA, SPARSE}
    for method, profiles in PROFILES.items():
        declared, chain = profiles[:2]
        assert (declared.equivalent, chain.equivalent) == (False, True)
        assert declared.method == chain.method == method and declared.differences and not chain.differences
        assert declared.run_id == f"python-third-party-{declared.slug}" and chain.run_id != declared.run_id
        assert declared.confirmed_by == (chain.slug,) and declared.cause and not chain.confirmed_by
        assert declared.kinds == ("third_party_vs_pipeline", "third_party_vs_reference")
        assert chain.kinds[-1] == "third_party_vs_cpp_reference" and len(chain.kinds) == 3
        assert declared.case_id("s") == "s-third-party" and chain.case_id("s") == f"s-third-party-{chain.slug}"
    assert len(PROFILES_BY_RUN) == 10 and {profile.package for profile in PROFILES_BY_RUN.values()} == {
        "scikit-learn", "spls", "mgcv"}
    assert "PLSRegression" in declared_profile(LDA).call and "LinearDiscriminantAnalysis(solver='svd')" in declared_profile(LDA).call
    assert "QuadraticDiscriminantAnalysis(reg_param=0.0)" in declared_profile(QDA).call
    assert "tol=1e-24" in third.PLS_CALL and "scale=False" in third.PLS_CALL
    assert "LogisticRegression(C=10000" in declared_profile(LOGISTIC).call
    assert "spls::splsda" in declared_profile(SPARSE).call


def test_the_equivalence_chains_label_each_stage_by_language_package_and_call():
    lda, qda_chain, logistic, sparse_chain = (equivalent_profile(method) for method in (LDA, QDA, LOGISTIC, SPARSE))
    for chain in (lda, qda_chain):
        assert chain.hybrid and [stage.language for stage in chain.stages] == ["R", "Python"]
        assert chain.stages[0].package == "pls" and "pls::simpls.fit" in chain.call
        assert chain.stages[1].package == "scikit-learn" and chain.language == "Python"
        assert set(chain.identity) == {"R", "pls", "scikit-learn", "numpy", "scipy"}
    assert not logistic.hybrid and [stage.package for stage in logistic.stages] == ["pls", "mgcv"]
    assert (logistic.package, logistic.language) == ("mgcv", "R") and set(logistic.identity) == {"R", "pls", "mgcv"}
    assert "scalePenalty=FALSE" in logistic.call and "epsilon=1e-14" in logistic.call and "sp=rep(0.0001" in logistic.call
    assert "multinom(K=n_classes-1)" in logistic.call
    assert not sparse_chain.hybrid and (sparse_chain.package, sparse_chain.language) == ("spls", "R")
    assert "spls::spls(" in sparse_chain.call and "select='simpls'" in sparse_chain.call
    assert "splsda" not in sparse_chain.stages[0].call.replace("as in spls::splsda", "")


def test_the_archive_links_of_two_rows_of_one_package_stay_distinguishable():
    for method, profiles in PROFILES.items():
        labels = [profile.archive_label for profile in profiles]
        assert len(set(labels)) == len(profiles), (method, labels)
    assert declared_profile(LDA).archive_label == "scikit-learn SDK archive"
    assert declared_profile(SPARSE).archive_label == "spls SDK archive"


def test_a_declared_composition_has_no_stages_and_keeps_its_original_recipe():
    base = portable_recipe(QDA, "prediction_probabilities", {"n_components": 2})
    declared = classification_library_recipe(base, declared_profile(QDA))["pipeline"][1]["external"]
    chain = classification_library_recipe(base, equivalent_profile(QDA))["pipeline"][1]["external"]
    assert set(declared) == {"package", "language", "differences"} and "stages" not in declared
    assert [stage["language"] for stage in chain["stages"]] == ["R", "Python"] and chain["differences"] == []


def synthetic_rows(noise=0.5):
    rng = np.random.default_rng(7)
    centers = np.array([[0.0, 0.0, 0.0, 0.0], [3.0, 0.0, 1.0, 0.0], [0.0, 3.0, 0.0, 1.0]])
    labels = np.repeat([0, 1, 2], 12)
    return centers[labels] + rng.normal(scale=noise, size=(36, 4)), labels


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
    recipe = classification_library_recipe(base, declared_profile(QDA))
    assert recipe["pipeline"][0] == base["pipeline"][0]
    assert {key: value for key, value in recipe.items() if key != "pipeline"} == {
        key: value for key, value in base.items() if key != "pipeline"}
    step = recipe["pipeline"][1]
    assert (step["operand"], step["operator"], step["observation"], step["params"]) == (
        "third_party", declared_profile(QDA).call, "prediction_probabilities", {"n_components": 2})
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
        classification_library_recipe(base, declared_profile(QDA))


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
    recorder = Recorder(declared_profile(SPARSE), fit, np.zeros((2, 2)))
    recorder.created += [FakeStock(fit[:4], 2), FakeStock(fit, 5), FakeStock(fit, 2)]
    assert recorder.final() is recorder.created[2]
    recorder.created.pop()
    with pytest.raises(ValueError, match="R fit on the full calibration rows"):
        recorder.final()
    sklearn_side = Recorder(declared_profile(QDA), fit, np.zeros((2, 2)))
    assert sklearn_side(3, n_components=2).__class__ is SklearnPlsHead and sklearn_side.final() is None


def test_a_matching_run_states_its_facts_and_a_passing_row(qda):
    facts = verify(qda, QDA)
    assert facts["status"] == "pass" and facts["confirmed"] is False and facts["attribution"] is None
    row = classification_library_row(qda[2], facts, {"status": "pass"})
    assert (row["name"], row["version"], row["language"], row["status"]) == ("scikit-learn", "1.4.2", "Python",
                                                                          "measured")
    assert row["referenceCheck"] == "pass" and row["externalWarning"] is False
    assert declared_profile(QDA).call in row["symbol"] and "NumPy 1.26.4" in row["note"]
    assert "Unmatched by the mapping" not in row["note"]


def test_a_labelled_difference_without_proof_is_a_plain_failure(qda):
    parts = sealed(QDA, "holdout-1", observation_field="prediction_probabilities", params={"n_components": 2},
                   labels=["cedar", "fir", "fir", "cedar"], field="prediction_probabilities",
                   methods_labels=["cedar", "fir", "oak", "cedar"])
    facts = verify(parts, QDA)
    confirm_differences([facts], True)
    assert facts["status"] == "fail" and facts["confirmed"] is False
    row = classification_library_row(parts[2], facts, {"status": "fail"})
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
    confirm_differences([facts], True)
    assert facts["confirmed"] is True
    row = classification_library_row(parts[2], facts, {"status": "fail", "tolerance": 0.0})
    assert row["referenceCheck"] == "informational" and row["externalWarning"] is True
    assert "Documented external difference" in row["note"] and "R 4.3.3 · MASS 7.3-60" in row["note"]
    assert row["version"] == "2.3-2" and row["language"] == "R"
    # The same labels are no documentation when the argmax rule does not reproduce the Methods labels either.
    wrong = deepcopy(observation)
    wrong["spls_argmax_labels"] = [CLASSES.index(value) for value in stock]
    other = sealed(SPARSE, "sparse-1", observation_field="prediction_labels",
                   params={"n_components": 2, "sparsity_lambda": 0.25}, labels=stock, field=None,
                   methods_labels=methods, observation=wrong)
    unproven = verify(other, SPARSE)
    confirm_differences([unproven], True)
    assert unproven["confirmed"] is False
    # A failing canonical comparison confirms nothing, whatever the attribution says.
    canonical = verify(parts, SPARSE)
    confirm_differences([canonical], False)
    assert canonical["confirmed"] is False


def test_a_passing_stock_splsda_run_states_attribution_without_a_warning(sparse):
    facts = verify(sparse, SPARSE)
    confirm_differences([facts], True)
    assert facts["status"] == "pass" and facts["attribution"]["lda_vs_methods"] == 0 and not facts["confirmed"]
    assert classification_library_row(sparse[2], facts, {"status": "pass"})["referenceCheck"] == "pass"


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
    ("an observation with another field set",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("extra", 1), "observation fields"),
    ("a runtime that declares another dataset",
     lambda p: p[2]["run"]["runtime"].__setitem__("dataset_sha256", "f" * 64), "another dataset"),
    ("another role", lambda p: p[1].__setitem__("role", "reference"), "role, mode or identity"),
    ("another run identity", lambda p: p[1].__setitem__("id", "python-third-party-other"), "unknown third-party run"),
    ("another method's run", lambda p: p[1].__setitem__("id", "python-third-party-spls"), "unknown third-party run"),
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
     "observation fields"),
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
    _rebase_classification_library(QDA, {"id": "case"}, row, record, cpp, 1e-8)
    assert row["referenceCheck"] == "pass" and row["referenceDelta"] == {
        "metric": "Maximum per-class output difference vs the n4m C++ pipeline", "value": 0.0, "tolerance": 1e-8}
    assert row["note"].endswith("Compared with the n4m C++ pipeline run: 0 different labels, "
                                "prediction probabilities max |Δ| 0")
    row, record, cpp = cpp_row(qda, shift=1e-3)
    _rebase_classification_library(QDA, {"id": "case"}, row, record, cpp, 1e-8)
    assert row["referenceCheck"] == "fail" and row["referenceDelta"]["value"] == pytest.approx(1e-3)


def test_a_documented_difference_stays_informational_against_the_cpp_operand_and_keeps_its_numeric_row(sparse):
    record = {**sparse[2], "run": {**sparse[2]["run"], "method": SPARSE}}
    cpp = {"datasetSha256": DATASET, "result": {"outputs": blocks(["cedar", "fir", "fir", "cedar"])}}
    row = {"note": "measured", "externalWarning": True}
    _rebase_classification_library(SPARSE, {"id": "case"}, row, record, cpp, 0.0)
    assert row["referenceCheck"] == "informational" and row["externalWarning"] is True
    assert row["referenceDelta"] == {"metric": "Different predicted class labels vs the n4m C++ pipeline", "value": 1,
                                     "tolerance": 0.0}


@pytest.mark.parametrize("mutate", [
    lambda record, cpp: record["run"].__setitem__("role", "reference"),
    lambda record, cpp: record["run"].__setitem__("method", SPARSE),
    lambda record, cpp: cpp.__setitem__("datasetSha256", "e" * 64),
])
def test_a_library_archive_that_is_not_a_third_party_run_of_the_cpp_scope_is_refused(qda, mutate):
    row, record, cpp = cpp_row(qda)
    mutate(record, cpp)
    with pytest.raises(ValueError, match="not a run of the C\\+\\+ scope's dataset"):
        _rebase_classification_library(QDA, {"id": "case"}, row, record, cpp, 1e-8)


def test_an_independent_equivalence_chain_states_its_facts_stages_and_a_passing_row(hybrid):
    facts = verify(hybrid, QDA)
    assert facts["status"] == "pass" and facts["cpp"]["status"] == "pass" and facts["attribution"] is None
    assert facts["versions"] == {key: VERSIONS[key] for key in ("R", "pls", "scikit-learn", "numpy", "scipy")}
    row = classification_library_row(hybrid[2], facts, {"status": "pass"})
    assert (row["name"], row["version"], row["language"], row["referenceCheck"]) == (
        "scikit-learn", "1.4.2", "Python", "pass")
    assert row["externalWarning"] is False and equivalent_profile(QDA).call == row["symbol"]
    for text in ("Hybrid R to Python chain", "R stage: pls 2.8-5 (R 4.3.3)", "Python stage: scikit-learn 1.4.2 (Python 3.11.14)",
                 "byte for byte"):
        assert text in row["note"]
    assert "Unmatched by the mapping" not in row["note"]


def test_population_covariance_requires_a_passing_moment_control(hybrid):
    profile = next(item for item in PROFILES[QDA] if item.slug == SKLEARN_POPULATION)
    population = sealed(QDA, "holdout-1", observation_field="prediction_probabilities", params={"n_components": 2},
                        labels=["cedar", "fir", "oak", "cedar"], field="prediction_probabilities",
                        profile=profile, shift=0.01)
    facts, moment = verify(population, QDA), verify(hybrid, QDA)
    assert facts["status"] == "fail"
    confirm_differences([facts], canonical_ok=True)
    assert not facts["confirmed"]
    confirm_differences([facts, moment], canonical_ok=True)
    assert facts["confirmed"] and "n_k - 1" in facts["confirmation"]["cause"]
    population[2]["run"]["runtime"]["reference_versions"]["scikit-learn"] = "1.4.2"
    with pytest.raises(ValueError, match="package versions"):
        verify(population, QDA)


def test_the_mgcv_baseline_chain_is_a_pure_r_row_with_its_own_package_identity(mgcv):
    facts = verify(mgcv, LOGISTIC)
    assert facts["status"] == "pass"
    row = classification_library_row(mgcv[2], facts, {"status": "pass"})
    assert (row["name"], row["version"], row["language"]) == ("mgcv", "1.9-3", "R")
    assert "Hybrid" not in row["note"] and "R stage: pls 2.8-5" in row["note"] and "R stage: mgcv 1.9-3" in row["note"]


def test_the_spls_chain_with_the_methods_rule_is_an_r_row_that_does_not_borrow_the_splsda_attribution(spls_argmax):
    facts = verify(spls_argmax, SPARSE)
    assert facts["status"] == "pass" and facts["attribution"] is None and facts["versions"] == {
        "R": "4.3.3", "spls": "2.3-2"}
    row = classification_library_row(spls_argmax[2], facts, {"status": "pass"})
    assert (row["name"], row["language"], row["version"]) == ("spls", "R", "2.3-2")
    assert "spls::spls(" in row["symbol"] and "MASS" not in row["note"]


EQUIVALENCE_MUTATIONS = [
    ("a direct run that produced other bytes",
     lambda p: p[2]["run"]["runtime"].__setitem__("direct_outputs_sha256", "0" * 64), "direct run did not produce"),
    ("no direct run digest", lambda p: p[2]["run"]["runtime"].pop("direct_outputs_sha256"), "direct run did not produce"),
    ("no C++ comparison", lambda p: p[0]["comparisons"].pop(), "recorded comparisons"),
    ("another C++ archive", lambda p: p[0]["comparisons"][2].__setitem__("cpp_reference_archive_sha256", "0" * 64),
     "recorded third_party_vs_cpp_reference differs"),
    ("a loosened C++ tolerance", lambda p: p[0]["comparisons"][2].__setitem__("tolerance", 1e-3),
     "recorded third_party_vs_cpp_reference differs"),
    ("a C++ run of another dataset", lambda p: p[5].__setitem__("datasetSha256", "e" * 64), r"C\+\+ pipeline reference"),
    ("a C++ run of another method", lambda p: p[5]["run"].__setitem__("method", LDA), r"C\+\+ pipeline reference"),
    ("another case id", lambda p: p[0].__setitem__("id", "holdout-1-third-party"), "role, mode or identity"),
    ("an R version missing", lambda p: p[2]["run"]["runtime"]["reference_versions"].pop("R"), "package versions"),
    ("the pls version missing", lambda p: p[2]["run"]["runtime"]["reference_versions"].pop("pls"), "package versions"),
    ("a recipe that drops the stages",
     lambda p: p[2]["recipe"]["pipeline"][1]["external"].pop("stages"), "recipe is not the portable recipe"),
    ("another pls call", lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("simpls_call", "x"),
     "pls call"),
]


@pytest.mark.parametrize("name, mutate, message", EQUIVALENCE_MUTATIONS, ids=[item[0] for item in EQUIVALENCE_MUTATIONS])
def test_an_equivalence_run_that_is_not_what_it_claims_is_refused(hybrid, name, mutate, message):
    mutate(hybrid)
    with pytest.raises(ValueError, match=message):
        verify(hybrid, QDA)


def test_an_equivalence_run_without_the_cpp_reference_is_refused(hybrid):
    control, run, record, portable, reference, _ = hybrid
    with pytest.raises(ValueError, match="C\\+\\+ pipeline reference"):
        verify_classification_library_run("case", QDA, control, run, record, portable, reference, TOLERANCE, PORTABLE_SHA,
                               REFERENCE_SHA)


MGCV_MUTATIONS = [
    ("a score residual above the guard",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("kkt_residual", 1e-3), "did not converge"),
    ("a design residual above the guard",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("design_residual", 1e-6), "did not converge"),
    ("a link recomputation above the guard",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("link_recompute_residual", 1e-6),
     "did not converge"),
    ("a solver that hit its iteration cap",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("iterations", RPlsMgcvBaseline.MAXIT),
     "did not converge"),
    ("a non finite residual",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("kkt_residual", float("nan")),
     "did not converge"),
    ("a missing residual", lambda p: p[2]["run"]["runtime"]["third_party_observation"].pop("kkt_residual"),
     "observation fields"),
]


@pytest.mark.parametrize("name, mutate, message", MGCV_MUTATIONS, ids=[item[0] for item in MGCV_MUTATIONS])
def test_an_mgcv_fit_whose_score_equations_do_not_hold_is_refused(mgcv, name, mutate, message):
    mutate(mgcv)
    with pytest.raises(ValueError, match=message):
        verify(mgcv, LOGISTIC)


SPLS_MUTATIONS = [
    ("another K", lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("K", 3),
     "K, eta and active set"),
    ("another eta", lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("eta", "0.5"),
     "K, eta and active set"),
    ("an unsorted active set",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("active_set", [4, 1, 7]),
     "K, eta and active set"),
    ("an active count that is not the set size",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("active_variables", 5),
     "K, eta and active set"),
    ("an empty active set", lambda p: p[2]["run"]["runtime"]["third_party_observation"].update(
        active_set=[], active_variables=0), "K, eta and active set"),
    ("the splsda labels field in a spls receipt",
     lambda p: p[2]["run"]["runtime"]["third_party_observation"].__setitem__("lda_labels", [0, 1, 2, 0]),
     "observation fields"),
]


@pytest.mark.parametrize("name, mutate, message", SPLS_MUTATIONS, ids=[item[0] for item in SPLS_MUTATIONS])
def test_a_spls_receipt_that_does_not_match_the_recipe_is_refused(spls_argmax, name, mutate, message):
    mutate(spls_argmax)
    with pytest.raises(ValueError, match=message):
        verify(spls_argmax, SPARSE)


def failing_declared(method, *, observation_field, field, params):
    """A declared composition that differs from the canonical output, and the passing equivalence chain of its scope."""
    methods = ["cedar", "fir", "oak", "cedar"]
    declared = sealed(method, "holdout-1", observation_field=observation_field, params=params, labels=methods,
                      field=field, shift=0.2 if field else 0.0, methods_labels=methods)
    chain = sealed(method, "holdout-1", observation_field=observation_field, params=params, labels=methods, field=field,
                   methods_labels=methods, profile=equivalent_profile(method))
    return verify(declared, method), verify(chain, method), declared, chain


def test_a_failing_composition_is_a_confirmed_external_warning_when_the_independent_chain_reproduces_the_scope():
    declared, chain, parts, _ = failing_declared(QDA, observation_field="prediction_probabilities",
                                                 field="prediction_probabilities", params={"n_components": 2})
    assert declared["status"] == "fail" and chain["status"] == "pass"
    confirm_differences([declared, chain], True)
    assert declared["confirmed"] is True and chain["confirmed"] is False
    assert declared["confirmation"]["chains"][0]["run"] == chain["run"]
    delta = {"metric": "Maximum per-class output difference vs the portable pipeline", "value": 0.2, "tolerance": TOLERANCE}
    row = classification_library_row(parts[2], declared, delta)
    assert row["referenceCheck"] == "informational" and row["externalWarning"] is True
    assert row["referenceDelta"] == delta and row["referenceDelta"]["tolerance"] == TOLERANCE
    assert "Documented external difference" in row["note"] and "NIPALS" in row["note"]
    assert chain["profile"].run_id in row["note"] and "max |Δ| 0" in row["note"]


@pytest.mark.parametrize("name, change", [
    ("a failing independent chain", lambda declared, chain: chain.__setitem__("status", "fail")),
    ("a missing independent chain", lambda declared, chain: None),
])
def test_a_failing_composition_stays_a_failure_without_a_passing_independent_chain(name, change):
    declared, chain, _, _ = failing_declared(QDA, observation_field="prediction_probabilities",
                                             field="prediction_probabilities", params={"n_components": 2})
    change(declared, chain)
    rows = [declared] if name == "a missing independent chain" else [declared, chain]
    confirm_differences(rows, True)
    assert declared["confirmed"] is False


def test_a_failing_canonical_comparison_cannot_be_concealed_by_a_confirmed_difference():
    declared, chain, parts, _ = failing_declared(QDA, observation_field="prediction_probabilities",
                                                 field="prediction_probabilities", params={"n_components": 2})
    confirm_differences([declared, chain], False)
    assert declared["confirmed"] is False
    row = classification_library_row(parts[2], declared, {"status": "fail"})
    assert row["referenceCheck"] == "fail" and row["externalWarning"] is False and "Unmatched by the mapping" in row["note"]


def test_the_logistic_penalty_difference_is_confirmed_by_the_mgcv_chain_and_stays_a_different_package():
    declared, chain, parts, chain_parts = failing_declared(
        LOGISTIC, observation_field="decision_scores", field="decision_scores", params={"n_components": 2})
    confirm_differences([declared, chain], True)
    assert declared["confirmed"] is True and "baseline class" in declared["profile"].differences[1]
    keep = classification_library_row(parts[2], declared, {"status": "fail"})
    closing = classification_library_row(chain_parts[2], chain, {"status": "pass"})
    assert (keep["name"], keep["language"]) == ("scikit-learn", "Python")
    assert (closing["name"], closing["language"]) == ("mgcv", "R")


def test_a_passing_composition_is_never_marked_as_a_difference(qda, hybrid):
    declared, chain = verify(qda, QDA), verify(hybrid, QDA)
    confirm_differences([declared, chain], True)
    assert declared["confirmed"] is False and chain["confirmed"] is False


def test_the_stock_splsda_attribution_and_the_spls_chain_both_have_to_hold_when_the_chain_is_present():
    methods = ["cedar", "fir", "oak", "cedar"]
    stock = ["cedar", "oak", "oak", "cedar"]
    params = {"n_components": 2, "sparsity_lambda": 0.25}
    observation = {"call": splsda_call(params), "active_variables": 5,
                   "lda_labels": [CLASSES.index(value) for value in stock],
                   "spls_argmax_labels": [CLASSES.index(value) for value in methods]}
    declared = verify(sealed(SPARSE, "sparse-1", observation_field="prediction_labels", params=params, labels=stock,
                             field=None, methods_labels=methods, observation=observation), SPARSE)
    chain = verify(sealed(SPARSE, "sparse-1", observation_field="prediction_labels", params=params, labels=methods,
                          field=None, profile=equivalent_profile(SPARSE)), SPARSE)
    confirm_differences([declared, chain], True)
    assert declared["confirmed"] is True and declared["confirmation"]["chains"][0]["run"] == chain["run"]
    chain["status"] = "fail"
    confirm_differences([declared, chain], True)
    assert declared["confirmed"] is False


class FakeAdapter:
    receipt = None

    def __init__(self, values):
        self.values, self.fitted = np.asarray(values, dtype=float), None

    def fit(self, X, Y, *, y_labels, **_):
        self.fitted = (np.asarray(X).shape, np.asarray(Y).shape, list(y_labels))

    def predict(self, X):
        assert np.asarray(X).shape[0] == len(self.values)
        return self.values


def test_the_direct_run_builds_the_blocks_the_sdk_graph_builds(monkeypatch):
    scores = [[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5], [0.5, 0.25, 0.25]]
    adapters = []
    monkeypatch.setattr(third, "build_adapter", lambda profile, n_classes, params: adapters.append(
        FakeAdapter(scores)) or adapters[-1])
    chain = equivalent_profile(QDA)
    blocks_out = direct_blocks(chain, DATA, {"n_components": 2}, "prediction_probabilities")
    assert blocks_out == blocks(["cedar", "fir", "oak", "cedar"], "prediction_probabilities")
    assert adapters[0].fitted == ((9, 3), (9, 3), [0, 1, 2] * 3)
    assert direct_blocks(chain, DATA, {"n_components": 2}, "prediction_labels") == blocks(["cedar", "fir", "oak", "cedar"])


def test_direct_r_reference_admits_the_package_versions_observed_at_prediction(monkeypatch):
    versions = {"R": "4.3.3", "pls": "2.8-5", "mgcv": "1.9-3"}

    class RemoteReference(FakeAdapter):
        def predict(self, X):
            self.receipt = versions
            return super().predict(X)

    profile = equivalent_profile(LOGISTIC)
    monkeypatch.setattr(third, "build_adapter", lambda *_: RemoteReference(np.eye(3)[[0, 1, 2, 0]]))
    result = direct_blocks(profile, DATA, {"n_components": 2}, "prediction_labels", expected_versions=versions)
    assert result == blocks(["cedar", "fir", "oak", "cedar"])
    with pytest.raises(ValueError, match="The selected reference used"):
        direct_blocks(profile, DATA, {"n_components": 2}, "prediction_labels",
                      expected_versions={**versions, "mgcv": "1.9-2"})


def test_the_output_digest_is_the_canonical_digest_of_the_blocks():
    first = blocks(["cedar", "fir", "oak", "cedar"], "decision_scores")
    reordered = [{key: block[key] for key in sorted(block, reverse=True)} for block in first]
    assert outputs_sha256(first) == outputs_sha256(reordered) and len(outputs_sha256(first)) == 64
    changed = deepcopy(first)
    changed[1]["values"][0][0] += 1e-15
    assert outputs_sha256(changed) != outputs_sha256(first)
    relabelled = deepcopy(first)
    relabelled[0]["values"][0] = "fir"
    assert outputs_sha256(relabelled) != outputs_sha256(first)
    # A reader that writes an integral float as an integer must not change the digest of the same values.
    integral = deepcopy(first)
    integral[1]["values"][1] = [0, *integral[1]["values"][1][1:]]
    first[1]["values"][1] = [0.0, *first[1]["values"][1][1:]]
    assert outputs_sha256(integral) == outputs_sha256(first)


def test_the_identity_and_observation_of_a_chain_come_from_its_own_process_receipt(monkeypatch):
    monkeypatch.setattr(third, "python_identity", lambda: {key: VERSIONS[key] for key in ("scikit-learn", "numpy", "scipy")})
    receipt = {"R": "4.3.3", "pls": "2.8-5", "mgcv": "1.9-3", "simpls_call": SIMPLS_CALL_TEXT.format(k=2),
               "iterations": 15, "design_residual": 0, "kkt_residual": 1e-15, "link_recompute_residual": 1e-16,
               "evaluated_rows": 9}
    chain = equivalent_profile(LOGISTIC)
    assert identity_of(chain, receipt) == {"R": "4.3.3", "pls": "2.8-5", "mgcv": "1.9-3"}
    observed = observation_of(chain, receipt)
    assert set(observed) == third.OBSERVATION_KEYS[MGCV_LOGISTIC] and "evaluated_rows" not in observed
    assert observed["call"] == chain.call
    hybrid_identity = identity_of(equivalent_profile(LDA), {"R": "4.3.3", "pls": "2.8-5"})
    assert hybrid_identity["R"] == "4.3.3" and set(hybrid_identity) == {"R", "pls", "scikit-learn", "numpy", "scipy"}
    assert "Python" not in identity_of(declared_profile(LDA), None)


def test_the_recorder_builds_the_adapter_of_each_profile_and_requires_an_r_receipt_for_r_chains():
    fit = np.arange(12.0).reshape(6, 2)
    kinds = {(LDA, HYBRID_LDA): RPlsSklearnHead, (QDA, HYBRID_LDA): RPlsSklearnHead,
             (LOGISTIC, MGCV_LOGISTIC): RPlsMgcvBaseline, (SPARSE, SPLS_ARGMAX): RSplsArgmax}
    for (method, slug), adapter_type in kinds.items():
        (profile,) = (item for item in PROFILES[method] if item.slug == slug)
        recorder = Recorder(profile, fit, np.zeros((2, 2)))
        adapter = recorder(3, n_components=2, sparsity_lambda=0.25)
        assert type(adapter) is adapter_type and adapter.method == method
        with pytest.raises(ValueError, match="R fit on the full calibration rows"):
            recorder.final()
        recorder.created = [FakeStock(fit, 2)]
        assert recorder.final() is recorder.created[0]
    assert type(build_adapter(declared_profile(LOGISTIC), 3, {"n_components": 2})) is SklearnPlsHead
    assert type(build_adapter(declared_profile(SPARSE), 3, {"n_components": 2, "sparsity_lambda": 0.1})
                ).__name__ == "StockSplsda"


def test_the_r_chains_refuse_another_method_a_missing_class_and_too_few_classes():
    with pytest.raises(ValueError, match="no R pls -> scikit-learn head chain"):
        RPlsSklearnHead(LOGISTIC, 2, 3)
    with pytest.raises(ValueError, match="no R pls -> mgcv chain"):
        RPlsMgcvBaseline(QDA, 2, 3)
    with pytest.raises(ValueError, match="at least three classes"):
        RPlsMgcvBaseline(LOGISTIC, 2, 2)
    with pytest.raises(ValueError, match="no R spls chain"):
        RSplsArgmax(LDA, 2, 3, 0.25)
    with pytest.raises(ValueError, match="three or more"):
        RSplsArgmax(SPARSE, 2, 2, 0.25)
    x, labels = synthetic_rows()
    adapter = RPlsSklearnHead(LDA, 2, 4)
    with pytest.raises(ValueError, match="every class code"):
        adapter.fit(x, np.eye(4)[labels], y_labels=labels)


def newton_baseline_multinomial(scores, labels, penalty, classes):
    """Independent Newton solution of the Methods objective: baseline class 0, free intercepts, ridge on the slopes."""
    design = np.column_stack([np.ones(len(scores)), scores])
    width = design.shape[1]
    beta = np.zeros((classes - 1, width))
    ridge = np.diag([0.0] + [penalty] * (width - 1))
    for _ in range(60):
        eta = np.column_stack([np.zeros(len(scores)), design @ beta.T])
        eta -= eta.max(axis=1, keepdims=True)
        p = np.exp(eta)
        p /= p.sum(axis=1, keepdims=True)
        gradient = np.concatenate([design.T @ (p[:, c] - (labels == c)) + ridge @ beta[c - 1] for c in range(1, classes)])
        hessian = np.zeros((width * (classes - 1), width * (classes - 1)))
        for a in range(1, classes):
            for b in range(1, classes):
                weight = p[:, a] * ((a == b) - p[:, b])
                hessian[(a - 1) * width:a * width, (b - 1) * width:b * width] = design.T @ (design * weight[:, None]) + (
                    ridge if a == b else 0.0)
        beta = beta - np.linalg.solve(hessian, gradient).reshape(classes - 1, width)
    return beta


def test_the_score_equation_residual_vanishes_only_at_the_baseline_class_objective_minimum():
    x, labels = synthetic_rows(noise=1.5)
    scores = x[:, :2] / np.linalg.norm(x[:, :2], axis=0)
    beta = newton_baseline_multinomial(scores, labels, third.SLOPE_PENALTY, 3)
    assert third._baseline_score_residuals(scores, labels, beta) < 1e-10
    moved = beta.copy()
    moved[0, 1] += 1e-3
    assert third._baseline_score_residuals(scores, labels, moved) > 1e-5
    # The intercept is free: penalizing it (as nnet::multinom does) moves the optimum off the Methods objective.
    shifted = beta.copy()
    shifted[:, 0] *= 0.99
    assert third._baseline_score_residuals(scores, labels, shifted) > 1e-4


def r_has(*packages):
    import subprocess
    from pathlib import Path

    if not Path(third.RSCRIPT).exists():
        return False
    code = "; ".join(f"stopifnot(requireNamespace('{name}', quietly=TRUE))" for name in (*packages, "jsonlite"))
    done = subprocess.run([third.RSCRIPT, "--vanilla", "-e", code], capture_output=True, env=third.R_ENV, check=False)
    return done.returncode == 0


needs_pls = pytest.mark.skipif(not r_has("pls"), reason="R with pls and jsonlite is not available")
needs_mgcv = pytest.mark.skipif(not r_has("pls", "mgcv"), reason="R with pls and mgcv is not available")
needs_spls = pytest.mark.skipif(not r_has("spls"), reason="R with spls is not available")


@needs_pls
def test_the_r_simpls_scores_with_a_scikit_learn_head_equal_the_nipals_composition_at_one_component():
    pytest.importorskip("sklearn")
    x, labels = synthetic_rows()
    for method in (LDA, QDA):
        chain = RPlsSklearnHead(method, 1, 3)
        chain.fit(x, np.eye(3)[labels], y_labels=labels)
        got = chain.predict(x[::3])
        composition = SklearnPlsHead(method, 1, 3)
        composition.fit(x, np.eye(3)[labels], y_labels=labels)
        # One component: NIPALS and SIMPLS span the same latent space.
        assert np.max(np.abs(got - composition.predict(x[::3]))) < 1e-8
        assert chain.receipt["pls"] and chain.receipt["R"] and chain.receipt["evaluated_rows"] == 12
        assert chain.receipt["simpls_call"] == SIMPLS_CALL_TEXT.format(k=1)


@needs_mgcv
def test_the_mgcv_baseline_chain_reaches_the_minimum_of_the_methods_objective_on_the_r_scores():
    x, labels = synthetic_rows(noise=1.5)
    chain = RPlsMgcvBaseline(LOGISTIC, 2, 3)
    chain.fit(x, np.eye(3)[labels], y_labels=labels)
    got = chain.predict(x[::4])
    outputs, _ = chain._scores(x[::4])
    beta = newton_baseline_multinomial(outputs["T"], labels, third.SLOPE_PENALTY, 3)
    expected = np.column_stack([np.zeros(9), np.column_stack([np.ones(9), outputs["TE"]]) @ beta.T])
    assert np.max(np.abs(got - expected)) < 1e-8 and np.all(got[:, 0] == 0.0)
    assert chain.receipt["kkt_residual"] < third.KKT_LIMIT and chain.receipt["design_residual"] == 0
    assert chain.receipt["iterations"] < RPlsMgcvBaseline.MAXIT and chain.receipt["mgcv"]


@needs_spls
def test_the_spls_chain_returns_the_fitted_responses_and_records_its_active_set():
    rng = np.random.default_rng(3)
    labels = np.repeat([0, 1, 2], 14)
    x = rng.normal(size=(42, 10))
    x[:, 0] += 2.5 * (labels == 1)
    x[:, 1] -= 2.5 * (labels == 2)
    chain = RSplsArgmax(SPARSE, 2, 3, 0.5)
    chain.fit(x, np.eye(3)[labels], y_labels=labels)
    fitted = chain.predict(x[:7])
    assert fitted.shape == (7, 3) and np.all(np.isfinite(fitted))
    receipt = chain.receipt
    assert receipt["K"] == 2 and float(receipt["eta"]) == 0.5 and receipt["spls"] and receipt["evaluated_rows"] == 7
    assert receipt["active_variables"] == len(receipt["active_set"]) > 0
    assert 1 in receipt["active_set"] and receipt["active_set"] == sorted(set(receipt["active_set"]))


class FakeSlowFit(FakeStock):
    def assert_converged(self):
        raise RuntimeError("the archived mgcv fit's score equations hold only to 1e-9")


def test_the_archived_fit_must_satisfy_the_score_equations_but_a_stalled_fold_fit_is_not_archived():
    fit = np.arange(12.0).reshape(6, 2)
    (profile,) = (item for item in PROFILES[LOGISTIC] if item.equivalent)
    recorder = Recorder(profile, fit, np.zeros((2, 2)))
    recorder.created = [FakeSlowFit(fit[:4], 2), FakeStock(fit, 2)]
    assert recorder.final() is recorder.created[1]
    recorder.created = [FakeSlowFit(fit, 2)]
    with pytest.raises(RuntimeError, match="score equations hold only"):
        recorder.final()


@needs_mgcv
def test_a_fit_whose_score_equations_hold_only_to_the_gross_limit_is_refused_as_the_archived_fit(monkeypatch):
    x, labels = synthetic_rows(noise=1.5)
    chain = RPlsMgcvBaseline(LOGISTIC, 2, 3)
    chain.fit(x, np.eye(3)[labels], y_labels=labels)
    chain.predict(x[::4])
    chain.assert_converged()
    chain.receipt["kkt_residual"] = 5e-12
    chain.assert_converged()
    chain.receipt["kkt_residual"] = 1e-9
    with pytest.raises(RuntimeError, match="score equations hold only"):
        chain.assert_converged()
    monkeypatch.setattr(third, "KKT_GROSS", 0.0)
    with pytest.raises(RuntimeError, match="not converged"):
        chain.predict(x[::4])
