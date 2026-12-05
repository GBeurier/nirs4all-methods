"""Two SDK scopes are one analysis only when their sealed archives prove it."""

from __future__ import annotations

import copy

import pytest

from benchmarks.cross_binding.scope_identity import (
    DISTINCT,
    SAME,
    UNPROVEN,
    Side,
    compare_scopes,
    partition,
)

DATASET = "1" * 64
LIBRARY = "2" * 64
REFERENCE = {"name": "scikit-learn", "language": "Python", "symbol": "PLSRegression", "version": "1.4.2",
             "score": {"metric": "Held-out RMSE", "value": 0.5}, "note": "recorded by one run"}
OWNER = {"language": "Python", "engine": "legacy",
         "pipeline": [{"operator": "n4m.roles.PLS", "params": {"n_components": 2}}]}
EXTERNAL = {"language": "Python",
            "pipeline": [{"operator": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 2}}]}


def result(values=(1.0, 2.0), ids=("a", "b")):
    return {"outputs": [{"name": "prediction", "sample_ids": list(ids), "values": [[value] for value in values]}]}


def sealed(role, **fields):
    """A sealed archive record; ``fields`` replace record members, ``runtime`` extends the runtime."""
    owner = role == "binding"
    runtime = {"sdk": "nirs4all", "native_library_sha256": LIBRARY, "library_revision": "r" * 40} if owner else {
        "numpy": "2.0.0", "scikit_learn": "1.4.2"}
    runtime.update(fields.pop("runtime", {}))
    record = {"run": {"method": "m", "role": role, "mode": "in-n4a", "runtime": runtime},
              "recipe": copy.deepcopy(OWNER if owner else EXTERNAL), "result": result(),
              "datasetSha256": DATASET, "sha256": fields.pop("sha", role[0] * 64)}
    record.update(fields)
    return record


def scope(identifier="a", native=None, reference=None, **fields):
    fields = {"method": "m", "operation": "prediction", "qualifying": True, "verdict": "pass", "reviewed_limit": None,
              "tolerance": 1e-8, "displayed_reference": copy.deepcopy(REFERENCE), **fields}
    return Side(id=identifier, native=native if native is not None else sealed("binding", sha=identifier + "n"),
                reference=reference if reference is not None else sealed("reference", sha=identifier + "r"), **fields)


def verdict(left, right):
    return compare_scopes(left, right)


def test_the_same_recording_of_one_analysis_is_the_same_scope_and_the_proof_is_recorded():
    check = verdict(scope("a"), scope("b", displayed_reference={**REFERENCE, "score": None, "note": "another note"}))
    assert check["status"] == SAME and "differs" not in check
    basis = check["basis"]
    assert basis["dataset_sha256"] == DATASET and basis["owner_recipe"]["learner"] == "n4m.roles.PLS"
    assert basis["reference"]["version"] == "1.4.2" and basis["methods_library_sha256"] == LIBRARY
    assert basis["outputs"]["primary"] == {"status": "pass", "outputs": 1, "max_abs": 0.0, "bit_identical": True}
    assert basis["primary_archives"] == ["an", "bn"] and basis["reference_archives"] == ["ar", "br"]


def test_outputs_inside_the_scope_tolerance_are_the_same_analysis_but_never_read_as_bit_identical():
    check = verdict(scope("a"), scope("b", native=sealed("binding", result=result((1.0 + 1e-10, 2.0)))))
    assert check["status"] == SAME
    assert check["basis"]["outputs"]["primary"]["bit_identical"] is False
    assert 0 < check["basis"]["outputs"]["primary"]["max_abs"] < 1e-9


@pytest.mark.parametrize("name, right", [
    ("dataset bytes", {"native": sealed("binding", datasetSha256="3" * 64), "reference": sealed(
        "reference", datasetSha256="3" * 64)}),
    ("owner parameters", {"native": sealed("binding", recipe={**OWNER, "pipeline": [{
        "operator": "n4m.roles.PLS", "params": {"n_components": 3}}]})}),
    ("owner algorithm", {"native": sealed("binding", recipe={**OWNER, "pipeline": [{
        "operator": "n4m.roles.PCR", "params": {"n_components": 2}}]})}),
    ("reference callable", {"reference": sealed("reference", recipe={**EXTERNAL, "pipeline": [{
        "operator": "sklearn.linear_model.Ridge", "params": {}}]})}),
    ("reference parameters", {"reference": sealed("reference", recipe={**EXTERNAL, "pipeline": [{
        "operator": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 3}}]})}),
    ("displayed reference version", {"displayed_reference": {**REFERENCE, "version": "1.5.0"}}),
    ("displayed reference language", {"displayed_reference": {**REFERENCE, "language": "R"}}),
    ("conflicting reference pin", {"reference": sealed("reference", runtime={"scikit_learn": "1.9.1"})}),
    ("held-out identity", {"native": sealed("binding", result=result(ids=("a", "c"))),
                               "reference": sealed("reference", result=result(ids=("a", "c")))}),
    ("primary outputs", {"native": sealed("binding", result=result((1.0, 2.5)))}),
    ("reference outputs", {"reference": sealed("reference", result=result((1.0, 2.5)))}),
    ("operation", {"operation": "folds"}),
    ("verdict", {"verdict": "fail"}),
    ("reviewed limit", {"reviewed_limit": "a reviewed limit"}),
    ("tolerance", {"tolerance": 1e-6}),
    ("exploratory scope", {"qualifying": False}),
    ("methods library", {"native": sealed("binding", runtime={"native_library_sha256": "4" * 64})}),
    ("methods revision", {"native": sealed("binding", runtime={"library_revision": "9" * 40})}),
    ("effective inputs", {"native": sealed("binding", runtime={"effective_input_sha256": {"X": "5" * 64}})}),
    ("role", {"native": sealed("methods")}),
])
def test_a_recorded_difference_in_any_provenance_field_makes_the_scopes_distinct(name, right):
    left = scope("a", native=sealed("binding", runtime={"effective_input_sha256": {"X": "6" * 64}})
                 if name == "effective inputs" else None)
    check = verdict(left, scope("b", **right))
    assert check["status"] == DISTINCT, (name, check)
    assert check["differs"], name


def test_a_suffix_or_a_shared_dataset_alone_never_qualifies():
    # Same dataset digest and the conventional suffix, but another owner recipe and another reference.
    twin = scope("a-matched-routes", native=sealed("binding", recipe={**OWNER, "pipeline": [{
        "operator": "n4m.roles.PLS", "params": {"n_components": 5}}]}),
        reference=sealed("reference", recipe={**EXTERNAL, "pipeline": [{
            "operator": "r_reference.PLS", "params": {}}]}))
    found = partition({"a": scope("a"), twin.id: twin})
    assert found["groups"] == [] and len(found["refused"]) == 1 and found["refused"][0]["status"] == DISTINCT
    # The suffix with another dataset is not even a candidate.
    other = scope("a-matched-routes", native=sealed("binding", datasetSha256="3" * 64))
    assert partition({"a": scope("a"), other.id: other}) == {"groups": [], "proofs": [], "refused": [],
                                                              "ambiguous": []}


def classified(labels=("cedar", "fir"), scores=None, ids=("a", "b")):
    """A classifier result: predicted class labels, then optional per-class score fields by name."""
    classes = ["cedar", "fir", "spruce"]
    outputs = [{"name": "prediction_labels", "sample_ids": list(ids), "classes": classes, "values": list(labels)}]
    for name, offset in (scores or {}).items():
        outputs.append({"name": name, "sample_ids": list(ids), "classes": classes,
                        "values": [[0.5 + offset, 0.25, 0.25], [0.25, 0.5 + offset, 0.25]]})
    return {"outputs": outputs}


def classifier_scope(identifier, **result_kwargs):
    return scope(identifier, native=sealed("binding", sha=identifier + "n", result=classified(**result_kwargs)),
                 reference=sealed("reference", sha=identifier + "r", result=classified(**result_kwargs)), tolerance=0.0,
                 operation="classification")


def test_class_labels_are_compared_exactly_and_never_read_as_numbers():
    scores = {"decision_scores": 0.0}
    check = verdict(classifier_scope("a", scores=scores), classifier_scope("b", scores=scores))
    assert check["status"] == SAME
    assert check["basis"]["outputs"]["primary"] == {"status": "pass", "outputs": 2, "max_abs": 0.0,
                                                    "bit_identical": True}
    other = verdict(classifier_scope("a", scores=scores), classifier_scope("b", labels=("cedar", "spruce"),
                                                                           scores=scores))
    assert other["status"] == DISTINCT
    assert any("primary outputs differ beyond 0" in reason for reason in other["differs"])


def test_class_labels_with_another_class_order_are_not_the_same_predictions():
    reordered = classified()
    reordered["outputs"][0]["classes"] = ["fir", "cedar", "spruce"]
    check = verdict(classifier_scope("a"), scope("b", native=sealed("binding", result=reordered),
                                                 reference=sealed("reference", result=reordered), tolerance=0.0,
                                                 operation="classification"))
    assert check["status"] == DISTINCT and "the primary outputs are not the same predictions" in check["differs"][0]


def test_a_score_field_only_one_recording_captured_is_listed_and_never_credited():
    check = verdict(classifier_scope("a", scores={"decision_scores": 0.0}),
                    classifier_scope("b", scores={"decision_scores": 0.0, "prediction_probabilities": 0.0}))
    assert check["status"] == SAME
    assert check["basis"]["outputs"]["primary"]["outputs"] == 2
    assert check["basis"]["outputs"]["primary"]["one_sided"] == ["prediction_probabilities"]
    assert check["basis"]["recorded_by_one_archive_only"] == [
        "primary output prediction_probabilities", "reference output prediction_probabilities"]


def test_a_shared_score_field_that_differs_keeps_the_scopes_distinct_beside_a_one_sided_field():
    check = verdict(classifier_scope("a", scores={"decision_scores": 0.0}),
                    classifier_scope("b", scores={"decision_scores": 0.125, "prediction_probabilities": 0.0}))
    assert check["status"] == DISTINCT and "the primary outputs differ beyond 0" in check["differs"]


def test_archives_that_each_hold_an_output_the_other_lacks_are_not_the_same_predictions():
    check = verdict(classifier_scope("a", scores={"decision_scores": 0.0}),
                    classifier_scope("b", scores={"prediction_probabilities": 0.0}))
    assert check["status"] == DISTINCT
    assert "each archive holds outputs the other does not" in check["differs"][0]


def _distinct_outputs(left, right, reason):
    check = verdict(left, right)
    assert check["status"] == DISTINCT, check
    assert any(reason in item for item in check["differs"]), check["differs"]


def test_another_operation_never_pairs_outputs_by_name_so_an_extra_output_is_another_result():
    extra = result()
    extra["outputs"].append({"name": "decision_scores", "sample_ids": ["a", "b"], "values": [[0.5], [0.25]]})
    _distinct_outputs(scope("a"), scope("b", native=sealed("binding", result=extra)), "different number of outputs")
    # An output named like an optional class field is optional for a classifier scope only, never for this operation.
    named = classified(scores={"decision_scores": 0.0})
    _distinct_outputs(
        scope("a", native=sealed("binding", result=classified()), reference=sealed("reference", result=classified()),
              tolerance=0.0),
        scope("b", native=sealed("binding", result=named), reference=sealed("reference", result=named), tolerance=0.0),
        "different number of outputs")


def test_another_operation_keeps_outputs_of_one_name_apart_by_position():
    def twice(first, second):
        return {"outputs": [{"name": "fold", "sample_ids": ["a", "b"], "values": first},
                            {"name": "fold", "sample_ids": ["a", "b"], "values": second}]}

    left, right = twice([[1.0], [2.0]], [[3.0], [4.0]]), twice([[9.0], [2.0]], [[3.0], [4.0]])
    _distinct_outputs(scope("a", native=sealed("binding", result=left)),
                      scope("b", native=sealed("binding", result=right)), "primary outputs differ beyond")
    same = verdict(scope("a", native=sealed("binding", result=left)), scope("b", native=sealed("binding", result=left)))
    assert same["status"] == SAME and same["basis"]["outputs"]["primary"]["outputs"] == 2


def test_a_classifier_archive_never_records_one_output_name_twice():
    doubled = classified(scores={"decision_scores": 0.0})
    doubled["outputs"].append(copy.deepcopy(doubled["outputs"][1]))
    doubled["outputs"][2]["values"][0][0] = 0.75
    other = classified(scores={"decision_scores": 0.0})
    _distinct_outputs(scope("a", native=sealed("binding", result=doubled), reference=sealed("reference", result=other),
                            tolerance=0.0, operation="classification"),
                      classifier_scope("b", scores={"decision_scores": 0.0}), "the first archive records decision_scores twice")


@pytest.mark.parametrize("name, mutate, reason", [
    ("an output that is no classifier field",
     lambda result: result["outputs"].append({"name": "prediction", "sample_ids": ["a", "b"], "values": [1.0, 2.0]}),
     "prediction, which is not a classifier output"),
    ("no predicted labels", lambda result: result["outputs"].pop(0), "records no predicted class labels"),
    ("a field of other samples", lambda result: result["outputs"][1].update(sample_ids=["a", "c"]),
     "not for the labels' samples and class order"),
    ("a field of another class order", lambda result: result["outputs"][1].update(classes=["fir", "cedar", "spruce"]),
     "not for the labels' samples and class order"),
])
def test_a_classifier_field_beyond_the_labels_and_the_optional_class_fields_is_refused(name, mutate, reason):
    changed = classified(scores={"decision_scores": 0.0})
    mutate(changed)
    _distinct_outputs(scope("a", native=sealed("binding", result=changed), reference=sealed("reference", result=changed),
                            tolerance=0.0, operation="classification"),
                      classifier_scope("b", scores={"decision_scores": 0.0}), reason)


def test_sixteen_raw_classifier_scopes_fold_into_eight_experiments_without_crediting_a_one_sided_field():
    # Per experiment: the earlier recording holds the declared field, the matched recording every exposed field.
    scopes = {}
    for experiment in range(8):
        data = DATASET[:-1] + str(experiment)
        scores = {"decision_scores": 0.0, "prediction_probabilities": 0.0}
        for suffix, fields in (("", {"decision_scores": 0.0}), ("-matched-routes", scores)):
            identifier = f"e{experiment}{suffix}"
            scopes[identifier] = scope(
                identifier, operation="classification", tolerance=0.0,
                native=sealed("binding", sha=identifier + "n", datasetSha256=data, result=classified(scores=fields)),
                reference=sealed("reference", sha=identifier + "r", datasetSha256=data, result=classified(scores=fields)))
    found = partition(scopes)
    assert found["groups"] == sorted([f"e{experiment}", f"e{experiment}-matched-routes"] for experiment in range(8))
    assert found["refused"] == [] and found["ambiguous"] == [] and len(found["proofs"]) == 8
    assert all(proof["basis"]["outputs"]["primary"]["one_sided"] == ["prediction_probabilities"]
               for proof in found["proofs"])


def test_a_field_recorded_by_one_archive_only_is_not_evidence_and_not_a_conflict():
    one_sided = sealed("reference", runtime={"scipy": "1.17.1", "r_latent_reference": {"r": "4.3.3", "pls": "2.8.5"}})
    other = sealed("reference", runtime={"r_latent_reference": {"r": "4.3.3", "pls": "2.8.5", "ropls": "1.34.0"}})
    check = verdict(scope("a", reference=one_sided), scope("b", reference=other))
    assert check["status"] == SAME
    assert check["basis"]["recorded_by_one_archive_only"] == ["r_latent_reference.ropls", "scipy"]


@pytest.mark.parametrize("which", ["native", "reference"])
def test_an_unreadable_archive_leaves_the_pair_unproven(which):
    broken = Side(**{**scope("b").__dict__, which: None})
    check = verdict(scope("a"), broken)
    assert check["status"] == UNPROVEN and "could not be read" in check["unproven"][0]
    assert partition({"a": scope("a"), "b": broken})["groups"] == []


def test_a_methods_library_that_an_archive_does_not_record_is_not_credited():
    silent = sealed("binding")
    del silent["run"]["runtime"]["native_library_sha256"]
    check = verdict(scope("a"), scope("b", native=silent))
    assert check["status"] == UNPROVEN and "does not record its Methods library" in check["unproven"][0]


def test_an_archive_that_contradicts_its_declared_dataset_is_unproven():
    check = verdict(scope("a"), scope("b", native=sealed("binding", runtime={"dataset_sha256": "3" * 64})))
    assert check["status"] == UNPROVEN and "declares dataset" in check["unproven"][0]


def test_every_reason_is_listed_and_a_difference_outranks_an_unproven_field():
    silent = sealed("binding", recipe={**OWNER, "engine": "other"})
    del silent["run"]["runtime"]["native_library_sha256"]
    check = verdict(scope("a"), scope("b", native=silent, verdict="fail"))
    assert check["status"] == DISTINCT
    assert len(check["differs"]) == 2 and len(check["unproven"]) == 1


def test_three_scopes_fold_when_every_pair_is_the_same_analysis():
    sides = {name: scope(name) for name in ("a", "b", "c")}
    found = partition(sides)
    assert found["groups"] == [["a", "b", "c"]] and found["refused"] == [] and found["ambiguous"] == []
    assert sorted((proof["left"], proof["right"]) for proof in found["proofs"]) == [("a", "b"), ("a", "c"), ("b", "c")]


def test_a_chain_that_is_not_transitive_is_ambiguous_and_nothing_is_folded():
    # Neighbours agree under the scope tolerance; the two ends do not.
    def sloped(name, offset):
        return scope(name, native=sealed("binding", result=result((1.0 + offset, 2.0 + offset))))

    sides = {"a": sloped("a", 0.0), "b": sloped("b", 1e-8), "c": sloped("c", 2e-8)}
    assert verdict(sides["a"], sides["b"])["status"] == SAME and verdict(sides["b"], sides["c"])["status"] == SAME
    assert verdict(sides["a"], sides["c"])["status"] == DISTINCT
    found = partition(sides)
    assert found["groups"] == [] and found["proofs"] == []
    assert [pair["status"] for pair in found["ambiguous"][0]["pairs"]] == [SAME, DISTINCT, SAME]


def test_a_second_pair_beside_a_refused_scope_still_folds():
    sides = {"a": scope("a"), "b": scope("b"), "c": scope("c", verdict="fail")}
    found = partition(sides)
    assert found["groups"] == [["a", "b"]]
    assert sorted((pair["left"], pair["right"]) for pair in found["refused"]) == [("a", "c"), ("b", "c")]
