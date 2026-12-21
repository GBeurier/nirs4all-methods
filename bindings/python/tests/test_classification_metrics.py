# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Public classification metrics for hard labels, scores and probabilities."""

import os
from collections.abc import Callable, Mapping

import numpy as np
import pytest
import sklearn
from _reference_measurements import absolute_error, exact_mismatch, record_reference
from n4m import N4MError, roles
from sklearn import metrics


def _record_sklearn(
    record_property: Callable[[str, str], None],
    scenario: str,
    inputs: np.ndarray,
    truth: np.ndarray,
    actual: Mapping[str, float],
    expected: Mapping[str, float],
    *,
    rel: float = 1e-6,
    abs_tol: float = 1e-12,
) -> None:
    measurements = [
        exact_mismatch(
            "undefined metric positions",
            [np.isnan(actual[name]) for name in expected],
            [np.isnan(value) for value in expected.values()],
        )
    ]
    for name, value in expected.items():
        if not np.isnan(value):
            measurements.extend(
                absolute_error(
                    name, actual[name], value, max(abs_tol, rel * abs(value))
                )
            )
    record_reference(
        record_property,
        f"diagnostics.classification_metrics: {scenario}; observed codes {np.unique(truth).tolist()}",
        inputs,
        "scikit-learn",
        sklearn.__version__,
        measurements,
    )


@pytest.mark.parametrize(
    ("truth_codes", "predicted_codes"),
    [
        pytest.param([7, 7, 7, 7, 21, 21], [7, 21, 7, 7, 21, 7], id="binary"),
        pytest.param([0, 0, 1, 1, 2, 2, 2], [0, 2, 1, 0, 2, 2, 1], id="multiclass"),
        pytest.param(
            [0, 0, 1, 1, 1], [0, 2, 0, 2, 0], id="missing-truth-and-predicted-classes"
        ),
        pytest.param(
            [5, 5, 101, 101, 9_007_199_254_740_991, 9_007_199_254_740_991],
            [101, 5, 101, 9_007_199_254_740_991, 5, 9_007_199_254_740_991],
            id="sparse-labels",
        ),
    ],
)
def test_classification_metrics_match_sklearn(
    truth_codes: list[int],
    predicted_codes: list[int],
    record_property: Callable[[str, str], None],
) -> None:
    truth = np.asarray(truth_codes)
    predicted = np.asarray(predicted_codes)
    labels = np.union1d(truth, predicted)

    result = roles.ClassificationMetrics().run(predicted[:, None], truth)

    expected = {
        "accuracy": metrics.accuracy_score(truth, predicted),
        # Restrict balanced accuracy to classes observed in the actual labels.
        "balanced_accuracy": metrics.recall_score(
            truth, predicted, labels=np.unique(truth), average="macro", zero_division=0
        ),
        "jaccard_weighted": metrics.jaccard_score(
            truth, predicted, average="weighted", zero_division=0
        ),
        "hamming_loss": metrics.hamming_loss(truth, predicted),
        "matthews_corrcoef": metrics.matthews_corrcoef(truth, predicted),
        "cohen_kappa": metrics.cohen_kappa_score(truth, predicted),
    }
    for average in ("weighted", "macro", "micro"):
        precision, recall, f1, _ = metrics.precision_recall_fscore_support(
            truth, predicted, labels=labels, average=average, zero_division=0
        )
        expected.update(
            {
                f"precision_{average}": precision,
                f"recall_{average}": recall,
                f"f1_{average}": f1,
            }
        )

    confusion = metrics.multilabel_confusion_matrix(truth, predicted, labels=labels)
    tn, fp = confusion[:, 0, 0], confusion[:, 0, 1]
    specificity = np.divide(tn, tn + fp, out=np.zeros(tn.size), where=(tn + fp) != 0)
    expected["specificity_macro"] = specificity.mean()
    if labels.size == 2:
        # The higher code is positive, so its OvR specificity uses the lower code as negative.
        expected["specificity_binary"] = specificity[1]
    else:
        assert np.isnan(result["specificity_binary"])

    for metric, value in expected.items():
        assert result[metric] == pytest.approx(value, rel=1e-12, abs=1e-12), metric
    expected.setdefault("specificity_binary", np.nan)
    _record_sklearn(
        record_property,
        f"hard labels, union {labels.tolist()}",
        predicted[:, None],
        truth,
        result,
        expected,
        rel=1e-12,
    )


def test_single_class_keeps_accuracy_and_reports_undefined_kappa() -> None:
    codes = np.full(3, 11)
    result = roles.ClassificationMetrics().run(codes[:, None], codes)

    assert result["accuracy"] == 1.0
    assert result["balanced_accuracy"] == 1.0
    assert result["hamming_loss"] == 0.0
    assert result["matthews_corrcoef"] == 0.0
    assert np.isnan(result["cohen_kappa"])
    assert result["specificity_macro"] == 0.0
    assert np.isnan(result["specificity_binary"])


@pytest.mark.parametrize("bad_code", [np.nan, np.inf, -np.inf, 0.25, -1.0])
@pytest.mark.parametrize("in_truth", [False, True], ids=["predicted", "observed"])
def test_invalid_class_codes_are_refused(bad_code: float, in_truth: bool) -> None:
    valid = np.array([0.0, 1.0, 1.0])
    invalid = valid.copy()
    invalid[1] = bad_code
    predicted, truth = (valid, invalid) if in_truth else (invalid, valid)
    procedure = roles.ClassificationMetrics()

    with pytest.raises(N4MError):
        procedure.run(predicted[:, None], truth)


@pytest.mark.parametrize("in_truth", [False, True], ids=["predicted", "observed"])
def test_multiple_label_columns_are_refused(in_truth: bool) -> None:
    codes = np.array([0, 1, 1])
    two_columns = np.column_stack((codes, codes))
    predicted, truth = (
        (codes[:, None], two_columns) if in_truth else (two_columns, codes)
    )
    procedure = roles.ClassificationMetrics()

    with pytest.raises(N4MError):
        procedure.run(predicted, truth)


def test_multiclass_probabilities_match_support_weighted_sklearn_auc(
    record_property: Callable[[str, str], None],
) -> None:
    truth = np.array([0, 0, 0, 1, 1, 2])
    probabilities = np.array(
        [
            [0.55, 0.35, 0.10],
            [0.40, 0.50, 0.10],
            [0.25, 0.10, 0.65],
            [0.15, 0.75, 0.10],
            [0.64, 0.32, 0.04],
            [0.43, 0.33, 0.24],
        ]
    )
    result = roles.ClassificationMetrics(prediction_kind="probabilities").run(
        probabilities, truth
    )

    weighted_auc = metrics.roc_auc_score(
        truth, probabilities, multi_class="ovr", average="weighted"
    )
    macro_auc = metrics.roc_auc_score(
        truth, probabilities, multi_class="ovr", average="macro"
    )
    assert abs(weighted_auc - macro_auc) > 0.01
    expected = {
        "roc_auc": weighted_auc,
        "log_loss": metrics.log_loss(truth, probabilities),
    }
    assert result == pytest.approx(expected)
    _record_sklearn(
        record_property,
        "weighted OvR probabilities",
        probabilities,
        truth,
        result,
        expected,
    )


def test_multiclass_auc_omits_zero_support_probability_column() -> None:
    truth = np.array([0, 0, 0, 1, 1])
    probabilities = np.array(
        [
            [0.55, 0.35, 0.10],
            [0.40, 0.50, 0.10],
            [0.25, 0.10, 0.65],
            [0.15, 0.75, 0.10],
            [0.64, 0.32, 0.04],
        ]
    )
    auc_0 = metrics.roc_auc_score(truth == 0, probabilities[:, 0])
    auc_1 = metrics.roc_auc_score(truth == 1, probabilities[:, 1])
    actual = roles.ClassificationMetrics(prediction_kind="probabilities").run(
        probabilities, truth
    )

    assert actual == pytest.approx(
        {
            "roc_auc": (3 * auc_0 + 2 * auc_1) / 5,
            "log_loss": metrics.log_loss(truth, probabilities, labels=[0, 1, 2]),
        }
    )


@pytest.mark.parametrize(
    "one_column", [True, False], ids=["positive-column", "two-columns"]
)
def test_binary_probability_ties_and_endpoint_loss_match_sklearn(
    one_column: bool,
    record_property: Callable[[str, str], None],
) -> None:
    truth = np.array([0, 1, 0, 1, 0, 1])
    positive = np.array([0.0, 0.5, 0.5, 1.0, 0.75, 0.0])
    probabilities = (
        positive[:, None] if one_column else np.column_stack((1 - positive, positive))
    )
    result = roles.ClassificationMetrics(prediction_kind="probabilities").run(
        probabilities, truth
    )
    auc = metrics.roc_auc_score(truth, positive)

    assert auc != metrics.roc_auc_score(truth, positive > 0.5)
    expected = {"roc_auc": auc, "log_loss": metrics.log_loss(truth, positive)}
    assert result == pytest.approx(expected)
    _record_sklearn(
        record_property,
        "tied binary probabilities",
        probabilities,
        truth,
        result,
        expected,
    )


def test_binary_raw_scores_rank_ties_without_probability_constraints(
    record_property: Callable[[str, str], None],
) -> None:
    truth = np.array([0, 1, 0, 1, 0, 1])
    raw = np.array([-3.0, 1.0, 1.0, 5.0, 3.0, -3.0])
    scorer = roles.ClassificationMetrics(prediction_kind="binary_scores")
    auc = metrics.roc_auc_score(truth, raw)

    result = scorer.run(raw[:, None], truth)
    assert result == pytest.approx({"roc_auc": auc})
    if os.getenv("N4M_FAMILY_INPUTS"):
        from benchmarks.cross_binding.family_primaries import record

        record("diagnostics.classification_metrics", [auc])
    reversed_result = scorer.run(-raw[:, None], truth)
    assert reversed_result == pytest.approx({"roc_auc": 1 - auc})
    with pytest.raises(N4MError):
        roles.ClassificationMetrics(prediction_kind="probabilities").run(
            raw[:, None], truth
        )
    _record_sklearn(
        record_property,
        "tied binary scores and reversed scores",
        raw[:, None],
        truth,
        {"roc_auc": result["roc_auc"], "reversed_roc_auc": reversed_result["roc_auc"]},
        {"roc_auc": auc, "reversed_roc_auc": metrics.roc_auc_score(truth, -raw)},
    )


@pytest.mark.parametrize("kind", ["binary_scores", "probabilities"])
@pytest.mark.parametrize("code", [0, 1])
def test_score_procedures_transport_nan_auc_for_a_single_observed_class(
    kind: str, code: int
) -> None:
    truth = np.full(3, code)
    predictions = np.array([0.0, 0.25, 1.0])
    result = roles.ClassificationMetrics(prediction_kind=kind).run(
        predictions[:, None], truth
    )

    assert isinstance(result["roc_auc"], float) and np.isnan(result["roc_auc"])
    if kind == "probabilities":
        assert result["log_loss"] == pytest.approx(
            metrics.log_loss(truth, predictions, labels=[0, 1])
        )
    else:
        assert set(result) == {"roc_auc"}


@pytest.mark.parametrize(
    ("kind", "predictions", "truth"),
    [
        pytest.param(
            "binary_scores", [[0.1, 0.9], [0.2, 0.8]], [0, 1], id="raw-columns"
        ),
        pytest.param("binary_scores", [[0], [1]], [0, 2], id="raw-unknown-label"),
        pytest.param("binary_scores", [[0], [np.inf]], [0, 1], id="raw-infinite"),
        pytest.param(
            "probabilities", [[0.8, 0.3], [0.2, 0.8]], [0, 1], id="probability-row-sum"
        ),
        pytest.param(
            "probabilities", [[-0.1, 1.1], [0.2, 0.8]], [0, 1], id="probability-range"
        ),
        pytest.param("probabilities", [[0.1], [np.nan]], [0, 1], id="probability-nan"),
        pytest.param(
            "probabilities",
            [[0.1, 0.9], [0.2, 0.8]],
            [0, 2],
            id="probability-unknown-label",
        ),
    ],
)
def test_invalid_probability_and_raw_score_inputs_are_refused(
    kind: str, predictions: list[list[float]], truth: list[int]
) -> None:
    procedure = roles.ClassificationMetrics(prediction_kind=kind)

    with pytest.raises(N4MError):
        procedure.run(np.asarray(predictions), np.asarray(truth))
