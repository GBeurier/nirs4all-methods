# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Prediction metrics against the published packages that define them.

Classification: scikit-learn, then R yardstick on the outputs that both define.
Descriptive regression outputs: scikit-learn (errors), SciPy (correlations), R
rminer (errors scaled by the spread or the range of the target) and R yardstick
(RMSE over the range). Every reference value comes from a call of the package.
"""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.model_references.common import (
    Case,
    SkipCell,
    py_version,
    run_r,
)
from benchmarks.cross_binding.published_references import sources

CLASSIFICATION = "diagnostics.classification_metrics"
REGRESSION = "diagnostics.regression_metrics"
RMINER = "rminer/metrics.R"


def label_data(seed: int, classes: int, rows: int = 60, codes=None):
    """Unbalanced observed codes, and predictions that are wrong for about 30 % of the rows."""
    rng = np.random.default_rng(seed)
    weights = np.arange(1, classes + 1) / np.arange(1, classes + 1).sum()
    truth = np.concatenate(
        [np.arange(classes), rng.choice(classes, rows - classes, p=weights)]
    )
    wrong = rng.random(rows) < 0.3
    predicted = np.where(wrong, rng.integers(0, classes, rows), truth)
    predicted[:classes] = np.arange(classes)
    codes = np.arange(classes) if codes is None else np.asarray(codes)
    return codes[predicted], codes[truth]


def probability_data(seed: int, classes: int, rows: int = 60):
    """Class probabilities on a grid of 1/64, so that rows sum to 1 exactly and ties occur."""
    rng = np.random.default_rng(seed)
    truth = np.concatenate(
        [np.arange(classes), rng.integers(0, classes, rows - classes)]
    )
    probabilities = np.empty((rows, classes))
    for row, code in enumerate(truth):
        share = rng.dirichlet(np.where(np.arange(classes) == code, 2.0, 1.0))
        probabilities[row] = rng.multinomial(64 - classes, share) + 1
    return probabilities / 64, truth


def sklearn_labels(predicted, truth):
    """The seventeen outputs of the labels mode, without the undefined binary specificity."""
    from sklearn import metrics

    labels = np.union1d(truth, predicted)
    result = {
        "accuracy": metrics.accuracy_score(truth, predicted),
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
        values = metrics.precision_recall_fscore_support(
            truth, predicted, labels=labels, average=average, zero_division=0
        )
        for name, value in zip(("precision", "recall", "f1"), values):
            result[f"{name}_{average}"] = value
    # The specificity of a class is the recall of all the other classes together.
    specificity = [
        metrics.recall_score(truth != c, predicted != c, zero_division=0)
        for c in labels
    ]
    result["specificity_macro"] = np.mean(specificity)
    if len(labels) == 2:
        result["specificity_binary"] = specificity[1]
    return result


def sklearn_scores(kind, predictions, truth):
    from sklearn import metrics

    if kind == "binary_scores" or predictions.shape[1] <= 2:
        result = {"roc_auc": metrics.roc_auc_score(truth, predictions[:, -1])}
        if kind == "probabilities":
            result["log_loss"] = metrics.log_loss(truth, predictions[:, -1])
        return result
    return {
        "roc_auc": metrics.roc_auc_score(
            truth, predictions, multi_class="ovr", average="weighted"
        ),
        "log_loss": metrics.log_loss(truth, predictions),
    }


def classification_case(kind, scenario, predictions, truth, outputs, package) -> Case:
    predictions = np.asarray(predictions, dtype=float).reshape(len(truth), -1)
    params = {"prediction_kind": kind}

    def reference():
        if package == "yardstick":
            return run_r("metrics.R", {"X": predictions, "y": truth}, {"kind": kind})
        versions = {"scikit-learn": py_version("scikit-learn")}
        values = (
            sklearn_labels(predictions[:, 0].astype(np.int64), truth)
            if kind == "labels"
            else sklearn_scores(kind, predictions, truth)
        )
        return {"outputs": values, "versions": versions}

    def native():
        from n4m import roles

        return roles.ClassificationMetrics(**params).run(predictions, truth)

    sklearn = package == "scikit-learn"
    return Case(
        CLASSIFICATION,
        "python-scikit-learn-classification-metrics"
        if sklearn
        else "r-yardstick-classification-metrics",
        "primary" if sklearn else "secondary",
        "sklearn.metrics" if sklearn else "yardstick",
        f"{kind.replace('_', '-')}-{scenario}",
        reference,
        native,
        {name: name for name in outputs},
        params,
        "zero_division=0 and labels = union of both columns; roc_auc_score(multi_class='ovr', "
        "average='weighted')"
        if sklearn
        else "estimator = macro, micro or macro_weighted; the second class is the event",
    )


AVERAGES = [
    f"{name}_{average}"
    for name in ("precision", "recall", "f1")
    for average in ("weighted", "macro", "micro")
]
LABEL_OUTPUTS = [
    "accuracy",
    "balanced_accuracy",
    "jaccard_weighted",
    "hamming_loss",
    "matthews_corrcoef",
    "cohen_kappa",
    *AVERAGES,
    "specificity_macro",
]
# yardstick has no Jaccard index and no Hamming loss, and its balanced accuracy
# also averages the specificity.
YARDSTICK_LABELS = [
    "accuracy",
    "matthews_corrcoef",
    "cohen_kappa",
    *AVERAGES,
    "specificity_macro",
]


def classification_cases():
    designs = (
        ("binary", *label_data(201, 2)),
        ("four-classes", *label_data(202, 4)),
        ("sparse-codes", *label_data(203, 3, codes=[5, 101, 2**53 - 1])),
        # Class 1 is never predicted and class 2 is never observed.
        ("unmatched-classes", [0, 2, 0, 2, 0, 3, 3], [0, 0, 1, 1, 1, 3, 0]),
    )
    for scenario, predicted, truth in designs:
        predicted, truth = np.asarray(predicted), np.asarray(truth)
        binary = ["specificity_binary"] if scenario == "binary" else []
        yield classification_case(
            "labels", scenario, predicted, truth, LABEL_OUTPUTS + binary, "scikit-learn"
        )
        # yardstick needs each class in both columns: it leaves out the others.
        if scenario != "unmatched-classes":
            yield classification_case(
                "labels",
                scenario,
                predicted,
                truth,
                YARDSTICK_LABELS + binary,
                "yardstick",
            )
    two, truth_two = probability_data(204, 2)
    four, truth_four = probability_data(205, 4)
    raw = np.round(8 * (two[:, 1] - 0.4)) * 1.5  # tied scores on both sides of [0, 1]
    for kind, scenario, predictions, truth in (
        ("binary_scores", "ties", raw, truth_two),
        ("binary_scores", "reversed", -raw, truth_two),
        ("probabilities", "one-column", two[:, 1], truth_two),
        ("probabilities", "two-columns", two, truth_two),
        ("probabilities", "four-classes", four, truth_four),
    ):
        outputs = ["roc_auc"] + ["log_loss"] * (kind == "probabilities")
        for package in ("scikit-learn", "yardstick"):
            yield classification_case(
                kind, scenario, predictions, truth, outputs, package
            )


def regression_data(seed: int, scenario: str, rows: int = 60):
    """Observations and predictions rounded to 1/8, which gives ties and exact residuals."""
    rng = np.random.default_rng(seed)
    y = rng.normal(12.0, 3.0, rows)
    if scenario == "negative-target":
        y = y - 12.0
        y = np.where(np.abs(y) < 0.25, 0.25, y)
    prediction = 0.8 * y + 1.5 + rng.normal(0, 1.2, rows)
    return np.round(y * 8) / 8, np.round(prediction * 8) / 8


def sklearn_errors(y, prediction):
    from sklearn import metrics

    versions = {"scikit-learn": py_version("scikit-learn")}
    return {
        "outputs": {
            "mse": metrics.mean_squared_error(y, prediction),
            "max_error": metrics.max_error(y, prediction),
            "median_ae": metrics.median_absolute_error(y, prediction),
            "mape": metrics.mean_absolute_percentage_error(y, prediction),
            "explained_variance": metrics.explained_variance_score(y, prediction),
        },
        "versions": versions,
    }


def scipy_correlations(y, prediction):
    versions = {"scipy": py_version("scipy")}
    from scipy import stats

    return {
        "outputs": {
            "pearson_r": stats.pearsonr(y, prediction).statistic,
            "spearman_r": stats.spearmanr(y, prediction).statistic,
        },
        "versions": versions,
    }


def rminer_errors(y, prediction):
    if not sources.available(RMINER):
        raise SkipCell("the pinned source of rminer 1.5.0 is absent")
    return run_r(
        "metrics.R",
        {"X": prediction, "y": y},
        {"kind": "rminer", "source": str(sources.locate(RMINER))},
    )


def yardstick_errors(y, prediction):
    return run_r("metrics.R", {"X": prediction, "y": y}, {"kind": "regression"})


DESCRIPTIVE = (
    (
        "python-scikit-learn-regression-errors",
        "sklearn.metrics",
        sklearn_errors,
        ("mse", "max_error", "median_ae", "mape", "explained_variance"),
        "Same units and fractions.",
    ),
    (
        "python-scipy-stats-correlations",
        "scipy.stats.pearsonr and spearmanr",
        scipy_correlations,
        ("pearson_r", "spearman_r"),
        "Statistic only, average ranks for ties.",
    ),
    (
        "r-rminer-mmetric",
        "rminer::mmetric",
        rminer_errors,
        (
            "nmse",
            "consistency",
            "nmae",
            "mse",
            "max_error",
            "median_ae",
            "mape",
            "explained_variance",
            "pearson_r",
        ),
        "RSE, NMAE and MAPE are percentages; consistency is 1 - RRSE / 100.",
    ),
    (
        "r-yardstick-rmse-relative",
        "yardstick::rmse_relative_vec",
        yardstick_errors,
        ("nrmse_range", "mse", "mape"),
        "MAPE is a percentage.",
    ),
)


def regression_cases():
    params = {"conventions": "descriptive"}
    for seed, scenario in ((211, "positive-target"), (212, "negative-target")):
        y, prediction = regression_data(seed, scenario)

        def native(y=y, prediction=prediction):
            from n4m import roles

            return roles.RegressionMetrics(**params).run(prediction[:, None], y)

        for reference_id, implementation, call, outputs, mapping in DESCRIPTIVE:
            yield Case(
                REGRESSION,
                reference_id,
                "secondary",
                implementation,
                f"descriptive-{scenario}",
                lambda call=call, y=y, p=prediction: call(y, p),
                native,
                {name: name for name in outputs},
                params,
                mapping,
            )


def cases():
    yield from classification_cases()
    yield from regression_cases()
