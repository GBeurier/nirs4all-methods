// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal classification metric kernels: PLS-DA style scores and hard label predictions.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"

namespace n4m::core {

struct BinaryClassificationMetrics {
    std::int64_t count{0};
    std::int64_t positives{0};
    std::int64_t negatives{0};
    std::int64_t true_positive{0};
    std::int64_t true_negative{0};
    std::int64_t false_positive{0};
    std::int64_t false_negative{0};

    double threshold{0.5};
    double sensitivity{0.0};
    double specificity{0.0};
    double balanced_accuracy{0.0};
    double accuracy{0.0};
    double precision{0.0};
    double f1{0.0};
    double mcc{0.0};
    double auc{0.0};
};

struct MulticlassClassificationMetrics {
    std::int64_t count{0};
    std::int32_t n_classes{0};

    // Row-major n_classes x n_classes, rows are actual labels, columns predicted labels.
    std::vector<std::int64_t> confusion_matrix;

    std::vector<double> sensitivity;
    std::vector<double> specificity;
    std::vector<double> precision;
    std::vector<double> f1;
    std::vector<double> auc_ovr;

    double accuracy{0.0};
    double macro_sensitivity{0.0};
    double macro_specificity{0.0};
    double macro_precision{0.0};
    double macro_f1{0.0};
    double macro_auc_ovr{0.0};
    double micro_precision{0.0};
    double micro_recall{0.0};
    double micro_f1{0.0};
};

// Unweighted single-label metrics over the union of observed and predicted labels.
// A zero denominator gives 0, except where NaN is stated.
struct LabelClassificationMetrics {
    double accuracy{0.0};
    double balanced_accuracy{0.0};  // mean recall over the observed labels
    double precision_weighted{0.0};
    double recall_weighted{0.0};
    double f1_weighted{0.0};
    double jaccard_weighted{0.0};
    double precision_macro{0.0};
    double recall_macro{0.0};
    double f1_macro{0.0};
    double precision_micro{0.0};
    double recall_micro{0.0};
    double f1_micro{0.0};
    double hamming_loss{0.0};
    double matthews_corrcoef{0.0};
    double cohen_kappa{0.0};         // NaN when both series hold the same single label
    double specificity_binary{0.0};  // lowest label is negative; NaN unless two labels occur
    double specificity_macro{0.0};   // one-vs-rest mean
};

// Threshold-free metrics of predicted probabilities. roc_auc is NaN when only one class is
// observed.
struct ProbabilityClassificationMetrics {
    double roc_auc{0.0};   // binary, or support-weighted one-vs-rest over the observed classes
    double log_loss{0.0};  // mean negative natural log of the clipped true-class probability
};

struct BinaryCalibrationCurve {
    std::int32_t n_bins{0};
    std::vector<std::int64_t> counts;
    std::vector<double> bin_lower;
    std::vector<double> bin_upper;
    std::vector<double> mean_score;
    std::vector<double> positive_rate;
};

[[nodiscard]] n4m_status_t compute_binary_classification_metrics(
    Context& ctx,
    const n4m_matrix_view_t& labels,
    const n4m_matrix_view_t& scores,
    double threshold,
    BinaryClassificationMetrics& out);

[[nodiscard]] n4m_status_t compute_multiclass_classification_metrics(
    Context& ctx,
    const n4m_matrix_view_t& labels,
    const n4m_matrix_view_t& scores,
    std::int32_t n_classes,
    MulticlassClassificationMetrics& out);

// Two n x 1 columns of integer class codes in [0, 2^53 - 1]. With k distinct codes the cost
// is O(n log k) time and O(k) memory.
[[nodiscard]] n4m_status_t compute_label_classification_metrics(
    Context& ctx,
    const n4m_matrix_view_t& observed,
    const n4m_matrix_view_t& predicted,
    LabelClassificationMetrics& out);

// ROC AUC of one column of finite raw scores against one column of 0/1 codes. Class 1 is
// positive, tied scores take their average rank and a single observed class gives NaN.
[[nodiscard]] n4m_status_t compute_binary_score_auc(
    Context& ctx,
    const n4m_matrix_view_t& observed,
    const n4m_matrix_view_t& scores,
    double& roc_auc);

// One column holds the probability of class 1; K >= 2 columns hold classes 0..K-1 in order.
// Rows of K columns must sum to 1 within 3.45e-4 and are never normalized.
[[nodiscard]] n4m_status_t compute_probability_classification_metrics(
    Context& ctx,
    const n4m_matrix_view_t& observed,
    const n4m_matrix_view_t& probabilities,
    ProbabilityClassificationMetrics& out);

[[nodiscard]] n4m_status_t compute_binary_calibration_curve(
    Context& ctx,
    const n4m_matrix_view_t& labels,
    const n4m_matrix_view_t& scores,
    std::int32_t n_bins,
    BinaryCalibrationCurve& out);

}  // namespace n4m::core
