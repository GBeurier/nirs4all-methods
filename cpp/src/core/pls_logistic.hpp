// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal PLS-logistic classifier kernel.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/config.hpp"
#include "core/common/context.hpp"

namespace n4m::core {

struct PlsLogisticResult {
    std::int64_t n_samples{0};
    std::int32_t n_classes{0};
    std::int32_t n_components{0};

    std::vector<std::int32_t> predictions;
    std::vector<double> decision_scores; // row-major n_samples x n_classes
    std::vector<double> probabilities;   // row-major n_samples x n_classes
    std::vector<double> intercepts;      // n_classes - 1 baseline-logit intercepts
    std::vector<double> coefficients;    // row-major (n_classes - 1) x n_components
};

// Fits the baseline-logit head on row-major PLS scores (n x n_components)
// and 0-based labels; fills intercepts and coefficients of `out`.
// With balanced_c > 0 the head is scikit-learn's LogisticRegression(C,
// class_weight="balanced"): a row weighs n / (n_classes * rows of its class) and
// the penalty is 0.5 / C times the squared coefficients. For three classes or
// more these are the coefficients of the symmetric model, so the penalty of the
// contrasts with the first class is I - 1 / n_classes; for two classes it is I.
[[nodiscard]] n4m_status_t fit_pls_logistic_head(Context& ctx,
                                                 const std::vector<double>& scores,
                                                 const std::vector<std::int32_t>& labels,
                                                 std::int64_t n_samples,
                                                 std::int32_t n_components,
                                                 std::int32_t n_classes,
                                                 std::int32_t max_iter,
                                                 PlsLogisticResult& out,
                                                 double balanced_c = 0.0);

// Decision logits and probabilities (row-major n x n_classes) of the fitted
// baseline-logit head for row-major PLS scores (n x n_components), computed
// exactly as fit_predict_pls_logistic computes its in-sample outputs.
void pls_logistic_predict(const std::vector<double>& intercepts,
                          const std::vector<double>& coefficients,
                          std::int32_t n_classes,
                          std::int32_t n_components,
                          const double* scores,
                          std::int64_t n_samples,
                          double* decision,
                          double* probabilities);

[[nodiscard]] n4m_status_t fit_predict_pls_logistic(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& labels,
    std::int32_t n_classes,
    PlsLogisticResult& out);

}  // namespace n4m::core
