// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Hotelling T2 / Q-residual process monitoring (§19 of Overview.md).
//
// Empirical thresholds are derived from a fitted Model and a reference
// (phase-1) design matrix. Each new sample evaluated by
// `pls_monitoring_evaluate` is flagged as an alarm when T2 or Q exceeds
// the threshold at the requested confidence level. The thresholds are
// percentile-based — no distributional assumption is made.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/model.hpp"
#include "core/pls_diagnostics.hpp"

namespace n4m::core {

enum class PlsLimitType { empirical, ddmoments, chisq, ddrobust, jm };

struct MonitoringThresholds {
    double alpha{0.05};                  // tail probability (e.g. 0.05 → 95%)
    double t2_threshold{0.0};
    double q_threshold{0.0};
    std::int64_t n_reference{0};
    std::vector<double> t2_reference;    // training T2 values
    std::vector<double> q_reference;     // training Q-residuals
    PlsScoreScale score_scale{PlsScoreScale::centered_variance};
    // The data-driven limits are the ends of one line: a row is an alarm when
    // t2 / t2_threshold + q / q_threshold > 1.
    bool joint_limit{false};
};

[[nodiscard]] n4m_status_t pls_monitoring_fit(
    Context& ctx,
    const Model& model,
    const n4m_matrix_view_t& X_reference,
    double alpha,
    MonitoringThresholds& out,
    PlsScoreScale score_scale = PlsScoreScale::centered_variance,
    PlsLimitType limit_type = PlsLimitType::empirical);

struct MonitoringResult {
    std::vector<double> t2;
    std::vector<double> q;
    // 1 if the corresponding statistic exceeds its threshold, 0 otherwise.
    std::vector<std::int32_t> t2_alarms;
    std::vector<std::int32_t> q_alarms;
    // Combined: 1 if either T2 or Q triggers an alarm.
    std::vector<std::int32_t> any_alarms;
};

[[nodiscard]] n4m_status_t pls_monitoring_evaluate(
    Context& ctx,
    const Model& model,
    const MonitoringThresholds& thresholds,
    const n4m_matrix_view_t& X,
    MonitoringResult& out);

[[nodiscard]] n4m_status_t pls_monitoring_result(
    n4m_context_t* ctx, const n4m_model_t* model, const n4m_matrix_view_t* reference,
    const n4m_matrix_view_t* monitor, double alpha, PlsScoreScale score_scale,
    PlsLimitType limit_type, n4m_method_result_t** out);

}  // namespace n4m::core
