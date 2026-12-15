// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal interval / moving-window variable-selection scans.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/config.hpp"
#include "core/common/context.hpp"
#include "core/metrics.hpp"
#include "core/method_result.hpp"
#include "core/validation.hpp"

namespace n4m::core {

struct IntervalSelectionResult {
    std::int32_t interval_width{0};
    std::int32_t step{0};
    std::int32_t best_interval_index{-1};
    std::int64_t best_start{0};
    std::int64_t best_length{0};

    // Row-major n_intervals x 2: start, length.
    std::vector<std::int64_t> intervals;
    std::vector<double> rmse;
    std::vector<RegressionMetrics> metrics_by_interval;

    // Row-major n_intervals x 9: rmse, mae, bias, r2, q2, slope,
    // intercept, rpd, rpiq.
    std::vector<double> metrics_matrix;
};

[[nodiscard]] n4m_status_t cross_validate_intervals(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    const ValidationPlan& plan,
    std::int32_t interval_width,
    std::int32_t step,
    IntervalSelectionResult& out);

struct StepwiseIntervalOptions {
    std::int32_t width;
    std::int32_t step;
    std::int32_t n_intervals;
    std::int32_t min_intervals;
    std::int32_t max_steps;
    bool backward;
    bool full_path;
    bool wold;
    bool fixed_rank;
    bool r2;
    bool best_only;
};

[[nodiscard]] n4m_status_t select_stepwise_intervals(
    Context& ctx, const Config& cfg, const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y, const ValidationPlan& plan,
    const StepwiseIntervalOptions& options, n4m_method_result_t** out);

}  // namespace n4m::core
