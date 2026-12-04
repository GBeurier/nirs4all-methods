// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <vector>

#include "core/common/context.hpp"
#include "core/operator_bank.hpp"
namespace n4m::core {
struct AomCalibrationResult {
    std::vector<double> scores, coefficients, state;
    // Fast mode only: the covariance screening criterion of every (branch,
    // chain) pair on the full training data, branch-major (higher is better;
    // NaN where the chain failed numerically). Empty otherwise.
    std::vector<double> screen_scores;
    std::int32_t branch{0}, chain{0}, parameter{0};
};
// Population centered trace used by the raw-scale Ridge grid policy.
n4m_status_t raw_ridge_alpha_scale(const n4m_matrix_view_t&, double& scale);
n4m_status_t fit_aom_calibration(Context&,
                                 const n4m_matrix_view_t&,
                                 const n4m_matrix_view_t&,
                                 const OperatorBank&,
                                 const std::int32_t*,
                                 std::int32_t,
                                 const std::int32_t*,
                                 std::int32_t,
                                 const std::int32_t*,
                                 std::int32_t,
                                 std::int32_t,
                                 bool,
                                 std::int32_t,
                                 const double*,
                                 std::int32_t,
                                 AomCalibrationResult&);
n4m_status_t predict_aom_calibration(
    const n4m_matrix_view_t&, int, const double*, const double*, n4m_matrix_view_t&);
}  // namespace n4m::core
