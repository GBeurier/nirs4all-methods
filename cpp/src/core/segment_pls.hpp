// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// PLS cross-validation of the iToolbox of Nørgaard et al. (iPLS, biPLS,
// siPLS; github.com/ucph-chemometrics/iToolbox), which the interval selectors
// follow:
//   - sub_pls_val with prepro_method 'mean' and explicit ('manual')
//     segments: in each calibration segment X is mean-centred and Y
//     autoscaled (sample standard deviation); predictions are scaled back;
//   - sub_pls / sub_pls_pre: NIPALS PLS (one pass for a single response,
//     iterated to ||t_old - t|| <= 1e-10 or 1000 iterations for several),
//     with scores and weights rescaled by the norm of the X loading;
//   - the RMSE of each number of components 0..lv pooled over every sample
//     and response (rmbi);
//   - the "first local minimum" of the RMSE over 1..lv components that
//     bipls, sipls and iplsplot use to choose the number of components.

#pragma once

#include <cstdint>
#include <vector>

#include "core/common/context.hpp"
#include "core/selection_pls.hpp"
#include "core/validation.hpp"

namespace n4m::core::segment_pls {

using selpls::Matrix;

// RMSE for 0..lv components (lv + 1 values) of sub_pls_val(X, Y, lv, 'mean',
// 'manual', segments); `segments` lists the 0-based test rows of each
// segment and covers every row once.
std::vector<double> pls_val_rmse(const Matrix& X, const Matrix& Y, std::int64_t lv,
                                 const std::vector<std::vector<std::int64_t>>& segments, bool scale_x = false);

struct FirstMinimum {
    std::int64_t components{0};  // 1-based
    double rmse{0.0};
};

// The first a in 1..lv whose RMSE is followed by a strictly larger one, else
// lv (`rmse` holds the values for 0..lv components).
FirstMinimum first_local_minimum(const std::vector<double>& rmse);

// The equidistant iToolbox intervals of m columns: (start, length) pairs, the
// m mod k first intervals one column longer.
std::vector<std::int64_t> equal_intervals(std::int64_t m, std::int32_t k);

// The test rows of each plan fold as manual segments; N4M_ERR_INVALID_ARGUMENT
// unless the test sets cover every one of the n rows exactly once.
n4m_status_t plan_segments(Context& ctx, const ValidationPlan& plan, std::int64_t n,
                           std::vector<std::vector<std::int64_t>>& out);

// The columns of the listed intervals ((start, length) pairs), in order.
std::vector<std::int64_t> interval_columns(const std::vector<std::int64_t>& intervals,
                                           const std::vector<std::int64_t>& active);

}  // namespace n4m::core::segment_pls
