// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Backward interval PLS (Leardi & Nørgaard 2004), the iToolbox bipls.m
// algorithm: n_intervals equidistant intervals (the first m mod n_intervals
// one column longer); at each step every remaining interval is left out in
// turn and the interval whose removal gives the lowest RMSECV is eliminated,
// each model scored at the first local minimum of its RMSECV over 1..
// cfg.n_components components (segment_pls.hpp), or fewer when the model has
// fewer columns or the calibration segments few rows. The path runs until
// min_intervals intervals remain (bipls itself goes to one); the subset of
// lowest RMSECV on the path (full model included, first on ties) is kept.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/config.hpp"
#include "core/common/context.hpp"
#include "core/validation.hpp"

namespace n4m::core {

struct BiplsSelectionResult {
    std::int32_t n_intervals{0};
    std::int32_t min_intervals{0};
    std::int32_t best_step{0};

    std::vector<std::int64_t> intervals;          // (start, length) pairs
    std::vector<std::int64_t> removed_intervals;  // per step, original index
    std::vector<std::int64_t> active_counts;      // per path entry
    std::vector<double> rmse_path;                // first-local-minimum RMSECV
    std::vector<std::int64_t> components_path;    // its number of components
    std::vector<std::int64_t> selected_interval_indices;
    std::vector<std::int64_t> selected_feature_indices;
};

[[nodiscard]] n4m_status_t select_by_bipls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    const ValidationPlan& plan,
    std::int32_t n_intervals,
    std::int32_t min_intervals,
    BiplsSelectionResult& out);

}  // namespace n4m::core
