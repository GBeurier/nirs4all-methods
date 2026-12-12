// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Synergy interval PLS (Munck et al. 2001; Nørgaard et al. 2000), the
// iToolbox sipls.m algorithm on its manual intervals: disjoint intervals of
// interval_width columns (a shorter last one when needed), every combination
// of combination_size of them in lexicographic order, each scored by the first
// local minimum of its RMSECV over 1..cfg.n_components components
// (itoolbox_pls.hpp); the first combination of lowest RMSECV is selected.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/config.hpp"
#include "core/common/context.hpp"
#include "core/validation.hpp"

namespace n4m::core {

struct SiplsSelectionResult {
    std::int32_t n_intervals{0};
    std::int32_t interval_width{0};
    std::int32_t combination_size{0};
    std::int32_t n_combinations{0};
    std::int32_t best_combination_index{-1};

    std::vector<std::int64_t> intervals;
    std::vector<std::int64_t> candidate_interval_indices;
    std::vector<double> rmse_by_combination;
    std::vector<std::int64_t> components_by_combination;
    std::vector<std::int64_t> selected_interval_indices;
    std::vector<std::int64_t> selected_feature_indices;
};

[[nodiscard]] n4m_status_t select_by_sipls(
    Context& ctx,
    const Config& cfg,
    const n4m_matrix_view_t& X,
    const n4m_matrix_view_t& Y,
    const ValidationPlan& plan,
    std::int32_t interval_width,
    std::int32_t combination_size,
    SiplsSelectionResult& out);

}  // namespace n4m::core
