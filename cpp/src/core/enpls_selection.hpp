// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once

#include "core/common/draws.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

struct EnplsParams {
    std::int64_t top_k;
    std::int64_t max_components;
    std::int64_t cv_folds;
    std::int64_t n_runs;
    double ratio;
    bool bootstrap;
};

// Draws: one row sample per replicate (with replacement for bootstrap), then
// one permutation of the positions in each replicate for its CV segments.
n4m_status_t select_by_enpls(Context& ctx, const n4m_matrix_view_t& X,
                             const n4m_matrix_view_t& Y, const EnplsParams& params,
                             DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
