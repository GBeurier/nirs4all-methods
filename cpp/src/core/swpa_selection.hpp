// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once

#include "core/common/draws.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

struct SwpaParams {
    std::int64_t n_components;
    std::int64_t n_runs;
    std::int64_t window_size;
    double ratio;
    double alpha;
    bool signed_rank;
    bool cumulative_prefixes;
};

// Draws per replicate: permutation of rows, permutation of features, and
// one validation-row permutation per included feature, in sampled order.
n4m_status_t select_by_swpa(Context& ctx, const n4m_matrix_view_t& X,
                            const n4m_matrix_view_t& Y, const SwpaParams& params,
                            DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
