// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal deterministic WVC-PLS variable-selection primitive.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

struct WvcSelectionResult {
    std::int32_t n_features{0};
    std::int32_t n_targets{0};
    std::int32_t n_components{0};
    std::int32_t top_k{0};
    std::int32_t normalize{0};

    std::vector<double> weights_w;
    std::vector<double> loadings_p;
    std::vector<double> y_loadings_q;
    std::vector<double> wvc_scores;
    std::vector<double> final_scores;
    std::vector<std::int64_t> selected_indices;
};

[[nodiscard]] n4m_status_t select_by_wvc(Context& ctx,
                                         const n4m_matrix_view_t& X,
                                         const n4m_matrix_view_t& Y,
                                         std::int32_t n_components,
                                         std::int32_t top_k,
                                         bool normalize,
                                         WvcSelectionResult& out);

// plsVarSel 0.10 WVC_pls(y, X, ncomp, normalize, threshold) for a numeric
// response: at every component the weights whose (normalised) cumulative WVC
// is below `threshold` are set to zero and the score, X loading and y loading
// are recomputed before the deflation. The selection is the variables with a
// nonzero weight in at least one component (the support of the regression
// coefficients).
[[nodiscard]] n4m_status_t select_by_wvc_threshold(Context& ctx,
                                                   const n4m_matrix_view_t& X,
                                                   const n4m_matrix_view_t& Y,
                                                   std::int32_t n_components,
                                                   bool normalize,
                                                   double threshold,
                                                   MethodResult& out);

}  // namespace n4m::core
