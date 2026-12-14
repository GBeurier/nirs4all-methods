// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Random Frog (Li, Xu and Liang 2012) as implemented by libPLS 1.95
// randomfrog_pls with the regression-coefficient criterion.

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"
#include "core/selection_pls.hpp"

namespace n4m::core {

struct RandomFrogParams {
    std::int32_t n_components{10};                              // A
    selpls::Pretreat pretreatment{selpls::Pretreat::center};    // method
    std::int32_t n_iterations{10000};                           // N
    std::int32_t initial_size{2};                               // Q
    std::int32_t top_k{10};                                     // Vrank(1:top_k)
    double variance_factor{0.3};
    std::int32_t subset_expansion_factor{3};
    double acceptance_factor{0.1};
    std::int32_t cv{3};
};

[[nodiscard]] n4m_status_t select_by_random_frog(Context& ctx, const n4m_matrix_view_t& X,
                                                 const n4m_matrix_view_t& Y,
                                                 const RandomFrogParams& params,
                                                 DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
