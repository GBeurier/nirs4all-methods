// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal (C++) entry points shared by the n4m_feature_selection_* C
// functions and the role-layer selectors, taking the draw source explicitly
// (the `draws` fit input of the role layer, SplitMix64 for the C functions).

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/draws.hpp"
#include "core/method_result.hpp"

namespace n4m::capi {

n4m_status_t uve_select(n4m_context_t* ctx, const n4m_config_t* cfg, const n4m_matrix_view_t* X,
                        const n4m_matrix_view_t* Y, const n4m_validation_plan_t* plan,
                        int32_t noise_features, double noise_scale, uint64_t noise_seed,
                        ::n4m::core::DrawSource& draws, n4m_method_result_s* out,
                        bool complete_r_selection = true);

n4m_status_t emcuve_select(n4m_context_t* ctx, const n4m_config_t* cfg,
                           const n4m_matrix_view_t* X, const n4m_matrix_view_t* Y,
                           const n4m_validation_plan_t* plan, int32_t noise_features,
                           double noise_scale, uint64_t noise_seed, int32_t n_ensembles,
                           double vote_threshold, ::n4m::core::DrawSource& draws,
                           n4m_method_result_s* out);

}  // namespace n4m::capi
