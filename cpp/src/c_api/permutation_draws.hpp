// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal entry points of the permutation tests that draw through the draw
// facade (core/common/draws.hpp). The public n4m_stats_* functions call them
// with numpy.random.default_rng(seed); the estimator adapters pass the
// `draws` fit input instead. Each definition documents its record order.

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/draws.hpp"

namespace n4m::core {

n4m_status_t stats_permanova(n4m_context_t* ctx, const n4m_matrix_view_t* X,
                             const std::int64_t* term_codes, const std::int64_t* strata_codes,
                             std::int32_t n_permutations, DrawSource& draws, double* out_fifteen,
                             std::int64_t* out_two, std::int32_t* ss_exponent);

n4m_status_t stats_permanova_freedman_lane(n4m_context_t* ctx, const n4m_matrix_view_t* X,
                                           const std::int64_t* term_codes,
                                           const std::int64_t* condition_codes,
                                           std::int32_t n_conditions,
                                           std::int32_t n_permutations, DrawSource& draws,
                                           double* out_fourteen, std::int64_t* out_two,
                                           std::int32_t* ss_exponent);

n4m_status_t stats_permdisp(n4m_context_t* ctx, const n4m_matrix_view_t* X,
                            const std::int64_t* group_codes, bool bias_adjust,
                            std::int32_t n_permutations, DrawSource& draws, double* distances,
                            double* group_mean_distances,
                            double* out_eight, std::int64_t* out_two,
                            std::int32_t* distance_exponent);

}  // namespace n4m::core
