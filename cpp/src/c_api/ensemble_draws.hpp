// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Internal entry points of the ensembles that draw through the draw facade
// (core/common/draws.hpp). The public n4m_ensemble_* functions draw from the
// method's seeded stream; the estimator adapters pass the `draws` fit input
// here. Record orders are documented with the core kernels (extra_pls.hpp).

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/draws.hpp"

namespace n4m::core {

// n4m_ensemble_bagging_pls_fit on `draws`; `seed` is only reported.
n4m_status_t ensemble_bagging_pls_fit(n4m_context_t* ctx, const n4m_config_t* cfg,
                                      const n4m_matrix_view_t* X, const n4m_matrix_view_t* Y,
                                      std::int32_t n_estimators, std::uint64_t seed,
                                      DrawSource& draws, n4m_method_result_t** out_result);

n4m_status_t ensemble_random_subspace_pls_fit(
    n4m_context_t* ctx, const n4m_config_t* cfg, const n4m_matrix_view_t* X,
    const n4m_matrix_view_t* Y, std::int32_t n_estimators, std::int32_t features_per_subspace,
    std::uint64_t seed, DrawSource& draws, n4m_method_result_t** out_result);

}  // namespace n4m::core
