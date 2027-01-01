// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Interval Random Frog (Yun et al. 2013, Spectrochimica Acta A 111, 31-36)
// as implemented by its authors in libPLS 1.95 irf.m.
//
// Draw records, in call order (see core/common/draws.hpp):
//   permutation(n_intervals)   the initial subset (randperm(p))
//   per iteration:
//     normal                   the proposal size (randn(1))
//     permutation(k)           the candidate intervals (randperm(k)), only
//                              when the proposal grows the subset
//     uniform                  the acceptance test (rand(1))

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"
#include "core/selection_pls.hpp"

namespace n4m::core {

std::vector<std::int64_t> window_union(const std::vector<std::int64_t>& starts,
                                      std::int64_t width, std::int64_t n_features);

struct IrfParams {
    std::int32_t n_components{10};                            // A
    selpls::Pretreat pretreatment{selpls::Pretreat::center};  // method
    std::int32_t n_iterations{1000};                          // N
    std::int32_t window_size{10};                             // w
    std::int32_t initial_intervals{20};                       // Q
    double variance_factor{0.3};
    std::int32_t subset_expansion_factor{3};
    double acceptance_factor{0.1};
    std::int32_t cv{10};
    // Under autoscaling, rank the coefficients in the units of X and compare the
    // numbers of windows without autoscaling, as libPLS does.
    bool libpls_units{false};
};

[[nodiscard]] n4m_status_t select_by_irf(Context& ctx, const n4m_matrix_view_t& X,
                                         const n4m_matrix_view_t& Y, const IrfParams& params,
                                         DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
