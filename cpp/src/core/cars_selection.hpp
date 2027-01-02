// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// CARS (Li et al. 2009) as implemented by libPLS 1.95 carspls with
// originalVersion = 1 (Monte Carlo sampling and adaptive reweighted
// sampling, the algorithm of the paper).

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"
#include "core/selection_pls.hpp"

namespace n4m::core {

struct CarsParams {
    std::int32_t n_components{2};       // A
    std::int32_t n_folds{5};            // fold
    selpls::Pretreat pretreatment{selpls::Pretreat::center};  // method
    std::int32_t n_runs{50};            // num
    bool one_sd_rule{true};             // selectLV = 1
    std::int32_t order{0};              // 0 sorted by y, 1 random, 2 original
    bool original_coefficients{false};  // rank in the units of X under autoscaling
    double sample_ratio{0.9};
    double initial_ratio{1.0};
    double final_ratio{0.0};
    bool libpls_chain{false};
};

[[nodiscard]] n4m_status_t select_by_cars(Context& ctx, const n4m_matrix_view_t& X,
                                          const n4m_matrix_view_t& Y, const CarsParams& params,
                                          DrawSource& draws, MethodResult& out);

// CRAN carsAlgo 0.5.0. Draws per Monte Carlo run: calibration row choice,
// weighted variable choice (if reducing), and a permutation of the repeated
// CV fold labels.
[[nodiscard]] n4m_status_t select_by_cars_replicate_path(Context&, const n4m_matrix_view_t&,
                                               const n4m_matrix_view_t&, std::int64_t components,
                                               std::int64_t folds, std::int64_t max_iter,
                                               std::int64_t replicates, DrawSource&,
                                               MethodResult&);

}  // namespace n4m::core
