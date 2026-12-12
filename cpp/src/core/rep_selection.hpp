// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// REP-PLS (Mehmood et al. 2011) as implemented by R plsVarSel 0.10 rep_pls,
// and the VIP elimination path it shares with bve_pls.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/bve_selection.hpp"
#include "core/selection_pls.hpp"

namespace n4m::core {

// One elimination path of bve_pls / rep_pls on one calibration/test split.
struct VipEliminationPath {
    std::vector<std::int64_t> calibration_rows;          // the split permutation prefix
    std::vector<double> test_error;                      // Pg per iteration
    std::vector<std::vector<double>> test_predictions;   // column-major per iteration
    std::vector<std::int64_t> n_components;              // opt.comp per iteration
    std::vector<std::vector<std::int64_t>> variables;    // set after each iteration
    std::int64_t best{-1};                               // which.min(Pg), 0-based
};

[[nodiscard]] n4m_status_t vip_elimination_path(Context& ctx, const selpls::Matrix& X,
                                                const selpls::Matrix& Y,
                                                const VipEliminationParams& params,
                                                DrawSource& draws, VipEliminationPath& out);

void publish_path(const VipEliminationPath& path, const std::string& prefix, MethodResult& out);

// plsVarSel::rep_pls(y, X, ncomp, ratio, VIP.threshold, N).
[[nodiscard]] n4m_status_t select_by_rep(Context& ctx, const n4m_matrix_view_t& X,
                                         const n4m_matrix_view_t& Y,
                                         const VipEliminationParams& params,
                                         std::int32_t n_repeats, DrawSource& draws,
                                         MethodResult& out);

}  // namespace n4m::core
