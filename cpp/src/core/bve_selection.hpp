// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// BVE-PLS and REP-PLS: the VIP backward-elimination path of R plsVarSel 0.10
// (bve_pls, rep_pls; prediction models).

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

struct VipEliminationParams {
    std::int32_t n_components{10};  // plsVarSel ncomp
    double ratio{0.75};             // calibration fraction
    double vip_threshold{1.0};      // VIP.threshold
};

// plsVarSel::bve_pls(y, X, ncomp, ratio, VIP.threshold).
[[nodiscard]] n4m_status_t select_by_bve(Context& ctx, const n4m_matrix_view_t& X,
                                         const n4m_matrix_view_t& Y,
                                         const VipEliminationParams& params, DrawSource& draws,
                                         MethodResult& out);

}  // namespace n4m::core
