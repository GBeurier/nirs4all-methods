// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// IPW-PLS (Forina et al. 1999) as implemented by R plsVarSel 0.10 ipw_pls
// with the regression-coefficient filter (filter = "RC").

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

struct IpwParams {
    std::int32_t n_components{10};  // ncomp
    std::int32_t n_iterations{10};  // no.iter
    double threshold{0.01};         // IPW.threshold
    bool scale{true};               // scale
    bool original_importance{false};  // importance times the sd of the column before scaling
};

[[nodiscard]] n4m_status_t select_by_ipw(Context& ctx, const n4m_matrix_view_t& X,
                                         const n4m_matrix_view_t& Y, const IpwParams& params,
                                         DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
