// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Repeated shaving of PLS variables (Mehmood et al. 2012, 2020) as
// implemented by R plsVarSel 0.10 shaving for a numeric response.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

// plsVarSel filter measures, in the order of its `method` argument.
enum ShavingFilter : std::int32_t {
    kShavingSR = 0,
    kShavingVIP = 1,
    kShavingSMC = 2,  // refused: not implemented
    kShavingLW = 3,
    kShavingRC = 4,
};

struct ShavingParams {
    std::int32_t n_components{10};    // ncomp
    std::int32_t filter{kShavingSR};  // method
    double prop{0.2};                 // prop
    double min_left{2.0};             // min.left (< 1: a fraction of the columns)
    std::int32_t comp_type{0};        // comp.type: 0 "CV", 1 "max"
    std::int32_t n_segments{10};      // segments (random cvsegments)
};

// plsVarSel::shaving(y, X, ncomp, method, prop, min.left, comp.type,
// validation = "CV", segments). `fold_ids` (one 0-based fold per row), when
// not null, gives the CV segments and no draw is taken; otherwise the
// segments are pls::cvsegments(n, n_segments, type = "random") from one
// permutation of the rows.
[[nodiscard]] n4m_status_t select_by_shaving(Context& ctx, const n4m_matrix_view_t& X,
                                             const n4m_matrix_view_t& Y,
                                             const ShavingParams& params,
                                             const std::int64_t* fold_ids, DrawSource& draws,
                                             MethodResult& out);

}  // namespace n4m::core
