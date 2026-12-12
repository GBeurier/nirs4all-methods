// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// ST-PLS: soft-threshold PLS (Saebo et al. 2008) as implemented by R
// plsVarSel 0.10 stpls (stpls.fit, mvrCvV), with the selection of the
// cross-validated (components, shrinkage) pair.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/common/draws.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

struct StParams {
    std::int32_t n_components{5};
    std::vector<double> shrink{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9};
    std::int32_t n_segments{10};
};

[[nodiscard]] n4m_status_t select_by_st(Context& ctx, const n4m_matrix_view_t& X,
                                        const n4m_matrix_view_t& Y, const StParams& params,
                                        DrawSource& draws, MethodResult& out);

}  // namespace n4m::core
