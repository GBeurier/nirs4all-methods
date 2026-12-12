// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// VIP-SPA: a VIP filter (Wold et al. 2001) followed by the Successive
// Projections Algorithm of select_by_spa on the surviving columns.

#pragma once

#include <cstdint>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/method_result.hpp"
#include "core/spa_selection.hpp"

namespace n4m::core {

// The VIP scores of the n_components centred, unscaled SIMPLS fit of the
// calibration rows keep the columns with VIP > vip_threshold (the first
// largest VIP alone when none passes); select_by_spa then runs on those
// columns with the same calibration/validation rows, m_max capped at the
// SPA limit on the candidates. Adds vip_scores and
// vip_mask (1 x p) to the SPA outputs.
[[nodiscard]] n4m_status_t select_by_vip_spa(Context& ctx,
                                             const n4m_matrix_view_t& Xcal,
                                             const n4m_matrix_view_t& ycal,
                                             const n4m_matrix_view_t* Xval,
                                             const n4m_matrix_view_t* yval,
                                             std::int32_t n_components,
                                             double vip_threshold,
                                             const SpaParams& params,
                                             MethodResult& out);

}  // namespace n4m::core
