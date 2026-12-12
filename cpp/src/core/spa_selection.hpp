// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
//
// Successive Projections Algorithm (Araujo et al. 2001) with the variable
// elimination phase of Galvao et al. 2008: the algorithm of the authors'
// spa.m (gui_spa distribution), see select_by_spa.

#pragma once

#include <cstdint>
#include <vector>

#include "n4m/n4m.h"

#include "core/common/context.hpp"
#include "core/method_result.hpp"

namespace n4m::core {

struct SpaParams {
    std::int32_t m_min{1};
    std::int32_t m_max{0};  // 0: min(N - 1, K) with a validation set, min(N - 2, K) without
    bool autoscaling{false};
    bool elimination{true};
};

// Univariate SPA on the calibration rows (Xcal, ycal), restricted to the
// given columns of Xcal (all when `columns` is empty). With Xval/yval the
// candidate subsets are scored on that validation set, otherwise by
// leave-one-out cross-validation over the calibration rows.
//
// Phase 1: the columns are mean-centred (and divided by their sample
// standard deviation when autoscaling); for each start k the k-th column is
// rescaled to twice the largest squared norm over its own and the chain is
// the pivot order of Householder QR with column pivoting (LAPACK dlaqp2
// partial-norm downdating), truncated to m_max. Phase 2: the MLR with
// intercept on the raw columns of every chain prefix m_min..m_max gives
// PRESS(m, k); the first minimum over m, then over k, selects the phase-2
// subset. Phase 3 (elimination): the phase-2 variables are ranked by
// decreasing |b_j s_j| of the full-calibration MLR, PRESS is computed for the
// i most relevant, and the smallest i (at least m_min) with PRESS below
// min(PRESS) F_{0.75}(dof, dof), dof the number of validation errors, is kept.
//
// Writes selected_indices (ascending), phase2_indices (chain order),
// elimination_order, chains (m_max x K, column indices), press (m_max x K,
// +inf below m_min), relevance, press_scree, press_critical and the
// resolved scalars into `out`.
[[nodiscard]] n4m_status_t select_by_spa(Context& ctx,
                                         const n4m_matrix_view_t& Xcal,
                                         const n4m_matrix_view_t& ycal,
                                         const n4m_matrix_view_t* Xval,
                                         const n4m_matrix_view_t* yval,
                                         const std::vector<std::int64_t>& columns,
                                         const SpaParams& params,
                                         MethodResult& out);

}  // namespace n4m::core
