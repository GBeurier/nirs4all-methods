/* SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later */
/*
 * Internal C engine for the NorrisWilliams operator. Public C ABI lives
 * in n4m.h (§10, Phase 4).
 *
 * Direct C API algorithm (nirs4all 0.9.1 NorrisWilliams):
 *
 *   for _ in range(derivative_order):
 *       X = segment_smooth(X, segment)         # centred moving average
 *       X = gap_derivative(X, gap, delta)      # finite differences
 *
 * segment_smooth uses edge padding with half = segment // 2 then averages
 * over a window of `segment` samples.
 *
 * gap_derivative uses edge padding with width `gap` then computes
 *   out[i, j] = (padded[i, j + 2 gap] - padded[i, j]) / (2 gap delta)
 *
 * Both passes preserve the input shape.  `derivative_order` must be 1 or 2;
 * the C-API wrapper validates this before reaching the engine.
 */
#ifndef N4M_CORE_PP_DERIVATIVES_NORRIS_WILLIAMS_H
#define N4M_CORE_PP_DERIVATIVES_NORRIS_WILLIAMS_H

#include "n4m/n4m.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct n4m_pp_norris_williams_state_t n4m_pp_norris_williams_state_t;

n4m_pp_norris_williams_state_t*
n4m_pp_norris_williams_state_new(int32_t segment, int32_t gap,
                                  int32_t derivative_order, double delta);

void n4m_pp_norris_williams_state_free(
    n4m_pp_norris_williams_state_t* state);

n4m_status_t n4m_pp_norris_williams_centered(
    int32_t segment, int32_t gap, int32_t order, double delta,
    const double* X, int64_t rows, int64_t cols, double* out);

n4m_status_t n4m_pp_norris_williams_fused(
    int32_t segment, int32_t gap, int32_t derivative_order, double delta,
    const double* X, int64_t rows, int64_t cols, double* out);

n4m_status_t n4m_pp_norris_williams_separated(
    int32_t segment, int32_t gap, int32_t derivative_order, double delta,
    const double* X, int64_t rows, int64_t cols, double* out);

n4m_status_t n4m_pp_norris_williams_state_apply(
    const n4m_pp_norris_williams_state_t* state,
    const double* X, int64_t rows, int64_t cols, double* out);

#ifdef __cplusplus
}
#endif

#endif /* N4M_CORE_PP_DERIVATIVES_NORRIS_WILLIAMS_H */
